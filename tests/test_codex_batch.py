"""Offline batch scheduling, packet integrity and replay compatibility tests."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

from havln_agent.codex_batch import select_ids, aggregate, prepare_worker_retry, retry_state
from havln_agent.replay_server import ReplaySource, EpisodeReplay
from scripts.pack_agent_diagnostics import pack
from scripts.run_codex_batch import (build_child_command, main, run_batch)


class CodexBatchTests(unittest.TestCase):
    def test_handshake_failure_requeues_once_behind_waiting_work(self):
        from scripts.run_codex_episode import MCP_STARTUP_RETRY, startup_failed_before_session
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "codex_events.jsonl").write_text("")
            (root / "codex_stderr.log").write_text(
                "Failed to create session: required MCP servers failed to initialize: havln: "
                "handshaking with MCP server failed: connection closed")
            self.assertTrue(startup_failed_before_session(root, 1, "No Habitat trace directory"))
            self.assertFalse(startup_failed_before_session(root, 1, "Cannot verify Habitat trace directory"))
            (root / "codex_events.jsonl").write_text('{"type":"turn.started"}')
            self.assertFalse(startup_failed_before_session(root, 1, "No Habitat trace directory"))
            calls = []
            class Process:
                def __init__(self, command, **kwargs):
                    calls.append(command)
                    self.code = 0 if "--startup-retry" in command else (MCP_STARTUP_RETRY if command[0] == "1" else 2)
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    pass
                def wait(self):
                    return self.code
            args = SimpleNamespace(gpu_ids=[0], batch=1, docker_bin="docker", container="test", output_dir="/tmp/run")
            with patch("scripts.run_codex_batch.build_child_command", side_effect=lambda a,s,i,g:[str(i)]), \
                 patch("scripts.run_codex_batch.subprocess.Popen", Process), patch("scripts.run_codex_batch.subprocess.run"), \
                 patch("scripts.run_codex_batch._docker", return_value=SimpleNamespace(stdout='{"reason":"valid_export"}')):
                results = run_batch(args, [("test",1),("test",2)], work)
            self.assertEqual(calls, [["1"], ["2"], ["1","--startup-retry"]])
            self.assertEqual(results["1"]["returncode"], 0)
            self.assertEqual(results["1"]["first_attempt"]["returncode"], MCP_STARTUP_RETRY)
            self.assertNotIn("first_attempt", results["2"])

    def test_runtime_failures_requeue_once_but_completed_and_exhausted_stay_in_place(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            self._write(root/"batch_plan.json", dict(architecture="codex_batch_v1", phase="phase1",
                        selected_ids_by_split={"val_seen":[1,2,3,4,5]}, max_steps=3))
            def trace(i):
                return root/"traces"/f"val_seen-{i}"
            for i, reason, n in ((1,"session_ended_without_stop",0), (2,"session_ended_without_stop",3),
                                 (3,"codex_stop",1), (5,"action_budget_exhausted",3)):
                self._write(trace(i)/"summary.json", dict(steps=n, stop_reason=reason, completed=i==3))
            self._write(trace(3)/"result.json", dict(row=dict(episode_id="3",actions=["STOP"])))
            trace(4).mkdir()
            # The supervisor died before writing a summary, after the last real step.
            (trace(4)/"steps.jsonl").write_text(''.join(
                json.dumps(dict(step=i, action="MOVE_FORWARD"))+"\n" for i in range(3)))
            self._write(trace(1)/"codex/run_status.json", dict(codex_exit_code=1))
            before = retry_state(root)
            self.assertEqual(before["pending"], [("val_seen",1)])
            self.assertEqual(before["exhausted"], [("val_seen",i) for i in (2,4,5)])
            calls = []
            class Worker:
                def __init__(self, cmd, **kwargs):
                    calls.append(cmd)
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    pass
                def wait(self):
                    return 2
            def container(args, cmd, **kwargs):
                result = prepare_worker_retry(root, *cmd[-2:])
                return SimpleNamespace(stdout=json.dumps(result))
            args = SimpleNamespace(gpu_ids=[0], batch=1, docker_bin="docker", container="test", output_dir=work)
            with patch("scripts.run_codex_batch.build_child_command", side_effect=lambda a,s,i,g:[str(i)]), \
                 patch("scripts.run_codex_batch.subprocess.Popen", Worker), patch("scripts.run_codex_batch.subprocess.run"), \
                 patch("scripts.run_codex_batch._docker", side_effect=container):
                results = run_batch(args, [("val_seen",i) for i in range(1,6)], work)
            self.assertEqual(calls, [["1"],["2"],["3"],["4"],["5"],["1","--startup-retry"]])
            first = results["1"]["first_attempt"]
            self.assertEqual(first["retry_reason"], "incomplete")
            self.assertTrue((root/first["prior_trace"]/"codex/run_status.json").exists())
            self.assertFalse(trace(1).exists())
            self.assertEqual(results["2"]["retry_reason"], "step_budget_exhausted")
            self.assertEqual(results["3"]["retry_reason"], "valid_export")
            self.assertTrue((trace(4)/"steps.jsonl").exists())
            self.assertTrue((trace(5)/"summary.json").exists())

    def test_two_startup_retries_run_alongside_an_unfinished_episode(self):
        from scripts.run_codex_episode import MCP_STARTUP_RETRY

        # All three workers must be live together. Serial retries or a first-wave
        # barrier leave the ordinary episode waiting for workers that never start.
        together = threading.Barrier(3, timeout=5)
        calls = []
        class Process:
            def __init__(self, command, **kwargs):
                self.split, self.ident = command[:2]
                self.retry = "--startup-retry" in command
                calls.append(command)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def wait(self):
                if self.ident == "1" and not self.retry:
                    return MCP_STARTUP_RETRY
                together.wait()
                return MCP_STARTUP_RETRY if self.split == "val_unseen" else 0

        episodes = [("val_seen", 1), ("val_unseen", 1), ("val_seen", 2)]
        args = SimpleNamespace(gpu_ids=[0], batch=3, docker_bin="docker", container="test", output_dir="/tmp/run")
        with tempfile.TemporaryDirectory() as work, \
             patch("scripts.run_codex_batch.build_child_command", side_effect=lambda a,s,i,g:[s,str(i)]), \
             patch("scripts.run_codex_batch.subprocess.Popen", Process), patch("scripts.run_codex_batch.subprocess.run"):
            results = run_batch(args, episodes, work)
        self.assertEqual(len(calls), 5)
        self.assertEqual(results["val_seen-2"]["returncode"], 0)
        self.assertEqual(results["val_seen-1"]["returncode"], 0)
        self.assertEqual(results["val_unseen-1"]["returncode"], MCP_STARTUP_RETRY)
        for key in ("val_seen-1", "val_unseen-1"):
            self.assertEqual(results[key]["first_attempt"]["returncode"], MCP_STARTUP_RETRY)
            self.assertEqual(results[key]["log_file"], f"worker-{key}-retry.log")

    def test_rate_limit_waits_and_retries_without_spending_normal_retry(self):
        from scripts.run_codex_episode import ACCOUNT_RATE_LIMIT

        now = [1000.]
        calls = []
        pauses = []
        codes = iter([ACCOUNT_RATE_LIMIT, ACCOUNT_RATE_LIMIT, 2, 0, 0])
        def worker(cmd, **kwargs):
            calls.append(cmd)
            process = unittest.mock.MagicMock()
            process.__enter__.return_value.wait.return_value = next(codes)
            return process

        def sleep(seconds):
            pauses.append(seconds)
            now[0] += seconds

        with tempfile.TemporaryDirectory() as work:
            args = SimpleNamespace(gpu_ids=[0], batch=1, docker_bin="docker", codex_bin="codex",
                                   container="test", output_dir=work,
                                   quota_before={"limits":{"codex":{"primary":{
                                       "remaining_percent":0,"resets_at":1019}}}})
            with patch("scripts.run_codex_batch.build_child_command", side_effect=lambda a,s,i,g:[str(i)]), \
                 patch("scripts.run_codex_batch.subprocess.Popen", side_effect=worker), \
                 patch("scripts.run_codex_batch.subprocess.run"), \
                 patch("scripts.run_codex_batch.read_rate_limits", return_value={}), \
                 patch("scripts.run_codex_batch._docker", return_value=SimpleNamespace(stdout='{"reason":"incomplete"}')), \
                 patch("scripts.run_codex_batch.time.time", side_effect=lambda:now[0]), \
                 patch("scripts.run_codex_batch.time.monotonic", side_effect=lambda:now[0]), \
                 patch("scripts.run_codex_batch.time.sleep", side_effect=sleep):
                result = run_batch(args, [("test",1),("test",2)], work)
            self.assertEqual(calls, [["1"],["1"],["1"],["2"],["1","--startup-retry"]])
            self.assertEqual(pauses, [20,60,120])
            self.assertTrue(all(r["returncode"] == 0 for r in result.values()))

    def test_phase2_session_deadline_defaults_to_unlimited_and_respects_override(self):
        from scripts.run_codex_episode import run_codex_cli
        import sys
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            cmd = [sys.executable, "-c",
                   "print('{\"type\":\"error\",\"message\":\"429 Too Many Requests\"}')"]
            with (root/'events').open('w') as out, (root/'stderr').open('w') as err:
                self.assertEqual(run_codex_cli(cmd, work, out, err, 0, root/'signal'), 0)
            self.assertTrue((root/'signal').is_file())
        with patch("scripts.run_codex_batch.discover_ids", return_value=[1]), \
             patch("scripts.run_codex_batch.preflight") as check:
            for options, expected in (([],0), (["--timeout-seconds","10"],10),
                                      (["--phase","phase1"],2400)):
                self.assertEqual(main(["--preflight","--output-dir","/output"] + options),0)
                self.assertEqual(check.call_args.args[0].timeout_seconds,expected)

    def test_live_quota_notice_while_cli_recovers_does_not_restart_episode(self):
        with tempfile.TemporaryDirectory() as work:
            args = SimpleNamespace(gpu_ids=[0], batch=1, docker_bin="docker", codex_bin="codex",
                                   container="test", output_dir=work)
            starts, now = [], [0.]
            def worker(cmd, **kwargs):
                starts.append((cmd[0],now[0]))
                if cmd == ["1"]:
                    args.rate_signal.touch()
                process = unittest.mock.MagicMock()
                process.__enter__.return_value.wait.return_value = 0
                return process

            def sleep(seconds):
                now[0] += seconds

            with patch("scripts.run_codex_batch.build_child_command", side_effect=lambda a,s,i,g:[str(i)]), \
                 patch("scripts.run_codex_batch.subprocess.Popen", side_effect=worker), \
                 patch("scripts.run_codex_batch.subprocess.run"), \
                 patch("scripts.run_codex_batch.read_rate_limits", return_value={}), \
                 patch("scripts.run_codex_batch.time.monotonic", side_effect=lambda:now[0]), \
                 patch("scripts.run_codex_batch.time.sleep", side_effect=sleep):
                result = run_batch(args, [("test",1),("test",2)], work)
            self.assertEqual(starts, [("1",0),("2",60)])
            self.assertEqual(len(result), 2)

    def test_cli_rate_limit_only_from_provider_errors(self):
        from scripts.run_codex_episode import signal_live_rate_limits, summarize_codex_events
        with tempfile.TemporaryDirectory() as work:
            events, signal = Path(work)/"events", Path(work)/"signal"
            events.write_bytes(b'{"type":"item.completed","item":{"text":"429 Too Many Requests"}}\n'
                               b'{"type":"error","message":"Connection failed: error sending request"}\n'
                               b'{"type":"error","message":"status: 429 Too Many Requests"')
            with events.open("rb") as stream:
                signal_live_rate_limits(stream, signal)
                self.assertFalse(signal.exists())
                with events.open("ab") as out:
                    out.write(b'}\n')
                signal_live_rate_limits(stream, signal)
                self.assertTrue(signal.exists())
            self.assertTrue(summarize_codex_events(events)["rate_limited"])
            with events.open("ab") as out:
                out.write(b'{"type":"turn.completed"}\n')
            self.assertFalse(summarize_codex_events(events)["rate_limited"])

    def test_original_ids_are_unique_deterministic_and_bounds_checked(self):
        ids = list(range(1, 3409))
        self.assertEqual(select_ids(ids, 100, 3), [100, 101, 102])
        a = select_ids(ids, 100, 25, True, 73)
        b = select_ids(ids, 100, 25, True, 73)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 25)
        self.assertEqual(len(set(a)), 25)
        self.assertGreaterEqual(min(a), 100)
        self.assertLessEqual(max(a), 3408)
        self.assertNotEqual(a, select_ids(ids, 100, 25, True, 74))
        with self.assertRaisesRegex(ValueError, "exceed"):
            select_ids(ids, 3407, 3)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select_ids([1, 1, 2], 1, 2)

    def _write(self, file, data):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data) + "\n", encoding="utf-8")

    def test_explicit_ids_preserve_order_and_validate_against_split(self):
        ids = [109, 489, 710]
        self.assertEqual(select_ids(ids, episode_ids=[710, 109]), [710, 109])
        self.assertEqual(select_ids(ids, episode_ids=[489]), [489])
        self.assertEqual(select_ids(ids), [109])
        for requested, message in (([109, 109], "duplicate"), ([0], "positive"),
                                   ([], "positive"), ([110, 490], "110, 490")):
            with self.subTest(requested=requested), self.assertRaisesRegex(ValueError, message):
                select_ids(ids, episode_ids=requested)

    def test_conflicting_modes_fail_before_preflight(self):
        with patch("scripts.run_codex_batch.preflight") as preflight:
            for other in (["--random-episodes"], ["--episode-start", "1"], ["--episode-limit", "1"]):
                with self.subTest(other=other), self.assertRaises(SystemExit) as error:
                    main(["--output-dir", "/workspace/check", "--episode-ids", "109"] + other)
                self.assertEqual(error.exception.code, 2)
            preflight.assert_not_called()

    def test_aggregate_keeps_episodes_isolated_and_partial_export_safe(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            self._write(root / "batch_plan.json", {
                "architecture": "codex_batch_v1", "phase": "phase2", "split": "test",
                "selected_episode_ids": [2, 9], "auto_archive": False})
            self._write(root / "batch_worker_results.json", {
                "episodes": {"2": {"returncode": 0, "log_file": "worker-test-2.log"},
                             "9": {"returncode": 2, "log_file": "worker-test-9.log"}}})
            first = root / "traces/test-2"
            self._write(first / "summary.json", {"completed": True, "steps": 2})
            self._write(first / "result.json", {
                "row": {"episode_id": "2", "actions": ["MOVE_FORWARD", "STOP"]}})
            self._write(first / "codex/run_status.json", {"codex_exit_code": 0})
            self._write(first / "codex/codex_usage.json", {"tokens": {
                "status": "complete", "input_tokens": 100,
                "cached_input_tokens": 80, "output_tokens": 20,
                "reasoning_output_tokens": 10, "total_tokens": 120}})
            second = root / "traces/test-9"
            self._write(second / "summary.json", {"completed": False})
            self._write(second / "codex/run_status.json", {"codex_exit_code": 124})
            self._write(second / "codex/codex_usage.json", {"tokens": {
                "status": "unavailable", "input_tokens": None,
                "cached_input_tokens": None, "output_tokens": None,
                "reasoning_output_tokens": None, "total_tokens": None}})
            result = aggregate(root)
            self.assertFalse(result["success"])
            self.assertEqual(result["completed_episodes"], 1)
            self.assertEqual(result["failed_episodes"], 1)
            self.assertEqual(result["tokens"]["status"], "partial")
            self.assertEqual(result["tokens"]["total_tokens"], 120)
            diagnostic = json.loads((root / "test.diagnostic.json").read_text())
            self.assertTrue(diagnostic["not_an_official_submission"])
            self.assertTrue(diagnostic["partial"])
            self.assertEqual([r["episode_id"] for r in diagnostic["episodes"]], ["2"])
            self.assertFalse(json.loads((root / "run_status.json").read_text())["success"])

    def test_default_phase1_runs_same_numeric_id_in_both_splits(self):
        # Real scheduling and aggregation; replace only the Docker/model I/O.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            def child(command, **kwargs):
                split = command[command.index("--split") + 1]
                ident = command[command.index("--episode-id") + 1]
                path = root / "traces" / (split + "-" + ident)
                completed = (split, ident) != ("val_unseen", "2")
                self._write(path / "summary.json", {"completed": completed})
                if completed:
                    self._write(path / "result.json", {"row": {"episode_id": ident, "actions": ["STOP"]}})
                process = unittest.mock.MagicMock()
                process.__enter__.return_value.wait.return_value = 0 if completed else 2
                return process

            def save(args, destination, payload, tempdir):
                self._write(root / Path(destination).name, payload)

            def summarize(args, cmd, **kwargs):
                report = (prepare_worker_retry(root, *cmd[-2:]) if "--prepare-worker-retry" in cmd
                          else aggregate(root))
                return SimpleNamespace(stdout=json.dumps(report))

            with patch("scripts.run_codex_batch.preflight"), \
                 patch("scripts.run_codex_batch.discover_ids", side_effect=lambda args, split:
                       {"val_seen": [1], "val_unseen": [1, 2]}[split]), \
                 patch("scripts.run_codex_batch.reserve_output_directory"), \
                 patch("scripts.run_codex_batch.read_rate_limits", return_value={}), \
                 patch("scripts.run_codex_batch.subprocess.Popen", side_effect=child), \
                 patch("scripts.run_codex_batch.subprocess.run"), \
                 patch("scripts.run_codex_batch.copy_json", side_effect=save), \
                 patch("scripts.run_codex_batch._docker", side_effect=summarize):
                self.assertEqual(main(["--phase", "phase1", "--random-episodes", "--seed", "38",
                                       "--episode-limit", "3", "--batch", "3", "--no-auto-archive",
                                       "--output-dir", str(root)]), 2)

            def read(name):
                return json.loads((root / name).read_text())

            self.assertEqual(read("batch_plan.json")["selected_ids_by_split"],
                             {"val_seen": [1], "val_unseen": [1, 2]})
            workers = read("batch_worker_results.json")["episodes"]
            self.assertEqual({k: v["returncode"] for k, v in workers.items()},
                             {"val_seen-1": 0, "val_unseen-1": 0, "val_unseen-2": 2})
            self.assertEqual(read("batch_status.json")["completed_episodes"], 2)
            scores = read("score_metrics.json")["splits"]
            self.assertEqual(scores["val_seen"]["failed_episode_ids"], [])
            self.assertEqual(scores["val_unseen"]["failed_episode_ids"], ["2"])
            for split, count in (("val_seen", 1), ("val_unseen", 2)):
                self.assertEqual(scores[split]["requested_episodes"], count)
                self.assertEqual(read(split + ".diagnostic.json")["episodes"][0]["episode_id"], "1")

    def test_independent_child_command_and_per_gpu_concurrency(self):
        args = SimpleNamespace(phase="phase2", max_steps=128,
                               timeout_seconds=100, seed=42,
                               model="gpt-6.2-sol", reasoning_effort="low",
                               docker_bin="docker", codex_bin="codex",
                               container="havln-cma", data_root="/data/havln2",
                               output_dir="/workspace/agent-runs/batch",
                               batch=2, gpu_ids=[0, 1])
        cmd = build_child_command(args, "test", 7, 1)
        self.assertIn("--batch-child", cmd)
        self.assertIn("--no-auto-archive", cmd)
        self.assertEqual(cmd[cmd.index("--episode-id") + 1], "7")
        self.assertEqual(cmd[cmd.index("--gpu-id") + 1], "1")
        self.assertEqual(cmd[cmd.index("--output-dir") + 1], args.output_dir)
        self.assertEqual(cmd[cmd.index("--model") + 1], "gpt-6.2-sol")
        lock = threading.Lock()
        active = {0: 0, 1: 0}
        peaks = {0: 0, 1: 0}
        class FakePopen:
            def __init__(self, command, **kwargs):
                self.gpu = int(command[command.index("--gpu-id") + 1])
                self.pid = os.getpid()
            def __enter__(self):
                return self
            def __exit__(self, *unused):
                return False
            def wait(self):
                with lock:
                    active[self.gpu] += 1
                    peaks[self.gpu] = max(peaks[self.gpu], active[self.gpu])
                    if all(n == args.batch for n in active.values()):
                        all_started.set()
                all_started.wait(timeout=3)
                with lock:
                    active[self.gpu] -= 1
                return 0
        with tempfile.TemporaryDirectory() as work, \
             patch("scripts.run_codex_batch.subprocess.Popen", FakePopen), \
             patch("scripts.run_codex_batch.subprocess.run",
                   return_value=SimpleNamespace(returncode=0)):
            args.batch = 12
            for mode in ("off", "baseline", "active", "passive"):
                all_started = threading.Event()
                args.spatial_mode = mode
                peaks = {0: 0, 1: 0}
                results = run_batch(args, [("test", i) for i in range(1, 49)], work)
                self.assertEqual(len(results), 48)
                self.assertTrue(all(x["returncode"] == 0 for x in results.values()))
                self.assertEqual(peaks, {0: args.batch, 1: args.batch})

    def test_preflight_and_no_archive_flag_do_not_start_paid_model_unnecessarily(self):
        with patch("scripts.run_codex_batch.preflight"), \
             patch("scripts.run_codex_batch.discover_ids", return_value=list(range(1, 51))), \
             patch("scripts.run_codex_batch.reserve_output_directory") as reserve, \
             patch("scripts.run_codex_batch.archive_codex_run") as archive, \
             patch("scripts.run_codex_batch.read_rate_limits",
                   return_value={"status": "unavailable"}), \
             patch("scripts.run_codex_batch.copy_json") as save, \
             patch("scripts.run_codex_batch.run_batch",
                   return_value={"4": {"returncode": 0}}) as batch, \
             patch("scripts.run_codex_batch._docker",
                   return_value=SimpleNamespace(stdout=json.dumps({
                       "success": True, "episode_count": 1,
                       "completed_episodes": 1, "tokens": {
                           "total_tokens": 123, "status": "complete"}}))):
            base = ["--output-dir", "/workspace/agent-runs/test-batch",
                    "--episode-start", "4", "--episode-limit", "1",
                    "--batch", "64", "--spatial-mode", "active", "--no-auto-archive"]
            self.assertEqual(main(base + ["--preflight"]), 0)
            reserve.assert_not_called()
            batch.assert_not_called()
            self.assertEqual(main(base), 0)
            reserve.assert_called_once()
            batch.assert_called_once()
            self.assertEqual(batch.call_args.args[0].batch, 64)
            plan = save.call_args_list[0].args[2]
            self.assertEqual(plan["selection_mode"], "sequential")
            self.assertEqual(plan["batch_per_gpu"], 64)
            self.assertEqual(plan["requested_batch_per_gpu"], 64)
            save.reset_mock()
            only = ["--output-dir", "/workspace/agent-runs/only-ids", "--phase", "phase1",
                    "--split", "val_unseen", "--episode-ids", "17", "4", "--seed", "68",
                    "--no-auto-archive"]
            self.assertEqual(main(only), 0)
            self.assertEqual(batch.call_args.args[1], [("val_unseen", 17), ("val_unseen", 4)])
            plan = save.call_args_list[0].args[2]
            self.assertEqual(plan["selection_mode"], "explicit")
            self.assertEqual(plan["selected_episode_ids"], [17, 4])
            self.assertIsNone(plan["episode_start"])
            self.assertEqual(plan["episode_limit"], 2)
            archive.assert_not_called()

    def test_resume_original_plan_after_interrupt_and_repeat_without_model_calls(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            plan = dict(architecture="codex_batch_v1", phase="phase1", model="saved-model",
                        reasoning_effort="low", max_steps=200, selection_seed=88, spatial_mode="active",
                        batch_per_gpu=50, gpu_ids=[0], auto_archive=False,
                        selected_ids_by_split={"val_seen":[9], "val_unseen":[9,10]})
            self._write(root/"batch_plan.json", plan)
            def write_result(name, actions):
                path = root/"traces"/name
                self._write(path/"result.json", {"row":{"episode_id":name.split("-")[1], "actions":actions}})
                self._write(path/"summary.json", {"completed":True})
                self._write(path/"codex/run_status.json", {"codex_exit_code":0})
            write_result("val_seen-9", ["STOP"])
            first = root/"traces/val_seen-9/result.json"
            timestamp = first.stat().st_mtime_ns
            # A malformed export alongside a "completed" summary is still pending.
            write_result("val_unseen-9", ["MOVE_FORWARD"])
            old = root/"traces/val_unseen-9"
            self._write(old/"codex/codex_usage.json", {"tokens":{"total_tokens":17, "status":"partial"}})
            self._write(root/"startup-attempts/val_unseen-9/codex/run_status.json", {"codex_exit_code":1})
            (root/"worker-val_unseen-9.log").write_text("timeout")
            self._write(root/"batch_quota.json", {"initial":True})
            self._write(root/"batch_worker_results.json", {"episodes":{"val_unseen-9":{"returncode":2}}})
            args = ["--retry-incomplete", "--output-dir", work]
            def container(args, command, **unused):
                result = (retry_state(root,"--prepare-retry" in command) if command[-1].endswith("-retry")
                          else aggregate(root))
                return SimpleNamespace(stdout=json.dumps(result))
            def finish(args, selected, tempdir):
                self.assertEqual(selected, [("val_unseen",10)])
                self.assertTrue(args.mixed_plan)
                self.assertEqual((args.model,args.seed,args.spatial_mode,args.max_steps,args.batch),
                                 ("saved-model",88,"active",200,50))
                write_result("val_unseen-10", ["STOP"])
                return {"val_unseen-10":{"returncode":0}}
            with patch("scripts.run_codex_batch._docker", side_effect=container), \
                 patch("scripts.run_codex_batch.discover_ids", side_effect=AssertionError("resampled")), \
                 patch("scripts.run_codex_batch.preflight"), \
                 patch("scripts.run_codex_batch.copy_json", side_effect=lambda a,p,d,t:self._write(Path(p),d)), \
                 patch("scripts.run_codex_batch.read_rate_limits", return_value={}), \
                 patch("scripts.run_codex_batch.run_batch", side_effect=finish) as run:
                self.assertEqual(main(args + ["--preflight"]), 0)
                with self.assertRaises(SystemExit):
                    main(args + ["--model","wrong"])
                self.assertFalse((root/"retry-attempts").exists())
                self.assertEqual(retry_state(root)["pending"], [("val_unseen",9),("val_unseen",10)])
                # First attempt completes one episode and the host dies before writing worker results.
                retry_state(root, True)
                write_result("val_unseen-9", ["STOP"])
                self._write(old/"codex/codex_usage.json", {"tokens":{"total_tokens":23,"status":"partial"}})
                self.assertEqual(main(args), 0)
                self.assertEqual(main(args), 0)
                run.assert_called_once()
            report = json.loads((root/"batch_status.json").read_text())
            self.assertEqual((report["completed_episodes"],report["episode_count"]), (3,3))
            self.assertEqual(report["tokens"]["total_tokens"], 40)
            self.assertEqual(report["tokens"]["status"], "partial")
            self.assertEqual(first.stat().st_mtime_ns,timestamp)
            self.assertEqual(json.loads((root/"batch_plan.json").read_text()),plan)
            backup = next((root/"retry-attempts").glob("prior-*/worker-val_unseen-9.log")).parent
            self.assertEqual((backup/"worker-val_unseen-9.log").read_text(),"timeout")
            self.assertTrue((backup/"startup-attempts/val_unseen-9/codex/run_status.json").exists())
            self.assertTrue((backup/"traces/val_unseen-9/result.json").exists())
            self.assertEqual(json.loads((backup/"batch_quota.json").read_text()),{"initial":True})

    def test_simultaneous_resume_rejected_before_touching_output(self):
        with tempfile.TemporaryDirectory() as work:
            args = ["--retry-incomplete", "--output-dir", work]
            def try_again(*unused):
                with self.assertRaises(SystemExit):
                    main(args)
                return 0
            with patch("scripts.run_codex_batch.execute_batch", side_effect=try_again) as execute:
                self.assertEqual(main(args),0)
                execute.assert_called_once()

    def test_zip_dedup_and_replay_resolve_all_original_observation_ids(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "run"
            images = root / "traces/test-8/observations"
            images.mkdir(parents=True)
            rgb = np.full((12, 12, 3), 100, dtype=np.uint8)
            depth = np.full((12, 12), .6, dtype=np.float32)
            np.savez_compressed(images / "obs_000000.npz",
                                rgb=rgb, depth=depth, pitch_deg=0.0)
            shutil.copyfile(images / "obs_000000.npz", images / "obs_000001.npz")
            (images / "../episode.json").write_text('{"episode_id":"8"}')
            archive = Path(work) / "diagnostic.zip"
            manifest = pack(root, archive, frames="all")
            self.assertEqual(manifest["episodes"]["test-8"]["included_frames"], 2)
            self.assertEqual(manifest["episodes"]["test-8"]["stored_frames"], 1)
            self.assertEqual(manifest["frame_aliases"]["test-8"]["obs_000001.npz"],
                             "obs_000000.npz")
            with ZipFile(archive) as zipfile:
                names = zipfile.namelist()
                self.assertIn("run/traces/test-8/observations/obs_000000.npz", names)
                self.assertNotIn("run/traces/test-8/observations/obs_000001.npz", names)
            source = ReplaySource(archive)
            self.addCleanup(source.zip.close)
            replay = EpisodeReplay(source, "test-8")
            self.assertEqual(replay.frame("obs_000001", "rgb"),
                             replay.frame("obs_000000", "rgb"))
            self.assertEqual(replay.frame("obs_000001", "depth"),
                             replay.frame("obs_000000", "depth"))

    def test_startup_only_diagnostics_open_in_replay(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "run"
            (root / "codex").mkdir(parents=True)
            (root / "codex/codex_events.jsonl").write_text(
                '{"type":"thread.started"}\n{"type":"turn.failed"}\n')
            (root / "run_status.json").write_text('{"success":false}')
            path = Path(work) / "startup.zip"
            pack(root, path, frames="none", allow_empty=True)
            source = ReplaySource(path)
            self.addCleanup(source.zip.close)
            self.assertEqual(source.episodes(), ["codex-startup"])
            replay = EpisodeReplay(source, "codex-startup")
            self.assertEqual(replay.overview()["counts"]["codex"], 2)
            self.assertFalse(replay.failure["success"])
            self.assertEqual(replay.overview()["events"][-1]["event_type"],
                             "turn.failed")


if __name__ == "__main__":
    unittest.main()
