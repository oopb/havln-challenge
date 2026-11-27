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

from havln_agent.codex_batch import select_ids, aggregate
from havln_agent.replay_server import ReplaySource, EpisodeReplay
from scripts.pack_agent_diagnostics import pack
from scripts.run_codex_batch import (build_child_command, main, run_batch)


class CodexBatchTests(unittest.TestCase):
    def test_empty_handshake_failure_is_retried_only_after_first_wave(self):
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
                 patch("scripts.run_codex_batch.subprocess.Popen", Process), patch("scripts.run_codex_batch.subprocess.run"):
                results = run_batch(args, [("test",1),("test",2)], work)
            self.assertEqual(calls, [["1"], ["2"], ["1","--startup-retry"]])
            self.assertEqual(results["1"]["returncode"], 0)
            self.assertEqual(results["1"]["first_attempt"]["returncode"], MCP_STARTUP_RETRY)
            self.assertNotIn("first_attempt", results["2"])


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

            def summarize(*args, **kwargs):
                return SimpleNamespace(stdout=json.dumps(aggregate(root)))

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
