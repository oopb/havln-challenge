"""Run multiple independent Codex/MCP HA-VLN episodes into ONE batch output.

No Codex conversation or Habitat environment is shared across episodes.
--batch is processes per GPU (like the API runner), NOT a single shared model
session. Every result stays under --output-dir/traces/<split>-<id>, and only the
parent may create a timestamped sibling diagnostic ZIP.
"""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from havln_agent.codex_batch import planned_splits, select_episodes
from havln_agent.submission_contract import SPLITS
from havln_agent.codex_usage import (compare_rate_limits, format_quota_summary,
                                     read_rate_limits)
from scripts.run_codex_episode import ACCOUNT_RATE_LIMIT, archive_codex_run, MCP_IMPORT_PROBE, MCP_STARTUP_RETRY

HERE = Path(__file__).resolve().parent


def _docker(args, command, **options):
    return subprocess.run([args.docker_bin, "exec", "-w", "/toolkit",
                           args.container, *command], **options)


def discover_ids(args, split):
    """Read real dataset IDs once, validating Phase 2 official coverage."""
    program = (
        "import json,sys;from havln_agent.codex_batch import dataset_manifest;"
        "print(json.dumps(dataset_manifest(sys.argv[1],sys.argv[2])))"
    )
    result = _docker(args, ["python", "-c", program, args.data_root, split],
                     check=True, capture_output=True, text=True, timeout=120)
    manifest = json.loads(result.stdout)
    args.manifests = getattr(args, "manifests", {})
    args.manifests[split] = manifest
    return [int(i) for i in manifest["instructions"]]


def quota_wait_seconds(snapshot):
    limits = snapshot.get("limits", {})
    windows = limits.get("codex") or limits.get("default") or {}
    delays = [max(0, w["resets_at"] - time.time() + 1) if w.get("resets_at") else 60
              for w in windows.values() if w.get("remaining_percent") == 0]
    return max(delays, default=0)


def validate_options(parser, args):
    if args.episode_ids is not None and (args.episode_start is not None or args.episode_limit is not None):
        parser.error("--episode-ids cannot be combined with --episode-start or --episode-limit")
    if not 1 <= args.max_steps <= 500:
        parser.error("--max-steps must be in 1..500")
    if args.timeout_seconds is None:
        args.timeout_seconds = 0 if args.phase == "phase2" else 2400
    if args.timeout_seconds < 0:
        parser.error("--timeout-seconds must be nonnegative")
    if args.batch < 1:
        parser.error("--batch must be a positive number of processes per GPU")
    if not args.gpu_ids or len(set(args.gpu_ids)) != len(args.gpu_ids) or min(args.gpu_ids) < 0:
        parser.error("--gpu-ids must be distinct nonnegative integers")
    if not Path(args.output_dir).is_absolute() or args.output_dir == "/":
        parser.error("--output-dir must be an absolute container run path")
    if args.archive_dir and not Path(args.archive_dir).is_absolute():
        parser.error("--archive-dir must be an absolute container path")
    if args.phase == "phase2":
        if args.split not in (None, "test"):
            parser.error("Phase 2 supports only test")
        return ("test",)
    if args.split == "test":
        parser.error("Phase 1 supports val_seen or val_unseen")
    if args.split:
        return (args.split,)
    # Bare explicit IDs historically identify val_seen episodes.
    return ("val_seen",) if args.episode_ids is not None else SPLITS


def preflight(args):
    probes = [
        ("Codex installed", [args.codex_bin, "--version"]),
        ("Codex logged in", [args.codex_bin, "login", "status"]),
        ("Habitat MCP server", [args.docker_bin, "exec", args.container,
                               "test", "-f", "/toolkit/scripts/havln_mcp_server.py"]),
        ("Batch summarizer", [args.docker_bin, "exec", args.container,
                              "test", "-f", "/toolkit/havln_agent/codex_batch.py"]),
        ("MCP Python controller import",
         [args.docker_bin, "exec", "-w", "/toolkit", args.container,
          "python", "-c", MCP_IMPORT_PROBE]),
    ]
    storage_probe = (
        "import os,shutil,sys;from pathlib import Path;"
        "p=Path(sys.argv[1]);base=next(x for x in (p,*p.parents) if x.exists());"
        "assert base.is_dir() and os.access(str(base),os.W_OK|os.X_OK),'Output parent is not writable';"
        "print(str(base),round(shutil.disk_usage(str(base)).free/2**30),'GiB free')"
    )
    probes.append(("Output storage", [args.docker_bin, "exec", args.container,
                                      "python", "-c", storage_probe, args.output_dir]))
    for name, command in probes:
        result = subprocess.run(command, capture_output=True,
                                text=True, timeout=45, check=False)
        if result.returncode:
            raise RuntimeError(name + " failed: " +
                               (result.stderr or result.stdout)[-2400:])
        detail = " " + result.stdout.strip() if name == "Output storage" else ""
        print("PASS", name + detail, flush=True)


def reserve_output_directory(args):
    """Atomic exclusive mkdir inside the container before any paid inference."""
    program = (
        "import pathlib,sys;root=pathlib.Path(sys.argv[1]);"
        "root.parent.mkdir(parents=True,exist_ok=True);root.mkdir()"
    )
    _docker(args, ["python", "-c", program, args.output_dir],
            check=True, capture_output=True, text=True, timeout=45)


def copy_json(args, destination, payload, tempdir):
    filename = Path(tempdir) / (Path(destination).name + "-" +
                                str(time.monotonic_ns()) + ".json")
    filename.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    subprocess.run([args.docker_bin, "cp", str(filename),
                    args.container + ":" + destination + ".partial"],
                   check=True, capture_output=True, text=True, timeout=90)
    _docker(args, ["mv", "--", destination + ".partial", destination], check=True,
            capture_output=True, text=True, timeout=45)


def build_child_command(args, split, episode_id, gpu):
    instruction = getattr(args, "manifests", {}).get(split, {}).get("instructions", {}).get(str(episode_id))
    return [
        sys.executable, str(HERE / "run_codex_episode.py"),
        "--phase", args.phase, "--split", split,
        "--episode-id", str(episode_id),
        "--max-steps", str(args.max_steps),
        "--timeout-seconds", str(args.timeout_seconds),
        "--gpu-id", str(gpu), "--seed", str(args.seed),
        "--model", args.model, "--reasoning-effort", args.reasoning_effort,
        "--docker-bin", args.docker_bin, "--codex-bin", args.codex_bin,
        "--container", args.container, "--output-dir", args.output_dir,
        "--data-root", args.data_root,
        *(["--spatial-mode", args.spatial_mode] if getattr(args, "spatial_mode", "off") != "off" else []),
        *(["--rate-limit-signal", str(args.rate_signal)] if getattr(args, "rate_signal", None) else []),
        *(["--public-instruction=" + instruction] if instruction else []),
        "--batch-child", "--no-auto-archive",
    ]


def run_batch(args, episodes, tempdir):
    """Use threads only to supervise fully isolated child processes."""
    locks = {gpu: threading.BoundedSemaphore(args.batch) for gpu in args.gpu_ids}
    args.rate_signal = Path(tempdir) / "provider-rate-limit"
    processes = {}
    guard = threading.Lock()
    aborted = threading.Event()
    completed = {}

    def execute(index, episode, retry=False):
        split, episode_id = episode
        gpu = args.gpu_ids[index % len(args.gpu_ids)]
        log_name = "worker-" + split + "-" + str(episode_id) + ("-retry.log" if retry else ".log")
        local_log = Path(tempdir) / log_name
        returncode = 127
        with locks[gpu]:
            started = time.monotonic()
            if aborted.is_set():
                return dict(returncode=130, log_file=log_name,
                            gpu_id=gpu, aborted_before_start=True)
            with local_log.open("w", encoding="utf-8") as log:
                log.write("Episode " + str(episode_id) + " | GPU " + str(gpu) + "\n")
                log.flush()
                try:
                    with subprocess.Popen(
                            build_child_command(args, split, episode_id, gpu) + (["--startup-retry"] if retry else []),
                            stdout=log, stderr=subprocess.STDOUT,
                            pass_fds=getattr(args, "batch_lock_fds", ())) as process:
                        with guard:
                            processes[episode] = process
                            if aborted.is_set():
                                process.send_signal(signal.SIGINT)
                        returncode = process.wait()
                except OSError as error:
                    log.write("Unable to launch child: " + str(error) + "\n")
                finally:
                    with guard:
                        processes.pop(episode, None)
                    log.write("Worker exit: " + str(returncode) + "\n")
            try:
                subprocess.run([args.docker_bin, "cp", str(local_log),
                                args.container + ":" + args.output_dir +
                                "/" + log_name], check=True, timeout=90,
                               capture_output=True)
            except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                print("WARN: cannot save worker log for", episode_id, str(error),
                      flush=True)
            outcome = dict(returncode=returncode, log_file=log_name,
                           gpu_id=gpu, seconds=round(time.monotonic() - started, 3))
            if ((not retry or returncode == ACCOUNT_RATE_LIMIT) and not aborted.is_set() and
                    returncode not in (0, 130, -signal.SIGINT, -signal.SIGTERM)):
                if returncode == MCP_STARTUP_RETRY:
                    outcome["retry_reason"] = "incomplete"
                else:
                    try:
                        result = _docker(args, ["python", "-m", "havln_agent.codex_batch",
                                                "--output-dir", args.output_dir, "--prepare-worker-retry",
                                                split, str(episode_id)], check=True, capture_output=True,
                                         text=True, timeout=120)
                        disposition = json.loads(result.stdout)
                        outcome["retry_reason"] = disposition["reason"]
                        if "prior_trace" in disposition:
                            outcome["prior_trace"] = disposition["prior_trace"]
                    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                        outcome["retry_check_error"] = str(error)[:300]
                        print("WARN: cannot verify or preserve failed attempt:", split, episode_id, error,
                              flush=True)
            return outcome

    workers = args.batch * len(args.gpu_ids)
    print("Codex batch:", len(episodes), "episodes |", workers,
          "maximum simultaneous Codex sessions | GPU IDs:", args.gpu_ids,
          flush=True)
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        single_split = not getattr(args, "mixed_plan", False) and len({split for split, _ in episodes}) == 1
        pending = deque((i, str(ident) if single_split else f"{split}-{ident}", None)
                        for i, (split, ident) in enumerate(episodes))
        futures = {}
        delay = quota_wait_seconds(getattr(args, "quota_before", {}))
        resume_at = time.monotonic() + delay if delay else 0
        if delay:
            print(f"Account quota exhausted before launch; waiting {delay:.0f}s", flush=True)
        recovery = bool(delay)
        probe = None
        backoff = 60
        def pause_for_limit():
            nonlocal backoff, resume_at, recovery
            recovery = True
            if not resume_at:
                delay = max(backoff, quota_wait_seconds(read_rate_limits(args.codex_bin)))
                resume_at = time.monotonic() + delay
                backoff = min(900, 2 * backoff)
                print(f"Account rate limit; pausing new sessions for {delay:.0f}s", flush=True)

        try:
            while pending or futures:
                if args.rate_signal.exists():
                    args.rate_signal.unlink()
                    pause_for_limit()
                if pending and resume_at and time.monotonic() >= resume_at:
                    delay = quota_wait_seconds(read_rate_limits(args.codex_bin))
                    resume_at = time.monotonic() + delay if delay else 0
                    if delay:
                        print(f"Account quota still exhausted; waiting {delay:.0f}s", flush=True)
                while pending and len(futures) < workers and not resume_at:
                    if recovery and probe is not None:
                        break
                    index, ident, first = pending.popleft()
                    future = executor.submit(execute, index, episodes[index], first is not None)
                    futures[future] = (index, ident, first)
                    if recovery:
                        probe = future
                        break
                timeout = max(0, resume_at - time.monotonic()) if pending and resume_at else None
                if not futures:
                    time.sleep(timeout)
                    continue
                wait_for = min(timeout, 5) if timeout is not None else (5 if pending else None)
                finished, _ = wait(futures, timeout=wait_for, return_when=FIRST_COMPLETED)
                for future in finished:
                    index, ident, first = futures.pop(future)
                    try:
                        outcome = future.result()
                    except Exception as error:
                        outcome = dict(returncode=127, error=str(error)[:300])
                    limited = outcome["returncode"] == ACCOUNT_RATE_LIMIT
                    if future is probe:
                        probe = None
                        if outcome["returncode"] == 0 and not resume_at:
                            recovery = False
                            backoff = 60
                    if limited:
                        # In-flight workers finish normally; account throttling has no retry cap.
                        pause_for_limit()
                        if outcome.get("retry_reason") == "incomplete":
                            pending.appendleft((index, ident, first))
                            continue
                        if outcome.get("retry_reason") == "valid_export":
                            outcome["returncode"] = 0
                    if first is None and outcome.get("retry_reason") == "incomplete":
                        pending.append((index, ident, outcome))
                        print("Episode", ident, ": incomplete attempt queued for retry", flush=True)
                    else:
                        if first is not None:
                            outcome["first_attempt"] = first
                        completed[ident] = outcome
                        label = "OK" if outcome["returncode"] == 0 else "FAILED"
                        if outcome.get("retry_reason") == "step_budget_exhausted":
                            label += " (action budget exhausted)"
                        print("Episode", ident, ": retry" if first else ":", label,
                              "|", len(completed), "/", len(episodes),
                              "| GPU", outcome.get("gpu_id"), flush=True)
        except KeyboardInterrupt:
            aborted.set()
            for _, ident, _ in pending:
                completed[ident] = dict(returncode=130, cancelled=True)
            print("Interrupt received: stopping active Codex episode processes...",
                  file=sys.stderr, flush=True)
            for future in futures:
                future.cancel()
            with guard:
                live = list(processes.values())
            # SIGINT is delivered to the Python child, which in turn
            # terminates its independent Codex + docker exec process group.
            for process in live:
                if process.poll() is None:
                    try:
                        process.send_signal(signal.SIGINT)
                    except ProcessLookupError:
                        pass
            for future, (_, ident, first) in futures.items():
                if future.cancelled():
                    completed[str(ident)] = dict(returncode=130, cancelled=True)
                else:
                    try:
                        completed[str(ident)] = future.result(timeout=30)
                    except Exception:
                        completed[str(ident)] = dict(returncode=130,
                                                     interrupted=True)
                if first is not None:
                    completed[ident]["first_attempt"] = first
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("phase1", "phase2"), default="phase2")
    parser.add_argument("--split", choices=("test", "val_seen", "val_unseen"),
                        help="Phase 1 samples both validation splits by default; bare --episode-ids use val_seen")
    parser.add_argument("--episode-start", type=int,
                        help="Inclusive ORIGINAL dataset episode ID for range selection (default: 1)")
    parser.add_argument("--episode-limit", type=int,
                        help="Number of episodes for sequential or random selection (default: 1)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--random-episodes", action="store_true",
                           help="Sample without replacement across eligible (split, ID) pairs")
    selection.add_argument("--episode-ids", type=int, nargs="+", action="extend", metavar="ID",
                           help="Evaluate exactly these original IDs from the selected split, in list order")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random selection seed and Habitat seed")
    parser.add_argument("--batch", type=int, default=1,
                        help="Concurrent Codex/Habitat subprocesses PER GPU")
    parser.add_argument("--spatial-mode", choices=("off","baseline","passive","active"), default="off")
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=int, help="Per-session deadline, 0 for unlimited (Phase 2 default)")
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--reasoning-effort", default="medium",
                        choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--container", default="havln-phase2")
    parser.add_argument("--codex-bin", default="codex")
    parser.add_argument("--docker-bin", default="docker")
    parser.add_argument("--data-root", default="/data/havln2",
                        help="Dataset location INSIDE container")
    parser.add_argument("--output-dir", required=True,
                        help="Absolute container run root; use an existing batch with --retry-incomplete")
    parser.add_argument("--archive-dir", default=None,
                        help="Container archive root (default: output-dir sibling diagnostic-archives)")
    parser.add_argument("--archive-frames",
                        choices=("auto", "all", "critical", "none"),
                        default="auto",
                        help="auto: all for one episode, critical for multiple")
    parser.add_argument("--no-auto-archive", action="store_true",
                        help="Keep raw run files without creating a diagnostic ZIP")
    parser.add_argument("--retry-incomplete", action="store_true",
                        help="Reuse the saved batch plan and rerun unfinished episodes with action budget remaining")
    parser.add_argument("--preflight", action="store_true",
                        help="Check prerequisites and episode selection only; no paid model calls")
    args = parser.parse_args(argv)
    if args.retry_incomplete:
        # Distinguish omitted options from explicit settings in the original command.
        parser.set_defaults(phase=None, model=None, reasoning_effort=None, seed=None,
                            max_steps=None, spatial_mode=None, batch=None, gpu_ids=None,
                            timeout_seconds=None, data_root=None, no_auto_archive=None)
        args = parser.parse_args(argv)
    if not Path(args.output_dir).is_absolute() or args.output_dir == "/":
        parser.error("--output-dir must be an absolute container run path")
    try:
        if args.preflight:
            return execute_batch(parser, args)
        # Host owns the scheduler; inherit its advisory lock in running child
        # supervisors so a killed parent cannot race their still-live episodes.
        identity = args.container + ":" + os.path.normpath(args.output_dir)
        digest = hashlib.sha256(identity.encode()).hexdigest()
        lock_path = Path(tempfile.gettempdir()) / ("havln-batch-%s-%s.lock" % (os.getuid(), digest))
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("Another batch is already running in this output directory")
            args.batch_lock_fds = (lock.fileno(),)
            return execute_batch(parser, args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(getattr(error, "stderr", "") or error)[-1600:])


def retry_info(args, prepare=False):
    result = _docker(args, ["python", "-m", "havln_agent.codex_batch", "--output-dir", args.output_dir,
                            "--prepare-retry" if prepare else "--inspect-retry"],
                     check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def restore_options(parser, args, plan):
    splits = planned_splits(plan)
    for key, saved in (("phase", plan["phase"]), ("seed", plan["selection_seed"]),
                       ("model", plan["model"]), ("reasoning_effort", plan["reasoning_effort"]),
                       ("max_steps", plan["max_steps"]), ("spatial_mode", plan.get("spatial_mode", "off"))):
        if getattr(args, key) not in (None, saved):
            parser.error("--%s conflicts with the saved batch plan" % key.replace("_", "-"))
        setattr(args, key, saved)
    if ((args.split and list(splits) != [args.split])
            or (args.episode_ids is not None and
                (len(splits) != 1 or args.episode_ids != list(map(int, next(iter(splits.values()))))))
            or (args.random_episodes and not plan.get("random_episodes"))
            or (args.episode_start is not None and args.episode_start != plan.get("episode_start"))
            or (args.episode_limit is not None and args.episode_limit != plan.get("episode_limit"))):
        parser.error("Episode selection conflicts with the saved batch plan")
    for key, saved in (("batch", plan["batch_per_gpu"]), ("gpu_ids", plan["gpu_ids"]),
                       ("timeout_seconds", plan.get("timeout_seconds", 2400)),
                       ("no_auto_archive", not plan.get("auto_archive", True)),
                       ("data_root", plan.get("data_root", "/data/havln2"))):
        if getattr(args, key) is None:
            setattr(args, key, saved)
    if "data_root" in plan and args.data_root != plan["data_root"]:
        parser.error("--data-root conflicts with the saved batch plan")
    args.mixed_plan = len(splits) > 1
    validate_options(parser, args)


def execute_batch(parser, args):
    if args.retry_incomplete:
        state = retry_info(args)
        plan = state["plan"]
        restore_options(parser, args, plan)
        selected = [tuple(e) for e in state["pending"]]
        count = sum(len(ids) for ids in planned_splits(plan).values())
        pending = {split:[i for s,i in selected if s == split] for split in planned_splits(plan)}
        exhausted = state["exhausted"]
        print("Retry incomplete | valid exports:", count-len(selected)-len(exhausted),
              "| exhausted without export:", len(exhausted), "| pending:", len(selected),
              "| IDs by split:", pending, flush=True)
        if not selected and state["finalized"]:
            print("Batch already complete | valid action exports:", count, "/", count)
            return 0
        if selected:
            preflight(args)
            for split, digest in plan.get("dataset_sha256", {}).items():
                discover_ids(args, split)
                if args.manifests[split]["sha256"] != digest:
                    parser.error("Dataset changed since the batch started: " + split)
    else:
        splits = validate_options(parser, args)
        preflight(args)
        candidates = {split: discover_ids(args, split) for split in splits}
        selected = select_episodes(candidates, args.episode_start, args.episode_limit,
                                   args.random_episodes, args.seed, episode_ids=args.episode_ids)
        mode = "explicit" if args.episode_ids is not None else "random" if args.random_episodes else "sequential"
        by_split = {}
        for split, ident in selected:
            by_split.setdefault(split, []).append(ident)
        eligible_counts = {split: sum(int(i) >= (args.episode_start or 1) for i in ids)
                           for split, ids in candidates.items()}
        print("Candidate episodes:", eligible_counts, flush=True)
        print("Episode selection:", mode, "| count:", len(selected), "| IDs by split:", by_split, flush=True)
        plan = {
            "architecture": "codex_batch_v1",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "phase": args.phase, "selected_ids_by_split": by_split,
            "candidate_counts_by_split": eligible_counts,
            "dataset_sha256": {s: m["sha256"] for s, m in getattr(args, "manifests", {}).items()},
            "selection_mode": mode,
            "episode_start": None if mode == "explicit" else (args.episode_start or 1),
            "episode_limit": len(selected),
            "random_episodes": args.random_episodes,
            "selection_seed": args.seed,
            "batch_per_gpu": args.batch, "requested_batch_per_gpu": args.batch,
            "spatial_mode": args.spatial_mode, "gpu_ids": args.gpu_ids,
            "max_steps": args.max_steps, "model": args.model,
            "timeout_seconds": args.timeout_seconds, "data_root": args.data_root,
            "reasoning_effort": args.reasoning_effort,
            "auto_archive": not args.no_auto_archive,
        }
        if len(by_split) == 1:
            split, ids = next(iter(by_split.items()))
            plan.update(split=split, selected_episode_ids=ids)
    if args.preflight:
        return 0

    with tempfile.TemporaryDirectory(prefix="havln-codex-batch-") as tempdir:
        worker_results = {}
        if args.retry_incomplete:
            if selected:
                state = retry_info(args, prepare=True)
            selected = [tuple(e) for e in state["pending"]]
            worker_results = state["workers"]
        else:
            reserve_output_directory(args)
            copy_json(args, args.output_dir + "/batch_plan.json", plan, tempdir)
        quota = {}
        if selected:
            copy_json(args, args.output_dir + "/run_status.json",
                      {"agent_path": "codex_batch_v1", "success": False,
                       "status": "in_progress", "official_submission": False}, tempdir)
            before = read_rate_limits(args.codex_bin)
            args.quota_before = before
            try:
                worker_results.update(run_batch(args, selected, tempdir))
            finally:
                after = read_rate_limits(args.codex_bin)
                quota = {"before": before, "after": after,
                         "delta": compare_rate_limits(before, after),
                         "note": ("Account-wide overlapping batch window; "
                                  "never sum individual workers' rate limit deltas.")}
                copy_json(args, args.output_dir + "/batch_quota.json", quota, tempdir)
                copy_json(args, args.output_dir + "/batch_worker_results.json",
                          {"episodes": worker_results}, tempdir)
        elif args.retry_incomplete:
            copy_json(args, args.output_dir + "/batch_worker_results.json", {"episodes": worker_results}, tempdir)

        summary = None
        try:
            result = _docker(args, ["python", "-m", "havln_agent.codex_batch",
                                   "--output-dir", args.output_dir],
                             check=True, capture_output=True, text=True)
            summary = json.loads(result.stdout)
        except (OSError, ValueError, subprocess.CalledProcessError,
                subprocess.TimeoutExpired) as error:
            print("ERROR: batch aggregation failed:", error, file=sys.stderr)
        archive = None
        if not args.no_auto_archive:
            archive_frames = (("all" if sum(map(len, planned_splits(plan).values())) == 1 else "critical")
                              if args.archive_frames == "auto" else args.archive_frames)
            archive_args = argparse.Namespace(
                docker_bin=args.docker_bin, container=args.container,
                output_dir=args.output_dir, archive_frames=archive_frames,
                archive_dir=args.archive_dir)
            try:
                archive = archive_codex_run(archive_args)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError,
                    subprocess.TimeoutExpired) as error:
                print("ERROR: diagnostic archive failed:", error, file=sys.stderr)
        print("Run output:", args.output_dir)
        print("Diagnostic ZIP:", archive if archive else
              ("disabled" if args.no_auto_archive else "FAILED"))
        if summary:
            print("Episode results:", summary["completed_episodes"], "/",
                  summary["episode_count"], "valid action exports")
            print("Codex total tokens:", summary["tokens"]["total_tokens"],
                  "| status:", summary["tokens"]["status"])
        for line in format_quota_summary(quota) if quota else ():
            print(line)
        return 0 if summary and summary["success"] and (
            args.no_auto_archive or archive) else 2


if __name__ == "__main__":
    sys.exit(main())
