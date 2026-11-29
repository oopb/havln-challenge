"""Stdlib-only batch selection, consolidation and legal diagnostic exports.

This module runs inside the Habitat container AFTER independent Codex workers
exit. It never opens Habitat or calls a model. The batch root owns one manifest,
one aggregate status and at most one external diagnostic ZIP.
"""
import argparse
import gzip
import json
from pathlib import Path
import random
import shutil
import tempfile

from .submission_contract import ACTIONS, atomic_json, check_rows, sha256
from .simulator_evaluation import publish_run_metrics

PHASE2_EPISODES = 3408


def select_ids(ids, episode_start=None, episode_limit=None, random_episodes=False, seed=0,
               *, episode_ids=None):
    selected = select_episodes({"": ids}, episode_start, episode_limit, random_episodes, seed,
                               episode_ids=episode_ids)
    return [ident for _, ident in selected]


def select_episodes(candidates, episode_start=None, episode_limit=None, random_episodes=False,
                    seed=0, *, episode_ids=None):
    """Sample original (split, ID) pairs; ID bounds apply within each split."""
    available = sorted((split, int(n)) for split, ids in candidates.items() for n in ids)
    if len(available) != len(set(available)):
        raise ValueError("Dataset contains duplicate episode IDs")
    if episode_ids is not None:
        if random_episodes or episode_start is not None or episode_limit is not None:
            raise ValueError("--episode-ids cannot be combined with range or random selection")
        if not episode_ids or any(type(n) is not int or n < 1 for n in episode_ids):
            raise ValueError("--episode-ids requires positive original dataset IDs")
        if len(set(episode_ids)) != len(episode_ids):
            raise ValueError("--episode-ids contains duplicate IDs")
        if len(candidates) != 1:
            raise ValueError("Explicit episode IDs require one split")
        split = next(iter(candidates))
        requested = [(split, ident) for ident in episode_ids]
        missing = sorted(n for _, n in set(requested).difference(available))
        if missing:
            raise ValueError("Episode IDs absent from the selected split: " + ", ".join(map(str, missing)))
        return requested
    episode_start = 1 if episode_start is None else episode_start
    episode_limit = 1 if episode_limit is None else episode_limit
    if type(episode_start) is not int or episode_start < 1:
        raise ValueError("episode-start must be a positive original ID")
    if type(episode_limit) is not int or episode_limit < 1:
        raise ValueError("episode-limit must be a positive integer")
    available = [episode for episode in available if episode[1] >= episode_start]
    if episode_limit > len(available):
        raise ValueError("Requested episodes exceed available IDs from episode-start")
    if random_episodes:
        return sorted(random.Random(seed).sample(available, episode_limit))
    return available[:episode_limit]


def dataset_manifest(data_root, split):
    if split not in ("test", "val_seen", "val_unseen"):
        raise ValueError("unsupported split")
    path = Path(data_root) / "HA-R2R" / split / (split + ".json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as reader:
        episodes = json.load(reader)["episodes"]
    ids = [int(episode["episode_id"]) for episode in episodes]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate episode ids in dataset")
    if split == "test" and set(ids) != set(range(1, PHASE2_EPISODES + 1)):
        raise ValueError("Phase 2 test IDs must be exactly 1..3408")
    instructions = {str(i): ep["instruction"]["instruction_text"] for i, ep in zip(ids, episodes)}
    if any(not isinstance(v, str) or not v.strip() for v in instructions.values()):
        raise ValueError("Empty or invalid public instruction")
    return {"instructions": instructions, "sha256": sha256(path)}


def dataset_ids(data_root, split):
    return [int(i) for i in dataset_manifest(data_root, split)["instructions"]]


def _load(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def planned_splits(plan):
    if "selected_ids_by_split" in plan:
        return plan["selected_ids_by_split"]
    return {plan["split"]: plan["selected_episode_ids"]}


def completed_row(trace, episode_id, summary):
    row = _load(trace / "result.json").get("row")
    if (summary.get("completed") is not True or not isinstance(row, dict)
            or row.get("episode_id") != episode_id or not isinstance(row.get("actions"), list)):
        return None
    try:
        check_rows([row], [episode_id])
    except (ValueError, TypeError):
        return None
    return row


def retry_disposition(trace, ident, max_steps):
    """Classify from durable evaluation evidence, independent of navigation score."""
    summary = _load(trace / "summary.json")
    if completed_row(trace, ident, summary) is not None:
        return "valid_export"
    if summary.get("stop_reason") in ("action_budget_exhausted", "budget_guard_stop"):
        return "step_budget_exhausted"
    if type(max_steps) is not int or not 1 <= max_steps <= 500:
        raise ValueError("Invalid max_steps in batch plan")
    if type(summary.get("steps")) is int and summary["steps"] >= max_steps:
        return "step_budget_exhausted"
    # A worker can exit between its last atomic action and writing the summary.
    steps = trace / "steps.jsonl"
    if steps.is_file():
        with steps.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(row, dict) and type(row.get("step")) is int
                        and row["step"] >= max_steps - 1 and row.get("action") in ACTIONS):
                    return "step_budget_exhausted"
    return "incomplete"


def attempt_backup(root):
    parent = root / "retry-attempts"
    parent.mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="prior-", dir=str(parent)))
    backup.chmod(parent.stat().st_mode & 0o777)
    return backup


def prepare_worker_retry(root, split, ident):
    plan = _load(root / "batch_plan.json")
    if int(ident) not in map(int, planned_splits(plan).get(split, [])):
        raise ValueError("Episode outside the batch plan")
    trace = root / "traces" / (split + "-" + ident)
    reason = retry_disposition(trace, ident, plan["max_steps"])
    result = {"reason": reason}
    if reason == "incomplete" and trace.exists():
        backup = attempt_backup(root) / "traces" / trace.name
        backup.parent.mkdir()
        trace.rename(backup)
        if _load(backup / "codex/run_status.json").get("rate_limited"):
            for suffix in (".log", "-retry.log"):
                log = root / ("worker-" + trace.name + suffix)
                if log.is_file():
                    shutil.copy2(log, backup.parents[1] / log.name)
        result["prior_trace"] = str(backup.relative_to(root))
    return result


def retry_state(root, prepare=False):
    """Read the original selection. Move only incomplete attempts aside before running."""
    root = Path(root)
    plan = _load(root / "batch_plan.json")
    if plan.get("architecture") != "codex_batch_v1":
        raise ValueError("Missing or invalid Codex batch_plan.json")
    splits = planned_splits(plan)
    workers = _load(root / "batch_worker_results.json").get("episodes", {})
    pending = []
    exhausted = []
    if plan.get("phase") not in ("phase1", "phase2"):
        raise ValueError("Invalid phase in batch_plan.json")
    allowed = ("test",) if plan["phase"] == "phase2" else ("val_seen", "val_unseen")
    for split, ids in splits.items():
        if split not in allowed or not ids or len({int(i) for i in ids}) != len(ids):
            raise ValueError("Invalid split or episode selection in batch_plan.json")
        for i in ids:
            ident = str(int(i))
            trace = root / "traces" / (split + "-" + ident)
            if "timeout_seconds" not in plan:
                limit = _load(trace / "codex/run_status.json").get("wall_time_limit_seconds")
                if type(limit) is int and limit >= 0:
                    plan["timeout_seconds"] = limit
            key = ident if len(splits) == 1 else trace.name
            disposition = retry_disposition(trace, ident, plan["max_steps"])
            if disposition == "step_budget_exhausted":
                exhausted.append((split, int(ident)))
            elif disposition == "incomplete":
                pending.append((split, int(ident)))
                workers.pop(key, None)
            elif key not in workers:
                # A host interruption can lose the batch receipt after an episode
                # finished. Keep the verified export and its actual CLI receipt.
                status = _load(trace / "codex/run_status.json")
                workers[key] = {"returncode": 0 if status.get("rate_limited") else status.get("codex_exit_code"),
                                "source": "episode_receipt", "export_valid": True}
    if not splits:
        raise ValueError("Empty batch plan")
    if prepare and pending:
        backup = attempt_backup(root)
        for name in ("batch_worker_results.json", "batch_quota.json", "run_status.json",
                     "batch_status.json", "codex_usage.json", "score_metrics.json"):
            if (root/name).is_file():
                shutil.copy2(root/name, backup/name)
        for split, i in pending:
            name = "%s-%s" % (split, i)
            for rel in (Path("traces")/name, Path("startup-attempts")/name,
                        Path("worker-" + name + ".log"), Path("worker-" + name + "-retry.log")):
                if (root/rel).exists():
                    (backup/rel).parent.mkdir(exist_ok=True)
                    (root/rel).rename(backup/rel)
        # Persist the retained receipts now. A second interruption must not
        # associate an old failure code with a new valid export.
        atomic_json(root / "batch_worker_results.json", {"episodes": workers})
    final = _load(root/"run_status.json")
    finalized = (final.get("success") is True and final.get("completed_episodes")
                 == sum(len(ids) for ids in splits.values()) and (root/"batch_status.json").is_file())
    return {"plan": plan, "pending": pending, "exhausted": exhausted, "workers": workers, "finalized": finalized}


def attempt_usage(trace, archives):
    receipts = [p/"codex/codex_usage.json" for p in archives if p.is_dir()]
    usage = _load(trace/"codex/codex_usage.json").get("tokens") or {}
    if not receipts:
        return usage
    attempts = [usage] + [_load(p).get("tokens") or {} for p in receipts]
    combined = {}
    for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens", "total_tokens"):
        known = [a[key] for a in attempts if type(a.get(key)) is int and a[key] >= 0]
        combined[key] = sum(known) if known else None
    # An incomplete receipt can have a known subtotal.
    complete = all(a.get("status") == "complete" and
                   all(type(a.get(k)) is int and a[k] >= 0 for k in combined) for a in attempts)
    combined["status"] = "complete" if complete else "partial"
    return combined


def aggregate(root):
    """Aggregate all requested workers without fabricating missing consumption.

    Never sum overlapping account quota windows: only the host batch runner
    has reliable non-overlapping before/after snapshots.
    """
    root = Path(root)
    plan = _load(root / "batch_plan.json")
    worker_data = _load(root / "batch_worker_results.json")
    if plan.get("architecture") != "codex_batch_v1":
        raise ValueError("Missing or invalid batch plan")
    expected = {split: [str(int(i)) for i in ids] for split, ids in planned_splits(plan).items()}
    if not expected or any(not ids or len(ids) != len(set(ids)) for ids in expected.values()):
        raise ValueError("Missing or duplicate selected episode IDs")
    worker_results = worker_data.get("episodes") or {}
    rows = {split: [] for split in expected}
    episodes = []
    total = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0,
                 reasoning_output_tokens=0, total_tokens=0)
    token_missing = False
    token_partial = False
    worker_errors = False
    tasks = [(split, ident) for split, ids in expected.items() for ident in ids]
    archived_traces = {}
    for prior in (root / "retry-attempts").glob("prior-*"):
        for layer in ("traces", "startup-attempts"):
            for path in (prior / layer).glob("*"):
                archived_traces.setdefault(path.name, []).append(path)
    for split, episode_id in tasks:
        path = root / "traces" / (split + "-" + episode_id)
        status = _load(path / "codex" / "run_status.json")
        previous = archived_traces.get(path.name, [])
        usage = attempt_usage(path, previous + [root/"startup-attempts"/path.name])
        summary = _load(path / "summary.json")
        worker = worker_results.get(episode_id if len(expected) == 1 else split + "-" + episode_id, {})
        row = completed_row(path, episode_id, summary)
        valid = row is not None
        verified_without_receipt = (worker.get("source") == "episode_receipt" and
                                    worker.get("returncode") is None and valid)
        if worker.get("returncode") != 0 and not verified_without_receipt:
            worker_errors = True
        if valid:
            rows[split].append(row)
        numbers = {key: usage.get(key) for key in total}
        complete_token = (usage.get("status") == "complete" and
                          all(type(value) is int and value >= 0 for value in numbers.values()))
        if not complete_token:
            token_partial = True
        for key, value in numbers.items():
            if type(value) is int and value >= 0:
                total[key] += value
            else:
                token_missing = True
        episodes.append(dict(split=split, episode_id=episode_id,
                             worker_exit_code=worker.get("returncode"),
                             codex_exit_code=status.get("codex_exit_code"),
                             completed=valid, habitat_summary=summary or None,
                             token_status=usage.get("status", "unavailable"),
                             total_tokens=usage.get("total_tokens"),
                             worker_log=worker.get("log_file")))
    completed = sum(len(split_rows) for split_rows in rows.values())
    all_valid = completed == len(tasks)
    tokens = {
        "status": ("unavailable" if token_missing and not any(
            e.get("total_tokens") is not None for e in episodes) else
                   "partial" if token_partial or token_missing else "complete"),
        **{key: (None if token_missing and not any(
            e.get("total_tokens") is not None for e in episodes) else value)
           for key, value in total.items()},
        "note": ("Totals cover available per-episode turn.completed records; "
                 "missing/incomplete sessions are not assumed to consume zero. "
                 "Cached input is included in input_tokens."),
    }
    summary = dict(
        schema_version=1, architecture="codex_batch_v1", phase=plan["phase"],
        selected_ids_by_split=expected, episode_count=len(tasks),
        completed_episodes=completed, failed_episodes=len(tasks) - completed,
        worker_errors=worker_errors, success=all_valid and not worker_errors,
        official_submission=False, episodes=episodes, tokens=tokens,
        archive_requested=plan.get("auto_archive", True))
    if len(expected) == 1:
        split, ids = next(iter(expected.items()))
        summary.update(split=split, selected_episode_ids=ids)
    atomic_json(root / "batch_status.json", summary)
    atomic_json(root / "run_status.json", {
        "agent_path": "codex_batch_v1", "success": summary["success"],
        "completed_episodes": completed, "selected_episodes": len(tasks),
        "official_submission": False})
    atomic_json(root / "codex_usage.json", {
        "schema_version": 1, "scope": "batch", "selected_episodes": len(tasks),
        "tokens": tokens, "quota": _load(root / "batch_quota.json")})
    # Diagnostic rows are valid but PARTIAL runs are not official submissions.
    for split, split_rows in rows.items():
        if split_rows:
            atomic_json(root / (split + ".diagnostic.json"), {
                "format_version": 1, "split": split, "episodes": split_rows,
                "selected_ids": expected[split], "partial": len(split_rows) != len(expected[split]),
                "not_an_official_submission": True})
    failed = {split: [] for split in expected}
    for episode in episodes:
        if not episode["completed"]:
            failed[episode["split"]].append(episode["episode_id"])
    measured = publish_run_metrics(root, expected, failed)
    entries = measured["splits"].values()
    summary["simulator_metrics"] = dict(
        fully_scored=sum(entry["fully_scored_episodes"] for entry in entries),
        captured_complete=sum(entry["captured_complete"] for entry in entries),
        source="actual_live_habitat_measurements",
        official=False)
    atomic_json(root / "batch_status.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect-retry", action="store_true")
    mode.add_argument("--prepare-retry", action="store_true")
    mode.add_argument("--prepare-worker-retry", nargs=2, metavar=("SPLIT", "ID"))
    args = parser.parse_args()
    if args.prepare_worker_retry:
        split, ident = args.prepare_worker_retry
        print(json.dumps(prepare_worker_retry(args.output_dir, split, str(int(ident)))))
        return
    result = (retry_state(args.output_dir, prepare=args.prepare_retry)
              if args.inspect_retry or args.prepare_retry else aggregate(args.output_dir))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
