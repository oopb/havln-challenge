"""Launch one fresh Codex CLI session against one fresh Habitat MCP episode.

Host-side script; requires codex, Docker access and the existing havln-phase2
container. It does not change the cloud/hybrid API agent configuration.
"""
import argparse
from datetime import datetime, timezone
import json
import os
import re
import shlex
import signal
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time

# Executing this script by path does not always place the checkout root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from havln_agent.codex_usage import (compare_rate_limits, format_quota_summary, read_rate_limits,
                                     summarize_token_usage)


RATE_EVENT = re.compile(rb'\s*\{\s*"type"\s*:\s*"(?:error|turn\.failed)"')
MCP_STARTUP_RETRY = 75
ACCOUNT_RATE_LIMIT = 76
RATE_LIMIT_ERROR = re.compile(
    r"usage.limit.(?:reached|exceeded)|(?:hit|reached) your usage limit|rate.limit(?:ed|.exceeded|.reached)"
    r"|quota.exceeded|too many requests|\b(?:http(?: status)?|status(?: code)?|unexpected status)[: =]+429\b"
    r"|\b(?:usageLimitExceeded|rateLimitExceeded|usage_limit_reached)\b"
    r"|['\"](?:status|status_code|code)['\"]:\s*['\"]?429\b", re.I)


PROMPT = """You are the sole navigation agent for ONE HA-VLN episode. Reach the instructed destination without collisions. Use only havln.observe and havln.step. Begin with observe.

Issue one tool call at a time. Use observe() in place, or pass TURN/LOOK actions to observe. Use step for MOVE_FORWARD and final STOP.

Both observe and step return RGB and matching Depth. Inspect the final frame from step directly. Use observe() again for a changed view, a moving person, or a missing image. Identify landmarks, furniture and people in RGB. Check the next step’s full body width in current Depth. Dark is near, bright is far, magenta=invalid. Check left and right clearance, the nearest corner, and the floor ahead. near_body_risk locates the obstacle. realign_side names the crowded side. swept_clearance_m is the predicted gap to the moving body (negative means overlap). For tight_clearance, realign toward the passage centre. If current RGB-D confirms the right edge is tight and the centre lies to your left, turn left; mirror this for a tight left edge. Use the view returned by the turn to check the new line. Missing or invalid Depth leaves the affected clearance unknown.

On confirmed open straights, favor longer MOVE_FORWARD batches ending before turns, branches or counted landmarks. End the batch before a narrow doorway, stairs, furniture or people. If a turn is needed, turn in place and check both returned images at the new heading. For historical_occupancy, check the indicated side in current RGB-D. Use turn_right_deg (negative = left) if it leads toward the instructed passage centre. For turn_to_inspect, turn in place and check the new approach and both flanks in RGB-D before moving. For see_step_inspection, inspect the indicated edge using the requested view. For mapped_height_edge, check where the next step will land. For a current obstacle or mapped_clearance_margin, turn toward the centre of the usable passage on the instructed route before the next forward. A missing warning gives no clearance assurance. If forward_blocked_by_depth appears, or RGB-D shows an obstacle leaving too little room for the body, realign or take a wider route. Never squeeze through to test the gap, even without a warning. If forward_clearance_unknown appears, inspect the uncertain area from a useful view before advancing. If unverified_side persists after a low view, realign. At recent_tight_edge, recheck that flank in current RGB-D. At an occluded_side, inspect the hidden flank and re-centre before advancing.

step_inspection identifies the region to inspect. When look_down_from_level is supplied, use that many LOOK_DOWN actions from level in one observe call. If that view leaves the region hidden, choose a different approach position. Without a requested count, for an unclear near edge or look_down_for_clearance, LOOK_DOWN once and inspect the returned low RGB-D view. Look down again only if it can reveal missing evidence. Restore pitch to 0 with matching LOOK_UP actions, then inspect the returned level view before moving. For CHECK_LOW_CLEARANCE (margin_only), inspect from below or realign. Reuse low-view evidence only while the base stays in place facing the same direction. Every forward step or left/right turn invalidates it.

Use motion_hint after a stall. Do not repeatedly retry a stalled direction. At REVIEW_STALLED_SWEEP, change your approach position to take a wider line. Retry the original line if you see the obstruction move clear. After an unlocalized slide inspect both flanks.

After turns, re-centre early and aim down the usable passage. While still several steps outside a doorway or furniture gap, move to a clear staging position facing its middle. Align with the passage centerline or parallel to the furniture edge. For check_approach, check the nearer edge and stage toward the measured middle while still outside. Check both sides in Depth before entry. Do not cut diagonally across a doorway, narrow gap, or furniture corner. Leave side clearance and keep your heading until the whole body has cleared the corner or door frame. In tight areas, take one MOVE_FORWARD, then inspect the returned frame. People can move between views. When passing close, supply their person_box from current RGB. If limbs cross your next step or disappear at its near edge, choose a wider line. Keep a safe gap and keep moving when clear.

Follow the instruction in order. When a view clearly confirms a new route landmark, crossing or final position, include one short evidence note on your next observe or step call. Tie the visible cue to your position and the route segment it confirms. Omit guesses and repeated cues. At similar openings, identify the specified landmark from the approach before committing to its turn. Seeing the destination across a room confirms its identity. Approach until the instructed stopping relation also holds, then STOP from that stance. Follow landmarks in order. After a detour, use the last confirmed landmark to resume the unfinished segment toward the next unverified landmark. Interpret left/right at the place specified in the route. At a fork, use short turn batches to compare openings before entering. Count repeated landmarks from the specified end. Verify the qualifier, approach direction and preceding route transition before accepting a similar landmark. An inconclusive side look leaves the route direction unchanged. If ROUTE_RECHECK appears, prior_travel_bearing_deg gives the measured direction of prior travel (right positive). commanded_turn_from_prior_deg records only turns issued since that heading. Check the view and continue on the prior line while it fits the instruction. Return to the last confirmed junction if the expected landmark is still missing after checking the route ahead.

End a forward batch before the requested crossing or stopping position. Compare views one step at a time until the position first matches. At a plausible endpoint, check the required stopping position from your current stance. Once the final movement and position are confirmed, stop there even if optional scenery or activities differ. If asked to stop atop the final set of stairs, verify you have crossed that set and are on its top landing. An earlier landing is insufficient.

While done is false, continue via tools. If blocked before arrival, seek a different safe approach or return to the last junction. For a moving obstruction, reobserve to see whether the gap has changed. End an incomplete attempt only if no safe alternative can be verified within the remaining actions. If the last movement changed your stopping position, inspect it before claiming arrival. Execute STOP and wait for done=true before reporting the outcome. Include an evidence field in the final report giving the observed stopping cue and position, or null if unconfirmed.

Use only current-episode evidence. Do not access shell, files, hidden simulator state, or reference trajectories.
"""

START_PROMPT = "Begin navigation by calling havln.observe()."

# Probe the actual container-side controller before starting paid Codex inference.
MCP_IMPORT_PROBE = ("import sys; "
                    "from havln_agent.codex_episode import CodexEpisode; "
                    "print('MCP controller import OK, Python', sys.version.split()[0])")


def require_mcp_runtime(args):
    """Fail before inference with the real Habitat container import traceback."""
    command = [args.docker_bin, "exec", "-w", "/toolkit", args.container,
               "python", "-c", MCP_IMPORT_PROBE]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=45, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("Cannot run MCP import probe: " + str(error)) from error
    if result.returncode != 0:
        raise RuntimeError(
            "Habitat MCP Python import failed inside container; check installed "
            "versions and source mount:\\n" +
            (result.stderr or result.stdout or "No stderr returned")[-2400:])
    return result.stdout.strip()


def load_episode_instruction(args, split):
    """Read only the public dataset instruction before launching Codex."""
    program = (
        "import gzip,json,sys;"
        "p=sys.argv[1]+'/HA-R2R/'+sys.argv[2]+'/'+sys.argv[2]+'.json.gz';"
        "rows=json.load(gzip.open(p,'rt',encoding='utf-8'))['episodes'];"
        "matches=[e['instruction']['instruction_text'] for e in rows "
        "if str(e['episode_id'])==sys.argv[3]];"
        "assert len(matches)==1 and isinstance(matches[0],str) and matches[0].strip(),"
        "'Expected one nonempty instruction';"
        "print(json.dumps(matches[0],ensure_ascii=False))"
    )
    completed = subprocess.run(
        [args.docker_bin, "exec", "-w", "/toolkit", args.container,
         "python", "-c", program, args.data_root, split, str(args.episode_id)],
        capture_output=True, text=True, check=True, timeout=90)
    instruction = json.loads(completed.stdout)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Dataset instruction is empty or malformed")
    return instruction


def build_command(args, final_message, system_prompt_file):
    split = args.split or ("test" if args.phase == "phase2" else "val_seen")
    server_args = [
        args.docker_bin, "exec", "-i", "-w", "/toolkit", args.container,
        "python", "-u", "/toolkit/scripts/havln_mcp_server.py",
        "--phase", args.phase, "--split", split,
        "--episode-id", str(args.episode_id),
        "--max-steps", str(args.max_steps),
        "--gpu-id", str(args.gpu_id),
        "--seed", str(args.seed),
        "--output-dir", args.output_dir,
        "--data-root", getattr(args, "data_root", "/data/havln2"),
    ]
    mode = getattr(args, "spatial_mode", "off")
    enabled = ["observe", "step"]
    if mode != "off":
        server_args.extend(["--spatial-mode", mode])
    if mode == "active":
        enabled.extend(["query_local_map", "query_navigation_history", "get_bev_image"])
    if getattr(args, "batch_child", False):
        server_args.append("--batch-child")
    # JSON arrays/strings are valid TOML inline config values. Unlike
    # permanent MCP registration, these overrides apply only to this run.
    overrides = [
        'mcp_servers.havln.command=' + json.dumps(server_args[0]),
        'mcp_servers.havln.args=' + json.dumps(server_args[1:]),
        'mcp_servers.havln.required=true',
        'mcp_servers.havln.enabled_tools=' + json.dumps(enabled, separators=(',', ':')),
        'mcp_servers.havln.default_tools_approval_mode="approve"',
        'mcp_servers.havln.supports_parallel_tool_calls=false',
        'mcp_servers.havln.startup_timeout_sec=180',
        'mcp_servers.havln.tool_timeout_sec=180',
        'model_reasoning_effort=' + json.dumps(args.reasoning_effort),
        # Actual system-level model instructions, not an ordinary user prompt.
        'model_instructions_file=' + json.dumps(str(system_prompt_file)),
    ]
    # Pin only this inline, read-only handler for this invocation. Its code and
    # the session flag hash must change together if the handler is edited.
    guard = (Path(__file__).resolve().parents[1] / "havln_agent" / "codex_stop_guard.py").read_text()
    hook = "python3 -I -c " + shlex.quote(guard)
    overrides.extend([
        "hooks.Stop=[{hooks=[{type='command',command=" + json.dumps(hook) + "}]}]",
        'hooks.state={"/<session-flags>/config.toml:stop:0:0"={trusted_hash="sha256:246551354d4e64b23ea3aac6ad0d39772e1e047b0c94154fb34a9debda263648"}}',
    ])
    command = [args.codex_bin]
    for override in overrides:
        command.extend(["-c", override])
    command.extend(["exec", "--ephemeral", "--ignore-user-config",
                    "--skip-git-repo-check",
                    "--sandbox", "read-only", "--json",
                    "--output-last-message", str(final_message)])
    if args.model:
        command.extend(["--model", args.model])
    command.append(START_PROMPT)
    return command


def preflight(args, split):
    """Read-only host/container checks; never start a Codex inference session."""
    probes = [
        ("Codex CLI", [args.codex_bin, "--version"]),
        ("Codex authentication", [args.codex_bin, "login", "status"]),
        ("Docker access", [args.docker_bin, "exec", args.container,
                           "test", "-f", "/toolkit/scripts/havln_mcp_server.py"]),
        ("Habitat 0.1.7", [args.docker_bin, "exec", args.container, "python",
                           "-c", "import habitat, habitat_sim; assert habitat.__version__ == habitat_sim.__version__ == '0.1.7'"]),
        ("MCP Python controller import", [args.docker_bin, "exec", "-w",
                                         "/toolkit", args.container, "python",
                                         "-c", MCP_IMPORT_PROBE]),
        ("Episode dataset ID", [args.docker_bin, "exec", args.container,
                                "python", "-c",
                                ("import gzip, json, sys; "
                                 "path='/data/havln2/HA-R2R/'+sys.argv[1]+'/'+sys.argv[1]+'.json.gz'; "
                                 "data=json.load(gzip.open(path,'rt')); "
                                 "assert any(str(e['episode_id'])==sys.argv[2] "
                                 "for e in data['episodes']), 'episode missing from dataset'"),
                                split, str(args.episode_id)]),
    ]
    ok = True
    for title, command in probes:
        try:
            completed = subprocess.run(command, capture_output=True,
                                       text=True, timeout=45, check=False)
            passed = completed.returncode == 0
            note = (completed.stdout or completed.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            passed, note = False, str(error)
        print(("PASS " if passed else "FAIL ") + title +
              (": " + note[:500] if note else ""))
        ok = ok and passed
    return 0 if ok else 2


def provider_limit(event):
    return (event.get("type") in ("error", "turn.failed") and
            bool(RATE_LIMIT_ERROR.search(str(event.get("error") or event.get("message")))))


def signal_live_rate_limits(events, signal_path):
    """Read complete new error events; leave a partially written line for the next poll."""
    while True:
        pos = events.tell()
        line = events.readline()
        if not line.endswith(b"\n"):
            events.seek(pos)
            return
        # Skip image-bearing tool replies before decoding any JSON.
        if not RATE_EVENT.match(line):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if provider_limit(event):
            signal_path.touch()


def summarize_codex_events(path):
    """Count events without assuming a fixed Codex JSON event protocol."""
    counts = {}
    malformed = 0
    limited = False
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    malformed += 1
                    continue
                kind = event.get("type", "UNKNOWN")
                if not isinstance(kind, str):
                    kind = "UNKNOWN"
                counts[kind] = counts.get(kind, 0) + 1
                if kind in ("error", "turn.failed"):
                    limited = provider_limit(event)
                elif kind in ("turn.started", "turn.completed", "item.completed"):
                    limited = False
            except ValueError:
                malformed += 1
    return {"events_by_type": counts, "malformed_events": malformed, "rate_limited": limited}


def run_codex_cli(command, workdir, stdout, stderr, timeout_seconds, rate_signal=None):
    """Bound one CLI process tree, including its stdio Docker MCP child."""
    with subprocess.Popen(command, cwd=workdir, stdout=stdout, stderr=stderr,
                          start_new_session=True) as process:
        try:
            if rate_signal is None:
                return process.wait(timeout=timeout_seconds or None)
            deadline = time.monotonic() + timeout_seconds if timeout_seconds else None
            with Path(stdout.name).open("rb") as events:
                while True:
                    interval = min(5, max(0, deadline - time.monotonic())) if deadline else 5
                    try:
                        code = process.wait(timeout=interval)
                    except subprocess.TimeoutExpired:
                        signal_live_rate_limits(events, rate_signal)
                        if deadline and time.monotonic() >= deadline:
                            raise
                    else:
                        signal_live_rate_limits(events, rate_signal)
                        return code
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            interrupted = isinstance(error, KeyboardInterrupt)
            reason = ("interrupted by user" if interrupted else
                      "exceeded wall-time limit: " + str(timeout_seconds) +
                      " seconds")
            stderr.write("Codex episode " + reason + "\n")
            stderr.flush()
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            return 130 if interrupted else 124


def require_fresh_container_output(args):
    """Fail before paid inference rather than append to another run."""
    # Batch children share the run root but must never reuse an episode trace.
    target = (args.output_dir.rstrip("/") + "/traces/" +
              (args.split or ("test" if args.phase == "phase2" else "val_seen")) +
              "-" + str(args.episode_id)) if getattr(args, "batch_child", False) else args.output_dir
    probe = subprocess.run(
        [args.docker_bin, "exec", args.container, "test", "-e", target],
        text=True, capture_output=True, check=False, timeout=30)
    if probe.returncode == 0:
        raise ValueError("Output directory already exists in container: " +
                         target + ". Choose a new --output-dir.")
    if probe.returncode != 1 or probe.stderr.strip():
        raise RuntimeError("Cannot verify new output directory via Docker: " +
                           (probe.stderr.strip() or str(probe.returncode)))


def collect_habitat_summary(args, trace):
    """Return a checked simulator summary, or an explicit diagnostics warning."""
    try:
        exists = subprocess.run(
            [args.docker_bin, "exec", args.container, "test", "-d", trace],
            text=True, capture_output=True, timeout=30, check=False)
        if exists.returncode != 0 and (exists.returncode != 1 or exists.stderr.strip()):
            return False, None, "Cannot verify Habitat trace directory"
        if exists.returncode != 0:
            return False, None, "No Habitat trace directory"
        result = subprocess.run(
            [args.docker_bin, "exec", args.container, "cat", trace + "/summary.json"],
            text=True, capture_output=True, timeout=30, check=False)
        if result.returncode != 0:
            return True, None, "No finalized Habitat summary"
        summary = json.loads(result.stdout)
        if not isinstance(summary, dict) or not isinstance(summary.get("completed"), bool):
            return True, None, "Malformed Habitat summary"
        return True, summary, None
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return False, None, str(error)


def startup_failed_before_session(staged_dir, exit_code, warning):
    if exit_code != 1 or warning != "No Habitat trace directory":
        return False
    if (staged_dir / "codex_events.jsonl").stat().st_size:
        return False
    error = (staged_dir / "codex_stderr.log").read_text(errors="replace")
    return ("Failed to create session: required MCP servers failed to initialize: havln: "
            "handshaking with MCP server failed: connection closed" in error)


def collect_codex_audit(args, staged_dir, trace_exists, trace):
    """Copy the ONE staged Codex directory to the requested container root.

    A partial Habitat trace still receives its CLI history. On MCP startup
    failure, use output-dir/codex and preserve the startup error in the ZIP.
    """
    parent = trace if trace_exists or getattr(args, "batch_child", False) else args.output_dir
    subprocess.run([args.docker_bin, "exec", args.container,
                    "mkdir", "-p", parent], check=True, timeout=60)
    subprocess.run([args.docker_bin, "cp", str(staged_dir),
                    args.container + ":" + parent], check=True, timeout=120)
    if not getattr(args, "batch_child", False):
        subprocess.run([args.docker_bin, "cp", str(staged_dir / "run_status.json"),
                        args.container + ":" + args.output_dir + "/run_status.json"],
                       check=True, timeout=60)


def archive_codex_run(args):
    """Use the EXACT automatic archive rule of the original API exporter.

    Default single-episode policy: all frames. Place timestamped archives in
    <output-dir parent>/diagnostic-archives, never inside the run directory.
    """
    frames = "all" if args.archive_frames == "auto" else args.archive_frames
    program = (
        "import sys; from havln_agent.export import auto_archive; "
        "path = auto_archive(sys.argv[1], "
        "archive_dir=(sys.argv[3] if len(sys.argv)>3 else None), "
        "frames=sys.argv[2]); "
        "assert path is not None, 'No diagnostic evidence to archive'; "
        "print('CODEX_ARCHIVE_PATH=' + str(path))"
    )
    extra = ([args.archive_dir] if getattr(args, "archive_dir", None) else [])
    result = subprocess.run(
        [args.docker_bin, "exec", "-w", "/toolkit", args.container,
         "python", "-c", program, args.output_dir, frames] + extra,
        check=True, capture_output=True, text=True, timeout=600)
    archive = next(
        (line.partition("=")[2] for line in result.stdout.splitlines()
         if line.startswith("CODEX_ARCHIVE_PATH=")), None)
    if not archive:
        raise RuntimeError("Archive created but expected path was not reported")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("phase1", "phase2"), default="phase2")
    parser.add_argument("--split", choices=("val_seen", "val_unseen", "test"))
    parser.add_argument("--episode-id", required=True, type=int)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=int,
                        help="Optional per-session deadline; 0 is unlimited (Phase 2 default)")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="gpt-6-astra",
                        help="Must be available to your Codex CLI account")
    parser.add_argument("--reasoning-effort", default="medium",
                        choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--spatial-mode", choices=("off","baseline","passive","active"), default="off")
    parser.add_argument("--container", default="havln-phase2")
    parser.add_argument("--data-root", default="/data/havln2",
                        help="Container-side HA-VLN dataset root")
    parser.add_argument("--docker-bin", default="docker")
    parser.add_argument("--codex-bin", default="codex")
    parser.add_argument("--output-dir", required=True,
                        help="Single fresh absolute CONTAINER output directory")
    parser.add_argument("--archive-frames", choices=("auto", "critical", "all", "none"),
                        default="auto",
                        help="Same as API exporter: auto=all frames for one episode")
    parser.add_argument("--archive-dir",
                        help="Optional container archive directory; defaults to sibling diagnostic-archives")
    parser.add_argument("--no-auto-archive", action="store_true",
                        help="Keep run traces only; do not create diagnostic ZIP")
    parser.add_argument("--startup-retry", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rate-limit-signal", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--public-instruction", help=argparse.SUPPRESS)
    parser.add_argument("--batch-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--preflight", action="store_true",
                        help="Check Codex/Docker/Habitat without model inference or output files")
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 500 or args.episode_id < 1:
        parser.error("episode-id must be positive and max-steps must be 1..500")
    if args.timeout_seconds is None:
        args.timeout_seconds = 0 if args.phase == "phase2" else 2400
    if args.timeout_seconds < 0:
        parser.error("timeout-seconds must be nonnegative")
    split = args.split or ("test" if args.phase == "phase2" else "val_seen")
    if (args.phase == "phase2" and split != "test") or (
            args.phase == "phase1" and split == "test"):
        parser.error("phase2 requires test; phase1 requires val_seen/val_unseen")
    if not Path(args.output_dir).is_absolute() or args.output_dir == "/":
        parser.error("--output-dir must be a dedicated absolute container path")
    if args.preflight:
        return preflight(args, split)
    if not args.batch_child:
        try:
            print(require_mcp_runtime(args), flush=True)
        except RuntimeError as error:
            parser.error(str(error))
    try:
        require_fresh_container_output(args)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))

    try:
        instruction = (args.public_instruction if args.batch_child and args.public_instruction
                       else load_episode_instruction(args, split))
    except (OSError, ValueError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired) as error:
        parser.error("Cannot read public episode instruction: " + str(error))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trace = args.output_dir.rstrip("/") + "/traces/" + split + "-" + str(args.episode_id)
    # Temporary host files are removed AFTER successful container collection.
    # If Docker disappears, preserve them as an exceptional recovery fallback.
    staging_root = Path(tempfile.mkdtemp(prefix="havln-codex-audit-"))
    staged_dir = staging_root / "codex"
    staged_dir.mkdir()
    prompt = PROMPT
    if args.spatial_mode == "active":
        prompt = prompt.replace("Use only havln.observe and havln.step.",
                                "Use havln.observe and havln.step. Mark fixed landmarks with evidence_point. After a confirmed crossing, copy a short distinctive excerpt of the next instruction into route_next. A sighting or detour leaves that clause pending. At an ambiguous branch or before an uncertain STOP, use query_navigation_history to check last_crossing and its next relation. Recall its RGB by observation ID if needed. For stairs, use visible treads and measured rise to check progress. Query low-view candidates if the stair direction is unclear.")
    system_prompt = (prompt.rstrip() + "\n\nRoute instruction for this episode:\n" +
                     instruction + "\n")
    system_prompt_file = staged_dir / "prompt.txt"
    system_prompt_file.write_text(system_prompt, encoding="utf-8")
    command = build_command(args, staged_dir / "final_message.txt",
                            system_prompt_file)
    (staged_dir / "command.json").write_text(
        json.dumps({"started_utc": stamp, "command": command,
                    "episode_id": args.episode_id, "phase": args.phase,
                    "split": split, "container_output_dir": args.output_dir},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        # Read-only quota queries are best-effort and never gate model execution.
        quota_before = (read_rate_limits(args.codex_bin)
                        if not args.batch_child else
                        {"status": "unavailable", "reason": "use batch-level quota snapshots"})
        with tempfile.TemporaryDirectory(prefix="havln-codex-session-") as workdir:
            (Path(workdir) / "havln-events.jsonl").symlink_to(staged_dir / "codex_events.jsonl")
            with (staged_dir / "codex_events.jsonl").open("w", encoding="utf-8") as stdout, \
                 (staged_dir / "codex_stderr.log").open("w", encoding="utf-8") as stderr:
                try:
                    exit_code = run_codex_cli(
                        command, workdir, stdout, stderr, args.timeout_seconds, args.rate_limit_signal)
                except OSError as error:
                    stderr.write("Failed to launch Codex: " + str(error) + "\n")
                    exit_code = 127

        quota_after = (read_rate_limits(args.codex_bin)
                       if not args.batch_child else
                       {"status": "unavailable", "reason": "use batch-level quota snapshots"})
        tokens = summarize_token_usage(staged_dir / "codex_events.jsonl")
        # Interrupted or failed sessions may have consumed additional tokens
        # without a turn.completed usage receipt. Do not claim full coverage.
        if exit_code != 0 and tokens["status"] == "complete":
            tokens["status"] = "partial"
        usage = {
            "schema_version": 1,
            "episode_id": str(args.episode_id),
            "phase": args.phase,
            "split": split,
            "codex_exit_code": exit_code,
            "tokens": tokens,
            "quota": {
                "before": quota_before,
                "after": quota_after,
                "delta": compare_rate_limits(quota_before, quota_after),
            },
        }
        (staged_dir / "codex_usage.json").write_text(
            json.dumps(usage, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8")

        trace_exists, summary, warning = collect_habitat_summary(args, trace)
        run_status = {
            "prompt_kind": "model_instructions_file",
            "codex_usage_file": (("traces/" + split + "-" + str(args.episode_id) +
                                  "/codex/codex_usage.json")
                                 if trace_exists or args.batch_child else
                                 "codex/codex_usage.json"),
            "agent_path": "codex_mcp_v1",
            "codex_exit_code": exit_code,
            "wall_time_limit_seconds": args.timeout_seconds,
            "timed_out": exit_code == 124,
            "container_trace_dir": trace,
            "codex_events": summarize_codex_events(
                staged_dir / "codex_events.jsonl"),
            "habitat_summary": summary,
            "export_valid": bool(summary and summary.get("completed")),
        }
        limited = run_status["codex_events"]["rate_limited"]
        if (exit_code not in (0, 124, 130) and not limited and
                not run_status["codex_events"]["events_by_type"].get("turn.failed")):
            # Some CLI startup errors appear only on stderr. Never match image/tool text.
            with (staged_dir / "codex_stderr.log").open("rb") as errors:
                errors.seek(max(0, errors.seek(0, os.SEEK_END) - 8192))
                limited = any(RATE_LIMIT_ERROR.search(line) for line in
                              errors.read().decode(errors="replace").splitlines()[-5:])
        run_status["rate_limited"] = limited
        retry = (args.batch_child and not args.startup_retry and not trace_exists and
                 startup_failed_before_session(staged_dir, exit_code, warning))
        audit_trace = trace
        if retry:
            audit_path = "startup-attempts/" + split + "-" + str(args.episode_id)
            audit_trace = args.output_dir.rstrip("/") + "/" + audit_path
            run_status["codex_usage_file"] = audit_path + "/codex/codex_usage.json"
            run_status["retryable_startup_failure"] = True
        if warning:
            run_status["collection_warning"] = warning
        run_status["success"] = bool(
            exit_code == 0 and run_status["export_valid"])
        (staged_dir / "run_status.json").write_text(
            json.dumps(run_status, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")

        try:
            collect_codex_audit(args, staged_dir, trace_exists, audit_trace)
        except (OSError, subprocess.CalledProcessError,
                subprocess.TimeoutExpired) as error:
            print("Unable to store Codex logs in --output-dir: " + str(error),
                  file=sys.stderr)
            print("Recovery logs retained at " + str(staged_dir), file=sys.stderr)
            return 2

        # The single selected output directory is now the durable copy.
        shutil.rmtree(staging_root)
        archive = None
        archive_failed = False
        if not args.no_auto_archive and not args.batch_child:
            try:
                archive = archive_codex_run(args)
            except (OSError, subprocess.CalledProcessError,
                    subprocess.TimeoutExpired) as error:
                print("Automatic diagnostic archive failed: " + str(error),
                      file=sys.stderr)
                print("Raw traces and Codex logs remain in " + args.output_dir,
                      file=sys.stderr)
                archive_failed = True

        if summary:
            print("Habitat episode:", summary["stop_reason"],
                  "| actions:", summary["steps"],
                  "| legal action export:", summary["completed"])
        else:
            print("Habitat episode has no finalized summary: " +
                  str(warning or "unknown"), file=sys.stderr)
        print("Output:", args.output_dir)
        if archive:
            print("Diagnostic ZIP:", archive,
                  "(frames=" + args.archive_frames + ")")
        else:
            print("Diagnostic ZIP: disabled (raw traces retained)")
        print("Codex exit code:", exit_code)
        print("Codex token usage:", tokens["status"],
              "| input:", tokens["input_tokens"],
              "| cached:", tokens["cached_input_tokens"],
              "| output:", tokens["output_tokens"],
              "| total:", tokens["total_tokens"])
        if not args.batch_child:
            for line in format_quota_summary(usage["quota"]):
                print(line)
        if args.batch_child and limited and exit_code not in (124, 130):
            return ACCOUNT_RATE_LIMIT
        if retry:
            return MCP_STARTUP_RETRY
        return 0 if run_status["success"] and not archive_failed else 2
    finally:
        # If an unexpected error occurs before collection, do not silently
        # delete the sole copy of the Codex model/tool transcript.
        if staging_root.exists():
            print("Host recovery audit: " + str(staged_dir), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
