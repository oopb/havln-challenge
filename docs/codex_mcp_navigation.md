# Codex CLI as an independent HA-VLN navigation agent (v1)

This is an **independent experimental path**, not a replacement for
run_api_agent.py. One episode = one fresh Codex CLI process + one fresh
Habitat MCP stdio process. **Never use codex exec resume between episodes.**

## Architecture and boundaries

- Host: scripts/run_codex_episode.py launches Codex from an empty temporary
  working directory with episode-scoped MCP config. No permanent codex mcp add.
- Docker: scripts/havln_mcp_server.py opens the released Habitat environment
  for exactly one requested split/episode.
- Controller: havln_agent/codex_episode.py owns public RGB-D captures,
  legal six-action stepping, budgets, replay receipts and STOP/export checks.
- MCP exposes `observe(actions=[])` and `step(actions)`. Each observation returns
  metadata followed by two PNGs in order, current RGB and the matching
  Depth visualization. This includes the initial observation, open corridors
  and repeat observations at the same heading. Metadata includes the
  observation ID, action budget and commanded `pitch_deg` (negative is down).
  The route instruction is supplied once in the system instructions.
  `depth_reason` records the relevant clearance or view event and otherwise
  reads `default`. Older clients can still send `include_depth=true`;
  explicit `false` retains the old conditional image policy for those clients.
  `near_body_risk` gives up to two measured regions and their forward distances.
  `front_obstacle_m` is included only when the legacy centerline detector
  confirms central obstruction. The regions describe measured obstacle
  locations. Use RGB to identify what occupies those regions.
  `forward_blocked_by_depth` reports that the observed one-step sweep contains
  a measured obstruction. `forward_clearance_unknown` reports missing Depth
  in a sweep with nearby risk. Both describe the current view. The forward
  action still checks live Depth before moving.
  Omit observation actions or pass an empty list for a fresh view in place.
  Pass TURN_LEFT, TURN_RIGHT, LOOK_UP or LOOK_DOWN to observe in order, then
  review the final frame. Each executed turn or tilt costs one atomic action.
  `step` accepts MOVE_FORWARD and an optional final STOP and returns the action receipt followed by the final RGB and matching Depth. An interrupted batch includes the latest captured view when a new frame is available, even if live Depth prevented all movement.
  Either call accepts an optional `evidence` string of up to 160 characters
  for a newly visible instruction landmark and its spatial relation. The receipt
  attaches the model's note to the last RGB observation shown before the call.
  The tool log retains every submission. Route rechecks show the latest note
  and an active map history query can return the last three. The final report
  includes the observed stopping cue or null. These notes inform route review
  and never enter the RGB-D mapper. With a reliable pictured pose, the note
  gets a numbered viewpoint marker. Optionally supply `evidence_point=[x,y]`
  (normalized from the top left) on the visible surface of a landmark. A
  valid, locally consistent depth sample anchors it to the observed surface.
  A depth hole or silhouette falls back to the viewpoint. A lost pose leaves
  the note as text only. The active BEV tool returns up to five in-window
  markers and their text. Use `query_navigation_history(evidence_text="desk")`
  to find mapped cues and recent unplaced notes. Located matches report planar distance and right-positive bearing from the current tracked stance, to the surface or to the original viewpoint as indicated by the marker kind. Add `include_evidence_rgb=true` to inspect the latest matching original RGB. Pass the note’s exact observation ID as `evidence_text` to select an earlier match. An unmatched search can return up to three recent notes without an image. Tracked history reports signed rise from the episode origin and, for located notes, from the recorded observing stance. Its observation ID is separate from the current tool receipt. Replay overlays
  notes after submission and can recover viewpoint-only markers from older
  logs containing a reliable pose. A person's marker describes a past sighting.
  Use `observe()` for a fresh view or if the receipt reports a missing view.
  The controller refreshes RGB-D before a tool call's initial forward and checks each
  subsequent forward against the preceding action's new frame. Coherent Depth
  inside the nominal body's one-step sweep yields `FORWARD_BLOCKED` before the
  action is issued. Nearer-term advisory risk outside that sweep allows one
  forward step per call while the risk persists. `REOBSERVE_FORWARD` ends the
  batch before another forward. Only executed actions consume budget.
  For each attempted forward, the controller uses the robot's own planar
  displacement along the initial heading. Less than 20% of the nominal
  step yields `LOW_FORWARD_PROGRESS` and interrupts the batch. A retry in
  that heading requires review of the latest view. When pose is unavailable, exact
  unchanged RGB still yields `NO_VISUAL_PROGRESS`. A short step, side slide,
  stall or unchanged RGB ends the current batch and reports
  `contact_risk=possible_contact`. A new view is required before another forward.
  In active mode an unverifiable displacement before a queued forward ends
  the batch with `MOTION_UNVERIFIED`. A separately requested single step still
  receives a live Depth check. Both forward and terminal calls include the captured RGB-D when available.
  When the map cannot register the step to the episode origin, active mode
  can still register the adjacent level RGB-D pair. A verified slide or short
  forward stops the batch and is logged with `motion_source=adjacent_rgbd`.
  During tracking loss, `motion_hint.last_local_motion_m` gives the forward and right
  components in the previous attempted step’s frame. A localized failed advance can
  yield `REVIEW_STALLED_SWEEP` even when the new depth view is inconclusive.
  Motion alone can pause a retry once when at least half of both the remaining
  failed route and the proposed sweep overlap. The comparison excludes measured
  travel. A short return requires continuous localization at the same elevation.
  A measured forward across the failed route retires that evidence.
  When episode tracking breaks, active mode retains the RGB-D pair of the last
  measured short or sliding step for up to 16 intervening actions. Before
  retrying, it compares the current level view with each frame. Agreement of
  both relative poses at the base and forward tip can produce the same one-time
  pause with `motion_hint.source=local_rgbd`. The comparison uses a local frame.
  A subsequent forward replaces the saved pair.
  At a mapped height edge, `step_inspection` can identify missing tread evidence.
  `look_down_from_level` counts LOOK_DOWN actions from level for one observation.
  The relative measurement never enters the map or revisit history.
  A reliable map warning can identify the side of the first contacted cells.
  For a one-sided historical contact within the next step, the returned view can
  include `forward_warning.turn_right_deg` (negative turns left). The map first checks one turn away.
  If that line is tight, it can check two turns away (up to 30 degrees).
  Both require an observed full step with margin and a blocked sweep toward
  the warned side. The agent checks the route and new view before advancing.
  With `turn_to_inspect`, the angle selects a view to inspect when a historical
  contact is confined to the starting footprint or only the lateral margin.
  `check_approach` reports left and right body gaps at a measured range and
  the bearing to their midpoint. It can shorten a queued batch approaching
  that slice. A single forward still uses the normal near-field checks.
  `mapped_clearance_margin` uses the expanded sweep’s own distance, side and
  observation source. It advises on a closing gap. A parallel or receding side
  wall can remain visible in the diagnostic margin without interrupting a batch.
  Only when useful, `step()` also returns `motion_hint`: cumulative and net
  turn degrees since the last forward that made progress, plus batch turn
  degrees if the batch alone turned >=180 degrees.
  Right turns are positive, left turns negative. Up to two recent exact-RGB
  forward stalls (within 16 actions) are expressed as angles **relative to
  the current view**.
  After two measured forward steps in the same direction, a turn of at least
  150° from that direction prompts `ROUTE_RECHECK`. During the review,
  `prior_travel_bearing_deg` gives the previous direction of travel relative to
  the current heading from reliable RGB-D poses (right positive). Without
  a usable pose pair, only commanded turns since that heading are reported.
  The reference stays fixed across the first reviewed forward. The next two successful
  forward moves each require a fresh observation and a separate batch. Verify
  the next route landmark before committing to the new direction.
- `look_down_for_clearance` suggests inspecting the low edge of a currently
  measured near obstacle. Use one `LOOK_DOWN` and inspect the returned RGB-D
  view. Tilt further if more evidence is needed, then restore pitch.
  At most one straight step can reuse the low-view check. Check Depth on
  both sides and at the nearest corner before entering a narrow gap.
  Near people or crowded passages, observe between single forward steps. A
  reviewed person box cut off at a side or bottom border plus a current,
  reliably mapped blocked sweep prompts a one-time review for that evidence
  and stance. The receipt gives the image region, clipped borders and mapped
  sweep entry distance. Live Depth checks still apply on a retry.
  A person-box refusal captures one fresh RGB-D in place. The risk carries the
  ID of the frame it describes. When the picture changes, the controller checks
  changed near-field returns before asking the model to identify the person again.
  Open corridors still allow longer batches.
- `pitch_deg` tracks commanded LOOK_UP/LOOK_DOWN actions. The controller uses
  robot pose internally and gives Codex relative motion feedback. Depth with
  missing or out-of-view evidence can leave obstacles undetected.

The existing cloud/hybrid scheduler, model API clients and config YAML
are untouched. The CLI model selection is independent of .env API settings.

## Before launching

On the server HOST, ensure:

1. codex is installed and authenticated: codex --version; codex login status.
2. The selected model is available to that Codex account (the default is
   gpt-6-astra; override --model if needed).
3. The user can run docker exec without an interactive sudo password.
4. havln-cma is running with the released Habitat 0.1.7 image, licensed
   data under /data/havln2, and the current repository mounted at /toolkit.
5. The target episode has not already been written in the selected output
   directory. The controller refuses to overwrite old traces.

Check container visibility after updating the host repository:

    docker exec havln-cma test -f /toolkit/scripts/havln_mcp_server.py
    docker exec havln-cma python -c "import habitat, habitat_sim; print(habitat.__version__, habitat_sim.__version__)"

If the first check fails, update the container's /toolkit checkout or bind
mount, not just the host repository. Avoid launching a stale Docker checkout.

## Free preflight before the first inference

Run the same command with --preflight first. It checks the installed Codex
CLI, Codex login, your direct Docker permission, the mounted MCP server
file, Habitat 0.1.7 imports and the selected split's episode ID. No Codex model is
called, no Habitat episode is started, and no output directory is created.

    python scripts/run_codex_episode.py \
      --phase phase2 --episode-id 1 --max-steps 128 \
      --output-dir /workspace/agent-runs/codex-p2-episode1 \
      --preflight

PASS only means dependencies and file paths are reachable. It does not
confirm the selected model is enabled for your account or that
the MCP tool loop has actually run.

## First real test: Phase 2, episode 1, 128 atomic actions

Run on the HOST, not inside havln-cma:

    cd ~/ccx/havln-challenge
    python scripts/run_codex_episode.py \
      --phase phase2 --episode-id 1 --max-steps 128 \
      --timeout-seconds 2400 \
      --model gpt-6-astra --reasoning-effort medium \
      --container havln-cma \
      --output-dir /workspace/agent-runs/codex-p2-episode1

This calls a single codex exec with --json, --ephemeral,
--ignore-user-config, read-only sandbox and an
ephemeral MCP config. It starts one Habitat server via docker exec -i.
Do not use docker exec -t: a TTY corrupts the stdio MCP protocol.

**One output directory (no --log-dir needed)**

The runner keeps run output under the container-side
`--output-dir`, exactly like the original `run_api_agent.py`. The host uses
temporary staging only while Codex runs; it removes that copy after saving
the audit to Docker. If collection fails, it prints and retains the host
recovery directory.

The original exporter also puts automatic archives in a **sibling**
`diagnostic-archives/` directory and defaults to **all frames for one
episode**. Codex now calls the same `auto_archive()` function, preserving
its timestamped, collision-resistant, atomic ZIP naming convention.

```text
/workspace/agent-runs/codex-p2-episode1/
├── run_status.json                  # Codex exit status + Habitat/export status
├── test.diagnostic.json             # Valid single-episode action export
└── traces/
    └── test-1/
        ├── episode.json            # Exact route instruction
        ├── summary.json            # Executed action counts / stop reason
        ├── result.json             # Legal action row, only if completed
        ├── failure.json            # Only when Habitat episode incomplete
        ├── steps.jsonl             # Atomic action receipts and frame references
        ├── tools.jsonl             # observe/step arguments and results
        ├── replay/events.jsonl     # Habitat timeline
        ├── observations/obs_*.npz  # Canonical RGB-D observations
        └── codex/
            ├── prompt.txt
            ├── command.json
            ├── codex_events.jsonl  # Codex session model/tool events
            ├── codex_usage.json    # Token totals + quota snapshots
            ├── codex_stderr.log
            ├── final_message.txt
            └── run_status.json
```

If the simulator does not initialize, the same session audit instead lives
under `output-dir/codex/`. The automatic ZIP is still created with
`--allow-empty` so the Codex error is not lost. In a partially initialized
episode, the CLI audit is placed next to the partial trace.

The automatic archive is stored outside the run directory, following the
original structure:

```text
/workspace/agent-runs/
├── codex-p2-episode1/
│   ├── test.diagnostic.json
│   ├── run_status.json
│   └── traces/test-1/...
└── diagnostic-archives/
    └── codex-p2-episode1-YYYYMMDDTHHMMSSZ-diagnostic.zip
```

For this single-episode runner, `--archive-frames auto` (default) retains
**all frames**. Explicit `--archive-frames critical` keeps the first and
last images, movement evidence, and every image returned to the model.
A critical ZIP may omit frames required for per-action before/after replay;
use `all` for complete offline playback. The uncompressed run directory
always retains every original frame.

Replay Studio correlates the Codex MCP tool stream to the exact Habitat
`tools.jsonl` and `steps.jsonl` sequence only when tool names and arguments
agree; mismatches are left unlinked. On completed `observe()` events it
shows **the actual RGB returned to Codex**, plus Depth marked as a model
input only when the completed observe response actually included it. On `step()` events it shows the recorded
before/after frames and identifies final RGB-D actually returned on completion. Initial/thread-level Codex events remain unlinked.
The viewer omits duplicate base64 image bytes in JSON responses, while the
original complete Codex event stream remains in the saved ZIP.

Before launching Codex, the host reads only the public route instruction
for the selected episode from the matching HA-R2R dataset JSON. The route
instruction and existing short navigation rules are written once to
`codex/prompt.txt` and injected via the per-run
`-c model_instructions_file=<absolute-path>` override, as Codex's system-level
model instructions. This intentionally replaces Codex's built-in base
instructions for the isolated navigation session. The initial user prompt
only asks Codex to call `observe()`. Each `observe()` returns RGB, Depth and a
short metadata text block that can include `front_obstacle_m`. `step()` accepts actions and an optional normalized person box for a forward
move. The observation tool returns RGB-D after an ongoing view change.
Replay shows simulator collisions and post-action distance on the atomic-action timeline when recorded.
Codex manages the continuous model context internally: the CLI event log
does not record the complete hidden per-model-call system/developer
message envelopes.

Replay Studio now has a **Codex 会话** filter that renders CLI events,
their raw model/tool records, and the exact initial Prompt. It preserves
the normal Habitat **原子动作** and tool views with canonical RGB-D before
and after each action. The CLI event stream and Habitat action stream are
**not** assigned artificial cross-stream timestamps or per-event frame
matches: Codex events are grouped separately. Only Habitat events have
precise recorded causal order. We can add exact cross-stream correlation
IDs later after validating real CLI events. Scores are NOT
computed from STOP or model claims.

The result.json single-episode row is **not** a full Phase 2 submission.
The official test split requires its complete episode coverage and separate
scoring. Do not upload a one-episode result as a full submission.

The action budget includes STOP. For diagnostic budgets below 500, if Codex
uses the final available movement slot without stopping, the controller
executes a recorded budget_guard STOP so the resulting sequence remains legal.
This is reported as budget_guard_stop, NEVER as confirmed navigation success.
Abnormal CLI termination without STOP remains explicitly incomplete.
Phase 2 has no batch deadline or default session deadline. Phase 1 retains its
2400-second per-session default. Set `--timeout-seconds 0` for an unlimited
session, or a positive value for an explicit per-session deadline. On timeout it sends SIGTERM (then SIGKILL if needed)
to the Codex process group, including the docker exec MCP child; the host
run_status.json records exit 124/timed_out=true. Even if Habitat cannot
finalize its trace, the host audit logs are retained.

## Replay and archive

For the existing replay studio, point to the container output's corresponding
host-mounted directory as described in docs/replay_studio.md, or copy that
directory with docker cp and open it locally:

    docker cp havln-cma:/workspace/agent-runs/codex-p2-episode1 /tmp/codex-p2-episode1
    python scripts/serve_agent_replay.py --output-dir /tmp/codex-p2-episode1

After each run, a timestamped ZIP is automatically generated in
`--output-dir`'s **sibling `diagnostic-archives/` directory**, even if Codex
failed (provided Docker remains reachable). A single episode defaults to
`--archive-frames auto` = `all`. You no longer need to pack manually.

For earlier critical-only archives, missing frames cannot be recovered from
the ZIP itself. Repackage from the original uncompressed run directory with
`--frames all` if it still exists.

## Codex usage accounting (per single-episode run)

Each `run_codex_episode.py` invocation automatically saves
`traces/<split>-<episode>/codex/codex_usage.json` (or
`output-dir/codex/codex_usage.json` if Habitat never started). It is
included in the standard sibling diagnostic ZIP and shown in Replay Studio.

- `tokens`: actual `turn.completed.usage` counters from
  `codex exec --json`; input already includes cached input, so
  `total_tokens = input_tokens + output_tokens`. Reasoning tokens, when
  reported, are a subset of output. Codex does not expose per-MCP-tool-call
  token bills; `mcp_tool_calls_completed` is a tool event count only.
- `quota.before` / `quota.after`: optional account-wide read-only
  `account/rateLimits/read` snapshots from `codex app-server`.
  These requests do **not** create inference turns. Each query has a
  bounded timeout and is non-fatal when unavailable.
- `quota.delta`: changes in *percentage points* per returned quota
  window. Comparisons require the same limit ID, window duration, and
  reset timestamp, and cannot claim an exact task quota charge: other
  simultaneous Codex usage affects the same account.
- `unavailable`, `partial`, or `not_comparable` mean unknown,
  **not zero consumption**. Missing 5-hour windows are not fabricated
  if the account reports only weekly limits.
- On interruption or startup failure, reported Token counters are
  retained where available. In-flight work may be unreported, so
  the Token status is marked partial or unavailable.

Each finished single-episode or batch runner also prints the **actual post-run
account quota remaining percentage**, used percentage, and comparable
before/after change per reported window (for example 5-hour or weekly).
Batch windows are account-wide and are never summed per child; these
percentages are not per-episode billing. If quota is unavailable, it says so.

To inspect an archived result, open Replay Studio or read
`codex_usage.json` directly; no additional CLI flags are needed.

## Concurrent multi-episode evaluation (host)

`codex exec --ephemeral` can run in **independent CLI processes** at the
same time. The batch runner launches one fresh Codex process, fresh Habitat
MCP process, and fresh trace per episode. Model contexts and simulator
states never leak between jobs. Concurrent sessions share the same account
quota and available GPU/CPU resources. Start with `--batch 2` on one GPU,
not `--batch 32` without memory testing.

A recommended Phase 2 sample, preserving original episode IDs:

```bash
cd ~/ccx/havln-challenge
python scripts/run_codex_batch.py \\
  --phase phase2 --episode-start 1 --episode-limit 20 \\
  --batch 2 --gpu-ids 0 --max-steps 128 \\
  --model gpt-6.2-sol --reasoning-effort low \\
  --output-dir /workspace/agent-runs/codex-p2-batch20
```

To sample 20 **distinct** random test IDs reproducibly from the original
ID range `[100, 3408]`:

```bash
python scripts/run_codex_batch.py \\
  --phase phase2 --episode-start 100 --episode-limit 20 \\
  --random-episodes --seed 42 --batch 2 --gpu-ids 0 \\
  --model gpt-6.2-sol --reasoning-effort low \\
  --output-dir /workspace/agent-runs/codex-p2-random20
```

For Phase 1 random batches, omitting `--split` samples uniformly without
replacement across all 778 `val_seen` and 1,839 `val_unseen` episodes.
`--episode-limit` is the total batch size and `--episode-start` applies to
original IDs within each split. Sequential selection visits seen then unseen.
Use `--split val_seen` to reproduce older seen-only random batches with the
same seed. Explicit numeric IDs default to `val_seen`; specify the split to
retest an unseen episode. The batch plan lists selected IDs by split.

To retest specific validation episodes, list their original IDs separated by spaces:

```bash
python scripts/run_codex_batch.py \
  --phase phase1 --split val_seen --episode-ids 489 109 513 710 \
  --seed 68 --batch 4 --gpu-ids 0 --max-steps 180 \
  --model gpt-6.2-sol --reasoning-effort low --no-auto-archive \
  --output-dir /workspace/agent-runs/codex-p1-targeted-1
```

All three modes record their exact IDs in `batch_plan.json`. Sequential
selection starts at the inclusive original dataset ID `--episode-start`
and takes the next `--episode-limit` available IDs. Random selection samples
that range without replacement using `--seed`. Explicit selection validates
every ID against the chosen split and keeps the supplied order in the plan.
Use `--episode-ids` on its own without the start, limit, or random flags.
In explicit mode `--seed` still sets the Habitat seed. In every mapping mode,
`--batch` sets the maximum concurrent episodes per GPU and defaults to 1.
For example, 64 selected episodes and `--batch 64 --gpu-ids 0 --spatial-mode active`
start up to 64 independent Codex/Habitat sessions at once. Each available
slot takes the next episode. Its wall-time budget starts when Codex launches.
`batch_plan.json` records requested and effective per-GPU concurrency.

Use `--preflight` to verify Codex login, Docker, dataset IDs and selected
samples without starting model inference or creating output. A new batch requires
a fresh output directory. To finish an existing batch, point the same runner
at its original directory and use the saved plan:

```bash
python scripts/run_codex_batch.py --retry-incomplete --output-dir /workspace/agent-runs/codex-p2-batch20
```

Add `--preflight` to preview the pending IDs. Each pending episode starts at
reset. A valid completed action export is retained even when the robot missed
the goal. Episodes that consumed the action budget are also retained, including failures without a valid export. Both validation splits use the same worker pool. The saved model,
seed, action budget and spatial mode are inherited. Concurrency, GPU IDs and
the session timeout can be overridden. For older plans the runner recovers the timeout from an episode receipt
when available. The fallbacks are 2400 seconds and `/data/havln2`.

Earlier incomplete traces, worker logs and batch snapshots are retained under
`retry-attempts/prior-*/`. Replay and scoring use the current trace for each
originally selected episode. Token totals include available receipts from
earlier attempts. Quota snapshots in the batch root cover the latest attempt.

### Formal Phase 2 run on the evaluation server

Run these from the checkout in the host base environment. The command below uses the R17 settings (all 3408 test IDs, seed 78, 50 workers on GPU 0, 200 actions,
active RGB-D map, gpt-6.2-sol with low reasoning). It retains replay files and
omits the additional diagnostic ZIP. On this server the existing writable
container mount `/data/havln2` points to `/datadisk/cc/datasets/havln2`.
Only the separate `agent-runs/phase2-r17` results directory is created there.

```bash
# Append --preflight to check the same selection without starting navigation.
python scripts/run_codex_batch.py --phase phase2 --episode-start 1 --episode-limit 3408 \
  --batch 50 --gpu-ids 0 --seed 78 --max-steps 200 \
  --model gpt-6.2-sol --reasoning-effort low --spatial-mode active \
  --no-auto-archive --output-dir /data/havln2/agent-runs/phase2-r17
# After a host interruption, use the same output and saved selection.
python scripts/run_codex_batch.py --retry-incomplete --output-dir /data/havln2/agent-runs/phase2-r17
# Package after the batch completes, using the container output permissions.
docker exec -w /toolkit havln-cma python scripts/merge_phase2_submissions.py \
  --run-dirs /data/havln2/agent-runs/phase2-r17 \
  --output-dir /data/havln2/agent-runs/phase2-submission
```

The batch waits through exhausted account quota windows. A live 429 pauses new launches while the CLI may reconnect in place. A terminal provider
rate-limit error pauses new launches, lets active workers finish, and requeues
the affected unfinished episode without consuming its ordinary failure retry.
At the reset time the scheduler rechecks the quota. If no reset time is
available for a rate-limit error, it backs off from 60 seconds up to 15 minutes.
A single episode tests recovery before full concurrency resumes. If the CLI
has already closed a session, the retry starts that episode from its initial
pose and preserves the interrupted trace. Finished action exports and exhausted
action budgets are retained. A user interrupt still stops the scheduler.

The submission merger verifies actual step logs and exact test ID coverage.
Use `--check-only` to inspect coverage without writing a ZIP.

### Batch output and diagnostic archive

By default a batch generates **one** timestamped diagnostic ZIP in the
same sibling archive directory as the existing API runner:

```text
/workspace/agent-runs/
├── codex-p2-batch20/
│   ├── batch_plan.json                # exact selected IDs/settings
│   ├── batch_worker_results.json      # one result per child
│   ├── batch_status.json              # validated exports and token summary
│   ├── batch_quota.json               # account-wide before/after limits
│   ├── codex_usage.json               # aggregated per-episode token usage
│   ├── run_status.json
│   ├── test.diagnostic.json           # legal completed rows, NOT official
│   ├── worker-test-<id>.log
│   └── traces/test-<id>/
│       ├── summary.json
│       ├── steps.jsonl
│       ├── observations/obs_*.npz
│       └── codex/codex_events.jsonl
└── diagnostic-archives/
    └── codex-p2-batch20-YYYYMMDDTHHMMSSZ-diagnostic.zip
```

The container's `/workspace/agent-runs` is the existing mounted workspace
used by the API runner (typically `havln-workspace/agent-runs` on the host,
depending on the Docker bind mount). Use `--no-auto-archive` to retain raw
runs **without** generating the test diagnostic ZIP. Use
`--archive-frames auto|all|critical|none` to control which RGB-D
frames the ZIP contains; auto means **all for one episode** and
**critical for multi-episode** batch runs. All model-seen RGB-D frames
are always retained logically in critical mode. Exact duplicate NPZ
snapshots are stored once with alias metadata, so Replay Studio can open
every original observation ID, including from a ZIP. The full unmodified
run directory stays on the server.

Run a batch ZIP in Replay Studio just like a single-episode ZIP, selecting
any episode from the dropdown. If the MCP server fails before producing
traces, a startup-only diagnostic ZIP can still show the original Codex
CLI error events and logs. The Replay UI now separates MCP request
arguments from completed tool outputs and retains the full raw event tab;
Codex does **not** expose full internal model request envelopes.

The root quota snapshots describe the whole batch time window. Individual
Codex quota percentages overlap in parallel execution and must **never**
be added; token totals, by contrast, are aggregated from disjoint episode
event streams. No partial run is mislabeled as a full official Phase 2
submission.

## Offline tests

Without Docker, Codex login or Habitat:

    python -m unittest discover -s tests -p 'test_codex_navigation.py' -v
    python -m unittest discover -s tests -p 'test_codex_usage.py' -v
    python -m unittest discover -s tests -p 'test_codex_batch.py' -v

These tests exercise MCP initialization/tools, real PNG wire content,
atomic action ordering, budget STOP, failed input handling, the
one-session CLI command, no-inference preflight, Codex event viewing,
diagnostic ZIP retention and fail-closed simulator exceptions. A green offline test does not prove that an actual
Habitat episode or Codex account completed the route.

## Next phase (not in v1)

A sequential/batch harness can launch an independent codex exec for each
episode, assemble official split files after validating all episode rows,
and add Codex model/tool events to Replay Studio. Do not reuse sessions or
persistent simulator state between episodes.


## Retained reliability fixes (without changing the best-performing policy)

The earlier rollback to `2cae614b` restored the navigation policy,
observation cadence, exact-RGB stall behavior, action batching and system
prompt. The current observation image contract is described above. The following later fixes are retained because they
protect correctness without adding a new navigation heuristic:

- After Habitat successfully executes an atomic action, record it before
  evaluator/capture work. If post-action processing fails, preserve the
  executed action and return exact `executed` / `skipped_count` receipts.
  Fail closed: an action whose post-STOP capture failed must not be exported
  as a valid submission.
- Use the shared `pillow_compat.RESAMPLING` constants for image resizing;
  Habitat's legacy Pillow runtime does not expose `Image.Resampling`.
- Before paid Codex inference, probe the actual container-side
  `CodexEpisode` import and report the full traceback on failure. Batch
  preflight performs the same probe once before launching workers.
- Keep independent Habitat metric capture and Replay Studio scoring/reporting.
  These are offline diagnostics and never enter the navigation agent's
  observation or tool protocol.

### RGB-D spatial memory

On the host use base Python for the launcher and Replay Studio. The mapper runs
inside the existing Habitat container. `off` (default) preserves the released
controller. `baseline` runs its image-only motion feedback, excluding the
legacy simulator pose reads. `passive` uses that same navigation path and
records maps. In `active`, a reliable direct RGB-D registration between the
observations immediately before and after a forward action supplies the
controller's forward-progress and side-slide checks. A lost registration or
historical keyframe correction supplies no step displacement. Active mode also
exposes short event-driven summaries and three read-only geometry tools.
Existing observe RGB and display Depth stay enabled.
At level pitch, active mode can return `forward_warning` when the registered
depth map puts an obstacle or height edge inside the next 0.25 m sweep.
The contact distance, side and source describe the same swept cell(s).
Historical occupancy alone is advisory (`historical_occupancy` in observations,
`HISTORICAL_RISK` in queries). A current hazard later in the same step still
triggers review. A history-only obstruction or a margin-only contact limits a forward batch to one reviewed step; a risk first seen mid-batch returns the current RGB-D before the next forward. An observation can present the warning before the action request. Historical occupancy asks Codex to inspect the indicated side in current RGB-D. A current warning asks it to re-centre and inspect both flanks. A straight-ahead `query_local_map(candidates=true)` can return the range and body-to-edge gaps of two opposing edges measured together in the current level Depth. These gaps describe the opening at that range.
If fresh evidence first appears inside a step call, `REVIEW_DEPTH_WARNING`
returns the unexecuted remainder. A reviewed warning allows one forward step
subject to the usual live Depth checks. The reported metres are estimated
travel until the mapped footprint intersects a hazard.

Use `route_next` with an evidence note after a completed turn or crossing to retain the next instruction relation and the original observation ID. An ordinary landmark note leaves this checkpoint intact. History can retrieve its image even during tracking loss. A `surface_point` in a local query returns the measured camera-to-surface slant range on the last pictured frame, or null if unavailable.

With a low view, straight-ahead candidate queries report measured height changes along visible headings. A single change is an edge. Consecutive changes of the same sign provide stair evidence. The reported lateral strips describe visible tread support at one cross section. Raised returns and missing strips can limit the approach. Level-view queries reuse the last low depth only at the same stance and heading. Repeated-approach hints report the overlapping fractions of the failed and proposed body sweeps outside the current footprint.

When a worker fails before producing a valid export and has action budget remaining, the scheduler returns its episode to the same concurrent pool once. The retry starts from reset. The first trace, including Codex logs, is preserved under `retry-attempts/prior-*/traces/<split>-<id>`. An MCP handshake failure before any trace is created keeps its original `startup-attempts/<split>-<id>/codex` archive. Exhausted episodes retain their recorded outcome. A second worker failure ends the automatic retry.

A straight-ahead candidate query can return `step_inspection` when evidence
within the next footprint is missing. Routine views identify unresolved depth regions; the fixed blind area below a level camera alone adds no inspection request. After a measured RGB-D side slide, the receipt gives signed lateral motion (right positive). A straight candidate query before the next forward attempt can also report currently measured flank gaps around the swept body. Missing sides have no reported measurement. If a changed view drops a previously measured flank after a slide, the new view flags that loss of evidence once.
The controller also reports a repeated stalled approach when the current and
previously stalled headings project overlapping endpoint footprints at the same
RGB-D-tracked stance and depth or map evidence still indicates a risk.

Hybrid registration uses the configured device first. A CUDA resource error
allows one CPU Hybrid retry for that observation under the same verification
criteria. The diagnostic registration record logs the device, original error
and first failure frame. To compare cold and warm GPU registration on a saved
frame pair, run the following from the host. Add `--stagger-init` to serialize
the cold phase of the probe.

```bash
docker exec -w /toolkit -e CUDA_VISIBLE_DEVICES=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 havln-cma /opt/havln-spatial/bin/python scripts/probe_spatial_concurrency.py /workspace/agent-runs/codex-p1-r100-8/traces/val_seen-697 --frames 0 3 --workers 64
```

Run the offline next-step prediction comparison from the host checkout.

```bash
python scripts/evaluate_forward_warnings.py ../havln-workspace/agent-runs/codex-p1-r64-8 \
  --dataset ../datadisk/datasets/havln2/HA-R2R/val_seen/val_seen.json.gz \
  --frozen map_entry_or_short --output /tmp/havln-forward-r8
```

This writes the parameter sweep and held-building confusion counts to
`report.json`, and pre-action frame IDs, labels and predictions to
`predictions.csv`. Run without `--frozen` for training-only rule selection.
The simulator collision labels and dataset building IDs are used only by the
offline evaluation.

The paid three-arm comparison should use the same episode, model, seed, and
budget for baseline, passive and active. Use off as a separate legacy reference.

The online mapper and offline replay default native CPU thread pools to one
thread per library per process before importing OpenCV, BLAS, or Open3D.
Explicit container environment settings take precedence. Hybrid RGB-D
registration uses the configured device. The local `spatial.jsonl` records
`rgbd_vo_ms` (preprocessing and registration), `fusion_ms` (grid integration),
and `update_ms` (whole mapper call). An identical adjacent calibrated RGB-D
view can reuse a previously registered pose. The first-frame origin alone
does not qualify.

The optional dependencies belong in a container-local venv. To recreate it on
a **fresh** copy of the project's Python 3.8 / NumPy 1.23.5 image:

```bash
docker exec havln-cma python -m venv --system-site-packages /opt/havln-spatial
docker exec havln-cma /opt/havln-spatial/bin/python -m pip install 'numpy==1.23.5' 'open3d==0.19.0'
docker exec havln-cma /opt/havln-spatial/bin/python -c 'import open3d as o, habitat; print(o.__version__, habitat.__version__, o.core.cuda.device_count())'
```

Only the two mapping modes use this venv. All parameters are in
`configs/agent.yaml` under `spatial_map`. Device `auto` selects the task GPU
if Open3D supports CUDA. Each record reports the device actually selected.
The input is the original calibrated, co-located sensor pair, before any PNG
contrast mapping. Positive query bearings point to the right. The first camera
frame defines the optical axes. The map uses right/forward horizontal axes and
positive-up heights in metres. Absolute heading and global loop closure are
unavailable. ORB matches and depth-checked PnP initialize Open3D's tensor
multi-scale Hybrid estimator. Only geometrically verified estimates fuse into
the rolling grid. The initial frame defines the origin. When the initial depth
cannot support registration, two later depth-backed views can recover that origin
from its RGB features if their poses also agree with an independent Hybrid fit.
The same check can reconnect to a previously registered keyframe. After a failed
short-baseline fit, an image-derived homography can initialize optical flow;
metric motion still has to pass the RGB-D consensus and overlap checks.
While the global pose is unavailable, `local_camera_displacement_m` records
verified adjacent camera translation when measurable. A broad near-floor patch and an independently observed upright surface
can constrain small pitch and roll drift. A local forward body-obstacle check
additionally requires support at the calibrated mount height. Otherwise the range
query can report only optical-strip evidence. Global fusion resumes on recovery.
Travel uses adjacent registration, including when a historical keyframe corrects
the global position. Visited cells are connected only across an uncorrected
registered segment. Traversing a fully enclosed old obstacle cell weakens its
occupancy evidence once per observation while preserving current returns.

A support patch and visible depth rays at several body heights are required to
clear a cell. Log odds saturate at ±4. Foreground depth changes after camera
motion compensation mark short-lived suspected moving obstacles. A standing
person still occupies space. The grid cannot establish semantic human identity.
Observed free distance is the continuous verified prefix across the robot's
width. It may be zero while the next visible obstacle is metres away because
the camera cannot see the floor beside its base. Terrain and landing labels
are local evidence with thresholds, never an automatic forward authorization.

```bash
cd /home/cc/ccx/havln-challenge
docker exec -w /toolkit -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 havln-cma \
  /opt/havln-spatial/bin/python -m pytest -q -p no:cacheprovider tests/test_rgbd_map.py

# Read-only replay of canonical observations, including independent offline
# comparison with recorded simulator positions after all mapping has finished.
run="spatial-replay-$(date +%Y%m%d-%H%M%S)"
docker exec -w /toolkit -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 havln-cma \
  /opt/havln-spatial/bin/python scripts/replay_spatial_map.py \
  /workspace/agent-runs/codex-p1-r64-4/traces/val_seen-452 \
  --output-dir "/workspace/agent-runs/$run"
# Both runs share the same mounted agent-runs directory. Relative references
# resolve on the host as well as in Docker.
python scripts/serve_agent_replay.py --output-dir "../havln-workspace/agent-runs/$run"

# User-run live comparison. Each arm opens a fresh Codex session and uses quota.
stamp=$(date +%Y%m%d-%H%M%S)
for mode in baseline passive active; do
  python scripts/run_codex_episode.py --phase phase1 --split val_seen --episode-id 57 \
    --max-steps 128 --seed 0 --gpu-id 0 --model gpt-6.2-sol --reasoning-effort low \
    --spatial-mode "$mode" --output-dir "/workspace/agent-runs/spatial-$stamp-$mode" || break
done
python scripts/serve_agent_replay.py --output-dir "../havln-workspace/agent-runs/spatial-$stamp-active"
```

`spatial.jsonl` records estimates and failures for each canonical observation.
The replay raster uses zlib-compressed label changes and one checkpoint every
32 observations. An action displays the map at its recorded post-frame.
Queries do not capture another view. `tools.jsonl` keeps the exact summary and
query response metadata. RGB, Depth and BEV bytes are reconstructed locally for
display. Diagnostics report update latency, resident array bytes and process peak
RSS (which includes Habitat). Dynamic decay uses observation capture times.
Older NPZs lack these times, so offline replay labels its one-second observation
clock. Use live `codex_usage.json` and independent `simulator_metrics.json` for
token and outcome comparisons. An offline overlay inherits the recorded actions
and model calls, so these original metrics cannot measure a map's policy impact.

After your runs, compare all three simulator receipts and billed-token usage
records with the same report command. An offline overlay additionally reports
the projected byte length of observe summaries on the original call schedule.
The CLI usage receipt does not supply a per-episode dollar charge.

```bash
python scripts/report_spatial_runs.py ../havln-workspace/agent-runs/spatial-"$stamp"-{baseline,passive,active}/traces/val_seen-57
```

The terrain query reports the distance interval backed by observed ground and
the elevation change over that interval. During tracked ascent/descent it can
also report recent vertical base movement. A level patch ahead can occur on a
stair tread. A possible landing needs preceding descent, a tracked level
traverse and repeated observations of the ground.

### Reading and validating the BEV

The raw raster uses a 5 cm cell. Dark grey means unknown, pale means observed
free, orange means an occupied cell (current measured hit or accumulated static
evidence), and pink means suspected motion. Blue is the registered path. Violet
marks a path cell with static occupancy. The yellow dot and line give the current
body centre and heading. Positive relative query angles point to the robot's
right. The origin and axes remain fixed to the first upright view as the window
rolls. Each new archive also records the registered optical pose, map agreement
counts, and a compressed per-observation evidence layer. The Replay Studio
selector displays metric depth, measured point returns, classified evidence,
changes since the previous observation, and swept clearance. Older archives
retain their original raster encoding.

In `query_local_map`, `step_state` evaluates the next 0.25 m, while `state`
covers the requested distance. Codex receives these status fields only for blocked or unknown regions. Positive VO and occupancy labels remain in the offline diagnostic records. The on-demand measurement `observed_prefix_m` stops at the first unsupported cell
or risk. `obstacle_m` measures from the body centre to the nearest occupied
cell surface in the swept corridor. `obstacle_source` distinguishes current
view and retained history. `sweep_contact_m` measures body-centre travel up to
first contact with a risk, including a measured height edge. The width is a
lower bound on the observed free span over the confirmed prefix, capped at 3 m.
The 0.10 m radius and 1.50 m height approximate the upstream NavMesh agent.
The independent 0.02 m margin is advisory. Clearance only affects the query
and diagnostic view. `map_consistency` compares overlapping trusted evidence,
and local conflicts are highlighted in yellow on the difference view.

Reproduce the three saved RGB-D trajectories on the existing GPU container
from the repository root. The destination must be fresh for each episode.

```bash
run="bev-verify-$(date +%Y%m%d-%H%M%S)"
for id in 57 452 541; do
  docker exec -w /toolkit -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 havln-cma \
    /opt/havln-spatial/bin/python scripts/replay_spatial_map.py \
    "/workspace/agent-runs/codex-p1-r64-4/traces/val_seen-$id" \
    --output-dir "/workspace/agent-runs/$run" || break
done
runs=../havln-workspace/agent-runs
python scripts/compare_spatial_frames.py \
  --before "$runs/spatial-r64-4-verified" --after "$runs/$run" \
  --output-dir "../havln-workspace/$run-figures" \
  val_seen-57/obs_000000 val_seen-57/obs_000045 val_seen-452/obs_000116 val_seen-541/obs_000230
python scripts/serve_agent_replay.py --output-dir "$runs/$run"
```


To compare pre-action map warnings and post-action contact feedback on a saved
active-mode run, replay its original forward actions in the spatial environment.
The simulator labels are read only by this offline evaluator. Remove
`--episodes` to evaluate the full run.

```bash
docker exec -w /toolkit -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e OPENCV_FOR_THREADS_NUM=1 havln-cma /opt/havln-spatial/bin/python scripts/evaluate_contact_feedback.py /workspace/agent-runs/codex-p1-r100-2 --episodes 12 69 556 703 734
```
