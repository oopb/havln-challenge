"""Offline next-action collision prediction. Simulator labels never enter the controller."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from havln_agent.perception import Camera, Geometry, Observation
from havln_agent.rgbd_map.display import decode
from havln_agent.codex_episode import CodexEpisode


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def geometry(trace, filename, cam):
    with np.load(trace / filename) as data:
        return Geometry(Observation(None, data["depth"], "", 0, float(data["pitch_deg"])), cam, 0)


def supported_entry(g, radius, min_height, patch):
    """Earliest disk contact with all returns in one contiguous pixel patch."""
    use = g.valid & (g.height > min_height) & (g.height < g.camera.robot_height)
    use &= (g.z > 0) & (np.abs(g.x) < radius) & (g.z <= 4*g.camera.forward_step + radius)
    rr, cc = np.nonzero(use)
    if not len(rr):
        return np.inf
    roi = np.s_[rr.min():rr.max()+1, cc.min():cc.max()+1]
    mask = use[roi]
    if min(mask.shape) < patch:
        return np.inf
    cap = np.sqrt(np.maximum(0, radius**2 - g.x[roi]**2))
    entry = np.where(mask, np.maximum(0., g.z[roi] - cap), np.inf)
    # Separable sliding maximum, including every possible patch origin.
    for axis in (0, 1):
        entry = np.max(np.lib.stride_tricks.sliding_window_view(entry, patch, axis=axis), axis=-1)
    return float(entry.min())


def leading_cells(record, raster, cam):
    """Test positive evidence at grid cell centres, independently of unknown space."""
    cell = record["cell_m"]
    x, z, yaw = record["body"]
    center = np.array([x, z])
    grid_center = np.floor(center/cell).astype(int) - record["origin_cell"]
    span = int(np.ceil((cam.forward_step + cam.robot_radius)/cell)) + 1
    x0,z0 = np.maximum(0, grid_center-span)
    x1,z1 = np.minimum(raster.shape[::-1], grid_center+span+1)
    tile = raster[z0:z1, x0:x1]
    iz, ix = np.nonzero(((tile & 3) >= 2) | ((tile & 16) != 0))
    xy = (np.column_stack((ix+x0, iz+z0)) + record["origin_cell"] + .5)*cell-center
    heading = np.array([np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))])
    along = xy @ heading
    lateral = xy @ np.array([heading[1], -heading[0]])
    inside = np.hypot(lateral, np.maximum(0., along-cam.forward_step)) <= cam.robot_radius
    return along[inside], (tile[iz,ix][inside] & 8) != 0


def samples(trace, building, rows, map_only):
    cam = Camera(**json.loads((trace / "episode.json").read_text())["camera"])
    metrics = {r["step_index"]:r for r in read_rows(trace/"simulator_metrics.jsonl") if r["phase"] == "action"}
    spatial = trace/"spatial.jsonl"
    maps = {r["observation_id"]:r for r in read_rows(spatial)} if spatial.exists() else {}
    steps = read_rows(trace/"steps.jsonl")
    forward_ids = {Path(s["input_file"]).stem for s in steps if s["action"] == "MOVE_FORWARD"}
    raster = None
    cells = {}
    for oid, row in maps.items():
        if "raster" in row:
            raster = decode(row, raster)
            if oid in forward_ids and row.get("body") and row["quality"] == "RELIABLE":
                cells[oid] = leading_cells(row, raster, cam)
    # Only low views actually observed by the model at the current stance.
    low_observations = {}
    for call in read_rows(trace/"tools.jsonl"):
        res = call["result"]
        view_returned = call["call"]["tool"] == "observe" or (
            call["call"]["tool"] == "step" and res.get("depth_sent") is True)
        if view_returned and res.get("pitch_deg", 0) < 0:
            low_observations.setdefault(res["executed_actions"], []).append(res["observation_id"])
    low = None
    previous_blocked = False
    previous_short = False
    for step in steps:
        index = step["step"]
        for oid in low_observations.get(index, []):
            low = geometry(trace, "observations/"+oid+".npz", cam)
        action = step["action"]
        if action in ("TURN_LEFT", "TURN_RIGHT"):
            low = None
            previous_blocked = previous_short = False
        if action != "MOVE_FORWARD":
            continue
        assert metrics[index]["action"] == action
        collision = metrics[index]["metrics"]["collisions"]["is_collision"]
        frame = Path(step["input_file"]).stem
        g = geometry(trace, step["input_file"], cam)
        risk = g.forward_body_risk() or {}
        front = maps.get(frame, {}).get("front", {})
        blocked = front.get("pose") == "RELIABLE" and front.get("step_state") == "BLOCKED"
        dynamic = front.get("dynamic_m")
        hazard = blocked and (front.get("height_edge_within_step") is True
                              or (dynamic is not None and dynamic <= cam.forward_step + cam.robot_radius)
                              or front.get("obstacle_source") == "current_view")
        has_low = low is not None
        low_risk = has_low and bool(low.forward_body_risk(below_level_only=True))
        flags = {"body":bool(risk), "low":low_risk, "map":blocked, "map_specific":hazard,
                 "edge":g.near_surface_at_lower_edge(), "opening":bool(g.opening_alignment())}

        for margin in (() if map_only else (0., .02, .05, .10)):
            for height in (.08, cam.max_step_height + .03):
                for patch in (2, 4):
                    key = f"m{margin:.2f}_h{height:.2f}_p{patch}"
                    entry = supported_entry(g, cam.robot_radius+margin, height, patch)
                    for horizon in (1., 1.5, 2., 3.):
                        live = entry <= horizon*cam.forward_step
                        name = key+f"_s{horizon:.1f}"
                        flags[name] = live
                        flags[name+"_and_map"] = live and blocked
                        flags[name+"_or_specific"] = live or hazard
                        flags[name+"_and_map_or_specific"] = (live and blocked) or hazard
        along, visited = cells.get(frame, (np.empty(0), np.empty(0, bool)))
        for start in (0., .5, 1.):
            for fresh in (False, True):
                amount = np.count_nonzero((along >= start*cam.robot_radius) & (~visited if fresh else True))
                for support in (1, 2, 4, 8):
                    flags[f"leading_{start}_{int(fresh)}_{support}"] = amount >= support
        # Historical occupancy can disagree with a robot that just traversed
        # that approach. Distinguish entry from persistence, using past actions only.
        fresh_risk = blocked and (not previous_blocked or previous_short)
        flags["map_entry"] = blocked and not previous_blocked
        flags["map_after_short"] = blocked and previous_short
        flags["map_entry_or_short"] = CodexEpisode._depth_warning(
            front if blocked else None, cam, previous_blocked, previous_short) is not None
        flags["specific_or_short"] = hazard or (blocked and previous_short)
        flags["specific_or_entry_or_short"] = hazard or fresh_risk
        previous_blocked = blocked
        previous_short = False
        before = maps.get(frame, {})
        after = maps.get(Path(step['post_file']).stem, {})
        if before and after:
            pose, position = CodexEpisode._registered_forward_poses(before, after, frame, Path(step['post_file']).stem)
            if pose is not None:
                start, direction = pose
                delta = position - start
                previous_short = (delta @ direction < .9 * cam.forward_step or
                                  abs(delta @ np.array([direction[1], -direction[0]])) > .1 * cam.forward_step)
        flags["legacy_geometry"] = bool(risk or flags["edge"] or flags["opening"] or low_risk or g.occluded_side())
        flags["geometry_plus_entry_or_short"] = flags["legacy_geometry"] or flags["map_entry_or_short"]
        low = None
        rows.append((building, trace.name, index, frame, collision, has_low, flags))


def measure(rows, name):
    tp = fp = positives = 0
    hit_episodes = set()
    for _, ep, _, _, hit, _, flags in rows:
        positives += int(hit)
        if flags[name]:
            tp += int(hit)
            fp += int(not hit)
            if hit:
                hit_episodes.add(ep)
    return dict(tp=tp, fp=fp, fn=positives-tp, tn=len(rows)-positives-fp,
                precision=tp/max(1,tp+fp), recall=tp/max(1,positives),
                fpr=fp/max(1,len(rows)-positives), hit_episodes=len(hit_episodes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map-only", action="store_true", help="Evaluate archived map sequences without scanning the depth parameter grid")
    parser.add_argument("--max-fpr", type=float, default=.03, help="Training false positive rate ceiling")
    parser.add_argument("--frozen", help="Apply a rule already selected in a different run")
    args = parser.parse_args()
    with gzip.open(args.dataset) as f:
        buildings = {str(e["episode_id"]):e["scene_id"] for e in json.load(f)["episodes"]}
    traces = sorted((args.run/"traces").glob("val_seen-*"))
    groups = sorted({buildings[t.name.split("-")[-1]] for t in traces})
    random.Random(68).shuffle(groups)
    held = set(groups[::3])
    rows = []
    for t in traces:
        samples(t, buildings[t.name.split("-")[-1]], rows, args.map_only)
    train = [r for r in rows if r[0] not in held]
    test = [r for r in rows if r[0] in held]
    names = list(rows[0][-1])
    scores = {n:measure(train, n) for n in names}
    # At the requested false-alarm ceiling, prefer broader
    # episode support and fewer false alarms at equal training recall.
    eligible = [n for n in names if scores[n]["fpr"] <= args.max_fpr and scores[n]["hit_episodes"] >= 3]
    if args.frozen and args.frozen not in scores:
        parser.error("Frozen rule is unavailable with the selected scan options")
    if not args.frozen and not eligible:
        parser.error("No rule met the training false-alarm and episode-support criteria")
    chosen = args.frozen or max(eligible, key=lambda n:(scores[n]["tp"], scores[n]["hit_episodes"], -scores[n]["fp"]))
    args.output.mkdir(parents=True, exist_ok=True)
    first_hits = {}
    for _, ep, _, _, hit, _, flags in test:
        if hit:
            first_hits.setdefault(ep, flags[chosen])
    report = dict(run=args.run.name, held_buildings=sorted(held), train_buildings=len(groups)-len(held),
                  total_buildings=len(groups), chosen=chosen, train_steps=len(train), test_steps=len(test),
                  selection="frozen" if args.frozen else "training", candidate_count=len(scores),
                  held_first_collision_episodes=len(first_hits), held_first_collision_warned=sum(first_hits.values()),
                  train=scores, test={n:measure(test,n) for n in dict.fromkeys([chosen,"body","edge","low","opening","map","map_specific","map_entry_or_short","legacy_geometry","geometry_plus_entry_or_short"])},
                  held_low_views=sum(r[-2] for r in test), held_collision_with_low=sum(r[-2] and r[4] for r in test))
    (args.output/"report.json").write_text(json.dumps(report,indent=2))
    with (args.output/"predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["building","episode","step_0based","before","holdout","collision","baseline_body","legacy_geometry","warning"])
        for scene,ep,i,frame,hit,_,flags in rows:
            writer.writerow([scene,ep,i,frame,scene in held,hit,flags["body"],flags["legacy_geometry"],flags[chosen]])
    print(json.dumps({k:v for k,v in report.items() if k not in ("held_buildings","train")},indent=2))
    print("Frozen rule on training buildings" if args.frozen else "Training winner", scores[chosen])


if __name__ == "__main__":
    main()
