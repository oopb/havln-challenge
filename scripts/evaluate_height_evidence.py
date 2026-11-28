"""Compare static height fusion on exactly the same archived RGB-D poses and forward actions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from havln_agent.rgbd_map import configure_worker_threads

configure_worker_threads()
import numpy as np
from havln_agent.perception import Camera
from havln_agent.rgbd_map.grid import RollingGrid, body_pose
from havln_agent.rgbd_map.odometry import DepthFrame


def rows(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def historical(front):
    return (front.get("step_state"), front.get("first_contact_kind"), front.get("obstacle_source")) == (
        "BLOCKED", "occupancy", "history")


def evaluate(trace):
    import cv2
    cv2.setNumThreads(1)
    meta = json.loads((trace/"episode.json").read_text())
    cfg, cam = meta["spatial_settings"], Camera(**meta["camera"])
    grids = [RollingGrid(cfg["size_m"], cfg["cell_m"], cfg["dynamic_ttl_s"], height_bands=flag)
             for flag in (False, True)]
    actions = {Path(step["input_file"]).stem: step["step"] for step in rows(trace/"steps.jsonl")
               if step["action"] == "MOVE_FORWARD"}
    last = None
    predictions = []
    for row in rows(trace/"spatial.jsonl"):
        identifier = row["observation_id"]
        front = row["front"]
        pair = [front, front]
        if row["world_from_camera"] is not None:
            pose = np.asarray(row["world_from_camera"])
            stamp = row["captured_at_s"]
            identical = row["skip_reason"] == "identical_rgbd" and last is not None
            if identical:
                frame = last[0]
            else:
                with np.load(trace/"observations"/(identifier+".npz")) as data:
                    frame = DepthFrame(data["depth"], cam, *row["depth_range_m"])
            reg = row["registration"]
            previous = None if "resection" in reg.get("reason", "") else last
            for idx, grid in enumerate(grids):
                if identical:
                    grid.current_stamp = stamp
                    grid.dynamic[grid.current_hits & grid.suspect] = stamp
                else:
                    grid.integrate(frame, pose, previous, cam, stamp, traversed=(
                        previous is not None and row["moved_m"] is not None and reg.get("matched_key") is None))
                if identifier in actions:
                    labels = grid.labels(stamp)
                    edges = grid.drop_edges(cam.max_step_height)
                    labels[(labels < 2) & edges] = 5
                    center, heading = body_pose(pose, cam)
                    pair[idx] = grid.corridor(labels,center,heading,cam.robot_radius,min(2.,cfg["max_depth_m"]),
                                              cam.forward_step,cfg["safety_margin_m"],edges=edges)
            last = frame, pose
        elif identifier == "obs_000000":
            # Frame zero defines the VO origin even before registration is confirmed.
            with np.load(trace/"observations"/(identifier+".npz")) as data:
                last = DepthFrame(data["depth"], cam, *row["depth_range_m"]), np.eye(4)
        if identifier in actions:
            predictions.append((actions[identifier], front, *pair))
    # Scoring is post hoc; simulator metrics never enter either grid.
    truth = {r["step_index"]:r for r in rows(trace/"simulator_metrics.jsonl")}
    counts = Counter()
    for index, archived, before, after in predictions:
        if (historical(before),before["step_state"]) != (historical(archived),archived["step_state"]):
            counts["baseline_replay_mismatch"] += 1
        event = truth[index]
        contact = bool(event["metrics"]["collisions"]["is_collision"])
        distance = np.linalg.norm(np.asarray(event["simulator_position_m"])-truth[index-1]["simulator_position_m"])
        outcome = "collision" if contact else "full_no_contact" if distance >= .9*cam.forward_step else "short_no_contact"
        counts["actions"] += 1
        if historical(after):
            counts["candidate_history_"+outcome] += 1
        if historical(before):
            counts["old_history_"+outcome] += 1
            if after["step_state"] == "BLOCKED":
                counts["still_blocked_"+outcome] += 1
        elif historical(after):
            counts["new_history_"+outcome] += 1
        if contact:
            counts["old_blocked_collision"] += before["step_state"] == "BLOCKED"
            counts["new_blocked_collision"] += after["step_state"] == "BLOCKED"
            if before["step_state"] == "BLOCKED" and after["step_state"] != "BLOCKED":
                counts["lost_blocked_collision"] += 1
    return trace.name, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--episodes", nargs="+", help="split-qualified trace names")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    traces = args.run/"traces"
    selected = [traces/e for e in args.episodes] if args.episodes else sorted(traces.glob("val_*-*"))
    total = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for name, counts in pool.map(evaluate, selected):
            total.update(counts)
            print(name, json.dumps(counts), flush=True)
    print("TOTAL", json.dumps(total, sort_keys=True))
