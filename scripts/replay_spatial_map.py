"""Replay canonical RGB-D in observation order. Write only to a fresh output root."""
import argparse
import collections
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from havln_agent.rgbd_map import configure_worker_threads

if __name__ == "__main__":
    configure_worker_threads()

import numpy as np
import yaml

from havln_agent.perception import Camera
from havln_agent.rgbd_map.memory import SpatialMemory


def compare_saved_truth(trace, steps, records):
    # Evaluation only, after mapper processing has finished. Coordinates never
    # enter the online module or Codex tool results.
    metrics = trace/"simulator_metrics.jsonl"
    if not metrics.is_file():
        return None
    prior = None
    errors, false_stationary, forward_n, true_xyz, estimated = [],0,0,[],[]
    for line in metrics.read_text().splitlines():
        m = json.loads(line)
        xyz = m.get("simulator_position_m")
        if xyz is None:
            prior = None
            continue
        xyz = np.asarray(xyz)
        i = m.get("step_index")
        if m.get("phase")=="action" and type(i) is int and 0<=i<len(steps):
            step = steps[i]
            if step["action"]!=m.get("action"):
                prior = None
                continue
            row = records.get(Path(step.get("post_file") or "").stem) or {}
            if prior is not None and step["action"]=="MOVE_FORWARD" and row:
                forward_n+=1
                if row["moved_m"] is not None:
                    actual = np.linalg.norm((xyz-prior)[[0,2]])
                    errors.append(abs(actual-row["moved_m"]))
                    false_stationary+=int(row["stationary"] and actual>.05)
            if row.get("body"):
                true_xyz.append(xyz[[0,2]])
                estimated.append(row["body"][:2])
        prior = xyz
    rmse = None
    if len(estimated)>=3:
        # Habitat horizontal axes and optical forward have opposite handedness.
        X,Y=np.asarray(estimated),np.asarray(true_xyz)*[1,-1]
        X,Y=X-X.mean(axis=0),Y-Y.mean(axis=0)
        u,_,vt=np.linalg.svd(X.T@Y)
        R=u@np.diag([1,np.linalg.det(u@vt)])@vt
        rmse=float(np.sqrt(np.mean(np.sum((X@R-Y)**2,axis=1))))
    return dict(forward_total=forward_n, forward_scored=len(errors),
                abs_forward_error_m_p50_p95=np.round(np.percentile(errors,[50,95]),4).tolist() if errors else None,
                false_stationary_over_5cm=false_stationary, aligned_planar_ate_rmse_m=rmse,
                aligned_samples=len(estimated))


def capture_times(trace, paths):
    archive = trace/"spatial.jsonl"
    if archive.is_file():
        with archive.open() as source:
            stamps = {r["observation_id"]:r.get("captured_at_s") for r in map(json.loads,source)}
        times = [stamps.get(p.stem) for p in paths]
        if (all(isinstance(t,(float,int)) and np.isfinite(t) for t in times)
                and all(a<=b for a,b in zip(times,times[1:]))):
            return times, "archived_capture_time"
    return list(range(len(paths))), "1s_per_observation"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--gpu-id",type=int,default=0)
    args = p.parse_args()
    meta = json.loads((args.trace/"episode.json").read_text())
    config = yaml.safe_load((ROOT/"configs/agent.yaml").read_text())["spatial_map"]
    mapper = SpatialMemory(Camera(**meta["camera"]),config,args.gpu_id)
    dest = args.output_dir/"traces"/args.trace.name
    dest.mkdir(parents=True,exist_ok=False)
    for name in ("observations","episode.json","summary.json","steps.jsonl","tools.jsonl","replay",
                 "codex","simulator_metrics.json","simulator_metrics.jsonl"):
        src = args.trace/name
        if src.exists():
            (dest/name).symlink_to(os.path.relpath(src.resolve(),dest.resolve()))
    paths = sorted((args.trace/"observations").glob("obs_*.npz"))[:args.limit]
    times_s, clock = capture_times(args.trace,paths)
    steps = [json.loads(s) for s in (args.trace/"steps.jsonl").read_text().splitlines()]
    actions = {Path(s['post_file']).stem:s["action"] for s in steps if s.get('post_file')}
    counts, times, errors = collections.Counter(), [], []
    records = {}
    stalled = revisits = spinning = 0
    with (dest/"spatial.jsonl").open("x") as f:
        for pos,path in enumerate(paths):
            index = int(path.stem[4:])
            if index!=pos:
                raise ValueError("missing canonical RGB-D: "+str(pos))
            with np.load(path,allow_pickle=False) as frame:
                row = mapper.update(frame['rgb'],frame['depth'],index,float(times_s[pos]))
            action = actions.get(path.stem)
            f.write(json.dumps(dict(row,action=action,replay_clock=clock),allow_nan=False)+'\n')
            records[path.stem] = {k:row[k] for k in ("body","moved_m","stationary")}
            counts[row['quality']]+=1
            times.append(row['update_ms'])
            stalled += int(action=='MOVE_FORWARD' and row['stationary'] is True)
            revisits += int(row['revisit'] is True)
            spinning += int(row['turn_only'] is True)
            if row["quality"]!="RELIABLE" and len(errors)<3:
                errors.append(row["registration"])
    report = dict(source=str(args.trace),frames=len(times),backend=mapper.backend,quality=counts,
          latency_ms_p50_p95=np.round(np.percentile(times,[50,95]),2).tolist(),
          measured_path_m=mapper.travel,stationary_forward=stalled,revisit_frames=revisits,
          turning_frames=spinning,example_failures=errors,
          evaluation_only=compare_saved_truth(args.trace,steps,records))
    (dest/"spatial_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
