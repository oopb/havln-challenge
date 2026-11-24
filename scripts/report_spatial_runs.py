"""Compare completed Codex traces or quantify projected summary size on recorded RGB-D."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from havln_agent.rgbd_map.memory import observation_summary


def read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def lines(path):
    if path.is_file():
        with path.open() as handle:
            for line in handle:
                yield json.loads(line)


def report(trace):
    meta = read(trace/"episode.json",{})
    tools = list(lines(trace/"tools.jsonl"))
    by_id = {}
    sizes, times = [], []
    counts = Counter()
    peak = revisits = 0
    last_visit = None
    for row in lines(trace/"spatial.jsonl"):
        ident = row["observation_id"]
        i = int(ident[4:])
        counts[row["quality"]] += 1
        if row.get("revisit"):
            last_visit = i
            revisits += 1
        if row.get("front"):
            by_id[ident] = observation_summary(row,last_visit is not None and i-last_visit<=4)
            times.append(row["update_ms"])
            peak = max(peak,row["state_arrays_bytes"])
    last = None
    text_bytes = queries = observe = 0
    for tool in tools:
        name = tool.get("call",{}).get("tool")
        result = tool.get("result",{})
        if name in ("query_local_map","query_navigation_history","get_bev_image"):
            queries+=1
        text_bytes+=len(result.get("spatial","").encode())
        if name=="observe":
            observe+=1
            summary = by_id.get(result.get("observation_id"))
            if summary and summary!=last:
                sizes.append(len(summary.encode()))
            last = summary
    offline = read(trace/"spatial_report.json",None)
    metrics = read(trace/"simulator_metrics.json",{}).get("final_metrics",{})
    tokens = read(trace/"codex/codex_usage.json",{}).get("tokens",{})
    return dict(trace=str(trace), mode="offline_overlay" if offline else meta.get("spatial_mode","off"),
                frames=dict(counts), revisit_frames=revisits, peak_state_arrays_bytes=peak,
                update_ms_p50_p95=np.round(np.percentile(times,[50,95]),2).tolist() if times else None,
                observe_calls=observe, map_queries_actually_called=queries, actual_spatial_text_bytes=text_bytes,
                projected_observe_summaries=len(sizes), projected_max_summary_bytes=max(sizes,default=0),
                recorded_session=dict(success=metrics.get("success"),spl=metrics.get("spl"),
                    collisions=(metrics.get("collisions") or {}).get("count"),
                    input_tokens=tokens.get("input_tokens"),cached_input_tokens=tokens.get("cached_input_tokens"),
                    usage_status=tokens.get("status"),cost_usd=None),
                offline_pose_validation=(offline or {}).get("evaluation_only"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces",type=Path,nargs="+")
    args=parser.parse_args()
    for directory in args.traces:
        if not (directory/"episode.json").is_file():
            parser.error("expected an episode trace directory: "+str(directory))
        print(json.dumps(report(directory),ensure_ascii=False))
