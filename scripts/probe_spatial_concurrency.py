"""Compare cold and warm Hybrid RGB-D registration on the same saved frame pair."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from havln_agent.rgbd_map import configure_worker_threads


def worker(trace, indices, barrier, startup, output):
    try:
        import numpy as np
        from havln_agent.perception import Camera
        from havln_agent.rgbd_map.odometry import Odometry, RGBDFrame, gpu_memory_snapshot

        meta = json.loads((trace / "episode.json").read_text())
        cam = Camera(**meta["camera"])
        settings = meta["spatial_settings"]
        near, far = settings["min_depth_m"], settings["max_depth_m"]
        frames = []
        for index in indices:
            with np.load(trace / "observations" / ("obs_%06d.npz" % index)) as saved:
                frames.append(RGBDFrame(saved["rgb"], saved["depth"], cam, near, far, index))
        barrier.wait()
        results = []
        for phase in ("cold", "warm"):
            with startup if startup is not None and phase == "cold" else nullcontext():
                if phase == "cold":
                    vo = Odometry(settings["keyframes"], far, "CUDA:0")
                if phase == "warm":
                    frames[1].index += 1
                start = time.monotonic()
                transform, metrics = vo.match(*frames)
                results.append(dict(phase=phase, valid=transform is not None,
                                    seconds=round(time.monotonic()-start, 3), **metrics))
            if barrier.wait() == 0:
                # All contexts remain alive through this sample (not a peak).
                results[-1]["gpu_memory_mib"] = gpu_memory_snapshot()
            barrier.wait()
        output.put(results)
    except Exception as error:
        barrier.abort()
        output.put([dict(phase="worker_error", error=repr(error))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--frames", type=int, nargs=2, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--stagger-init", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    configure_worker_threads()
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(args.workers, timeout=300)
    lock = ctx.Lock() if args.stagger_init else None
    output = ctx.Queue()
    processes = [ctx.Process(target=worker, args=(args.trace, args.frames, barrier, lock, output))
                 for _ in range(args.workers)]
    try:
        for process in processes:
            process.start()
        rows = [r for _ in processes for r in output.get(timeout=600)]
    finally:
        barrier.abort()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=2)
                if process.is_alive():
                    process.terminate()
                    process.join()
    for phase in ("cold", "warm", "worker_error"):
        group = [r for r in rows if r["phase"] == phase]
        if group:
            times = sorted(r["seconds"] for r in group if "seconds" in r)
            print(json.dumps(dict(gpu_memory_mib=next((r["gpu_memory_mib"] for r in group if "gpu_memory_mib" in r), []),
                                  median_seconds=times[len(times)//2] if times else None, phase=phase, workers=len(group), valid=sum(bool(r.get("valid")) for r in group),
                                  cpu_retries=sum(r.get("registration_device") == "CPU:0" for r in group),
                                  reasons=Counter(r.get("reason") for r in group if not r.get("valid")),
                                  example=next((r for r in group if not r.get("valid") or r.get("registration_device") == "CPU:0"),group[0]))))
    return int(not all(r.get("valid") for r in rows))


if __name__ == "__main__":
    sys.exit(main())
