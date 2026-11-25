"""Replay RGB-D contact feedback on previously executed forwards. Labels are offline only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from havln_agent.codex_episode import CodexEpisode
from havln_agent.perception import Camera
from havln_agent.rgbd_map.memory import SpatialMemory
from havln_agent.rgbd_map.odometry import RGBDFrame


def rows(path):
    return [json.loads(line) for line in path.open()]


def evaluate(trace, device, totals, elapsed):
    meta = json.loads((trace / 'episode.json').read_text())
    cam = Camera(**meta['camera'])
    settings = dict(meta['spatial_settings'], device=device)
    mapper = SpatialMemory(cam, settings)
    if mapper.vo is None:
        raise RuntimeError(mapper.backend)
    spatial = {r['observation_id']: r for r in rows(trace / 'spatial.jsonl')}
    labels = {r['step_index']: r for r in rows(trace / 'simulator_metrics.jsonl') if r['phase'] == 'action'}

    def frame(path):
        with np.load(trace / path) as data:
            return RGBDFrame(data['rgb'], data['depth'], cam, mapper.near, mapper.far, int(Path(path).stem[4:]))
    counts = Counter()
    previous_blocked = previous_short = False
    for step in rows(trace / 'steps.jsonl'):
        if step['action'] in ('TURN_LEFT', 'TURN_RIGHT'):
            previous_blocked = previous_short = False
        if step['action'] != 'MOVE_FORWARD':
            continue
        pre, post = (spatial[Path(step[key]).stem] for key in ('input_file', 'post_file'))
        front = pre['front']
        blocked = pre['quality'] == 'RELIABLE' and front['step_state'] == 'BLOCKED'
        map_warning = CodexEpisode._depth_warning(front if blocked else None, cam, previous_blocked, previous_short)
        label = labels[step['step']]
        assert label['action'] == 'MOVE_FORWARD'
        hit = bool(label['metrics']['collisions']['is_collision'])
        group = 'hit' if hit else 'nonhit'
        counts[group] += 1
        if map_warning:
            counts['pre_map_' + group] += 1
        elif pre['quality'] == 'RELIABLE' and CodexEpisode._depth_warning(front, cam, previous_blocked, previous_short, mapper.margin):
            counts['added_pre_margin_' + group] += 1
        previous_blocked = blocked
        previous_short = step.get('motion_feedback') in ('side_slide', 'short_forward_step', 'low_forward_progress')
        anomaly = previous_short or step.get('motion_feedback') == 'rgb_unchanged'
        if anomaly:
            counts['original_feedback_' + group] += 1
        pose, _ = CodexEpisode._registered_forward_poses(pre, post, pre['observation_id'], post['observation_id'])
        if pose is None:
            before = frame(step['input_file'])
            mapper.frame = frame(step['post_file'])
            start = time.monotonic()
            motion = mapper.adjacent_level_motion(before)
            elapsed.append(1000 * (time.monotonic() - start))
            counts['pairs'] += 1
            if motion is None:
                counts['unverified_' + group] += 1
            elif not anomaly and CodexEpisode.forward_motion_feedback(motion[1], motion[0], cam.forward_step):
                counts['added_feedback_' + group] += 1

    totals.update(counts)
    print(trace.name, dict(counts), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('--episodes', nargs='+', type=int)
    cli.add_argument('--device', default='auto')
    args = cli.parse_args()
    totals, elapsed = Counter(), []
    traces = sorted((args.run / 'traces').glob('val_seen-*'))
    if args.episodes:
        traces = [args.run / 'traces' / f'val_seen-{i}' for i in args.episodes]
    if not traces:
        cli.error('No val_seen traces found')
    for trace in traces:
        evaluate(trace, args.device, totals, elapsed)
    print('TOTAL', dict(totals), 'fallback_median_ms', round(float(np.median(elapsed)), 2) if elapsed else None)


if __name__ == '__main__':
    main()
