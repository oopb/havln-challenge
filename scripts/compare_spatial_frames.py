"""Draw selected before/after observations using the same causal decoder as Replay Studio."""
import argparse
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from havln_agent.perception import Camera
from havln_agent.replay_server import EpisodeReplay, ReplaySource
from havln_agent.rgbd_map.odometry import DepthFrame, transform


def raw_depth(replay, row):
    raw = replay.source.trace(replay.episode,'observations/'+row['observation_id']+'.npz')
    with np.load(io.BytesIO(raw),allow_pickle=False) as frame:
        return DepthFrame(frame['depth'],Camera(**replay.camera),*row['depth_range_m'])


def floor_probe(before, after, row):
    # Only the first, upright view: all coordinates come straight from depth.
    cam = Camera(**after.camera)
    frame = raw_depth(after,row)
    p = frame.points
    h = cam.camera_height-p[...,1]
    normal = np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0))
    norm = np.linalg.norm(normal,axis=2)
    low = (h < -cam.max_step_height) & (abs(normal[...,1]) > .98*norm) & (norm>1e-8)
    x,z = (np.floor((p[...,[0,2]]+[cam.camera_x,cam.camera_z])/row['cell_m']).astype(int)
           -row['origin_cell']).transpose(2,0,1)
    n = row['grid_cells']
    inside = (x>=0)&(z>=0)&(x<n)&(z<n)&(frame.depth>0)
    floor = np.full((n,n),np.inf)
    use = inside & low
    np.minimum.at(floor,(z[use],x[use]),h[use])
    candidate = np.isfinite(floor)
    delta = h[inside]-floor[z[inside],x[inside]]
    above = (delta>.04)&(delta<cam.robot_height)
    candidate[z[inside][above],x[inside][above]] = False
    result = dict(cells=int(candidate.sum()))
    for key,replay in [('before',before),('after',after)]:
        labels = replay._bev_labels(row['observation_id'])
        if replay is after:
            labels = labels&3
        result[key] = dict(blocked=int(np.sum(labels[candidate]==2)),
                           free=int(np.sum(labels[candidate]==1)))
    return result


def revisit_probe(replay, row, old):
    # Reproject measured near-vertical returns. Keep mismatches and occlusions
    # in the denominator. No ground-truth pose or map labels enter this check.
    a,b = raw_depth(replay,old),raw_depth(replay,row)
    anchor,pose = np.array(old['world_from_camera']),np.array(row['world_from_camera'])
    p = a.points
    normal = np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0))@anchor[:3,:3].T
    norm = np.linalg.norm(normal,axis=2)
    pts = transform(p[(a.depth>0)&(norm>1e-8)&(abs(normal[...,1])<.25*norm)],
                    np.linalg.inv(pose)@anchor)
    u,v,valid = b.pixels(pts)
    valid &= b.depth[v,u]>0
    residual = abs(b.depth[v[valid],u[valid]]-pts[valid,2])
    return dict(reference=old['observation_id'],observation=row['observation_id'],
                samples=len(residual),median_axial_residual_m=float(np.median(residual)) if len(residual) else None,
                within_5cm=float(np.mean(residual<.05)) if len(residual) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('frames', nargs='+', metavar='EPISODE/obs_NNNNNN')
    args = parser.parse_args()
    sources = [ReplaySource(args.before), ReplaySource(args.after)]
    args.output_dir.mkdir(parents=True,exist_ok=True)
    sheets = {
        'comparison': [('RGB',1,'rgb'),('Depth (metres)',1,'metric_depth'),
                       ('Previous BEV',0,'bev'),('Revised BEV',1,'bev')],
        'geometry': [('Measured point returns',1,'bev_cloud'),('Current fusion evidence',1,'bev_class'),
                     ('Change since previous observation',1,'bev_diff'),('Reference body clearance',1,'bev_clearance')],
    }
    cache = {}
    metrics = {}
    for name,columns in sheets.items():
        image = Image.new('RGB',(300*len(columns),367*len(args.frames)+24),(28,33,42))
        draw = ImageDraw.Draw(image)
        for col,(title,_,_) in enumerate(columns):
            draw.text((300*col+4,4),title,fill='white')
        for i,frame in enumerate(args.frames):
            ep,key = frame.split('/')
            if ep not in cache:
                cache[ep] = [EpisodeReplay(s,ep) for s in sources]
            y = 24 + i*367
            draw.text((4,y+4),frame,fill='yellow')
            for col,(_,version,ch) in enumerate(columns):
                replay = cache[ep][version]
                if ch=='bev_class' and replay.spatial[key].get('skip_reason'):
                    draw.text((col*300+4,y+50),'Fusion skipped',fill='white')
                    continue
                tile = Image.open(io.BytesIO(replay.frame(key,ch))).convert('RGB')
                tile.thumbnail((300,337))
                image.paste(tile,(col*300+(300-tile.width)//2,y+24))
            if frame not in metrics:
                metrics[frame] = {}
                for version,replay in zip(('before','after'),cache[ep]):
                    row = replay.spatial[key]
                    labels = replay._bev_labels(key)
                    if row.get('raster_version')==2:
                        labels = labels & 3
                    metrics[frame][version] = dict(front=row['front'],quality=row['quality'],
                        map_consistency=row.get('map_consistency'),
                        cells=dict(zip(('unknown','free','blocked','dynamic','path_overlay_v1'),
                                       np.bincount(labels.ravel(),minlength=5).tolist())))
        image.save(args.output_dir/(name+'.png'))
    verification = {}
    for ep,(before,after) in cache.items():
        checks = []
        for row in after.spatial.values():
            old = row['registration'].get('verified_place')
            if old is not None:
                checks.append(revisit_probe(after,row,after.spatial['obs_%06d'%old]))
        verification[ep] = dict(first_view_lower_floor=floor_probe(before,after,after.spatial['obs_000000']),
                                verified_revisit_depth=checks)
    (args.output_dir/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (args.output_dir/'frames.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':
    main()
