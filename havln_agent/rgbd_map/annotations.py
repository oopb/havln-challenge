"""Episode-local visual notes. Annotations never update occupancy or pose."""
import numpy as np


def surface_sample(calibration, point):
    if calibration is None or point is None:
        return None
    depth,K = calibration
    h,w = depth.shape
    x,y = min(w-1,int(point[0]*w)),min(h-1,int(point[1]*h))
    z = depth[y,x]
    patch = depth[max(0,y-1):y+2,max(0,x-1):x+2]
    # Reject holes and mixed depth near silhouettes. Keep the selected ray.
    if not np.isfinite(patch).all() or np.any(patch<=0) or np.ptp(patch)>.05:
        return None
    return [float((x-K[0,2])*z/K[0,0]),float((y-K[1,2])*z/K[1,1]),float(z)]


def anchor_note(note, record, sample, mount_xz, number):
    if (record.get("quality")!="RELIABLE" or not record.get("body") or
            record.get("observation_id")!=note["observation_id"] or
            record.get("map_consistency",{}).get("state")=="CONFLICT"):
        return None
    x,z,yaw = record["body"]
    entry = dict(note,id=number,kind="viewpoint",xz_m=[x,z],view_yaw_deg=yaw)
    if record.get("base_elevation_m") is not None:
        entry["view_elevation_m"] = record["base_elevation_m"]
    if sample is not None and record.get("world_from_camera") is not None:
        pose = np.asarray(record["world_from_camera"])
        world = pose[:3,:3] @ sample + pose[:3,3]
        entry.update(kind="observed_surface",xz_m=np.round(world[[0,2]]+mount_xz,3).tolist())
    return entry


def visible_notes(entries, record):
    if not record.get("grid_cells"):
        return []
    origin = np.asarray(record["origin_cell"])
    visible = []
    for entry in reversed(entries):
        cell = np.asarray(entry["xz_m"])/record["cell_m"]-origin
        if np.all(cell>=0) and np.all(cell<record["grid_cells"]):
            visible.append(entry)
            if len(visible)==5:
                break
    return visible[::-1]


def relative_note(entry, record):
    """Locate the recorded viewpoint or surface relative to the current heading."""
    x, z, yaw = record["body"]
    dx, dz = np.asarray(entry["xz_m"]) - [x, z]
    distance = float(np.hypot(dx, dz))
    located = dict(entry, planar_distance_m=round(distance, 2))
    if entry.get("view_elevation_m") is not None and record.get("base_elevation_m") is not None:
        located["rise_since_view_m"] = round(record["base_elevation_m"] - entry["view_elevation_m"], 2)
    if distance >= record["cell_m"]:
        located["bearing_right_deg"] = round(float((np.degrees(np.arctan2(dx, dz)) - yaw + 180) % 360 - 180), 1)
    return located
