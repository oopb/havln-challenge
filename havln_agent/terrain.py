"""Measured local support for one body sweep; semantic stair labels grant no motion."""
import math
import numpy as np


def measured_planes(geometry):
    """Separate horizontal support patches from risers/walls using RGB-D normals."""
    g=geometry
    points=np.stack((g.x,g.height,g.z),axis=-1)
    dx=points[:,2:]-points[:,:-2]
    dy=points[2:]-points[:-2]
    normals=np.cross(dx[1:-1],dy[:,1:-1])
    length=np.linalg.norm(normals,axis=-1)
    flat=np.zeros_like(g.valid)
    flat[1:-1,1:-1]=(abs(normals[...,1])>=.98*np.maximum(length,1e-12))&(length>1e-9)
    flat &= g.valid & ~g.human_mask & (g.z>-.25) & (g.z<1.5) & (abs(g.height)<1.)
    # Neighbouring horizontal patches at different heights are fitted separately.
    levels=np.round(np.where(flat,g.height,0)/.02).astype(int)
    bins,counts=np.unique(levels[flat],return_counts=True)
    peaks=sorted(zip(bins,counts),key=lambda item:-item[1])
    planes=[]
    used=np.zeros_like(flat)
    for level,count in peaks:
        if count<24:continue
        mask=flat & ~used & (abs(g.height-level*.02)<=.035)
        if mask.sum()<32:continue
        x,z,h=g.x[mask],g.z[mask],g.height[mask]
        design=np.column_stack((x,z,np.ones_like(x)))
        fit,_,rank,_=np.linalg.lstsq(design,h,rcond=None)
        residual=abs(design@fit-h)
        if rank<3 or np.linalg.norm(fit[:2])>.12 or np.quantile(residual,.9)>.04:continue
        # Keep only pixels explained by this plane; never erase the rest of a box.
        support=g.valid & ~g.human_mask & (abs(g.height-(fit[0]*g.x+fit[1]*g.z+fit[2]))<=.035)
        support &= (g.x>=x.min()-.02)&(g.x<=x.max()+.02)&(g.z>=z.min()-.02)&(g.z<=z.max()+.02)
        used |= mask
        planes.append(dict(height_m=float(np.median(h)),fit=[float(v) for v in fit],
            x_min=float(x.min()),x_max=float(x.max()),z_min=float(z.min()),z_max=float(z.max()),
            residual_p90_m=float(np.quantile(residual,.9)),points=int(mask.sum()),mask=support,flat_pixels=mask))
    return planes


def review(geometry, angle=0., *, measured_only=False):
    g=geometry
    planes=g.support_planes
    radius=g.camera.robot_radius+g.margin
    step=g.camera.forward_step
    along=-g.x*math.sin(angle)+g.z*math.cos(angle)
    across=g.x*math.cos(angle)+g.z*math.sin(angle)
    support=np.zeros_like(g.valid)
    for plane in planes:
        support |= plane['flat_pixels'] if measured_only else plane['mask']
    proof=dict(status='UNKNOWN',source='current_depth_local_support',terrain_certified=False,
        scope='next_atomic_step_only',reason='next_step_support_not_observed',
        planes=[{k:v for k,v in p.items() if k not in ('mask','flat_pixels')} for p in planes],
        samples=[],angle_rad=float(angle),max_step_height_m=g.camera.max_step_height)
    # Start beyond the current physical footprint. Do not demand a 1-2 m route.
    stations=np.arange(g.camera.robot_radius+.025,step+radius+.001,.05)
    near_origin = np.hypot(g.x,g.z)<=g.camera.robot_radius+.035
    anchors=[p['height_m'] for p in planes if np.any(p['flat_pixels' if measured_only else 'mask'] & near_origin)
        and abs(p['height_m'])<=g.camera.max_step_height]
    previous=min(anchors,key=abs) if anchors else 0.
    proof['initial_height_m']=float(previous)
    for station in stations:
        lateral=math.sqrt(max(0,radius**2-max(0,station-step)**2))
        region=(abs(along-station)<.035)&(abs(across)<=lateral+.025)&support
        heights=g.height[region]
        sample=dict(along_m=round(float(station),3),required_half_width_m=round(lateral,3),points=int(region.sum()))
        if heights.size<12:
            proof['samples'].append(sample)
            return proof
        height=float(np.median(heights))
        spread=float(np.quantile(heights,.98)-np.quantile(heights,.02))
        if spread>g.camera.max_step_height+.01:
            proof.update(status='BLOCKED',reason='measured_footprint_spans_dangerous_height_change')
            proof['samples'].append(dict(sample,height_spread_m=spread))
            return proof
        x=np.sort(across[region])
        sample.update(height_m=height,observed_across_m=[float(x.min()),float(x.max())])
        proof['samples'].append(sample)
        gaps = []
        if x.min()>-lateral+.025:
            gaps.append("left")
        if x.max()<lateral-.025:
            gaps.append("right")
        if len(x)>1 and np.diff(x).max()>.04:
            gaps.append("interior")
        if gaps:
            sample["unobserved"] = gaps
            return proof
        if abs(height-previous)>g.camera.max_step_height+.01:
            proof.update(status='BLOCKED',reason='measured_step_or_drop_exceeds_collision_model')
            return proof
        previous=height
    proof.update(status='SUPPORTED',reason=None,direction='DOWN' if previous-proof['initial_height_m']<-.06 else 'UP' if previous-proof['initial_height_m']>.06 else 'LEVEL',
        end_height_m=previous)
    return proof


def visible_treads(g):
    """Report ordered, measured height edges; a single edge cannot establish a stair flight."""
    radius = g.camera.robot_radius
    # A plane fit can span a hole. Count only pixels with measured horizontal normals.
    planes = g.support_planes
    bands = 5
    result = []
    turns = min(2, int(g.camera.hfov / (2 * g.camera.turn_angle)))
    for offset in range(-turns, turns + 1):
        angle = offset * g.camera.turn_angle
        yaw = math.radians(angle)
        along = g.z * math.cos(yaw) + g.x * math.sin(yaw)
        across = g.x * math.cos(yaw) - g.z * math.sin(yaw)
        patches = []
        for plane in planes:
            mask = plane["flat_pixels"] & plane["mask"] & (along > 0) & (along < 1.5)
            centre = mask & (abs(across) < radius / bands)
            if centre.sum() < 6:
                continue
            near, middle, far = np.quantile(along[centre], [.05, .5, .95])
            patches.append((middle, near, far, plane["height_m"], mask))
        patches.sort(key=lambda patch: patch[0])
        def ordered(a, b):
            return b[1] > a[1] and b[2] > a[2] and b[1] - a[2] <= g.camera.forward_step

        candidate = None
        for i, (first, second) in enumerate(zip(patches, patches[1:])):
            dh = second[3] - first[3]
            if (abs(first[3]) > g.camera.max_step_height or not ordered(first, second)
                    or not .06 <= abs(dh) <= g.camera.max_step_height + .01):
                continue
            # A descending tread can hide the next nosing. Describe only the
            # current pair unless another ordered patch corroborates the flight.
            changes = 1
            if i + 2 < len(patches):
                third = patches[i+2]
                next_dh = third[3] - second[3]
                if (ordered(second, third) and dh * next_dh > 0
                        and .06 <= abs(next_dh) <= g.camera.max_step_height + .01):
                    changes = 2
            section = second[4] & (abs(along - second[0]) <= radius / 2)
            lanes = np.linspace(-radius, radius, bands + 1)
            counts, _ = np.histogram(across[section], bins=lanes)
            observed = counts >= 3
            if not observed[bands//2] or observed.sum() < 3:
                continue
            above = (g.valid & (along > 0) & (along <= second[0]) & (abs(across) <= radius)
                     & (g.height > max(first[3], second[3]) + g.camera.max_step_height)
                     & (g.height < first[3] + g.camera.robot_height))
            item = dict(successive_height_changes=changes, bearing_right_deg=angle, along_m=round(float(second[1]), 2),
                        height_change_m=round(dh, 2), observed_body_strips=int(observed.sum()),
                        total_body_strips=bands)
            missing = [side for side, seen in zip(("left", "right"), observed[[0, -1]]) if not seen]
            if missing:
                item["unobserved_edges"] = missing
            occupied = [side for side, zone in (("left", across < -radius/bands),
                        ("centre", abs(across) <= radius/bands), ("right", across > radius/bands))
                        if np.count_nonzero(above & zone) >= 6]
            if occupied:
                item["raised_return_in_approach"] = occupied
            if candidate is None or changes == 2:
                candidate = item
            if changes == 2:
                break
        if candidate:
            result.append(candidate)
    return result


def _level_patch(g, along, across, floor, limit):
    """Find the closest observed body-sized level patch in this strip."""
    radius = g.camera.robot_radius
    spacing = radius / 2
    edges = np.arange(radius, limit + 1e-8, spacing)
    if len(edges) < 5:
        return None
    inside = (along >= edges[0]) & (along <= edges[-1]) & (abs(across) <= radius)
    measured = floor & inside
    if not measured.any():
        return None
    counts, _, _ = np.histogram2d(along[measured], across[measured],
                                  bins=(edges, np.linspace(-radius, radius, 6)))
    occupied = inside & g.obstacles
    blocked, _ = np.histogram(along[occupied], bins=edges)
    covered = (counts >= 3).all(axis=1) & (blocked == 0)
    for i in range(len(covered) - 3):
        if covered[i:i+4].all():
            return [round(float(edges[i]), 2), round(float(edges[i+4]), 2)]
    return None


def stair_approaches(g):
    """Pair visible treads with first-step measurements in the same bearing."""
    treads = visible_treads(g)
    result = {"tread_evidence": treads or "UNKNOWN"}
    by_angle = {t["bearing_right_deg"]: t for t in treads}
    floor = np.zeros_like(g.valid)
    for plane in g.support_planes:
        floor |= plane["flat_pixels"] & (abs(g.height) < .06)
    has_floor = floor.any()
    turns = min(2, int(g.camera.hfov / (2 * g.camera.turn_angle)))
    patches = []
    for offset in range(-turns, turns + 1):
        bearing = offset * g.camera.turn_angle
        yaw = math.radians(bearing)
        tread = by_angle.get(bearing)
        if has_floor:
            along = g.z * math.cos(yaw) + g.x * math.sin(yaw)
            across = g.x * math.cos(yaw) - g.z * math.sin(yaw)
            span = _level_patch(g, along, across, floor, tread["along_m"] if tread else 1.5)
            if span:
                patches.append((span[0], abs(bearing), bearing, span))
        if tread is None and (treads or offset != 0):
            continue
        # review uses left-positive angles; tool bearings are right-positive.
        proof = review(g, -yaw, measured_only=True)
        if proof["status"] == "SUPPORTED":
            detail = {"floor_delta_m": round(proof["end_height_m"] - proof["initial_height_m"], 2)}
        else:
            sample = proof["samples"][-1]
            if proof["status"] == "BLOCKED":
                detail = {"height_risk_at_m": sample["along_m"]}
            else:
                detail = {"floor_unobserved_at_m": sample["along_m"]}
                if "unobserved" in sample:
                    detail["unobserved"] = sample["unobserved"]
        if tread is None:
            result["first_step_ahead"] = detail
        else:
            tread["first_step"] = detail
    if patches:
        _, _, bearing, span = min(patches)
        result["measured_level_floor_patch"] = {"bearing_right_deg": bearing, "range_m": span}
    return result


def obstacle_mask(geometry, proof=None):
    """Remove only depth-measured support and small risers between measured patches."""
    g=geometry
    heights=[s['height_m'] for s in (proof or {}).get('samples',[]) if 'height_m' in s]
    lo=min([0.]+heights);hi=max([0.]+heights)
    obstacles=g.valid & (g.height>lo+.08) & (g.height<hi+g.camera.robot_height)
    for plane in g.support_planes:
        # An elevated table or a distant lower floor cannot become standing ground.
        if abs(plane['height_m'])>g.camera.max_step_height+.01:continue
        region=(g.x>=plane['x_min'])&(g.x<=plane['x_max'])&(g.z>=plane['z_min'])&(g.z<=plane['z_max'])
        floor=plane['fit'][0]*g.x+plane['fit'][1]*g.z+plane['fit'][2]
        obstacles &= ~(region & ~g.human_mask & (g.height<=floor+.04)&(g.height>=floor-.04))
    if proof and proof['status']=='SUPPORTED':
        # The verified local footprint may span a single small riser. Walls and
        # people above it remain obstacles; no far support extends authorization.
        angle=proof.get('angle_rad',0.)
        along=-g.x*math.sin(angle)+g.z*math.cos(angle)
        across=g.x*math.cos(angle)+g.z*math.sin(angle)
        for sample in proof['samples']:
            region=(abs(along-sample['along_m'])<=.055)&(abs(across)<=sample['required_half_width_m'])
            obstacles &= ~(region & ~g.human_mask & (g.height<=sample['height_m']+.04)
                & (g.height>=min(0.,sample['height_m'])-.04))
    return obstacles
