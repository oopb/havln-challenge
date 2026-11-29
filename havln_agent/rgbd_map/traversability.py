"""Metric swept disk against closed grid squares. Bearings use world x,z."""
import numpy as np


def _entry(lo, hi, direction):
    """First non-negative ray parameter in each axis-aligned rectangle."""
    enter = np.zeros(len(lo))
    leave = np.full(len(lo), np.inf)
    for axis, velocity in enumerate(direction):
        if abs(velocity)<1e-12:
            leave[(lo[:,axis]>0) | (hi[:,axis]<0)] = -np.inf
        else:
            a, b = lo[:,axis]/velocity, hi[:,axis]/velocity
            enter = np.maximum(enter,np.minimum(a,b))
            leave = np.minimum(leave,np.maximum(a,b))
    return np.where(leave>=enter,enter,np.inf)


def _contact(lo, hi, direction, radius):
    # Square + disk consists of two strips and four circular corners.
    dx, dz = np.array([radius,0.]), np.array([0.,radius])
    t = np.minimum(_entry(lo-dx,hi+dx,direction),_entry(lo-dz,hi+dz,direction))
    if radius:
        for x in (lo[:,0],hi[:,0]):
            for z in (lo[:,1],hi[:,1]):
                along = x*direction[0]+z*direction[1]
                cross = x*direction[1]-z*direction[0]
                disc = radius**2-cross**2
                root = np.sqrt(np.maximum(disc,0))
                t = np.minimum(t,np.where((disc>=0)&(along+root>=0),
                                          np.maximum(0,along-root),np.inf))
    return t


def corridor(grid, labels, center, direction, radius, limit, step, margin, *, edges=None):
    lateral = np.array([direction[1],-direction[0]])
    end = center+max(step,limit)*direction
    # Include a one-cell UNKNOWN border and space on the flanks for width.
    corners = grid.indices(np.array([np.minimum(center,end)-max(radius+margin,1.5),
                                     np.maximum(center,end)+max(radius+margin,1.5)]))
    (x0,z0),(x1,z1) = np.clip(corners,-1,grid.n)
    z,x = np.mgrid[z0:z1+1,x0:x1+1]
    state = labels[z.clip(0,grid.n-1),x.clip(0,grid.n-1)].ravel().copy()
    state[((x<0)|(x>=grid.n)|(z<0)|(z>=grid.n)).ravel()] = 0
    lo = (np.column_stack((x.ravel(),z.ravel()))+grid.origin)*grid.cell-center
    unconfirmed = state!=1
    lo = lo[unconfirmed]
    state = state[unconfirmed]
    hi = lo+grid.cell
    t = _contact(lo,hi,direction,radius)
    # The unmeasured remainder of a partly occupied cell still limits the
    # confirmed free prefix. It does not establish a specific contact.
    cell_entry = t.copy() if grid.bands is not None else t
    hit_lo,hit_hi = lo,hi
    partial = np.zeros(len(t),bool)
    if grid.bands is not None and edges is not None:
        iz,ix = z.ravel()[unconfirmed],x.ravel()[unconfirmed]
        history = np.flatnonzero(state==2)
        zz,xx = iz[history],ix[history]
        history = history[~grid.current_hits[zz,xx] & ~edges[zz,xx]]
        zz,xx = iz[history],ix[history]
        votes = grid.bands.votes[zz,xx] >= 16
        history = history[votes.any(axis=1)]
        zz,xx = iz[history],ix[history]
        if len(history):
            rectangles = grid.bands.bounds[zz,xx]
            supported = grid.bands.votes[zz,xx,:,None] >= 16
            # Pad by half a cell for measurement/placement uncertainty, within
            # the original conservative cell boundary.
            lower = np.where(supported,rectangles[:,:,:2],np.inf).min(axis=1)-center-grid.cell/2
            upper = np.where(supported,rectangles[:,:,2:],-np.inf).max(axis=1)-center+grid.cell/2
            hit_lo,hit_hi = lo.copy(),hi.copy()
            hit_lo[history],hit_hi[history] = np.maximum(lo[history],lower),np.minimum(hi[history],upper)
            t[history] = _contact(hit_lo[history],hit_hi[history],direction,radius)
            partial[history] = t[history] > cell_entry[history]
    def first(mask, values):
        return float(np.min(values[mask],initial=np.inf))
    hit = first(state>=2,t)
    edge = first(state==5,t)
    unseen = first((state==0)|partial,cell_entry)
    def status(horizon):
        return "BLOCKED" if hit<=horizon else "UNKNOWN" if unseen<=horizon else "OBSERVED_FREE"
    free = min(limit,hit,unseen)
    def reported(d):
        return round(d,3) if d<=limit else None

    # Conservative free span about the path. Projected square extents give a
    # lower bound at oblique bearings. Never extrapolate across unknown cells.
    width = None
    if free>1e-6:
        middle = lo+.5*grid.cell
        along,side = middle@direction,middle@lateral
        half = .5*grid.cell*np.sum(abs(direction))
        prefix = (along+half>=0)&(along-half<free)
        widths = [min(1.5,max(0.,first(prefix & (side*sign+half>=0),side*sign-half)))
                  for sign in (-1,1)]
        width = round(sum(widths),3)
    distance = np.linalg.norm(np.maximum(np.maximum(hit_lo,-hit_hi),0),axis=1)
    obstacles = ((state==2)|(state==3)) & (t<=limit)
    obstacle_distance = first(obstacles,distance)
    def contact_evidence(mask, travel_values):
        # Distance, flank, surface type and provenance refer to the same contact.
        travel = first(mask,travel_values)
        cells = mask & np.isclose(travel_values,travel,rtol=0,atol=1e-7)
        # At equal sweep entry, describe the measured hazard's own flank.
        # Merging an old cell on the opposite flank can falsely close a gap.
        if np.any(cells & (state==5)):
            cells &= state==5
        elif np.any(cells & (state==3)):
            cells &= state==3
        elif np.any(cells & current):
            cells &= current
        if hit_lo is lo:
            sides = (lo[cells]+.5*grid.cell) @ lateral
            half = .5*grid.cell*np.abs(lateral).sum()
        else:
            sides = .5*(hit_lo[cells]+hit_hi[cells]) @ lateral
            half = .5*(hit_hi[cells]-hit_lo[cells]) @ np.abs(lateral)
        if np.all(sides < -half):
            region = "left"
        elif np.all(sides > half):
            region = "right"
        elif np.all(np.abs(sides) > half):
            region = "both_sides"
        else:
            region = "center"
        evidence = dict(sweep_region=region, sweep_contact_m=round(travel,3),
                    first_contact_kind=("height_edge" if np.any(state[cells]==5) else
                                        "dynamic" if np.any(state[cells]==3) else "occupancy"),
                    obstacle_source="current_view" if current[cells].any() else "history")
        if (travel_values is t and region in ("left","right") and 0 < travel <= step and np.count_nonzero(cells)==1
                and evidence["first_contact_kind"]=="occupancy" and evidence["obstacle_source"]=="history"):
            i = np.flatnonzero(cells)[0]
            ix,iz = grid.indices(center+lo[i]+grid.cell/2)
            if grid.hits[iz,ix]>=2:
                evidence["_history_cell"] = (int(ix),int(iz))
        return evidence
    source = {}
    margin_t = _contact(hit_lo,hit_hi,direction,radius+margin)
    margin_cells = (state>=2) & (margin_t<=step) & (hit>step)
    if hit<=max(limit,step+margin) or margin_cells.any():
        recent = getattr(grid,"current_hits",None)
        current = np.zeros_like(state,bool)
        if recent is not None:
            iz,ix = z.ravel()[unconfirmed],x.ravel()[unconfirmed]
            inside = (ix>=0)&(ix<grid.n)&(iz>=0)&(iz<grid.n)
            current[inside] = recent[iz[inside],ix[inside]]
    if hit<=max(limit,step+margin):
        source = contact_evidence(state>=2,t)
        source.pop("sweep_contact_m")
        # A stale cell can precede a live obstacle in the very same atomic sweep.
        verified = (state>=2)&(current|(state==3)|(state==5))&(t<=step)
        if source["obstacle_source"]=="history" and source["first_contact_kind"]=="occupancy":
            if verified.any():
                source["step_hazard"] = contact_evidence(verified,t)
            elif hit<=1e-7:
                # Keep the raw first contact for diagnostics. For the next move,
                # prefer cells newly entered, then overlapping cells we approach.
                ahead = (state==2)&(t>1e-7)&(t<=step)
                if not ahead.any():
                    nearest = np.clip(np.zeros(2),hit_lo,hit_hi)
                    ahead = (state==2)&(t<=1e-7)&(nearest@direction>1e-7)
                source["history_ahead"] = contact_evidence(ahead,t) if ahead.any() else None
    dyn = first((state==3)&(t<=limit),distance)
    if margin_cells.any():
        closing = margin_cells.copy()
        if np.any(margin_cells & (margin_t == 0)):
            # Adjacent squares of a straight wall must not look like successive
            # intrusions while the base moves parallel to it or pulls away.
            side = np.sign((hit_lo + hit_hi) @ lateral)
            for flank in np.unique(side[margin_cells & (margin_t == 0)]):
                same = margin_cells & (side == flank)
                gap = distance[same].min()
                closing[same] = _contact(hit_lo[same],hit_hi[same],direction,gap-1e-7) <= step
        approaching = bool(closing.any())
        contact = contact_evidence(closing if approaching else margin_cells,margin_t)
        source["margin_contact"] = dict(contact, closing=approaching)
    return dict(state=status(limit),step_state=status(step),free_m=round(free,3),
                obstacle_m=round(obstacle_distance,3) if np.isfinite(obstacle_distance) else None,
                sweep_contact_m=reported(hit),dynamic_m=round(dyn,3) if np.isfinite(dyn) else None,
                height_edge_within_step=bool(edge<=step), margin_risk=bool(margin_cells.any()),observed_width_m=width,
                unknown=bool(unseen<=limit),**source)


def footprint_map(labels, cell, radius):
    """Clearance at each possible body centre, for visualization only."""
    n = int(np.ceil(radius/cell+.5))
    padded = np.pad(labels,n)
    result = np.ones_like(labels)
    h,w = labels.shape
    for z in range(-n,n+1):
        for x in range(-n,n+1):
            if np.hypot(max(abs(x)-.5,0),max(abs(z)-.5,0))*cell>radius:
                continue
            block = padded[n+z:n+z+h,n+x:n+x+w]
            result[(block==0)&(result==1)] = 0
            result[block>=2] = 2
    return result
