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


def corridor(grid, labels, center, direction, radius, limit, step, margin):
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
    def first(mask, values):
        return float(np.min(values[mask],initial=np.inf))
    hit = first(state>=2,t)
    edge = first(state==5,t)
    unseen = first(state==0,t)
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
    distance = np.linalg.norm(np.maximum(np.maximum(lo,-hi),0),axis=1)
    obstacles = ((state==2)|(state==3)) & (t<=limit)
    obstacle_distance = first(obstacles,distance)
    source = {}
    if np.isfinite(obstacle_distance):
        nearest = obstacles & np.isclose(distance,obstacle_distance,rtol=0,atol=1e-7)
        iz,ix = z.ravel()[unconfirmed][nearest],x.ravel()[unconfirmed][nearest]
        recent = getattr(grid,'current_hits',None)
        source['obstacle_source'] = 'current_view' if recent is not None and recent[iz,ix].any() else 'history'
    dyn = first((state==3)&(t<=limit),distance)
    margin_hit = first(state>=2,_contact(lo,hi,direction,radius+margin))
    return dict(state=status(limit),step_state=status(step),free_m=round(free,3),
                obstacle_m=round(obstacle_distance,3) if np.isfinite(obstacle_distance) else None,
                sweep_contact_m=reported(hit),dynamic_m=round(dyn,3) if np.isfinite(dyn) else None,
                height_edge_within_step=bool(edge<=step), margin_risk=bool(hit>step and margin_hit<=step),observed_width_m=width,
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
