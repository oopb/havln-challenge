"""Rolling grid indexed [forward, right]. World height is positive up."""
import numpy as np

from .height_evidence import HeightEvidence
from .odometry import foreground_mask, transform
from .traversability import corridor


def body_pose(pose, cam):
    forward = pose[[0,2],2]
    if np.linalg.norm(forward) < .15:
        raise ValueError("optical heading near vertical")
    forward = forward / np.linalg.norm(forward)
    right = np.array([forward[1], -forward[0]])
    # LOOK rotates at the camera centre. Only base yaw rotates the mount offset.
    position = pose[[0,2],3] + [cam.camera_x,cam.camera_z] - forward*cam.camera_z - right*cam.camera_x
    return position, forward


def changed_foreground(frame, pose, previous):
    if previous is None:
        return np.zeros(frame.depth.shape, bool)
    old, anchor = previous
    return foreground_mask(frame,old,np.linalg.inv(anchor) @ pose)


def rasterize_patches(points, height, kind, ground, upper, normal, cell):
    """Rasterize centres inside measured triangles, interpolating metric height.

    points are continuous grid x,z. A quad participates only if all four
    adjacent depth samples describe the same continuous horizontal surface.
    No triangle spans invalid ranges, a depth edge, or a class boundary.
    """
    tag = kind[:-1,:-1]
    good = ((tag!=0)&(tag==kind[1:,:-1])&(tag==kind[:-1,1:])&(tag==kind[1:,1:]))
    # Most near-field quads are smaller than one cell. If all four vertices
    # are between the same adjacent grid-centre lines along either axis,
    # neither triangle contains a cell centre (retain exact boundary cases).
    for axis in (0, 1):
        coord = points[..., axis] - .5
        low = np.ceil(np.minimum(np.minimum(coord[:-1,:-1], coord[1:,:-1]),
                                 np.minimum(coord[:-1,1:], coord[1:,1:])))
        high = np.maximum(np.maximum(coord[:-1,:-1], coord[1:,:-1]),
                          np.maximum(coord[:-1,1:], coord[1:,1:]))
        good &= low <= high
    y,x = np.nonzero(good)
    if not len(x):
        return
    n = len(ground)
    for by,bx,cy,cx in ((0,1,1,1),(1,1,1,0)):
        a = points[y,x]
        b,c = points[y+by,x+bx]-a,points[y+cy,x+cx]-a
        det = b[:,0]*c[:,1]-b[:,1]*c[:,0]
        # Flat neighbours may still lie on opposite sides of a silhouette.
        # Reject changes in elevation across the triangle.
        ha,hb,hc = height[y,x],height[y+by,x+bx],height[y+cy,x+cx]
        ok = ((abs(det)>1e-6)&(np.maximum.reduce([ha,hb,hc])-np.minimum.reduce([ha,hb,hc])<.035))
        tangent = normal[y,x]
        for edge,dh in ((b,hb-ha),(c,hc-ha)):
            plane_error = (edge[:,0]*cell*tangent[:,0]-dh*tangent[:,1]+edge[:,1]*cell*tangent[:,2])
            ok &= abs(plane_error)<.012*abs(tangent[:,1])
        lo = np.maximum(0,np.ceil(a+np.minimum(np.minimum(b,c),0)-.5)).astype(int)
        hi = np.minimum(n-1,np.floor(a+np.maximum(np.maximum(b,c),0)-.5)).astype(int)
        ok &= (lo<=hi).all(axis=1)
        if not ok.any():
            continue
        a,b,c,det,lo,hi,ha,hb,hc,t = (v[ok] for v in (a,b,c,det,lo,hi,ha,hb,hc,tag[y,x]))
        span = hi-lo
        for dz in range(span[:,1].max()+1):
            for dx in range(span[:,0].max()+1):
                xx,zz = lo[:,0]+dx,lo[:,1]+dz
                px,pz = xx+.5-a[:,0],zz+.5-a[:,1]
                wb = (px*c[:,1]-pz*c[:,0])/det
                wc = (b[:,0]*pz-b[:,1]*px)/det
                inside = (dx<=span[:,0])&(dz<=span[:,1])&(wb>=-1e-7)&(wc>=-1e-7)&(wb+wc<=1.0000001)
                h = ha+wb*(hb-ha)+wc*(hc-ha)
                floor = inside & (t==1)
                hit = inside & (t==2)
                np.minimum.at(ground,(zz[floor],xx[floor]),h[floor])
                np.maximum.at(upper,(zz[hit],xx[hit]),h[hit])


class RollingGrid:
    def __init__(self, size, cell, ttl, *, height_bands=False):
        self.cell, self.ttl = cell, ttl
        self.n = int(round(size/cell))
        self.origin = np.full(2,-(self.n//2),int)  # world cell at array [0,0], in x,z order
        shape = (self.n,self.n)
        self.odds = np.zeros(shape,'float32')
        self.hit_height = np.zeros(shape,'float32')
        self.ground = np.zeros(shape,'float32')
        self.confidence = np.zeros(shape,'uint8')
        self.seen = np.full(shape,-np.inf,'float64')
        self.dynamic = self.seen.copy()
        self.hits = np.zeros(shape,'uint8')
        self.suspect = np.zeros(shape,bool)
        self.visited = np.zeros(shape,bool)
        self.bands = HeightEvidence(self.n) if height_bands else None

    def indices(self, xz):
        return np.floor(np.asarray(xz)/self.cell).astype(int)-self.origin

    def roll(self, center):
        delta = self.indices(center) - self.n//2
        if np.max(abs(delta)) < self.n//5:
            return
        self.origin += delta
        layers = [(self.odds,0),(self.hit_height,0),(self.ground,0),(self.confidence,0),(self.seen,-np.inf),
                            (self.dynamic,-np.inf),(self.hits,0),(self.suspect,False),(self.visited,False)]
        if self.bands is not None:
            layers.extend(((self.bands.votes,0),(self.bands.points,0),(self.bands.bounds,0),(self.bands.missed,False),(self.bands.pending_ground,np.nan)))
        for layer, fill in layers:
            layer[:] = np.roll(layer,(-delta[1],-delta[0]),axis=(0,1))
            for axis,shift in enumerate(delta[::-1]):
                if shift:
                    layer.swapaxes(0,axis)[slice(-shift,None) if shift>0 else slice(None,-shift)] = fill

    def traversed_cells(self, start, end, radius, floor, ceiling, *, visit_only=False):
        delta = end-start
        length = np.linalg.norm(delta)
        samples = np.linspace(start,end,int(np.ceil(2*length/self.cell))+1)
        x,z = self.indices(samples).T
        inside = (x>=0)&(z>=0)&(x<self.n)&(z<self.n)
        self.visited[z[inside],x[inside]] = True
        if visit_only or length < self.cell:
            return np.empty(0,int), np.empty(0,int)
        lo,hi = self.indices([np.minimum(start,end)-radius,np.maximum(start,end)+radius])
        lo,hi = np.maximum(lo,0),np.minimum(hi,self.n-1)
        z,x = np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        offsets = (np.stack([x,z],axis=-1)+self.origin+.5)*self.cell-start
        t = np.clip((offsets @ delta)/(length*length),0,1)
        # Only retire old endpoints wholly inside the measured sweep. A
        # partially crossed edge cell may contain a wall just outside the body.
        interior = np.linalg.norm(offsets-t[...,None]*delta,axis=-1)+self.cell/np.sqrt(2)<radius
        h = self.hit_height[z,x]
        stale = interior & (h>floor+.04)&(h<ceiling)&(self.odds[z,x]>0)
        return z[stale],x[stale]

    def foot_height(self,center,radius):
        x,z = self.indices(center)
        span = max(1,int(np.ceil(radius/self.cell)))
        zone = np.s_[max(z-span,0):min(z+span+1,self.n),max(x-span,0):min(x+span+1,self.n)]
        floor = self.ground[zone][(self.confidence[zone]>=2)&(self.odds[zone]<.8)]
        if floor.size>=3 and np.ptp(floor)<.07:
            return float(np.median(floor))
        return None

    def integrate(self, frame, pose, previous, cam, stamp, *, traversed=False):
        center, _ = body_pose(pose,cam)
        self.roll(center)
        x,z = self.indices(center)
        self.visited[z,x] = True
        pts = transform(frame.points,pose)
        height = cam.camera_height-pts[...,1]
        mount = np.array([cam.camera_x,cam.camera_z])
        x,z = self.indices(pts[...,[0,2]] + mount).transpose(2,0,1)
        valid = (frame.depth>0)&(x>=0)&(x<self.n)&(z>=0)&(z<self.n)
        changed = changed_foreground(frame,pose,previous)
        normal = np.cross(np.gradient(pts,axis=1),np.gradient(pts,axis=0))
        norm = np.linalg.norm(normal,axis=2)
        flat = (norm>1e-8)&(abs(normal[...,1])>.92*norm)
        # Central differences at holes or range discontinuities do not describe
        # a surface. Verify continuity on both axes before using its normal.
        interior = np.zeros_like(flat)
        interior[1:-1,1:-1] = (valid[1:-1,:-2]&valid[1:-1,2:]&
            valid[:-2,1:-1]&valid[2:,1:-1]&
            (abs(height[1:-1,:-2]-height[1:-1,2:])<.05)&
            (abs(height[:-2,1:-1]-height[2:,1:-1])<.05))
        nominal = -pose[1,3]
        near_ground = self.foot_height(center,cam.robot_radius)
        reference = nominal if near_ground is None else near_ground
        inside = (z.clip(0,self.n-1),x.clip(0,self.n-1))
        # A previously observed ground height constrains elevated tops, even
        # when they are close to the nominal base level after descending.
        base = np.where(self.confidence[inside]>0,self.ground[inside],reference)
        candidates = valid & interior & flat & ~changed
        # Follow a continuous inclined patch starting at measured support.
        # Normals across risers/occlusions above were excluded before labelling.
        import cv2
        count, patch = cv2.connectedComponents(candidates.astype('uint8'),connectivity=4)
        grounded = np.zeros(count,bool)
        # From below a staircase the previously observed landing may be far
        # above the current base. Anchor its continuous surface to measured
        # historical support at the same world elevation.
        historical = (self.confidence[inside]>0)&(abs(height-base)<=.04)
        seed = ((np.abs(height-nominal)<=.55)&(height<=base+.04)) | historical
        grounded[patch[candidates & seed]] = True
        support = candidates & grounded[patch]
        if near_ground is None:
            near = support & (np.linalg.norm(pts[...,[0,2]]+mount-center,axis=2)<1.8)
            if near.sum()>=32 and np.ptp(height[near])<.07:
                base = np.where(self.confidence[inside]>0,base,np.median(height[near]))
        support_height = np.full(self.odds.shape,np.inf)
        np.minimum.at(support_height,(z[support],x[support]),height[support])
        upper = np.full(self.odds.shape,-np.inf)
        above = height-base
        top = valid & interior & flat & ~changed & ~support & (above>.04)&(above<cam.robot_height)
        kind = support.astype('uint8')+2*top.astype('uint8')
        rasterize_patches((pts[...,[0,2]]+mount)/self.cell-self.origin,height,kind,support_height,upper,normal,self.cell)
        floor = np.isfinite(support_height)
        # A horizontal floor below nominal mount height is observed support.
        # A drop is a transition between measured surfaces, not a solid
        # obstacle occupying the entire lower floor.
        surface = np.where(floor[inside],support_height[inside],base)
        rel = height-surface
        obstacle = valid & ~support & (rel>.04)&(rel<cam.robot_height)
        coherent = np.zeros_like(valid)
        for axis in (0,1):
            a = frame.depth.swapaxes(axis,0)
            pair = (a[:-1]>0)&(a[1:]>0)&(abs(a[:-1]-a[1:])<.08)
            coherent.swapaxes(axis,0)[:-1] |= pair
            coherent.swapaxes(axis,0)[1:] |= pair
        obstacle &= coherent
        fixed = np.isfinite(upper)
        moving = np.zeros_like(floor)
        fixed[z[obstacle],x[obstacle]] = True
        moving[z[obstacle & changed],x[obstacle & changed]] = True
        prior_occupied = self.odds>=.8
        prior_free = (self.odds<=-.6)&(self.confidence>0)
        if self.bands is not None:
            floor = self.bands.confirmed_floor(self.ground,self.confidence,support_height)
        self.ground[floor] = support_height[floor]
        self.confidence[floor] = np.minimum(255,self.confidence[floor].astype(int)+1)
        self.seen[floor] = stamp
        cleared_by_depth = np.zeros_like(floor)
        if previous is not None:
            old, anchor = previous
            # Test old returns against current rays. If the camera now sees
            # behind them, retire their occupied evidence even without floor.
            gone = changed_foreground(old,anchor,(frame,pose))
            old_xyz = transform(old.points[gone],anchor)
            old_cells = self.indices(old_xyz[:,[0,2]] + [cam.camera_x,cam.camera_z])
            ox,oz = old_cells.T
            inside = (ox>=0)&(oz>=0)&(ox<self.n)&(oz<self.n)
            ox,oz = ox[inside],oz[inside]
            previous_height = cam.camera_height-old_xyz[inside,1]
            cleared = (~fixed[oz,ox] & (self.hits[oz,ox]>0) &
                       (abs(previous_height-self.hit_height[oz,ox])<.04))
            ox,oz = ox[cleared],oz[cleared]
            cleared_by_depth[oz,ox] = True
            self.hits[oz,ox] = np.where(self.odds[oz,ox]>.65,self.hits[oz,ox],0)
            self.suspect[oz,ox] = False
            self.dynamic[oz,ox] = -np.inf
        self.suspect[moving] = True
        self.dynamic[moving] = stamp
        # A previously moving obstacle remains transient while it stands still.
        held = fixed & self.suspect
        self.dynamic[held] = stamp
        self.seen[fixed] = stamp
        # Keep an actually measured endpoint elevation to test clearance on
        # subsequent views (e.g. a narrow rail between body-height samples).
        self.hit_height[np.isfinite(upper)] = upper[np.isfinite(upper)]
        self.hit_height[z[obstacle],x[obstacle]] = height[obstacle]
        self.hits[fixed] = np.minimum(255,self.hits[fixed].astype(int)+1)
        # Dynamic returns override display/query immediately but do not erase a wall.
        # A measured body-height endpoint contradicts older free evidence.
        # If it disappears behind an occluder the cell must remain unknown
        # until fresh rays verify clearance, including after dynamic expiry.
        self.odds[fixed & (self.odds < 0)] = 0.
        self.odds[fixed & ~held & (self.hits>=2)] += .9
        band_votes = None
        if self.bands is not None:
            sweep = None
            if traversed:
                start,_ = body_pose(previous[1],cam)
                lower = -previous[1][1,3]
                self.traversed_cells(start,center,cam.robot_radius,lower,lower+cam.robot_height,visit_only=True)
                sweep = start,center,max(lower,nominal),min(lower,nominal)+cam.robot_height
            static = obstacle & ~held[z.clip(0,self.n-1),x.clip(0,self.n-1)]
            band_votes = self.bands.update(self,frame,pose,cam,pts[static],z[static],x[static],rel[static],
                                           upper,held,sweep)
        # Inverse ray model: ground support plus measured free rays at several
        # body elevations. A high ray over a table/rail cannot erase the cell.
        free = np.zeros_like(floor)
        rz,rx = np.nonzero((self.confidence>0) & ~fixed)
        if len(rx):
            gx,gz = ((np.column_stack((rx,rz))+self.origin+.5)*self.cell -
                     [cam.camera_x,cam.camera_z]).T
            clear = np.ones(len(rx),bool)
            inverse = np.linalg.inv(pose)
            for h in (.05,cam.robot_height*.33,cam.robot_height*.65,cam.robot_height-.04):
                world = np.column_stack((gx,cam.camera_height-self.ground[rz,rx]-h,gz))
                optical = transform(world,inverse)
                u,v,visible = frame.pixels(optical)
                clear &= visible & (frame.ray_depth[v,u] > optical[:,2]+.025)
            old_hit = self.hits[rz,rx]>0
            if old_hit.any():
                probe = np.column_stack((gx[old_hit],cam.camera_height-self.hit_height[rz[old_hit],rx[old_hit]],gz[old_hit]))
                optical = transform(probe,inverse)
                u,v,visible = frame.pixels(optical)
                clear[old_hit] &= visible & (frame.ray_depth[v,u]>optical[:,2]+.025)
            if band_votes is not None:
                clear &= (band_votes[rz,rx] == 0) & ~np.isfinite(self.bands.pending_ground[rz,rx])
            cz,cx = rz[clear],rx[clear]
            free[cz,cx] = True
            self.seen[cz,cx] = stamp
            self.dynamic[cz,cx] = -np.inf
            self.suspect[cz,cx] = False
            self.hits[cz,cx] = np.where(self.odds[cz,cx]>.65,self.hits[cz,cx],0)
        # One vote per cell per observation, with visibility at the old
        # endpoint reducing positive evidence only. It cannot certify free.
        if traversed and self.bands is None:
            start,_ = body_pose(previous[1],cam)
            base = -previous[1][1,3]
            crossed = self.traversed_cells(start,center,cam.robot_radius,
                                           max(base,nominal),min(base,nominal)+cam.robot_height)
            cleared_by_depth[crossed] = True
        retired = cleared_by_depth & ~fixed & ~free & (self.odds>0)
        self.odds[retired] = np.maximum(0,self.odds[retired]-.65)
        if band_votes is not None:
            # Collapsing static heights must never certify unseen floor as free.
            remaining = band_votes > 0
            retired |= prior_occupied & ~remaining & ~fixed & ~free
            self.odds[~remaining & (self.odds > 0)] = 0.
            self.odds[remaining] = band_votes[remaining] / 20.
            self.odds[np.isfinite(self.bands.pending_ground) & (self.odds < 0)] = 0.
        self.odds[free] -= .65
        compared = (prior_occupied|prior_free)&(free|retired|(fixed & ~held))
        conflict = (prior_occupied & (free|retired))|(prior_free & fixed & ~held)
        total, disagree = int(compared.sum()),int(conflict.sum())
        self.consistency = dict(state=("UNKNOWN" if total<12 else
                                      "CONFLICT" if disagree>=4 and disagree/total>.2 else "CONSISTENT"),
                                compared=total, conflicts=disagree)
        # Bits record actual current evidence for causal diagnostic views.
        self.evidence = (floor.astype('uint8') | (fixed.astype('uint8')<<1) |
                         (held.astype('uint8')<<2) | (free.astype('uint8')<<3) |
                         (conflict.astype('uint8')<<4))
        np.clip(self.odds,-4,4,out=self.odds)
        # All current hits take immediate precedence over averaged history.
        self.current_hits = fixed
        self.current_stamp = stamp

    def labels(self, stamp):
        labels = np.zeros(self.odds.shape,'uint8')
        labels[(self.odds<=-.6) & (self.confidence>0)] = 1
        labels[self.odds>=.8] = 2
        if getattr(self,'current_stamp',None)==stamp:
            labels[self.current_hits] = 2
        labels[stamp-self.dynamic <= self.ttl] = 3
        return labels

    def drop_edges(self, max_step):
        hazard = np.zeros_like(self.visited)
        for axis in (0,1):
            h = self.ground.swapaxes(0,axis)
            observed = self.confidence.swapaxes(0,axis)>=2
            edge = observed[:-1]&observed[1:]&(abs(h[:-1]-h[1:])>max_step)
            hazard.swapaxes(0,axis)[:-1] |= edge
            hazard.swapaxes(0,axis)[1:] |= edge
        return hazard

    def corridor(self, labels, center, forward, radius, limit, step=.25, margin=.02, *, edges=None):
        return corridor(self,labels,center,forward,radius,limit,step,margin,edges=edges)

    def terrain(self, center, forward, radius, limit, current_floor, max_step, evidence=None):
        levels, distances = [], []
        lateral = np.array([forward[1],-forward[0]])
        for d in np.arange(.15,limit+.001,.12):
            x,z = self.indices(center+d*forward+np.array([[-radius],[0.],[radius]])*lateral).T
            if np.any(x<0) or np.any(x>=self.n) or np.any(z<0) or np.any(z>=self.n):
                break
            if np.min(self.confidence[z,x])<2 or np.ptp(self.ground[z,x])>.06:
                if levels:
                    break
                continue
            levels.append(float(np.median(self.ground[z,x])))
            distances.append(d)
        if len(levels)<3:
            return "UNKNOWN"
        # A single flat landing below nominal mounting height can also be
        # explained by camera/floor offset. Require an observed height transition.
        reference = levels[0] if current_floor is None or distances[0]>.27 else current_floor
        if evidence is not None:
            evidence["terrain_span_m"] = [round(float(distances[0]),2),round(float(distances[-1]),2)]
            evidence["terrain_change_m"] = round(levels[-1]-reference,3)
        diffs = np.diff([reference]+levels)
        if np.min(diffs)<-max_step:
            return "DROP"
        change = levels[-1]-reference
        if abs(change)<.06 and np.ptp(levels)<.05:
            return "OBSERVED_LEVEL"
        if abs(change)>.06:
            if np.max(abs(diffs))<.06:
                return "POSSIBLE_RAMP"
            return "POSSIBLE_STEP_UP" if change>0 else "POSSIBLE_STEP_DOWN"
        return "UNKNOWN"
