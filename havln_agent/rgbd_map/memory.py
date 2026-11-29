"""Local queries use the last observation. No simulator, action, or instruction inputs."""
from copy import copy
import resource
import time

import numpy as np

from ..perception import Geometry, Observation
from . import display
from .submap import PassiveSubmap
from .grid import RollingGrid, body_pose
from .odometry import Odometry, RGBDFrame, transform, rotation_deg


class SpatialMemory:
    def __init__(self, camera, settings, gpu_id=0):
        self.cam = camera
        self.margin = settings.get("safety_margin_m",.02)
        self.near = max(camera.min_depth, settings["min_depth_m"])
        self.far = min(camera.max_depth, settings["max_depth_m"])
        n = round(settings["size_m"]/settings["cell_m"])
        if not 8<=n<=512 or not 0<self.near<self.far or not 1<=settings["keyframes"]<=32:
            raise ValueError("invalid spatial grid, depth range or keyframe limit")
        self.grid = RollingGrid(settings["size_m"],settings["cell_m"],settings["dynamic_ttl_s"],
                                height_bands=settings.get("height_bands", False))
        self.submap = PassiveSubmap(settings) if settings.get("passive_submap", False) else None
        self.vo = None
        try:
            device = settings["device"]
            if device == "auto":
                import open3d as o
                device = "CUDA:"+str(gpu_id) if o.core.cuda.is_available() else "CPU:0"
            self.vo = Odometry(settings["keyframes"],self.far,device)
            self.backend = str(self.vo.device)
        except (ImportError,OSError,RuntimeError) as e:
            self.backend = "unavailable: "+str(e)[:140]
        self.index = -1
        self.stamp = -np.inf
        self.pose = self.frame = self.raster = None
        self._last_raw_rgb = self._last_raw_depth = None
        self.quality = "LOST"
        self.trail = []
        self.record = {}
        self.travel = 0.
        self.elevations = []
        self.places = []
        self.last_revisit = None
        self.relative = None
        self.segment_start = 0
        self.local_hazard = None

    def visit(self,center,forward):
        # Retain small RGB-D samples at distinct poses. These are independent
        # of the VO keyframe FIFO and can verify revisits after it has rolled.
        inverse = np.linalg.inv(self.pose)
        matched = None
        represented = False
        for place in self.places:
            distance = np.linalg.norm(place["center"]-center)
            if distance>1.:
                place["away"] = True
            if distance>.5 or abs(self.pose[1,3]-place["y"])>.25:
                continue
            represented |= np.dot(place["forward"],forward)>.5
            if not place["away"]:
                continue
            pts = transform(place["points"],inverse)
            u,v,visible = self.frame.pixels(pts)
            if visible.sum()<16:
                continue
            agreement = visible & (abs(self.frame.depth[v,u]-pts[:,2])<.08)
            agreement &= np.mean(abs(self.frame.rgb[v,u].astype(float)-place["color"]),axis=1)<28
            tiles = np.column_stack((u[agreement]*4//self.cam.width,v[agreement]*4//self.cam.height))
            if agreement.sum()>=max(12,.55*visible.sum()) and len(np.unique(tiles,axis=0))>=4:
                matched = place["index"]
                place["away"] = False
        if not represented:
            points = transform(self.frame.points[::8,::8],self.pose)
            h = self.cam.camera_height-points[...,1]+self.pose[1,3]
            mask = (self.frame.depth[::8,::8]>0)&(h>.12)&(h<self.cam.robot_height)
            pts = points[mask]
            if len(pts)>=16:
                take = np.linspace(0,len(pts)-1,min(192,len(pts)),dtype=int)
                self.places.append(dict(index=self.index,center=center.copy(),forward=forward.copy(),
                    y=self.pose[1,3],points=pts[take].astype('float32'),
                    color=self.frame.rgb[::8,::8][mask][take].copy(),away=False))
        return matched

    def update(self, rgb, depth, observation_id, stamp=None):
        if type(observation_id) is not int or observation_id<0:
            raise ValueError("observation_id must be a nonnegative sequence number")
        if observation_id <= self.index:
            return None
        now = time.monotonic() if stamp is None else stamp
        if not np.isfinite(now) or now < self.stamp:
            raise ValueError("nonchronological observation")
        start = time.perf_counter()
        if self.vo:
            self.vo.stage_ms.clear()
        prev_quality = self.quality
        self.index,self.stamp = observation_id,now
        last_frame = self.frame
        self.pose = self.frame = None
        self.quality = "LOST"
        self.relative = self.local_hazard = None
        identical = False
        fusion_ms = 0.
        vo_end = None
        info, moved, stationary, revisit, turn_only = {},None,None,None,None
        try:
            # New observation IDs still pass VO checks and update timestamps.
            # Only share immutable geometry/descriptors for byte-identical inputs.
            if (last_frame is not None and np.array_equal(rgb, self._last_raw_rgb)
                    and np.array_equal(depth, self._last_raw_depth)):
                self.frame = copy(last_frame)
                self.frame.index = self.index
            else:
                self.frame = RGBDFrame(rgb,depth,self.cam,self.near,self.far,self.index)
                self._last_raw_rgb = self.frame.rgb if rgb.shape == self.frame.rgb.shape else rgb.copy()
                self._last_raw_depth = depth.copy()
            if self.vo:
                self.vo.stage_ms["preprocess"] = (time.perf_counter()-start)*1000
                self.pose,self.quality,info,previous = self.vo.locate(self.frame)
                self.relative = self.vo.adjacent
                if (self.pose is None and last_frame is not None and last_frame.index+1==self.index
                        and (self.vo.last is None or self.vo.last[0].index!=last_frame.index)):
                    self.relative, _ = self.vo.match(last_frame,self.frame,flow=True)
                if self.pose is None and self.index>0:
                    recovery = self.vo.recover_keyframe(self.frame,self.relative)
                    if recovery is not None:
                        self.pose,info = recovery
                        self.quality = "RELIABLE"
                if self.pose is None and self.relative is not None:
                    info["local_reference"] = last_frame.index
                    info["local_camera_displacement_m"] = round(float(np.linalg.norm(self.relative[:3,3])),4)
            else:
                info = dict(reason="open3d_unavailable")
            if self.vo and self.vo.gpu_failure.get("frame") == self.index:
                info["gpu_failure"] = self.vo.gpu_failure.copy()
            vo_end = time.perf_counter()
            if self.pose is None:
                pitch = self.frame.floor_pitch
                if pitch is not None and abs(self.frame.floor_distance-self.cam.camera_height)<.04:
                    geometry = Geometry(Observation(rgb,depth,"",now,pitch),self.cam,margin=0.)
                    risk = geometry.forward_body_risk(next_step_only=True)
                    if risk:
                        self.local_hazard = min(r["nearest_forward_m"] for r in risk["affected_regions"])
            if self.pose is not None:
                center,forward = body_pose(self.pose,self.cam)
                heading = float(np.degrees(np.arctan2(*forward)))
                identical = (previous is not None and prev_quality=="RELIABLE"
                             and np.array_equal(previous[0].rgb,self.frame.rgb)
                             and np.array_equal(previous[0].depth,self.frame.depth)
                             and np.array_equal(previous[0].ray_depth,self.frame.ray_depth)
                             and np.allclose(previous[1],self.pose,atol=1e-5))
                key = info.get("matched_key")
                direct = previous is not None and self.relative is not None and previous[0].index==self.index-1
                if identical:
                    # A fresh render may be byte identical. Refresh visibility
                    # of present obstacles without another log-odds vote.
                    self.grid.current_stamp = now
                    self.grid.dynamic[self.grid.current_hits & self.grid.suspect] = now
                else:
                    fusion_start = time.perf_counter()
                    try:
                        self.grid.integrate(self.frame,self.pose,previous,self.cam,now,
                                            traversed=direct and key is None)
                    finally:
                        fusion_ms = (time.perf_counter()-fusion_start)*1000
                if direct:
                    old_center,_ = body_pose(previous[1],self.cam)
                    local_end,local_forward = body_pose(previous[1] @ np.linalg.inv(self.relative),self.cam)
                    moved = float(np.linalg.norm(local_end-old_center))
                    if key is not None:
                        # A verified loop can coexist with adjacent registration.
                        # Compare both ends of the next footprint in the same map.
                        offset = local_end-center
                        nose = offset+(local_forward-forward)*(self.cam.forward_step+self.cam.robot_radius)
                        info["adjacent_sweep_agrees"] = bool(max(np.linalg.norm(offset),np.linalg.norm(nose))
                                                             <= self.grid.cell/2)
                    stationary = moved<.025
                    self.travel += moved
                if key is not None or moved is None:
                    self.elevations.clear()
                    self.segment_start = self.index
                revisit = bool(key is not None and any(np.linalg.norm(pos-center)>.8
                               for idx,pos,_ in self.trail if idx>=key))
                place = self.visit(center,forward)
                if place is not None:
                    info["verified_place"] = place
                    revisit = True
                if revisit:
                    self.last_revisit = self.index
                self.trail.append((self.index,center,heading))
                self.elevations.append((self.index,self.travel,float(-self.pose[1,3])))
                recent = self.trail[-12:]
                if len(recent)>=4 and recent[0][0]>=self.segment_start and recent[-1][0]-recent[0][0]==len(recent)-1:
                    angles = np.unwrap(np.radians([p[2] for p in recent]))
                    turn_only = bool(np.sum(abs(np.diff(angles)))>np.pi/2 and
                                     max(np.linalg.norm(p[1]-center) for p in recent)<.15)
        except Exception as error:
            self.pose,self.quality = None,"LOST"
            info = dict(reason="spatial_update_error",detail=str(error)[:180])
        segment = None
        if self.submap is not None:
            if self.pose is None and self.quality in ("LOST", "DEGRADED") and info.get("local_reference") is not None:
                tick = time.perf_counter()
                try:
                    segment = self.submap.update(last_frame,self.frame,self.relative,self.cam,now)
                except Exception as error:
                    self.submap.reset()
                    segment = {"error":str(error)[:180]}
                if segment is not None:
                    segment["update_ms"] = round((time.perf_counter()-tick)*1000,2)
            else:
                self.submap.reset()
        labels = self.grid.labels(now)
        edges = self.grid.drop_edges(self.cam.max_step_height)
        visible = labels | (self.grid.visited.astype("uint8")<<3) | (edges.astype("uint8")<<4)
        integrated = self.pose is not None and not identical
        consistency = self.grid.consistency if integrated else {"state":"NOT_COMPARED"}
        overlap = int(np.count_nonzero(self.grid.visited & (labels==2)))
        checkpoint = self.raster is None or self.index%32==0
        body = None if self.pose is None else [round(float(v),4) for v in (*center,heading)]
        frames = {} if self.vo is None else {id(f):f for f,_ in self.vo.keys}
        if self.frame:
            frames[id(self.frame)] = self.frame
        if self.vo and self.vo.last:
            frames[id(self.vo.last[0])] = self.vo.last[0]
        arrays = [a for obj in [self.grid]+list(frames.values()) for a in vars(obj).values() if isinstance(a,np.ndarray)]
        grids = [self.grid]
        if self.submap is not None and self.submap.grid is not None:
            grids.append(self.submap.grid)
            arrays.extend(a for a in vars(self.submap.grid).values() if isinstance(a,np.ndarray))
            arrays.append(self.submap.raster)
        for grid in grids:
            if grid.bands is not None:
                arrays.extend(vars(grid.bands).values())
        arrays.extend(a for a in (self._last_raw_rgb,self._last_raw_depth) if a is not None)
        self.record = dict(observation_id="obs_%06d"%self.index,quality=self.quality,backend=self.backend,
            rgbd_vo_ms=round((vo_end-start)*1000,2) if vo_end is not None else None,
            fusion_ms=round(fusion_ms,2),registration=info,raster_version=2,map_consistency=consistency,
            trajectory_occupied_cells=overlap,
            world_from_camera=self.pose.tolist() if self.pose is not None else None,
            depth_range_m=[self.near,self.far],reference_radius_m=self.cam.robot_radius,
            safety_margin_m=self.margin,
            update_evidence=display.encode(self.grid.evidence) if integrated else None,
            skip_reason=("identical_rgbd" if identical else None) if body else info.get("reason"),body=body,
            quality_changed=self.quality!=prev_quality, moved_m=None if moved is None else round(moved,4),
            local_camera_displacement_m=info.get("local_camera_displacement_m"),
            stationary=stationary,revisit=revisit,turn_only=turn_only, grid_cells=self.grid.n,
            origin_cell=self.grid.origin.tolist(), cell_m=self.grid.cell,
            captured_at_s=now, checkpoint=checkpoint,raster=display.encode(visible,None if checkpoint else self.raster),
            state_arrays_bytes=sum(a.nbytes for a in {id(a):a for a in arrays}.values())+visible.nbytes+
                sum(v.nbytes for p in self.places for v in p.values() if isinstance(v,np.ndarray)),
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            measured_path_m=round(self.travel,3),visited_cells_window=int(self.grid.visited.sum()))
        if segment is not None:
            self.record["local_submap"] = segment
        if self.vo:
            self.record["vo_stage_ms"] = {k:round(v,2) for k,v in self.vo.stage_ms.items()}
        self.raster = visible
        self.record["front"] = self.local(0.,min(2.,self.far))
        if self.pose is not None:
            self.record["base_elevation_m"] = round(-float(self.pose[1,3]),3)
            self.record["observed_ground_m"] = self.grid.foot_height(center,self.cam.robot_radius)
            self.record["camera_pitch_deg"] = round(float(np.degrees(np.arcsin(np.clip(-self.pose[1,2],-1,1)))),2)
        self.record["update_ms"] = round((time.perf_counter()-start)*1000,2)
        return self.record

    def adjacent_level_motion(self, before):
        """Measured (right, forward) metres in the first level camera's body frame."""
        after = self.frame
        if self.vo is None or after is None or before.index + 1 != after.index:
            return None
        transform_to_after = self.relative
        if transform_to_after is None:
            # A failed adjacent match has already been attempted during update.
            if self.record.get("observation_id") == "obs_%06d" % after.index and self.pose is None:
                return None
            transform_to_after, _ = self.vo.match(before, after, flow=True)
        if transform_to_after is None or rotation_deg(transform_to_after) > self.cam.turn_angle / 2:
            return None
        # The relative fit is local to this action and never changes the map pose.
        center, _ = body_pose(np.linalg.inv(transform_to_after), self.cam)
        return center

    def local_retry_pose(self, before, after, measured):
        """Return stop and retry poses in the failed step's level camera frame."""
        current = self.frame
        if (not self.vo or current is None or after.index != before.index + 1
                or current.index < after.index or current.index != self.index):
            return None

        # match(source, target) returns target_from_source.
        def source_from_target(source, target):
            if source.index == target.index:
                return np.eye(4)
            transform, _ = self.vo.match(source, target)
            if transform is None and source is before and target is after:
                transform, _ = self.vo.match(source, target, flow=True)
            return None if transform is None else np.linalg.inv(transform)

        motion = source_from_target(before, after)
        if motion is None or rotation_deg(motion) >= self.cam.turn_angle / 2:
            return None
        stop, _ = body_pose(motion, self.cam)
        if np.linalg.norm(stop - measured) > self.grid.cell:
            return None
        direct = source_from_target(before, current)
        if direct is None:
            return None
        center, heading = body_pose(direct, self.cam)
        if (np.linalg.norm(center - stop) > self.cam.robot_radius
                or abs(direct[1,3] - motion[1,3]) > self.grid.cell):
            return None
        retry = source_from_target(after, current)
        if retry is None:
            return None
        via_stop = motion @ retry
        other, other_heading = body_pose(via_stop, self.cam)
        reach = self.cam.forward_step + self.cam.robot_radius
        delta = other - center
        if max(np.linalg.norm(delta), np.linalg.norm(delta + reach*(other_heading-heading)),
               abs(via_stop[1,3] - direct[1,3])) > self.grid.cell:
            return None
        return stop, [*center, float(np.degrees(np.arctan2(*heading)))]

    def local(self, angle_deg=0., distance_m=2.):
        if (type(angle_deg) not in (float,int) or not -180<=angle_deg<=180 or
                type(distance_m) not in (float,int) or not self.grid.cell<=distance_m<=self.far):
            raise ValueError("invalid relative angle or query distance")
        theta = np.radians(angle_deg)
        if self.pose is None:
            result = dict(state="UNKNOWN",step_state="UNKNOWN",map_consistency="NOT_COMPARED",unknown=True,free_m=None,obstacle_m=None,
                          dynamic_m=None,observed_width_m=None,terrain="UNKNOWN")
            if self.frame is not None:
                # Pitch is unknown: report an optical-strip return, never body clearance.
                x,y,z = self.frame.points.reshape(-1,3).T
                along,across = x*np.sin(theta)+z*np.cos(theta),x*np.cos(theta)-z*np.sin(theta)
                valid = (z>0)&(along>0)&(along<=distance_m)&(abs(across)<self.cam.robot_radius)&(abs(y)<.2)
                if valid.sum()>=3:
                    result["optical_return_m"] = round(float(along[valid].min()),3)
            if angle_deg==0 and self.local_hazard is not None:
                result.update(step_state="BLOCKED",obstacle_source="current_view",
                              local_obstacle_forward_m=self.local_hazard)
                if self.local_hazard<=distance_m:
                    result["state"] = "BLOCKED"
            return dict(result,pose=self.quality)
        center, heading = body_pose(self.pose,self.cam)
        direction = heading*np.cos(theta)+np.array([heading[1],-heading[0]])*np.sin(theta)
        labels = self.raster & 3
        labels[((self.raster & 16) != 0) & (labels < 2)] = 5
        result = self.grid.corridor(labels,center,direction,self.cam.robot_radius,distance_m,
                                    self.cam.forward_step,self.margin,edges=(self.raster & 16)!=0)
        contact = result.get("history_ahead") or result
        cell = contact.pop("_history_cell",None)
        if (cell is not None and angle_deg==0 and not result.get("step_hazard")
                and getattr(self.grid,"consistency",{}).get("state")!="CONFLICT"):
            # Horizontal position is cell-quantized. Use the recorded return's elevation,
            # including after a floor change, and the current optical pose for visibility.
            ix,iz = cell
            height = self.grid.hit_height[iz,ix]
            if 0 < height+self.pose[1,3] < self.cam.robot_height:
                x,z = (self.grid.origin+cell+.5)*self.grid.cell
                point = np.array([x-self.cam.camera_x,self.cam.camera_height-height,z-self.cam.camera_z])
                optical = (point-self.pose[:3,3]) @ self.pose[:3,:3]
                result["history_probe_camera_m"] = optical.round(4).tolist()
        result["map_consistency"] = self.record.get("map_consistency",{}).get("state","UNKNOWN")
        result["terrain"] = self.grid.terrain(center,direction,self.cam.robot_radius,distance_m,
                self.grid.foot_height(center,self.cam.robot_radius),self.cam.max_step_height,result)
        # Report measured base elevation change independently of whether the
        # treads themselves were sufficiently visible for terrain classification.
        for idx,path,height in reversed(self.elevations[:-1][-24:]):
            if self.index-idx>=len(self.elevations) or self.index-idx>24:
                break
            if .25<=self.travel-path<=.9:
                uninterrupted = self.elevations[-(self.index-idx+1)][0]==idx
                if uninterrupted and abs(-self.pose[1,3]-height)>.06:
                    result["recent_vertical_m"] = round(float(-self.pose[1,3]-height),3)
                break
        if result["terrain"] == "OBSERVED_LEVEL" and len(self.elevations)>=4:
            # Require measured descent followed by an extended, tracked level
            # traverse and repeated observations of flat support ahead.
            level = []
            for idx,path,height in reversed(self.elevations):
                if self.index-idx!=len(level) or abs(height+self.pose[1,3])>.04:
                    break
                level.append((idx,path,height))
            if len(level)>=3 and self.travel-level[-1][1]>=.4:
                start = len(self.elevations)-len(level)
                prior = self.elevations[max(0,start-24):start]
                if prior and all(j[0]==level[-1][0]-len(prior)+i for i,j in enumerate(prior)):
                    if max(j[2] for j in prior)-level[-1][2]>.14:
                        result["terrain"] = "POSSIBLE_LANDING_AFTER_DESCENT"
        return dict(result,pose=self.quality)

    def flank_turn_advice(self, warning):
        side = warning.get("sweep_region")
        entry = warning.get("estimated_sweep_entry_m")
        if (warning.get("evidence") != "historical_occupancy" or side not in ("left","right")
                or entry is None or not 0 <= entry <= self.cam.forward_step
                or self.pose is None or self.quality != "RELIABLE"
                or self.record.get("map_consistency",{}).get("state") == "CONFLICT"
                or getattr(self.grid,"consistency",{}).get("state") == "CONFLICT"):
            return None
        away = -self.cam.turn_angle if side == "right" else self.cam.turn_angle
        step = self.cam.forward_step
        angles = (away, 2 * away) if 2 * abs(away) <= 30 else (away,)
        inspect = None
        for angle in angles:
            candidate = self.local(angle, step)
            clear = (candidate["step_state"] == "OBSERVED_FREE" and not candidate["margin_risk"]
                     and not candidate["height_edge_within_step"])
            if clear and entry > 0:
                toward = self.local(-away, step)
                if toward["step_state"] == "BLOCKED" and ("history_ahead" not in toward or toward["history_ahead"]):
                    turn_side = "left" if angle < 0 else "right"
                    return dict(response="align_" + turn_side + "_to_passage_center", turn_right_deg=angle)
                break
            margin = candidate.get("margin_contact", {})
            # Old occupancy at the starting footprint can keep every heading
            # BLOCKED. A view away can distinguish it from a new contact.
            initial_only = ("history_ahead" in candidate and candidate["history_ahead"] is None
                            and candidate.get("obstacle_source") == "history")
            old_margin = (candidate["step_state"] == "OBSERVED_FREE" and margin.get("closing")
                          and margin.get("obstacle_source") == "history" and margin.get("sweep_region") == side
                          and margin.get("first_contact_kind") == "occupancy")
            if (inspect is None and (initial_only or old_margin) and not candidate.get("step_hazard")
                    and not candidate["height_edge_within_step"] and candidate.get("dynamic_m") is None):
                inspect = angle
            if candidate["step_state"] != "BLOCKED" and not margin.get("closing"):
                break
        if inspect is not None:
            toward = self.local(-away, step)
            contact = toward.get("history_ahead") or toward
            if (toward["step_state"] == "BLOCKED" and (contact.get("sweep_contact_m") or 0) > 0
                    and contact.get("sweep_region") == side):
                return dict(response="turn_to_inspect", turn_right_deg=inspect)
        return None

    def observed_turn_from_flank(self, warning):
        advice = self.flank_turn_advice(warning)
        if advice and advice["response"] != "turn_to_inspect":
            return advice["turn_right_deg"]
        return None

    def history(self):
        out = {k:self.record.get(k) for k in ("quality","body","moved_m","stationary","measured_path_m",
                                                "visited_cells_window","revisit","turn_only")}
        if (self.record.get("quality") == "RELIABLE" and self.record.get("base_elevation_m") is not None
                and self.record.get("map_consistency", {}).get("state") != "CONFLICT"):
            out["rise_from_start_m"] = self.record["base_elevation_m"]
        if self.record.get("local_camera_displacement_m") is not None:
            out["local_camera_displacement_m"] = self.record["local_camera_displacement_m"]
        if self.pose is not None and self.vo.keys:
            center,_ = body_pose(self.pose,self.cam)
            distances = [(np.linalg.norm(body_pose(p,self.cam)[0]-center),f.index) for f,p in self.vo.keys]
            prior = [(d,i) for d,i in distances if i!=self.index]
            d,i = min(prior or distances)
            out.update(nearest_key=i,key_distance_m=round(float(d),2))
        return out

    def query(self,name,**kwargs):
        if name=="query_local_map":
            detail = kwargs.pop("candidates",False)
            if type(detail) is not bool:
                raise ValueError("candidates must be boolean")
            out = self.local(**kwargs)
            out.pop("history_probe_camera_m",None)
            if out.get("margin_risk") and (not out.get("margin_contact",{}).get("closing")
                                           or out.get("map_consistency") == "CONFLICT"):
                out.pop("margin_contact",None)
                out.pop("margin_risk")
            def label_history(view):
                if (not view.get("step_hazard") and view.get("first_contact_kind")=="occupancy"
                        and view.get("obstacle_source")=="history"):
                    for field in ("state","step_state"):
                        if view[field]=="BLOCKED":
                            view[field]="HISTORICAL_RISK"
                    if "history_ahead" in view and view["history_ahead"] is None:
                        del view["history_ahead"]
                        view["step_state"] = "UNKNOWN"
                        view["initial_footprint_only"] = True
                return view
            label_history(out)
            if detail:
                out["sides"] = {str(a):label_history(self.local(a,kwargs.get("distance_m",2.)))["state"] for a in (-45,45)}
            return out
        if kwargs:
            raise ValueError("unexpected map query arguments")
        if name=="query_navigation_history":
            return self.history()
        if name=="get_bev_image":
            return display.render(self.raster,self.record,diagnostics=False)
        raise ValueError("unknown map query")

    def summary(self):
        return observation_summary(self.record, self.last_revisit is not None and self.index-self.last_revisit<=4)


def observation_summary(record, recent_revisit):
    if record["quality"]!="RELIABLE":
        return "Spatial: pose="+record["quality"]+"; map fusion paused."
    parts = []
    if recent_revisit:
        parts.append("verified revisit")
    if record["turn_only"]:
        parts.append("turning with little translation")
    if record["front"].get("dynamic_m") is not None:
        parts.append("possible moving obstacle ahead")
    return ("Spatial: "+"; ".join(parts)) if parts else None
