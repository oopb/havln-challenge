"""A disconnected RGB-D segment for diagnostics. Its poses never enter the episode map."""
import numpy as np

from .display import encode
from .grid import RollingGrid, body_pose
from .odometry import rotation_deg


class PassiveSubmap:
    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self.start = self.last = None
        self.tracking = self.level_from_tracking = self.grid = self.raster = None

    def update(self, previous, current, camera_from_previous, cam, stamp):
        if (previous is None or current is None or camera_from_previous is None
                or previous.index + 1 != current.index):
            self.reset()
            return None
        if self.last != previous.index:
            self.reset()
            self.start = previous.index
            self.tracking = np.eye(4)
        previous_pose = self.tracking
        self.tracking = previous_pose @ np.linalg.inv(camera_from_previous)
        self.last = current.index
        record = dict(segment_start=self.start, camera_xyz_m=self.tracking[:3,3].round(4).tolist())
        initialized = self.grid is not None
        if not initialized:
            # Only a measured floor normal corroborated by an upright surface
            # defines vertical. An arbitrary first optical frame may be pitched.
            # A visible support can be a tread below the robot. Its measured
            # normal may still establish vertical if two distinct views of the
            # plane agree under the independently registered relative motion.
            agrees = False
            if (previous.floor_pitch is not None and current.floor_pitch is not None and
                    (np.linalg.norm(camera_from_previous[:3,3]) > self.settings["cell_m"]/2 or
                     rotation_deg(camera_from_previous) > 3.)):
                a,b = np.radians([previous.floor_pitch,current.floor_pitch])
                normal = camera_from_previous[:3,:3] @ [0.,np.cos(a),-np.sin(a)]
                agrees = (normal @ [0.,np.cos(b),-np.sin(b)] > np.cos(np.radians(3.))
                          and abs(previous.floor_distance + normal @ camera_from_previous[:3,3]
                                  - current.floor_distance) < .04)
            for frame, tracking in ((current, self.tracking), (previous, previous_pose)):
                if frame.floor_pitch is None or (not agrees and abs(frame.floor_distance-cam.camera_height) >= .04):
                    continue
                a = np.radians(frame.floor_pitch)
                level = np.eye(4)
                level[1:3,1:3] = [[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
                self.level_from_tracking = level @ np.linalg.inv(tracking)
                cfg = self.settings
                self.grid = RollingGrid(cfg["size_m"], cfg["cell_m"], cfg["dynamic_ttl_s"],
                                        height_bands=cfg.get("height_bands",False))
                break
        if self.grid is None:
            return record
        pose = self.level_from_tracking @ self.tracking
        last_pose = self.level_from_tracking @ previous_pose
        center, forward = body_pose(pose,cam)
        stationary_frame = (initialized and np.array_equal(previous.rgb,current.rgb)
                            and np.array_equal(previous.depth,current.depth)
                            and np.array_equal(previous.ray_depth,current.ray_depth)
                            and np.allclose(pose,last_pose,atol=1e-5,rtol=0.))
        if not stationary_frame:
            self.grid.integrate(current,pose,(previous,last_pose),cam,stamp,traversed=initialized)
        else:
            self.grid.current_stamp = stamp
            self.grid.dynamic[self.grid.current_hits & self.grid.suspect] = stamp
        labels = self.grid.labels(stamp)
        edges = self.grid.drop_edges(cam.max_step_height)
        raster = labels | (self.grid.visited.astype('uint8')<<3) | (edges.astype('uint8')<<4)
        labels[(labels<2) & edges] = 5
        risk = self.grid.corridor(labels,center,forward,cam.robot_radius,cam.forward_step,
                                  cam.forward_step,self.settings.get("safety_margin_m",.02),edges=edges)
        checkpoint = self.raster is None or current.index%32==0
        record.update(body=[*center.tolist(),float(np.degrees(np.arctan2(*forward)))],
                      cell_m=self.grid.cell, grid_cells=self.grid.n, origin_cell=self.grid.origin.tolist(),
                      front=risk, raster_version=2, quality="LOCAL", checkpoint=checkpoint,
                      map_consistency=self.grid.consistency if not stationary_frame else {"state":"NOT_COMPARED"},
                      raster=encode(raster,None if checkpoint else self.raster))
        self.raster = raster
        return record
