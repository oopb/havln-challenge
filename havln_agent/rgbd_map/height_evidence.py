"""Static endpoint evidence in four height bands. Free floor and moving hits stay in the 2D grid."""
import numpy as np

from .odometry import transform


class HeightEvidence:
    def __init__(self, n):
        # Units of 1/20 log odds, with a first hit awaiting independent confirmation.
        self.votes = np.zeros((n, n, 4), np.uint8)
        self.missed = np.zeros_like(self.votes, bool)
        self.bounds = np.zeros((n, n, 4, 4), np.float32)  # horizontal observed min x,z and max x,z
        self.points = np.zeros((n, n, 4, 3), np.float32)
        self.pending_ground = np.full((n, n), np.nan, np.float32)

    def confirmed_floor(self, ground, confidence, measurement):
        observed = np.isfinite(measurement)
        disagree = observed & (confidence > 0) & (abs(measurement-ground) > .07)
        confirmed = disagree & (abs(measurement-self.pending_ground) <= .04)
        waiting = disagree & ~confirmed
        self.pending_ground[waiting] = measurement[waiting]
        self.pending_ground[observed & ~waiting] = np.nan
        confidence[waiting] = 1
        confidence[confirmed] = 0
        return observed & ~waiting

    def update(self, grid, frame, pose, cam, points, z, x, above_floor, upper, held, traverse):
        import cv2
        # Reproject the actual historical endpoints. A nearer occluder, hole or
        # silhouette cannot prove that a formerly occupied height is now clear.
        oz, ox, ob = np.nonzero(self.votes)
        old = self.points[oz, ox, ob]
        optical = transform(old, np.linalg.inv(pose))
        u, v, visible = frame.pixels(optical)
        nearest = cv2.erode(frame.ray_depth, np.ones((3, 3), np.uint8))
        clear = visible & (nearest[v, u] > optical[:, 2] + grid.cell)
        if traverse is not None:
            start, end, lower, ceiling = traverse
            delta = end-start
            length2 = delta @ delta
            if length2 >= grid.cell**2:
                offset = old[:, [0, 2]] + [cam.camera_x, cam.camera_z] - start
                t = np.clip(offset @ delta / length2, 0., 1.)
                inside = np.linalg.norm(offset - t[:, None]*delta, axis=1) < cam.robot_radius-grid.cell/2
                level = cam.camera_height - old[:, 1]
                clear |= inside & (level > lower+.04) & (level < ceiling)

        # Include measured horizontal patches between depth pixels.
        tz, tx = np.nonzero(np.isfinite(upper) & ~held)
        if len(tx):
            gx, gz = ((np.column_stack((tx, tz))+grid.origin+.5)*grid.cell -
                      [cam.camera_x, cam.camera_z]).T
            points = np.vstack((points, np.column_stack((gx, cam.camera_height-upper[tz, tx], gz))))
            base = np.where(grid.confidence[tz, tx], grid.ground[tz, tx], -pose[1, 3])
            above_floor = np.r_[above_floor, upper[tz, tx]-base]
            z, x = np.r_[z, tz], np.r_[x, tx]
        width = cam.robot_height / self.votes.shape[2]
        bands = np.clip(np.floor(above_floor/width).astype(int), 0, self.votes.shape[2]-1)
        keys = np.ravel_multi_index((z, x, bands), self.votes.shape)
        keys, sample, groups = np.unique(keys, return_index=True, return_inverse=True)
        votes = self.votes.ravel()
        witnesses = self.points.reshape(-1, 3)
        previous = votes[keys].copy()
        previous[abs(witnesses[keys, 1]-points[sample, 1]) > width+grid.cell] = 0
        # A current hit always wins over a projected miss in the same scan.
        idx = (oz[clear], ox[clear], ob[clear])
        # Two corroborating observations retire a superseded surface. A single
        # anomalous frame cannot demote a confirmed obstacle below threshold.
        old_votes = self.votes[idx]
        self.votes[idx] = np.where(self.missed[idx], 0, np.maximum(
            old_votes-np.minimum(old_votes,13), np.where(old_votes>=16,16,0)))
        self.missed[idx] = True
        self.missed.ravel()[keys] = False
        votes[keys] = np.where(previous, np.minimum(previous+18, 80), 1)
        witnesses[keys] = points[sample]
        # Bound every measured endpoint, not just the representative used for
        # visibility. A rasterized triangle only guarantees support at its centre.
        xz = points[:, [0, 2]] + [cam.camera_x,cam.camera_z]
        lower = np.full((len(keys),2), np.inf)
        upper_xz = np.full_like(lower,-np.inf)
        np.minimum.at(lower,groups,xz)
        np.maximum.at(upper_xz,groups,xz)
        rectangles = self.bounds.reshape(-1,4)
        keep = previous > 0
        lower[keep] = np.minimum(lower[keep],rectangles[keys[keep],:2])
        upper_xz[keep] = np.maximum(upper_xz[keep],rectangles[keys[keep],2:])
        rectangles[keys,:2],rectangles[keys,2:] = lower,upper_xz
        return self.votes.max(axis=2)
