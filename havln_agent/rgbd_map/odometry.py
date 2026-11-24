"""SE(3) in OpenCV optical axes: right, down, forward. All depths are axial metres."""
from collections import deque

import numpy as np

from ..perception import focal_length, metric_depth


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def rotation_deg(matrix):
    return float(np.degrees(np.arccos(np.clip((np.trace(matrix[:3, :3]) - 1) / 2, -1, 1))))


def foreground_mask(frame, old, frame_to_old):
    import cv2
    points = transform(frame.points, frame_to_old)
    u,v,visible = old.pixels(points)
    # Exclude depth discontinuities (disocclusion at silhouettes).
    lo = cv2.erode(old.depth,np.ones((5,5),np.uint8))
    hi = cv2.dilate(old.depth,np.ones((5,5),np.uint8))
    mask = visible & (frame.depth>0) & (lo[v,u]>points[...,2]+.15) & (hi[v,u]-lo[v,u]<.20)
    return cv2.medianBlur(mask.astype('uint8'),3).astype(bool)


class DepthFrame:
    """Calibrated optical samples, shared by online VO/BEV and offline display."""
    def __init__(self, depth, camera, near, far):
        if depth.shape != (camera.height, camera.width):
            raise ValueError("depth/calibration shape mismatch")
        z = metric_depth(depth, camera)
        # Habitat clips at MAX_DEPTH, so saturation is not a measured surface.
        # An unsaturated return beyond the mapping window still measures a free ray within it.
        self.ray_depth = np.where((z>=near)&(z<camera.max_depth),np.minimum(z,far),0).astype("float32")
        self.depth = np.where((z >= near) & (z <= far) & (z < camera.max_depth), z, 0).astype('float32')
        f = focal_length(camera)
        self.K = np.array([[f, 0, (camera.width-1)/2], [0, f, (camera.height-1)/2], [0, 0, 1.]])
        v, u = np.indices(self.depth.shape, dtype=np.float32)
        self.points = self.xyz(u, v, self.depth).astype('float32')

    def xyz(self, u, v, z):
        return np.stack(((u-self.K[0, 2])*z/self.K[0, 0],
                         (v-self.K[1, 2])*z/self.K[1, 1], z), axis=-1)

    def pixels(self, xyz):
        z = np.maximum(xyz[..., 2], 1e-6)
        u = np.rint(xyz[..., 0] / z * self.K[0, 0] + self.K[0, 2]).astype(int)
        v = np.rint(xyz[..., 1] / z * self.K[1, 1] + self.K[1, 2]).astype(int)
        h, w = self.depth.shape
        valid = (xyz[..., 2] > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return u.clip(0,w-1), v.clip(0,h-1), valid



class RGBDFrame(DepthFrame):
    def __init__(self, rgb, depth, camera, near, far, index):
        import cv2
        super().__init__(depth, camera, near, far)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or (
                rgb.shape[1] * camera.height != rgb.shape[0] * camera.width):
            raise ValueError("RGB/depth registration unavailable")
        self.index = index
        self.rgb = cv2.resize(rgb, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.grey = grey
        self.signature = cv2.resize(grey, (16, 12), interpolation=cv2.INTER_AREA).astype('float32')
        # Depth-backed, independently re-matchable anchors also reject ambiguous
        # dense registration on smooth planes and moving foreground objects.
        features, self.desc = cv2.ORB_create(nfeatures=850, edgeThreshold=9,
                                             fastThreshold=8).detectAndCompute(
            grey, (self.depth > 0).astype('uint8') * 255)
        self.uv = np.array([k.pt for k in features], dtype='float32').reshape(-1, 2)
        xy = self.uv.round().astype(int)
        self.anchors = self.xyz(self.uv[:, 0], self.uv[:, 1], self.depth[xy[:, 1], xy[:, 0]])



class Odometry:
    def __init__(self, max_keys, far, device):
        import open3d as o3d
        self.o3d = o3d
        if device == "auto":
            device = "CUDA:0" if o3d.core.cuda.is_available() else "CPU:0"
        self.device = o3d.core.Device(device)
        self.far = far
        self.keys = deque(maxlen=max_keys)
        self.last = None

    def tensor_image(self, frame, exclude):
        o = self.o3d
        def image(a):
            return o.t.geometry.Image(o.core.Tensor(np.ascontiguousarray(a), device=self.device))
        return o.t.geometry.RGBDImage(image(frame.rgb), image(np.where(exclude,0.,frame.depth).astype("float32")))

    def match(self, a, b, flow=False):
        import cv2
        if a.desc is None or b.desc is None or min(len(a.desc), len(b.desc)) < 12:
            return None, dict(reason="insufficient_features")
        if flow:
            # Only for neighbouring frames. Track static texture across scale
            # and viewpoint change, and reject tracks that fail the return trip.
            uv,status,err = cv2.calcOpticalFlowPyrLK(a.grey,b.grey,a.uv,None)
            back,reverse,_ = cv2.calcOpticalFlowPyrLK(b.grey,a.grey,uv,None)
            col,row = np.rint(uv).astype(int).T
            h,w = b.depth.shape
            keep = ((status.ravel()>0) & (reverse.ravel()>0) & (err.ravel()<15)
                    & (np.linalg.norm(back-a.uv,axis=1)<.7)
                    & (col>=0)&(col<w)&(row>=0)&(row<h))
            uv,x = uv[keep],a.anchors[keep]
            y = b.xyz(uv[:,0],uv[:,1],b.depth[row[keep],col[keep]])
        else:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            pairs = matcher.knnMatch(a.desc, b.desc, k=2)
            reverse = matcher.match(b.desc, a.desc)
            good = [m for m,n in pairs if m.distance < .78*n.distance
                    and reverse[m.trainIdx].trainIdx == m.queryIdx]
            x = a.anchors[[m.queryIdx for m in good]]
            uv = b.uv[[m.trainIdx for m in good]]
            y = b.anchors[[m.trainIdx for m in good]]
        valid = (x[:,2]>0) & (y[:,2]>0)
        x,y,uv = x[valid],y[valid],uv[valid]
        matches = len(x)
        if matches < 10:
            return None, dict(reason="insufficient_matches", matches=matches)
        ok, r, t, _ = cv2.solvePnPRansac(x.astype('float64'), uv, b.K, None,
                iterationsCount=120, reprojectionError=2., flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return None, dict(reason="no_rigid_consensus", matches=matches)
        seed = np.eye(4)
        seed[:3,:3], seed[:3,3] = cv2.Rodrigues(r)[0], t.ravel()
        # Require spread over the image before refining the RGB-D consensus.
        def quality(T):
            projected = transform(x,T)
            err = np.linalg.norm(projected-y, axis=1)
            pixel = projected[:,:2]*b.K[0,0]/np.maximum(projected[:,2:],1e-6)+b.K[:2,2]
            keep = (err < .08) & (np.linalg.norm(pixel-uv,axis=1)<2.5)
            tiles = (uv[keep] * [4/b.depth.shape[1], 4/b.depth.shape[0]]).astype(int)
            return int(keep.sum()), len(np.unique(tiles,axis=0)), float(np.median(err[keep])) if keep.any() else 1.
        count, tiles, residual = quality(seed)
        stats = dict(features="flow" if flow else "orb", matches=matches, inliers=count, tiles=tiles, residual_m=round(residual,4))
        if count < max(10,.4*matches) or tiles < 4 or residual > .05 or np.linalg.norm(t) > 1.5 or rotation_deg(seed)>85:
            return None, dict(stats, reason="weak_or_implausible_consensus")
        o = self.o3d
        odo = o.t.pipelines.odometry
        try:
            source = self.tensor_image(a,foreground_mask(a,b,seed))
            target = self.tensor_image(b,foreground_mask(b,a,np.linalg.inv(seed)))
            reg = odo.rgbd_odometry_multi_scale(source, target,
                    o.core.Tensor(a.K), o.core.Tensor(seed), depth_scale=1., depth_max=self.far+.001,
                    method=odo.Method.Hybrid)
            T = reg.transformation.cpu().numpy()
        except RuntimeError as error:
            return None, dict(stats, reason="open3d_registration_failed", detail=str(error)[:160])
        if not np.isfinite(T).all():
            return None, dict(stats, reason="nonfinite_registration")
        count, tiles, residual = quality(T)
        # Open3D fitness definitions vary by version. Independently measure
        # the fraction of source samples with a consistent visible target depth.
        pts = a.points[::4,::4].reshape(-1,3)
        pts = transform(pts[pts[:,2]>0],T)
        u,v,visible = b.pixels(pts)
        overlap = np.mean(visible & (abs(b.depth[v,u]-pts[:,2]) < .08))
        stats.update(inliers=count, tiles=tiles, residual_m=round(residual,4), overlap=round(float(overlap),3))
        if (not np.isfinite(residual) or residual>.045 or count<max(12,.40*matches) or tiles<4 or
                overlap<.28 or np.linalg.norm(T[:3,3])>1.5 or rotation_deg(T)>85):
            return None, dict(stats, reason="hybrid_verification_failed")
        return T, stats

    def locate(self, frame):
        if self.last is None:
            if frame.index != 0 or np.count_nonzero(frame.depth)<32:
                return None, "LOST", dict(reason="missing_first_frame_anchor"), None
            pose = np.eye(4)
            self.keys.append((frame,pose))
            self.last = (frame,pose)
            return pose, "RELIABLE", dict(reason="first_frame_origin"), None
        previous, previous_pose = self.last
        # Reuse only an adjacent pose previously verified by registration.
        # Frame zero merely defines the origin; textureless starts still have
        # to pass the normal observability checks.
        if (previous.index>0 and frame.index==previous.index+1 and
                np.array_equal(previous.rgb,frame.rgb) and
                np.array_equal(previous.depth,frame.depth) and
                np.array_equal(previous.ray_depth,frame.ray_depth)):
            self.last = (frame,previous_pose)
            return previous_pose, "RELIABLE", dict(reason="identical_verified_rgbd",
                                                    reference=previous.index), (previous,previous_pose)
        candidates = sorted((k for k in self.keys if k[0] is not previous),
                            key=lambda k: np.mean(abs(k[0].signature-frame.signature)))[:3]
        stats = {}
        for ref, anchor in [self.last]+candidates:
            T, info = self.match(ref,frame)
            if T is None and ref is previous and frame.index-ref.index<=2:
                T, tracked = self.match(ref,frame,flow=True)
                if T is not None or tracked.get("inliers",0)>info.get("inliers",0):
                    info = tracked
            if T is None:
                if not stats or info.get("inliers",0)>stats.get("inliers",0):
                    stats = info
                continue
            # T maps reference camera points into the new optical frame.
            pose = anchor @ np.linalg.inv(T)
            if np.array_equal(ref.depth,frame.depth) and np.array_equal(ref.rgb,frame.rgb) and np.allclose(T,np.eye(4),atol=.001):
                pose = anchor.copy()
            # At a matching historical viewpoint explicitly verify the anchor
            # before accepting a revisit or correcting accumulated drift.
            if ref is previous and candidates:
                key, old = candidates[0]
                if (frame.index-key.index >= 8 and np.linalg.norm(old[:3,3]-pose[:3,3]) < .7
                        and rotation_deg(old[:3,:3].T @ pose[:3,:3]) < 25
                        and np.mean(abs(key.signature-frame.signature)) < 19):
                    loop, evidence = self.match(key,frame)
                    if loop is not None:
                        pose, info = old @ np.linalg.inv(loop), dict(evidence, matched_key=key.index)
            if ref is not previous:
                info["matched_key"] = ref.index
            last_key = self.keys[-1][1]
            if np.linalg.norm(pose[:3,3]-last_key[:3,3])>.40 or rotation_deg(last_key[:3,:3].T @ pose[:3,:3])>20:
                self.keys.append((frame,pose))
            self.last = (frame,pose)
            return pose, "RELIABLE", dict(info, reference=ref.index), (previous,previous_pose)
        return None, "DEGRADED" if stats.get("inliers",0)>=6 else "LOST", stats, None
