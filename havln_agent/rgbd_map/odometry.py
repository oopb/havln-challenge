"""SE(3) in OpenCV optical axes: right, down, forward. All depths are axial metres."""
from collections import deque
import os
import subprocess
import time

import numpy as np

from ..perception import focal_length, metric_depth


def gpu_memory_snapshot():
    """Physical GPU index, UUID, used and total MiB for offline fault diagnosis."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return result.stdout.strip().splitlines() if result.returncode == 0 else []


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

    def support_plane(self, camera):
        """Estimate attitude from a near-floor plane corroborated by an upright surface."""
        pts = self.points[::4,::4]
        p = pts[1:-1,1:-1]
        dx = pts[1:-1,2:]-pts[1:-1,:-2]
        dy = pts[2:,1:-1]-pts[:-2,1:-1]
        normals = np.cross(dx,dy)
        length = np.linalg.norm(normals,axis=2)
        normals /= np.maximum(length[...,None],1e-10)
        normals *= np.where(normals[...,1:2]<0,-1.,1.)
        distance = (normals*p).sum(axis=2)
        valid = ((p[...,2]>0)&(pts[1:-1,2:,2]>0)&(pts[1:-1,:-2,2]>0)
                 &(pts[2:,1:-1,2]>0)&(pts[:-2,1:-1,2]>0))
        supported = (valid&(length>1e-8)&(abs(normals[...,0])<.05)&(normals[...,1]>.70)
                     &(abs(distance-camera.camera_height)<camera.max_step_height))
        points = p[supported]
        if len(points)<24 or np.ptp(points[:,2])<.30 or not (
                points[:,0].min() < -camera.robot_radius and points[:,0].max() > camera.robot_radius):
            return None,None
        angles = np.degrees(np.arctan2(-normals[...,2][supported],normals[...,1][supported]))
        pitch = np.median(angles)
        if np.quantile(abs(angles-pitch),.90)>2.:
            return None,None
        # A slope alone could imitate camera tilt. A second, vertical surface
        # with a forward-facing normal independently constrains the pitch axis.
        radians = np.radians(pitch)
        alignment = normals[...,1]*np.cos(radians)-normals[...,2]*np.sin(radians)
        wall = valid&(length>1e-8)&(abs(alignment)<.025)&(abs(normals[...,2])>.5)&(p[...,2]>0)
        if wall.sum()<24 or np.ptp(p[...,1][wall])<.30:
            return None,None
        return float(pitch),float(np.median(distance[supported]))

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
        self.floor_pitch,self.floor_distance = self.support_plane(camera)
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
        self.stage_ms = {}
        self.adjacent = None
        self.resection_candidates = {}
        self.first_gpu_failure = None
        self.gpu_failure = {}
        self.gpu_retry_after = 0.

    def tensor_image(self, frame, exclude, device):
        o = self.o3d
        def image(a):
            return o.t.geometry.Image(o.core.Tensor(np.ascontiguousarray(a), device=device))
        return o.t.geometry.RGBDImage(image(frame.rgb), image(np.where(exclude,0.,frame.depth).astype("float32")))

    def _hybrid(self, a, b, seed, source_mask, target_mask, device):
        o = self.o3d
        odo = o.t.pipelines.odometry
        result = odo.rgbd_odometry_multi_scale(
            self.tensor_image(a, source_mask, device), self.tensor_image(b, target_mask, device),
            o.core.Tensor(a.K), o.core.Tensor(seed), depth_scale=1., depth_max=self.far+.001,
            method=odo.Method.Hybrid)
        return result.transformation.cpu().numpy()

    def timed(self, stage, fn, *args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.stage_ms[stage] = self.stage_ms.get(stage,0.) + (time.perf_counter()-start)*1000

    def match(self, a, b, flow=False, *, seed_flow=False):
        stage = "flow_retry" if flow else "adjacent" if a.index+1==b.index else "keyframe"
        return self.timed(stage,self._match,a,b,flow,seed_flow=seed_flow)

    def _match(self, a, b, flow=False, *, seed_flow=False):
        import cv2
        if a.desc is None or b.desc is None or min(len(a.desc), len(b.desc)) < 12:
            return None, dict(reason="insufficient_features")
        if flow:
            # Only for neighbouring frames. Track static texture across scale
            # and viewpoint change, and reject tracks that fail the return trip.
            source_uv = a.uv
            anchors = a.anchors
            guess = None
            flags = 0
            if seed_flow:
                # Estimate image warp from the images alone. It seeds optical
                # flow only; all SE(3), overlap and residual gates still apply.
                pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a.desc,b.desc,k=2)
                pairs = [m for m,n in pairs if m.distance<.78*n.distance]
                if len(pairs)<10:
                    return None,dict(reason="no_flow_seed")
                H,support = cv2.findHomography(a.uv[[m.queryIdx for m in pairs]],
                    b.uv[[m.trainIdx for m in pairs]],cv2.RANSAC,2.)
                if H is None or support.sum()<10:
                    return None,dict(reason="no_flow_seed")
                corners = cv2.goodFeaturesToTrack(a.grey,650,.005,4,mask=(a.depth>0).astype("uint8"))
                if corners is None:
                    return None,dict(reason="insufficient_features")
                source_uv = corners.reshape(-1,2)
                x,y = source_uv.round().astype(int).T
                anchors = a.xyz(source_uv[:,0],source_uv[:,1],a.depth[y,x])
                guess = cv2.perspectiveTransform(corners,H).reshape(-1,2)
                flags = cv2.OPTFLOW_USE_INITIAL_FLOW
            uv,status,err = cv2.calcOpticalFlowPyrLK(a.grey,b.grey,source_uv,guess,flags=flags)
            back,reverse,_ = cv2.calcOpticalFlowPyrLK(b.grey,a.grey,uv,source_uv.copy() if flags else None,flags=flags)
            col,row = np.rint(uv).astype(int).T
            h,w = b.depth.shape
            keep = ((status.ravel()>0) & (reverse.ravel()>0) & (err.ravel()<15)
                    & (np.linalg.norm(back-source_uv,axis=1)<.7)
                    & (col>=0)&(col<w)&(row>=0)&(row<h))
            uv,x = uv[keep],anchors[keep]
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
        stats = dict(features="seeded_flow" if seed_flow else "flow" if flow else "orb", matches=matches, inliers=count, tiles=tiles, residual_m=round(residual,4))
        if count < max(10,.4*matches) or tiles < 4 or residual > .05 or np.linalg.norm(t) > 1.5 or rotation_deg(seed)>85:
            return None, dict(stats, reason="weak_or_implausible_consensus")
        source_mask = foreground_mask(a,b,seed)
        target_mask = foreground_mask(b,a,np.linalg.inv(seed))
        device = self.device
        if time.monotonic() < self.gpu_retry_after:
            device = self.o3d.core.Device("CPU:0")
            stats["registration_device"] = str(device)
        try:
            T = self.timed("hybrid_within_match",self._hybrid,a, b, seed, source_mask, target_mask, device)
        except RuntimeError as error:
            detail = str(error).strip()
            stats.update(device=str(device), detail=detail)
            if not str(device).startswith("CUDA:"):
                return None, dict(stats, reason="open3d_registration_failed")
            if self.first_gpu_failure is None:
                self.first_gpu_failure = dict(frame=b.index, detail=detail, device=str(self.device),
                                              visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                                              gpu_memory_mib=gpu_memory_snapshot())
            self.gpu_failure = dict(frame=b.index, first_frame=self.first_gpu_failure["frame"],
                                    device=str(device), detail=detail, cpu_retry=False)
            if self.first_gpu_failure["frame"] == b.index:
                self.gpu_failure["first_failure"] = self.first_gpu_failure
            resource_error = any(token in detail.lower() for token in (
                "out of memory", "memory allocation", "memoryallocation", "alloc_failed",
                "unable to create cublas handle", "out of resources"))
            # After OOM, the same CUDA context can report an unspecified CUDA
            # error on later kernels. CPU Hybrid still has independent resources.
            cuda_context_error = "cuda" in detail.lower() and "unknown error" in detail.lower()
            if not (resource_error or cuda_context_error):
                return None, dict(stats, reason="open3d_registration_failed")
            # Keep all eligible matches (adjacent, flow and keyframes) available
            # during pressure. Periodically probe the preferred GPU again.
            self.gpu_retry_after = time.monotonic() + 5.
            self.gpu_failure["cpu_retry"] = True
            stats["registration_device"] = "CPU:0"
            try:
                T = self.timed("hybrid_within_match",self._hybrid,a, b, seed, source_mask, target_mask, self.o3d.core.Device("CPU:0"))
            except RuntimeError as cpu_error:
                return None, dict(stats, reason="open3d_registration_failed", cpu_detail=str(cpu_error))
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

    @staticmethod
    def align_to_surfaces(pose,frame):
        if frame.floor_pitch is None:
            return pose
        yaw = np.arctan2(pose[0,2],pose[2,2])
        pitch = np.radians(frame.floor_pitch)
        cy,sy,cp,sp = np.cos(yaw),np.sin(yaw),np.cos(pitch),np.sin(pitch)
        upright = np.array([[cy,sy*sp,sy*cp],[0.,cp,-sp],[-sy,cy*sp,cy*cp]])
        # Only correct small drift in a verified registration. Translation and
        # heading remain measured; a conflicting surface fit supplies no reset.
        if rotation_deg(pose[:3,:3].T @ upright)<=3.:
            pose = pose.copy()
            pose[:3,:3] = upright
        return pose

    @staticmethod
    def _resect(frame, anchor):
        """Estimate anchor_from_camera from current depth and anchor RGB."""
        import cv2
        if not hasattr(anchor,"resection_features"):
            keys,desc = cv2.ORB_create(nfeatures=850,edgeThreshold=9,fastThreshold=8).detectAndCompute(
                anchor.grey,None)
            anchor.resection_features = (np.array([k.pt for k in keys],dtype="float32"),desc)
        uv,desc = anchor.resection_features
        if desc is None or min(len(desc),len(frame.desc))<24:
            return None
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        reverse = matcher.match(desc,frame.desc)
        pairs = [m for m,n in matcher.knnMatch(frame.desc,desc,k=2)
                 if m.distance<.75*n.distance and reverse[m.trainIdx].trainIdx==m.queryIdx]
        if len(pairs)<24:
            return None
        xyz = frame.anchors[[m.queryIdx for m in pairs]]
        pixels = uv[[m.trainIdx for m in pairs]]
        valid = xyz[:,2]>0
        xyz,pixels = xyz[valid],pixels[valid]
        if len(xyz)<24:
            return None
        ok,r,t,idx = cv2.solvePnPRansac(xyz,pixels,frame.K,None,iterationsCount=150,
                                         reprojectionError=1.5,flags=cv2.SOLVEPNP_EPNP)
        if not ok or len(idx)<max(24,.65*len(pairs)):
            return None
        idx = idx.ravel()
        tiles = (pixels[idx]*[4/frame.depth.shape[1],4/frame.depth.shape[0]]).astype(int)
        # Reject a small foreground patch or an essentially planar pose ambiguity.
        spread = np.linalg.svd(xyz[idx]-xyz[idx].mean(axis=0),compute_uv=False)
        if len(np.unique(tiles,axis=0))<6 or spread[-1]/np.sqrt(len(idx))<.04:
            return None
        pose = np.eye(4)
        pose[:3,:3],pose[:3,3] = cv2.Rodrigues(r)[0],t.ravel()
        in_origin = transform(xyz[idx],pose)
        if not np.isfinite(pose).all() or np.min(in_origin[:,2])<=0:
            return None
        xy = pixels[idx].round().astype(int)
        original_depth = anchor.depth[xy[:,1],xy[:,0]]
        measured = original_depth>0
        if measured.sum()>=8 and np.mean(abs(original_depth[measured]-in_origin[measured,2])<.08)<.75:
            return None
        return pose,dict(inliers=len(idx),tiles=len(np.unique(tiles,axis=0)))

    def recover_keyframe(self, frame, relative):
        previous = self.resection_candidates
        self.resection_candidates = {}
        if self.last is None or frame.desc is None:
            return None
        # Recent appearance retrieves candidates; only two independently
        # resected views of the same anchor plus a Hybrid fit can reconnect.
        refs = {f.index:(f,p) for f,p in [*self.keys,self.last]}
        candidates = self.timed("rank_keys", self.nearest_keys, refs.values(), frame)
        for anchor,world_from_anchor in candidates:
            fit = self.timed("resection",self._resect,frame,anchor)
            if fit is None:
                continue
            pose,stats = fit
            self.resection_candidates[anchor.index] = (frame.index,pose)
            prior = previous.get(anchor.index)
            if prior is None or prior[0]!=frame.index-1 or relative is None:
                continue
            if rotation_deg(relative)<3 and np.linalg.norm(relative[:3,3])<.03:
                continue
            error = np.linalg.inv(prior[1]) @ pose @ relative
            if rotation_deg(error)>2. or np.linalg.norm(error[:3,3])>.035:
                continue
            world = self.align_to_surfaces(world_from_anchor @ pose,frame)
            self.last = (frame,world)
            self.keys.append(self.last)
            self.resection_candidates.clear()
            reason = "verified_rgb_keyframe_resection" if anchor.index else "verified_rgb_origin_resection"
            return world,dict(stats,reason=reason,matched_key=anchor.index,reference=anchor.index)
        return None

    @staticmethod
    def nearest_keys(keys, frame):
        return sorted(keys, key=lambda k:np.mean(abs(k[0].signature-frame.signature)))[:3]

    def locate(self, frame):
        self.adjacent = None  # current optical frame from immediately preceding optical frame
        if self.last is None:
            if frame.index != 0:
                return None, "LOST", dict(reason="missing_first_frame_anchor"), None
            pose = np.eye(4)
            self.keys.append((frame,pose))
            self.last = (frame,pose)
            if np.count_nonzero(frame.depth)<32:
                return None,"LOST",dict(reason="origin_missing_depth"),None
            return None, "DEGRADED", dict(reason="first_frame_origin"), None
        previous, previous_pose = self.last
        # Reuse only an adjacent pose previously verified by registration.
        # Frame zero merely defines the origin; textureless starts still have
        # to pass the normal observability checks.
        if (previous.index>0 and frame.index==previous.index+1 and
                np.array_equal(previous.rgb,frame.rgb) and
                np.array_equal(previous.depth,frame.depth) and
                np.array_equal(previous.ray_depth,frame.ray_depth)):
            self.adjacent = np.eye(4)
            self.last = (frame,previous_pose)
            return previous_pose, "RELIABLE", dict(reason="identical_verified_rgbd",
                                                    reference=previous.index), (previous,previous_pose)
        candidates = self.timed("rank_keys", self.nearest_keys,
                                (k for k in self.keys if k[0] is not previous), frame)
        stats = {}
        for ref, anchor in [self.last]+candidates:
            T, info = self.match(ref,frame)
            if T is None and frame.index-ref.index<=2:
                T, tracked = self.match(ref,frame,flow=True)
                if T is None:
                    T,seeded = self.match(ref,frame,flow=True,seed_flow=True)
                    if T is not None or seeded.get("inliers",0)>tracked.get("inliers",0):
                        tracked = seeded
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
            if ref.index == frame.index-1:
                self.adjacent = T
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
            pose = self.align_to_surfaces(pose,frame)
            last_key = self.keys[-1][1]
            if np.linalg.norm(pose[:3,3]-last_key[:3,3])>.40 or rotation_deg(last_key[:3,:3].T @ pose[:3,:3])>20:
                self.keys.append((frame,pose))
            self.last = (frame,pose)
            self.resection_candidates.clear()
            return pose, "RELIABLE", dict(info, reference=ref.index), (previous,previous_pose)
        return None, "DEGRADED" if stats.get("inliers",0)>=6 else "LOST", stats, None
