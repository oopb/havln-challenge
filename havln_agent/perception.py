"""Allowlisted RGB-D input, camera-calibrated geometry and low-frequency semantics."""
import base64
from dataclasses import asdict, dataclass
import io
import math
import re
import time

import numpy as np
from PIL import Image

from .pillow_compat import RESAMPLING

from .api_client import FLAG, TEXT, object_schema
from .vision_protocol import coordinate_prompt, coordinate_schema, coordinate_unit, normalize_coordinates


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    hfov: float
    min_depth: float
    max_depth: float
    normalized: bool
    camera_height: float
    robot_height: float
    robot_radius: float
    forward_step: float
    turn_angle: float
    tilt_angle: float = 15.0
    camera_x: float = 0.0
    camera_z: float = 0.0
    max_step_height: float = 0.2

    def __post_init__(self):
        if not (self.width > 1 and self.height > 1 and 0 < self.hfov < 180 and
                0 <= self.min_depth < self.max_depth and self.camera_height > 0 and
                self.robot_height > 0 and self.robot_radius > 0 and
                self.forward_step > 0 and 0 < self.turn_angle <= 90 and 0 < self.tilt_angle <= 90 and 0 < self.max_step_height <= .2):
            raise ValueError('Unsupported camera or action calibration')


@dataclass
class Observation:
    rgb: np.ndarray
    depth: np.ndarray
    instruction: str
    captured_at: float
    pitch_deg: float = 0.0


def adapt_observation(raw, camera):
    # Deliberately copy only public inputs; raw can contain privileged fields.
    rgb = np.asarray(raw['rgb'])
    depth = np.asarray(raw['depth'])
    if depth.shape == (camera.height, camera.width, 1):
        depth = depth[..., 0]
    if depth.shape != (camera.height, camera.width):
        raise ValueError('Depth shape differs from runtime camera calibration')
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB image')
    instruction = raw['instruction']['text']
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Instruction sensor did not provide text')
    return Observation(rgb.copy(), depth.copy(), instruction, time.monotonic())


def metric_depth(depth, camera):
    raw = np.asarray(depth, dtype=np.float64)
    metres = raw * (camera.max_depth - camera.min_depth) + camera.min_depth if camera.normalized else raw
    valid = np.isfinite(raw) & (metres > camera.min_depth) & (metres <= camera.max_depth)
    if camera.normalized:
        valid &= (raw > 0) & (raw <= 1)
    return np.where(valid, metres, np.nan)


def focal_length(camera):
    return camera.width / (2 * math.tan(math.radians(camera.hfov) / 2))


class Geometry:
    def __init__(self, observation, camera, margin):
        self.camera, self.margin = camera, margin
        self.pitch_deg = observation.pitch_deg
        self.depth = metric_depth(observation.depth, camera)
        self.valid = np.isfinite(self.depth)
        self.fx = focal_length(camera)
        # Square pixels: fy == fx even when sensor height differs from width.
        v, u = np.indices(self.depth.shape)
        self.ray_x = (u - (camera.width - 1) / 2) / self.fx
        camera_ray_height = -(v - (camera.height - 1) / 2) / self.fx
        pitch = math.radians(observation.pitch_deg)
        self.ray_height = camera_ray_height * math.cos(pitch) + math.sin(pitch)
        self.ray_forward = math.cos(pitch) - camera_ray_height * math.sin(pitch)
        self.x = camera.camera_x + (u - (camera.width - 1) / 2) * self.depth / self.fx
        self.z = camera.camera_z + self.depth * self.ray_forward
        h = camera.camera_height + self.ray_height * self.depth
        self.height = h
        self.obstacles = self.valid & (h > 0.08) & (h < camera.robot_height)
        self.human_mask = np.zeros(self.depth.shape, dtype=bool)
        self.human_status = dict(source='current_depth_occupancy', semantic_identity='UNKNOWN', confirmed=0, uncertain=0, unlocalized=0)
        self._support_planes = None
        self._step_checks = {}

    def set_humans(self, scene):
        self.human_mask.fill(False)
        self._support_planes = None
        self._step_checks = {}
        people, uncertain = scene.get('humans', []), scene.get('uncertain_humanoids', [])
        self.human_status = dict(source='current_rgb_with_live_depth', confirmed=len(people),
                                 uncertain=len(uncertain), unlocalized=0)
        for entry in people + uncertain:
            box = entry.get('box')
            if box is None or not (box[0] < box[2] and box[1] < box[3]):
                self.human_status['unlocalized'] += 1
                continue
            x0, y0, x1, y1 = box
            self.human_mask[int(y0 * self.camera.height):int(math.ceil(y1 * self.camera.height)),
                            int(x0 * self.camera.width):int(math.ceil(x1 * self.camera.width))] = True

    def clearance(self, angle, limit):
        """Free distance along a body-width strip; positive bearing means left."""
        return self.diagnose(angle, limit)['clearance']

    def localize_human(self, box):
        """A box-depth estimate for memory; never an alternative collision test."""
        if box is None:
            return None
        left, top, right, bottom = box
        lo, hi = int(left * self.camera.width), int(math.ceil(right * self.camera.width))
        y0, y1 = int(top * self.camera.height), int(math.ceil(bottom * self.camera.height))
        depth = self.depth[y0:y1, lo:hi]
        valid = depth[np.isfinite(depth)]
        if not valid.size:
            return None
        distance = float(np.median(valid))
        x = ((left + right) * self.camera.width / 2 - (self.camera.width - 1) / 2) * distance / self.fx
        body_depth = self.z[y0:y1, lo:hi]
        return dict(x_right=x, z_forward=float(np.median(body_depth[np.isfinite(depth)])), frame='current_robot_camera',
                    source='rgb_box_depth_median', valid_fraction=float(valid.size / depth.size))

    def person_pass_risk(self, box, *, changed=None):
        """Check the RGB-selected region against the next sweep with room for motion."""
        cam = self.camera
        left, top, right, bottom = box
        roi = np.s_[int(top * cam.height):math.ceil(bottom * cam.height),
                    int(left * cam.width):math.ceil(right * cam.width)]
        valid = self.valid[roi]
        min_points = max(6, int(cam.width * cam.height * 0.0003))
        midpoint = (left + right) / 2
        side = "left" if midpoint < 0.4 else "right" if midpoint > 0.6 else "center"
        if changed is not None:
            rows, cols = np.nonzero(changed & ~self.valid)
            if rows.size and self._unknown_sweep(rows,cols,0.,cam.forward_step)[0].any():
                return dict(reason="missing_depth")
        elif min(valid.shape) < 2 or np.count_nonzero(valid) < max(min_points, valid.size / 2):
            return dict(region=side, reason="missing_depth")
        x, z = self.x[roi], self.z[roi]
        gap = np.hypot(x, np.maximum(0., z - cam.forward_step)) - cam.robot_radius
        close = self.obstacles[roi] & (z > 0) & (gap <= min(cam.forward_step, 2 * cam.robot_radius))
        if changed is not None:
            close &= changed[roi]
        rows, cols = np.nonzero(close)
        if rows.size < min_points or np.unique(rows).size < 2 or np.unique(cols).size < 2:
            return None
        overlap = close & (gap <= 0)
        ys, xs = np.nonzero(overlap)
        intrudes = ys.size >= min_points and np.unique(ys).size >= 2 and np.unique(xs).size >= 2
        # Use the points triggering the check rather than the center of a wide RGB box.
        lateral = np.median(x[overlap if intrudes else close])
        side = "center" if abs(lateral) < 0.25 * cam.robot_radius else "left" if lateral < 0 else "right"
        return dict(region=side, reason="body_overlap" if intrudes else "passing_margin",
                    swept_clearance_m=round(float(np.min(gap[close])), 3))

    def changed_pass_risk(self, before, after):
        # Both captures are at the same stance. Changes outside the old box
        # can be a moving person; unchanged walls need no new identification.
        changed = np.any(before.rgb != after.rgb,axis=2)
        if changed.shape != self.valid.shape:
            changed = np.asarray(Image.fromarray(changed.astype("uint8")*255).resize(
                (self.camera.width,self.camera.height),RESAMPLING.BOX))>0
        changed |= ~np.isclose(before.depth,after.depth,rtol=0.,atol=0.,equal_nan=True)
        return changed.any() and self.person_pass_risk([0.,0.,1.,1.],changed=changed)

    def new_sweep_intrusion(self, previous_depth):
        """At an unchanged camera pose, find a measured surface entering the next step."""
        cam = self.camera
        inside = self.obstacles & (self.z > 0) & (
            np.hypot(self.x, np.maximum(0., self.z - cam.forward_step)) <= cam.robot_radius)
        if not inside.any():
            return None
        old = metric_depth(previous_depth[inside], cam)
        old_x = cam.camera_x + self.ray_x[inside] * old
        old_z = cam.camera_z + self.ray_forward[inside] * old
        # Require a measured background clear of the sweep by the depth tolerance.
        tolerance = min(.02, .2 * cam.robot_radius)
        entered = (old > self.depth[inside] + tolerance) & (
            np.hypot(old_x, np.maximum(0., old_z - cam.forward_step)) > cam.robot_radius + tolerance)
        if not entered.any():
            return None
        inside[inside] = entered
        # Count only pixels belonging to solid patches, excluding isolated samples.
        blocks = inside[1:,1:] & inside[:-1,1:] & inside[1:,:-1] & inside[:-1,:-1]
        if not blocks.any():
            return None
        inside.fill(False)
        for y in (0, 1):
            for x in (0, 1):
                inside[y:y+blocks.shape[0], x:x+blocks.shape[1]] |= blocks
        if inside.sum() < max(6, int(cam.width * cam.height * .0003)):
            return None
        x, z = self.x[inside], self.z[inside]
        core = .25 * cam.robot_radius
        region = "right_edge" if np.all(x > core) else "left_edge" if np.all(x < -core) else "center"
        gap = np.hypot(x, np.maximum(0., z - cam.forward_step)) - cam.robot_radius
        return dict(source="same_stance_depth_change", next_step_prediction="likely_contact",
                    affected_regions=[dict(region=region, nearest_forward_m=round(float(z.min()), 3),
                                           swept_clearance_m=round(float(gap.min()), 3), support_pixels=len(z))])

    @staticmethod
    def unchanged_box(before, after, box):
        """Compare the normalized box separately at RGB and Depth resolution."""
        left, top, right, bottom = box
        for a, b in ((before.rgb, after.rgb), (before.depth, after.depth)):
            h, w = a.shape[:2]
            region = np.s_[int(top*h):math.ceil(bottom*h), int(left*w):math.ceil(right*w)]
            if not np.array_equal(a[region], b[region], equal_nan=True):
                return False
        return True

    def diagnose(self, angle, limit, obstacles=None):
        cam = self.camera
        radius = cam.robot_radius + self.margin
        limit = min(limit, cam.max_depth - radius)
        info = dict(angle=angle, angle_degrees=math.degrees(angle), clearance=0.0,
                    required_forward_step=cam.forward_step, robot_radius=cam.robot_radius,
                    safety_margin=self.margin, collision_strip_radius=radius,
                    inspected_distance=limit, depth_unit='metres', nearest_obstacle_distance=None,
                    collision_points=0, unknown_depth_pixels=0,
                    unknown_fraction=None, geometry_confidence='unknown', collision_strip=None,
                    path_state='UNKNOWN', unknown_sweep_pixels=0, unknown_outside_sweep_pixels=0,
                    unknown_ray_evidence=[],
                    collision_model='cylindrical_body_sweep', nearest_collision_travel=None,
                    body_height_band=[0.08, cam.robot_height], terrain_support='not_certified',
                    human_occupancy=dict(self.human_status, corridor_points=0, nearest_distance=None),
                    accepted=False, rejection_reasons=[])
        if limit <= 0:
            info['rejection_reasons'].append('depth_range_too_short')
            return info
        # Require the target footprint to lie within the observed horizontal FOV.
        if abs(angle) + math.atan2(radius, max(limit, cam.forward_step+radius)) >= math.radians(cam.hfov / 2):
            info['rejection_reasons'].append('outside_observed_fov')
            return info
        center = (cam.width - 1) / 2 - self.fx * math.tan(angle)
        half_width = self.fx * radius / max(cam.forward_step + radius, 0.5)
        lo, hi = max(0, int(center - half_width)), min(cam.width, int(center + half_width) + 1)
        # Invalid depths in the body-facing image region are unknown, never free.
        band = self.valid[:,lo:hi]
        info['unknown_depth_pixels'] = int((~band).sum())
        info['unknown_fraction'] = float((~band).mean()) if band.size else None
        info['collision_strip'] = dict(columns=[lo, hi], rows=[0,cam.height],
                                       radius_metres=radius, pixel_count=int(band.size))
        info['geometry_confidence'] = 'partial_depth' if not band.size or not band.all() else 'observed_depth'
        y0, y1 = 0,cam.height
        rows, columns = np.nonzero(~self.valid[y0:y1, lo:hi])
        rows, columns = rows + y0, columns + lo
        relevant, evidence = self._unknown_sweep(rows, columns, angle, min(limit, cam.forward_step))
        info['unknown_sweep_pixels'] = int(relevant.sum())
        info['unknown_outside_sweep_pixels'] = int(len(rows) - relevant.sum())
        info['unknown_ray_evidence'] = evidence
        info['sweep'] = dict(frame='candidate_local', along=[0, min(limit, cam.forward_step) + radius],
                             across=[-radius, radius], height=[0.08, cam.robot_height],
                             method='cylindrical_body_sweep_in_forward_camera_band',
                             known_current_body_radius=cam.robot_radius)
        along = -self.x * math.sin(angle) + self.z * math.cos(angle)
        across = self.x * math.cos(angle) + self.z * math.sin(angle)
        corridor = (self.obstacles if obstacles is None else obstacles) & (np.abs(across) <= radius) & (along > 0)
        info['collision_points'] = int(corridor.sum())
        if corridor.any():
            info['nearest_obstacle_distance'] = float(np.min(along[corridor]))
        # A circular footprint contacts each point according to its lateral
        # offset. Subtracting the full radius everywhere rejects empty corners
        # of the rectangular envelope, especially when looking obliquely.
        contact = along - np.sqrt(np.maximum(0, radius ** 2 - across ** 2))
        if corridor.any():
            # Audit the actual closest colliding Depth point. This does not
            # change collision acceptance, obstacle masking, or human safety.
            collision_contact=np.where(corridor,contact,np.inf)
            yy,xx=np.unravel_index(int(np.argmin(collision_contact)),corridor.shape)
            info['nearest_collision_travel']=float(collision_contact[yy,xx])
            info['nearest_collision_point']=dict(
                pixel_xy=[int(xx),int(yy)],along_m=float(along[yy,xx]),
                lateral_m=float(across[yy,xx]),height_above_local_origin_m=float(self.height[yy,xx]),
                depth_m=float(self.depth[yy,xx]),
                in_human_semantic_mask=bool(self.human_mask[yy,xx]),
                identity='unverified_depth_point')
        humans = corridor & self.human_mask
        info['human_occupancy']['corridor_points'] = int(humans.sum())
        if humans.any():
            nearest_human = float(np.min(along[humans]))
            info['human_occupancy']['nearest_distance'] = nearest_human
            if float(np.min(contact[humans])) < cam.forward_step:
                info['rejection_reasons'].append('human_or_uncertain_humanoid_occupied')
        collision_travel = info['nearest_collision_travel']
        info['clearance'] = max(0.0, min(limit, collision_travel if collision_travel is not None else limit))
        occupied = collision_travel is not None and collision_travel < cam.forward_step
        if not band.size or relevant.any():
            info['clearance'] = 0.0
            info['rejection_reasons'].append('unknown_depth_in_collision_strip')
        if info['clearance'] < cam.forward_step:
            info['rejection_reasons'].append('clearance_below_forward_step')
        info['accepted'] = not info['rejection_reasons']
        info['path_state'] = ('DYNAMIC' if 'human_or_uncertain_humanoid_occupied' in info['rejection_reasons'] else
                              'OCCUPIED' if occupied else 'UNKNOWN' if not band.size or relevant.any() or
                              limit < cam.forward_step else 'FREE')
        return info

    def _unknown_sweep(self, rows, columns, angle, distance):
        """Intersect unknown pixel rays with the first-step cylindrical sweep.

        A ray has no measured range. Exclude only ranges inside the current robot
        body or provably outside the body-height swept volume; never fill holes.
        The existing forward sensor window remains a visibility-model limitation.
        """
        cam = self.camera
        rx, rh = self.ray_x[rows, columns], self.ray_height[rows, columns]
        rz = self.ray_forward[rows, columns]
        along = -rx * math.sin(angle) + rz * math.cos(angle)
        across = rx * math.cos(angle) + rz * math.sin(angle)
        # Invalid/clipped pixels may hide objects inside MIN_DEPTH. That blind
        # near field is not free merely because the sensor cannot measure it.
        offset_along=-cam.camera_x*math.sin(angle)+cam.camera_z*math.cos(angle)
        offset_across=cam.camera_x*math.cos(angle)+cam.camera_z*math.sin(angle)
        near = cam.robot_radius / np.sqrt(rz * rz + rx * rx) if not (cam.camera_x or cam.camera_z) else np.zeros(rx.shape)
        far = np.full(rx.shape, cam.max_depth)
        radius = cam.robot_radius + self.margin
        for slope, offset, lower, upper in ((along, offset_along, 0, distance + radius),
                                             (across, offset_across, -radius, radius),
                                             (rh, cam.camera_height, 0.08, cam.robot_height)):
            parallel = np.abs(slope) < 1e-12
            a = np.divide(lower - offset, slope, out=np.full(rx.shape, -np.inf), where=~parallel)
            b = np.divide(upper - offset, slope, out=np.full(rx.shape, np.inf), where=~parallel)
            near, far = np.maximum(near, np.minimum(a, b)), np.minimum(far, np.maximum(a, b))
            far[parallel & ((offset < lower) | (offset > upper))] = -np.inf
        # The box above bounds the height interval. Refine its horizontal front
        # corners to a capsule: a disk swept along [0, distance]. Rays originate
        # at the segment start, so there is one positive exit from this volume.
        norm2 = along ** 2 + across ** 2
        side_exit = np.divide(radius, np.abs(across), out=np.full(rx.shape, np.inf),
                              where=np.abs(across) > 1e-12)
        cap_exit = (distance * along + np.sqrt(np.maximum(
            0, norm2 * radius ** 2 - distance ** 2 * across ** 2))) / norm2
        horizontal_exit = np.where(along <= 0, radius / np.sqrt(norm2),
                                   np.where(along * side_exit <= distance, side_exit, cap_exit))
        if not (cam.camera_x or cam.camera_z):
            far = np.minimum(far, horizontal_exit)
        relevant = (far >= near) & (far > 0)
        evidence = [dict(row=int(rows[i]), column=int(columns[i]),
                         possible_depth_metres=[float(near[i]), float(far[i])],
                         possible_along_metres=[float(along[i] * near[i]), float(along[i] * far[i])],
                         reason='unknown_ray_intersects_first_step_swept_body')
                    for i in np.flatnonzero(relevant)[:16]]
        return relevant, evidence

    @property
    def support_planes(self):
        if self._support_planes is None:
            from .terrain import measured_planes
            self._support_planes=measured_planes(self)
        return self._support_planes

    def movement_probe(self, angle=0.):
        """Fast live body-depth collision probe; no terrain fitting or certification.

        Only measured obstacles veto forward. Missing depth or FOV is an
        uncertainty report, not proof of a physical obstruction.
        """
        depth = self.diagnose(angle, self.camera.forward_step)
        if depth['path_state'] in ('OCCUPIED', 'DYNAMIC'):
            state = 'BLOCKED'
            reason = ('dynamic_human' if depth['path_state'] == 'DYNAMIC'
                      else 'occupied_next_step')
        else:
            uncertain = (not depth['accepted'] or bool(self.human_status['unlocalized']))
            state = 'UNCONFIRMED' if uncertain else 'EXECUTABLE'
            reason = ('unknown_depth_or_fov' if not depth['accepted'] else
                      'human_localization_unverified' if uncertain else None)
        return dict(state=state, reason=reason, depth=depth,
                    forward_policy='block_only_on_observed_obstacle',
                    positive_clearance_certified=state == 'EXECUTABLE',
                    collision_evidence_confirmed=state == 'BLOCKED',
                    support=dict(status='DEFERRED', reason='full_terrain_diagnostics_on_demand',
                                 terrain_certified=False),
                    check_mode='fast_live_depth_body_sweep',
                    diagnostic_tool='inspect_geometry' if state != 'EXECUTABLE' else None)

    def opening_alignment(self, *, include_centered=False):
        """Look several steps ahead for two facing depth edges around the current path."""
        if self.pitch_deg != 0:
            return None
        cam = self.camera
        step, radius = cam.forward_step, cam.robot_radius
        near = (self.obstacles & (self.height > cam.max_step_height + 0.03)
                & (self.z > step + radius) & (self.z <= 5 * step)
                & (np.abs(self.x) <= 4 * radius + step))
        if not near.any():
            return None
        jumps = np.diff(self.z, axis=1)
        left = near[:, :-1] & (self.x[:, :-1] < 0) & (jumps > 2 * step)
        right = near[:, 1:] & (self.x[:, 1:] > 0) & (jumps < -2 * step)
        rows = np.flatnonzero(left.any(axis=1) & right.any(axis=1))
        support = max(3, int(cam.height * 0.06))
        if rows.size < support:
            return None
        # Pick the innermost opposing edges on each common scanline.
        lc = left.shape[1] - 1 - np.argmax(left[rows, ::-1], axis=1)
        rc = 1 + np.argmax(right[rows], axis=1)
        lx, rx = self.x[rows, lc], self.x[rows, rc]
        lz, rz = self.z[rows, lc], self.z[rows, rc]
        center_depth = self.z[rows, (lc + rc) // 2]
        width = rx - lx
        paired = ((width > 2 * radius) & (width < 4 * step)
                  & (np.abs(lz - rz) < width) & (center_depth > np.maximum(lz, rz) + step))
        if np.count_nonzero(paired) < support:
            return None
        edges = np.column_stack((lx, rx, lz, rz))
        median = np.median(edges[paired], axis=0)
        # Disconnected scraps of furniture at different ranges cannot define a doorway.
        consistent = paired & (np.max(np.abs(edges - median), axis=1) <= radius / 2)
        support_rows = rows[consistent]
        if not any(len(run) >= support for run in np.split(support_rows, np.flatnonzero(np.diff(support_rows) > 1) + 1)):
            return None
        lx, rx, lz, rz = np.median(edges[consistent], axis=0)
        left_gap, right_gap = -lx - radius, rx - radius
        angle = math.degrees(math.atan2(rz - lz, rx - lx))
        if not include_centered and min(left_gap, right_gap) >= 0.8 * radius and abs(angle) <= cam.turn_angle:
            return None
        tight = min(left_gap, right_gap)
        off_center = tight <= 0.4 * radius and abs(left_gap - right_gap) >= radius
        must_align = tight <= 0 or off_center or (tight <= 0.8 * radius and abs(angle) > cam.turn_angle)
        return dict(action="realign" if must_align else "review_one_step",
                    range_m=round(float(min(lz, rz)), 2), normal_right_deg=round(-angle),
                    left_gap_m=round(float(left_gap), 2), right_gap_m=round(float(right_gap), 2))

    def approach_cross_section(self):
        """Check the projected straight line between measured sides, including continuous walls."""
        if self.pitch_deg != 0:
            return None
        cam = self.camera
        radius, step = cam.robot_radius, cam.forward_step
        # Test vertical strips across the opening at 2--5 steps. Keep the two
        # endpoints and the through-rays on the same image row.
        sample = np.s_[::4, ::2]
        x, z = self.x[sample], self.z[sample]
        body = self.obstacles[sample] & (self.height[sample] > cam.max_step_height + .03)
        rows_needed = max(3, math.ceil(cam.height * .06 / 4))
        if not np.any(body & (abs(x) < radius) & (z >= 1.5*step) & (z <= 5.5*step)):
            return None
        for steps_ahead in (2, 3, 4, 5):
            distance = steps_ahead * step
            band = body & (abs(z - distance) <= step / 2)
            left = np.where(band & (x < 0), x, -np.inf).max(axis=1)
            right = np.where(band & (x > 0), x, np.inf).min(axis=1)
            width = right - left
            paired = ((width > 2 * radius) & (width < 4 * step)
                      & (np.minimum(-left, right) < radius))
            rows = np.flatnonzero(paired)
            if len(rows) < rows_needed:
                continue
            middle = (left[rows] + right[rows]) / 2
            # A closed panel can return points on both sides. Require valid
            # rays beyond the slice across a full body width at its midpoint.
            ray_x = cam.camera_x + self.ray_x[sample][rows] * (distance - cam.camera_z)
            through = abs(ray_x - middle[:, None]) <= radius
            deep = (z[rows] > distance + step) & (self.depth[sample][rows] < cam.max_depth)
            rows = rows[through.any(axis=1) & np.all(~through | deep, axis=1)]
            for run in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1):
                if len(run) < rows_needed or max(np.ptp(left[run]), np.ptp(right[run])) > radius:
                    continue
                lx, rx = np.median(left[run]), np.median(right[run])
                if abs(lx + rx) < 2 * radius:
                    continue
                return dict(action="check_approach", range_m=round(distance, 2),
                            left_gap_m=round(float(-lx-radius), 2), right_gap_m=round(float(rx-radius), 2),
                            center_right_deg=round(math.degrees(math.atan2((lx+rx)/2, distance))))
        return None

    def occluded_side(self):
        """Find a near flank whose inward edge opens onto a much farther surface."""
        if self.pitch_deg != 0:
            return None
        cam = self.camera
        near = (self.obstacles & (self.height > cam.max_step_height + 0.03)
                & (self.z > 0) & (self.z <= 2 * cam.forward_step + cam.robot_radius)
                & (np.abs(self.x) > cam.robot_radius) & (np.abs(self.x) <= 2 * cam.robot_radius))
        if not near.any():
            return None
        jump = np.diff(self.z, axis=1)
        left = near[:, :-1] & (self.x[:, :-1] < 0) & (jump >= 2 * cam.forward_step)
        right = near[:, 1:] & (self.x[:, 1:] > 0) & (jump <= -2 * cam.forward_step)
        min_rows = max(3, int(cam.height * 0.05))
        sides = []
        for side, mask in (("left", left), ("right", right)):
            rows = mask.any(axis=1)
            if len(rows) >= min_rows and np.any(np.convolve(
                    rows.astype(int), np.ones(min_rows, dtype=int), mode="valid") == min_rows):
                sides.append(side)
        return "both" if len(sides) == 2 else next(iter(sides), None)

    def clipped_occluded_flanks(self, edge):
        """Which detected flanks extend below the level image near the next footprint?"""
        cam = self.camera
        flanks = set()
        for side in ("left", "right"):
            if edge not in (side, "both"):
                continue
            x = self.x[-2:] * (-1 if side == "left" else 1)
            near = (self.obstacles[-2:] & (self.height[-2:] > cam.max_step_height + 0.03)
                    & (x > cam.robot_radius) & (x <= 2 * cam.robot_radius)
                    & (self.z[-2:] > 0) & (self.z[-2:] <= 2 * cam.forward_step + cam.robot_radius))
            if np.count_nonzero(near.all(axis=0)) >= max(2, int(cam.width * 0.012)):
                flanks.add(side)
        return flanks

    def unresolved_tight_side(self, risk, low_view):
        """Check missing rays on the tight side at the patch and at the step endpoint."""
        if not risk or risk.get("next_step_prediction") != "tight_clearance":
            return None
        cam = self.camera
        clipped_base = self.near_surface_at_lower_edge()
        for patch in risk["affected_regions"]:
            # The gap alone is traversable. Require another view only if
            # missing rays on this side also intersect the actual body sweep.
            if patch["swept_clearance_m"] > min(0.04, 0.4 * cam.robot_radius) and not clipped_base:
                continue
            near = patch["nearest_forward_m"]
            region = patch["region"]
            if self._missing_at_range(region, near, low_view):
                return region
            # A low ray that sees past the near edge may still end inside the
            # rest of the step. Check the destination cross-section as well.
            if near < cam.forward_step and self._missing_at_range(region, cam.forward_step, low_view):
                return region
        return None

    def unresolved_step_region(self, low_view):
        """After a stall, check where the next step would place the body."""
        for region in ("center", "left_edge", "right_edge"):
            if self._missing_at_range(region, self.camera.forward_step, low_view):
                return region
        return None

    def drift_flank_evidence(self, lateral, low_view):
        """Check the flank opposite a measured lateral deflection."""
        side = "left_edge" if lateral > 0 else "right_edge"
        if self._missing_at_range(side, self.camera.forward_step, low_view):
            return dict(region=side, evidence="missing_depth")
        for patch in (self.forward_body_risk() or {}).get("affected_regions", []):
            if patch["region"] == side and "swept_clearance_m" in patch:
                return dict(region=side, swept_clearance_m=patch["swept_clearance_m"])
        return None

    def _missing_at_range(self, region, z, low_view):
        cam = self.camera
        rows, cols = np.nonzero(~self.valid & (self.ray_forward > 0))
        depth = (z - cam.camera_z) / self.ray_forward[rows, cols]
        dx = depth * self.ray_x[rows, cols]
        dy = depth * self.ray_height[rows, cols]
        x = cam.camera_x + dx
        height = cam.camera_height + dy
        core = cam.robot_radius * 0.25
        zone = {"left_edge": x < -core, "center": np.abs(x) <= core, "right_edge": x > core}[region]
        missing = ((depth > 0) & zone & (height > cam.max_step_height + 0.03)
                   & (height < cam.robot_height)
                   & (np.hypot(x, max(0.0, z - cam.forward_step)) <= cam.robot_radius)
                   & (np.hypot(x, z) >= cam.robot_radius))
        if low_view is not None and self.pitch_deg == 0 and missing.any():
            # Same optical center and yaw. A low-view ray must measure
            # beyond this particular point to clear the missing level ray.
            pitch, low_depth = low_view
            cs, sn = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
            indices = np.flatnonzero(missing)
            dz = z - cam.camera_z
            axial = dz * cs + dy[indices] * sn
            front = axial > 0
            indices, axial = indices[front], axial[front]
            u = np.rint((cam.width - 1) / 2 + self.fx * dx[indices] / axial).astype(int)
            v = np.rint((cam.height - 1) / 2 - self.fx * (dy[indices] * cs - dz * sn) / axial).astype(int)
            inside = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
            cleared = low_depth[v[inside], u[inside]] > axial[inside]
            missing[indices[inside][cleared]] = False
        return (np.count_nonzero(missing) >= max(3, int(cam.width * cam.height * 0.0001))
                and np.unique(rows[missing]).size >= 2 and np.unique(cols[missing]).size >= 2)

    def near_surface_at_lower_edge(self):
        """A nearby surface cut off by the level image may hide its base."""
        if self.pitch_deg != 0:
            return False
        cam = self.camera
        bottom = slice(-max(2, cam.height // 32), None)
        mask = (self.obstacles[bottom] & (self.height[bottom] > cam.max_step_height + 0.03)
                & (np.abs(self.x[bottom]) <= cam.robot_radius) & (self.z[bottom] > 0)
                & (self.z[bottom] <= 3 * cam.forward_step + cam.robot_radius))
        # Require adjacent columns at the image edge and in the band above it.
        columns = mask[-1] & (np.count_nonzero(mask, axis=0) >= max(2, mask.shape[0] // 2))
        width = max(2, cam.width // 64)
        return bool(columns.size >= width and np.any(
            np.convolve(columns.astype(int), np.ones(width, dtype=int), mode="valid") == width))

    def sweep_base_inspection(self, side, low_view, *, support=False, optical_point=None, cell_m=0.):
        """Locate a missing tread, lower-body sample, or mapped point in same-stance RGB-D."""
        cam = self.camera
        if optical_point is None:
            offsets = {"left": (-.85, -.5), "right": (.5, .85), "center": (-.25, 0., .25),
                       "both_sides": (-.85, -.5, .5, .85)}[side]
            x = np.asarray(offsets) * cam.robot_radius
            # The leading edge of the body advances one step at each lateral offset.
            nose = np.sqrt(cam.robot_radius**2 - x**2)
            dz = (nose[:, None] + cam.forward_step * np.array([.25, .5, 1.])).ravel() - cam.camera_z
            dx = np.repeat(x, 3) - cam.camera_x
            dy = (0. if support else cam.max_step_height + .03) - cam.camera_height
        else:
            # At level, optical y points down. This ray only checks the mapped sample.
            px, py, pz = optical_point
            dx, dy, dz = np.array([px]), -py, np.array([pz])
        seen = np.zeros(dz.size, dtype=bool)
        views = [(self.pitch_deg, self.depth)]
        if low_view is not None and self.pitch_deg == 0:
            views.append(low_view)
        for pitch, depth in views:
            angle = math.radians(pitch)
            cs, sn = math.cos(angle), math.sin(angle)
            axial = dz * cs + dy * sn
            idx = np.flatnonzero(axial > 0)
            u = np.rint((cam.width-1)/2 + self.fx * dx[idx]/axial[idx]).astype(int)
            v = np.rint((cam.height-1)/2 - self.fx * (dy*cs - dz[idx]*sn)/axial[idx]).astype(int)
            inside = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
            idx = idx[inside]
            measured = depth[v[inside], u[inside]]
            measured = np.where(measured < cam.max_depth, measured, np.nan)
            if support:
                # A distant return through a drop is not support under the body.
                delta = np.abs(measured / axial[idx] - 1.)
                seen[idx] |= ((delta * abs(dy) <= cam.max_step_height)
                              & (delta * np.hypot(dx[idx], dz[idx]) <= cam.robot_radius / 2))
            else:
                seen[idx] |= np.isfinite(measured) & (measured >= axial[idx] - cell_m / math.sqrt(2))
        if seen.all():
            return None
        region = ("mapped_" if optical_point is not None else "tread_" if support else "lower_") + side
        down = np.degrees(np.arctan2(-dy, dz[~seen])).max()
        half_fov = math.degrees(math.atan((cam.height-1) / (2*self.fx)))
        clicks = max(0, math.ceil((down - half_fov) / cam.tilt_angle))
        if clicks and (low_view is None or -low_view[0] < clicks * cam.tilt_angle):
            if optical_point is not None:
                angle = math.radians(-clicks * cam.tilt_angle)
                axial = pz * math.cos(angle) + dy * math.sin(angle)
                vertical = dy * math.cos(angle) - pz * math.sin(angle)
                if (axial <= 0 or self.fx * abs(px) > axial * (cam.width - 1) / 2
                        or self.fx * abs(vertical) > axial * (cam.height - 1) / 2):
                    return dict(region=region, action="inspect_from_new_position")
            return dict(region=region, action="inspect_low_rgbd", look_down_from_level=clicks)
        return dict(region=region, action="inspect_from_new_position")

    def low_view_covers_step(self, flank=None):
        """Do measured rays reach below the level view across the next footprint?"""
        cam = self.camera
        if self.pitch_deg >= 0 or cam.forward_step <= cam.camera_z:
            return False
        depth = np.divide(cam.forward_step - cam.camera_z, self.ray_forward,
                          out=np.zeros_like(self.ray_forward),
                          where=self.ray_forward > 0)
        # Intersect rays with the vertical plane through the next body center.
        # Exclude rays below climbable terrain and above the level frame's bottom.
        x = cam.camera_x + depth * self.ray_x
        h = cam.camera_height + depth * self.ray_height
        level_bottom = cam.camera_height - (cam.forward_step - cam.camera_z) * cam.height / (2 * self.fx)
        band = (depth > 0) & (h > cam.max_step_height + 0.03) & (h < level_bottom)
        reached = self.valid & (self.depth >= depth)
        if flank is not None:
            outward = -x if flank == "left" else x
            shoulder = band & (outward >= 0.5 * cam.robot_radius) & (outward <= cam.robot_radius)
            count = np.count_nonzero(shoulder)
            return count >= 2 and np.count_nonzero(reached & shoulder) >= 0.9 * count
        for lo, hi in ((-cam.robot_radius, 0), (0, cam.robot_radius)):
            side = band & (x >= lo) & (x < hi)
            count = np.count_nonzero(side)
            if count < 2 or 2 * np.count_nonzero(reached & side) < count:
                return False
        return True

    def flank_narrows(self, flank):
        """Does the measured flank turn inward along the next straight step?"""
        cam = self.camera
        outward = -self.x if flank == "left" else self.x
        mask = (self.obstacles & (self.height > cam.max_step_height + 0.03)
                & (outward > 0) & (outward <= 2 * cam.robot_radius) & (self.z > 0))
        half_step = cam.forward_step / 2
        near = outward[mask & (self.z < half_step)]
        ahead = outward[mask & (self.z >= half_step) & (self.z <= cam.forward_step + cam.robot_radius)]
        min_points = max(6, int(cam.width * cam.height * 0.0003))
        if min(near.size, ahead.size) < min_points:
            return False
        return np.percentile(near, 5) - np.percentile(ahead, 5) > min(0.02, 0.2 * cam.robot_radius)

    def forward_body_risk(self, *, next_step_only=False, below_level_only=False):
        """Predict contact or a close pass during the next straight action.

        Project measured obstacles into the horizontal sweep of the robot's
        circular footprint. Return the strongest spatially supported result.
        An absent prediction does not certify blind areas or future motion.
        """
        cam = self.camera
        radius = cam.robot_radius
        step = cam.forward_step
        # Small allowances for grazing contact. The wider band is advisory
        # so narrow passages remain traversable after a fresh observation.
        contact_radius = radius + min(0.01, 0.10 * radius)
        contact_travel = step + min(0.02, 0.08 * step)
        caution_gap = min(0.08, 0.80 * radius)
        advisory_radius = radius + min(0.02, 0.20 * radius)
        lookahead = step + radius + min(0.20, 0.80 * step)
        lateral = np.abs(self.x)
        measured = (self.obstacles & (self.height > cam.max_step_height + 0.03)
                    & (self.z > 0) & (lateral <= radius + caution_gap)
                    & (self.z <= max(lookahead, contact_travel + contact_radius,
                                    step + radius + caution_gap)))
        if below_level_only:
            # Only retain points a fresh level frame cannot see. Visible people
            # and obstacles are always evaluated from the current sensor frame.
            level_bottom = cam.camera_height - (self.z - cam.camera_z) * cam.height / (2 * self.fx)
            measured &= self.height < level_bottom
        if not measured.any():
            return None
        rows, columns = np.nonzero(measured)
        x, z = self.x[measured], self.z[measured]
        # Distance to the straight segment traveled by the body center,
        # minus the body radius. Beyond the endpoint the cap is rounded.
        clearance = np.hypot(x, np.maximum(0.0, z - step)) - radius
        contact = np.hypot(x, np.maximum(0.0, z - contact_travel)) <= contact_radius
        levels = [("likely_contact", contact)]
        if not next_step_only:
            levels.extend((
                ("sparse_overlap", (clearance <= 0) & (np.hypot(x, z) >= radius)),
                ("margin_only", contact),
                ("tight_clearance", clearance <= caution_gap),
                (None, (np.abs(x) <= advisory_radius) & (z <= lookahead)
                 & (z > radius * 0.8)),
            ))
        min_points = max(6, int(cam.width * cam.height * 0.0003))
        min_rows = max(2, int(cam.height * 0.035))
        min_columns = max(2, int(cam.width * 0.012))
        core = radius * 0.25
        zones = (("left_edge", x < -core), ("center", np.abs(x) <= core),
                 ("right_edge", x > core))
        for prediction, level_mask in levels:
            candidates = []
            for region, zone in zones:
                mask = level_mask & zone
                count = int(np.count_nonzero(mask))
                if prediction == "sparse_overlap":
                    # A thin upright edge may appear on nonadjacent rows.
                    # Require height support at nearly the same ground position.
                    if (count < 3 or np.unique(rows[mask]).size < 3
                            or np.ptp(x[mask]) > 0.2 * radius or np.ptp(z[mask]) > 0.2 * radius
                            or np.ptp(self.height[rows[mask], columns[mask]]) < 0.3 * radius):
                        continue
                elif (count < min_points or np.unique(rows[mask]).size < min_rows
                        or np.unique(columns[mask]).size < min_columns):
                    continue
                # A supported patch inside the margin alone warrants another
                # view. Require physical overlap within that patch for a veto.
                if prediction == "likely_contact" and np.count_nonzero(clearance[mask] <= 0) < min_points:
                    continue
                item = dict(region=region, nearest_forward_m=round(float(z[mask].min()), 3),
                            support_pixels=count)
                if prediction:
                    item["swept_clearance_m"] = round(float(clearance[mask].min()), 3)
                candidates.append(item)
            if candidates:
                if (prediction == "tight_clearance"
                        and {"left_edge", "right_edge"}.issubset(p["region"] for p in candidates)
                        and self._off_center_in_narrowing_gap(x, z, min_points)):
                    prediction = "narrowing_passage"
                candidates.sort(key=lambda item: item["nearest_forward_m"])
                result = dict(source="current_public_depth", identity="unverified_obstacle",
                              affected_regions=candidates[:2], robot_radius_m=radius)
                if prediction == "sparse_overlap":
                    result["unverified_side"] = candidates[0]["region"]
                if prediction:
                    result["next_step_prediction"] = prediction
                return result
        return None

    def _off_center_in_narrowing_gap(self, x, z, min_points):
        """Compare measured passage widths before and across the front of the next footprint."""
        radius, step = self.camera.robot_radius, self.camera.forward_step
        near = (z >= step - radius) & (z < step)
        far = (z >= step) & (z <= step + radius)
        widths = []
        for band in (near, far):
            left, right = -x[band & (x < -radius * 0.25)], x[band & (x > radius * 0.25)]
            if min(left.size, right.size) < min_points:
                return False
            # Each edge needs several supporting returns; a single outlier
            # must not make a parallel passage look like a wedge.
            widths.append((np.percentile(left, 5), np.percentile(right, 5)))
        left, right = widths[1]
        margin = min(0.04, 0.4 * radius)
        return (sum(widths[0]) - (left + right) >= margin
                and abs(left - right) >= margin / 2 and min(left, right) < radius + margin)

    def central_forward_obstruction(self):
        """Conservative live Depth evidence for a *central* body obstruction.

        The ordinary cylindrical probe may report BLOCKED for a side wall or
        stair edge that lies near the footprint boundary, even when a real
        forward step succeeds. Do not promote such side-only samples to an
        automatic motion veto. Require a coherent measured patch crossing the
        robot's central travel corridor, above nominal negotiable step height.
        This is not terrain certification, nor a semantic obstacle label.
        """
        cam = self.camera
        radius = cam.robot_radius + self.margin
        # Center of the swept footprint, not the whole width where grazing
        # side surfaces have produced false positive blocks in Habitat.
        central_half_width = radius * 0.25
        measured = (self.obstacles
            & (self.height > cam.max_step_height + 0.03)
            & (np.abs(self.x) <= central_half_width)
            & (self.z > cam.robot_radius)
            & (self.z <= cam.forward_step + radius))
        count = int(measured.sum())
        # Resolution-scaled spatial support; do not veto on a single noisy ray.
        minimum = max(4, int(self.camera.width * self.camera.height * 0.0002))
        if count < minimum:
            return dict(confirmed=False,central_support_pixels=count,
                required_support_pixels=minimum,
                reason='no_coherent_centerline_obstacle',
                side_obstacles_may_remain=True)
        depth_candidates = np.where(measured, self.z, np.inf)
        row, col = np.unravel_index(int(np.argmin(depth_candidates)),
                                    depth_candidates.shape)
        rows, cols = np.where(measured)
        w, h = cam.width, cam.height
        return dict(confirmed=True,central_support_pixels=count,
            required_support_pixels=minimum,
            nearest_along_m=round(float(self.z[row,col]), 3),
            nearest_depth_m=round(float(self.depth[row,col]), 3),
            nearest_height_m=round(float(self.height[row,col]), 3),
            source_pixel_xy=[int(col),int(row)],
            focus_point_xy_norm=[round((col + .5) / w, 4),
                                 round((row + .5) / h, 4)],
            focus_region_xyxy_norm=[
                round(float(cols.min()) / w, 4),
                round(float(rows.min()) / h, 4),
                round(float(cols.max() + 1) / w, 4),
                round(float(rows.max() + 1) / h, 4)],
            identity='unverified_depth_obstacle',
            reason='measured_high_centerline_occupancy_not_terrain_or_identity_proof')

    def assess_step(self, angle=0.):
        from . import terrain
        key=round(float(angle),6)
        if key in self._step_checks:return self._step_checks[key]
        proof=terrain.review(self,angle)
        depth=self.diagnose(angle,self.camera.forward_step,terrain.obstacle_mask(self,proof))
        if depth['path_state'] in ('OCCUPIED','DYNAMIC'):
            state,reason='BLOCKED','dynamic_human' if depth['path_state']=='DYNAMIC' else 'occupied_next_step'
        elif proof['status']=='BLOCKED':
            state,reason='BLOCKED',proof['reason']
        elif not depth['accepted']:
            state,reason='NEEDS_VIEW','unknown_depth_or_fov'
        elif self.human_status['unlocalized']:
            state,reason='NEEDS_VIEW','human_localization_unverified'
        elif proof['status']!='SUPPORTED':
            state,reason='NEEDS_VIEW',proof['reason']
        else:
            state,reason='EXECUTABLE',None
        result=dict(state=state,reason=reason,depth=depth,support=proof)
        self._step_checks[key]=result
        return result

    def metadata(self):
        return dict(camera=asdict(self.camera), pitch_deg=self.pitch_deg, depth_unit='metres',
                    safety_margin=self.margin, valid_fraction=float(self.valid.mean()),
                    human_occupancy=self.human_status)


BOX = {'type': 'array', 'minItems': 4, 'maxItems': 4,
       'items': {'type': 'number', 'minimum': 0, 'maximum': 1}}
UNCERTAIN_OBJECT = object_schema({'description': TEXT, 'box': {'anyOf': [BOX, {'type': 'null'}]}})

SCENE_SCHEMA = object_schema({
    'description': TEXT,
    'landmarks': {'type': 'array', 'maxItems': 30, 'items': object_schema({
        'name': TEXT, 'direction': {'enum': ['left', 'front', 'right']}})},
    'humans': {'type': 'array', 'maxItems': 20, 'items': object_schema({
        'activity': TEXT,
        'box': BOX})},
    'uncertain_humanoids': {'type': 'array', 'maxItems': 20, 'items': UNCERTAIN_OBJECT},
    'static_obstacles': {'type': 'array', 'maxItems': 30, 'items': UNCERTAIN_OBJECT},
    'final_target_visible': FLAG,
    'final_target_evidence': TEXT})
SCENE_SCHEMA['properties'].update(
    uncertainty=TEXT, instruction_evidence=TEXT,
    regions={'type': 'array', 'maxItems': 20, 'items': object_schema(dict(
        name=TEXT, box={'anyOf': [BOX, {'type': 'null'}]},
        terrain={'enum': ['stairs_up', 'stairs_down', 'floor', 'unknown']}, evidence=TEXT))})


def normalize_scene(scene):
    scene = dict(scene)
    uncertain, static = list(scene['uncertain_humanoids']), []
    pattern = r'mannequin|humanoid|human[- ]shaped|person[- ]shaped'
    for entry in scene['static_obstacles']:
        (uncertain if re.search(pattern, entry['description'], re.I) else static).append(entry)
    descriptions = [scene['description']] + [item['name'] for item in scene['landmarks']]
    if not scene['humans'] and not uncertain and any(re.search(pattern, text, re.I) for text in descriptions):
        uncertain.append(dict(description='Human-shaped object mentioned without a localized box.', box=None))
    return dict(scene, uncertain_humanoids=uncertain, static_obstacles=static)


def image_url(observation, max_edge=None):
    """Encode real RGB; optionally bound panoramas without changing sensor history."""
    buffer = io.BytesIO()
    frame = Image.fromarray(observation.rgb)
    if max_edge is not None and max(frame.size) > max_edge:
        frame.thumbnail((max_edge, max_edge), RESAMPLING.LANCZOS)
    frame.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def depth_image_url(observation, camera, max_edge=640, display_max_m=5.0):
    """Encode PUBLIC Depth as a metrically labeled *visualization* for VLM.

    Pixel alignment is by normalized image coordinates; RGB and Depth may
    have different resolutions. Near=dark, far=bright, invalid=magenta.
    This does not create hidden geometry, navigation permission or a map.
    """
    raw=np.asarray(observation.depth, dtype=np.float64)
    if raw.ndim==3 and raw.shape[-1]==1:
        raw=raw[:,:,0]
    if raw.ndim!=2:
        raise ValueError('Expected 2D public Depth for VLM observation')
    metres=(raw*(camera.max_depth-camera.min_depth)+camera.min_depth
            if camera.normalized else raw)
    valid=(np.isfinite(raw) & np.isfinite(metres)
           & (metres>camera.min_depth) & (metres<=camera.max_depth))
    if camera.normalized:
        valid &= (raw>0) & (raw<=1)
    brightness=np.uint8(np.clip(
        np.nan_to_num(metres,nan=display_max_m,posinf=display_max_m,
                      neginf=0) / display_max_m,0,1)*255)
    visualization=np.repeat(brightness[:,:,None],3,axis=2)
    visualization[~valid]=[255,0,255]
    frame=Image.fromarray(visualization,'RGB')
    if max_edge and max(frame.size)>max_edge:
        frame.thumbnail((max_edge,max_edge),RESAMPLING.NEAREST)
    buf=io.BytesIO()
    frame.save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()


def perceive(client, observation, task_context, image_context):
    """Answer one question from one RGB image; all metric work remains local."""
    result = client.complete(
        'visual_perception', 'scene',
        'Describe only the supplied single camera image. image_context labels current versus historical '
        'keyframes; a historical image never describes live geometry or current humans. Report visible landmarks and '
        'people, preserving activities. Human boxes use the declared [left,top,right,bottom] image unit. '
        'Separate definite people in humans, uncertain human-shaped objects in uncertain_humanoids, '
        'and ordinary static objects in static_obstacles. Dark untextured simulated people may '
        'look like mannequins, humanoids or cropped torsos: retain them as uncertain humanoids, '
        'never silently omit them or classify them only as ordinary furniture. Use a visible-part '
        'box when possible, otherwise a null box for uncertain objects. '
        'Do not infer metric distances, hidden rooms, unobserved people or task success. '
        'Be concise: focus on current_task and the ONE question, plus nearby people, temporary '
        'obstacles and possible walkable approach/entry regions. Visible stairs or an opening are '
        'useful approach cues even when the full route or distant landing cannot be seen; '
        'do not demand proof of the entire staircase to describe what is visible. '
        'A visually open patch is NOT a certified collision-free or human-free path; only live Depth '
        'and the Local Motion Controller can authorize steps. '
        'When stopping_condition is absent, set final_target_visible=false and final_target_evidence empty; '
        'do not list absent final destinations. Mark final_target_visible only with specific visual evidence matching the '
        'instruction stopping condition; a visible landmark alone does not prove arrival. '
        'Include uncertainty, instruction_evidence and localized regions when available. '
        'Report unknown terrain/direction or null boxes when evidence is insufficient; never guess.' + coordinate_prompt(task_context),
        dict(task_context, image_context=image_context),
        coordinate_schema(SCENE_SCHEMA, coordinate_unit(task_context)),
        image_url=image_url(observation), cache=True,
        normalize=lambda value: normalize_coordinates(value, SCENE_SCHEMA), result_schema=SCENE_SCHEMA,
    )
    return normalize_scene(result)


MULTIVIEW_SCHEMA = object_schema(dict(
    views=dict(type='array', minItems=1, maxItems=4, items=object_schema(dict(
        observation_id=dict(type='string'), scene=SCENE_SCHEMA))),
    changes=dict(type='array', maxItems=20, items=object_schema(dict(
        from_observation_id=dict(type='string'), to_observation_id=dict(type='string'), target=TEXT,
        change=dict(enum=['APPEARED', 'DISAPPEARED', 'VIEWPOINT_CHANGE', 'UNCERTAIN']), evidence=TEXT))),
    uncertainty=TEXT))


def perceive_views(client, frames, instruction):
    """One bounded VLM request; image changes remain hypotheses, never motion measurements."""
    from .api_client import APIError
    sources = [source for _, source in frames]
    identifiers = [source['observation_id'] for source in sources]
    def validate(value):
        if [view['observation_id'] for view in value['views']] != identifiers:
            raise APIError('multiview_observation_ids_must_match_images_in_order')
        times = {source['observation_id']: source['captured_at'] for source in sources}
        for change in value['changes']:
            before, after = change['from_observation_id'], change['to_observation_id']
            if before not in times or after not in times or before == after or times[before] > times[after]:
                raise APIError('invalid_multiview_change_sources')
    value = client.complete('visual_perception', 'scene_multiview',
        'Analyze only these at most four historical RGB images in the exact supplied order and IDs. '
        'Give one scene per image, including landmarks, human/uncertain-humanoid boxes, obstacles and '
        'visible regions. Distinguish stair structures, entry, treads and landings with uncertainty. '
        'Describe bounded cross-image changes using actual observation IDs and capture chronology. '
        'All images are historical: never claim current humans/free space, metric motion, 3D coordinates, '
        'route choices or task completion. A changed viewpoint is not proof of robot displacement.' + coordinate_prompt(instruction),
        dict(mode='compare_views',question=instruction['question'],observations=[dict(observation_id=i) for i in identifiers],
             vision_contract=instruction.get('vision_contract',{})),
        coordinate_schema(MULTIVIEW_SCHEMA, coordinate_unit(instruction)),
        image_url=[image_url(observation) for observation, _ in frames], cache=True,
        normalize=lambda value: normalize_coordinates(value, MULTIVIEW_SCHEMA),
        result_schema=MULTIVIEW_SCHEMA, validate=validate)
    return dict(value, views=[dict(view, scene=normalize_scene(view['scene'])) for view in value['views']])
