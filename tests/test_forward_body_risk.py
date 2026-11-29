"""Advisory full-body public-Depth risk, independent of collision ground truth."""
import time
import unittest

import numpy as np

from havln_agent.perception import Camera, Geometry, Observation


def camera():
    return Camera(width=256, height=256, hfov=90,
                  min_depth=0, max_depth=10, normalized=True,
                  camera_height=1.25, robot_height=1.5,
                  robot_radius=0.1, forward_step=0.25, turn_angle=15)


def observed(depth, pitch=0):
    return Observation(
        rgb=np.zeros((256, 256, 3), dtype=np.uint8),
        depth=depth, instruction="Cross the room.",
        captured_at=time.monotonic(), pitch_deg=pitch)


class ForwardBodyRiskTests(unittest.TestCase):
    def test_tread_evidence_requires_measured_ordered_surfaces(self):
        from havln_agent.terrain import visible_treads
        from types import SimpleNamespace
        c = camera()
        x, z = np.meshgrid(np.linspace(-.3,.3,121), np.linspace(.36,1.2,169))
        def candidates(levels):
            height = np.zeros_like(x)
            planes = []
            for lo, hi, h in levels:
                mask = (z >= lo) & (z < hi)
                height[mask] = h
                planes.append(dict(flat_pixels=mask, mask=mask, height_m=h))
            g = SimpleNamespace(camera=c, x=x, z=z, height=height, valid=np.ones_like(x,dtype=bool),
                                support_planes=planes)
            return [t for t in visible_treads(g) if t["bearing_right_deg"] == 0]
        flat = (.36,.58,0.)
        down = (.58,.85,-.17)
        self.assertEqual(candidates([flat]), [])
        self.assertEqual(candidates([flat,(.90,1.2,-.17)]), [])
        self.assertEqual(candidates([flat,(.58,.85,-.45)]), [])
        self.assertEqual(candidates([flat,down])[0]["successive_height_changes"], 1)
        measured = candidates([flat, down, (.85,1.2,-.34)])[0]
        self.assertEqual(measured["successive_height_changes"], 2)
        self.assertEqual(measured["observed_body_strips"], 5)
        self.assertAlmostEqual(measured["height_change_m"], -.17)

    def test_right_side_warning_without_centerline_obstruction(self):
        d = np.full((256, 256), 0.3, dtype=np.float32)
        # 0.4 m Depth at x≈+0.10 m, well outside the old ±0.025 m
        # center-only corridor but inside the robot radius + small margin.
        d[75:150, 156:168] = 0.04
        geometry = Geometry(observed(d), camera(), margin=0.0)
        self.assertFalse(geometry.central_forward_obstruction()["confirmed"])
        risk = geometry.forward_body_risk()
        self.assertIsNotNone(risk)
        self.assertEqual(risk["identity"], "unverified_obstacle")
        self.assertIn("right_edge", [r["region"] for r in
                                     risk["affected_regions"]])
        self.assertTrue(any(0.35 < r["nearest_forward_m"] < 0.45
                            for r in risk["affected_regions"]))

    def test_left_side_warning(self):
        d = np.full((256, 256), 0.3, dtype=np.float32)
        d[75:150, 87:99] = 0.04
        risk = Geometry(observed(d), camera(), margin=0).forward_body_risk()
        self.assertIn("left_edge", [r["region"] for r in
                                    risk["affected_regions"]])

    def test_far_open_depth_has_no_warning(self):
        d = np.full((256, 256), 0.4, dtype=np.float32)
        self.assertIsNone(
            Geometry(observed(d), camera(), margin=0).forward_body_risk())

    def test_rounded_sweep_distinguishes_contact_from_corner_clearance(self):
        # Same wall depth, different lateral offset at the rounded end of a step.
        for columns, prediction in ((slice(124, 132), "margin_only"),
                                    (slice(165, 174), "tight_clearance")):
            with self.subTest(prediction=prediction):
                depth = np.full((256, 256), 0.4, dtype=np.float32)
                depth[110:140, columns] = 0.036  # a wall 0.36 m ahead
                g = Geometry(observed(depth), camera(), margin=0)
                risk = g.forward_body_risk()
                self.assertEqual(risk["next_step_prediction"], prediction)
                self.assertGreater(risk["affected_regions"][0]["swept_clearance_m"], 0)
                self.assertEqual(g.forward_body_risk(next_step_only=True) is not None,
                                 prediction == "likely_contact")

    def test_floor_seen_looking_down_does_not_predict_collision(self):
        cam = camera()
        g = Geometry(observed(np.ones((256, 256)), pitch=-75), cam, margin=0)
        floor = -cam.camera_height / g.ray_height / cam.max_depth
        self.assertIsNone(Geometry(observed(floor, pitch=-75), cam, margin=0)
                          .forward_body_risk())

    def test_close_surface_at_level_image_edge_indicates_blind_area(self):
        depth = np.full((256, 256), 0.4, dtype=np.float32)
        depth[-8:, 116:140] = 0.075
        g = Geometry(observed(depth), camera(), margin=0)
        self.assertTrue(g.near_surface_at_lower_edge())
        self.assertIsNone(g.forward_body_risk())
        depth[-1, :] = 0
        self.assertFalse(Geometry(observed(depth), camera(), margin=0).near_surface_at_lower_edge())

    def test_low_view_needs_measured_rays_on_both_sides(self):
        depth = np.full((256, 256), 0.4, dtype=np.float32)
        self.assertTrue(Geometry(observed(depth, -30), camera(), 0).low_view_covers_step())
        depth[:, :128] = 0
        partial = Geometry(observed(depth, -30), camera(), 0)
        self.assertFalse(partial.low_view_covers_step())
        self.assertFalse(partial.low_view_covers_step("left"))
        self.assertTrue(partial.low_view_covers_step("right"))

    def test_inspection_requires_low_rays_on_the_indicated_swept_base(self):
        cam = camera()
        far = np.full((cam.height, cam.width), .4)
        level = Geometry(observed(far), cam, 0)
        prompt = level.sweep_base_inspection("left", None)
        pitch = -prompt["look_down_from_level"] * cam.tilt_angle
        low = Geometry(observed(far, pitch), cam, 0)
        metres = low.depth.copy()
        metres[:, :cam.width//2] = np.nan
        self.assertEqual(level.sweep_base_inspection("left", (pitch, metres))["action"],
                         "inspect_from_new_position")
        self.assertIsNone(level.sweep_base_inspection("right", (pitch, metres)))
        self.assertIsNotNone(level.sweep_base_inspection("center", (pitch, low.depth), support=True))
        # A return on the floor supports the tread check, a return beyond it does not.
        pitch = -75
        low = Geometry(observed(far, pitch), cam, 0)
        floor = -cam.camera_height / low.ray_height
        self.assertIsNone(level.sweep_base_inspection("center", (pitch, floor), support=True))
        self.assertIsNotNone(level.sweep_base_inspection("center", (pitch, floor * 1.5), support=True))

    def test_low_depth_distinguishes_parallel_wall_from_inward_flank(self):
        cam = camera()
        open_depth = np.full((cam.height, cam.width), 0.4)
        rays = Geometry(observed(open_depth, -30), cam, 0)
        for slope in (0., 0.3):
            divisor = slope * rays.ray_forward - rays.ray_x
            surface = np.divide(0.18, divisor, out=np.full_like(divisor, np.inf), where=divisor > 0)
            wall = np.minimum(open_depth, surface / cam.max_depth)
            for side, depth in (("left", wall), ("right", np.fliplr(wall))):
                self.assertEqual(Geometry(observed(depth, -30), cam, 0).flank_narrows(side), slope > 0)

    def test_unknown_rays_must_intersect_same_side_at_obstacle_range(self):
        depth = np.full((256, 256), 0.4, dtype=np.float32)
        depth[145:190, 196:201] = 0.022
        for cols, expected in ((slice(148, 152), "right_edge"),  # inside the right sweep
                               (slice(105, 109), None),          # opposite side
                               (slice(220, 224), None)):         # outside body radius
            with self.subTest(cols=cols):
                frame = depth.copy()
                frame[170:175, cols] = 0
                g = Geometry(observed(frame), camera(), 0)
                risk = g.forward_body_risk()
                self.assertEqual(risk["next_step_prediction"], "tight_clearance")
                self.assertEqual(g.unresolved_tight_side(risk, None), expected)
                low = np.full_like(g.depth, np.nan)
                # Valid depth elsewhere in the low frame cannot clear these rays.
                low[:, :128] = 4.0
                self.assertEqual(g.unresolved_tight_side(risk, (-30, low)), expected)
                low.fill(0.1)  # a nearer surface still occludes the test point
                self.assertEqual(g.unresolved_tight_side(risk, (-30, low)), expected)
                low.fill(4.0)
                self.assertIsNone(g.unresolved_tight_side(risk, (-30, low)))

    def test_opening_alignment_sees_both_jambs_before_next_step_is_at_risk(self):
        cam = camera()
        frame = np.full((256, 256), 0.4)
        frame[75:190, :118] = 0.08
        frame[75:190, 182:] = 0.105
        for side, depth in (("left", frame), ("right", np.fliplr(frame))):
            geom = Geometry(observed(depth), cam, 0)
            self.assertIsNone(geom.forward_body_risk())
            alignment = geom.opening_alignment()
            self.assertEqual(alignment["action"], "realign")
            self.assertLess(alignment[side + "_gap_m"], 0)
            self.assertGreater(alignment["range_m"], 2 * cam.forward_step)
        frame[75:190, :118] = 0.4
        self.assertIsNone(Geometry(observed(frame), cam, 0).opening_alignment())
        self.assertIsNone(Geometry(observed(frame), cam, 0).opening_alignment(include_centered=True))
        frame[75:190, :73] = 0.105  # centered, parallel approach
        geom = Geometry(observed(frame), cam, 0)
        self.assertIsNone(geom.opening_alignment())
        measured = geom.opening_alignment(include_centered=True)
        self.assertAlmostEqual(measured["range_m"], 1.05)
        self.assertAlmostEqual(measured["left_gap_m"], .36, places=2)
        self.assertAlmostEqual(measured["right_gap_m"], .35, places=2)

    def test_continuous_passage_sides_predict_an_off_center_approach(self):
        cam = camera()
        rays = (np.arange(cam.width) - (cam.width-1)/2) / (cam.width/2)
        with np.errstate(divide="ignore"):
            left = np.where(rays < 0, -.55 / rays, np.inf)
            right = np.where(rays + .27 > 0, .30 / (rays + .27), np.inf)
        def corridor(z, pitch=0):
            depth = np.broadcast_to(z/10, (cam.height,cam.width))
            return Geometry(observed(depth,pitch), cam, 0)
        through = np.minimum(np.minimum(left, right), 3.2)
        for sign, profile in ((-1, through), (1, through[::-1])):
            g = corridor(profile)
            self.assertIsNone(g.opening_alignment())
            cue = g.approach_cross_section()
            self.assertEqual(cue["action"], "check_approach")
            self.assertEqual(np.sign(cue["center_right_deg"]), sign)
            self.assertGreater(cue["range_m"], 2*cam.forward_step)
        for profile in (np.minimum(through,.60), np.minimum(left,3.2),
                        np.minimum(right,3.2), np.where(through>1.,np.nan,through)):
            self.assertIsNone(corridor(profile).approach_cross_section())
        self.assertIsNone(corridor(through, -30).approach_cross_section())

    def test_side_occlusion_requires_valid_depth_beyond_a_near_flank(self):
        depth = np.full((256, 256), 0.4, dtype=np.float32)
        depth[100:160, :82] = 0.04
        for frame, expected in ((depth, "left"), (depth[:, ::-1], "right"),
                                (np.minimum(depth, depth[:, ::-1]), "both")):
            self.assertEqual(Geometry(observed(frame), camera(), 0).occluded_side(), expected)
        depth[:, 82:] = 0  # an invalid neighbor cannot establish an opening
        self.assertIsNone(Geometry(observed(depth), camera(), 0).occluded_side())

    def test_low_view_must_see_past_unknown_side_at_step_endpoint(self):
        depth = np.full((256, 256), 0.4, dtype=np.float32)
        depth[140:180, 242:247] = 0.015  # right obstacle, ~3.4 cm from the body
        depth[144:152, 152:160] = 0
        g = Geometry(observed(depth), camera(), 0)
        risk = g.forward_body_risk()
        self.assertEqual(risk["next_step_prediction"], "tight_clearance")
        low = np.full_like(g.depth, 0.20)  # clears the near edge only
        self.assertEqual(g.unresolved_tight_side(risk, (-30, low)), "right_edge")
        low.fill(0.40)
        self.assertIsNone(g.unresolved_tight_side(risk, (-30, low)))

    def test_wider_side_gap_needs_review_when_base_and_same_side_are_unseen(self):
        depth = np.full((256, 256), 0.4, dtype=np.float32)
        depth[110:160, 224:230] = 0.0205  # right clearance just over 5 cm
        depth[160:168, 150:157] = 0
        g = Geometry(observed(depth), camera(), 0)
        risk = g.forward_body_risk()
        self.assertGreater(risk["affected_regions"][0]["swept_clearance_m"], 0.04)
        self.assertIsNone(g.unresolved_tight_side(risk, None))
        depth[-8:, 118:137] = 0.07  # a nearby surface continues below the level frame
        g = Geometry(observed(depth), camera(), 0)
        self.assertEqual(g.unresolved_tight_side(g.forward_body_risk(), None), "right_edge")
        low = np.full_like(g.depth, 2.0)
        self.assertIsNone(g.unresolved_tight_side(g.forward_body_risk(), (-30, low)))

    def test_passage_must_both_narrow_and_leave_the_body_off_center(self):
        cam = camera()
        ray_x = (np.arange(cam.width) - (cam.width - 1) / 2) / (cam.width / 2)
        # Each wall's lateral distance is its offset at the step endpoint
        # plus slope * (step - z). Intersect it with each camera ray.
        for widths, slopes, expected in (
                ((0.166, 0.159), (0.24, 0.56), "narrowing_passage"),
                ((0.159, 0.166), (0.56, 0.24), "narrowing_passage"),
                ((0.159, 0.159), (0.5, 0.5), "tight_clearance"),
                ((0.165, 0.125), (0, 0), "tight_clearance")):
            with self.subTest(widths=widths, slopes=slopes):
                depth = np.full((cam.height, cam.width), 0.4, dtype=np.float32)
                for sign, offset, slope in zip((-1, 1), widths, slopes):
                    denom = sign * ray_x + slope
                    z = np.divide(offset + slope * cam.forward_step, denom,
                                  out=np.full(cam.width, np.inf), where=denom > 0)
                    wall = np.abs(z - cam.forward_step) <= cam.robot_radius
                    depth[80:160, wall] = z[wall] / cam.max_depth
                g = Geometry(observed(depth), cam, 0)
                self.assertEqual(g.forward_body_risk()["next_step_prediction"], expected)
                self.assertIsNone(g.forward_body_risk(next_step_only=True))

    def test_thin_upright_returns_require_review_but_not_confirmed_contact(self):
        depth = np.full((256, 256), 0.4, dtype=np.float32)
        rows, cols = [35, 49, 63], [86, 85, 84]
        depth[rows, cols] = [0.0229, 0.0233, 0.0236]
        g = Geometry(observed(depth), camera(), 0)
        self.assertEqual(g.forward_body_risk()["unverified_side"], "left_edge")
        self.assertEqual(g.forward_body_risk()["next_step_prediction"], "sparse_overlap")
        self.assertIsNone(g.forward_body_risk(next_step_only=True))
        depth[63, 84] = 0.4
        self.assertIsNone(Geometry(observed(depth), camera(), 0).forward_body_risk())
        depth[63, 84] = 0.03  # a third return at a different range
        self.assertIsNone(Geometry(observed(depth), camera(), 0).forward_body_risk())

    def test_isolated_noise_and_invalid_depth_do_not_claim_obstruction(self):
        d = np.zeros((256, 256), dtype=np.float32)
        d[107:110, 162:164] = 0.04
        self.assertIsNone(
            Geometry(observed(d), camera(), margin=0).forward_body_risk())
        self.assertIsNone(
            Geometry(observed(np.zeros_like(d)), camera(),
                     margin=0).forward_body_risk())


if __name__ == "__main__":
    unittest.main()
