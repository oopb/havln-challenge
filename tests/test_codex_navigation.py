"""Offline contract tests for the independent Codex MCP navigation path.

No Habitat installation, cloud API, Codex login or Docker daemon required.
"""
import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import sys
import unittest
from zipfile import ZipFile
from unittest.mock import patch, MagicMock, Mock

import numpy as np

from havln_agent.codex_episode import CodexEpisode
from havln_agent.codex_stop_guard import stop_decision
from havln_agent.codex_mcp import MCPServer
from havln_agent.replay_server import ReplaySource, EpisodeReplay
from scripts.pack_agent_diagnostics import pack, select_frames
from scripts.run_codex_episode import (preflight, require_mcp_runtime,
                                       summarize_codex_events, run_codex_cli,
                                       require_fresh_container_output,
                                       collect_codex_audit, archive_codex_run)
from havln_agent.perception import Camera, Geometry, adapt_observation
from scripts.run_codex_episode import (build_command, load_episode_instruction, PROMPT, START_PROMPT)


def camera():
    return Camera(width=16, height=12, hfov=90, min_depth=0,
                  max_depth=10, normalized=False, camera_height=1.5,
                  robot_height=1.6, robot_radius=0.1,
                  forward_step=0.25, turn_angle=15)


class FakeHabitat:
    def __init__(self):
        self.current_episode = SimpleNamespace(
            episode_id="1",
            instruction=SimpleNamespace(instruction_text="Go down the stairs."))
        self.actions = []
        self.habitat_env = SimpleNamespace(sim=self)

    def get_observations_at(self, keep_agent_at_new_pose):
        return self.image()

    def image(self):
        return {
            "rgb": np.full((12, 16, 3), len(self.actions) % 255, dtype=np.uint8),
            "depth": np.ones((12, 16), dtype=np.float32),
            "instruction": {"text": "Go down the stairs."},
        }

    def reset(self):
        return self.image()

    def step(self, action):
        self.actions.append(action)
        return self.image(), 0.0, action == "STOP", {}


class CodexEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.env = FakeHabitat()
        self.controller = CodexEpisode(
            self.env, camera(), "1", "test", 4, self.tempdir.name)

    def test_observe_returns_real_png_without_repeated_instruction(self):
        with patch("havln_agent.codex_episode.read_current_observation",
                   side_effect=lambda env, cam, instruction:
                   adapt_observation(env.image(), cam)):
            info, encoded, depth = self.controller.observe()
        self.assertNotIn("instruction", info)
        self.assertEqual(self.controller.instruction, "Go down the stairs.")
        self.assertEqual(json.loads((self.controller.directory / "episode.json").read_text())["instruction"],
                         "Go down the stairs.")
        self.assertEqual(base64.b64decode(encoded)[:8],
                         bytes([137, 80, 78, 71, 13, 10, 26, 10]))
        self.assertEqual(self.env.actions, [])
        self.assertEqual(base64.b64decode(depth)[:8], b"\x89PNG\r\n\x1a\n")
        self.assertTrue(info["depth_sent"])
        self.assertEqual(info["depth_reason"], "default")
        self.assertNotIn("look_down_for_clearance", info)
        self.assertEqual(info["pitch_deg"], 0.0)
        self.assertTrue((self.controller.directory /
                         ("observations/" + info["observation_id"] + ".npz")).exists())

    def test_front_obstacle_reports_clearance_with_rgbd(self):
        base = self.env.image()
        base["depth"] = np.full((12, 16), 0.2, dtype=np.float32)
        with patch("havln_agent.codex_episode.read_current_observation",
                   return_value=adapt_observation(base, camera())):
            info, rgb, depth = self.controller.observe()
        self.assertTrue(info["depth_sent"])
        self.assertEqual(info["depth_reason"], "front_obstacle")
        self.assertTrue(info["look_down_for_clearance"])
        self.assertLess(info["front_obstacle_m"], camera().forward_step + camera().robot_radius)
        self.assertEqual(base64.b64decode(rgb)[:8], bytes([137, 80, 78, 71, 13, 10, 26, 10]))
        self.assertEqual(base64.b64decode(depth)[:8], bytes([137, 80, 78, 71, 13, 10, 26, 10]))
        self.assertEqual(self.env.actions, [])

        # Risk metadata keeps the same RGB-first, Depth-second image order.
        with patch("havln_agent.codex_episode.read_current_observation",
                   return_value=adapt_observation(base, camera())):
            result = MCPServer(self.controller)._dispatch("tools/call", {
                "name": "observe", "arguments": {}})
        self.assertEqual([part["type"] for part in result["content"]],
                         ["text", "image", "image"])
        metadata = json.loads(result["content"][0]["text"])
        self.assertTrue(metadata["depth_sent"])
        self.assertNotIn("look_down_for_clearance", metadata)
        self.assertNotEqual(result["content"][1]["data"], result["content"][2]["data"])

    def test_mcp_view_returns_last_captured_rgbd_and_checks_live_depth_before_forward(self):
        from PIL import Image
        from havln_agent.perception import depth_image_url

        self.controller.max_steps = 20
        server = MCPServer(self.controller)
        def call(name, actions):
            return server._dispatch("tools/call", {"name": name, "arguments": {"actions": actions}})["content"]
        count = self.controller.observation_count
        parts = call("observe", ["TURN_RIGHT", "LOOK_DOWN"])
        self.assertEqual([p["type"] for p in parts], ["text", "image", "image"])
        view = json.loads(parts[0]["text"])
        self.assertEqual(view["executed"], ["TURN_RIGHT", "LOOK_DOWN"])
        self.assertEqual(view["observation_id"], self.controller.current_id)
        self.assertEqual(self.controller.observation_count, count + 2)
        self.assertLess(view["pitch_deg"], 0)
        decoded = Image.open(io.BytesIO(base64.b64decode(parts[1]["data"])))
        np.testing.assert_array_equal(np.asarray(decoded), self.controller.current.rgb)
        self.assertEqual(parts[2]["data"], depth_image_url(self.controller.current, camera()).split(",", 1)[1])
        self.assertEqual(len(call("observe", ["LOOK_UP"])), 3)
        self.assertEqual(self.controller._last_observed_step, 3)
        close = self.env.image()
        close["depth"].fill(.2)
        with patch.object(self.env, "get_observations_at", return_value=close):
            refusal = call("step", ["MOVE_FORWARD"])
        self.assertEqual(len(refusal), 3)
        self.assertEqual(json.loads(refusal[0]["text"])["status"], "FORWARD_BLOCKED")
        self.assertEqual(json.loads(call("step", ["MOVE_FORWARD"])[0]["text"])["executed"], ["MOVE_FORWARD"])
        self.assertEqual(len(call("step", ["STOP"])), 3)
        records = [json.loads(line) for line in (self.controller.directory / "tools.jsonl").read_text().splitlines()]
        self.assertEqual([r["call"]["tool"] for r in records], ["observe", "observe", "step", "step", "step"])
        self.assertNotIn(parts[1]["data"], json.dumps(records))

    def test_step_returns_only_final_rgbd_and_attributes_the_next_evidence_to_it(self):
        from PIL import Image
        from havln_agent.perception import depth_image_url

        ep = self.controller
        ep.max_steps = 16
        server = MCPServer(ep)
        def call(actions, **args):
            return server._dispatch("tools/call", {"name": "step", "arguments": dict(args, actions=actions)})["content"]

        initial = ep.observation_count
        parts = call(["MOVE_FORWARD", "MOVE_FORWARD"])
        self.assertEqual(ep.observation_count, initial + 3)  # One live check and two action frames.
        self.assertEqual([part["type"] for part in parts], ["text", "image", "image"])
        receipt = json.loads(parts[0]["text"])
        self.assertEqual(receipt["executed"], self.env.actions)
        self.assertEqual(receipt["observation_id"], ep.current_id)
        rgb = Image.open(io.BytesIO(base64.b64decode(parts[1]["data"])))
        np.testing.assert_array_equal(np.asarray(rgb), ep.current.rgb)
        self.assertEqual(parts[2]["data"], depth_image_url(ep.current, ep.camera).split(",", 1)[1])
        stop = call(["STOP"], evidence="Across the threshold.")
        terminal = json.loads(stop[0]["text"])
        self.assertTrue(terminal["done"])
        self.assertEqual(terminal["evidence"]["observation_id"], receipt["observation_id"])
        self.assertEqual(terminal["observation_id"], ep.current_id)
        self.assertEqual(len(stop), 3)
        self.assertEqual(len(call(["STOP"])), 1)

    def test_zero_motion_depth_refusal_replay_links_only_the_returned_view(self):
        ep = self.controller
        args = {"actions": ["MOVE_FORWARD"]}
        close = self.env.image()
        close["depth"].fill(.2)
        with patch.object(self.env, "get_observations_at", return_value=close):
            reply = MCPServer(ep)._dispatch("tools/call", {"name": "step", "arguments": args})
        info = json.loads(reply["content"][0]["text"])
        self.assertEqual(info["executed"], [])
        self.assertEqual(info["status"], "FORWARD_BLOCKED")
        item = dict(type="mcp_tool_call", id="blocked", server="havln", tool="step", arguments=args)
        folder = ep.directory / "codex"
        folder.mkdir()
        (folder / "codex_events.jsonl").write_text("".join(
            json.dumps(dict(type=kind, item=item)) + "\n" for kind in ("item.started", "item.completed")))
        events = EpisodeReplay(ReplaySource(self.tempdir.name), "test-1").overview()["events"]
        start, end = [row for row in events if row["kind"] == "codex"]
        self.assertNotIn("returned_observation_id", start)
        self.assertEqual(end["returned_observation_id"], info["observation_id"])
        self.assertNotIn("after_id", end)
        self.assertIn(info["observation_id"], select_frames(ep.directory, 1000))

    def test_observe_omitted_and_empty_actions_refresh_in_place_and_log_exact_arguments(self):
        server = MCPServer(self.controller)
        for count, args in enumerate(({}, {"actions": []}), start=1):
            reply = server._dispatch("tools/call", {"name": "observe", "arguments": args})
            self.assertEqual([p["type"] for p in reply["content"]], ["text", "image", "image"])
            self.assertEqual(json.loads(reply["content"][0]["text"])["observation_id"], "obs_%06d" % count)
            log = (self.controller.directory / "tools.jsonl").read_text().splitlines()
            self.assertEqual(json.loads(log[-1])["call"]["args"], args)
        self.assertEqual(self.env.actions, [])

    def test_failed_turn_image_can_be_recovered_without_reexecuting_turn(self):
        server = MCPServer(self.controller)
        with patch.object(self.controller, "_observation_payload", side_effect=OSError("PNG unavailable")):
            reply = server._dispatch("tools/call", {"name": "observe", "arguments": {"actions": ["TURN_RIGHT"]}})
        self.assertFalse(reply["isError"])
        self.assertEqual(len(reply["content"]), 1)
        receipt = json.loads(reply["content"][0]["text"])
        self.assertIn("view_error", receipt)
        self.assertEqual(receipt["executed"], ["TURN_RIGHT"])
        self.assertEqual(self.controller.step(["MOVE_FORWARD"])["status"], "REOBSERVE_FORWARD")
        self.controller.observe()
        self.assertEqual(self.controller.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_confirmed_crossing_survives_landmarks_and_missing_map(self):
        ep = self.controller
        ep.spatial_mode = "active"
        server = MCPServer(ep)
        def call(name, **args):
            return server._dispatch("tools/call", dict(name=name, arguments=args))["content"]
        first = json.loads(call("observe")[0]["text"])["observation_id"]
        call("observe", evidence="On the landing, facing the stairs.", route_next="go down the stairs.")
        call("observe", evidence="Stairs still visible.", route_next="Go down the stairs")
        self.assertEqual(ep.last_crossing["observation_id"], first)
        detour = json.loads(call("observe", evidence="Chair beside another doorway.",
                                 route_next="Check the other opening.")[0]["text"])
        self.assertIn("route_update", detour["evidence"])
        self.assertNotIn("route_update", ep.route_evidence[-1])
        call("observe", evidence="Another chair visible.")
        ep.route_evidence.pop(0)  # older than the bounded text history
        result = call("query_navigation_history", evidence_text=first, include_evidence_rgb=True)
        info = json.loads(result[0]["text"])
        self.assertEqual(info["last_crossing"]["next_relation"], "Go down the stairs")
        self.assertEqual(info["last_crossing"]["observation_id"], first)
        self.assertEqual(info["historical_rgb_observation_id"], first)
        self.assertEqual(info["historical_view_location"], "UNKNOWN")
        self.assertEqual(len(result), 2)
        bad = json.loads(call("step", actions=["STOP"], route_next="turn right")[0]["text"])
        self.assertEqual(bad["status"], "TOOL_ERROR")
        self.assertFalse(ep.done)

    def test_long_route_excerpt_preserves_checkpoint_and_executes_valid_action(self):
        ep = self.controller
        ep.observe()
        ep.observe(evidence="On the landing.", route_next="go down the stairs")
        checkpoint = dict(ep.last_crossing)
        server = MCPServer(ep)
        for tool, action in (("observe", "TURN_LEFT"), ("step", "MOVE_FORWARD")):
            reply = server._dispatch("tools/call", dict(name=tool, arguments=dict(
                actions=[action], evidence="Stairs in view.", route_next="a" * 121)))
            info = json.loads(reply["content"][0]["text"])
            self.assertFalse(reply["isError"], info)
            self.assertEqual(info["executed"], [action])
            self.assertIn("visual_note_only", info["evidence"]["route_update"])
            self.assertEqual(ep.last_crossing, checkpoint)
            self.assertEqual(len(reply["content"]), 3)

    def test_terrain_report_has_one_stance_and_expires_on_base_action(self):
        ep = self.controller
        ep.max_steps = 20
        ep.mapper = SimpleNamespace(record={}, stamp=0, update=lambda *_: None,
                                    query=lambda *_, **kw: {}, summary=lambda: None)
        query = lambda: ep.map_query("query_local_map", {"candidates": True})[0]
        ep.observe(actions=["LOOK_DOWN"])
        first = query()
        self.assertEqual(first["tread_evidence"], "UNKNOWN")
        self.assertIn("floor_unobserved_at_m", first["first_step_ahead"])
        ep.observe(actions=["LOOK_UP"])
        self.assertEqual(query()["terrain_unchanged_since"], first["observation_id"])
        detailed = query()
        self.assertEqual(detailed["low_observation_id"], first["observation_id"])
        self.assertEqual(detailed["first_step_ahead"], first["first_step_ahead"])
        ep.observe(actions=["TURN_RIGHT"])
        self.assertNotIn("terrain_unchanged_since", query())
        self.assertNotIn("tread_evidence", query())
        ep.observe(actions=["LOOK_DOWN"])
        self.assertIn("tread_evidence", query())

    def test_crossing_history_keeps_approach_when_a_new_stop_clause_is_recorded(self):
        ep = self.controller
        ep.instruction = "Pass the door. Turn left at the clock. Pass the door. Stop beside the sofa."
        ep.observe()
        first = ep._last_observed_id
        ep.observe(evidence="Inside first door.", route_next="turn left at the clock")
        ep.observe(evidence="Another door visible.", route_next="Pass the door")
        self.assertEqual(ep.last_crossing["observation_id"], first)
        ep.observe(evidence="Through the left arch by the clock.", route_next="Stop beside the sofa.")
        ep.route_evidence.clear()  # exercise recall after bounded history eviction
        ep._recheck_heading = ep._heading_deg
        auto = ep._route_context()["last_crossing"]
        self.assertEqual(auto["next_relation"], "Stop beside the sofa")
        self.assertNotIn("prior_relation", auto)
        query = lambda: ep.map_query("query_navigation_history", {})[0]["last_crossing"]
        self.assertEqual(query()["prior_relation"], "Turn left at the clock")
        repeated = query()
        self.assertEqual(repeated["prior_crossing_id"], first)
        self.assertEqual(repeated["next_relation"], auto["next_relation"])
        self.assertNotIn("prior_relation", repeated)
        history, rgb = ep.map_query("query_navigation_history", dict(evidence_text=first, include_evidence_rgb=True))
        self.assertTrue(rgb)
        self.assertEqual(history["historical_rgb_observation_id"], first)
        crossing = history["last_crossing"]
        self.assertEqual(crossing["prior_crossing_id"], first)
        self.assertEqual(crossing["prior_relation"], "Turn left at the clock")
        self.assertEqual(crossing["next_relation"], "Stop beside the sofa")
        ep.observe(evidence="Leaving the sofa.", route_next="Turn left at the clock")
        self.assertEqual(query()["prior_relation"], "Stop beside the sofa")

    def test_visible_tread_and_first_step_are_measured_in_same_bearing(self):
        from havln_agent.terrain import stair_approaches
        x, z = np.meshgrid(np.arange(-.9, .9, .006), np.arange(0., 1.3, .006))
        yaw = np.radians(30)
        along, across = z*np.cos(yaw) + x*np.sin(yaw), x*np.cos(yaw) - z*np.sin(yaw)
        strip = abs(across) <= .13
        height = np.where(along < .6, 0., -.14)
        floor = strip & (along < .6)
        tread = strip & (along >= .6)
        g = SimpleNamespace(camera=camera(), margin=0., x=x, z=z, height=height,
                            valid=strip, obstacles=np.zeros_like(strip))
        def report(near):
            g.support_planes = [dict(height_m=h, mask=m, flat_pixels=m)
                                for h, m in ((0., near), (-.14, tread))]
            return stair_approaches(g)
        def right(data):
            return next(t for t in data["tread_evidence"] if t["bearing_right_deg"] == 30)
        visible = report(floor)
        self.assertEqual(right(visible)["first_step"], {"floor_delta_m": 0.})
        hidden = report(floor & (along > .24))
        self.assertIn("floor_unobserved_at_m", right(hidden)["first_step"])
        self.assertLess(right(hidden)["height_change_m"], 0.)
        self.assertGreaterEqual(hidden["measured_level_floor_patch"]["range_m"][0], .2)
        # A vertical obstacle on the approach rules out this floor patch as a staging area.
        g.obstacles = floor
        self.assertNotIn("measured_level_floor_patch", report(floor))

    def test_route_evidence_is_tied_to_seen_view_and_saved_across_actions(self):
        ep = self.controller
        ep.max_steps = 20
        server = MCPServer(ep)
        def call(name, **args):
            reply = server._dispatch("tools/call", {"name": name, "arguments": args})
            return json.loads(reply["content"][0]["text"])
        self.assertEqual(call("observe", evidence="bed visible")["status"], "TOOL_ERROR")
        first = call("observe")
        turn = call("observe", actions=["TURN_RIGHT"], evidence="Passed the island on the left.")
        self.assertEqual(turn["evidence"]["observation_id"], first["observation_id"])
        self.assertNotEqual(turn["evidence"]["observation_id"], turn["observation_id"])
        self.assertEqual(call("step", actions=["MOVE_FORWARD"], evidence=" ")["executed"], [])
        note = call("step", actions=["MOVE_FORWARD"], evidence="Doorway on the right.")["evidence"]
        self.assertEqual(note["observation_id"], turn["observation_id"])
        ep.spatial_mode = "active"
        ep.mapper = SimpleNamespace(stamp=0, query=lambda name, **kwargs: {"quality": "LOST"})
        self.assertEqual(call("query_navigation_history")["recent_evidence"], [turn["evidence"], note])
        recalled = server._dispatch("tools/call", {"name":"query_navigation_history",
                    "arguments":{"evidence_text":"island","include_evidence_rgb":True}})["content"]
        payload = json.loads(recalled[0]["text"])
        self.assertEqual(payload["unplaced_evidence"], [turn["evidence"]])
        self.assertEqual(payload["historical_rgb_observation_id"], first["observation_id"])
        from PIL import Image
        past = np.asarray(Image.open(io.BytesIO(base64.b64decode(recalled[1]["data"]))))
        self.assertFalse(np.array_equal(past, ep.current.rgb))
        ep.spatial_mode, ep.mapper = "off", None
        final_view = call("observe")
        stop = call("step", actions=["STOP"], evidence="Inside the doorway beside the bed.")
        self.assertTrue(stop["done"])
        self.assertEqual(stop["evidence"]["observation_id"], final_view["observation_id"])
        log = [json.loads(line) for line in (ep.directory / "tools.jsonl").read_text().splitlines()]
        self.assertIn(note, [r["result"].get("evidence") for r in log])

    def test_map_evidence_uses_pictured_depth_and_replay_time(self):
        from havln_agent.rgbd_map.odometry import DepthFrame
        from havln_agent.rgbd_map.display import encode
        ep = self.controller
        ep.spatial_mode = "active"
        labels = np.zeros((40,40),"uint8")
        mapper = SimpleNamespace(stamp=0,summary=lambda:None,query=lambda name,**kw:{},
                                 quality="RELIABLE",raster=labels)
        def update(rgb,depth,index,stamp):
            pose = np.eye(4)
            pose[0,3] = index*.1
            mapper.frame = DepthFrame(depth,camera(),.2,5.)
            mapper.record = dict(observation_id="obs_%06d"%index,quality="RELIABLE",
                body=[index*.1,0,0],world_from_camera=pose.tolist(),grid_cells=40,
                cell_m=.1,origin_cell=[-20,-20],raster=encode(labels),checkpoint=True,
                base_elevation_m=-.25*index)
            return mapper.record
        ep.mapper = mapper
        mapper.update = update
        server = MCPServer(ep)
        def call(name,**args):
            return server._dispatch("tools/call",dict(name=name,arguments=args))["content"]
        def info(name,**args):
            return json.loads(call(name,**args)[0]["text"])
        first = info("observe")["observation_id"]
        self.assertEqual(info("step",actions=["STOP"],evidence_point=[.5,.5])["status"],"TOOL_ERROR")
        second = info("observe",evidence="Red cabinet",evidence_point=[.5,.5])["observation_id"]
        marker = info("query_navigation_history",evidence_text="cabinet")["map_evidence"][0]
        self.assertEqual((marker["kind"],marker["observation_id"]),("observed_surface",first))
        self.assertAlmostEqual(info("query_local_map", surface_point=[.5,.5])["camera_to_surface_m"], 1., places=1)
        self.assertEqual(info("query_local_map", surface_point=[-1,0])["status"], "TOOL_ERROR")
        np.testing.assert_allclose(marker["xz_m"],[.1625,1.],atol=.001)
        self.assertAlmostEqual(marker["planar_distance_m"], 1., places=2)
        self.assertAlmostEqual(marker["rise_since_view_m"], -.25)
        self.assertLess(marker["bearing_right_deg"], 0.)
        recall = call("query_navigation_history", evidence_text="CABINET", include_evidence_rgb=True)
        self.assertEqual(json.loads(recall[0]["text"])["historical_rgb_observation_id"], first)
        from PIL import Image
        with np.load(ep.directory / "observations" / (first + ".npz")) as saved:
            np.testing.assert_array_equal(Image.open(io.BytesIO(base64.b64decode(recall[1]["data"]))), saved["rgb"])
        self.assertEqual(ep._last_observed_id, second)
        self.assertEqual(len(call("query_navigation_history", evidence_text="cabinet")), 1)
        miss = call("query_navigation_history", evidence_text="absent", include_evidence_rgb=True)
        self.assertEqual(len(miss), 1)
        self.assertEqual(json.loads(miss[0]["text"])["recent_evidence"][-1]["observation_id"], first)
        self.assertEqual(info("query_navigation_history", include_evidence_rgb=True)["status"], "TOOL_ERROR")
        # Missing depth cannot place a landmark at the centre of a doorway.
        mapper.frame.depth[6,8] = 0.
        third = info("observe",evidence="Door beyond cabinet",evidence_point=[.5,.5])["observation_id"]
        self.assertEqual(info("query_navigation_history", evidence_text="cabinet",
                              include_evidence_rgb=True)["historical_rgb_observation_id"], second)
        self.assertEqual(info("query_navigation_history", evidence_text=first,
                              include_evidence_rgb=True)["historical_rgb_observation_id"], first)
        parts = call("get_bev_image")
        marks = json.loads(parts[0]["text"])["markers"]
        self.assertEqual(parts[1]["mimeType"],"image/png")
        self.assertEqual(marks[-1]["kind"],"viewpoint")
        self.assertEqual(marks[-1]["xz_m"],[.2,0])
        history = EpisodeReplay(ReplaySource(self.tempdir.name),"test-1")
        for key,count in ((first,0),(second,1),(third,2)):
            self.assertEqual(len(history._map_markers(history.spatial[key])),count)
        self.assertEqual(history.frame(third,"bev")[:4],b"\x89PNG")

    def test_advisory_hands_back_rgbd_before_next_queued_forward(self):
        for hazard_at in (0,1):
            env = FakeHabitat()
            ep = CodexEpisode(env,camera(),"1","test",20,Path(self.tempdir.name)/str(hazard_at))
            ep.spatial_mode = "active"
            mapper = SimpleNamespace(summary=lambda:None,margin=.02)
            def update(rgb,depth,index,stamp):
                mapper.record = dict(observation_id="obs_%06d"%index,quality="RELIABLE",
                    body=[0.,.25*len(env.actions),0.],moved_m=.25,registration={"reference":index-1},
                    front=dict(step_state="OBSERVED_FREE",sweep_contact_m=.279,
                               margin_contact=(dict(sweep_contact_m=.20,closing=True,sweep_region="left")
                                               if len(env.actions)==hazard_at else None)))
                return mapper.record
            mapper.update = update
            ep.mapper = mapper
            ep.observe()
            result,rgb,depth = ep.step(["MOVE_FORWARD"]*3,return_view=True)
            self.assertEqual(result["executed"],["MOVE_FORWARD"])
            self.assertEqual(result["status"],"REOBSERVE_FORWARD")
            self.assertEqual(result["forward_batch_risk"]["reason"],"safety_margin")
            self.assertTrue(rgb and depth)
            self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"],["MOVE_FORWARD"])

    def test_unverified_rgbd_displacement_does_not_chain_forwards(self):
        ep = self.controller
        ep.spatial_mode = "active"
        ep.max_steps = 20
        result = ep.step(["MOVE_FORWARD", "MOVE_FORWARD", "STOP"])
        self.assertEqual(result["status"], "MOTION_UNVERIFIED")
        self.assertEqual(result["executed"], ["MOVE_FORWARD"])
        self.assertEqual(result["skipped_count"], 2)
        self.assertNotIn("contact_risk", result)
        single = ep.step(["MOVE_FORWARD"])
        self.assertEqual(single["status"], "RUNNING")
        self.assertIn("could not verify displacement", single["motion_feedback"])
        self.assertNotIn("contact_risk", single)
        # A separate single-step decision still goes through live depth checks.
        self.assertEqual(ep.step(["MOVE_FORWARD", "STOP"])["executed"], ["MOVE_FORWARD", "STOP"])

    def test_first_observe_at_changed_heading_includes_depth(self):
        server = MCPServer(self.controller)
        args = {"include_depth": False, "actions": ["TURN_RIGHT"]}
        result = server._dispatch("tools/call", {"name": "observe", "arguments": args})
        self.assertEqual([p["type"] for p in result["content"]], ["text", "image", "image"])
        self.assertEqual(json.loads(result["content"][0]["text"])["depth_reason"],
                         "view_changed")
        receipt = json.loads((self.controller.directory / "tools.jsonl")
                             .read_text().splitlines()[-1])
        self.assertEqual(receipt["call"]["args"], args)

        repeated = server._dispatch("tools/call", {"name": "observe"})
        self.assertEqual([p["type"] for p in repeated["content"]], ["text", "image", "image"])
        self.assertEqual(json.loads(repeated["content"][0]["text"])["depth_reason"], "default")
        legacy = server._dispatch("tools/call", {"name": "observe", "arguments": {"include_depth": False}})
        self.assertEqual([p["type"] for p in legacy["content"]], ["text", "image"])
        self.assertEqual(self.env.actions, ["TURN_RIGHT"])

    def test_observe_rejects_invalid_depth_argument(self):
        server = MCPServer(self.controller)
        for arguments in ({"include_depth": None}, {"include_depth": "true"},
                          {"include_depth": 1}, {"depth": True}, []):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                server._dispatch("tools/call", {"name": "observe", "arguments": arguments})
        self.assertEqual(self.controller.tool_count, 0)

    def test_imminent_side_obstacle_sends_depth_and_blocks_forward(self):
        # The legacy center-only corridor misses a close RIGHT side obstacle.
        # A coherent public-Depth patch at right x=0.053..0.088 m is within
        # the robot body width, but outside the center +/-0.025 m corridor.
        from havln_agent.perception import Geometry
        raw = self.env.image()
        raw["depth"] = np.full((12, 16), 4.0, dtype=np.float32)
        raw["depth"][3:9, 9:11] = 0.28
        observation = adapt_observation(raw, camera())
        self.assertFalse(Geometry(observation, camera(), margin=0.0)
                         .central_forward_obstruction()["confirmed"])
        with patch("havln_agent.codex_episode.read_current_observation",
                   return_value=observation):
            result = MCPServer(self.controller)._dispatch(
                "tools/call", {"name": "observe", "arguments": {}})
        self.assertEqual([p["type"] for p in result["content"]],
                         ["text", "image", "image"])
        info = json.loads(result["content"][0]["text"])
        self.assertTrue(info["depth_sent"])
        self.assertEqual(info["depth_reason"], "near_body_risk")
        self.assertTrue(info["forward_blocked_by_depth"])
        self.assertNotIn("front_obstacle_m", info)
        self.assertEqual(info["near_body_risk"]["identity"],
                         "unverified_obstacle")
        regions = [r["region"] for r in
                   info["near_body_risk"]["affected_regions"]]
        self.assertIn("right_edge", regions)
        with patch("havln_agent.codex_episode.read_current_observation",
                   return_value=observation):
            blocked = self.controller.step(["MOVE_FORWARD", "MOVE_FORWARD"])
        self.assertEqual(blocked["status"], "FORWARD_BLOCKED")
        self.assertEqual(blocked["executed"], [])
        self.assertEqual(blocked["skipped_count"], 2)
        self.assertEqual(blocked["remaining_actions"], 4)
        self.assertEqual(blocked["near_body_risk"]["affected_regions"][0]["region"],
                         "right_edge")
        self.assertEqual(self.env.actions, [])
        self.assertFalse((self.controller.directory / "steps.jsonl").exists())
        # The normal sensor no longer shows the side obstacle.
        moved = self.controller.step(["MOVE_FORWARD", "MOVE_FORWARD"])
        self.assertEqual(moved["status"], "RUNNING")
        self.assertEqual(moved["executed"],
                         ["MOVE_FORWARD", "MOVE_FORWARD"])
        self.assertEqual(self.env.actions, moved["executed"])
        self.assertNotIn("near_body_risk", moved)

    def test_partial_batch_rechecks_depth_from_previous_forward(self):
        clear_image = self.env.image

        def image():
            raw = clear_image()
            if self.env.actions:
                raw["depth"][3:9, 7:9] = 0.36  # just beyond the nominal end cap
            return raw

        with patch.object(self.env, "image", side_effect=image):
            reply = self.controller.step(["MOVE_FORWARD"] * 3)
        self.assertEqual(reply["status"], "CHECK_LOW_CLEARANCE")
        self.assertEqual(reply["near_body_risk"]["next_step_prediction"], "margin_only")
        self.assertEqual(reply["executed"], ["MOVE_FORWARD"])
        self.assertEqual(reply["skipped_count"], 2)
        self.assertEqual(reply["remaining_actions"], 3)
        self.assertEqual(self.env.actions, ["MOVE_FORWARD"])
        row = json.loads((self.controller.directory / "steps.jsonl").read_text())
        self.assertEqual(Path(row["post_file"]).stem, reply["last_observation_id"])

    def test_margin_requires_valid_low_view_then_one_level_step(self):
        agent = CodexEpisode(self.env, camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "margin")
        margin = self.env.image()
        margin["depth"][3:9, 7:9] = 0.36
        invalid = self.env.image()
        invalid["depth"].fill(0)
        for low, allowed in ((invalid, False), (self.env.image(), True)):
            agent.observe(actions=["LOOK_DOWN"])
            with patch.object(self.env, "get_observations_at", return_value=low):
                agent.observe()
            agent.observe(actions=["LOOK_UP"])
            with patch.object(self.env, "get_observations_at", return_value=margin):
                info, _, _ = agent.observe()
                self.assertNotIn("forward_blocked_by_depth", info)
                moved = agent.step(["MOVE_FORWARD"] * 2)
            self.assertEqual(moved["executed"], ["MOVE_FORWARD"] if allowed else [])
            self.assertEqual(moved["status"], "REOBSERVE_FORWARD" if allowed else "CHECK_LOW_CLEARANCE")
        with patch.object(self.env, "get_observations_at", return_value=margin):
            self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "CHECK_LOW_CLEARANCE")

    def test_low_obstacle_stays_blocked_at_level_until_turn(self):
        agent = CodexEpisode(self.env, camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "hidden")
        low = self.env.image()
        low["depth"][-3:, :] = 0.2
        agent.observe(actions=["LOOK_DOWN"])
        with patch.object(self.env, "get_observations_at", return_value=low):
            agent.observe()
        agent.observe(actions=["LOOK_UP"])
        info, _, _ = agent.observe()
        self.assertEqual(info["near_body_risk"]["source"], "same_stance_low_depth")
        self.assertTrue(info["forward_blocked_by_depth"])
        self.assertEqual(agent.step(["MOVE_FORWARD"])["executed"], [])
        agent.observe(actions=["TURN_RIGHT", "TURN_LEFT"])
        info, _, _ = agent.observe()
        self.assertNotIn("near_body_risk", info)
        self.assertEqual(agent.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_same_front_margin_in_both_views_requires_realignment(self):
        from havln_agent.perception import Geometry

        agent = CodexEpisode(self.env, camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "front_margin")
        def wall_at_pitch(pitch):
            raw = self.env.image()
            obs = adapt_observation(raw, camera())
            obs.pitch_deg = pitch
            g = Geometry(obs, camera(), margin=0)
            raw["depth"] = (0.36 / g.ray_forward).astype(np.float32)
            return raw

        agent.observe(actions=["LOOK_DOWN"])
        with patch.object(self.env, "get_observations_at", return_value=wall_at_pitch(agent.pitch_deg)):
            agent.observe()
        agent.observe(actions=["LOOK_UP"])
        with patch.object(self.env, "get_observations_at", return_value=wall_at_pitch(0)):
            info, _, _ = agent.observe()
            self.assertEqual(info["near_body_risk"]["next_step_prediction"], "approach_confirmed")
            self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "REALIGN_FOR_CLEARANCE")
        # Once the central obstacle clears, the low view's side gaps become
        # the governing evidence. Show them before accepting the next step.
        self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "REOBSERVE_FORWARD")
        self.assertEqual(agent.observe()[0]["near_body_risk"]["source"], "same_stance_low_depth")
        self.assertEqual(agent.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_lower_edge_cue_pauses_a_batch_without_reporting_contact(self):
        image = self.env.image()
        image["depth"][-2:, 7:9] = 0.7
        with patch.object(self.env, "get_observations_at", return_value=image):
            first = self.controller.step(["MOVE_FORWARD"])
            self.assertEqual(first["executed"], [])
            info, _, depth = self.controller.observe()
            self.assertIsNotNone(depth)
            self.assertEqual(info["depth_reason"], "near_floor_hidden")
            self.assertTrue(info["look_down_for_clearance"])
            self.assertTrue(info["forward_clearance_unknown"])
            self.assertNotIn("forward_blocked_by_depth", info)
            self.assertEqual(self.controller.step(["MOVE_FORWARD"] * 2)["executed"], ["MOVE_FORWARD"])

    def test_further_side_risk_allows_first_step_then_asks_to_observe(self):
        clear_image = self.env.image

        def image():
            raw = clear_image()
            raw["depth"][3:9, 8:10] = 0.44
            return raw

        with patch.object(self.env, "image", side_effect=image):
            reply = self.controller.step(["MOVE_FORWARD"] * 3)
        self.assertEqual(reply["status"], "REOBSERVE_FORWARD")
        self.assertEqual(reply["executed"], ["MOVE_FORWARD"])
        self.assertEqual(reply["skipped_count"], 2)
        self.assertIn("near_body_risk", reply)

    def test_tight_clearance_requires_observation_then_allows_one_step(self):
        clear_image = self.env.image

        def image():
            raw = clear_image()
            if not self.env.actions:
                raw["depth"][3:9, 9:11] = 0.37
            return raw

        with patch.object(self.env, "image", side_effect=image):
            first = self.controller.step(["MOVE_FORWARD"])
            self.assertEqual(first["status"], "REOBSERVE_FORWARD")
            self.assertEqual(first["executed"], [])
            info, _, depth = self.controller.observe()
            self.assertIsNotNone(depth)
            self.assertEqual(info["near_body_risk"]["next_step_prediction"], "tight_clearance")
            self.assertNotIn("forward_blocked_by_depth", info)
            reviewed = self.controller.step(["MOVE_FORWARD"] * 3)
            self.assertEqual(reviewed["executed"], ["MOVE_FORWARD"])
            self.assertEqual(reviewed["status"], "REOBSERVE_FORWARD")
            self.controller.observe()
            self.assertEqual(self.controller.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_tight_gap_with_missing_side_requires_targeted_low_view(self):
        agent = CodexEpisode(self.env, camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "missing-side")
        level = self.env.image()
        level["depth"][5:11, 11:13] = 0.25
        level["depth"][6:9, 9:11] = 0
        with patch.object(self.env, "get_observations_at", return_value=level):
            info, _, _ = agent.observe()
            self.assertEqual(info["near_body_risk"]["unverified_side"], "right_edge")
            self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "UNVERIFIED_CLEARANCE")
        agent.observe(actions=["LOOK_DOWN"])
        agent.observe()
        agent.observe(actions=["LOOK_UP"])
        with patch.object(self.env, "get_observations_at", return_value=level):
            info, _, _ = agent.observe()
            self.assertNotIn("unverified_side", info["near_body_risk"])
            self.assertEqual(agent.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
            agent.observe()
            self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "UNVERIFIED_CLEARANCE")

    def test_narrowing_passage_holds_the_batch_until_heading_is_clear(self):
        risk = {"next_step_prediction": "narrowing_passage", "affected_regions": [
            {"region": "left_edge", "swept_clearance_m": 0.066},
            {"region": "right_edge", "swept_clearance_m": 0.032}]}
        with patch("havln_agent.codex_episode.Geometry.forward_body_risk", return_value=risk):
            self.assertTrue(self.controller.observe()[0]["forward_blocked_by_depth"])
            result = self.controller.step(["MOVE_FORWARD"] * 2)
            self.assertEqual(result["status"], "REALIGN_FOR_CLEARANCE")
            self.assertEqual(result["executed"], [])
        self.controller.observe(actions=["TURN_LEFT"])
        self.controller.observe()
        self.assertEqual(self.controller.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_new_or_narrowing_side_gap_requires_its_own_observation(self):
        frame = self.env.image()
        frame["depth"][3:9, 9:11] = 0.37
        with patch.object(self.env, "get_observations_at", return_value=frame):
            self.controller.observe()
            frame["depth"] = np.fliplr(frame["depth"])
            reply = self.controller.step(["MOVE_FORWARD"])
            self.assertEqual(reply["status"], "REOBSERVE_FORWARD")
            self.assertEqual(reply["executed"], [])
            self.controller.observe()
            frame["depth"][3:9, 5:7] = 0.34
            self.assertEqual(self.controller.step(["MOVE_FORWARD"])["status"], "REOBSERVE_FORWARD")
            self.controller.observe()
            self.assertEqual(self.controller.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_occluded_corner_needs_side_evidence_and_forgets_it_after_motion(self):
        agent = CodexEpisode(self.env, camera(), "1", "test", 32, Path(self.tempdir.name) / "corner")
        patch_info = {"region": "left_edge", "swept_clearance_m": 0.03, "nearest_forward_m": 0.17}
        risk = {"next_step_prediction": "tight_clearance", "affected_regions": [patch_info]}
        forward = ["MOVE_FORWARD"]
        with patch("havln_agent.codex_episode.Geometry.occluded_side", return_value="left"), \
             patch("havln_agent.codex_episode.Geometry.forward_body_risk", return_value=risk):
            for _ in range(2):
                self.assertEqual(agent.observe()[0]["near_body_risk"]["unverified_side"], "left_edge")
                self.assertEqual(agent.step(forward)["status"], "UNVERIFIED_CLEARANCE")
            agent.observe(actions=["LOOK_DOWN"])
            agent.observe()
            self.assertEqual(agent.step(forward)["status"], "RESTORE_LEVEL")
            agent.observe(actions=["LOOK_UP"])
            agent.observe()
            patch_info["nearest_forward_m"] = 0.31
            self.assertEqual(agent.step(forward)["status"], "REALIGN_FOR_CLEARANCE")
            patch_info["nearest_forward_m"] = 0.17
            agent.observe()
            self.assertEqual(agent.step(forward)["executed"], forward)
            self.assertEqual(agent.observe()[0]["near_body_risk"]["unverified_side"], "left_edge")
        info, _, depth = agent.observe()
        self.assertEqual(info["recent_tight_edge"], "left")
        self.assertIsNotNone(depth)
        repeated, _, depth = agent.observe()
        self.assertEqual(repeated["depth_reason"], "default")
        self.assertIsNotNone(depth)
        self.assertEqual(agent.step(forward * 2)["executed"], forward)
        self.assertNotIn("recent_tight_edge", agent.observe()[0])

    def test_person_box_uses_reviewed_and_refreshed_depth_and_expires_after_step(self):
        agent = CodexEpisode(self.env, camera(), "1", "test", 32, Path(self.tempdir.name) / "person")
        server = MCPServer(agent)
        args = {"actions": ["MOVE_FORWARD"] * 2, "person_box": [0, 0.3, 0.28, 0.8]}
        def attempt():
            reply = server._dispatch("tools/call", {"name": "step", "arguments": args})
            return json.loads(reply["content"][0]["text"])
        self.assertEqual(attempt()["status"], "REOBSERVE_FORWARD")
        near = self.env.image()
        near["depth"][4:9, :4] = 0.28
        missing = self.env.image()
        missing["depth"][:, :5] = 0
        for at_observe, at_step in ((near, self.env.image()), (self.env.image(), near), (near, near), (missing, missing)):
            with patch.object(self.env, "get_observations_at", return_value=at_observe):
                agent.observe()
            with patch.object(self.env, "get_observations_at", return_value=at_step):
                reply = attempt()
                self.assertEqual(reply["status"], "RECHECK_PERSON")
                self.assertEqual(reply["executed"], [])
                self.assertTrue(reply["depth_sent"])
                reason = reply["person_risk"]["reason"]
                self.assertEqual(reply["observation_id"], reply["person_risk"]["observation_id"])
                if at_step is not at_observe:
                    self.assertEqual(reason, "reidentify_in_current_view")
                    self.assertNotEqual(reply["observation_id"], reply["person_risk"]["previous_box_observation_id"])
                    if at_step is near:
                        self.assertEqual(reply["person_risk"]["changed_region"]["region"], "left")
                else:
                    self.assertEqual(reason, "missing_depth" if at_observe is missing else "passing_margin")
                    self.assertEqual(reply["person_risk"]["region"], "left")
                    self.assertEqual(reply["person_risk"]["same_stance_comparison"], "unchanged")
                self.assertEqual(agent._last_observed_id, reply["observation_id"])
                self.assertFalse(agent._view_needs_observe)
        agent.observe()
        self.assertEqual(attempt()["executed"], ["MOVE_FORWARD"])
        self.assertEqual(json.loads((agent.directory / "tools.jsonl").read_text().splitlines()[-1])["call"]["args"], args)
        # A new person box can refer directly to the RGB returned by the previous step.
        self.assertEqual(attempt()["executed"], ["MOVE_FORWARD"])
        agent.observe()
        self.assertEqual(agent.step(["MOVE_FORWARD"] * 2)["executed"], ["MOVE_FORWARD"] * 2)
        args["person_box"] = [0.8, 0, 0.2, 1]
        self.assertEqual(attempt()["status"], "TOOL_ERROR")

    def test_early_passage_cue_preserves_single_step_and_reviews_a_long_batch(self):
        ep = self.controller
        ep.max_steps = 12
        approach = dict(action="check_approach",range_m=.75,left_gap_m=.35,right_gap_m=-.02,center_right_deg=-15)
        with patch.object(Geometry,"approach_cross_section",return_value=approach):
            self.assertEqual(ep.observe()[0]["opening_alignment"],approach)
            reply, rgb, depth = ep.step(["MOVE_FORWARD"]*5, return_view=True)
            self.assertTrue(rgb and depth)
            self.assertEqual(reply["executed"],["MOVE_FORWARD"])
            self.assertEqual(reply["status"],"REOBSERVE_FORWARD")
            self.assertEqual(reply["opening_alignment"],approach)
            self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"],["MOVE_FORWARD"])

    def test_unclassified_body_risk_takes_precedence_over_approach_hint(self):
        with patch.object(self.controller, "_forward_risk", return_value={"source":"current_public_depth"}):
            with patch.object(Geometry, "approach_cross_section") as approach:
                info = self.controller.observe()[0]
        self.assertIn("near_body_risk",info)
        self.assertNotIn("opening_alignment",info)
        approach.assert_not_called()

    def test_aligned_opening_releases_pre_entry_hold(self):
        agent = self.controller
        alignment = dict(action="realign", left_gap_m=0.03, right_gap_m=0.31,
                         range_m=0.9, normal_right_deg=30)
        with patch("havln_agent.codex_episode.Geometry.opening_alignment", return_value=alignment):
            self.assertEqual(agent.observe()[0]["opening_alignment"], alignment)
            self.assertEqual(agent.step(["MOVE_FORWARD"] * 2)["status"], "ALIGN_BEFORE_ENTRY")
            self.assertEqual(self.env.actions, [])
        agent.observe(actions=["TURN_RIGHT"])
        self.assertIn("MOVE_FORWARD", agent.step(["MOVE_FORWARD"])["executed"])

    def test_unboxed_surface_entering_sweep_interrupts_before_motion_until_clear(self):
        ep = self.controller
        ep.observe()
        new = self.env.image()
        new["depth"][4:9, 8:11] = .20
        with patch.object(self.env, "get_observations_at", return_value=new):
            for _ in range(2):
                reply, rgb, depth = ep.step(["MOVE_FORWARD"] * 2, return_view=True)
                self.assertEqual(reply["status"], "FORWARD_BLOCKED")
                self.assertEqual(reply["near_body_risk"]["source"], "same_stance_depth_change")
                self.assertTrue(rgb and depth)
                self.assertEqual(self.env.actions, [])
                pictured = ep.observe()[0]
                self.assertEqual(pictured["near_body_risk"]["source"], "same_stance_depth_change")
                self.assertTrue(pictured["forward_blocked_by_depth"])
        self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_intrusion_requires_measured_background_and_supported_body_overlap(self):
        old = self.env.image()["depth"]
        for case in ("invalid", "outside", "noise", "receding", "unchanged"):
            with self.subTest(case=case):
                raw = self.env.image()
                before = old.copy()
                raw["depth"][4:9, 8:11] = .20
                if case == "invalid":
                    before[:] = 0
                elif case == "outside":
                    raw["depth"][:] = 1
                    raw["depth"][4:9, :3] = .28
                elif case == "noise":
                    raw["depth"][:] = 1
                    raw["depth"][::2, 8:11] = .20
                else:
                    before[:] = raw["depth"] * (.8 if case == "receding" else 1)
                g = Geometry(adapt_observation(raw, camera()), camera(), 0)
                self.assertIsNone(g.new_sweep_intrusion(before))

    def test_historical_flank_and_positive_depth_gap_leave_single_step_advisory(self):
        ep = self.controller
        ep.spatial_mode = "active"
        front = dict(step_state="BLOCKED", obstacle_source="history", first_contact_kind="occupancy",
                     sweep_region="left", sweep_contact_m=0., history_ahead=None)
        ep.mapper = SimpleNamespace(record=dict(observation_id=ep.current_id, quality="RELIABLE",
                                                cell_m=.05, front=front))
        g = Geometry(ep.current, ep.camera, 0.)
        patch_info = dict(region="right_edge", nearest_forward_m=.30, swept_clearance_m=.025)
        live = dict(next_step_prediction="tight_clearance", affected_regions=[patch_info])
        self.assertIsNone(ep._forward_warning(include_margin=True))
        self.assertEqual(ep._forward_risk(g, live, None), live)
        front["history_ahead"] = dict(sweep_region="right", sweep_contact_m=.19, obstacle_source="history",
                                      first_contact_kind="occupancy")
        self.assertEqual(ep._forward_warning(include_margin=True)["sweep_region"], "right")
        self.assertEqual(ep._forward_risk(g, live, None), live)
        for side, z in (("left_edge", .30), ("right_edge", .19), ("right_edge", .39)):
            patch_info.update(region=side, nearest_forward_m=z)
            self.assertEqual(ep._forward_risk(g, live, None), live)

    def test_single_flank_warning_in_returned_view_gets_one_signed_turn(self):
        ep = self.controller
        ep.spatial_mode = "active"
        front = dict(step_state="BLOCKED", first_contact_kind="occupancy", obstacle_source="history",
                     sweep_region="right", sweep_contact_m=.12)
        ep.mapper = SimpleNamespace(record=dict(observation_id=ep.current_id,quality="RELIABLE",front=front),
                                    summary=lambda:None,margin=.02,flank_turn_advice=Mock(return_value=dict(response="align_left_to_passage_center",
                                                                            turn_right_deg=-2*ep.camera.turn_angle)))
        info = ep._observation_payload()[0]
        self.assertEqual(info["forward_warning"]["turn_right_deg"],-2*ep.camera.turn_angle)
        self.assertEqual(info["forward_warning"]["response"],"align_left_to_passage_center")
        self.assertNotIn("step_inspection",info)
        self.assertFalse(self.env.actions)
        ep.mapper.record["quality"] = "LOST"
        self.assertNotIn("forward_warning",ep._observation_payload()[0])
        ep.mapper.flank_turn_advice.assert_called_once()

    def test_hidden_mapped_flank_uses_current_opening_or_same_stance_view(self):
        ep = self.controller
        ep.spatial_mode = "active"
        front = dict(step_state="BLOCKED", first_contact_kind="occupancy", obstacle_source="history",
                     sweep_region="right", sweep_contact_m=.12, history_probe_camera_m=[.07,.4,.2])
        ep.mapper = SimpleNamespace(record=dict(observation_id=ep.current_id, quality="RELIABLE",
                                                cell_m=.05, front=front), margin=.02, summary=lambda: None,
                                    flank_turn_advice=lambda warning:None)
        def pictured(opening=None):
            with patch.object(Geometry, "opening_alignment", return_value=opening):
                return ep._observation_payload()[0]
        info = pictured()
        cue = info["step_inspection"]
        self.assertEqual(cue["region"], "mapped_right")
        self.assertEqual(cue["look_down_from_level"], 2)
        self.assertNotIn("forward_blocked_by_depth", info)
        opening = dict(action="realign", left_gap_m=.20, right_gap_m=.01, normal_right_deg=0)
        info = pictured(opening)
        self.assertEqual(info["forward_warning"]["response"], "align_left_to_passage_center")
        self.assertNotIn("step_inspection", info)
        self.assertEqual(pictured(dict(opening, left_gap_m=.01, right_gap_m=.20))["step_inspection"], cue)
        ep._low_view_depth = (-45., np.ones_like(ep.current.depth))
        self.assertNotIn("step_inspection", pictured())
        ep._low_view_depth = (-45., np.zeros_like(ep.current.depth))
        self.assertEqual(pictured()["step_inspection"]["action"], "inspect_from_new_position")
        ep._low_view_depth = None
        front["history_probe_camera_m"] = [.07,0.,.2]
        self.assertNotIn("step_inspection", pictured())
        ep.mapper.record["quality"] = "LOST"
        self.assertNotIn("forward_warning", pictured())

    def test_sideways_slide_with_almost_full_forward_progress_stops_batch(self):
        agent = self.controller
        pose = SimpleNamespace(position=np.zeros(3), rotation=SimpleNamespace(w=1, x=0, y=0, z=0))
        self.env.get_agent_state = lambda: pose
        original = self.env.step
        def slide(action):
            pose.position += [0.06, 0, -0.233]
            return original(action)
        with patch.object(self.env, "step", side_effect=slide):
            reply = agent.step(["MOVE_FORWARD"] * 2)
        self.assertEqual(reply["executed"], ["MOVE_FORWARD"])
        self.assertEqual(reply["status"], "SIDE_SLIDE")
        self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "REOBSERVE_FORWARD")

    def test_stop_reminder_uses_latest_navigation_receipt_only_once(self):
        log = Path(self.tempdir.name) / "events"
        def receipt(done):
            item = dict(type="mcp_tool_call", server="havln", tool="step",
                        result=dict(content=[dict(text=json.dumps(dict(done=done, remaining_actions=3)))]))
            return json.dumps(dict(type="item.completed", item=item)) + "\n"
        log.write_text(receipt(False) + '{"type":"item.completed","item":{"type":"agent_message"}}\n')
        self.assertEqual(stop_decision({}, log)["decision"], "block")
        self.assertFalse(stop_decision({"stop_hook_active": True}, log))
        log.write_text(receipt(False) + receipt(True))
        self.assertFalse(stop_decision({}, log))

    def test_revisiting_start_needs_departure_and_crossing_back(self):
        agent = self.controller
        def moved(before, after):
            return agent._revisited_approach(np.array([before, 0.]), np.array([after, 0.]))
        self.assertFalse(moved(0, 0.25))
        self.assertFalse(moved(0.25, 0.1))
        self.assertFalse(moved(0.1, 2.5))
        self.assertTrue(moved(0.6, 0.4))
        self.assertFalse(moved(0.4, 0.2))

    def test_partial_progress_interrupts_before_retry_or_queued_stop(self):
        agent = CodexEpisode(self.env, camera(), "1", "test", 32, Path(self.tempdir.name) / "short")
        pose = SimpleNamespace(position=np.zeros(3), rotation=SimpleNamespace(w=1, x=0, y=0, z=0))
        self.env.get_agent_state = lambda: pose
        original = self.env.step
        def advance(action):
            pose.position[2] -= 0.22 if not self.env.actions else 0.25
            return original(action)
        with patch.object(self.env, "step", side_effect=advance):
            reply = agent.step(["MOVE_FORWARD", "MOVE_FORWARD", "STOP"])
            self.assertEqual(reply["status"], "SHORT_FORWARD_STEP")
            self.assertEqual(reply["forward_progress_m"], 0.22)
            self.assertEqual(reply["executed"], ["MOVE_FORWARD"])
            self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "REOBSERVE_FORWARD")
            self.assertIsNotNone(agent.observe()[2])
            self.assertEqual(agent.step(["MOVE_FORWARD"] * 2)["status"], "RUNNING")

    def test_sparse_overlap_holds_forward_only_while_present(self):
        frame = self.env.image()
        frame["depth"][3:9, 9:11] = 0.32
        with patch.object(self.env, "get_observations_at", return_value=frame):
            info, _, _ = self.controller.observe()
            self.assertEqual(info["near_body_risk"]["next_step_prediction"], "sparse_overlap")
            self.assertTrue(info["forward_clearance_unknown"])
            self.assertNotIn("forward_blocked_by_depth", info)
            self.assertEqual(self.controller.step(["MOVE_FORWARD"])["status"], "UNVERIFIED_CLEARANCE")
        self.assertEqual(self.controller.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_stall_retry_checks_fresh_depth_on_nearby_heading(self):
        agent = CodexEpisode(self.env, camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "retry-clearance")
        pose = SimpleNamespace(position=np.zeros(3), rotation=SimpleNamespace(w=1, x=0, y=0, z=0))
        self.env.get_agent_state = lambda: pose
        self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "LOW_FORWARD_PROGRESS")
        agent.observe(actions=["TURN_RIGHT", "TURN_RIGHT"])
        frame = self.env.image()
        frame["depth"][5:9, 9:11] = 0
        with patch.object(self.env, "get_observations_at", return_value=frame):
            info, _, _ = agent.observe()
            self.assertEqual(info["near_body_risk"]["unverified_side"], "right_edge")
            self.assertTrue(info["forward_clearance_unknown"])
            self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "UNVERIFIED_CLEARANCE")
        agent.observe(actions=["LOOK_DOWN"])
        agent.observe()  # clear depth on this heading
        agent.observe(actions=["LOOK_UP"])
        with patch.object(self.env, "get_observations_at", return_value=frame):
            info, _, _ = agent.observe()
            self.assertNotIn("forward_clearance_unknown", info)
            self.assertEqual(agent.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
            # After moving, the previous low view can no longer clear these rays.
            self.assertTrue(agent.observe()[0]["forward_clearance_unknown"])
            agent.observe(actions=["TURN_RIGHT"] * 3)
            self.assertNotIn("near_body_risk", agent.observe()[0])

    def test_batch_stops_at_new_occluding_edge_and_reobserves_after_passing(self):
        clear = self.env.image
        def image():
            raw = clear()
            if len(self.env.actions) == 1:
                raw["depth"][4:10, :5] = 0.4
            return raw

        with patch.object(self.env, "image", side_effect=image):
            reply = self.controller.step(["MOVE_FORWARD"] * 3)
            self.assertEqual(reply["executed"], ["MOVE_FORWARD"])
            self.assertEqual(reply["status"], "REOBSERVE_FORWARD")
            info, _, _ = self.controller.observe()
            self.assertEqual(info["occluded_side"], "left")
            self.assertEqual(self.controller.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
            self.assertEqual(self.controller.step(["MOVE_FORWARD"])["status"], "REOBSERVE_FORWARD")
            self.controller.observe()
            self.assertIn("MOVE_FORWARD", self.controller.step(["MOVE_FORWARD"])["executed"])

    def test_turn_then_observe_then_forward_uses_new_heading_depth(self):
        clear_image = self.env.image

        def image():
            raw = clear_image()
            if "TURN_RIGHT" in self.env.actions:
                raw["depth"][3:9, 9:11] = 0.28
            return raw

        with patch.object(self.env, "image", side_effect=image):
            observed, _, depth = self.controller.observe(actions=["TURN_RIGHT"])
            self.assertEqual(observed["executed"], ["TURN_RIGHT"])
            self.assertIsNotNone(depth)
            self.assertTrue(observed["forward_blocked_by_depth"])
            reply = self.controller.step(["MOVE_FORWARD"])
        self.assertEqual(reply["status"], "FORWARD_BLOCKED")
        self.assertEqual(reply["executed"], [])
        self.assertEqual(self.env.actions, ["TURN_RIGHT"])

    def test_mcp_rejects_mixed_view_and_forward_batches(self):
        server = MCPServer(self.controller)
        for tool, actions in (("step", ["TURN_RIGHT"]), ("step", ["MOVE_FORWARD", "LOOK_DOWN"]),
                              ("observe", ["TURN_RIGHT", "MOVE_FORWARD"]), ("observe", ["STOP"])):
            with self.subTest(tool=tool, actions=actions):
                result = server._dispatch("tools/call", {
                    "name": tool, "arguments": {"actions": actions}})
                self.assertTrue(result["isError"])
                receipt = json.loads(result["content"][0]["text"])
                self.assertEqual(receipt["status"], "TOOL_ERROR")
                self.assertEqual(receipt["executed"], [])
                self.assertEqual(receipt["skipped_count"], len(actions))
                self.assertEqual(self.env.actions, [])

    def test_changed_rgb_during_side_slide_stops_batch_and_requires_observation(self):
        position = np.zeros(3)
        # A +90-degree yaw faces world -X. The longer Z displacement is lateral.
        rotation = SimpleNamespace(w=np.sqrt(0.5), x=0.0, y=np.sqrt(0.5), z=0.0)
        self.env.get_agent_state = lambda: SimpleNamespace(position=position, rotation=rotation)
        original = self.env.step

        def slide(action):
            position[:] += [-0.02, 0.0, 0.22]
            return original(action)

        with patch.object(self.env, "step", side_effect=slide):
            result = self.controller.step(["MOVE_FORWARD"] * 3)
            self.assertEqual(result["status"], "LOW_FORWARD_PROGRESS")
            self.assertEqual(result["executed"], ["MOVE_FORWARD"])
            self.assertEqual(result["skipped_count"], 2)
            self.assertEqual(result["forward_progress_m"], 0.02)
            retry = self.controller.step(["MOVE_FORWARD"])
            self.assertEqual(retry["status"], "REOBSERVE_FORWARD")
            self.assertEqual(retry["executed"], [])
        info, _, depth = self.controller.observe()
        self.assertIsNotNone(depth)
        self.assertEqual(info["motion_hint"]["recent_stall_directions_deg"], [0])
        row = json.loads((self.controller.directory / "steps.jsonl").read_text())
        self.assertEqual(row["motion_feedback"], "low_forward_progress")
        self.assertEqual(row["forward_progress_m"], 0.02)
        stationary_view = self.env.image()

        def advance(action):
            position[0] -= 0.25
            self.env.actions.append(action)
            return stationary_view, 0.0, False, {}

        with patch.object(self.env, "step", side_effect=advance):
            recovered = self.controller.step(["MOVE_FORWARD"])
        self.assertEqual(recovered["status"], "RUNNING")
        self.assertEqual(recovered["executed"], ["MOVE_FORWARD"])
        self.assertNotIn("motion_hint", recovered)

    def test_active_rgbd_motion_interrupts_remaining_forward_actions(self):
        for dx, dz, status in ((.02, .22, "LOW_FORWARD_PROGRESS"),
                               (.19, 0, "SHORT_FORWARD_STEP"), (.25, .04, "SIDE_SLIDE"),
                               (.25, 0, "RUNNING")):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                episode = CodexEpisode(FakeHabitat(), camera(), "1", "test", 8, tmp)
                episode.spatial_mode = "active"
                mapper = SimpleNamespace(record={})
                def update(rgb, depth, index, stamp):
                    # At +90 degrees world X is forward and world Z is lateral.
                    n = len(episode.actions)
                    body = [dx*n, dz*n, 90.]
                    mapper.record = dict(observation_id="obs_%06d" % index,
                                         quality="RELIABLE", body=body, moved_m=np.hypot(dx, dz),
                                         registration={"reference": index-1})
                    return mapper.record
                mapper.update = update
                episode.mapper = mapper
                with patch("havln_agent.codex_episode.read_planar_pose", side_effect=AssertionError):
                    result = episode.step(["MOVE_FORWARD"] * 3)
                self.assertEqual(result["status"], status)
                if status == "RUNNING":
                    self.assertEqual(result["executed"], ["MOVE_FORWARD"] * 3)
                    continue
                self.assertEqual(result["executed"], ["MOVE_FORWARD"])
                self.assertEqual(result["forward_progress_m"], dx)
                row = json.loads((episode.directory / "steps.jsonl").read_text())
                self.assertEqual(row["motion_source"], "rgbd_odometry")

    def test_active_motion_requires_an_adjacent_direct_registration(self):
        a = dict(observation_id="obs_000008", quality="RELIABLE", body=[1., 2., 0.])
        b = dict(observation_id="obs_000009", quality="RELIABLE", body=[1., 2.25, 0.],
                 moved_m=.25, registration={"reference": 8})
        poses = CodexEpisode._registered_forward_poses
        for changes in ({"registration": {"reference": 8, "matched_key": 0}},
                        {"registration": {"reference": 5}}, {"quality": "DEGRADED"},
                        {"quality": "LOST", "body": None}, {"moved_m": None},
                        {"observation_id": "obs_000008"}):
            with self.subTest(changes=changes):
                self.assertEqual(poses(a, dict(b, **changes), a["observation_id"], b["observation_id"]),
                                 (None, None))

    def test_after_slide_view_change_reports_disappearing_flank_once(self):
        ep = self.controller
        ep.observe()
        ep._slide_right_m = -.07
        ep._last_observed_gaps = {"right_edge": .024}
        view, _, _ = ep.observe(actions=["TURN_LEFT"])
        self.assertEqual(view["previous_flank_gap_m_now_unverified"], {"right_edge": .024})
        view, _, _ = ep.observe()
        self.assertNotIn("previous_flank_gap_m_now_unverified", view)
        ep._slide_right_m = None
        ep._last_observed_gaps = {"right_edge": .024}
        view, _, _ = ep.observe(actions=["TURN_LEFT"])
        self.assertNotIn("previous_flank_gap_m_now_unverified", view)

    def test_repeated_small_slide_needs_depth_on_opposite_flank(self):
        ep = self.controller
        ep.spatial_mode, ep.max_steps = "active", 20
        mapper = SimpleNamespace(record={}, frame=None, summary=lambda: None)
        def update(rgb, depth, index, stamp):
            mapper.record = dict(observation_id="obs_%06d" % index, quality="RELIABLE",
                                 moved_m=.25, base_elevation_m=0., body=[.016 * index, .25 * index, 0.],
                                 registration=dict(reference=index-1))
            return mapper.record
        mapper.update = update
        ep.mapper = mapper
        ep.observe()
        # Two same-direction deflections with observed clearance do not interrupt.
        forward = "MOVE_FORWARD"
        self.assertEqual(ep.step([forward] * 2)["executed"], [forward] * 2)
        ep.observe(actions=["TURN_LEFT"])
        self.assertIsNone(ep._previous_lateral_m)
        original = self.env.image
        def blind_left():
            image = original()
            image["depth"][:, 5:7] = 0
            return image
        with patch.object(self.env, "image", side_effect=blind_left):
            ep.observe()
            result, rgb, depth = ep.step([forward] * 3, return_view=True)
        self.assertEqual(result["executed"], [forward] * 2)
        self.assertEqual(result["status"], "SIDE_SLIDE")
        self.assertEqual(result["skipped_count"], 1)
        self.assertEqual(result["drift_flank"]["region"], "left_edge")
        self.assertTrue(rgb and depth)
        self.assertIsNone(ep.planar_drift_sample({"base_elevation_m": .2},
                                                  {"base_elevation_m": 0.}, -.02, .25))
        self.assertIsNone(ep.planar_drift_sample({}, {}, .02, .25))

    def test_lost_map_rechecks_last_measured_step_locally_once(self):
        ep = self.controller
        ep.spatial_mode, ep.max_steps = "active", 20
        mapper = SimpleNamespace(record={},frame=None,summary=lambda:None)
        def update(rgb,depth,index,stamp):
            mapper.frame = SimpleNamespace(index=index)
            mapper.record = dict(observation_id="obs_%06d"%index,quality="LOST",body=None)
            return mapper.record
        mapper.update = update
        mapper.adjacent_level_motion = lambda before: np.array([0.,.03])
        mapper.local_retry_pose = Mock(return_value=(np.array([0.,.03]),[0.,.03,15.]))
        ep.mapper = mapper
        ep.observe()
        self.assertEqual(ep.step(["MOVE_FORWARD"])["status"],"LOW_FORWARD_PROGRESS")
        before, after, measured = ep._stall_frames
        ep.observe(actions=["TURN_RIGHT"])
        r = ep.step(["MOVE_FORWARD"])
        self.assertEqual((r["status"],r["executed"]),("REVIEW_STALLED_SWEEP",[]))
        self.assertEqual(r["motion_hint"]["source"],"local_rgbd")
        mapper.local_retry_pose.assert_called_once_with(before,after,measured)
        mapper.adjacent_level_motion = lambda before: np.array([0.,.25])
        self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"],["MOVE_FORWARD"])
        self.assertIsNone(ep._stall_frames)
        self.assertIsNone(mapper.record["body"])

    def test_verified_local_slide_stops_batch_even_when_map_is_lost(self):
        ep = self.controller
        ep.spatial_mode = "active"
        mapper = SimpleNamespace(record={}, frame=None, summary=lambda: None)
        def update(rgb, depth, index, stamp):
            mapper.frame = SimpleNamespace(index=index)
            mapper.record = dict(observation_id="obs_%06d" % index, quality="LOST", body=None)
            return mapper.record
        mapper.update = update
        mapper.adjacent_level_motion = lambda before: np.array([-.06, .24])
        ep.mapper = mapper
        result, rgb, depth = ep.step(["MOVE_FORWARD"] * 2, return_view=True)
        self.assertEqual(result["executed"], ["MOVE_FORWARD"])
        self.assertEqual(result["status"], "SIDE_SLIDE")
        self.assertEqual(result["contact_risk"], "possible_contact")
        self.assertTrue(rgb and depth)
        row = json.loads((ep.directory / "steps.jsonl").read_text())
        self.assertEqual((row["motion_source"], row["lateral_displacement_m"]), ("adjacent_rgbd", .06))
        self.assertEqual((result["lateral_right_m"], row["lateral_right_m"]), (-.06, -.06))
        self.assertEqual(result["motion_hint"]["last_local_motion_m"], dict(forward=.24, right=-.06))
        self.assertNotIn("similar_stalled_approach", result["motion_hint"])
        mapper.stamp = 0
        mapper.query = lambda *args, **kwargs: dict(step_state="UNKNOWN")
        query = lambda: ep.map_query("query_local_map", {"candidates": True})[0]
        self.assertEqual(query()["after_slide"], dict(last_lateral_right_m=-.06, measured_flank_gaps_m={}))
        mapper.adjacent_level_motion = lambda before: np.array([0., .25])
        mapper.local_retry_pose = Mock(side_effect=RuntimeError("registration unavailable"))
        with self.assertLogs("havln_agent.codex_episode", level="WARNING"):
            self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
        self.assertNotIn("after_slide", query())
        self.assertFalse(ep._junctions)
        self.assertIsNone(mapper.record["body"])

    def test_short_step_returns_signed_rgbd_deflection_in_the_action_frame(self):
        for dx, dz, status in ((.08, .15, "SHORT_FORWARD_STEP"), (-.06, .03, "LOW_FORWARD_PROGRESS"),
                               (.015, .17, "SHORT_FORWARD_STEP")):
            with self.subTest(dx=dx):
                ep = CodexEpisode(self.env, camera(), "1", "test", 32,
                                  Path(self.tempdir.name) / str(dx))
                ep.spatial_mode = "active"
                mapper = SimpleNamespace(record={}, frame=None, summary=lambda: None)

                def update(rgb, depth, index, stamp):
                    mapper.record = dict(observation_id="obs_%06d" % index, quality="RELIABLE",
                                         moved_m=float(np.hypot(dx, dz)), body=[dx*index, dz*index, 0.],
                                         registration=dict(reference=index-1))
                    return mapper.record

                mapper.update = update
                ep.mapper = mapper
                ep.observe()
                result, rgb, depth = ep.step(["MOVE_FORWARD"] * 2, return_view=True)
                self.assertEqual((result["status"], result["executed"]), (status, ["MOVE_FORWARD"]))
                self.assertTrue(rgb and depth)
                self.assertAlmostEqual(result["forward_progress_m"], dz)
                if abs(dx) < ep.camera.robot_radius / 2:
                    self.assertNotIn("lateral_right_m", result)
                else:
                    self.assertAlmostEqual(result["lateral_right_m"], dx)
                    side = "right" if dx > 0 else "left"
                    self.assertIn("deflected " + side, result["motion_feedback"])
                    self.assertNotIn("drift_flank", result)  # No measured obstacle in this open view.

    def test_endpoint_margin_is_visible_advice_only_on_reliable_observations(self):
        ep = self.controller
        ep.spatial_mode = "active"
        front = dict(step_state="UNKNOWN", margin_risk=True, sweep_contact_m=1.36, sweep_region="right",
                     margin_contact=dict(sweep_contact_m=0., closing=True, sweep_region="left"))
        mapper = SimpleNamespace(record={}, margin=.02, summary=lambda: None)
        def update(rgb, depth, index, stamp):
            mapper.record = dict(observation_id="obs_%06d" % index, quality="RELIABLE", front=front)
            return mapper.record
        mapper.update = update
        ep.mapper = mapper
        view = ep.observe()[0]
        self.assertEqual(view["forward_warning"]["evidence"], "mapped_clearance_margin")
        self.assertEqual(view["forward_warning"]["sweep_region"], "left")
        self.assertNotIn("pose", view["forward_warning"])
        self.assertEqual(view["forward_warning"]["response"], "realign_to_passage_center")
        self.assertIsNone(ep._forward_warning())
        self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
        self.assertEqual(view["forward_warning"]["estimated_sweep_entry_m"], 0.)
        front["margin_contact"]["closing"] = False
        self.assertIsNone(ep._forward_warning(include_margin=True))
        front["margin_contact"]["closing"] = True
        mapper.record["quality"] = "LOST"
        self.assertIsNone(ep._forward_warning(include_margin=True))

    def test_codex_map_queries_expose_measurements_and_warnings_without_positive_verdicts(self):
        ep = self.controller
        ep.spatial_mode = "active"
        raw = dict(pose="RELIABLE", state="OBSERVED_FREE", step_state="OBSERVED_FREE",
                   free_m=.35, sides={"-45": "BLOCKED", "45": "OBSERVED_FREE"},
                   map_consistency="CONSISTENT", unknown=False)
        ep.mapper = SimpleNamespace(query=lambda name, **kw: raw, stamp=0)
        server = MCPServer(ep)
        def query(name):
            reply = server._dispatch("tools/call", {"name": name, "arguments": {}})
            self.assertFalse(reply["isError"])
            return json.loads(reply["content"][0]["text"])
        answer = query("query_local_map")
        self.assertEqual(answer["observed_prefix_m"], .35)
        self.assertEqual(answer["sides"], {"-45": "BLOCKED"})
        for field in ("pose", "state", "step_state", "map_consistency", "unknown"):
            self.assertNotIn(field, answer)
        self.assertEqual(raw["step_state"], "OBSERVED_FREE")
        raw.update(pose="LOST", step_state="UNKNOWN", map_consistency="CONFLICT")
        answer = query("query_local_map")
        self.assertEqual((answer["pose"], answer["step_state"], answer["map_consistency"]),
                         ("LOST", "UNKNOWN", "CONFLICT"))
        raw.clear()
        raw.update(quality="RELIABLE", moved_m=.22)
        history = query("query_navigation_history")
        self.assertNotIn("quality", history)
        self.assertEqual(history["moved_m"], .22)

    def test_depth_map_warns_before_action_and_permits_reviewed_forward(self):
        episode = self.controller
        episode.spatial_mode = "active"
        episode.max_steps = 20
        mapper = SimpleNamespace(record={}, summary=lambda: None)
        def update(rgb, depth, index, stamp):
            z = (.25, .50, .68)[min(len(self.env.actions), 2)]
            mapper.record = dict(observation_id="obs_%06d" % index, quality="RELIABLE",
                                 body=[0, z, 0], moved_m=.25, registration={"reference": index-1},
                                 front=dict(step_state="BLOCKED", sweep_contact_m=.12))
            return mapper.record
        mapper.update = update
        episode.mapper = mapper
        with patch("havln_agent.codex_episode.Geometry.forward_body_risk", return_value={
                "next_step_prediction": "likely_contact", "affected_regions": []}):
            blocked = episode.step(["MOVE_FORWARD"])
            self.assertEqual(blocked["status"], "FORWARD_BLOCKED")
            self.assertEqual(blocked["executed"], [])
        first = episode.step(["MOVE_FORWARD"] * 2)
        self.assertEqual(first["status"], "REVIEW_DEPTH_WARNING")
        self.assertEqual(first["executed"], [])
        self.assertEqual(self.env.actions, [])
        self.assertEqual(first["forward_warning"]["estimated_sweep_entry_m"], .12)
        # A repeated choice can proceed even without a forced LOOK or observe.
        self.assertEqual(episode.step(["MOVE_FORWARD"])["status"], "RUNNING")
        self.assertNotIn("forward_warning", episode.observe()[0])
        self.assertEqual(episode.step(["MOVE_FORWARD"])["status"], "SHORT_FORWARD_STEP")
        self.assertIn("forward_warning", episode.observe()[0])
        # Reacquiring a changed heading starts a new approach.
        episode.observe(actions=["TURN_RIGHT"])
        self.assertIn("forward_warning", episode.observe()[0])
        self.assertEqual(episode.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_history_only_map_advisory_does_not_hold_clipped_person(self):
        ep = self.controller
        ep.spatial_mode = "active"
        mapper = SimpleNamespace(record={}, summary=lambda: None)
        def update(rgb, depth, index, stamp):
            mapper.record = dict(observation_id="obs_%06d" % index, quality="RELIABLE",
                                 front=dict(step_state="BLOCKED", sweep_contact_m=.144, obstacle_source="history"))
            return mapper.record
        mapper.update = update
        ep.mapper = mapper
        first = ep.observe()[0]["forward_warning"]
        self.assertEqual(first["nearest_obstacle_source"], "history")
        self.assertNotIn("clipped_edges", first)
        box = [0., .2, .3, 1.]
        decision = ep.step(["MOVE_FORWARD"], person_box=box)
        self.assertEqual(first["evidence"], "historical_occupancy")
        self.assertEqual(first["response"], "check_current_view")
        self.assertEqual(decision["executed"], ["MOVE_FORWARD"])
        for changes in (dict(quality="LOST"), dict(front=dict(step_state="UNKNOWN"))):
            prior = mapper.record
            mapper.record = dict(prior, **changes)
            self.assertIsNone(ep._forward_warning(box))
            mapper.record = prior

    def test_forward_warning_needs_active_current_reliable_occupancy(self):
        episode = self.controller
        front = dict(step_state="BLOCKED", height_edge_within_step=True, sweep_contact_m=0.)
        row = dict(observation_id=episode.current_id, quality="RELIABLE", front=front)
        episode.mapper = SimpleNamespace(record=row)
        for mode in ("off", "baseline", "passive"):
            episode.spatial_mode = mode
            self.assertIsNone(episode._forward_warning())
        episode.spatial_mode = "active"
        self.assertEqual(episode._forward_warning()["evidence"], "mapped_height_edge")
        for changes in ({"quality": "LOST"}, {"observation_id": "obs_stale"},
                        {"front": {"step_state": "UNKNOWN"}}, {"front": {"step_state": "OBSERVED_FREE"}}):
            episode.mapper.record = dict(row, **changes)
            self.assertIsNone(episode._forward_warning())

    def test_preflight_sensor_error_consumes_no_action_and_can_recover(self):
        with patch.object(self.env, "get_observations_at", return_value=None):
            reply = self.controller.step(["MOVE_FORWARD"])
        self.assertEqual(reply["status"], "TOOL_ERROR")
        self.assertEqual(reply["executed"], [])
        self.assertFalse(reply["done"])
        self.assertEqual(self.controller.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])

    def test_exact_unchanged_rgb_interrupts_only_remaining_batch_actions(self):
        before = self.env.image()
        def stationary_step(action):
            self.env.actions.append(action)
            return before, 0., action == "STOP", {}
        with patch.object(self.env, "step", side_effect=stationary_step):
            result = self.controller.step(["MOVE_FORWARD"] * 3)
        self.assertEqual(result["status"], "NO_VISUAL_PROGRESS")
        self.assertEqual(result["contact_risk"], "possible_contact")
        self.assertEqual(result["executed"], ["MOVE_FORWARD"])
        self.assertEqual(result["skipped_count"], 2)
        self.assertFalse(result["done"])
        self.assertEqual(self.env.actions, ["MOVE_FORWARD"])
        log = [json.loads(line) for line in
               (self.controller.directory / "steps.jsonl").read_text().splitlines()]
        self.assertEqual(len(log), 1)
        self.assertEqual(log[0]["motion_feedback"], "rgb_unchanged")
        receipt = json.loads((self.controller.directory / "tools.jsonl")
                             .read_text().splitlines()[-1])
        self.assertEqual(receipt["result"]["skipped_count"], 2)
        self.assertEqual(receipt["result"]["status"], "NO_VISUAL_PROGRESS")

        # Do not create a movement authorization lock after a stall.
        # Turning is allowed even when the RGB is unchanged.
        with patch.object(self.env, "step", side_effect=stationary_step):
            turning = self.controller.observe(actions=["TURN_LEFT"])[0]
        self.assertEqual(turning["status"], "RUNNING")
        self.assertEqual(turning["executed"], ["TURN_LEFT"])

    def test_look_down_then_up_restores_pitch_without_auto_forward(self):
        agent = CodexEpisode(FakeHabitat(), camera(), "1", "test", 12,
                             Path(self.tempdir.name) / "pitchcycle")
        down, _, depth = agent.observe(actions=["LOOK_DOWN", "LOOK_DOWN"])
        self.assertEqual(down["status"], "RUNNING")
        self.assertEqual(agent.current.pitch_deg, -2 * camera().tilt_angle)
        self.assertEqual(down["pitch_deg"], agent.pitch_deg)
        self.assertNotIn("motion_hint", down)
        self.assertTrue(down["depth_sent"])
        self.assertEqual(down["depth_reason"], "view_changed")
        self.assertIsNotNone(depth)
        up, _, depth = agent.observe(actions=["LOOK_UP", "LOOK_UP"])
        self.assertEqual(up["status"], "RUNNING")
        self.assertEqual(up["pitch_deg"], 0)
        self.assertEqual(up["depth_reason"], "view_changed")
        self.assertIsNotNone(depth)
        self.assertEqual(agent.actions, ["LOOK_DOWN", "LOOK_DOWN", "LOOK_UP", "LOOK_UP"])
        self.assertNotIn("motion_hint", up)

    def test_post_stall_inspection_hint_is_one_shot_with_default_depth(self):
        agent = CodexEpisode(FakeHabitat(), camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "stall_depth")
        initial = agent.env.image()
        def blocked(action):
            agent.env.actions.append(action)
            return initial, 0., action == "STOP", {}
        with patch.object(agent.env, "step", side_effect=blocked), \
             patch.object(agent.env, "get_observations_at", return_value=initial):
            first = agent.step(["MOVE_FORWARD"] * 3)
            self.assertEqual(first["status"], "NO_VISUAL_PROGRESS")
            self.assertEqual(first["executed"], ["MOVE_FORWARD"])
            # A detected stall requires a reviewed view before retry.
            second = agent.step(["MOVE_FORWARD"])
            self.assertEqual(second["status"], "REOBSERVE_FORWARD")
            self.assertEqual(second["executed"], [])
        with patch("havln_agent.codex_episode.read_current_observation",
                   side_effect=lambda env, cam, instruction:
                   adapt_observation(initial, cam)):
            first_observation = MCPServer(agent)._dispatch("tools/call", {
                "name": "observe", "arguments": {}})
            second_observation = MCPServer(agent)._dispatch("tools/call", {
                "name": "observe", "arguments": {}})
        self.assertEqual([p["type"] for p in first_observation["content"]],
                         ["text", "image", "image"])
        info = json.loads(first_observation["content"][0]["text"])
        self.assertTrue(info["depth_sent"])
        self.assertEqual(info["depth_reason"], "post_stall_inspection")
        self.assertNotIn("front_obstacle_m", info)
        next_info = json.loads(second_observation["content"][0]["text"])
        self.assertTrue(next_info["depth_sent"])
        self.assertEqual(next_info["depth_reason"], "default")
        self.assertEqual([p["type"] for p in second_observation["content"]],
                         ["text", "image", "image"])
        # Another stall in this blocked period does not repeat the inspection cue.
        with patch.object(agent.env, "step", side_effect=blocked), \
             patch.object(agent.env, "get_observations_at", return_value=initial):
            self.assertEqual(agent.step(["MOVE_FORWARD"])["status"],
                             "NO_VISUAL_PROGRESS")
        with patch("havln_agent.codex_episode.read_current_observation",
                   side_effect=lambda env, cam, instruction:
                   adapt_observation(initial, cam)):
            later_info, _, later_depth = agent.observe()
        self.assertEqual(later_info["depth_reason"], "default")
        self.assertIsNotNone(later_depth)
        # New visually changing forward enables a new one-shot inspection.
        self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "RUNNING")
        with patch.object(agent.env, "step", side_effect=lambda action: (
                agent.env.image(), 0., action == "STOP", {})):
            # This unmodified image is now unchanged versus the current frame.
            self.assertEqual(agent.step(["MOVE_FORWARD"])["status"],
                             "NO_VISUAL_PROGRESS")
        with patch("havln_agent.codex_episode.read_current_observation",
                   side_effect=lambda env, cam, instruction:
                   adapt_observation(env.image(), cam)):
            refreshed, _, refreshed_depth = agent.observe()
        self.assertTrue(refreshed["depth_sent"])
        self.assertEqual(refreshed["depth_reason"], "post_stall_inspection")
        self.assertIsNotNone(refreshed_depth)

    def test_post_stall_depth_not_lost_when_observing_after_a_tilt(self):
        agent = CodexEpisode(FakeHabitat(), camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "tilt_depth")
        raw = agent.env.image()
        def blocked(action):
            agent.env.actions.append(action)
            return raw, 0., action == "STOP", {}
        with patch.object(agent.env, "step", side_effect=blocked):
            agent.step(["MOVE_FORWARD"])
        info, _, depth = agent.observe(actions=["LOOK_DOWN"])
        self.assertEqual(info["pitch_deg"], -camera().tilt_angle)
        self.assertTrue(info["depth_sent"])
        self.assertEqual(info["depth_reason"], "post_stall_inspection")
        self.assertIsNotNone(depth)

    def test_stall_with_reserved_stop_does_not_miscount_skipped_actions(self):
        before = self.env.image()
        def stationary_step(action):
            self.env.actions.append(action)
            return before, 0., action == "STOP", {}
        with patch.object(self.env, "step", side_effect=stationary_step), \
             patch.object(self.env, "get_observations_at", return_value=before):
            self.controller.observe(actions=["TURN_LEFT", "TURN_RIGHT"])
            self.controller.observe()
            # One MOVE_FORWARD uses the last non-STOP action; reserved STOP
            # is still appended by the pre-existing budget guard.
            result = self.controller.step(["MOVE_FORWARD"])
        self.assertEqual(result["status"], "DONE")
        self.assertEqual(result["executed"], ["MOVE_FORWARD", "STOP"])
        self.assertEqual(result["skipped_count"], 0)
        self.assertEqual(self.env.actions[-2:], ["MOVE_FORWARD", "STOP"])

    def test_turn_history_across_batches_exposes_full_circle_without_veto(self):
        agent = CodexEpisode(FakeHabitat(), camera(), "1", "test", 128,
                             Path(self.tempdir.name) / "circle")
        for count in (3, 9, 6):
            reply = agent.observe(actions=["TURN_LEFT"] * count)[0]
            self.assertEqual(reply["status"], "RUNNING")
        self.assertEqual(reply["motion_hint"]["turn_total_deg"], 270)
        self.assertEqual(reply["motion_hint"]["turn_net_deg"], -270)
        reply = agent.observe(actions=["TURN_LEFT"] * 6)[0]
        self.assertEqual(reply["motion_hint"]["turn_total_deg"], 360)
        self.assertEqual(reply["motion_hint"]["turn_net_deg"], -360)
        self.assertEqual(agent.actions, ["TURN_LEFT"] * 24)
        self.assertFalse(agent.done)

    def test_opposite_turns_count_even_when_net_zero(self):
        agent = CodexEpisode(FakeHabitat(), camera(), "1", "test", 128,
                             Path(self.tempdir.name) / "cancel")
        first = agent.observe(actions=["TURN_LEFT"] * 9)[0]
        self.assertNotIn("motion_hint", first)
        second = agent.observe(actions=["TURN_RIGHT"] * 9)[0]
        self.assertEqual(second["motion_hint"]["turn_total_deg"], 270)
        self.assertEqual(second["motion_hint"]["turn_net_deg"], 0)
        self.assertEqual(second["executed"], ["TURN_RIGHT"] * 9)

    def test_long_turn_batch_reports_turns_before_a_separate_forward(self):
        agent = CodexEpisode(FakeHabitat(), camera(), "1", "test", 128,
                             Path(self.tempdir.name) / "batchturn")
        reply = agent.observe(actions=["TURN_LEFT"] * 15)[0]
        self.assertEqual(reply["status"], "RUNNING")
        self.assertEqual(reply["motion_hint"]["batch_turn_total_deg"], 225)
        self.assertEqual(reply["motion_hint"]["batch_turn_net_deg"], -225)
        agent.observe()
        self.assertEqual(agent.step(["MOVE_FORWARD"])["status"], "RUNNING")
        # The forward has a different RGB, so current-place turn counts reset.
        again = agent.observe(actions=["TURN_LEFT"])[0]
        self.assertNotIn("motion_hint", again)

    def test_possible_reversal_requires_fresh_views_and_two_single_forwards(self):
        agent = CodexEpisode(FakeHabitat(), camera(), "1", "test", 64,
                             Path(self.tempdir.name) / "route_recheck")
        heading = np.array([1.0, 0.0])
        poses = [(np.zeros(2), heading), (heading * 0.25, heading)]
        with patch("havln_agent.codex_episode.read_planar_pose", side_effect=poses * 2):
            self.assertEqual(agent.step(["MOVE_FORWARD"] * 2)["status"], "RUNNING")

        self.assertEqual(agent.observe(actions=["TURN_LEFT"] * 9)[0]["status"], "RUNNING")
        reverse = agent.observe(actions=["TURN_LEFT"] * 3)[0]
        self.assertEqual(reverse["status"], "ROUTE_RECHECK")
        self.assertEqual(reverse["executed"], ["TURN_LEFT"] * 3)
        self.assertEqual(reverse["skipped_count"], 0)
        self.assertEqual(reverse["route_recheck_steps"], 2)
        self.assertEqual(reverse["route_context"], dict(commanded_turn_from_prior_deg=-180,
                                                      source="turn_history", pose="UNAVAILABLE"))

        with patch("havln_agent.codex_episode.read_planar_pose", side_effect=poses * 4):
            for remaining in (1, 0):
                if remaining == 0:  # The first move used the view returned by the reverse turn.
                    wait = agent.step(["MOVE_FORWARD"] * 3)
                    self.assertEqual(wait["status"], "ROUTE_RECHECK")
                    self.assertEqual(wait["executed"], [])
                    info = agent.observe()[0]
                    self.assertEqual(info["route_context"], reverse["route_context"])
                checked = agent.step(["MOVE_FORWARD"] * 3)
                self.assertEqual(checked["executed"], ["MOVE_FORWARD"])
                self.assertEqual(checked["skipped_count"], 2)
                self.assertEqual(checked.get("route_recheck_steps", 0), remaining)
            resumed = agent.step(["MOVE_FORWARD"] * 2)
        self.assertEqual(resumed["status"], "RUNNING")
        self.assertEqual(resumed["executed"], ["MOVE_FORWARD"] * 2)

    def test_reversal_bearing_uses_reliable_rgbd_headings_and_survives_first_new_forward(self):
        ep = self.controller
        ep.max_steps = 50
        ep.spatial_mode = "active"
        mapper = SimpleNamespace(record={}, summary=lambda: None)
        def update(rgb, depth, index, stamp):
            count = self.env.actions.count("MOVE_FORWARD")
            turned = "TURN_LEFT" in self.env.actions
            yaw = 177 if turned else 9
            def travel(steps, degrees):
                angle = np.deg2rad(degrees)
                return steps * .25 * np.array([np.sin(angle), np.cos(angle)])
            position = travel(min(2, count), 9) + travel(max(0, count - 2), 177)
            mapper.record = dict(observation_id="obs_%06d" % index, quality="RELIABLE",
                                 body=[*position, yaw], moved_m=.25, registration={"reference": index-1})
            return mapper.record
        mapper.update = update
        ep.mapper = mapper
        ep.observe()
        self.assertEqual(ep.step(["MOVE_FORWARD"] * 2)["status"], "RUNNING")
        reverse = ep.observe(actions=["TURN_LEFT"] * 12)[0]
        cue = {"source": "rgbd_vo", "prior_travel_bearing_deg": -168.0}
        self.assertEqual(reverse["route_context"], cue)
        reviewed = ep.step(["MOVE_FORWARD"])
        self.assertEqual(reviewed["executed"], ["MOVE_FORWARD"])
        self.assertEqual(reviewed["route_context"], cue)
        mapper.record["quality"] = "LOST"
        self.assertEqual(ep._route_context(), dict(commanded_turn_from_prior_deg=-180,
                                                   source="turn_history", pose="LOST"))
        mapper.record.update(quality="RELIABLE", observation_id="stale")
        self.assertNotIn("prior_travel_bearing_deg", ep._route_context())

    def test_low_depth_view_suppresses_cue_only_until_first_forward_step(self):
        env = FakeHabitat()
        agent = CodexEpisode(env, camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "low_view")
        close = env.image()
        close["depth"].fill(0.2)
        with patch.object(env, "get_observations_at", return_value=close):
            info, _, _ = agent.observe()
        self.assertTrue(info["look_down_for_clearance"])

        low, _, depth = agent.observe(actions=["LOOK_DOWN"])
        self.assertLess(low["pitch_deg"], 0)
        self.assertIsNotNone(depth)
        with patch.object(env, "image", return_value=close):
            level, _, depth = agent.observe(actions=["LOOK_UP"])
        self.assertEqual(level["pitch_deg"], 0)
        self.assertIsNotNone(depth)
        self.assertNotIn("look_down_for_clearance", level)
        self.assertEqual(agent.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
        with patch.object(env, "get_observations_at", return_value=close):
            info, _, _ = agent.observe()
        self.assertTrue(info["look_down_for_clearance"])

    def test_stall_directions_are_relative_and_reset_after_visual_change(self):
        agent = CodexEpisode(FakeHabitat(), camera(), "1", "test", 128,
                             Path(self.tempdir.name) / "stallhistory")
        original = agent.env.image()
        def blocked(action):
            agent.env.actions.append(action)
            return original, 0., action == "STOP", {}
        with patch.object(agent.env, "step", side_effect=blocked), \
             patch.object(agent.env, "get_observations_at", return_value=original):
            first = agent.step(["MOVE_FORWARD"] * 3)
            self.assertEqual(first["status"], "NO_VISUAL_PROGRESS")
            self.assertEqual(first["motion_hint"]["recent_stall_directions_deg"], [0])
            turned = agent.observe(actions=["TURN_RIGHT", "TURN_RIGHT"])[0]
            self.assertEqual(turned["motion_hint"]["recent_stall_directions_deg"], [-30])
            agent.observe()
            second = agent.step(["MOVE_FORWARD"] * 2)
            self.assertEqual(second["status"], "NO_VISUAL_PROGRESS")
            self.assertEqual(second["motion_hint"]["recent_stall_directions_deg"],
                             [-30, 0])
        # Review the view before moving again after the detected stall.
        agent.observe()
        cleared = agent.step(["MOVE_FORWARD"])
        self.assertEqual(cleared["status"], "RUNNING")
        self.assertNotIn("motion_hint", cleared)
        self.assertEqual(len(agent.actions), 5)

    def test_missing_step_evidence_is_advisory_and_specific_to_the_view(self):
        ep = self.controller
        geom = Mock(pitch_deg=0, fx=8)
        geom.unresolved_step_region.return_value = None
        self.assertIsNone(ep._step_inspection(geom, check_below=False))
        self.assertEqual(ep._step_inspection(geom)["region"], "below_level_view")
        geom.unresolved_step_region.return_value = "left_edge"
        geom.near_surface_at_lower_edge.return_value = False
        self.assertEqual(ep._step_inspection(geom),dict(region="left_edge",action="inspect_indicated_region"))
        geom.near_surface_at_lower_edge.return_value = True
        self.assertEqual(ep._step_inspection(geom)["action"],"inspect_low_rgbd")
        ep._low_view_depth = (-30, np.zeros((12,16)))
        self.assertEqual(ep._step_inspection(geom)["action"],"inspect_from_new_heading")
        geom.unresolved_step_region.return_value = None
        ep._low_step_covered = True
        self.assertIsNone(ep._step_inspection(geom))
        geom.pitch_deg = -30
        self.assertIsNone(ep._step_inspection(geom, "right_edge"))

    def test_measured_stall_survives_in_place_inspection_only(self):
        ep = self.controller
        ep.actions = ["TURN_LEFT"] * 19
        ep.spatial_mode = "active"
        ep.mapper = SimpleNamespace(record=dict(observation_id=ep.current_id, measured_path_m=.01,
                                    quality="RELIABLE", body=[0., 0., 30.]))
        ep._recent_stalls = [(0, 0., (np.zeros(2), 15., 0., np.zeros(2), None))]
        self.assertEqual(ep._motion_hint(())["recent_stall_directions_deg"], [-15.])
        self.assertNotIn("similar_stalled_approach", ep._motion_hint(()))
        self.assertIn("similar_stalled_approach", ep._motion_hint((), live_risk=True))
        self.assertEqual(ep._motion_hint((), historical_risk=True)["similar_stalled_approach"], "inspect_stalled_sweep")
        ep.mapper.record["body"][2] = 56.
        ep.mapper.record["body"][0] = .08
        self.assertNotIn("similar_stalled_approach", ep._motion_hint((), live_risk=True))
        ep.mapper.record["body"][0] = 0.
        ep.mapper.record["body"][2] = 180.
        self.assertIsNone(ep._motion_hint(()))
        ep.mapper.record["body"][2] = 30.
        ep.mapper.record["body"][0] = .25
        self.assertIsNone(ep._motion_hint(()))
        ep.mapper.record["body"][0] = 0.
        ep.mapper.record["measured_path_m"] = .25
        self.assertIsNone(ep._motion_hint(()))
        ep.mapper.record["quality"] = "LOST"
        self.assertIsNone(ep._motion_hint(()))

    def test_clean_forward_retires_only_a_traversed_failed_route(self):
        ep = self.controller
        ep.spatial_mode = "active"
        origin = np.zeros(2)
        mapper = SimpleNamespace(record={},summary=lambda:None)
        def update(rgb,depth,index,stamp):
            mapper.record = dict(observation_id="obs_%06d"%index, quality="RELIABLE",
                                 body=[0.,.25*len(self.env.actions),0.], cell_m=.05,
                                 moved_m=.25, base_elevation_m=0., measured_path_m=.25*len(self.env.actions),
                                 registration={"reference":index-1}, front={"step_state":"UNKNOWN"})
            return mapper.record
        ep.mapper = mapper
        mapper.update = update
        ep.observe()
        ep._recent_stalls = [(0,0.,(origin,90.,0.,origin,0.)),(1,0.,(origin,0.,0.,origin,0.))]
        interruption,progress = ep._atomic("MOVE_FORWARD","test","codex")
        self.assertIsNone(interruption)
        self.assertAlmostEqual(progress,.25)
        self.assertEqual([stall[0] for stall in ep._recent_stalls],[0])

    def test_motion_only_retry_uses_untraveled_sweep_and_same_floor_on_return(self):
        ep = self.controller
        ep.spatial_mode = "active"
        ep.actions = ["MOVE_FORWARD", "TURN_RIGHT"]
        ep._recent_stalls = [(0,0.,(np.array([0.,.03]),0.,.03,np.zeros(2),.1))]
        record = dict(observation_id=ep.current_id, measured_path_m=.80, base_elevation_m=.1,
                      quality="RELIABLE", body=[0.,.03,15.], cell_m=.05)
        ep.mapper = SimpleNamespace(record=record)
        def check():
            return (ep._motion_hint((),latest_only=True) or {})
        self.assertEqual(check()["last_local_motion_m"],dict(forward=.03,right=0.))
        record["body"][2] = 90.
        self.assertNotIn("similar_stalled_approach",check())
        record["body"] = [.22,.03,0.]
        self.assertNotIn("similar_stalled_approach",check())
        record["body"] = [0.,.03,0.]
        record["base_elevation_m"] = .30
        self.assertNotIn("similar_stalled_approach",check())
        record["base_elevation_m"] = .1
        record["map_consistency"] = {"state":"CONFLICT"}
        self.assertNotIn("similar_stalled_approach",check())
        record.pop("map_consistency")
        ep.actions.extend(["TURN_LEFT"]*17)
        self.assertNotIn("similar_stalled_approach",check())

    def test_overlapping_stall_uses_pictured_flank_without_promoting_history(self):
        ep = self.controller
        ep.spatial_mode = "active"
        ep.mapper = SimpleNamespace(record=dict(observation_id=ep.current_id, measured_path_m=0.,
                                    quality="RELIABLE", body=[0., 0., 0.]), summary=lambda: None)
        ep._recent_stalls = [(0, 0., (np.zeros(2), 0., 0., np.zeros(2), None))]
        ep.current.depth[4:9, 9:12] = .2
        hint = ep._observation_payload()[0]["motion_hint"]
        self.assertLess(hint["current_sweep_gap_m"]["right_edge"], 0.)
        ep.current.depth[:] = 1.
        ep.mapper.record["front"] = dict(step_state="BLOCKED", first_contact_kind="occupancy",
                                         obstacle_source="history")
        hint = ep._observation_payload()[0]["motion_hint"]
        self.assertEqual(hint["similar_stalled_approach"], "inspect_stalled_sweep")
        self.assertNotIn("current_sweep_gap_m", hint)

    def test_measured_stall_pauses_overlapping_sweep_once_per_failed_advance(self):
        ep = self.controller
        ep.spatial_mode = "active"
        mapper = SimpleNamespace(record={}, summary=lambda: None)
        def update(rgb, depth, index, stamp):
            mapper.record = dict(observation_id="obs_%06d" % index, measured_path_m=0.,
                                 quality="RELIABLE", body=[0., 0., 0.], moved_m=0.,
                                 registration=dict(reference=index-1),
                                 front=dict(step_state="BLOCKED", obstacle_source="history"))
            return mapper.record
        mapper.update = update
        ep.mapper = mapper
        ep.observe()
        ep._recent_stalls = [(0, 0., (np.zeros(2), 0., 0., np.zeros(2), None))]
        ep.actions.append("MOVE_FORWARD")
        reply, rgb, depth = ep.step(["MOVE_FORWARD", "MOVE_FORWARD"], return_view=True)
        self.assertEqual(reply["status"], "REVIEW_STALLED_SWEEP")
        self.assertEqual((reply["executed"], reply["skipped_count"]), ([], 2))
        self.assertTrue(rgb and depth)
        self.assertGreater(reply["motion_hint"]["next_sweep_overlapping"], .9)
        self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
        self.assertEqual(ep.step(["MOVE_FORWARD"])["status"], "REOBSERVE_FORWARD")

    def test_stall_review_uses_refreshed_frame_and_requires_continuous_registration(self):
        for case in ("unknown", "relocalized", "lost", "verified_loop"):
            with self.subTest(case=case):
                ep = CodexEpisode(FakeHabitat(), camera(), "1", "test", 4,
                                  Path(self.tempdir.name) / case)
                ep.spatial_mode = "active"
                mapper = SimpleNamespace(record={}, summary=lambda: None)
                def update(rgb, depth, index, stamp):
                    current = index > 1
                    mapper.record = dict(observation_id="obs_%06d" % index, measured_path_m=0.,
                                         quality="LOST" if current and case == "lost" else "RELIABLE",
                                         body=[0., 0., 0.], moved_m=0.,
                                         registration=dict(reference=index-1),
                                         front=dict(step_state="BLOCKED", obstacle_source="history"))
                    if current and case == "unknown":
                        mapper.record["front"] = dict(step_state="UNKNOWN")
                    if current and case in ("relocalized", "verified_loop"):
                        mapper.record["registration"]["matched_key"] = 0
                        mapper.record["registration"]["adjacent_sweep_agrees"] = case == "verified_loop"
                        mapper.record["front"]["sweep_contact_m"] = .05
                    return mapper.record
                mapper.update = update
                ep.mapper = mapper
                ep.observe()
                ep._recent_stalls = [(0, 0., (np.zeros(2), 0., 0., np.zeros(2), None))]
                ep.actions.append("MOVE_FORWARD")
                reply = ep.step(["MOVE_FORWARD"])
                if case == "unknown":
                    self.assertEqual(reply["status"], "REVIEW_STALLED_SWEEP")
                    self.assertEqual(reply["motion_hint"]["similar_stalled_approach"], "change_approach_position")
                    self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
                    continue
                if case == "verified_loop":
                    self.assertEqual(reply["status"], "REVIEW_STALLED_SWEEP")
                    self.assertEqual(ep.step(["MOVE_FORWARD"])["status"], "REVIEW_STALLED_SWEEP")
                    with patch.object(Geometry, "sweep_base_inspection", return_value=None):
                        self.assertEqual(ep.step(["MOVE_FORWARD"])["executed"], ["MOVE_FORWARD"])
                    continue
                self.assertEqual(reply["executed"], ["MOVE_FORWARD"])
                self.assertIsNone(ep._reviewed_stall)

    def test_map_inspection_requires_a_measured_stall_or_mapped_tread(self):
        ep = self.controller
        g = MagicMock()
        g.sweep_base_inspection.return_value = dict(region="lower_left", action="inspect_low_rgbd")
        history = dict(evidence="historical_occupancy", sweep_region="left")
        self.assertIsNone(ep._mapped_step_inspection(g, history, None))
        self.assertIsNone(ep._mapped_step_inspection(g, history, {"recent_stall_directions_deg": [0]}))
        self.assertTrue(ep._mapped_step_inspection(g, history, {"similar_stalled_approach": "inspect_stalled_sweep"}))
        g.sweep_base_inspection.assert_called_once_with("left", None, support=False)
        g.sweep_base_inspection.return_value = None
        self.assertIsNone(ep._mapped_step_inspection(g, dict(evidence="mapped_height_edge"), None))
        g.sweep_base_inspection.assert_called_with("center", None, support=True)

    def test_tiny_normal_actions_do_not_add_motion_hint_or_change_export(self):
        first = self.controller.observe(actions=["TURN_LEFT"])[0]
        self.assertNotIn("motion_hint", first)
        self.controller.observe()
        last = self.controller.step(["MOVE_FORWARD"] * 2)
        self.assertEqual(last["executed"], ["MOVE_FORWARD", "MOVE_FORWARD", "STOP"])
        self.assertNotIn("motion_hint", last)
        self.assertEqual(self.env.actions,
                         ["TURN_LEFT", "MOVE_FORWARD", "MOVE_FORWARD", "STOP"])

    def test_ordered_batch_and_reserved_stop_produce_legal_export(self):
        self.controller.observe(actions=["TURN_LEFT"])
        self.controller.observe()
        first = self.controller.step(["MOVE_FORWARD"])
        self.assertEqual(first["status"], "RUNNING")
        self.assertEqual(first["executed"], ["MOVE_FORWARD"])
        second = self.controller.step(["MOVE_FORWARD"])
        self.assertEqual(second["executed"], ["MOVE_FORWARD", "STOP"])
        self.assertTrue(second["done"])
        self.assertEqual(self.env.actions,
                         ["TURN_LEFT", "MOVE_FORWARD", "MOVE_FORWARD", "STOP"])
        result = json.loads((self.controller.directory / "result.json").read_text())
        self.assertEqual(result["row"]["actions"], self.env.actions)
        self.assertEqual(len((self.controller.directory / "steps.jsonl")
                             .read_text().splitlines()), 4)
        self.assertTrue(json.loads((self.controller.directory /
                                    "summary.json").read_text())["completed"])
        diagnostic = json.loads((Path(self.tempdir.name) /
                                 "test.diagnostic.json").read_text())
        self.assertEqual(diagnostic["format_version"], 1)
        self.assertEqual(diagnostic["split"], "test")
        self.assertEqual(diagnostic["episodes"][0]["actions"], self.env.actions)

    def test_explicit_stop_and_reject_invalid_batch(self):
        failed = self.controller.step(["STOP", "TURN_LEFT"])
        self.assertEqual(failed["status"], "TOOL_ERROR")
        self.assertFalse(self.env.actions)
        stopped = self.controller.step(["STOP"])
        self.assertEqual(stopped["status"], "DONE")
        self.assertEqual(self.env.actions, ["STOP"])
        self.assertEqual(self.controller.step(["MOVE_FORWARD"])["status"],
                         "ALREADY_DONE")

    def test_closed_without_stop_is_not_a_valid_submission(self):
        self.controller.step(["MOVE_FORWARD"])
        self.controller.finish()
        self.assertFalse((self.controller.directory / "result.json").exists())
        summary = json.loads((self.controller.directory / "summary.json").read_text())
        self.assertFalse(summary["completed"])
        self.assertEqual(summary["stop_reason"], "session_ended_without_stop")

    def test_mcp_stdio_protocol_includes_image_and_tool_receipt(self):
        payloads = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "observe", "arguments": {"include_depth": True}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
             "params": {"name": "step", "arguments": {"actions": ["STOP"]}}},
        ]
        wire_in = io.StringIO("\n".join(json.dumps(row) for row in payloads) + "\n")
        wire_out = io.StringIO()
        with patch("havln_agent.codex_episode.read_current_observation",
                   side_effect=lambda env, cam, instruction:
                   adapt_observation(env.image(), cam)):
            MCPServer(self.controller, reader=wire_in, writer=wire_out).serve()
        replies = [json.loads(line) for line in wire_out.getvalue().splitlines()]
        self.assertEqual([row["id"] for row in replies], [1, 2, 3, 4])
        observe = replies[1]["result"]["tools"][0]
        self.assertEqual(observe["name"], "observe")
        self.assertEqual(set(observe["inputSchema"]["properties"]), {"actions", "evidence", "evidence_point", "route_next"})
        self.assertEqual(set(observe["inputSchema"]["properties"]["actions"]["items"]["enum"]),
                         {"TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN"})
        step_schema = replies[1]["result"]["tools"][1]["inputSchema"]
        self.assertEqual(set(step_schema["properties"]["actions"]["items"]["enum"]), {"MOVE_FORWARD", "STOP"})
        content = replies[2]["result"]["content"]
        self.assertEqual([p["type"] for p in content], ["text", "image", "image"])
        self.assertEqual([p["mimeType"] for p in content[1:]], ["image/png", "image/png"])
        self.assertEqual(json.loads(content[0]["text"])["depth_reason"], "requested")
        self.assertEqual(replies[3]["result"]["isError"], False)
        self.assertEqual(self.env.actions, ["STOP"])

    def test_codex_cli_events_are_viewable_and_archived_without_faking_order(self):
        self.controller.step(["STOP"])
        codex_dir = self.controller.directory / "codex"
        codex_dir.mkdir()
        events = [{"type": "thread.started", "thread_id": "fresh-session"},
                  {"type": "item.started", "item": {"type": "mcp_tool_call",
                   "name": "havln.observe", "id": "call-1"}},
                  {"type": "item.completed", "item": {"type": "agent_message",
                   "text": "I see the stairs.", "id": "out-1"}}]
        with (codex_dir / "codex_events.jsonl").open("w") as handle:
            for row in events:
                handle.write(json.dumps(row) + "\n")
        (codex_dir / "prompt.txt").write_text("One episode, new session.")
        (codex_dir / "run_status.json").write_text(json.dumps({
            "codex_exit_code": 0, "export_valid": True}))
        source = ReplaySource(self.tempdir.name)
        replay = EpisodeReplay(source, "test-1")
        overview = replay.overview()
        self.assertTrue(overview["codex_independent_timeline"])
        self.assertEqual(overview["counts"]["codex"], 3)
        self.assertEqual(overview["codex_prompt"], "One episode, new session.")
        self.assertEqual(overview["codex_run_status"]["codex_exit_code"], 0)
        self.assertEqual(overview["events"][-1]["kind"], "codex")
        self.assertEqual(replay.detail(len(overview["events"])-1)["record"], events[-1])

        archive = Path(self.tempdir.name) / "replay.zip"
        pack(self.tempdir.name, archive, frames="all")
        zipped = ReplaySource(archive)
        zipped_view = EpisodeReplay(zipped, "test-1")
        self.assertEqual(zipped_view.overview()["counts"]["codex"], 3)
        self.assertEqual(zipped_view.frame("obs_000000")[:8],
                         bytes([137, 80, 78, 71, 13, 10, 26, 10]))
        zipped.zip.close()

    def test_verified_codex_observe_has_true_image_and_step_has_exact_before_after(self):
        with patch("havln_agent.codex_episode.read_current_observation",
                   side_effect=lambda env, cam, instruction:
                   adapt_observation(env.image(), cam)):
            received, _, _ = self.controller.observe(include_depth=True)
        self.controller.step(["STOP"])
        folder = self.controller.directory / "codex"
        folder.mkdir()
        events = [
            {"type": "thread.started"},
            {"type": "item.started", "item": {
                "type": "mcp_tool_call", "id": "item_observe",
                "server": "havln", "tool": "observe", "arguments": {"include_depth": True}}},
            {"type": "item.completed", "item": {
                "type": "mcp_tool_call", "id": "item_observe",
                "server": "havln", "tool": "observe", "arguments": {"include_depth": True},
                "result": {"content": [
                    {"type": "text", "text": "observation details"},
                    {"type": "image", "mimeType": "image/png",
                     "data": "raw-encoded-image-data"},
                    {"type": "image", "mimeType": "image/png",
                     "data": "raw-encoded-depth-data"}]}}},
            {"type": "item.started", "item": {
                "type": "mcp_tool_call", "id": "item_step",
                "server": "havln", "tool": "step",
                "arguments": {"actions": ["STOP"]}}},
            {"type": "item.completed", "item": {
                "type": "mcp_tool_call", "id": "item_step",
                "server": "havln", "tool": "step",
                "arguments": {"actions": ["STOP"]}}},
        ]
        raw_path = folder / "codex_events.jsonl"
        raw_path.write_text("".join(json.dumps(row) + "\n" for row in events))
        view = EpisodeReplay(ReplaySource(self.tempdir.name), "test-1")
        items = [row for row in view.overview()["events"]
                 if row["kind"] == "codex"]
        self.assertNotIn("observation_id", items[1])
        self.assertEqual(items[2]["observation_id"],
                         received["observation_id"])
        self.assertEqual(items[2]["linked_tool"], "observe")
        self.assertTrue(items[2]["depth_sent"])
        self.assertEqual(items[3]["observation_id"],
                         received["observation_id"])
        self.assertEqual(items[4]["after_id"], "obs_000002")
        self.assertEqual(view.frame(received["observation_id"])[:8],
                         bytes([137, 80, 78, 71, 13, 10, 26, 10]))
        result = view.detail(view.habitat_event_count + 2)["record"]
        image = result["item"]["result"]["content"][1]
        self.assertTrue(image["data_omitted_from_viewer"])
        self.assertNotIn("data", image)
        self.assertIn("raw-encoded-image-data", raw_path.read_text())

    def test_replay_links_model_seen_turn_frame_only_on_completion(self):
        self.controller.max_steps = 32
        server = MCPServer(self.controller)
        events = []
        for i in range(6):
            args = {"actions": ["TURN_LEFT"]}
            reply = server._dispatch("tools/call", {"name": "observe", "arguments": args})
            ident = json.loads(reply["content"][0]["text"])["observation_id"]
            item = dict(type="mcp_tool_call", id=str(i), server="havln", tool="observe", arguments=args)
            events.extend([dict(type="item.started", item=item), dict(type="item.completed", item=item)])
            if i == 3:
                middle = ident
        self.controller.step(["STOP"])
        folder = self.controller.directory / "codex"
        folder.mkdir()
        (folder / "codex_events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
        view = EpisodeReplay(ReplaySource(self.tempdir.name), "test-1")
        linked = [row for row in view.overview()["events"] if row["kind"] == "codex"]
        self.assertNotIn("returned_observation_id", linked[6])
        self.assertNotIn("after_id", linked[6])
        self.assertNotIn("observation_id", linked[6])
        self.assertEqual(linked[7]["observation_id"], middle)
        self.assertTrue(linked[7]["depth_sent"])
        self.assertIn(middle, select_frames(self.controller.directory, 1000))

    def test_codex_image_link_fails_closed_on_mismatched_action_arguments(self):
        self.controller.step(["STOP"])
        folder = self.controller.directory / "codex"
        folder.mkdir()
        (folder / "codex_events.jsonl").write_text(json.dumps({
            "type": "item.started", "item": {
                "type": "mcp_tool_call", "id": "wrong",
                "server": "havln", "tool": "step",
                "arguments": {"actions": ["MOVE_FORWARD"]}}}) + "\n")
        view = EpisodeReplay(ReplaySource(self.tempdir.name), "test-1")
        event = view.overview()["events"][-1]
        self.assertNotIn("observation_id", event)
        self.assertNotIn("after_id", event)
        self.assertNotIn("linked_tool", event)

    def test_codex_event_summary_and_read_only_preflight(self):
        events = Path(self.tempdir.name) / "events.jsonl"
        events.write_text('{"type":"thread.started"}\n'
                          '{"type":"turn.completed"}\n'
                          '{"type":"turn.completed"}\n'
                          'not-json\n')
        summary = summarize_codex_events(events)
        self.assertEqual(summary["events_by_type"]["turn.completed"], 2)
        self.assertEqual(summary["malformed_events"], 1)
        args = SimpleNamespace(codex_bin="codex", docker_bin="docker",
                               container="havln-cma", episode_id=1)
        with patch("scripts.run_codex_episode.subprocess.run",
                   return_value=SimpleNamespace(returncode=0,
                      stdout="ready", stderr="")) as run:
            self.assertEqual(preflight(args, "test"), 0)
            self.assertEqual(run.call_count, 6)
            self.assertTrue(any("codex_episode" in str(c.args)
                                for c in run.call_args_list))

    def test_mcp_import_probe_uses_container_python_and_reports_traceback(self):
        args = SimpleNamespace(docker_bin="docker", container="havln-cma")
        with patch("scripts.run_codex_episode.subprocess.run",
                   return_value=SimpleNamespace(
                       returncode=0,
                       stdout="MCP controller import OK, Python 3.8.18\\n",
                       stderr="")) as run:
            self.assertIn("3.8.18", require_mcp_runtime(args))
        command = run.call_args.args[0]
        self.assertEqual(command[:6],
                         ["docker", "exec", "-w", "/toolkit",
                          "havln-cma", "python"])
        self.assertEqual(command[6], "-c")
        self.assertIn("from havln_agent.codex_episode import CodexEpisode",
                      command[-1])
        with patch("scripts.run_codex_episode.subprocess.run",
                   return_value=SimpleNamespace(
                       returncode=1, stdout="",
                       stderr="Traceback: incompatible dependency\\n")):
            with self.assertRaisesRegex(RuntimeError,
                                        "incompatible dependency"):
                require_mcp_runtime(args)

    def test_post_action_capture_fault_preserves_real_action_and_fails_closed(self):
        env = FakeHabitat()
        agent = CodexEpisode(env, camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "capture_error")
        save = agent._save

        def fail_after_action(observation):
            if env.actions:
                raise OSError("simulated disk error")
            return save(observation)

        with patch.object(agent, "_save", side_effect=fail_after_action):
            reply = agent.step(["MOVE_FORWARD", "MOVE_FORWARD"])
        self.assertEqual(reply["status"], "TOOL_ERROR")
        self.assertEqual(reply["executed"], ["MOVE_FORWARD"])
        self.assertEqual(reply["skipped_count"], 1)
        self.assertEqual(reply["executed_actions"], 1)
        self.assertTrue(reply["done"])
        self.assertEqual(reply["reason"], "post_action_processing_exception")
        self.assertEqual(agent.actions, env.actions)
        row = json.loads((agent.directory / "steps.jsonl").read_text().splitlines()[0])
        self.assertEqual(row["action"], "MOVE_FORWARD")
        self.assertIsNone(row["post_file"])
        self.assertIn("simulated disk error", row["post_action_error"])
        self.assertFalse((agent.directory / "result.json").exists())
        self.assertTrue((agent.directory / "failure.json").exists())

    def test_post_stop_capture_failure_must_not_export_false_success(self):
        env = FakeHabitat()
        agent = CodexEpisode(env, camera(), "1", "test", 32,
                             Path(self.tempdir.name) / "stop_capture_error")
        with patch.object(agent, "_save",
                          side_effect=OSError("simulated STOP capture error")):
            reply = agent.step(["STOP"])
        self.assertEqual(reply["status"], "TOOL_ERROR")
        self.assertEqual(reply["executed"], ["STOP"])
        self.assertEqual(agent.actions, env.actions)
        self.assertTrue(reply["done"])
        self.assertFalse((agent.directory / "result.json").exists())
        summary = json.loads((agent.directory / "summary.json").read_text())
        self.assertFalse(summary["completed"])
        self.assertEqual(summary["stop_reason"],
                         "post_action_processing_exception")

    def test_codex_wall_time_limit_terminates_stalled_process(self):
        output = Path(self.tempdir.name) / "stdout.log"
        errors = Path(self.tempdir.name) / "stderr.log"
        with output.open("w") as out, errors.open("w") as err:
            status = run_codex_cli(
                [sys.executable, "-c", "import time;time.sleep(20)"],
                self.tempdir.name, out, err, 0.2)
        self.assertEqual(status, 124)
        self.assertIn("exceeded wall-time limit", errors.read_text())

    def test_ctrl_c_also_terminates_codex_and_preserves_cleanup_path(self):
        process = SimpleNamespace(pid=12345,
                                  wait=Mock(side_effect=[KeyboardInterrupt(), 0]))
        manager = MagicMock()
        manager.__enter__.return_value = process
        stderr = io.StringIO()
        with patch("scripts.run_codex_episode.subprocess.Popen",
                   return_value=manager), \
             patch("scripts.run_codex_episode.os.killpg") as kill:
            code = run_codex_cli(["codex", "exec"], self.tempdir.name,
                                 io.StringIO(), stderr, 120)
        self.assertEqual(code, 130)
        self.assertIn("interrupted by user", stderr.getvalue())
        kill.assert_called_once()

    def test_habitat_execution_exception_is_terminal_and_not_exported(self):
        with patch.object(self.env, "step", side_effect=RuntimeError("sim failure")):
            result = self.controller.step(["MOVE_FORWARD"])
        self.assertEqual(result["status"], "TOOL_ERROR")
        self.assertTrue(result["done"])
        self.assertEqual(result["reason"], "habitat_action_exception")
        self.assertFalse((self.controller.directory / "result.json").exists())
        self.assertTrue((self.controller.directory / "failure.json").exists())

    def test_single_output_auto_archive_commands(self):
        args = SimpleNamespace(docker_bin="docker", container="havln-cma",
                               output_dir="/workspace/agent-runs/codex-one",
                               archive_frames="critical")
        staged = Path(self.tempdir.name) / "codex"
        staged.mkdir()
        (staged / "run_status.json").write_text('{"export_valid":false}')
        trace = args.output_dir + "/traces/test-1"
        with patch("scripts.run_codex_episode.subprocess.run") as run:
            collect_codex_audit(args, staged, True, trace)
            calls = [c.args[0] for c in run.call_args_list]
            self.assertEqual(calls[0][-2:], ["-p", trace])
            self.assertEqual(calls[1][-1], "havln-cma:" + trace)
            self.assertEqual(calls[2][-1],
                             "havln-cma:" + args.output_dir + "/run_status.json")
            run.reset_mock()
            collect_codex_audit(args, staged, False, trace)
            calls = [c.args[0] for c in run.call_args_list]
            self.assertEqual(calls[1][-1], "havln-cma:" + args.output_dir)
        with patch("scripts.run_codex_episode.subprocess.run",
                   return_value=SimpleNamespace(
                       stdout="Archived\nCODEX_ARCHIVE_PATH=/workspace/agent-runs/diagnostic-archives/codex-one-20261118T123456Z-diagnostic.zip\n")
                   ) as run:
            archive = archive_codex_run(args)
            self.assertEqual(
                archive,
                "/workspace/agent-runs/diagnostic-archives/codex-one-20261118T123456Z-diagnostic.zip")
            cmd = run.call_args.args[0]
            self.assertIn("from havln_agent.export import auto_archive",
                          cmd[cmd.index("-c") + 1])
            self.assertEqual(cmd[-2:], [args.output_dir, "critical"])
            args.archive_frames = "auto"
            archive_codex_run(args)
            self.assertEqual(run.call_args.args[0][-1], "all")

    def test_refuse_existing_container_output_before_inference(self):
        args = SimpleNamespace(docker_bin="docker", container="havln-cma",
                               output_dir="/workspace/agent-runs/already-there")
        with patch("scripts.run_codex_episode.subprocess.run",
                   return_value=SimpleNamespace(returncode=0, stderr="")):
            with self.assertRaisesRegex(ValueError, "already exists"):
                require_fresh_container_output(args)
        with patch("scripts.run_codex_episode.subprocess.run",
                   return_value=SimpleNamespace(returncode=1, stderr="")):
            require_fresh_container_output(args)

    def test_archive_startup_failure_with_no_habitat_trace(self):
        root = Path(self.tempdir.name) / "failed-run"
        codex = root / "codex"
        codex.mkdir(parents=True)
        (codex / "codex_events.jsonl").write_text(
            '{"type":"turn.failed","message":"MCP could not start"}\n')
        (codex / "codex_stderr.log").write_text("Connection failed")
        (root / "run_status.json").write_text('{"success":false}\n')
        archive = root / "diagnostic.zip"
        pack(root, archive, frames="critical", allow_empty=True)
        with ZipFile(archive) as zipped:
            names = set(zipped.namelist())
            self.assertIn("failed-run/codex/codex_events.jsonl", names)
            self.assertIn("failed-run/codex/codex_stderr.log", names)
            self.assertIn("failed-run/run_status.json", names)
            self.assertIn("failed-run/diagnostic_manifest.json", names)

    def test_critical_archive_includes_every_model_observed_frame(self):
        root = Path(self.tempdir.name) / "observed-run"
        agent = CodexEpisode(self.env, camera(), "1", "test", 100, root)
        agent.observe(actions=["TURN_LEFT"] * 10)
        with patch("havln_agent.codex_episode.read_current_observation",
                   side_effect=lambda env, cam, instruction:
                   adapt_observation(env.image(), cam)):
            info, _, _ = agent.observe()
        agent.observe(actions=["TURN_LEFT"] * 20)
        agent.finish()
        archive = root / "diagnostic.zip"
        pack(root, archive, frames="critical")
        source = ReplaySource(archive)
        self.addCleanup(source.zip.close)
        archived = EpisodeReplay(source, "test-1")
        original = EpisodeReplay(ReplaySource(root), "test-1")
        for sensor in ("rgb", "depth"):
            self.assertEqual(archived.frame(info["observation_id"], sensor),
                             original.frame(info["observation_id"], sensor))

    def test_episode_instruction_is_loaded_from_dataset_once_before_codex(self):
        args = SimpleNamespace(docker_bin="docker", container="havln-cma",
                               data_root="/data/havln2", episode_id=103)
        with patch("scripts.run_codex_episode.subprocess.run",
                   return_value=SimpleNamespace(stdout='"Take the stairs left."')) as run:
            instruction = load_episode_instruction(args, "test")
        self.assertEqual(instruction, "Take the stairs left.")
        command = run.call_args.args[0]
        self.assertEqual(command[-3:], ["/data/havln2", "test", "103"])
        self.assertIn("gzip", command[7])
        self.assertIn("instruction_text", command[7])
        with patch("scripts.run_codex_episode.subprocess.run",
                   return_value=SimpleNamespace(stdout='""')):
            with self.assertRaisesRegex(ValueError, "empty"):
                load_episode_instruction(args, "test")

    def test_fresh_codex_command_uses_scoped_mcp_and_no_resume(self):
        args = SimpleNamespace(split=None, phase="phase2",
                               docker_bin="docker", container="havln-cma",
                               episode_id=1, max_steps=128, gpu_id=0, seed=0,
                               output_dir="/workspace/agent-runs/test-codex-1",
                               codex_bin="codex", reasoning_effort="medium",
                               model="gpt-6-astra")
        system_file = Path("/tmp/havln-codex-system-prompt.txt")
        cmd = build_command(args, Path("/tmp/last.txt"), system_file)
        self.assertIn('model_instructions_file="' + str(system_file) + '"', cmd)
        self.assertEqual(cmd[-1], START_PROMPT)
        self.assertNotIn("Go down the stairs.", cmd[-1])
        self.assertIn("sole navigation agent", PROMPT)
        self.assertIn("People can move between views", PROMPT)
        self.assertIn("Keep a safe gap", PROMPT)
        self.assertIn("keep moving when clear", PROMPT)
        self.assertIn("Follow landmarks in order", PROMPT)
        self.assertIn("turn toward the centre of the usable passage on the instructed route before the next forward", PROMPT)
        self.assertIn("unverified_side", PROMPT)
        self.assertIn("occluded_side", PROMPT)
        self.assertIn(
            "End a forward batch before the requested crossing or stopping position. Compare views one step at a time until the position first matches. "
            "At a plausible endpoint, check the required stopping position from your current stance. "
            "Once the final movement and position are confirmed, stop there even if optional scenery or activities differ. "
            "If asked to stop atop the final set of stairs, verify you have crossed that set and are on its "
            "top landing. An earlier landing is insufficient.", PROMPT.split("\n\n"))
        self.assertIn("magenta=invalid", PROMPT)
        self.assertIn("next unverified landmark", PROMPT)
        self.assertIn("motion_hint", PROMPT)
        self.assertIn("favor longer MOVE_FORWARD batches ending before turns, branches or counted landmarks", PROMPT)
        self.assertIn("Count repeated landmarks from the specified end", PROMPT)
        self.assertIn("person_box from current RGB", PROMPT)
        self.assertIn("take one MOVE_FORWARD, then inspect the returned frame", PROMPT)
        self.assertIn("resume the unfinished segment toward the next unverified landmark", PROMPT)
        self.assertIn("Never squeeze through to test the gap, even without a warning", PROMPT)
        self.assertIn("parallel to the furniture edge", PROMPT)
        self.assertIn("Do not cut diagonally across a doorway", PROMPT)
        self.assertIn("until the whole body has cleared the corner or door frame", PROMPT)
        self.assertIn("Both observe and step return RGB and matching Depth", PROMPT)
        self.assertNotIn("include_depth", PROMPT)
        self.assertIn("check both returned images at the new heading", PROMPT)
        self.assertIn("Check left and right clearance, the nearest corner, and the floor ahead", PROMPT)
        self.assertIn("LOOK_DOWN once and inspect the returned low RGB-D view", PROMPT)
        self.assertIn("Look down again only if it can reveal missing evidence", PROMPT)
        self.assertIn("Missing or invalid Depth leaves the affected clearance unknown", PROMPT)
        self.assertIn("matching LOOK_UP actions", PROMPT)
        self.assertIn("pass TURN/LOOK actions to observe", PROMPT)
        self.assertIn("short turn batches", PROMPT)
        self.assertIn("If ROUTE_RECHECK appears", PROMPT)
        self.assertIn("If forward_blocked_by_depth appears", PROMPT)
        self.assertIn("Do not repeatedly retry a stalled direction", PROMPT)
        self.assertIn("left/right at the place specified", PROMPT)
        self.assertIn("exec", cmd)
        self.assertNotIn("resume", cmd)
        self.assertIn("--json", cmd)
        self.assertIn("--ephemeral", cmd)
        self.assertIn("--ignore-user-config", cmd)
        self.assertIn('mcp_servers.havln.enabled_tools=["observe","step"]',
                      cmd)
        self.assertIn("mcp_servers.havln.supports_parallel_tool_calls=false", cmd)
        args_override = next(cmd[i + 1] for i, word in enumerate(cmd)
                             if word == "-c" and cmd[i + 1].startswith(
                                 "mcp_servers.havln.args="))
        self.assertIn("havln_mcp_server.py", args_override)
        self.assertIn("--episode-id", args_override)


if __name__ == "__main__":
    unittest.main()
