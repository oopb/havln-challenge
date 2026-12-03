"""One isolated, tool-driven HA-VLN episode. No scheduler or cloud API client.

The controller only owns public Habitat observations, atomic action receipts,
the action budget and durable diagnostics. A Codex/MCP adapter owns the agent
conversation; neither side imports the existing NavigationAgent.
"""
from dataclasses import asdict, replace
import base64
import io
import json
import logging
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image

from .habitat_adapter import read_current_observation, read_planar_pose
from .perception import Geometry, adapt_observation, depth_image_url
from .rgbd_map.annotations import anchor_note, relative_note, surface_sample, visible_notes
from .replay_capture import ReplayRecorder
from .submission_contract import atomic_json, check_rows
from .simulator_evaluation import SimulatorMetricCapture, publish_run_metrics


VIEW_ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN")
DEPTH_SEVERITY = {None: 0, "tight_clearance": 1, "margin_only": 2,
                  "sparse_overlap": 3, "approach_confirmed": 4, "narrowing_passage": 4,
                  "occluded_corner": 4, "likely_contact": 5}
REALIGN_PREDICTIONS = ("approach_confirmed", "narrowing_passage", "occluded_corner")
FORWARD_INTERRUPTION_FEEDBACK = {
    "FORWARD_BLOCKED": "Depth predicts contact on the next step. Use the returned view to choose a wider line.",
    "CHECK_LOW_CLEARANCE": "Safety margin only. Realign, or inspect the LOOK_DOWN view, then check the returned level view before one forward step.",
    "UNVERIFIED_CLEARANCE": "Depth cannot verify room on the indicated side. Inspect that area. If it remains uncertain, realign before advancing.",
    "REALIGN_FOR_CLEARANCE": "Leave more room on the tighter side. Realign and check the returned view before advancing.",
    "REOBSERVE_FORWARD": "Inspect the current view before continuing forward. Leave clearance and use one step near obstacles.",
    "REVIEW_STALLED_SWEEP": "Forward paused. The proposed step crosses the last measured stalled path. Choose a wider approach position, or verify that the obstruction has moved before retrying.",
    "REVIEW_DEPTH_WARNING": "Turn toward the centre of the usable passage. Check both flanks in the new RGB-D view before advancing.",
    "ROUTE_RECHECK": "Check the next landmark against your previous travel direction before continuing.",
    "MOTION_UNVERIFIED": "RGB-D could not verify displacement. Inspect the returned RGB-D for body-width clearance. If the near path is hidden, change view before advancing.",
    "LOW_FORWARD_PROGRESS": "The last forward action made little progress along its heading. Observe, then realign or reroute before trying again.",
    "SHORT_FORWARD_STEP": "The last step fell short. Check for a side slide or a person and choose a wider line if the same approach keeps falling short.",
    "SIDE_SLIDE": "The last step slid sideways. Check the flanks in the returned RGB-D. Choose a visibly wider line before retrying; slide direction alone does not locate the obstacle.",
    "ALIGN_BEFORE_ENTRY": "The straight approach crowds an opening edge. While outside, stage in front of the middle, turn parallel to the passage, and check the returned view before entering.",
    "REVISITED_APPROACH": "You have returned to an earlier approach. Verify the floor, ordered landmarks and intended branch before advancing.",
    "RESTORE_LEVEL": "Return the camera to level and inspect the returned view before moving forward.",
    "RECHECK_PERSON": "Inspect the indicated side and approach from a wider line, or observe again if the person moves clear.",
    "NO_VISUAL_PROGRESS": "MOVE_FORWARD left RGB unchanged; choose whether to turn or observe.",
}


class CodexEpisode:
    def __init__(self, env, camera, episode_id, split, max_steps, output_dir,
                 batch_mode=False, data_root=None, spatial_mode='off', spatial_settings=None, gpu_id=0):
        if type(max_steps) is not int or not 1 <= max_steps <= 500:
            raise ValueError("max_steps must be an integer in [1, 500]")
        if split not in ("test", "val_seen", "val_unseen"):
            raise ValueError("unknown evaluation split")
        if not str(episode_id).isdigit():
            raise ValueError("episode_id must be numeric")

        self.env, self.camera = env, camera
        self.episode_id, self.split = str(episode_id), split
        self.max_steps = max_steps
        self.batch_mode = batch_mode
        self.directory = Path(output_dir) / "traces" / (split + "-" + self.episode_id)
        if self.directory.exists():
            raise FileExistsError("Refusing to overwrite an existing Codex episode: " +
                                  str(self.directory))
        self.directory.mkdir(parents=True)
        (self.directory / "observations").mkdir()
        self.evaluator = SimulatorMetricCapture(
            self.directory, self.episode_id, split, data_root)
        self.replay = ReplayRecorder(self.directory, camera)
        self.actions = []
        self.started = time.monotonic()
        self.observation_count = 0
        self.tool_count = 0
        self.pitch_deg = 0.0
        # Tool hints use relative turns; the controller keeps robot pose local.
        self._heading_deg = 0.0
        self._last_observed_view = (self._heading_deg, self.pitch_deg)
        self._last_observed_step = None
        self._last_observed_id = None
        self.route_evidence = []
        self.last_crossing = None
        self.previous_crossing = None
        self._reported_history_crossing = None
        self.map_notes = []
        self._pictured_map = None
        self._view_needs_observe = False
        self._last_observed_risk = False
        self._last_observed_gaps = {}
        self._last_observed_opening = None
        self._previous_forward_blocked = False
        self._previous_forward_short = False
        self._slide_right_m = None
        self._slide_flank = None
        self._previous_lateral_m = None
        self._reported_forward_warning = None
        self._reported_person_warning = None
        self._junctions = []
        self._last_observed_edge = None
        self._passed_tight_edge = None
        self._passed_clipped_flanks = set()
        self._low_step_covered = False
        self._low_view_depth = None
        self._pre_intrusion_depth = None
        self._low_view_id = None
        self._last_terrain_report = None
        self._low_clear_flanks = set()
        self._low_blind_risk = None
        self._low_front_margin = {}
        self._forward_run_heading = 0.0
        self._forward_run_length = 0
        self._route_recheck_steps = 0
        self._forward_run_yaw = None
        self._recheck_heading = None
        self._recheck_yaw = None
        self._turn_total_deg = 0.0
        self._turn_net_deg = 0.0
        self._recent_stalls = []
        self._reviewed_stall = None
        self._stall_frames = None
        self._local_stall_motion = None
        self._stalled_heading = None
        # Flag the first clearance inspection for each stalled approach.
        self._stall_depth_pending = False
        self._stall_depth_used = False
        self.done = False
        self.end_reason = None
        self.finalized = False

        self.spatial_mode = spatial_mode
        self.mapper = None
        self.map_error = None
        self.last_spatial_summary = None
        if spatial_mode in ("passive", "active"):
            try:
                from .rgbd_map.memory import SpatialMemory
                self.mapper = SpatialMemory(camera, spatial_settings, gpu_id)
            except Exception as error:
                self.map_error = str(error)[:180]

        raw = self.env.reset()
        self.evaluator.reset(self.env)
        if str(self.env.current_episode.episode_id) != self.episode_id:
            raise ValueError("Habitat reset selected the wrong episode")
        self.current = adapt_observation(raw, camera)
        expected = self.env.current_episode.instruction.instruction_text
        if self.current.instruction != expected:
            raise ValueError("Instruction sensor disagrees with episode metadata")
        self.instruction = expected
        self.current_id = self._save(self.current)
        atomic_json(self.directory / "episode.json", {
            "episode_id": self.episode_id,
            "split": split,
            "instruction": self.instruction,
            "architecture": "codex_mcp_v1",
            "camera": asdict(camera),
            "max_steps": max_steps,
            **({"spatial_mode": spatial_mode, "spatial_settings": spatial_settings} if spatial_mode != "off" else {}),
        })

    def _append(self, filename, row):
        with (self.directory / filename).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def _save(self, observation, action=None):
        identifier = "obs_%06d" % self.observation_count
        self.observation_count += 1
        np.savez_compressed(self.directory / "observations" / (identifier + ".npz"),
                            rgb=observation.rgb, depth=observation.depth,
                            pitch_deg=observation.pitch_deg)
        self.replay.observation(identifier)
        if self.mapper is not None:
            try:
                row = self.mapper.update(observation.rgb, observation.depth, self.observation_count-1,
                                         observation.captured_at)
                if row is not None:
                    registration = row.get("registration", {})
                    if self._recent_stalls and (row.get("quality") != "RELIABLE" or row.get("moved_m") is None
                            or (registration.get("matched_key") is not None and not registration.get("adjacent_sweep_agrees"))
                            or row.get("map_consistency", {}).get("state") == "CONFLICT"):
                        # A gap in adjacent VO breaks the measured stance comparison.
                        self._recent_stalls = [(i, h, None) for i, h, _ in self._recent_stalls]
                    self._append("spatial.jsonl", dict(row, action=action))
            except Exception as error:
                # No partial or stale state may answer the next query.
                self.map_error = str(error)[:180]
                self.mapper = None
        if self.map_error:
            try:
                self._append("spatial.jsonl", dict(observation_id=identifier, quality="LOST",
                                                   skip_reason=self.map_error))
            except OSError:
                pass
        return identifier

    def _start_tool(self, name):
        self._note_event = None
        self.tool_count += 1
        ident = "codex_tool_%04d" % self.tool_count
        self.replay.event("tool", tool_index=self.tool_count - 1,
                          tool_call_id=ident, tool=name)
        return ident

    def _end_tool(self, ident, name, arguments, result):
        self._append("tools.jsonl", {
            "call_id": ident, "actor": "codex",
            "call": {"tool": name, "args": arguments},
            "result": result,
            **({"map_note": self._note_event} if self._note_event is not None or result.get("evidence") else {}),
        })

    @property
    def remaining(self):
        return self.max_steps - len(self.actions)

    def _refresh_observation(self):
        observation = read_current_observation(self.env, self.camera, self.instruction)
        observation.pitch_deg = self.pitch_deg
        self.current_id = self._save(observation)
        self.current = observation

    def _front_margin(self, risk):
        if not risk or risk.get("next_step_prediction") != "margin_only":
            return {}
        # Beside the segment the robot moves parallel to the obstacle.
        # Beyond the endpoint the separation is still shrinking at step end.
        return {r["region"]: r["nearest_forward_m"] for r in risk["affected_regions"]
                if r["nearest_forward_m"] > self.camera.forward_step}

    @staticmethod
    def _occluded_flanks(risk, edge):
        if not edge or (risk or {}).get("next_step_prediction") != "tight_clearance":
            return {}
        flanks = {}
        for patch in risk["affected_regions"]:
            side = patch["region"].split("_")[0]
            if side in ("left", "right") and edge in (side, "both"):
                flanks[side] = patch
        return flanks

    def _forward_risk(self, geometry, live, edge, *, before_refresh=None):
        baseline = self._pre_intrusion_depth if self._pre_intrusion_depth is not None else before_refresh
        if baseline is not None:
            intrusion = None
            if not np.array_equal(baseline, self.current.depth):
                intrusion = geometry.new_sweep_intrusion(baseline)
            self._pre_intrusion_depth = baseline if intrusion else None
            if intrusion:
                return intrusion
        if self.pitch_deg == 0 and self._low_front_margin:
            for side, distance in self._front_margin(live).items():
                low = self._low_front_margin.get(side)
                if low is not None and abs(distance - low) <= min(0.02, 0.08 * self.camera.forward_step):
                    live = dict(live, next_step_prediction="approach_confirmed", source="level_and_low_depth")
                    break
        missing_side = geometry.unresolved_tight_side(live, self._low_view_depth)
        if self._low_blind_risk is not None:
            old = self._low_blind_risk["next_step_prediction"]
            if DEPTH_SEVERITY[old] > DEPTH_SEVERITY[(live or {}).get("next_step_prediction")]:
                live = self._low_blind_risk
        if (live or {}).get("next_step_prediction") in (*REALIGN_PREDICTIONS, "likely_contact", "sparse_overlap"):
            return live
        for flank, patch in self._occluded_flanks(live, edge).items():
            if patch["swept_clearance_m"] > min(0.04, 0.4 * self.camera.robot_radius):
                continue
            # Beyond the endpoint the step is still approaching the corner.
            # Beside the body, the low view can verify a parallel pass.
            if (patch["nearest_forward_m"] > self.camera.forward_step
                    or (self._low_view_depth is not None and flank not in self._low_clear_flanks)):
                return dict(live, next_step_prediction="occluded_corner", realign_side=flank)
            if self._low_view_depth is None:
                missing_side = patch["region"]
        if self.pitch_deg == 0 and not edge and live is None:
            for flank in sorted(self._passed_clipped_flanks - self._low_clear_flanks):
                if self._low_view_depth is None:
                    missing_side = flank + "_edge"
                    break
                return dict(source="same_stance_low_depth", next_step_prediction="occluded_corner",
                            realign_side=flank)
        if self._stalled_heading is not None and not missing_side:
            turn = (self._heading_deg - self._stalled_heading + 180) % 360 - 180
            if abs(turn) <= 30:
                missing_side = geometry.unresolved_step_region(self._low_view_depth)
        if missing_side:
            return dict(live or {"source": "current_public_depth"}, unverified_side=missing_side)
        return live

    def _near_floor_hidden(self, geometry):
        return not self._low_step_covered and geometry.near_surface_at_lower_edge()

    def _step_inspection(self, geometry, region=None, *, check_below=True):
        """Identify missing current-view evidence without granting movement."""
        if geometry.pitch_deg != 0:
            return None
        if region is None:
            region = geometry.unresolved_step_region(self._low_view_depth)
        if region is None:
            cam = self.camera
            # Height of the bottom level-image ray at the step endpoint.
            bottom = cam.camera_height - (cam.forward_step - cam.camera_z) * (cam.height-1) / (2*geometry.fx)
            if not check_below or bottom <= cam.max_step_height or self._low_step_covered:
                return None
            region = "below_level_view"
        action = "inspect_indicated_region"
        if self._low_view_depth is not None:
            action = "inspect_from_new_heading"
        elif region == "below_level_view" or geometry.near_surface_at_lower_edge():
            action = "inspect_low_rgbd"
        return dict(region=region, action=action)

    def _mapped_step_inspection(self, geometry, warning, hint):
        support = warning["evidence"] == "mapped_height_edge"
        if not support and not (warning["evidence"] == "historical_occupancy"
                                and (hint or {}).get("similar_stalled_approach")):
            return None
        region = warning.get("sweep_region")
        side = region if region in ("left", "right", "both_sides") else "center"
        return geometry.sweep_base_inspection(side, self._low_view_depth, support=support)

    def _advise_historical_flank(self, geometry, warning, opening):
        side = warning.get("sweep_region")
        if warning["evidence"] != "historical_occupancy" or side not in ("left", "right"):
            return None
        front = self._front_depth_map() or {}
        point = front.get("history_probe_camera_m")
        if point is None or front.get("map_consistency") == "CONFLICT":
            return None
        away = "right" if side == "left" else "left"
        if (opening and opening["action"] == "realign"
                and opening[away + "_gap_m"] - opening[side + "_gap_m"] >= self.camera.robot_radius
                and opening["left_gap_m"] + opening["right_gap_m"] >= 2 * self.mapper.margin):
            warning["response"] = "align_" + away + "_to_passage_center"
            return None
        inspection = geometry.sweep_base_inspection(side, self._low_view_depth, optical_point=point,
                                                   cell_m=self.mapper.record["cell_m"])
        if inspection:
            warning["response"] = "see_step_inspection"
        return inspection

    def _front_depth_map(self):
        if self.spatial_mode != "active" or self.mapper is None or self.pitch_deg != 0:
            return None
        record = self.mapper.record
        if record.get("observation_id") == self.current_id and record.get("quality") == "RELIABLE":
            return record.get("front")
        return None

    def _forward_warning(self, person_box=None, *, include_margin=False):
        front = self._front_depth_map()
        if not front or front.get("step_state") != "BLOCKED":
            if include_margin and front:
                return self._depth_warning(front, self.camera, False, False, getattr(self.mapper, "margin", 0.))
            return None
        if front.get("step_hazard"):
            front = dict(front, **front["step_hazard"])
        elif "history_ahead" in front:
            if not front["history_ahead"]:
                return None
            front = dict(front, **front["history_ahead"])
        if front.get("obstacle_source") == "history" and front.get("first_contact_kind", "occupancy") == "occupancy":
            # Historical occupancy is advisory until corroborated in the current sweep.
            return self._depth_warning(front, self.camera, False, False) if include_margin else None
        if front and person_box:
            left, _, right, bottom = person_box
            if left == 0 or right == 1 or bottom == 1:
                midpoint = (left + right) / 2
                region = "left" if midpoint < .4 else "right" if midpoint > .6 else "center"
                warning = self._depth_warning(front, self.camera, False, False)
                warning["clipped_person_region"] = region
                warning["clipped_edges"] = [edge for edge, cut in (
                    ("left", left == 0), ("right", right == 1), ("bottom", bottom == 1)) if cut]
                return warning
        return self._depth_warning(front, self.camera, self._previous_forward_blocked, self._previous_forward_short)

    @staticmethod
    def _depth_warning(front, camera, previously_blocked, short_step, margin=0.):
        if not front:
            return None
        if front.get("step_state") != "BLOCKED":
            contact = front.get("margin_contact")
            if (margin <= 0 or not contact or not contact["closing"] or
                    front.get("map_consistency") == "CONFLICT"):
                return None
            front = contact
            evidence = "mapped_clearance_margin"
        elif previously_blocked and not short_step and "first_contact_kind" not in front:
            return None
        elif front.get("first_contact_kind") == "height_edge" or (
                "first_contact_kind" not in front and front.get("height_edge_within_step")):
            evidence = "mapped_height_edge"
        elif front.get("first_contact_kind") == "dynamic" or ("first_contact_kind" not in front
                and front.get("dynamic_m") is not None and front["dynamic_m"] <= camera.forward_step + camera.robot_radius):
            evidence = "possible_moving_obstacle"
        else:
            evidence = "mapped_occupancy"
        warning = dict(evidence=evidence, estimated_sweep_entry_m=front.get("sweep_contact_m"),
                       source="rgbd_map", response="realign_to_passage_center")
        if evidence == "mapped_occupancy" and front.get("obstacle_source") == "history":
            warning.update(evidence="historical_occupancy", response="check_current_view")
        if evidence == "mapped_clearance_margin" and front.get("obstacle_source") == "history":
            warning["response"] = "check_current_view"
        if front.get("sweep_region"):
            warning["sweep_region"] = front["sweep_region"]
        if evidence in ("mapped_occupancy", "mapped_clearance_margin") and front.get("obstacle_source"):
            warning["nearest_obstacle_source"] = front["obstacle_source"]
        return warning

    def _record_low_view(self, geometry, live):
        self._low_view_depth = (geometry.pitch_deg, geometry.depth)
        self._low_view_id = self.current_id
        self._low_front_margin = self._front_margin(live)
        self._low_step_covered = geometry.low_view_covers_step()
        self._low_clear_flanks = {side for side in ("left", "right")
                                  if geometry.low_view_covers_step(side) and not geometry.flank_narrows(side)}
        hidden = geometry.forward_body_risk(below_level_only=True) or {}
        prediction = hidden.get("next_step_prediction")
        prior = self._low_blind_risk
        reviewed = prior is None or (prior["pitch_deg"] == self.pitch_deg and self._low_step_covered)
        if prediction and (reviewed or
                DEPTH_SEVERITY[prediction] > DEPTH_SEVERITY[prior["next_step_prediction"]]):
            self._low_blind_risk = dict(hidden, source="same_stance_low_depth", pitch_deg=self.pitch_deg)
        elif reviewed:
            self._low_blind_risk = None

    def _remember_evidence(self, text, point=None, route_next=None):
        if not isinstance(text, str) or not text.strip() or len(text) > 160:
            raise ValueError("evidence must be a short visual observation (1-160 characters)")
        if self._last_observed_id is None:
            raise ValueError("observe the scene before supplying evidence")
        if point is not None and (not isinstance(point,list) or len(point)!=2 or
                any(type(v) not in (float,int) or not 0<=v<=1 for v in point)):
            raise ValueError("evidence_point requires normalized [x,y] on the pictured surface")
        if route_next is not None and not isinstance(route_next, str):
            raise ValueError("route_next must be an instruction excerpt")
        note = dict(observation_id=self._last_observed_id, text=text.strip())
        receipt = note
        if route_next is not None and not 1 <= len(route_next.strip()) <= 120:
            receipt = dict(note, route_update="visual_note_only_use_short_instruction_excerpt")
        elif route_next is not None:
            # Bind route memory to the public instruction. A visual note or a
            # proposed detour can still be saved without changing that memory.
            words = route_next.strip().rstrip(".,;:!?").split()
            pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)"
            matches = list(re.finditer(pattern, self.instruction, re.IGNORECASE)) if words else []
            if len(matches) != 1:
                receipt = dict(note, route_update="visual_note_only_quote_unique_instruction_clause")
            elif not self.last_crossing or matches[0].group() != self.last_crossing["next_relation"]:
                note["next_relation"] = matches[0].group()
                self.previous_crossing = self.last_crossing
                self.last_crossing = note
        if self._pictured_map is not None:
            record,calibration = self._pictured_map
            sample = surface_sample(calibration,point)
            marker = anchor_note(note,record,sample,[self.camera.camera_x,self.camera.camera_z],self.tool_count)
            if marker and not any(all(old[k]==marker[k] for k in ("observation_id","text","xz_m","kind"))
                                  for old in self.map_notes):
                self.map_notes.append(marker)
                del self.map_notes[:-128]
                # Archive optical coordinates so Replay can use its own RGB-D trajectory.
                self._note_event = dict(note,id=self.tool_count,sample=sample,visible_from=self.observation_count)

        if not self.route_evidence or self.route_evidence[-1] != note:
            self.route_evidence.append(note)
            del self.route_evidence[:-128]
        return receipt

    def observe(self, *, actions=None, include_depth=None, evidence=None, evidence_point=None, route_next=None):
        arguments = {} if include_depth is None else {"include_depth": include_depth}
        if evidence is not None:
            arguments["evidence"] = evidence
        if evidence_point is not None:
            arguments["evidence_point"] = evidence_point
        if route_next is not None:
            arguments["route_next"] = route_next
        if actions is not None:
            arguments["actions"] = actions
        if actions is not None and (not isinstance(actions, list) or actions):
            return self._execute_actions("observe", arguments)
        ident = self._start_tool("observe")
        try:
            note = self._remember_evidence(evidence, evidence_point, route_next) if any(
                value is not None for value in (evidence, evidence_point, route_next)) else None
        except ValueError as error:
            info = dict(self.status(), status="TOOL_ERROR", error=str(error))
            self._end_tool(ident, "observe", arguments, info)
            return info, None, None
        # Re-render through the public sensor suite; no privileged pose/goal data.
        if not self.done:
            self._refresh_observation()
        info, rgb, depth = self._observation_payload(include_depth)
        if note:
            info["evidence"] = note
        self._end_tool(ident, "observe", arguments, dict(info, status="OK"))
        return info, rgb, depth

    @staticmethod
    def _rgb_png(rgb):
        frame = Image.fromarray(rgb)
        buffer = io.BytesIO()
        frame.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _observation_payload(self, include_depth=None):
        """Review and encode the current captured frame without acquiring a second observation."""
        rgb_data = self._rgb_png(self.current.rgb)
        geometry = Geometry(self.current, self.camera, margin=0.0)
        obstacle = geometry.central_forward_obstruction()
        live = geometry.forward_body_risk()
        if not self.done and self.pitch_deg < 0:
            self._record_low_view(geometry, live)
        occluded_side = geometry.occluded_side()
        body_risk = self._forward_risk(geometry, live, occluded_side)
        opening = geometry.opening_alignment()
        passed_edge = self._passed_tight_edge if self.pitch_deg == 0 and not body_risk and not occluded_side else None
        near_floor_hidden = not self.done and self._near_floor_hidden(geometry)
        stall_inspection = self._stall_depth_pending and not self.done
        view = (self._heading_deg % 360, self.pitch_deg)
        depth_reason = None
        if obstacle["confirmed"]:
            depth_reason = "front_obstacle"
        elif opening:
            depth_reason = "opening_alignment"
        elif body_risk is not None:
            depth_reason = "near_body_risk"
        elif passed_edge and (self._last_observed_step != len(self.actions)
                              or self._last_observed_risk or self._last_observed_edge):
            depth_reason = "recent_tight_edge"
        elif stall_inspection:
            depth_reason = "post_stall_inspection"
        elif near_floor_hidden:
            depth_reason = "near_floor_hidden"
        elif include_depth:
            depth_reason = "requested"
        elif not self.done and view != self._last_observed_view:
            depth_reason = "view_changed"
        elif include_depth is None:
            depth_reason = "default"
        send_depth = depth_reason is not None
        depth_data = (depth_image_url(self.current, self.camera).split(",", 1)[1]
                      if send_depth else None)
        info = {
            "episode_id": self.episode_id,
            "observation_id": self.current_id,
            "executed_actions": len(self.actions),
            "remaining_actions": self.remaining,
            "done": self.done,
            "reason": self.end_reason,
            "pitch_deg": self.pitch_deg,  # commanded tilt relative to initial view
            "depth_sent": send_depth,
        }
        if send_depth:
            info["depth_reason"] = depth_reason
        if opening:
            info["opening_alignment"] = opening
        if occluded_side:
            info["occluded_side"] = occluded_side
        if passed_edge:
            info["recent_tight_edge"] = passed_edge
        if obstacle["confirmed"]:
            info["front_obstacle_m"] = obstacle["nearest_along_m"]
        if body_risk is not None:
            info["near_body_risk"] = body_risk
            if not self.done:
                if body_risk.get("next_step_prediction") in (*REALIGN_PREDICTIONS, "likely_contact"):
                    info["forward_blocked_by_depth"] = True
                elif (body_risk.get("unverified_side")
                      or geometry.diagnose(0, self.camera.forward_step)["unknown_sweep_pixels"]):
                    info["forward_clearance_unknown"] = True
        if near_floor_hidden:
            info["forward_clearance_unknown"] = True
        has_risk = obstacle["confirmed"] or body_risk is not None or near_floor_hidden
        margin_needs_view = (body_risk and body_risk.get("next_step_prediction") == "margin_only"
                             and not self._low_step_covered)
        if (not self.done and view[1] == 0 and (has_risk or stall_inspection)
                and (body_risk or {}).get("next_step_prediction") != "occluded_corner"
                and not self._low_step_covered
                and (not self._last_observed_risk or view != self._last_observed_view
                     or self._last_observed_step != len(self.actions))):
            info["look_down_for_clearance"] = True
        if not self.done and margin_needs_view:
            info["forward_clearance_unknown"] = True
            if view[1] == 0:
                info["look_down_for_clearance"] = True
        if self._route_recheck_steps:
            info["route_context"] = self._route_context()
        if self.spatial_mode == "active":
            warning = self._forward_warning(include_margin=True) if not self.done else None
            if warning:
                if warning["evidence"] != "historical_occupancy" and opening and opening["action"] == "review_one_step":
                    info["opening_alignment"] = dict(opening, action="realign")
                info["forward_warning"] = warning
                self._reported_forward_warning = (len(self.actions), warning["evidence"], warning.get("sweep_region"))
            summary = self.mapper.summary() if self.mapper else "Spatial: pose=LOST; mapper unavailable."
            if summary and summary != self.last_spatial_summary:
                info["spatial"] = summary
            self.last_spatial_summary = summary
        if self._recent_stalls and not self.done:
            warning = info.get("forward_warning", {})
            hint = self._stall_view_hint(body_risk, warning, obstacle["confirmed"])
            if hint:
                if hint.get("next_sweep_overlapping"):
                    # Only the pictured frame describes current clearance. A
                    # historical sweep overlap alone cannot identify an obstacle.
                    gaps = {p["region"]: p["swept_clearance_m"]
                            for p in (live or {}).get("affected_regions", []) if "swept_clearance_m" in p}
                    if gaps:
                        hint["current_sweep_gap_m"] = gaps
                    else:
                        missing = geometry.unresolved_step_region(self._low_view_depth)
                        if missing:
                            hint["current_sweep_unobserved"] = missing
                    if opening:
                        left, right = opening["left_gap_m"], opening["right_gap_m"]
                        if abs(left - right) >= self.camera.robot_radius:
                            hint["wider_opening_side"] = "right" if right > left else "left"
                info["motion_hint"] = hint
        if not self.done and not info.get("forward_blocked_by_depth"):
            inspection = None
            if info.get("forward_clearance_unknown"):
                inspection = self._step_inspection(geometry, (body_risk or {}).get("unverified_side"), check_below=False)
            warning = info.get("forward_warning")
            if inspection is None and warning:
                inspection = self._mapped_step_inspection(geometry, warning, info.get("motion_hint"))
                if inspection is None:
                    advice = None
                    if (not body_risk and not occluded_side and not opening
                            and warning["evidence"] == "historical_occupancy"
                            and warning.get("sweep_region") in ("left","right")):
                        try:
                            advice = self.mapper.flank_turn_advice(warning)
                        except Exception:
                            logging.getLogger(__name__).warning("Flank sweep comparison failed", exc_info=True)
                    if advice:
                        warning.update(advice)
                    else:
                        inspection = self._advise_historical_flank(geometry, warning, opening)
            if inspection:
                info["step_inspection"] = inspection
        warning = info.get("forward_warning") or {}
        if (not self.done and not opening and not occluded_side and not stall_inspection and not obstacle["confirmed"]
                and not info.get("forward_blocked_by_depth") and "step_inspection" not in info
                and warning.get("response") in (None, "check_current_view")
                and (not body_risk or body_risk.get("next_step_prediction") == "tight_clearance")):
            approach = geometry.approach_cross_section()
            if approach:
                crowded = "left" if approach["left_gap_m"] < approach["right_gap_m"] else "right"
                live_sides = {p["region"] for p in (body_risk or {}).get("affected_regions", [])}
                if (warning.get("sweep_region") in (None, "center", crowded)
                        and live_sides <= {crowded + "_edge"}
                        and (not near_floor_hidden or live_sides or warning.get("sweep_region") == crowded)):
                    info["opening_alignment"] = approach
        if stall_inspection:
            self._stall_depth_pending = False
        gaps = {r["region"]: r["swept_clearance_m"] for r in (body_risk or {}).get("affected_regions", [])
                if "swept_clearance_m" in r}
        if (self._slide_right_m is not None and view != self._last_observed_view
                and self._last_observed_step is not None
                and "MOVE_FORWARD" not in self.actions[self._last_observed_step:]):
            missing = {side: gap for side, gap in self._last_observed_gaps.items()
                       if side in ("left_edge", "right_edge") and side not in gaps}
            if missing:
                info["previous_flank_gap_m_now_unverified"] = missing
        self._last_observed_view = view
        self._last_observed_step = len(self.actions)
        self._last_observed_id = self.current_id
        self._pictured_map = None
        if self.mapper and self.mapper.record.get("observation_id")==self.current_id:
            frame = getattr(self.mapper,"frame",None)
            self._pictured_map = (self.mapper.record,(frame.depth,frame.K)
                                  if frame is not None and hasattr(frame,"K") else None)
        self._view_needs_observe = False
        self._last_observed_risk = has_risk
        self._last_observed_gaps = gaps
        self._last_observed_opening = opening
        self._last_observed_edge = occluded_side
        return info, rgb_data, depth_data

    def _terrain_evidence(self, geometry):
        from .terrain import stair_approaches
        source = self.current_id
        if geometry.pitch_deg >= 0:
            if geometry.pitch_deg != 0 or self._low_view_depth is None:
                return {}
            source = self._low_view_id
        previous = self._last_terrain_report
        if previous and source == previous["source"]:
            report = previous["report"]
        else:
            if source != self.current_id:
                pitch, metres = self._low_view_depth
                geometry = Geometry(replace(self.current, depth=metres, pitch_deg=pitch),
                                    replace(self.camera, normalized=False), margin=0.)
            report = stair_approaches(geometry)
            if report["tread_evidence"] == "UNKNOWN":
                patches = (geometry.forward_body_risk() or {}).get("affected_regions", [])
                if patches:
                    report["low_view_near_returns_m"] = {p["region"]: p["nearest_forward_m"] for p in patches}
        if previous and previous["query"] != self.current_id and previous["report"] == report:
            full = previous["full"]
            answer = {"terrain_unchanged_since": full}
        else:
            full = self.current_id
            answer = dict(report)
            if source != self.current_id:
                answer.update(tread_source="same_stance_low_depth", low_observation_id=source)
        self._last_terrain_report = dict(source=source, query=self.current_id, full=full, report=report)
        return answer

    def map_query(self, name, arguments):
        ident = self._start_tool(name)
        data = None
        try:
            if self.mapper is None and name != "query_navigation_history":
                raise ValueError(self.map_error or "mapper unavailable")
            record = getattr(self.mapper, "record", {})
            query_args = dict(arguments)
            point = query_args.pop("surface_point", None) if name == "query_local_map" else None
            if point is not None and (not isinstance(point, list) or len(point) != 2 or
                    any(type(v) not in (int, float) or not 0 <= v <= 1 for v in point)):
                raise ValueError("surface_point requires normalized [x,y] in the current RGB")
            term = query_args.pop("evidence_text",None) if name=="query_navigation_history" else None
            if term is not None and (not isinstance(term,str) or not term.strip() or len(term)>80):
                raise ValueError("evidence_text must be 1-80 characters")
            recall = query_args.pop("include_evidence_rgb", False) if name == "query_navigation_history" else False
            if type(recall) is not bool or (recall and term is None):
                raise ValueError("include_evidence_rgb requires an evidence_text search")
            markers = visible_notes(self.map_notes,record) if self.map_notes else []
            if term is not None:
                phrase = term.strip().casefold()
                by_id = phrase.startswith("obs_") and phrase[4:].isdigit()

                def matches_note(note):
                    if by_id:
                        return phrase == note["observation_id"]
                    return phrase in note["text"].casefold()

                markers = [entry for entry in self.map_notes if matches_note(entry)][-5:]
            if name=="get_bev_image" and markers and not arguments:
                from .rgbd_map.display import render
                answer = render(self.mapper.raster,self.mapper.record,markers=markers,diagnostics=False)
            elif self.mapper is None:
                if query_args:
                    raise ValueError("unexpected history query arguments")
                answer = {"pose": "LOST"}
            else:
                answer = self.mapper.query(name, **query_args)
            if name == "query_navigation_history" and self.last_crossing:
                crossing = dict(self.last_crossing)
                if self.previous_crossing:
                    crossing["prior_crossing_id"] = self.previous_crossing["observation_id"]
                    if term is not None or self._reported_history_crossing is not self.last_crossing:
                        crossing["prior_relation"] = self.previous_crossing["next_relation"]
                answer["last_crossing"] = crossing
            if name == "query_navigation_history" and self.route_evidence and term is None:
                recent = [n for n in self.route_evidence[-3:] if n != self.last_crossing]
                if recent:
                    answer["recent_evidence"] = recent
            if term is not None:
                matches = [n for n in self.route_evidence if matches_note(n)]
                for crossing in (self.last_crossing, self.previous_crossing):
                    if crossing and matches_note(crossing) and crossing not in matches:
                        matches.insert(0, crossing)
                if not matches and not markers and self.route_evidence:
                    answer["recent_evidence"] = self.route_evidence[-3:]
                anchored = {(m["observation_id"], m["text"]) for m in markers}
                unplaced = [n for n in matches[-5:] if (n["observation_id"], n["text"]) not in anchored]
                if unplaced:
                    answer["unplaced_evidence"] = unplaced
                if recall and (matches or markers):
                    source = max(n["observation_id"] for n in matches[-1:] + markers[-1:])
                    with np.load(self.directory / "observations" / (source + ".npz")) as saved:
                        data = self._rgb_png(saved["rgb"])
                    answer["historical_rgb_observation_id"] = source
                if (record.get("observation_id") == self.current_id and record.get("quality") == "RELIABLE"
                        and record.get("body") and record.get("map_consistency", {}).get("state") != "CONFLICT"):
                    markers = [relative_note(m, record) for m in markers]
                if data and not any(m["observation_id"] == source and "planar_distance_m" in m for m in markers):
                    answer["historical_view_location"] = "UNKNOWN"
            if isinstance(answer, bytes):
                data = base64.b64encode(answer).decode("ascii")
                answer = {"pose": self.mapper.quality, "image": "bev"}
                if markers:
                    answer["markers"] = markers
            elif name=="query_navigation_history" and (markers or term is not None):
                answer["map_evidence"] = markers
            # The navigation interface reports hazards, measurement limits and geometry.
            # Keep positive VO and occupancy classifications in the diagnostic record.
            answer = dict(answer)
            for key in ("pose", "quality"):
                if answer.get(key) == "RELIABLE":
                    del answer[key]
            if name == "query_local_map":
                if point is not None:
                    sample = (surface_sample(self._pictured_map[1], point) if self._pictured_map and
                              self._last_observed_id == self.current_id else None)
                    answer["camera_to_surface_m"] = round(float(np.linalg.norm(sample)), 2) if sample is not None else None
                if arguments.get("candidates") and arguments.get("angle_deg", 0) == 0:
                    geometry = Geometry(self.current, self.camera, margin=0.)
                    opening = geometry.opening_alignment(include_centered=True)
                    answer.update(self._terrain_evidence(geometry))
                    if self._slide_right_m is not None:
                        patches = (geometry.forward_body_risk() or {}).get("affected_regions", [])
                        gaps = {p["region"]: p["swept_clearance_m"] for p in patches
                                if p["region"] in ("left_edge", "right_edge") and "swept_clearance_m" in p}
                        answer["after_slide"] = dict(last_lateral_right_m=self._slide_right_m,
                                                     measured_flank_gaps_m=gaps)
                    if answer.get("step_state") == "UNKNOWN":
                        inspection = self._step_inspection(geometry, check_below=bool(opening) or geometry.near_surface_at_lower_edge())
                        if inspection:
                            answer["step_inspection"] = inspection
                    if opening:
                        answer["current_depth_opening"] = {k: v for k, v in opening.items() if k != "action"}
                for key in ("state", "step_state"):
                    if answer.get(key) == "OBSERVED_FREE":
                        del answer[key]
                if "free_m" in answer:
                    answer["observed_prefix_m"] = answer.pop("free_m")
                if "sides" in answer:
                    answer["sides"] = {a: state for a, state in answer["sides"].items()
                                       if state != "OBSERVED_FREE"}
                if answer.get("map_consistency") == "CONSISTENT":
                    del answer["map_consistency"]
                for key in ("unknown", "height_edge_within_step", "margin_risk"):
                    if answer.get(key) is False:
                        del answer[key]
            result = dict(answer, observation_id=self.current_id,
                          observation_age_s=round(max(0., time.monotonic()-(self.mapper.stamp if self.mapper else self.current.captured_at)),2))
        except Exception as error:
            data = None
            result = dict(status="TOOL_ERROR", pose="LOST", error=str(error)[:180],
                          observation_id=self.current_id)
        self._end_tool(ident,name,arguments,result)
        if name == "query_navigation_history" and "last_crossing" in result:
            self._reported_history_crossing = self.last_crossing
        return result,data

    def _begin_route_recheck(self):
        if self._route_recheck_steps or self._forward_run_length < 2:
            return False
        turn_from_run = (self._heading_deg - self._forward_run_heading + 180) % 360 - 180
        if abs(turn_from_run) < 150:
            return False
        self._route_recheck_steps = 2
        self._recheck_heading = self._forward_run_heading
        self._recheck_yaw = self._forward_run_yaw
        return True

    def _route_context(self):
        record = self.mapper.record if self.spatial_mode == "active" and self.mapper else {}
        current = record.get("observation_id") == self.current_id
        if (self._recheck_yaw is not None and current and record.get("quality") == "RELIABLE"
                and record.get("body") is not None):
            bearing = (self._recheck_yaw - record["body"][2] + 180) % 360 - 180
            context = dict(prior_travel_bearing_deg=round(bearing, 1), source="rgbd_vo")
        else:
            turn = self._heading_deg - self._recheck_heading
            context = dict(commanded_turn_from_prior_deg=turn, source="turn_history")
            if not current or record["quality"] != "RELIABLE":
                context["pose"] = record["quality"] if current else "UNAVAILABLE"
        if self.last_crossing:
            context["last_crossing"] = dict(self.last_crossing)
        if self.route_evidence and self.route_evidence[-1] != self.last_crossing:
            context["last_evidence"] = self.route_evidence[-1]
        return context

    def _sweep_overlap(self, start, yaw, stopped_at, body, measured_end=None):
        """Coverage of both attempted sweeps outside the already occupied disks."""
        radius, step = self.camera.robot_radius, self.camera.forward_step
        origins = np.array([start, body[:2]])
        angles = np.radians([yaw, body[2]])
        headings = np.column_stack((np.sin(angles), np.cos(angles)))
        ends = origins + step * headings
        if measured_end is not None:
            ends[1] = measured_end
        bounds = np.vstack((origins, ends, stopped_at))
        spacing = radius / 8
        lo, hi = bounds.min(axis=0) - radius, bounds.max(axis=0) + radius
        x, z = np.meshgrid(np.arange(lo[0], hi[0]+spacing, spacing),
                           np.arange(lo[1], hi[1]+spacing, spacing))
        def swept(origin, end):
            dx, dz = x - origin[0], z - origin[1]
            delta = end - origin
            t = np.clip((dx*delta[0] + dz*delta[1]) / max(delta @ delta, 1e-12), 0., 1.)
            return (dx-t*delta[0])**2 + (dz-t*delta[1])**2 <= radius**2
        outside = ((x-origins[1,0])**2 + (z-origins[1,1])**2 > radius**2)
        prior = swept(start, ends[0]) & ~swept(start, stopped_at) & outside
        current = swept(origins[1], ends[1]) & outside
        shared = np.count_nonzero(prior & current)
        # A residual smaller than one map cell is sensitive to VO/grid jitter.
        cell = self.mapper.record.get("cell_m", radius/2)
        if shared * spacing**2 < cell**2:
            return 0., 0.
        return shared / np.count_nonzero(prior), shared / np.count_nonzero(current)

    def _stall_view_hint(self, risk, warning, center_blocked, *, latest_only=False):
        prediction = (risk or {}).get("next_step_prediction")
        live = (center_blocked or prediction in (*REALIGN_PREDICTIONS, "likely_contact", "tight_clearance", "margin_only")
                or warning.get("nearest_obstacle_source") == "current_view")
        history = warning.get("evidence") == "historical_occupancy"
        if (latest_only and not (live or history) and self._recent_stalls
                and self._reviewed_stall == self._recent_stalls[-1][0]):
            return None
        return self._motion_hint((), live_risk=live, historical_risk=history, latest_only=latest_only)

    def _review_stalled_sweep(self, geometry, risk, warning):
        if not self._recent_stalls:
            return None
        stall_id, _, anchor = self._recent_stalls[-1]
        if anchor is None:
            frames = self._stall_frames
            if (frames is None or self.mapper is None or self._reviewed_stall == stall_id
                    or self.pitch_deg != 0 or self.mapper.record.get("observation_id") != self.current_id
                    or len(self.actions) - 1 - stall_id > 16):
                return None
            before, after, measured = frames
            try:
                pose = self.mapper.local_retry_pose(before, after, measured)
            except Exception:
                logging.getLogger(__name__).warning("Local RGB-D retry registration failed", exc_info=True)
                self._stall_frames = None
                return None
            if pose is None:
                return None
            remaining, proposed = self._sweep_overlap(np.zeros(2), 0., *pose)
            if min(remaining, proposed) < .5:
                return None
            self._reviewed_stall = stall_id
            return dict(similar_stalled_approach="change_approach_position",
                        failed_sweep_remaining_covered=round(remaining, 2),
                        next_sweep_overlapping=round(proposed, 2),
                        last_local_motion_m=dict(forward=round(measured[1],3), right=round(measured[0],3)),
                        source="local_rgbd")
        hint = self._stall_view_hint(risk, warning, geometry.central_forward_obstruction()["confirmed"],
                                     latest_only=True)
        response = (hint or {}).get("similar_stalled_approach")
        if not response:
            return None
        if self._reviewed_stall == stall_id:
            if hint["next_sweep_overlapping"] < .5:
                return None
            if response == "inspect_stalled_sweep":
                entry = warning.get("estimated_sweep_entry_m")
                if (entry is None or not 0 < entry <= self.camera.forward_step
                        or not self._mapped_step_inspection(geometry, warning, hint)):
                    return None
        self._reviewed_stall = stall_id
        return hint

    def _motion_hint(self, executed, *, live_risk=False, historical_risk=False, latest_only=False):
        """Report local turn history and recent stalled directions."""
        turns = [a for a in executed if a in ("TURN_LEFT", "TURN_RIGHT")]
        batch_total = len(turns) * self.camera.turn_angle
        batch_net = (turns.count("TURN_RIGHT") - turns.count("TURN_LEFT")) * self.camera.turn_angle
        hint = {}
        # The window resets after measured progress or the RGB fallback.
        if self._turn_total_deg >= 180:
            hint.update(turn_total_deg=self._turn_total_deg,
                        turn_net_deg=self._turn_net_deg)
        if batch_total >= 180:
            hint.update(batch_turn_total_deg=batch_total,
                        batch_turn_net_deg=batch_net)
        recent = []
        record = self.mapper.record if self.spatial_mode == "active" and self.mapper else {}
        body = record.get("body")
        for idx, heading, anchor in (self._recent_stalls[-1:] if latest_only else self._recent_stalls):
            recent_attempt = len(self.actions) - 1 - idx <= 16
            if anchor is not None:
                # VO must connect both stances. A short return after moving away
                # additionally needs the same measured elevation.
                point, yaw, path, attempt_start, elevation = anchor
                if (body is not None and record.get("quality") == "RELIABLE" and record.get("observation_id") == self.current_id
                        and record.get("map_consistency", {}).get("state") != "CONFLICT"):
                    bearing = (yaw - body[2] + 180) % 360 - 180
                    in_place = record["measured_path_m"] - path <= self.camera.robot_radius
                    height = record.get("base_elevation_m")
                    local_return = (recent_attempt and elevation is not None and height is not None
                                    and abs(height - elevation) <= record["cell_m"])
                    if ((local_return or (in_place and (recent_attempt or abs(bearing) <= self.camera.hfov / 2)))
                            and np.linalg.norm(point - body[:2]) <= self.camera.robot_radius):
                        recent.append(bearing)
                        remaining, proposed = self._sweep_overlap(attempt_start, yaw, point, body)
                        # Without a pictured hazard, require both a substantial residual
                        # and a substantial fraction of the proposed step to overlap.
                        motion_only = recent_attempt and min(remaining, proposed) >= .5
                        if motion_only or ((live_risk or historical_risk) and max(remaining, proposed) >= .5):
                            if motion_only and not (historical_risk or live_risk):
                                angle = np.radians(yaw)
                                dx, dz = point - attempt_start
                                hint["last_local_motion_m"] = dict(forward=round(float(dx*np.sin(angle) + dz*np.cos(angle)),3),
                                                                   right=round(float(dx*np.cos(angle) - dz*np.sin(angle)),3))
                            hint["failed_sweep_remaining_covered"] = round(remaining, 2)
                            hint["next_sweep_overlapping"] = round(proposed, 2)
                            hint["similar_stalled_approach"] = ("change_approach_position" if live_risk or not historical_risk
                                                                else "inspect_stalled_sweep")
                    continue
            if recent_attempt:
                if self._local_stall_motion and idx == self._local_stall_motion[0]:
                    # Components belong to the failed action's frame, including after a later turn.
                    hint["last_local_motion_m"] = dict(forward=self._local_stall_motion[1],
                                                       right=self._local_stall_motion[2])
                else:
                    recent.append((heading - self._heading_deg + 180) % 360 - 180)
        if recent:
            # R positive, L negative, relative to the *current* camera heading.
            hint["recent_stall_directions_deg"] = [round(float(angle), 1) for angle in recent]
        return hint or None

    def _revisited_approach(self, before, after):
        # Store the start and substantial turns. Arm a reminder only after the
        # robot actually leaves the area; looking around in place cannot trigger it.
        step = self.camera.forward_step
        if (not self._junctions or abs(self._turn_net_deg) >= 45) and all(
                np.linalg.norm(before - point) > 4 * step for point, _ in self._junctions):
            self._junctions.append((before.copy(), False))
        revisited = False
        for i, (point, away) in enumerate(self._junctions):
            distance = np.linalg.norm(after - point)
            if away and distance < 2 * step:
                revisited = True
                self._junctions[i] = (point, False)
            elif not away and distance > 8 * step:
                self._junctions[i] = (point, True)
        return revisited

    @staticmethod
    def forward_motion_feedback(progress, lateral, step):
        if progress < step * .20:
            return "LOW_FORWARD_PROGRESS"
        if progress < step * .90:
            return "SHORT_FORWARD_STEP"
        if abs(lateral) > step * .10:
            return "SIDE_SLIDE"
        return None

    @staticmethod
    def _registered_forward_poses(before, after, before_id, after_id):
        """Use only direct RGB-D registration across this atomic action."""
        registration = after.get("registration", {})
        if (before.get("observation_id") != before_id or after.get("observation_id") != after_id
                or before.get("quality") != "RELIABLE" or after.get("quality") != "RELIABLE"
                or after.get("moved_m") is None or registration.get("matched_key") is not None
                or registration.get("reference") != int(before_id[4:])
                or int(after_id[4:]) != int(before_id[4:]) + 1):
            return None, None
        x, z, yaw = before["body"]
        angle = np.deg2rad(yaw)
        return (np.array([x, z]), np.array([np.sin(angle), np.cos(angle)])), np.array(after["body"][:2])

    @staticmethod
    def planar_drift_sample(before, after, lateral, step):
        # The weaker two-step signal needs direct 3D measurements. On stairs,
        # a minor sideways component of a rising/falling step is ambiguous.
        h0, h1 = before.get("base_elevation_m"), after.get("base_elevation_m")
        if h0 is not None and h1 is not None and abs(lateral) > max(.05 * step, abs(h1 - h0)):
            return lateral
        return None

    def _atomic(self, action, tool_id, origin):
        before = self.current_id
        forward = action == "MOVE_FORWARD"
        before_view = self.current
        pose_before = read_planar_pose(self.env) if forward and self.spatial_mode == "off" else None
        rgbd_before = self.mapper.record if forward and self.spatial_mode == "active" and self.mapper else None
        frame_before = getattr(self.mapper, "frame", None) if rgbd_before is not None else None
        blocked_before = forward and (self._front_depth_map() or {}).get("step_state") == "BLOCKED"
        try:
            raw, _, environment_done, info = self.env.step(action)
        except Exception as error:
            # An uncertain side effect cannot safely be retried or replayed.
            self.done, self.end_reason = True, "habitat_action_exception"
            raise RuntimeError("Habitat action failed; execution stopped") from error
        if isinstance(info, dict) and info.get("error"):
            self.done, self.end_reason = True, "habitat_action_rejected"
            raise RuntimeError("Habitat rejected action: " + str(action))
        # env.step succeeded: record the atomic action before any fallible
        # evaluator, observation conversion or disk capture work. A later
        # diagnostic failure must never make a real simulator action disappear.
        index = len(self.actions)
        self.actions.append(action)
        if forward or action == "STOP" or (self._recent_stalls and index - self._recent_stalls[-1][0] > 16):
            self._stall_frames = None
        self._pre_intrusion_depth = None
        try:
            self.evaluator.action(action, info, self.env)
            if action == "LOOK_UP":
                self.pitch_deg += self.camera.tilt_angle
            elif action == "LOOK_DOWN":
                self.pitch_deg -= self.camera.tilt_angle
            observation = adapt_observation(raw, self.camera)
            observation.pitch_deg = self.pitch_deg
            self.current = observation
            self.current_id = (self._save(observation, action) if self.mapper is not None
                               else self._save(observation))
        except Exception as error:
            self.done, self.end_reason = True, "post_action_processing_exception"
            self._append("steps.jsonl", {
                "step": index, "action": action, "tool_call_id": tool_id,
                "origin": origin,
                "input_file": "observations/" + before + ".npz",
                "post_file": None,
                "post_action_error": type(error).__name__ + ": " + str(error)[:240],
            })
            raise RuntimeError(
                "Habitat executed " + action +
                " but post-action capture failed; episode stopped") from error
        progress = lateral = None
        local_motion = None
        local_error = None
        revisited = False
        interruption = None
        drift_flank = drift_sample = None
        if forward:
            position_after = None
            if pose_before is not None:
                pose_after = read_planar_pose(self.env)
                if pose_after is not None:
                    position_after = pose_after[0]
            elif rgbd_before is not None and self.mapper:
                pose_before, position_after = self._registered_forward_poses(
                    rgbd_before, self.mapper.record, before, self.current_id)
                if (position_after is None and frame_before is not None and self.pitch_deg == 0
                        and before == "obs_%06d" % frame_before.index
                        and self.mapper.record.get("observation_id") == self.current_id):
                    try:
                        local_motion = self.mapper.adjacent_level_motion(frame_before)
                    except Exception as error:
                        # This optional measurement must not invalidate an executed action.
                        local_error = type(error).__name__
            if position_after is not None:
                position, heading = pose_before
                delta = position_after - position
                progress = float(delta @ heading)
                lateral = float(delta[0] * heading[1] - delta[1] * heading[0])
                revisited = self._revisited_approach(position, position_after)
            elif local_motion is not None:
                lateral, progress = float(local_motion[0]), float(local_motion[1])
                self._view_needs_observe = True
            self._slide_right_m = None
            self._slide_flank = None
            if progress is not None:
                step = self.camera.forward_step
                interruption = self.forward_motion_feedback(progress, lateral, step)
                if rgbd_before is not None and position_after is not None and interruption in (None, "SIDE_SLIDE"):
                    drift_sample = self.planar_drift_sample(rgbd_before, self.mapper.record, lateral, step)
                if (interruption is None and drift_sample is not None and self._previous_lateral_m is not None
                        and drift_sample * self._previous_lateral_m > 0):
                    drift_flank = Geometry(before_view, self.camera, margin=0.).drift_flank_evidence(
                        lateral, self._low_view_depth)
                    if drift_flank:
                        interruption = "SIDE_SLIDE"
                        self._slide_flank = dict(drift_flank, observation_id=before)
                short_slide = (interruption in ("LOW_FORWARD_PROGRESS", "SHORT_FORWARD_STEP")
                               and abs(lateral) >= self.camera.robot_radius / 2)
                if rgbd_before is not None and (interruption == "SIDE_SLIDE" or short_slide):
                    # Report both components in the frame of the attempted step.
                    self._slide_right_m = round(lateral, 4)
                if interruption:
                    self._view_needs_observe = True
            elif np.array_equal(before_view.rgb, observation.rgb):
                interruption = "NO_VISUAL_PROGRESS"
        self._previous_lateral_m = drift_sample
        if action in VIEW_ACTIONS:
            self._view_needs_observe = True
        if forward or action in ("TURN_LEFT", "TURN_RIGHT"):
            self._passed_tight_edge = None
            self._passed_clipped_flanks.clear()
            self._low_step_covered = False
            self._low_view_depth = None
            self._low_view_id = None
            self._last_terrain_report = None
            self._low_clear_flanks.clear()
            self._low_blind_risk = None
            self._low_front_margin = {}
        if action in ("TURN_LEFT", "TURN_RIGHT"):
            self._previous_forward_blocked = self._previous_forward_short = False
            angle = self.camera.turn_angle * (1 if action == "TURN_RIGHT" else -1)
            self._heading_deg += angle
            self._turn_net_deg += angle
            self._turn_total_deg += abs(angle)
        elif forward:
            self._local_stall_motion = None
            self._previous_forward_blocked = blocked_before
            self._previous_forward_short = rgbd_before is not None and interruption in (
                "LOW_FORWARD_PROGRESS", "SHORT_FORWARD_STEP", "SIDE_SLIDE")
            heading = self._heading_deg % 360
            if position_after is not None and not interruption:
                self._forward_run_length = (self._forward_run_length + 1
                                            if heading == self._forward_run_heading % 360 else 1)
                self._forward_run_heading = self._heading_deg
                self._forward_run_yaw = rgbd_before["body"][2] if rgbd_before is not None else None
            else:
                self._forward_run_length = 0
            if not interruption and self._route_recheck_steps:
                self._route_recheck_steps -= 1
            if interruption:
                anchor = None
                if (rgbd_before is not None and position_after is not None and "measured_path_m" in self.mapper.record
                        and rgbd_before.get("map_consistency", {}).get("state") != "CONFLICT"
                        and self.mapper.record.get("map_consistency", {}).get("state") != "CONFLICT"):
                    anchor = (position_after.copy(), rgbd_before["body"][2],
                              self.mapper.record["measured_path_m"], pose_before[0].copy(),
                              self.mapper.record.get("base_elevation_m"))
                after_frame = getattr(self.mapper, "frame", None)
                if (progress is not None and self.pitch_deg == 0 and frame_before is not None and after_frame is not None
                        and before == "obs_%06d" % frame_before.index and self.current_id == "obs_%06d" % after_frame.index
                        and after_frame.index == frame_before.index + 1):
                    self._stall_frames = (frame_before, after_frame, (lateral, progress))
                if local_motion is not None:
                    self._local_stall_motion = (index, round(progress, 3), round(lateral, 3))
                self._recent_stalls.append((index, self._heading_deg, anchor))
                self._recent_stalls = self._recent_stalls[-2:]
                self._stalled_heading = heading if interruption == "LOW_FORWARD_PROGRESS" else None
                if not self._stall_depth_used:
                    self._stall_depth_pending = True
                    self._stall_depth_used = True
            else:
                self._turn_total_deg = 0.0
                self._turn_net_deg = 0.0
                if position_after is not None and rgbd_before is not None:
                    # A clean step across the failed route supersedes that evidence.
                    # Moving elsewhere leaves the short-lived, local anchor intact.
                    keep = []
                    for stall in self._recent_stalls:
                        anchor = stall[2]
                        if anchor is None or index - stall[0] > 16:
                            continue
                        point, yaw, _, start, _ = anchor
                        if (np.linalg.norm(point - pose_before[0]) <= self.camera.robot_radius and
                                self._sweep_overlap(start, yaw, point, rgbd_before["body"], position_after)[0] >= .5):
                            continue
                        keep.append(stall)
                    self._recent_stalls = keep
                elif progress is not None or self.spatial_mode != "active":
                    self._recent_stalls.clear()
                self._stalled_heading = None
                self._stall_depth_pending = False
                self._stall_depth_used = False
        row = {
            "step": index, "action": action, "tool_call_id": tool_id,
            "origin": origin,
            "input_file": "observations/" + before + ".npz",
            "post_file": "observations/" + self.current_id + ".npz",
        }
        if local_error:
            row["local_motion_error"] = local_error
        if progress is not None:
            row["forward_progress_m"] = round(progress, 4)
            if rgbd_before is not None:
                row["motion_source"] = "adjacent_rgbd" if local_motion is not None else "rgbd_odometry"
                row["lateral_right_m"] = round(lateral, 4)
        if interruption == "NO_VISUAL_PROGRESS":
            row["motion_feedback"] = "rgb_unchanged"
        elif interruption == "LOW_FORWARD_PROGRESS":
            row["motion_feedback"] = "low_forward_progress"
        elif interruption == "SHORT_FORWARD_STEP":
            row["motion_feedback"] = "short_forward_step"
        elif interruption == "SIDE_SLIDE":
            row["motion_feedback"] = "side_slide"
            row["lateral_displacement_m"] = round(abs(lateral), 4)
            if drift_flank:
                row["drift_flank"] = drift_flank
        if revisited and not interruption:
            interruption = "REVISITED_APPROACH"
            self._view_needs_observe = True
        self._append("steps.jsonl", row)
        self.replay.action(row)
        if action == "STOP":
            self.done, self.end_reason = True, (
                "budget_guard_stop" if origin == "budget_guard" else "codex_stop")
        elif environment_done:
            self.done, self.end_reason = True, "habitat_terminated_without_stop"
        elif self.remaining == 0:
            self.done, self.end_reason = True, "action_budget_exhausted"
        return interruption, progress

    def step(self, requested, person_box=None, *, evidence=None, evidence_point=None, route_next=None, return_view=False):
        arguments = {"actions": requested}
        if evidence is not None:
            arguments["evidence"] = evidence
        if evidence_point is not None:
            arguments["evidence_point"] = evidence_point
        if route_next is not None:
            arguments["route_next"] = route_next
        if person_box is not None:
            arguments["person_box"] = person_box
        response = self._execute_actions("step", arguments, return_view=return_view)
        return response if return_view else response[0]

    def _execute_actions(self, tool, arguments, *, return_view=True):
        ident = self._start_tool(tool)
        requested = arguments["actions"]
        allowed = VIEW_ACTIONS if tool == "observe" else ("MOVE_FORWARD", "STOP")
        person_box = arguments.get("person_box")
        action_start = len(self.actions)
        note = None
        risk_view_id = None
        try:
            if self.done:
                result = self.status()
                result["status"] = "ALREADY_DONE"
            else:
                if (not isinstance(requested, list) or not requested
                        or any(not isinstance(a, str) or a not in allowed
                               for a in requested)):
                    raise ValueError(f"{tool} actions must be a non-empty list drawn from {', '.join(allowed)}")
                if "STOP" in requested[:-1]:
                    raise ValueError("STOP may only be the final action in a batch")
                if person_box is not None:
                    if (requested[0] != "MOVE_FORWARD" or not isinstance(person_box, list)
                            or len(person_box) != 4 or not all(type(n) in (int, float) and 0 <= n <= 1 for n in person_box)
                            or person_box[0] >= person_box[2] or person_box[1] >= person_box[3]):
                        raise ValueError("person_box requires a forward action and normalized [left,top,right,bottom]")
                # A final STOP is reserved for diagnostic budgets under 500,
                # so their action rows remain valid for the official contract.
                available = self.remaining if self.max_steps == 500 else max(0, self.remaining - 1)
                if len(requested) > available and not (
                        len(requested) == self.remaining and requested[-1] == "STOP"):
                    raise ValueError("batch exceeds remaining action budget; reserve final STOP")
                if any(key in arguments for key in ("evidence", "evidence_point", "route_next")):
                    note = self._remember_evidence(arguments.get("evidence"), arguments.get("evidence_point"), arguments.get("route_next"))
                executed = []
                interruption = None
                risk = None
                progress = None
                tight_forward = False
                batch_risk = None
                person_risk = opening = None
                for action in requested:
                    if self.done:
                        break
                    reviewing_forward = False
                    edge = None
                    observe_after_forward = False
                    pictured_box = None
                    if action == "MOVE_FORWARD":
                        if self.pitch_deg != 0:
                            interruption = "RESTORE_LEVEL"
                            break
                        if tight_forward:
                            opening = risk = None  # The previous prediction was for the step just taken.
                            interruption = "REOBSERVE_FORWARD"
                            break
                        if (self._begin_route_recheck()
                                or (self._route_recheck_steps
                                    and self._last_observed_step != len(self.actions))):
                            interruption = "ROUTE_RECHECK"
                            break
                        reviewing_forward = self._route_recheck_steps > 0
                        unreviewed_stall = (self._stalled_heading == self._heading_deg % 360
                                            and self._last_observed_step != len(self.actions))
                        if self._view_needs_observe or unreviewed_stall:
                            interruption = "REOBSERVE_FORWARD"
                            break
                        if person_box is not None:
                            if self._last_observed_id != self.current_id:
                                interruption = "REOBSERVE_FORWARD"
                                break
                            reviewed_geometry = Geometry(self.current, self.camera, margin=0.0)
                            person_risk = reviewed_geometry.person_pass_risk(person_box)
                            boxed_view = self.current
                            box_view_id = self.current_id
                        before_refresh = None
                        if not executed:
                            # Refresh after time spent in the model call. Later
                            # actions use the immediately preceding step's frame.
                            try:
                                if person_box is None:
                                    before_refresh = self.current.depth
                                self._refresh_observation()
                            except (ValueError, RuntimeError, OSError) as error:
                                raise RuntimeError("Could not refresh RGB-D before MOVE_FORWARD") from error
                        geometry = Geometry(self.current, self.camera, margin=0.0)
                        if person_box is not None:
                            same_box = geometry.unchanged_box(boxed_view, self.current, person_box)
                            current_risk = geometry.changed_pass_risk(boxed_view, self.current)
                            if same_box:
                                pictured_box = person_box
                                if person_risk:
                                    person_risk = dict(person_risk, observation_id=self.current_id,
                                                       same_stance_comparison="unchanged")
                            if current_risk or (person_risk and not same_box):
                                # The old box cannot identify the occupant of a changed frame.
                                person_risk = dict(reason="reidentify_in_current_view",
                                                   previous_box_observation_id=box_view_id)
                                if current_risk:
                                    person_risk["changed_region"] = current_risk
                        if person_risk:
                            interruption = "RECHECK_PERSON"
                            self._view_needs_observe = True
                            break
                        risk_view_id = self.current_id
                        edge = geometry.occluded_side()
                        risk = self._forward_risk(geometry, geometry.forward_body_risk(), edge,
                                                  before_refresh=before_refresh)
                        prediction = (risk or {}).get("next_step_prediction")
                        if prediction == "likely_contact":
                            interruption = "FORWARD_BLOCKED"
                            break
                        if risk and risk.get("unverified_side"):
                            interruption = "UNVERIFIED_CLEARANCE"
                            break
                        if prediction in REALIGN_PREDICTIONS:
                            interruption = "REALIGN_FOR_CLEARANCE"
                            break
                        if prediction == "margin_only" and (not self._low_step_covered or self.pitch_deg != 0):
                            interruption = "CHECK_LOW_CLEARANCE"
                            break
                        near_floor_hidden = self._near_floor_hidden(geometry)
                        tight_forward = near_floor_hidden or prediction in ("tight_clearance", "margin_only")
                        reviewed = (self._last_observed_step == len(self.actions)
                                    and self._last_observed_risk)
                        if reviewed and prediction == "tight_clearance":
                            # Refreshing the sensor may reveal a new or closer
                            # obstacle after the model reviewed the last image.
                            tolerance = min(0.02, 0.2 * self.camera.robot_radius)
                            reviewed = all(
                                self._last_observed_gaps.get(r["region"], float("inf"))
                                <= r["swept_clearance_m"] + tolerance for r in risk["affected_regions"])
                        if (risk and executed) or (tight_forward and (executed or not reviewed)):
                            interruption = "REOBSERVE_FORWARD"
                            break
                        opening = geometry.opening_alignment()
                        if opening:
                            if opening["action"] == "realign":
                                interruption = "ALIGN_BEFORE_ENTRY"
                                break
                            prior = self._last_observed_opening
                            if (executed or self._last_observed_step != len(self.actions) or not prior
                                    or abs(prior["normal_right_deg"] - opening["normal_right_deg"]) > self.camera.turn_angle / 2
                                    or any(opening[key] < prior[key] - 0.02 for key in ("left_gap_m", "right_gap_m"))):
                                interruption = "REOBSERVE_FORWARD"
                                break
                        passed_edge = self._passed_tight_edge if not edge and not risk else None
                        if edge:
                            edge_reviewed = (self._last_observed_step == len(self.actions)
                                             and self._last_observed_edge == edge)
                            if executed or not edge_reviewed:
                                interruption = "REOBSERVE_FORWARD"
                                break
                        observe_after_forward = bool(opening or edge or passed_edge or person_box is not None)
                        # On a model-selected single step these remain advisories.
                        # Re-evaluate before every queued forward, including blind
                        # flanks where only the expanded capsule makes contact.
                        observed_warning = self._forward_warning(include_margin=True) or {}
                        advisory = observed_warning.get("evidence") in ("mapped_clearance_margin", "historical_occupancy")
                        if advisory:
                            batch_risk = dict(observation_id=self.current_id,
                                reason="safety_margin" if observed_warning["evidence"] == "mapped_clearance_margin" else "historical_occupancy")
                        if executed and advisory:
                            interruption = "REOBSERVE_FORWARD"
                            break
                        hint = self._review_stalled_sweep(geometry, risk, observed_warning)
                        if hint:
                            interruption = "REVIEW_STALLED_SWEEP"
                            break
                        warning = self._forward_warning(pictured_box)
                        if warning:
                            key = (len(self.actions), warning["evidence"], warning.get("sweep_region"))
                            region = warning.get("clipped_person_region")
                            person_key = (key, region, tuple(warning.get("clipped_edges", ())))
                            if (self._reported_forward_warning != key or
                                    (region and self._reported_person_warning != person_key)):
                                self._reported_forward_warning = key
                                if region:
                                    self._reported_person_warning = person_key
                                interruption = "REVIEW_DEPTH_WARNING"
                                break
                        queued = len(requested) - len(executed) - int(requested[-1] == "STOP")
                        if executed and queued >= 2 and not (observe_after_forward or risk or warning or near_floor_hidden):
                            approach = geometry.approach_cross_section()
                            # Re-picture before a batch reaches the measured depth slice.
                            if (approach and queued*self.camera.forward_step + self.camera.robot_radius
                                    >= approach["range_m"] - self.camera.forward_step/2):
                                opening = approach
                                interruption = "REOBSERVE_FORWARD"
                                break
                        tight_forward = tight_forward or observe_after_forward or bool(warning) or advisory
                    interruption, progress = self._atomic(action, ident, "codex")
                    executed.append(action)
                    if observe_after_forward:
                        self._view_needs_observe = True
                    if edge:
                        self._passed_clipped_flanks = geometry.clipped_occluded_flanks(edge)
                        flanks = self._occluded_flanks(risk, edge)
                        self._passed_tight_edge = "both" if len(flanks) == 2 else next(iter(flanks), None)
                    if interruption:
                        break  # The remaining actions, including STOP, are not executed.
                    if (action == "MOVE_FORWARD" and progress is None and self.spatial_mode == "active"
                            and len(executed) < len(requested) and requested[len(executed)] == "MOVE_FORWARD"
                            and not self.done):
                        interruption = "MOTION_UNVERIFIED"
                        break
                    if reviewing_forward and len(executed) < len(requested) and not self.done:
                        interruption = "ROUTE_RECHECK"
                        break
                if not self.done and not interruption and self._begin_route_recheck():
                    interruption = "ROUTE_RECHECK"
                requested_executed = len(executed)
                if (not self.done and self.max_steps < 500
                        and self.remaining == 1):
                    self._atomic("STOP", ident, "budget_guard")
                    executed.append("STOP")
                result = self.status()
                if (self.spatial_mode == "active" and self.mapper and executed
                        and executed[-1] == "MOVE_FORWARD" and progress is not None
                        and self.mapper.record.get("stationary") is True):
                    result["spatial"] = "Spatial: measured forward displacement %.3fm." % self.mapper.record["moved_m"]
                result.update(status=("DONE" if self.done else interruption or "RUNNING"),
                              executed=executed, requested=requested)
                if (result["status"] == "RUNNING" and executed[-1:] == ["MOVE_FORWARD"]
                        and self.spatial_mode == "active" and progress is None):
                    result["motion_feedback"] = "RGB-D could not verify displacement."
                if interruption:
                    result["skipped_count"] = len(requested) - requested_executed
                    result["motion_feedback"] = FORWARD_INTERRUPTION_FEEDBACK[interruption]
                    if interruption in ("LOW_FORWARD_PROGRESS", "SHORT_FORWARD_STEP", "SIDE_SLIDE", "NO_VISUAL_PROGRESS"):
                        result["contact_risk"] = "possible_contact"
                        result["motion_feedback"] = "Forward interrupted. Possible contact. " + result["motion_feedback"]
                        self._view_needs_observe = True
                    if interruption == "REOBSERVE_FORWARD" and batch_risk:
                        result["forward_batch_risk"] = batch_risk
                    if interruption == "REVIEW_DEPTH_WARNING":
                        result["forward_warning"] = warning
                        if warning.get("clipped_person_region"):
                            result["motion_feedback"] = (
                                "The person is cut off in the reviewed RGB and depth memory flags this line. "
                                "Inspect a wider line and verify its near-side clearance before advancing.")
                    if (interruption in ("SHORT_FORWARD_STEP", "LOW_FORWARD_PROGRESS", "SIDE_SLIDE")
                            and self._slide_right_m is not None):
                        result["lateral_right_m"] = self._slide_right_m
                        if self._slide_flank:
                            result["drift_flank"] = self._slide_flank
                        if interruption != "SIDE_SLIDE":
                            side = "right" if self._slide_right_m > 0 else "left"
                            result["motion_feedback"] = (
                                f"The short step deflected {side}. If RGB-D shows room toward the passage centre "
                                f"on the {side}, reposition there before turning back across the stalled line.")
                    if interruption == "RECHECK_PERSON":
                        result["person_risk"] = {"observation_id": self.current_id, **person_risk}
                        result["motion_feedback"] = (
                            "The same near obstruction persists. Check clearance at this opening in the returned view."
                            if person_risk.get("same_stance_comparison") and person_risk["reason"] != "missing_depth"
                            else "Forward paused. Check the indicated region in the returned RGB-D.")
                    if opening and interruption in ("ALIGN_BEFORE_ENTRY", "REOBSERVE_FORWARD"):
                        result["opening_alignment"] = opening
                    if risk is not None:
                        result["near_body_risk"] = risk
                        patches = risk.get("affected_regions", [])
                        if interruption in ("FORWARD_BLOCKED", "REALIGN_FOR_CLEARANCE") and len(patches) == 1:
                            side = patches[0]["region"].split("_")[0]
                            if side in ("left", "right"):
                                away = "left" if side == "right" else "right"
                                result["motion_feedback"] = (
                                    f"The {side} edge is tight. If the passage centre is to the {away}, "
                                    f"turn {away} and check the returned view before advancing.")
                    if edge and interruption == "REOBSERVE_FORWARD":
                        result["occluded_side"] = edge
                    if interruption in ("LOW_FORWARD_PROGRESS", "SHORT_FORWARD_STEP", "SIDE_SLIDE"):
                        result["forward_progress_m"] = round(progress, 4)
                if not self.done and self.remaining <= 4:
                    result["finish_hint"] = "Reserve STOP. If ending this attempt, execute STOP before reporting."
                if not self.done:
                    if self._route_recheck_steps:
                        result["route_recheck_steps"] = self._route_recheck_steps
                    if self._route_recheck_steps or interruption == "ROUTE_RECHECK":
                        result["route_context"] = self._route_context()
                    if interruption != "REVIEW_STALLED_SWEEP":
                        hint = self._motion_hint(executed)
                    if hint:
                        result["motion_hint"] = hint
        except (ValueError, RuntimeError) as error:
            result = self.status()
            result.update(status="TOOL_ERROR", error=str(error))
            if isinstance(requested, list):
                result["requested"] = requested
                result["executed"] = self.actions[action_start:]
                result["skipped_count"] = max(
                    0, len(requested) - len(result["executed"]))
        rgb = depth = None
        if (return_view and result["status"] not in ("ALREADY_DONE", "TOOL_ERROR")
                and (result.get("executed") or (tool == "step" and self.current_id != self._last_observed_id))
                and (tool == "step" or not self.done)):
            try:
                info, rgb, depth = self._observation_payload(arguments.get("include_depth"))
            except Exception:
                self._view_needs_observe = True
                result["view_error"] = ("Final view unavailable." if self.done else
                                        "View unavailable. Call observe() before moving forward.")
            else:
                if risk_view_id is not None and risk_view_id != self.current_id:
                    # Body clearance describes the pictured frame; motion feedback describes the attempt.
                    for key in ("near_body_risk", "occluded_side", "opening_alignment"):
                        result.pop(key, None)
                if "opening_alignment" in info:
                    result.pop("opening_alignment", None)  # Use the assessment for the returned RGB-D.
                if "motion_hint" in info:
                    result["motion_hint"] = dict(result.get("motion_hint", {}), **info["motion_hint"])
                # Action receipt first, then metadata for the returned RGB and Depth.
                result.update({k: v for k, v in info.items() if k not in result})
        if note:
            result["evidence"] = note
        self._end_tool(ident, tool, arguments, result)
        if self.done:
            self.finish()
        return result, rgb, depth

    def status(self):
        return {
            "episode_id": self.episode_id,
            "executed_actions": len(self.actions),
            "remaining_actions": self.remaining,
            "last_observation_id": self.current_id,
            "done": self.done,
            "reason": self.end_reason,
        }

    def finish(self):
        if self.finalized:
            return
        self.finalized = True
        integrity_failure = self.end_reason in (
            "post_action_processing_exception",
            "habitat_action_exception", "habitat_action_rejected")
        completed = bool(not integrity_failure and self.actions and (
            self.actions[-1] == "STOP" or len(self.actions) == 500))
        if completed:
            check_rows([{"episode_id": self.episode_id,
                         "actions": self.actions}], [self.episode_id])
        summary = {
            "episode_id": self.episode_id,
            "architecture": "codex_mcp_v1",
            "completed": completed,
            "stop_reason": self.end_reason or "session_ended_without_stop",
            "steps": len(self.actions),
            "move_forward_steps": self.actions.count("MOVE_FORWARD"),
            "turn_steps": self.actions.count("TURN_LEFT") + self.actions.count("TURN_RIGHT"),
            "look_steps": self.actions.count("LOOK_UP") + self.actions.count("LOOK_DOWN"),
            "tool_calls": self.tool_count,
            "seconds": time.monotonic() - self.started,
            "official_metrics_available": False,
        }
        measured = self.evaluator.finish(completed, self.actions)
        summary["simulator_metric_capture"] = dict(
            file="simulator_metrics.json",
            available=measured["available"], complete=measured["complete"],
            official=False)
        atomic_json(self.directory / "summary.json", summary)
        if completed:
            row = {"episode_id": self.episode_id, "actions": self.actions}
            atomic_json(self.directory / "result.json", {
                "row": row,
                "validated_by": "check_rows",
            })
            # Match the original run_api_agent.py root-level diagnostic format.
            # One-episode runs are never full official split submissions.
            if not self.batch_mode:
                atomic_json(self.directory.parents[1] /
                            (self.split + ".diagnostic.json"), {
                            "format_version": 1, "split": self.split,
                            "episodes": [row],
                        })
        else:
            atomic_json(self.directory / "failure.json", {
                "reason": summary["stop_reason"],
                "actions_executed": len(self.actions),
                "not_an_official_submission": True,
            })
        if not self.batch_mode:
            publish_run_metrics(self.directory.parents[1],
                                {self.split: [self.episode_id]})
