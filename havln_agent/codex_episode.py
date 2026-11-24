"""One isolated, tool-driven HA-VLN episode. No scheduler or cloud API client.

The controller only owns public Habitat observations, atomic action receipts,
the action budget and durable diagnostics. A Codex/MCP adapter owns the agent
conversation; neither side imports the existing NavigationAgent.
"""
from dataclasses import asdict
import base64
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .habitat_adapter import read_current_observation, read_planar_pose
from .perception import Geometry, adapt_observation, depth_image_url
from .replay_capture import ReplayRecorder
from .submission_contract import ACTIONS, atomic_json, check_rows
from .simulator_evaluation import SimulatorMetricCapture, publish_run_metrics


VIEW_ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN")
DEPTH_SEVERITY = {None: 0, "tight_clearance": 1, "margin_only": 2,
                  "sparse_overlap": 3, "approach_confirmed": 4, "narrowing_passage": 4,
                  "occluded_corner": 4, "likely_contact": 5}
REALIGN_PREDICTIONS = ("approach_confirmed", "narrowing_passage", "occluded_corner")
FORWARD_INTERRUPTION_FEEDBACK = {
    "FORWARD_BLOCKED": "Depth predicts contact on the next forward step. Observe and leave more room on the indicated side.",
    "CHECK_LOW_CLEARANCE": "Safety margin only. Realign, or inspect with LOOK_DOWN and observe, then return to level and observe before one forward step.",
    "UNVERIFIED_CLEARANCE": "Depth cannot verify room on the indicated side. Inspect that area. If it remains uncertain, realign before advancing.",
    "REALIGN_FOR_CLEARANCE": "Leave more room on the tighter side. Realign and observe before advancing.",
    "REOBSERVE_FORWARD": "Inspect the current view before continuing forward. Leave clearance and use one step near obstacles.",
    "REVIEW_DEPTH_WARNING": "Depth memory suggests risk on the next step. Check the near floor or flank, choose a wider line, or continue one step if the view supports it.",
    "ROUTE_RECHECK": "Possible reversal. Check the next landmark in a fresh view before continuing.",
    "LOW_FORWARD_PROGRESS": "The last forward action made little progress along its heading. Observe, then realign or reroute before trying again.",
    "SHORT_FORWARD_STEP": "The last step fell short. Check for a side slide or a person and choose a wider line if the same approach keeps falling short.",
    "SIDE_SLIDE": "The last forward step slid sideways. Observe the near flank and change the approach before repeating it.",
    "ALIGN_BEFORE_ENTRY": "The straight approach crowds an opening edge. While outside, stage in front of the middle, turn parallel to the passage, then observe before entering.",
    "REVISITED_APPROACH": "You have returned to an earlier approach. Verify the floor, ordered landmarks and intended branch before advancing.",
    "RESTORE_LEVEL": "Return the camera to level and observe before moving forward.",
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
        self._view_needs_observe = False
        self._last_observed_risk = False
        self._last_observed_gaps = {}
        self._last_observed_opening = None
        self._previous_forward_blocked = False
        self._previous_forward_short = False
        self._reported_forward_warning = None
        self._person_refusals = set()
        self._junctions = []
        self._last_observed_edge = None
        self._passed_tight_edge = None
        self._passed_clipped_flanks = set()
        self._low_step_covered = False
        self._low_view_depth = None
        self._low_clear_flanks = set()
        self._low_blind_risk = None
        self._low_front_margin = {}
        self._forward_run_heading = 0.0
        self._forward_run_length = 0
        self._route_recheck_steps = 0
        self._turn_total_deg = 0.0
        self._turn_net_deg = 0.0
        self._recent_stalls = []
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

    def _forward_risk(self, geometry, live, edge):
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

    def _blocked_depth_map(self):
        if self.spatial_mode != "active" or self.mapper is None or self.pitch_deg != 0:
            return None
        record = self.mapper.record
        if record.get("observation_id") == self.current_id and record.get("quality") == "RELIABLE":
            front = record.get("front", {})
            if front.get("step_state") == "BLOCKED":
                return front
        return None

    def _forward_warning(self):
        front = self._blocked_depth_map()
        return self._depth_warning(front, self.camera, self._previous_forward_blocked, self._previous_forward_short)

    @staticmethod
    def _depth_warning(front, camera, previously_blocked, short_step):
        if not front or (previously_blocked and not short_step):
            return None
        if front.get("height_edge_within_step"):
            evidence = "mapped_height_edge"
        elif front.get("dynamic_m") is not None and front["dynamic_m"] <= camera.forward_step + camera.robot_radius:
            evidence = "possible_moving_obstacle"
        else:
            evidence = "mapped_occupancy"
        return dict(evidence=evidence, estimated_sweep_entry_m=front.get("sweep_contact_m"),
                    source="rgbd_map", pose="RELIABLE")

    def _record_low_view(self, geometry, live):
        self._low_view_depth = (geometry.pitch_deg, geometry.depth)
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

    def observe(self, *, include_depth=None):
        ident = self._start_tool("observe")
        # Re-render through the public sensor suite; no privileged pose/goal data.
        if not self.done:
            self._refresh_observation()
        frame = Image.fromarray(self.current.rgb)
        buffer = io.BytesIO()
        frame.save(buffer, format="PNG")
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
        if self._recent_stalls and not self.done:
            hint = self._motion_hint(())
            if hint:
                info["motion_hint"] = hint
        arguments = {} if include_depth is None else {"include_depth": include_depth}
        if self.spatial_mode == "active":
            warning = self._forward_warning() if not self.done else None
            if warning:
                info["forward_warning"] = warning
                self._reported_forward_warning = (len(self.actions), warning["evidence"])
            summary = self.mapper.summary() if self.mapper else "Spatial: pose=LOST; mapper unavailable."
            if summary and summary != self.last_spatial_summary:
                info["spatial"] = summary
            self.last_spatial_summary = summary
        self._end_tool(ident, "observe", arguments, dict(info, status="OK"))
        if stall_inspection:
            self._stall_depth_pending = False
        self._last_observed_view = view
        self._last_observed_step = len(self.actions)
        self._last_observed_id = self.current_id
        self._view_needs_observe = False
        self._last_observed_risk = has_risk
        self._last_observed_gaps = {
            r["region"]: r["swept_clearance_m"] for r in (body_risk or {}).get("affected_regions", [])
            if "swept_clearance_m" in r}
        self._last_observed_opening = opening
        self._last_observed_edge = occluded_side
        return info, base64.b64encode(buffer.getvalue()).decode("ascii"), depth_data

    def map_query(self, name, arguments):
        ident = self._start_tool(name)
        data = None
        try:
            if self.mapper is None:
                raise ValueError(self.map_error or "mapper unavailable")
            answer = self.mapper.query(name, **arguments)
            if isinstance(answer, bytes):
                data = base64.b64encode(answer).decode("ascii")
                answer = {"pose": self.mapper.quality, "image": "bev"}
            result = dict(answer, observation_id=self.current_id,
                          observation_age_s=round(max(0., time.monotonic()-self.mapper.stamp),2))
        except Exception as error:
            result = dict(status="TOOL_ERROR", pose="LOST", error=str(error)[:180],
                          observation_id=self.current_id)
        self._end_tool(ident,name,arguments,result)
        return result,data

    def _begin_route_recheck(self):
        if self._route_recheck_steps or self._forward_run_length < 2:
            return False
        turn_from_run = (self._heading_deg - self._forward_run_heading + 180) % 360 - 180
        if abs(turn_from_run) < 150:
            return False
        self._route_recheck_steps = 2
        return True

    def _motion_hint(self, executed):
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
        recent = [(idx, heading) for idx, heading in self._recent_stalls
                  if len(self.actions) - 1 - idx <= 16]
        if recent:
            # R positive, L negative, relative to the *current* camera heading.
            hint["recent_stall_directions_deg"] = [
                (heading - self._heading_deg + 180) % 360 - 180
                for _, heading in recent
            ]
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

    def _atomic(self, action, tool_id, origin):
        before = self.current_id
        forward = action == "MOVE_FORWARD"
        before_rgb = self.current.rgb if forward else None
        pose_before = read_planar_pose(self.env) if forward and self.spatial_mode == "off" else None
        rgbd_before = self.mapper.record if forward and self.spatial_mode == "active" and self.mapper else None
        blocked_before = forward and bool(self._blocked_depth_map())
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
        revisited = False
        interruption = None
        if forward:
            position_after = None
            if pose_before is not None:
                pose_after = read_planar_pose(self.env)
                if pose_after is not None:
                    position_after = pose_after[0]
            elif rgbd_before is not None and self.mapper:
                pose_before, position_after = self._registered_forward_poses(
                    rgbd_before, self.mapper.record, before, self.current_id)
            if position_after is not None:
                position, heading = pose_before
                delta = position_after - position
                progress = float(delta @ heading)
                lateral = abs(float(delta[0] * heading[1] - delta[1] * heading[0]))
                revisited = self._revisited_approach(position, position_after)
                if progress < self.camera.forward_step * 0.20:
                    interruption = "LOW_FORWARD_PROGRESS"
                elif progress < self.camera.forward_step * 0.90:
                    interruption = "SHORT_FORWARD_STEP"
                    self._view_needs_observe = True
                elif lateral > self.camera.forward_step * 0.10:
                    interruption = "SIDE_SLIDE"
                    self._view_needs_observe = True
            elif np.array_equal(before_rgb, observation.rgb):
                interruption = "NO_VISUAL_PROGRESS"
        if action in VIEW_ACTIONS:
            self._view_needs_observe = True
        if forward:
            self._person_refusals.clear()
        if forward or action in ("TURN_LEFT", "TURN_RIGHT"):
            self._passed_tight_edge = None
            self._passed_clipped_flanks.clear()
            self._low_step_covered = False
            self._low_view_depth = None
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
            self._previous_forward_blocked = blocked_before
            self._previous_forward_short = rgbd_before is not None and interruption in (
                "LOW_FORWARD_PROGRESS", "SHORT_FORWARD_STEP", "SIDE_SLIDE")
            heading = self._heading_deg % 360
            if progress is not None and not interruption:
                self._forward_run_length = (self._forward_run_length + 1
                                            if heading == self._forward_run_heading else 1)
                self._forward_run_heading = heading
            else:
                self._forward_run_length = 0
            if not interruption and self._route_recheck_steps:
                self._route_recheck_steps -= 1
            if interruption:
                self._recent_stalls.append((index, self._heading_deg))
                self._recent_stalls = self._recent_stalls[-2:]
                self._stalled_heading = heading if interruption == "LOW_FORWARD_PROGRESS" else None
                if not self._stall_depth_used:
                    self._stall_depth_pending = True
                    self._stall_depth_used = True
            else:
                self._turn_total_deg = 0.0
                self._turn_net_deg = 0.0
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
        if progress is not None:
            row["forward_progress_m"] = round(progress, 4)
            if rgbd_before is not None:
                row["motion_source"] = "rgbd_odometry"
        if interruption == "NO_VISUAL_PROGRESS":
            row["motion_feedback"] = "rgb_unchanged"
        elif interruption == "LOW_FORWARD_PROGRESS":
            row["motion_feedback"] = "low_forward_progress"
        elif interruption == "SHORT_FORWARD_STEP":
            row["motion_feedback"] = "short_forward_step"
        elif interruption == "SIDE_SLIDE":
            row["motion_feedback"] = "side_slide"
            row["lateral_displacement_m"] = round(lateral, 4)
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

    def step(self, requested, person_box=None):
        ident = self._start_tool("step")
        args = {"actions": requested}
        action_start = len(self.actions)
        try:
            if self.done:
                result = self.status()
                result["status"] = "ALREADY_DONE"
            else:
                if (not isinstance(requested, list) or not requested
                        or any(not isinstance(a, str) or a not in ACTIONS
                               for a in requested)):
                    raise ValueError("actions must be a non-empty list of six legal action names")
                if "STOP" in requested[:-1]:
                    raise ValueError("STOP may only be the final action in a batch")
                if ("MOVE_FORWARD" in requested
                        and any(action in VIEW_ACTIONS for action in requested)):
                    raise ValueError(
                        "Put TURN/LOOK in a separate step call. Observe and wait for "
                        "the view before requesting MOVE_FORWARD.")
                if person_box is not None:
                    if (requested[0] != "MOVE_FORWARD" or not isinstance(person_box, list)
                            or len(person_box) != 4 or not all(type(n) in (int, float) and 0 <= n <= 1 for n in person_box)
                            or person_box[0] >= person_box[2] or person_box[1] >= person_box[3]):
                        raise ValueError("person_box requires a forward action and normalized [left,top,right,bottom]")
                    args["person_box"] = person_box
                # A final STOP is reserved for diagnostic budgets under 500,
                # so their action rows remain valid for the official contract.
                available = self.remaining if self.max_steps == 500 else max(0, self.remaining - 1)
                if len(requested) > available and not (
                        len(requested) == self.remaining and requested[-1] == "STOP"):
                    raise ValueError("batch exceeds remaining action budget; reserve final STOP")
                executed = []
                interruption = None
                risk = None
                progress = None
                tight_forward = False
                person_risk = opening = None
                for action in requested:
                    if self.done:
                        break
                    reviewing_forward = False
                    edge = None
                    observe_after_forward = False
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
                            if person_risk:
                                interruption = "RECHECK_PERSON"
                                self._view_needs_observe = True
                                break
                        if not executed:
                            # Refresh after time spent in the model call. Later
                            # actions use the immediately preceding step's frame.
                            try:
                                self._refresh_observation()
                            except (ValueError, RuntimeError, OSError) as error:
                                raise RuntimeError("Could not refresh RGB-D before MOVE_FORWARD") from error
                        geometry = Geometry(self.current, self.camera, margin=0.0)
                        if person_box is not None:
                            person_risk = geometry.person_pass_risk(person_box)
                        if person_risk:
                            interruption = "RECHECK_PERSON"
                            self._view_needs_observe = True
                            break
                        edge = geometry.occluded_side()
                        risk = self._forward_risk(geometry, geometry.forward_body_risk(), edge)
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
                        warning = self._forward_warning()
                        if warning:
                            key = (len(self.actions), warning["evidence"])
                            if self._reported_forward_warning != key:
                                self._reported_forward_warning = key
                                interruption = "REVIEW_DEPTH_WARNING"
                                break
                        tight_forward = tight_forward or observe_after_forward or bool(warning)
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
                    result["spatial"] = "Spatial: pose=RELIABLE; forward displacement %.3fm." % self.mapper.record["moved_m"]
                result.update(status=("DONE" if self.done else interruption or "RUNNING"),
                              executed=executed, requested=requested)
                if interruption:
                    result["skipped_count"] = len(requested) - requested_executed
                    result["motion_feedback"] = FORWARD_INTERRUPTION_FEEDBACK[interruption]
                    if interruption == "REVIEW_DEPTH_WARNING":
                        result["forward_warning"] = warning
                    if interruption == "RECHECK_PERSON":
                        heading = self._heading_deg % 360
                        result["person_risk"] = person_risk
                        if heading in self._person_refusals:
                            result["motion_feedback"] = "Same approach is still blocked. Seek a different safe line from outside the gap or retrace to the last junction."
                        self._person_refusals.add(heading)
                    if opening and interruption in ("ALIGN_BEFORE_ENTRY", "REOBSERVE_FORWARD"):
                        result["opening_alignment"] = opening
                    if risk is not None:
                        result["near_body_risk"] = risk
                    if edge and interruption == "REOBSERVE_FORWARD":
                        result["occluded_side"] = edge
                    if interruption in ("LOW_FORWARD_PROGRESS", "SHORT_FORWARD_STEP", "SIDE_SLIDE"):
                        result["forward_progress_m"] = round(progress, 4)
                if not self.done and self.remaining <= 4:
                    result["finish_hint"] = "Reserve STOP. If ending this attempt, execute STOP before reporting."
                if not self.done:
                    if self._route_recheck_steps:
                        result["route_recheck_steps"] = self._route_recheck_steps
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
        self._end_tool(ident, "step", args, result)
        if self.done:
            self.finish()
        return result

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
