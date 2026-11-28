"""Minimal dependency-free MCP stdio transport for the Codex HA-VLN adapter.

MCP uses one JSON-RPC message per line over stdio. Keep stdout exclusively
for protocol messages: Habitat libraries may print during tool execution.
"""
from contextlib import redirect_stdout
import json
import sys


EVIDENCE = {"type": "string", "minLength": 1, "maxLength": 160,
            "description": "One newly visible route cue from the last returned RGB, including its relation to you."}

EVIDENCE_POINT = {"type":"array","minItems":2,"maxItems":2,
                  "items":{"type":"number","minimum":0,"maximum":1},
                  "description":"For a fixed landmark identifying a turn or STOP, mark a visible point [x,y] on its surface (0..1). For a crossing, omit to record your stance."}

ROUTE_NEXT = {"type": "string",
              "description": "After a completed turn or crossing, copy a distinctive short excerpt (up to 120 characters) of the next instructed movement. For a sighting or detour, use evidence alone."}

TOOLS = [
    {
        "name": "observe",
        "description": (
            "Observe in place, or turn/tilt in order and observe the final view. Each executed turn or tilt uses one action. "
            "Return compact metadata, then the current RGB and matching Depth images. "
            "near_body_risk gives measured left/center/right regions. "
            "Depth flags indicate a blocked sweep, missing evidence, or a close edge worth inspecting from below. "
            "A recent stall may also include a direction relative to the view."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"evidence": EVIDENCE, "evidence_point": EVIDENCE_POINT, "route_next": ROUTE_NEXT, "actions": {"type": "array", "items": {"type": "string", "enum": [
                "TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN"]}}},
            "additionalProperties": False,
        },
    },
    {
        "name": "step",
        "description": (
            "Move forward one or more steps, or finish with STOP. Only executed actions use the budget. "
            "Returns the receipt and latest RGB and Depth, including on a safety interruption. "
            "FORWARD_BLOCKED means Depth shows an obstacle in the "
            "next step's body path. REOBSERVE_FORWARD asks you to inspect the returned view, or use observe if missing. "
            "ROUTE_RECHECK flags a possible reversal. Check the next landmark. "
            "SHORT_FORWARD_STEP, LOW_FORWARD_PROGRESS or NO_VISUAL_PROGRESS end the batch after "
            "an attempted forward. Observe and realign or reroute. MOTION_UNVERIFIED pauses repeated forwards. "
            "If post-action capture fails, the TOOL_ERROR receipt still lists "
            "actions already executed; never repeat those actions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array", "minItems": 1,
                    "items": {"type": "string", "enum": [
                        "MOVE_FORWARD", "STOP",
                    ]},
                },
                "evidence": EVIDENCE, "evidence_point": EVIDENCE_POINT, "route_next": ROUTE_NEXT,
                "person_box": {
                    "type": "array", "minItems": 4, "maxItems": 4,
                    "items": {"type": "number", "minimum": 0, "maximum": 1},
                    "description": "When advancing past a nearby person, bound them in the latest RGB: [left,top,right,bottom], normalized 0..1.",
                },
            },
            "required": ["actions"],
            "additionalProperties": False,
        },
    },
]


MAP_NAMES = ("query_local_map", "query_navigation_history", "get_bev_image")
MAP_TOOLS = [
    {"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": props, "additionalProperties": False}}
    for name, description, props in (
        (MAP_NAMES[0], "Measured corridor geometry, hazards and gaps in coverage. Angles are right-positive.", {
            "angle_deg": {"type": "number", "minimum": -180, "maximum": 180},
            "distance_m": {"type": "number", "exclusiveMinimum": 0},
            "surface_point": dict(EVIDENCE_POINT, description="Optional [x,y] on an identified object when its distance matters."),
            "candidates": {"type": "boolean", "description":"Include measured openings and visible tread directions. Unobserved floor has unknown clearance."}}),
        (MAP_NAMES[1], "Measured motion, visits, nearest keyframe and visual notes.", {"evidence_text": {"type":"string","minLength":1,"maxLength":80,"description":"Match a note by phrase or select its exact observation ID."},
            "include_evidence_rgb": {"type":"boolean","description":"With evidence_text, return the latest matching historical RGB to compare landmarks or a crossing."}}),
        (MAP_NAMES[2], "Local BEV with numbered visual evidence markers and legend.", {}))]


class MCPServer:
    def __init__(self, episode, reader=None, writer=None):
        self.episode = episode
        self.reader = reader if reader is not None else sys.stdin
        self.writer = writer if writer is not None else sys.stdout

    def _reply(self, payload):
        self.writer.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        self.writer.flush()

    def _dispatch(self, method, params):
        if method == "initialize":
            # Compatible tool wire shapes are shared across these versions.
            protocol = params.get("protocolVersion", "2025-06-18")
            return {
                "protocolVersion": protocol,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "havln-codex", "version": "0.1.0"},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS + (MAP_TOOLS if getattr(self.episode, "spatial_mode", "off") == "active" else [])}
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be an object")
            if name == "observe":
                # Older clients may still send the previously advertised option.
                include_depth = arguments.get("include_depth")
                if (arguments.keys() - {"actions", "include_depth", "evidence", "evidence_point", "route_next"} or
                        ("include_depth" in arguments and type(include_depth) is not bool) or
                        ("actions" in arguments and not isinstance(arguments["actions"], list))):
                    raise ValueError("observe accepts actions, evidence and optional legacy include_depth")
                with redirect_stdout(sys.stderr):
                    info, rgb_data, depth_data = self.episode.observe(**arguments)
            elif name in MAP_NAMES and getattr(self.episode, "spatial_mode", "off") == "active":
                with redirect_stdout(sys.stderr):
                    info, image = self.episode.map_query(name, arguments)
                content = [{"type": "text", "text": json.dumps(info)}]
                if image:
                    content.append({"type": "image", "mimeType": "image/png", "data": image})
                return {"content": content, "isError": info.get("status") == "TOOL_ERROR"}
            elif name == "step":
                if arguments.keys() - {"actions", "person_box", "evidence", "evidence_point", "route_next"}:
                    raise ValueError("step expects actions, optional person_box and optional evidence")
                with redirect_stdout(sys.stderr):
                    info, rgb_data, depth_data = self.episode.step(
                        arguments.get("actions"), person_box=arguments.get("person_box"),
                        evidence=arguments.get("evidence"), evidence_point=arguments.get("evidence_point"), route_next=arguments.get("route_next"), return_view=True)
            else:
                raise ValueError("Unknown navigation tool: " + str(name))
            content = [{"type": "text", "text": json.dumps(info, ensure_ascii=False)}]
            content.extend({"type": "image", "data": data, "mimeType": "image/png"}
                           for data in (rgb_data, depth_data) if data is not None)
            return {"content": content, "isError": info.get("status") == "TOOL_ERROR"}
        raise LookupError("Unsupported MCP method: " + str(method))

    def serve(self):
        for line in self.reader:
            if not line.strip():
                continue
            request_id = None
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("Expected a JSON-RPC object")
                request_id = request.get("id")
                method = request.get("method")
                if not isinstance(method, str):
                    raise ValueError("Missing JSON-RPC method")
                if method.startswith("notifications/"):
                    continue
                # A notification has no id and must not receive a reply.
                if "id" not in request:
                    continue
                result = self._dispatch(method, request.get("params") or {})
                self._reply({"jsonrpc": "2.0", "id": request_id, "result": result})
            except Exception as error:
                if request_id is not None:
                    self._reply({
                        "jsonrpc": "2.0", "id": request_id,
                        "error": {"code": -32603, "message": str(error)},
                    })
                else:
                    sys.stderr.write("MCP input error: " + str(error) + "\n")
