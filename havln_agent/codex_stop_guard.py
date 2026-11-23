"""One bounded Codex Stop reminder based only on the live navigation receipt."""
import json
import mmap
from pathlib import Path
import sys


def stop_decision(event, path):
    if event.get("stop_hook_active") or not path.is_file() or not path.stat().st_size:
        return {}
    # Image-bearing events can be large. Only decode the last completed tool.
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as log:
        end = len(log)
        while end:
            start = log.rfind(b"\n", 0, end - 1) + 1
            line = log[start:end]
            end = start
            if b'"mcp_tool_call"' not in line:
                continue
            try:
                record = json.loads(line)
                item = record.get("item", {})
                if (record.get("type") != "item.completed" or item.get("type") != "mcp_tool_call"
                        or item.get("server") != "havln" or item.get("tool") not in ("step", "observe")):
                    continue
                receipt = json.loads(item["result"]["content"][0]["text"])
            except (KeyError, IndexError, TypeError, ValueError):
                return {}
            if receipt.get("done") is False and receipt.get("remaining_actions", 0) > 0:
                return {"decision": "block", "reason": (
                    "Navigation is active with %d actions remaining. Continue from your current pose. "
                    "Try a different safe approach; if ending the attempt, execute STOP and await done=true."
                    % receipt["remaining_actions"])}
            return {}
    return {}


if __name__ == "__main__":
    print(json.dumps(stop_decision(json.load(sys.stdin), Path("havln-events.jsonl"))))
