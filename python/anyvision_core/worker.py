"""Persistent NDJSON worker loop for anyvision-core."""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any

from .hf_ops import (
    STATE,
    delete_model,
    get_doctor,
    get_list,
    get_status,
    hit_image,
    inspect_model,
    load_model,
    pull_model,
)
from .protocol import emit_error, emit_ok


def handle_request(req: dict[str, Any]) -> bool:
    req_id = int(req.get("id", 0))
    cmd = req.get("cmd", "")

    try:
        if cmd == "ping":
            emit_ok(req_id, {"pong": True})
        elif cmd == "inspect":
            data = inspect_model(req_id, str(req["model_id"]))
            emit_ok(req_id, data)
        elif cmd == "pull":
            data = pull_model(req_id, str(req["model_id"]), str(req.get("dtype", "fp16")))
            emit_ok(req_id, data)
        elif cmd == "load":
            data = load_model(req_id, str(req["model"]), req.get("dtype"))
            emit_ok(req_id, data)
        elif cmd == "hit":
            data = hit_image(
                req_id,
                str(req["file_path"]),
                int(req.get("top_n", 5)),
                bool(req.get("recursive", False)),
            )
            emit_ok(req_id, data)
        elif cmd == "list":
            emit_ok(req_id, get_list())
        elif cmd == "status":
            emit_ok(req_id, get_status())
        elif cmd == "doctor":
            emit_ok(req_id, get_doctor())
        elif cmd == "delete":
            data = delete_model(req_id, str(req["model"]))
            emit_ok(req_id, data)
        elif cmd == "unload":
            was_loaded = STATE.unload()
            emit_ok(req_id, {"unloaded": was_loaded})
        elif cmd == "shutdown":
            STATE.unload()
            emit_ok(req_id, {"bye": True})
            return False
        else:
            emit_error(req_id, f"Unknown worker command: '{cmd}'")
    except Exception as exc:
        # Include concise error message; log traceback to stderr for debugging
        traceback.print_exc(file=sys.stderr)
        emit_error(req_id, str(exc))

    return True


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            emit_error(0, f"Invalid JSON request: {exc}")
            continue

        should_continue = handle_request(req)
        if not should_continue:
            break


if __name__ == "__main__":
    main()
