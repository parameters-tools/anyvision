"""NDJSON protocol helpers for stdin/stdout communication with the Rust orchestrator."""

from __future__ import annotations

import json
import sys
from typing import Any


def emit(payload: dict[str, Any]) -> None:
    """Write a single NDJSON line to stdout and flush immediately."""
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def emit_progress(req_id: int, stage: str, message: str) -> None:
    emit({
        "id": req_id,
        "type": "progress",
        "stage": stage,
        "message": message,
    })


def emit_ok(req_id: int, data: dict[str, Any] | None = None) -> None:
    emit({
        "id": req_id,
        "type": "ok",
        "data": data or {},
    })


def emit_error(req_id: int, error: str) -> None:
    emit({
        "id": req_id,
        "type": "error",
        "error": error,
    })
