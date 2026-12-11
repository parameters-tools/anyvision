"""Local model registry stored at ~/.anyvision/models.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REGISTRY_DIR = Path.home() / ".anyvision"
REGISTRY_PATH = REGISTRY_DIR / "models.json"


def _load_raw() -> dict[str, Any]:
    if not REGISTRY_PATH.exists():
        return {"models": {}}
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"models": {}}


def _save_raw(data: dict[str, Any]) -> None:
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_model_entry(model_id: str, entry: dict[str, Any]) -> None:
    data = _load_raw()
    data.setdefault("models", {})[model_id] = entry
    _save_raw(data)


def remove_model_entry(model_id: str) -> None:
    data = _load_raw()
    models = data.get("models", {})
    if model_id in models:
        del models[model_id]
        _save_raw(data)


def list_models() -> list[dict[str, Any]]:
    data = _load_raw()
    return list(data.get("models", {}).values())


def resolve_model(query: str) -> dict[str, Any] | None:
    """Resolve by exact repo_id or short model name (the part after '/')."""
    data = _load_raw()
    models: dict[str, dict[str, Any]] = data.get("models", {})
    if query in models:
        return models[query]
    matches = [
        entry
        for repo_id, entry in models.items()
        if repo_id.split("/")[-1].lower() == query.lower()
    ]
    if len(matches) == 1:
        return matches[0]
    return None
