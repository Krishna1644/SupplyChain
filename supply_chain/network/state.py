"""Load / save shared network state as JSON."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from supply_chain.config import PROJECT_ROOT
from supply_chain.network.models import seed_state

STATE_PATH = PROJECT_ROOT / "data" / "network_state.json"

_lock = threading.Lock()


def ensure_state_file(path: Path | None = None) -> Path:
    target = path or STATE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        save_state(seed_state(), target)
    return target


def load_state(path: Path | None = None) -> dict[str, Any]:
    target = ensure_state_file(path)
    with _lock:
        return json.loads(target.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any], path: Path | None = None) -> None:
    target = path or STATE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with _lock:
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)


def reset_state(path: Path | None = None) -> dict[str, Any]:
    state = seed_state()
    save_state(state, path)
    return state
