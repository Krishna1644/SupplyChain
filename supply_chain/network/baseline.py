"""Load / save the network tuned (s,S) baseline (versioned under config/)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from supply_chain.config import PROJECT_ROOT

BASELINE_PATH = PROJECT_ROOT / "config" / "network_ss_baseline.json"

DEFAULT_PARAMS = {
    "store_s": 15,
    "store_S": 25,
    "warehouse_s": 40,
    "warehouse_S": 80,
}


def load_ss_baseline(path: Path | None = None) -> dict[str, Any]:
    target = path or BASELINE_PATH
    if not target.exists():
        return {
            "policy": "tuned_ss",
            "params": dict(DEFAULT_PARAMS),
            "future_goals": [],
        }
    return json.loads(target.read_text(encoding="utf-8"))


def save_ss_baseline(data: dict[str, Any], path: Path | None = None) -> Path:
    target = path or BASELINE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return target


def apply_baseline_to_agent(agent: dict[str, Any], baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    """Set agent to tuned (s,S) mode using versioned baseline params."""
    baseline = baseline or load_ss_baseline()
    params = baseline.get("params") or DEFAULT_PARAMS
    agent["enabled"] = True
    agent["mode"] = "ss"
    agent["store_s"] = int(params["store_s"])
    agent["store_S"] = int(params["store_S"])
    agent["warehouse_s"] = int(params["warehouse_s"])
    agent["warehouse_S"] = int(params["warehouse_S"])
    # Keep rules targets aligned for UI display
    agent["store_target"] = int(params["store_S"])
    agent["warehouse_target"] = int(params["warehouse_S"])
    return agent
