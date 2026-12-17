"""Configuration loader for orchestrator/rules.yaml and repository paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES_PATH = REPO_ROOT / "orchestrator" / "rules.yaml"


def load_rules(path: str | Path | None = None) -> dict[str, Any]:
    """Load rules.yaml from explicit path, SWARM_RULES_PATH env, or repo default."""
    target = Path(path or os.environ.get("SWARM_RULES_PATH") or DEFAULT_RULES_PATH)
    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {target}")
    return data


def resolve_repo_path(path_str: str | Path) -> Path:
    """Resolve relative paths against the repository root."""
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()
