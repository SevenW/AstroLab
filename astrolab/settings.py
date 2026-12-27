# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Persistent settings (tool locations), stored as JSON; environment variables take precedence."""
from __future__ import annotations

import json
import os

_ENV = {"siril": "ASTROLAB_SIRIL", "graxpert": "ASTROLAB_GRAXPERT"}


def path() -> str:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "AstroLab", "settings.json")


def load() -> dict:
    try:
        with open(path(), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save(data: dict) -> None:
    p = path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def tool_path(name: str) -> str | None:
    env = os.environ.get(_ENV.get(name, ""))
    if env and os.path.isfile(env):
        return env
    p = load().get("tools", {}).get(name)
    return p if p and os.path.isfile(p) else None


def set_tool_path(name: str, value: str) -> None:
    d = load()
    d.setdefault("tools", {})[name] = value
    save(d)
