# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Persistent settings (tool locations), stored as JSON; environment variables take precedence."""
from __future__ import annotations

import json
import os
import tempfile

_ENV = {"siril": "ASTROLAB_SIRIL", "graxpert": "ASTROLAB_GRAXPERT", "stretchlab": "ASTROLAB_STRETCHLAB",
        "rcastro": "ASTROLAB_RCASTRO", "siril_scripts": "ASTROLAB_SIRIL_SCRIPTS", "cc_models": "ASTROLAB_CC_MODELS"}


def path() -> str:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "AstroLab", "settings.json")


def load(*, strict: bool = False) -> dict:
    try:
        with open(path(), encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("settings must be a JSON object")
        return data
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        if strict:
            raise
        return {}


def save(data: dict) -> None:
    p = path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".settings-", suffix=".tmp", dir=os.path.dirname(p))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, allow_nan=False)
        os.replace(temporary, p)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def tool_path(name: str) -> str | None:
    env = os.environ.get(_ENV.get(name, ""))
    if env and os.path.isfile(env):
        return env
    p = load().get("tools", {}).get(name)
    return p if p and os.path.isfile(p) else None


def folder_path(name: str) -> str | None:
    """Like :func:`tool_path`, for a folder (for example ``siril_scripts``)."""
    env = os.environ.get(_ENV.get(name, ""))
    if env and os.path.isdir(env):
        return env
    p = load().get("tools", {}).get(name)
    return p if p and os.path.isdir(p) else None


def set_tool_path(name: str, value: str) -> None:
    d = load()
    d.setdefault("tools", {})[name] = value
    save(d)


def set_comparison(value: dict) -> None:
    set_section("comparison", value)


def set_section(name: str, value) -> None:
    d = load(strict=True)
    d[name] = value
    save(d)
