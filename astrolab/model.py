# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Data model: a candidate is one tool run (or imported file) on the shared input."""
from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass, field

import numpy as np

_uids = itertools.count(1)

SUBTRACT = "subtract"
DIVIDE = "divide"


@dataclass(eq=False)
class Candidate:
    label: str
    tool: str
    params: dict = field(default_factory=dict)
    uid: int = field(default_factory=lambda: next(_uids))
    output: np.ndarray | None = None          # (C, H, W) float32, corrected image, full resolution
    model: np.ndarray | None = None           # (C, h, w) background model at analysis resolution
    model_factor: int = 1                     # full-resolution pixels per model pixel
    model_source: str = "none"                # native | derived | none
    correction: str = SUBTRACT
    tool_version: str = ""
    runtime_s: float = 0.0
    status: str = "pending"                   # pending | running | done | failed | cancelled
    error: str = ""
    log: str = ""
    warnings: list[str] = field(default_factory=list)
    report: object | None = None              # metrics.bge.BgeReport
    strength: float = 1.0                     # blend between input and tool output, 0-1
    enabled: bool = True                      # included in automatic and Run all processing
    settings_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def ok(self) -> bool:
        return self.status == "done" and self.output is not None


def derive_model(inp: np.ndarray, out: np.ndarray, correction: str = SUBTRACT) -> np.ndarray:
    """Background model implied by an input/output pair (subtract: I - O, divide: I / O).
    Works on any resolution, so it is normally called on block-averaged arrays."""
    if correction == DIVIDE:
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(np.abs(out) > 1e-12, inp / out, 1.0)
        return m.astype(np.float32)
    return (inp - out).astype(np.float32)
