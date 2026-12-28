# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""VeraLux Nox background extraction through Siril.

VeraLux Nox (siril-scripts ``VeraLux/VeraLux_Nox.py``) models the background as an elastic membrane
and subtracts it from the linear image.  The script only has a window, so Siril runs AstroLab's
launcher (``astrolab/sirilscripts/veralux_nox.py``) with ``pyscript``; the launcher calls the
script's engine with the window's settings.  Nox adds back one pedestal (the 0.1 percentile becomes
0.001) and clips to [0, 1]; the background metrics are offset-invariant and flag clipping.
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass

import numpy as np

from ..model import SUBTRACT
from .base import RunContext, RunResult, ToolError
from .siril import MIN_VERSION_PYSCRIPT, _quote, find_script

SCRIPT = "VeraLux_Nox.py"
LAUNCHER = "veralux_nox.py"
NOT_FOUND = (f"{SCRIPT} not found: update the scripts in Siril (Scripts > Get scripts), add its folder to "
             "Siril's script folders, or set the siril-scripts folder in File > Tool locations")


@dataclass
class NoxSpec:
    auto: bool = True               # AUTO-CALCULATE stiffness and rejection (the two values below are ignored)
    stiffness: float = 2.0          # membrane stiffness, 1 (elastic) to 4 (rigid); the window opens at 2.0
    rejection: int = 50             # signal rejection power, %; the window opens at 50
    automask: bool = True           # PSF auto-masking: findstar's stars are removed from the modelled copy

    def validate(self) -> None:
        if not 1.0 <= self.stiffness <= 4.0:
            raise ToolError("Nox stiffness must be between 1 and 4")
        if not 0 <= self.rejection <= 100:
            raise ToolError("Nox signal rejection must be between 0 and 100%")

    def args(self) -> list[str]:
        a = ["--auto"] if self.auto else [f"--stiffness={self.stiffness:g}", f"--aggression={int(self.rejection)}"]
        return a + ([] if self.automask else ["--no-automask"])

    def label(self) -> str:
        return "VeraLux Nox" + ("" if self.auto else f" (stiffness {self.stiffness:g}, rejection {self.rejection}%)")


def spec_to_dict(spec: NoxSpec) -> dict:
    return asdict(spec)


def script_version(log: str) -> str:
    """The Nox version the launcher prints (``VeraLux Nox 1.1.0: <path>``)."""
    m = re.search(r"VeraLux Nox ([\w.]+):", log or "")
    return m.group(1) if m else ""


def locate() -> str | None:
    """Path of VeraLux_Nox.py in Siril's script folders (``None`` when it is not installed)."""
    return find_script(SCRIPT)


def status(siril, version: tuple | None, script: str | None) -> tuple[bool, str]:
    """Whether Nox can run with this Siril adapter and the located ``script``."""
    ok, msg = siril.available()
    if not ok:
        return ok, msg
    if version is not None and version < MIN_VERSION_PYSCRIPT:
        return False, "VeraLux Nox runs as a Python script, which needs Siril 1.4+"
    return (True, script) if script else (False, NOT_FOUND)


def run(siril, inp: np.ndarray, spec: NoxSpec, ctx: RunContext, header=None,
        script: str | None = None) -> RunResult:
    from ..sirilscripts import path as launcher_path

    spec.validate()
    script = script or locate()
    if not script:
        raise ToolError(NOT_FOUND)
    cmd = " ".join(["pyscript", _quote(launcher_path(LAUNCHER)), _quote(script)] + spec.args())
    res = siril.run_lab(inp, header, [cmd], ctx, need=MIN_VERSION_PYSCRIPT, what="VeraLux Nox", must_change=True)
    name = " ".join(x for x in (os.path.basename(script), script_version(res.log)) if x)
    res.version = ", ".join(x for x in (res.version, name) if x)
    res.model, res.model_source, res.correction = None, "derived", SUBTRACT
    res.warnings.append("membrane model fits the whole image: crop black stacking borders first")
    return res
