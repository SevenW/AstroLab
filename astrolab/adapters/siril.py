# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Siril background extraction through ``siril-cli``.

Siril has two background-extraction methods, both run by the ``subsky`` command (Siril docs):

* sample-based: samples placed on a grid / randomly, interpolated by RBF or a polynomial
  (``subsky -rbf ...`` or ``subsky <degree> ...``);
* automatic, sample-free: iterative robust fit with structure protection (``subsky -auto ...``,
  Siril 1.5).  The whole image is fitted, so the black stacking border must be cropped first.

Each job runs in its own temporary folder with an explicit argument list (no shell), so file names
with spaces cannot break it and nothing is written next to the user's files.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, asdict

import numpy as np

from .. import fileio
from ..model import SUBTRACT
from .base import RunContext, RunResult, TempDir, ToolError, find_executable, match_orientation, run_process

MIN_VERSION_SAMPLE = (1, 2, 0)
MIN_VERSION_AUTO = (1, 5, 0)


@dataclass
class SirilSample:
    interp: str = "rbf"             # rbf | poly
    degree: int = 2                 # polynomial degree 1-4
    samples: int = 20
    tolerance: float = 1.0
    smooth: float = 0.5             # RBF smoothing 0-1
    random: bool = False
    gradient: bool = False
    border: str = ""                # e.g. "50" or "5%"
    dither: bool = False
    mode: str = SUBTRACT

    method = "samples"

    def args(self) -> list[str]:
        a = ["-rbf"] if self.interp == "rbf" else [str(int(self.degree))]
        a += [f"-samples={int(self.samples)}", f"-tolerance={self.tolerance:g}"]
        if self.interp == "rbf":
            a.append(f"-smooth={self.smooth:g}")
        for flag, on in (("-random", self.random), ("-gradient", self.gradient), ("-dither", self.dither)):
            if on:
                a.append(flag)
        if self.border:
            a.append(f"-border={self.border}")
        a.append(f"-mode={'divide' if self.mode == 'divide' else 'subtract'}")
        return a

    def label(self) -> str:
        return (f"Siril samples RBF s={self.smooth:g}" if self.interp == "rbf"
                else f"Siril samples poly{int(self.degree)}")


@dataclass
class SirilAuto:
    scale: float = 5.0
    smoothness: float = 1.0
    protect: bool = True
    protect_threshold: float = 0.05
    protect_amount: float = 0.5
    simplified: bool = False
    degree: int = 1
    downsample: int = 4
    mode: str = SUBTRACT

    method = "auto"

    def args(self) -> list[str]:
        a = ["-auto", f"-scale={self.scale:g}", f"-smoothness={self.smoothness:g}"]
        if self.protect:
            a += [f"-protect_threshold={self.protect_threshold:g}", f"-protect_amount={self.protect_amount:g}"]
        else:
            a.append("-noprotect")
        if self.simplified:
            a += ["-simplified", f"-degree={int(self.degree)}"]
        a += [f"-downsample={int(self.downsample)}", f"-mode={'divide' if self.mode == 'divide' else 'subtract'}"]
        return a

    def label(self) -> str:
        return "Siril automatic" + (" (simplified)" if self.simplified else "")


def spec_from_dict(d: dict):
    d = dict(d)
    kind = d.pop("method", "samples")
    return SirilAuto(**d) if kind == "auto" else SirilSample(**d)


def spec_to_dict(spec) -> dict:
    return {"method": spec.method, **asdict(spec)}


def parse_version(text: str) -> tuple[int, int, int] | None:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(x) for x in m.groups()) if m else None


def locate() -> str | None:
    dirs = [r"C:\Program Files\Siril\bin", r"C:\Program Files\SiriL\bin", r"C:\Program Files (x86)\Siril\bin",
            "/Applications/Siril.app/Contents/MacOS", "/usr/bin", "/usr/local/bin"]
    return find_executable(("siril-cli",), "ASTROLAB_SIRIL", dirs)


def script_text(spec, version: tuple | None) -> str:
    lines = []
    if spec.method == "auto":
        lines.append("requires 1.5.0")
    lines += ["load in.fit", "subsky " + " ".join(spec.args()), "save out"]
    return "\n".join(lines) + "\n"


class SirilAdapter:
    name = "siril"

    def __init__(self, exe: str | None = None):
        self.exe = exe or locate()
        self._version: tuple | None = None

    def available(self) -> tuple[bool, str]:
        if not self.exe or not os.path.isfile(self.exe):
            return False, "siril-cli not found (set ASTROLAB_SIRIL or the path in Settings)"
        return True, self.exe

    def version(self, ctx: RunContext | None = None) -> tuple | None:
        if self._version is None and self.exe:
            ctx = ctx or RunContext()
            with TempDir() as d:
                _, text = run_process([self.exe, "--version"], d, ctx, timeout=60)
            self._version = parse_version(text)
        return self._version

    def check_spec(self, spec, ctx: RunContext) -> None:
        v = self.version(ctx)
        need = MIN_VERSION_AUTO if spec.method == "auto" else MIN_VERSION_SAMPLE
        if v is not None and v < need:
            raise ToolError(f"{spec.label()} needs Siril {'.'.join(map(str, need))}+, found "
                            f"{'.'.join(map(str, v))}")

    def run(self, inp: np.ndarray, spec, ctx: RunContext, header=None) -> RunResult:
        ok, msg = self.available()
        if not ok:
            raise ToolError(msg)
        self.check_spec(spec, ctx)
        t0 = time.perf_counter()
        with TempDir(ctx.workdir_root) as d:
            fileio.write_fits(os.path.join(d, "in.fit"), inp, header)
            with open(os.path.join(d, "script.ssf"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(script_text(spec, self._version))
            code, text = run_process([self.exe, "-d", d, "-s", "script.ssf"], d, ctx)
            out_path = next((os.path.join(d, n) for n in ("out.fit", "out.fits", "out.fts")
                             if os.path.isfile(os.path.join(d, n))), None)
            if out_path is None or code != 0:
                tail = "\n".join(text.strip().splitlines()[-12:])
                raise ToolError(f"Siril failed (exit {code}):\n{tail}")
            out = fileio.load(out_path).data
        out, note, _ = match_orientation(inp, out)
        warnings = [note] if note else []
        if spec.method == "auto":
            warnings.append("automatic model fits the whole image: crop black stacking borders first")
        v = self._version
        return RunResult(out.astype(np.float32), None, "derived", spec.mode,
                         "Siril " + ".".join(map(str, v)) if v else "Siril",
                         time.perf_counter() - t0, warnings, text)
