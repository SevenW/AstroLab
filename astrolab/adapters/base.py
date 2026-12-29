# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Common adapter plumbing: process running, executable discovery, run results."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from ..model import SUBTRACT


class Cancelled(Exception):
    pass


class ToolError(Exception):
    pass


class ImageMismatchError(ToolError):
    pass


@dataclass
class RunContext:
    cancel: threading.Event = field(default_factory=threading.Event)
    masks: object | None = None            # masks.Masks, for adapters that take sample points
    log: list = field(default_factory=list)
    workdir_root: str | None = None

    def say(self, msg: str):
        self.log.append(msg)


@dataclass
class RunResult:
    output: np.ndarray
    model: np.ndarray | None = None
    model_source: str = "none"             # native | derived | none
    correction: str = SUBTRACT
    version: str = ""
    runtime_s: float = 0.0
    warnings: list = field(default_factory=list)
    log: str = ""
    header: object = None                  # FITS header of the output, for tools that change it
    script: str = ""


def find_executable(names, env_var: str | None = None, extra_dirs=()) -> str | None:
    """Explicit setting (env var) first, then PATH, then a few common install folders."""
    if env_var and os.environ.get(env_var) and os.path.isfile(os.environ[env_var]):
        return os.environ[env_var]
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    for d in extra_dirs:
        for n in names:
            for ext in ("", ".exe"):
                p = os.path.join(d, n + ext)
                if os.path.isfile(p):
                    return p
    return None


def run_process(args: list[str], cwd: str, ctx: RunContext, timeout: float = 3600.0) -> tuple[int, str]:
    """Run without a shell, polling so that a cancel request kills the process tree."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", creationflags=creationflags)
    out: list[str] = []

    def pump():
        for line in proc.stdout:  # type: ignore[union-attr]
            out.append(line)
    t = threading.Thread(target=pump, daemon=True)
    t.start()
    t0 = time.monotonic()
    try:
        while proc.poll() is None:
            if ctx.cancel.is_set():
                proc.kill()
                raise Cancelled()
            if time.monotonic() - t0 > timeout:
                proc.kill()
                raise ToolError(f"timed out after {timeout:.0f} s")
            time.sleep(0.1)
    finally:
        if proc.poll() is None:
            proc.kill()
        t.join(timeout=2)
    text = "".join(out)
    ctx.say(text)
    return proc.returncode, text


class TempDir:
    """Isolated working folder that is always removed."""

    def __init__(self, root: str | None = None, prefix: str = "astrolab_"):
        self.path = tempfile.mkdtemp(prefix=prefix, dir=root)

    def __enter__(self):
        return self.path

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)


def _luma(a: np.ndarray, f: int) -> np.ndarray:
    m = a.mean(axis=0)
    h, w = (m.shape[0] // f) * f, (m.shape[1] // f) * f
    return m[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def match_orientation(inp: np.ndarray, out: np.ndarray, *, starless: bool = False):
    """Validate that ``out`` shows the same sky as ``inp``; undo a vertical/horizontal flip some
    tools introduce.  Returns (out, note, fix) where ``fix`` applies the same correction to another
    array (for example the tool's own background model).  Raises ToolError if the shapes differ or
    nothing correlates. For starless layers, only the shape is checked: removing stars can
    destroy the correlation, so the file reader's orientation is preserved instead of guessed.

    The best orientation is accepted at a correlation of 0.9, or from 0.5 when it beats every other
    orientation by 0.4: strong but legitimate changes (stars brightened by a sharpener in a dense
    field, 0.87 against 0.00) lower the correlation without making the orientation ambiguous."""
    if out.shape != inp.shape:
        raise ToolError(f"output shape {out.shape} differs from input {inp.shape}")
    if starless:
        return out, "", np.ascontiguousarray
    f = max(1, min(inp.shape[1:]) // 256)
    ref = _luma(inp, f).ravel()
    ref = ref - ref.mean()
    scored = []
    for name, fn in (("as is", lambda a: a), ("flipped vertically", lambda a: a[:, ::-1]),
                     ("flipped horizontally", lambda a: a[:, :, ::-1]),
                     ("rotated 180", lambda a: a[:, ::-1, ::-1])):
        cand = _luma(np.ascontiguousarray(fn(out)), f).ravel()
        cand = cand - cand.mean()
        denom = np.linalg.norm(ref) * np.linalg.norm(cand)
        r = float(ref @ cand / denom) if denom > 0 and np.isfinite(denom) else 0.0
        scored.append((r if np.isfinite(r) else 0.0, name, fn))
    scored.sort(key=lambda s: -s[0])
    best_r, name, fn = scored[0]
    if best_r < 0.9 and not (best_r >= 0.5 and best_r - scored[1][0] >= 0.4):
        raise ImageMismatchError(f"output does not match the input image (best correlation {best_r:.2f}, "
                                 f"next best {scored[1][0]:.2f}; needs 0.50 and a lead of 0.40, or 0.90)")

    def fix(a):
        return np.ascontiguousarray(fn(a))
    if name == "as is":
        return out, "", fix
    return fix(out), f"output was {name}; corrected", fix
