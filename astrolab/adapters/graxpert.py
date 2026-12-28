# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
# Copyright (C) 2025 Adrian Knagg-Baugh
"""GraXpert background extraction.

AI mode runs an installed GraXpert ONNX model directly, using the preprocessing and correction
approach of the Siril GraXpert AI Model Interface. BGE inference runs on CPU, as in that script.

Classical modes (RBF, splines, Kriging) take their sample points from a preferences file
passed to the GraXpert executable. AstroLab generates those points on the sky mask so that
protected regions are honoured. Classical settings are not yet fully validated.

Behaviour worth knowing, from GraXpert's source: subtraction adds back ``mean(background)`` and the
corrected image is clipped to [0, 1].  The metrics are offset-invariant and flag clipping.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict

import cv2
import numpy as np
import onnxruntime
from appdirs import user_data_dir
from packaging.version import InvalidVersion, Version

from .. import fileio
from ..model import DIVIDE, SUBTRACT
from .base import Cancelled, RunContext, RunResult, TempDir, ToolError, find_executable, match_orientation, run_process


@dataclass
class GraXpertSpec:
    method: str = "ai"              # ai | rbf | splines | kriging
    smoothing: float = 0.0
    mode: str = SUBTRACT
    ai_version: str = ""
    gpu: bool = True
    grid: int = 15                  # classical: samples per row
    sample_size: int = 25
    rbf_kernel: str = ""
    spline_order: int = 3

    def args(self, in_name: str, out_name: str, prefs_name: str | None) -> list[str]:
        a = [in_name, "-cli", "-cmd", "background-extraction", "-output", out_name,
             "-correction", "Division" if self.mode == DIVIDE else "Subtraction",
             "-smoothing", f"{self.smoothing:g}", "-bg", "-gpu", "true" if self.gpu else "false"]
        if self.ai_version:
            a += ["-ai_version", self.ai_version]
        if prefs_name:
            a += ["-preferences_file", prefs_name]
        return a

    def label(self) -> str:
        return {"ai": "GraXpert AI", "rbf": "GraXpert RBF", "splines": "GraXpert splines",
                "kriging": "GraXpert Kriging"}.get(self.method, "GraXpert")


def spec_to_dict(spec: GraXpertSpec) -> dict:
    return asdict(spec)


def locate() -> str | None:
    dirs = [os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "GraXpert"),
            r"C:\Program Files\GraXpert", "/Applications/GraXpert.app/Contents/MacOS"]
    return find_executable(("GraXpert-win64", "GraXpert", "GraXpert-linux"), "ASTROLAB_GRAXPERT", dirs)


def locate_model(version: str = "") -> tuple[str, str]:
    root = os.path.join(user_data_dir(appname="GraXpert"), "bge-ai-models")
    try:
        entries = os.listdir(root)
    except OSError as e:
        raise ToolError(f"GraXpert BGE models unavailable at {root}: {e}") from e
    models = {name: os.path.join(root, name, "model.onnx") for name in entries
              if os.path.isfile(os.path.join(root, name, "model.onnx"))}
    if version:
        if version not in models:
            raise ToolError(f"GraXpert BGE model {version!r} not found in {root}")
        return models[version], version
    versions = []
    for name in models:
        try:
            versions.append((Version(name), name))
        except InvalidVersion:
            continue
    if not versions:
        raise ToolError(f"No versioned GraXpert BGE model found in {root}; install one with GraXpert")
    _, name = max(versions)
    return models[name], name


def _check_cancel(ctx: RunContext) -> None:
    if ctx.cancel.is_set():
        raise Cancelled()


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    size = int(8.0 * sigma + 1.0)
    size += 1 - size % 2
    return cv2.GaussianBlur(image, (size, size), sigmaX=sigma, sigmaY=sigma)


def run_ai(inp: np.ndarray, spec: GraXpertSpec, ctx: RunContext) -> RunResult:
    t0 = time.perf_counter()
    if inp.ndim != 3 or inp.shape[0] not in (1, 3) or min(inp.shape[1:]) < 2:
        raise ToolError("GraXpert AI requires a mono or RGB image with dimensions of at least 2 pixels")
    if not np.isfinite(inp).all():
        raise ToolError("GraXpert AI input contains non-finite values")
    if not np.isfinite(spec.smoothing) or not 0 <= spec.smoothing <= 1:
        raise ToolError("GraXpert smoothing must be between 0 and 1")
    if spec.mode not in (SUBTRACT, DIVIDE):
        raise ToolError(f"Unsupported GraXpert correction mode: {spec.mode}")
    model_path, version = locate_model(spec.ai_version)
    _check_cancel(ctx)

    image = np.moveaxis(inp, 0, -1)
    small = cv2.resize(image, (240, 240), interpolation=cv2.INTER_LINEAR)
    if small.ndim == 2:
        small = small[:, :, None]
    small = np.pad(small, ((8, 8), (8, 8), (0, 0)), mode="edge")
    median = np.median(small, axis=(0, 1))
    mad = np.median(np.abs(small - median), axis=(0, 1))
    if np.any(mad == 0):
        raise ToolError("GraXpert AI cannot normalize an image channel with zero median absolute deviation")
    normalized = np.clip((small - median) / mad * np.float32(0.04), -1.0, 1.0)
    if inp.shape[0] == 1:
        normalized = np.repeat(normalized, 3, axis=2)
    session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    _check_cancel(ctx)
    result = session.run(None, {"gen_input_image": normalized[None].astype(np.float32)})
    _check_cancel(ctx)
    background = np.asarray(result[0])
    if background.shape != (1, 256, 256, 3):
        raise ToolError(f"Unexpected GraXpert BGE model output shape: {background.shape}")
    background = background[0]
    if inp.shape[0] == 1:
        background = background[:, :, :1]
    background = background / np.float32(0.04) * mad + median
    if spec.smoothing:
        background = _blur(background, spec.smoothing * 20.0)
        if background.ndim == 2:
            background = background[:, :, None]
    background = _blur(background[8:-8, 8:-8], 3.0)
    background = cv2.resize(background, (inp.shape[2], inp.shape[1]), interpolation=cv2.INTER_LINEAR)
    if background.ndim == 2:
        background = background[:, :, None]
    model = np.ascontiguousarray(np.moveaxis(background, -1, 0), dtype=np.float32)
    if not np.isfinite(model).all():
        raise ToolError("GraXpert AI produced a non-finite background model")
    if spec.mode == DIVIDE:
        if np.any(model == 0):
            raise ToolError("GraXpert AI background contains zero values; division is undefined")
        out = inp / model * inp.mean(axis=(1, 2), keepdims=True)
    else:
        out = inp - model + model.mean()
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    _check_cancel(ctx)
    warnings = ["GraXpert AI BGE runs on CPU; its GPU setting is not used"]
    if (out >= 1.0).mean() > (inp >= 1.0).mean() + 1e-4 or (out <= 0).mean() > 0.0005:
        warnings.append("GraXpert clips the result to [0, 1]")
    return RunResult(out, model, "native", spec.mode, f"GraXpert AI model {version}",
                     time.perf_counter() - t0, warnings, "ONNX Runtime CPUExecutionProvider")


def classical_points(masks, grid: int) -> list[list[int]]:
    """Full-resolution (x, y) sample points on clean sky."""
    h, w = masks.ashape
    n = max(3, grid)
    pts = []
    for y in np.linspace(0, h - 1, n + 2)[1:-1].astype(int):
        for x in np.linspace(0, w - 1, int(round(n * w / h)) + 2)[1:-1].astype(int):
            y0, y1, x0, x1 = max(0, y - 3), y + 4, max(0, x - 3), x + 4
            if masks.sky[y0:y1, x0:x1].mean() >= 0.9:
                pts.append([int((x + 0.5) * masks.factor), int((y + 0.5) * masks.factor)])
    return pts


class GraXpertAdapter:
    name = "graxpert"

    def __init__(self, exe: str | None = None):
        self.exe = exe or locate()

    def available(self) -> tuple[bool, str]:
        try:
            path, _ = locate_model()
        except ToolError as e:
            return False, str(e)
        return True, path

    def classical_available(self) -> tuple[bool, str]:
        if not self.exe or not os.path.isfile(self.exe):
            return False, "GraXpert not found (set ASTROLAB_GRAXPERT or the path in Settings)"
        return True, self.exe

    def run(self, inp: np.ndarray, spec: GraXpertSpec, ctx: RunContext, header=None) -> RunResult:
        if spec.method == "ai":
            return run_ai(inp, spec, ctx)
        ok, msg = self.classical_available()
        if not ok:
            raise ToolError(msg)
        t0 = time.perf_counter()
        warnings: list[str] = []
        with TempDir(ctx.workdir_root) as d:
            fileio.write_fits(os.path.join(d, "in.fits"), inp, header)
            prefs_name = None
            if spec.method != "ai":
                if ctx.masks is None:
                    raise ToolError("classical GraXpert methods need the sky mask for sample points")
                pts = classical_points(ctx.masks, spec.grid)
                if len(pts) < 10:
                    raise ToolError(f"only {len(pts)} sample points on clean sky")
                prefs = {"interpol_type_option": {"rbf": "RBF", "splines": "Splines", "kriging": "Kriging"}[spec.method],
                         "background_points": pts, "smoothing_option": spec.smoothing,
                         "sample_size": spec.sample_size, "spline_order": spec.spline_order,
                         "corr_type": "Division" if spec.mode == DIVIDE else "Subtraction"}
                if spec.rbf_kernel:
                    prefs["RBF_kernel"] = spec.rbf_kernel
                prefs_name = "prefs.json"
                with open(os.path.join(d, prefs_name), "w", encoding="utf-8") as fh:
                    json.dump(prefs, fh)
                warnings.append("classical GraXpert settings are not fully validated")
            code, text = run_process([self.exe] + spec.args("in.fits", "out", prefs_name), d, ctx)
            out_path = os.path.join(d, "out.fits")
            if code != 0 or not os.path.isfile(out_path):
                tail = "\n".join(text.strip().splitlines()[-12:])
                raise ToolError(f"GraXpert failed (exit {code}):\n{tail}")
            if "ill-conditioned matrix" in text.lower():
                warnings.append("GraXpert reported an ill-conditioned matrix; the background model may be inaccurate")
            out = fileio.load(out_path).data
            model = None
            bg_path = os.path.join(d, "out_background.fits")
            if os.path.isfile(bg_path):
                model = fileio.load(bg_path).data
        out, note, fix = match_orientation(inp, out)
        if note:
            warnings.append(note)
        source = "derived"
        if model is not None and model.shape == inp.shape:
            model, source = fix(model), "native"
        else:
            model = None
        if (out >= 1.0).mean() > (inp >= 1.0).mean() + 1e-4 or (out <= 0).mean() > 0.0005:
            warnings.append("GraXpert clips the result to [0, 1]")
        return RunResult(out.astype(np.float32), model, source, spec.mode, "GraXpert",
                         time.perf_counter() - t0, warnings, text)
