# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""In-house reference background extraction (control for the external tools).

Robust patch medians on a grid, restricted to the sky mask (so nebulosity the
user protected is not fitted), then a polynomial or thin-plate-spline RBF
surface per channel.  It also is the only candidate that can honour the
user's include / exclude / protect regions, which the external command-line
tools cannot take.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage
from scipy.interpolate import RBFInterpolator

from .. import masks as masks_mod
from .. import surface
from ..model import DIVIDE, SUBTRACT
from .base import Cancelled, RunContext, RunResult

DEFAULTS = dict(method="rbf", degree=2, grid=16, patch=7, smoothing=0.01, use_mask=True,
                correction=SUBTRACT)


def sample_points(masks: masks_mod.Masks, grid: int, use_mask: bool, X: np.ndarray, patch: int):
    """Grid of sample centres (analysis pixels) on accepted background."""
    h, w = masks.ashape
    n_y = max(3, int(round(grid * h / max(h, w))))
    n_x = max(3, int(round(grid * w / max(h, w))))
    ys = np.linspace(patch, h - patch - 1, n_y).astype(int)
    xs = np.linspace(patch, w - patch - 1, n_x).astype(int)
    pts = []
    ok = masks.sky if use_mask else masks.valid & ~masks.stars
    lum = X.mean(axis=0)
    cand = []
    for y in ys:
        for x in xs:
            win = ok[max(0, y - patch):y + patch + 1, max(0, x - patch):x + patch + 1]
            if win.size and win.mean() >= 0.6:
                cand.append((x, y, float(np.median(lum[max(0, y - patch):y + patch + 1,
                                                       max(0, x - patch):x + patch + 1]))))
    if not use_mask and cand:                       # brightness rejection like a sample grid tolerance
        v = np.array([c[2] for c in cand])
        med, s = np.median(v), masks_mod.robust_sigma(v)
        cand = [c for c in cand if c[2] <= med + 1.0 * s]
    return np.array([(c[0], c[1]) for c in cand], float)


def run(inp: np.ndarray, spec: dict, ctx: RunContext) -> RunResult:
    t0 = time.perf_counter()
    p = {**DEFAULTS, **spec}
    masks = ctx.masks or masks_mod.build_masks(inp)
    f = masks.factor
    X = masks_mod.downsample(inp, f)
    C, h, w = X.shape
    pts = sample_points(masks, int(p["grid"]), bool(p["use_mask"]), X, int(p["patch"]))
    if len(pts) < 8:
        raise ValueError(f"only {len(pts)} background samples found; loosen the mask or grid")
    px = p["patch"]
    model_a = np.empty_like(X)
    for c in range(C):
        if ctx.cancel.is_set():
            raise Cancelled()
        vals = np.array([np.median(X[c, max(0, int(y) - px):int(y) + px + 1,
                                    max(0, int(x) - px):int(x) + px + 1]) for x, y in pts])
        if p["method"] == "poly":
            deg = int(p["degree"])
            A = surface.design(pts[:, 0] / (w - 1) * 2 - 1, pts[:, 1] / (h - 1) * 2 - 1, deg)
            coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
            model_a[c] = surface.eval_surface(coef, (h, w), deg)
        else:
            s = float(max(h, w))
            rbf = RBFInterpolator(pts / s, vals, kernel="thin_plate_spline",
                                  smoothing=float(p["smoothing"]))
            q = max(1, int(round(max(h, w) / 360)))              # the surface is smooth: evaluate coarsely
            gh, gw = max(2, h // q), max(2, w // q)
            gy, gx = np.meshgrid(np.linspace(0, h - 1, gh), np.linspace(0, w - 1, gw), indexing="ij")
            coarse = rbf(np.stack([gx.ravel(), gy.ravel()], -1) / s).reshape(gh, gw)
            model_a[c] = ndimage.zoom(coarse, (h / gh, w / gw), order=1, mode="nearest")[:h, :w]
    H, W = inp.shape[-2:]
    model = np.empty_like(inp)
    for c in range(C):
        up = ndimage.zoom(model_a[c], (H / h, W / w), order=1, mode="nearest")
        model[c] = up[:H, :W]
    base = np.array([np.median(model[c][::8, ::8]) for c in range(C)], np.float32)[:, None, None]
    if p["correction"] == DIVIDE:
        gain = model / np.maximum(base, 1e-9)
        out = inp / np.maximum(gain, 1e-6)
        model_out = gain
    else:
        model_out = model - base
        out = inp - model_out
    warnings = []
    if (out < 0).mean() > 1e-3:
        warnings.append("output has negative values")
    return RunResult(out.astype(np.float32), model_out.astype(np.float32), "native",
                     p["correction"], "AstroLab reference", time.perf_counter() - t0, warnings,
                     f"{len(pts)} samples")
