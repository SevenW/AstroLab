# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Robust low-order 2-D polynomial surfaces on a pixel grid (normalised to [-1, 1])."""
from __future__ import annotations

import numpy as np


def n_terms(deg: int) -> int:
    return (deg + 1) * (deg + 2) // 2


def design(x: np.ndarray, y: np.ndarray, deg: int) -> np.ndarray:
    cols = [(x ** i) * (y ** j) for i in range(deg + 1) for j in range(deg + 1 - i)]
    return np.stack(cols, axis=-1)


def _grid(shape):
    h, w = shape
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float64)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float64)
    return np.meshgrid(xs, ys)


def fit_surface(z: np.ndarray, mask: np.ndarray, deg: int, clip: tuple[float, float] | None = None,
                iters: int = 4, max_points: int = 60000, seed: int = 0) -> np.ndarray:
    """Least-squares polynomial fit of ``z`` over ``mask``; optional asymmetric sigma clipping
    ``clip=(lo, hi)`` in robust sigma units (residual kept if lo*s < r < hi*s)."""
    X, Y = _grid(z.shape)
    idx = np.flatnonzero(mask.ravel())
    if idx.size < n_terms(deg) * 4:
        raise ValueError("not enough pixels to fit a surface")
    if idx.size > max_points:
        idx = np.random.default_rng(seed).choice(idx, max_points, replace=False)
    A = design(X.ravel()[idx], Y.ravel()[idx], deg)
    b = z.ravel()[idx].astype(np.float64)
    keep = np.ones(idx.size, bool)
    coef = np.zeros(A.shape[1])
    for _ in range(iters if clip else 1):
        if keep.sum() < n_terms(deg) * 4:
            break
        coef, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
        if not clip:
            break
        r = b - A @ coef
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
        keep = (r > clip[0] * s) & (r < clip[1] * s)
    return coef


def eval_surface(coef: np.ndarray, shape: tuple[int, int], deg: int) -> np.ndarray:
    X, Y = _grid(shape)
    out = np.zeros(shape, np.float64)
    k = 0
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            out += coef[k] * (X ** i) * (Y ** j)
            k += 1
    return out.astype(np.float32)
