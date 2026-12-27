# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Synthetic linear RGB field with known gradient and known extended nebulosity.

Used for tests, for the injection test, and as a demo.  Because the gradient
and the nebula are returned separately, a background model can be scored
against ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Field:
    image: np.ndarray        # (3, H, W) sky + gradient + nebula + stars + noise
    gradient: np.ndarray     # additive gradient, (3, H, W), mean-removed per channel
    nebula: np.ndarray       # additive extended signal, (3, H, W), >= 0
    sky: np.ndarray          # (3,) sky pedestal
    noise: float             # per-pixel noise sigma


def smooth_noise(shape, sigma, rng):
    n = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode="reflect")
    n -= n.mean()
    return n / (n.std() + 1e-12)


def gaussian_blob(shape, cx, cy, sx, sy):
    H, W = shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2)).astype(np.float32)


def make_field(shape=(900, 1300), seed: int = 1, nebula_amp: float = 0.012,
               gradient_amp: float = 0.03, noise: float = 0.002, stars: int = 250,
               nebula_colour=(0.45, 0.75, 1.0)) -> Field:
    rng = np.random.default_rng(seed)
    H, W = shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = x / W - 0.5, y / H - 0.5

    # reddish skyglow: tilted plane plus an off-centre glow, per-channel tint
    plane = 1.4 * xn - 0.9 * yn
    glow = np.exp(-((xn + 0.35) ** 2 + (yn - 0.4) ** 2) / 0.12)
    g = (0.6 * plane + 1.0 * glow).astype(np.float32)
    tint = np.array([1.0, 0.7, 0.45], np.float32)
    gradient = gradient_amp * tint[:, None, None] * g[None]
    gradient -= gradient.mean(axis=(1, 2), keepdims=True)

    # extended nebulosity: a few large blobs modulated by smooth noise
    neb = np.zeros((H, W), np.float32)
    for cx, cy, sx, sy in ((0.55 * W, 0.45 * H, 0.18 * W, 0.16 * H),
                           (0.30 * W, 0.70 * H, 0.10 * W, 0.08 * H)):
        neb += gaussian_blob((H, W), cx, cy, sx, sy)
    neb *= np.clip(0.75 + 0.35 * smooth_noise((H, W), 18, rng), 0.2, 1.6)
    neb = np.clip(neb, 0, None)
    neb /= neb.max()
    nebula = nebula_amp * np.asarray(nebula_colour, np.float32)[:, None, None] * neb[None]

    sky = np.array([0.050, 0.048, 0.046], np.float32)
    img = sky[:, None, None] + gradient + nebula

    # stars
    px = rng.uniform(0, W, stars)
    py = rng.uniform(0, H, stars)
    flux = 0.02 * (1.0 / rng.uniform(0.02, 1.0, stars)) ** 1.1
    col = rng.uniform(0.7, 1.2, (stars, 3))
    for i in range(stars):
        r = int(6 + 4 * np.log1p(flux[i] / 0.02))
        x0, x1 = max(0, int(px[i]) - r), min(W, int(px[i]) + r + 1)
        y0, y1 = max(0, int(py[i]) - r), min(H, int(py[i]) + r + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        prof = np.exp(-((xx - px[i]) ** 2 + (yy - py[i]) ** 2) / (2 * 1.6 ** 2)).astype(np.float32)
        for c in range(3):
            img[c, y0:y1, x0:x1] += flux[i] * col[i, c] * prof

    img += rng.normal(0, noise, img.shape).astype(np.float32)
    return Field(np.clip(img, 0, 1).astype(np.float32), gradient.astype(np.float32),
                 nebula.astype(np.float32), sky, noise)
