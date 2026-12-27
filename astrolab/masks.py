# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Analysis masks derived from the *input* image only.

Everything is computed at an analysis resolution (block-mean by ``factor``) so
that a 26 MP frame is handled at about 2000 px.  Masks never depend on any
tool's output, so every candidate is judged on the same pixels.

``valid``   usable pixels (finite, not the zero-filled stacking border)
``stars``   detected stars grown by their size
``signal``  extended, faint structure (nebulosity) above the fitted gradient; a proxy
            that the user can extend with *protect* polygons
``sky``     valid, not star, not near signal; the pixels the background model should fit
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import surface

MAD_TO_SIGMA = 1.4826


def choose_factor(shape, target: int = 1800) -> int:
    return max(1, int(np.ceil(max(shape[-2:]) / target)))


def downsample(a: np.ndarray, f: int) -> np.ndarray:
    """Block-mean over the last two axes (crops to a multiple of ``f``)."""
    if f == 1:
        return np.asarray(a, np.float32)
    H, W = a.shape[-2:]
    h, w = H // f, W // f
    v = a[..., :h * f, :w * f]
    v = v.reshape(*a.shape[:-2], h, f, w, f)
    return v.mean(axis=(-3, -1), dtype=np.float32)


def upsample_mask(m: np.ndarray, f: int, shape) -> np.ndarray:
    up = np.repeat(np.repeat(m, f, axis=0), f, axis=1)
    out = np.zeros(shape[-2:], bool)
    h, w = min(up.shape[0], shape[-2]), min(up.shape[1], shape[-1])
    out[:h, :w] = up[:h, :w]
    return out


def robust_sigma(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0
    return float(MAD_TO_SIGMA * np.median(np.abs(a - np.median(a))))


def rasterize_polygon(points, factor: int, shape) -> np.ndarray:
    """Even-odd polygon fill; ``points`` are (x, y) in full-resolution pixels."""
    h, w = shape
    pts = np.asarray(points, np.float64) / factor
    out = np.zeros((h, w), bool)
    if len(pts) < 3:
        return out
    x0, x1 = int(max(0, np.floor(pts[:, 0].min()))), int(min(w, np.ceil(pts[:, 0].max()) + 1))
    y0, y1 = int(max(0, np.floor(pts[:, 1].min()))), int(min(h, np.ceil(pts[:, 1].max()) + 1))
    if x1 <= x0 or y1 <= y0:
        return out
    yy, xx = np.mgrid[y0:y1, x0:x1]
    px, py = xx + 0.5, yy + 0.5
    inside = np.zeros(px.shape, bool)
    xa, ya = pts[:, 0], pts[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    for i in range(len(pts)):
        if ya[i] == yb[i]:
            continue
        cond = (ya[i] > py) != (yb[i] > py)
        xcross = xa[i] + (py - ya[i]) * (xb[i] - xa[i]) / (yb[i] - ya[i])
        inside ^= cond & (px < xcross)
    out[y0:y1, x0:x1] = inside
    return out


@dataclass
class Region:
    kind: str                       # protect | exclude | include
    points: list                    # [(x, y), ...] full-resolution pixels


@dataclass
class MaskParams:
    star_sigma: float = 6.0         # star seed threshold in high-pass sigma
    star_grow: float = 0.3          # extra radius per sqrt(star area)
    star_radius: float = 1.0
    signal_sigma: float = 2.0       # nebula threshold above the fitted gradient, in sigma
    signal_scale: float = 0.015     # smoothing scale as a fraction of the short side
    gradient_degree: int = 3
    sky_margin: float = 2.0         # keep sky this many smoothing scales away from signal
    min_signal_area: float = 0.001  # fraction of the image


@dataclass
class Masks:
    factor: int
    shape: tuple                    # full-resolution (H, W)
    valid: np.ndarray
    stars: np.ndarray
    signal: np.ndarray
    sky: np.ndarray
    sigma: np.ndarray               # (C,) pixel noise at analysis resolution
    lum: np.ndarray                 # analysis-resolution luminance
    params: MaskParams = field(default_factory=MaskParams)
    regions: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ashape(self):
        return self.valid.shape

    def full(self, name: str) -> np.ndarray:
        return upsample_mask(getattr(self, name), self.factor, self.shape)

    def summary(self) -> dict:
        n = max(int(self.valid.sum()), 1)
        return {k: float(getattr(self, k).sum() / n) for k in ("stars", "signal", "sky")}


def _grow_labels(seed: np.ndarray, base: float, k: float) -> np.ndarray:
    labels, n = ndimage.label(seed)
    if n == 0:
        return seed.copy()
    area = np.asarray(ndimage.sum(seed, labels, np.arange(1, n + 1)))
    dist, idx = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    nearest = labels[idx[0], idx[1]]
    radius = base + k * np.sqrt(area[np.maximum(nearest, 1) - 1])
    return (nearest > 0) & (dist <= radius)


def _valid_mask(I: np.ndarray, f: int) -> np.ndarray:
    zero = np.all(I <= 0.0, axis=0).astype(np.float32)
    bad = downsample(zero, f) > 0.02
    ok = np.isfinite(downsample(I.sum(axis=0), f))
    v = ok & ~bad
    return ndimage.binary_erosion(v, iterations=3, border_value=1)


def build_masks(I: np.ndarray, regions=(), params: MaskParams | None = None,
                factor: int | None = None) -> Masks:
    p = params or MaskParams()
    f = factor or choose_factor(I.shape)
    X = downsample(I, f)
    C, h, w = X.shape
    lum = X.mean(axis=0)
    valid = _valid_mask(I, f)
    warnings: list[str] = []
    if valid.sum() < 0.2 * valid.size:
        warnings.append("less than 20% of the image is valid")

    hp = lum - ndimage.gaussian_filter(lum, 6.0)
    s_hp = robust_sigma(hp[valid]) or 1e-6
    seed = (hp > p.star_sigma * s_hp) & valid
    stars = _grow_labels(seed, p.star_radius, p.star_grow)

    side = min(h, w)
    sig_f = max(3.0, 0.01 * side)
    sig_s = max(4.0, p.signal_scale * side)
    m = (valid & ~stars).astype(np.float32)
    num = ndimage.gaussian_filter(lum * m, sig_f)
    den = ndimage.gaussian_filter(m, sig_f)
    fill_val = float(np.median(lum[valid])) if valid.any() else 0.0
    filled = np.where(den > 0.05, num / np.maximum(den, 0.05), fill_val)
    S = ndimage.gaussian_filter(filled, sig_s).astype(np.float32)

    ref = np.zeros_like(S)
    try:
        coef = surface.fit_surface(S, valid & ~stars, p.gradient_degree, clip=(-3.0, 1.0))
        ref = surface.eval_surface(coef, S.shape, p.gradient_degree)
    except ValueError:
        warnings.append("could not fit the gradient surface for the signal mask")
    R = S - ref
    s_r = robust_sigma(R[valid & ~stars]) or 1e-6
    sig = (R > p.signal_sigma * s_r) & valid
    sig = ndimage.binary_opening(sig, iterations=2)
    lab, n = ndimage.label(sig)
    if n:
        areas = np.asarray(ndimage.sum(sig, lab, np.arange(1, n + 1)))
        keep = np.concatenate([[False], areas >= p.min_signal_area * valid.sum()])
        sig = keep[lab]
    sig = ndimage.binary_closing(sig, iterations=2) & valid

    include = np.zeros_like(valid)
    has_include = False
    for r in regions:
        poly = rasterize_polygon(r.points, f, valid.shape)
        if r.kind == "protect":
            sig |= poly & valid
        elif r.kind == "include":
            include |= poly
            has_include = True
    exclude = np.zeros_like(valid)
    for r in regions:
        if r.kind == "exclude":
            exclude |= rasterize_polygon(r.points, f, valid.shape)

    margin = int(round(p.sky_margin * sig_s))
    near_signal = ndimage.binary_dilation(sig, iterations=margin) if margin > 0 else sig
    sky = valid & ~stars & ~near_signal & ~exclude
    if has_include:
        sky &= include
    if sky.sum() < 0.05 * valid.sum():
        warnings.append("sky mask covers less than 5% of the image; metrics are unreliable "
                        "(draw include regions on clean sky)")

    sigma = np.array([robust_sigma((X[c] - ndimage.gaussian_filter(X[c], 3.0))[sky]) if sky.any()
                      else 0.0 for c in range(C)], np.float64)
    return Masks(f, tuple(I.shape[-2:]), valid, stars, sig, sky, sigma, lum, p,
                 list(regions), warnings)
