# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Display pipeline (no Qt): a shared, linked screen-transfer stretch so that every tile is judged
with the same curve, pedestal matching so differing sky offsets do not look like differences,
and 8-bit resolution pyramids for fast panning and zooming.

The scientific arrays are never modified; only these 8-bit renderings are stretched.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .masks import MAD_TO_SIGMA, downsample


def mtf(m: float, x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    den = (2.0 * m - 1.0) * x - m
    den = np.where(np.abs(den) < 1e-12, -1e-12, den)
    return np.clip((m - 1.0) * x / den, 0.0, 1.0)


@dataclass
class Stretch:
    black: float
    mid: float
    white: float = 1.0

    def apply(self, a: np.ndarray) -> np.ndarray:
        x = (a - self.black) / max(self.white - self.black, 1e-9)
        return mtf(self.mid, x).astype(np.float32)


def make_stretch(inp: np.ndarray, target: float = 0.22, shadows: float = -2.8) -> Stretch:
    """Linked STF-style stretch from the input image (strided sample)."""
    step = max(1, int(np.sqrt(inp[0].size / 1_000_000)))
    s = inp[:, ::step, ::step]
    lum = s.mean(axis=0).ravel()
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med)))
    black = max(med + shadows * MAD_TO_SIGMA * mad, float(s.min()))
    x_med = (med - black) / max(1.0 - black, 1e-9)
    # m such that mtf(m, x_med) == target
    m = float(np.clip(x_med * (target - 1.0) / ((2.0 * target - 1.0) * x_med - target), 1e-4, 0.9999)) \
        if 0 < x_med < 1 else 0.25
    return Stretch(black, m)


def sky_medians(arr: np.ndarray, sky: np.ndarray, factor: int) -> np.ndarray:
    """Per-channel median over the sky mask (mask is at analysis resolution ``factor``)."""
    a = downsample(arr, factor) if arr.shape[-1] != sky.shape[-1] else arr
    h, w = sky.shape
    return np.array([np.median(a[c, :h, :w][sky]) if sky.any() else np.median(a[c])
                     for c in range(a.shape[0])], np.float32)


def to_u8(rgb01: np.ndarray) -> np.ndarray:
    """(C, h, w) in [0, 1] -> (h, w, 3) uint8 (grey is replicated)."""
    a = np.clip(rgb01, 0.0, 1.0)
    if a.shape[0] == 1:
        a = np.repeat(a, 3, axis=0)
    return np.ascontiguousarray((np.moveaxis(a, 0, -1) * 255.0 + 0.5).astype(np.uint8))


def bin2_u8(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[0] // 2, a.shape[1] // 2
    v = a[:2 * h, :2 * w].astype(np.uint16)
    return ((v[0::2, 0::2] + v[1::2, 0::2] + v[0::2, 1::2] + v[1::2, 1::2] + 2) // 4).astype(np.uint8)


@dataclass
class Source:
    """A displayable image: 8-bit pyramid whose level 0 is ``scale`` full-resolution pixels per pixel."""
    levels: list = field(default_factory=list)
    scale: int = 1
    name: str = ""

    @property
    def size(self) -> tuple[int, int]:            # (w, h) of level 0
        return self.levels[0].shape[1], self.levels[0].shape[0]


def build_source(u8: np.ndarray, scale: int, name: str = "", min_side: int = 96) -> Source:
    levels = [u8]
    while min(levels[-1].shape[:2]) >= 2 * min_side:
        levels.append(bin2_u8(levels[-1]))
    return Source(levels, scale, name)


def build_source_linear(arr: np.ndarray, stretch: Stretch, pedestal_from=None, pedestal_to=None,
                        scale: int = 1, name: str = "", min_side: int = 96) -> Source:
    """Pyramid whose coarse levels are stretched *after* binning the linear data.  Averaging
    already-stretched 8-bit pixels is biased (the stretch is extremely non-linear on a flat sky and
    turns per-channel noise differences into a colour cast), which would look like a processing
    difference between tiles."""
    shift = None
    if pedestal_from is not None and pedestal_to is not None:
        shift = (pedestal_to - pedestal_from).astype(np.float32)[:, None, None]
    levels = [render_image(arr, stretch, pedestal_from, pedestal_to)]
    cur = arr
    while min(cur.shape[1:]) >= 2 * min_side:
        cur = downsample(cur, 2)
        levels.append(to_u8(stretch.apply(cur + shift if shift is not None else cur)))
    return Source(levels, scale, name)


def render_image(arr: np.ndarray, stretch: Stretch, pedestal_from: np.ndarray | None = None,
                 pedestal_to: np.ndarray | None = None, chunk: int = 512) -> np.ndarray:
    """Stretch a (C, H, W) array into uint8 in row chunks (keeps float temporaries small)."""
    C, H, W = arr.shape
    out = np.empty((H, W, 3), np.uint8)
    shift = None
    if pedestal_from is not None and pedestal_to is not None:
        shift = (pedestal_to - pedestal_from).astype(np.float32)[:, None, None]
    for y in range(0, H, chunk):
        blk = arr[:, y:y + chunk]
        if shift is not None:
            blk = blk + shift
        out[y:y + chunk] = to_u8(stretch.apply(blk))
    return out


def render_signed(arr: np.ndarray, half_range: float) -> np.ndarray:
    """Diverging display for model / absorbed-signal maps: 0 -> mid-grey, +-half_range -> full scale,
    per channel so a coloured gradient stays coloured."""
    return to_u8(0.5 + 0.5 * np.clip(arr / max(half_range, 1e-12), -1.0, 1.0))


def overlay_mask(u8: np.ndarray, mask: np.ndarray, colour=(255, 40, 40), alpha: float = 0.45) -> np.ndarray:
    out = u8.copy()
    c = np.array(colour, np.float32)
    out[mask] = (out[mask] * (1 - alpha) + c * alpha).astype(np.uint8)
    return out
