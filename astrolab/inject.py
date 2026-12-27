# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Injection test: add synthetic extended blobs of known amplitude, run the tool again, and
measure how much of each blob survives.  This gives a ground-truth *lost fraction* per channel
that does not rely on the signal mask.

``lost = 1 - slope(O_with - O_without  vs  blob profile) / amplitude``

``O_without`` is the tool's output on the original image (already computed), ``O_with`` its
output on the image with blobs.  The tool is assumed to respond approximately additively; where
it does not (robust rejection reacts to the blob) the result is exactly the effect being measured.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .masks import Masks, downsample
from .synth import gaussian_blob

COLOURS = {"neutral": (1.0, 1.0, 1.0), "blue": (0.45, 0.75, 1.0), "red": (1.0, 0.55, 0.45)}
SCALES = (0.03, 0.06, 0.12)          # blob sigma as a fraction of the short side


@dataclass
class Blob:
    cx: float
    cy: float
    sigma: float
    colour: str
    amp: tuple                      # per-channel amplitude


def place_blobs(masks: Masks, amp_sigma: float = 8.0, scales=SCALES, colours=("neutral", "blue", "red")) -> list:
    """Pick sky locations with the most clean room; one blob per scale/colour, largest first."""
    side_full = min(masks.shape)
    room = ndimage.distance_transform_edt(np.pad(masks.sky, 1, constant_values=False))[1:-1, 1:-1]
    blobs: list[Blob] = []
    used = np.zeros_like(masks.sky)
    for scale, colour in zip(sorted(scales, reverse=True), colours):
        sigma_full = scale * side_full
        sigma_a = sigma_full / masks.factor
        free = np.where(used, 0.0, room)
        cy, cx = np.unravel_index(int(np.argmax(free)), free.shape)
        avail = free[cy, cx] * masks.factor
        sig = min(sigma_full, max(avail / 2.5, 4.0 * masks.factor))
        cap = np.array(COLOURS[colour])
        amp = tuple(float(amp_sigma * masks.sigma[c] * cap[c]) for c in range(len(masks.sigma)))
        blobs.append(Blob((cx + 0.5) * masks.factor, (cy + 0.5) * masks.factor, sig, colour, amp))
        yy, xx = np.ogrid[:used.shape[0], :used.shape[1]]
        used |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= (3.0 * sig / masks.factor + 2) ** 2
    return blobs


def blob_image(shape_hw, blobs, nch: int) -> np.ndarray:
    H, W = shape_hw
    out = np.zeros((nch, H, W), np.float32)
    for b in blobs:
        prof = gaussian_blob((H, W), b.cx, b.cy, b.sigma, b.sigma)
        for c in range(nch):
            out[c] += np.float32(b.amp[c]) * prof
    return out


# ---------------------------------------------------------------- gradient injection
GRADIENT_TINT = (1.0, 0.7, 0.45)          # skyglow is redder than the sky


def make_gradient(shape_hw, masks: Masks, amp_sigma: float = 40.0) -> np.ndarray:
    """Known additive skyglow (tilted plane plus an off-centre glow), zero mean per channel.
    ``amp_sigma`` is its peak-to-peak size in units of the sky noise at analysis resolution."""
    H, W = shape_hw
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = x / W - 0.5, y / H - 0.5
    g = 0.6 * (1.4 * xn - 0.9 * yn) + np.exp(-((xn + 0.3) ** 2 + (yn - 0.35) ** 2) / 0.1)
    g = (g - g.mean()) / (g.max() - g.min())
    nch = len(masks.sigma)
    out = np.empty((nch, H, W), np.float32)
    for c in range(nch):
        tint = GRADIENT_TINT[c] if nch == 3 else 1.0
        out[c] = g * np.float32(amp_sigma * masks.sigma[c] * tint)
    return out


def gradient_test(out_with: np.ndarray, out_base: np.ndarray, gradient: np.ndarray, masks: Masks,
                  signal_height=None) -> dict:
    """Differential gradient test.  ``out_with`` is the tool's output on input + gradient and
    ``out_base`` its output on the input.  An ideal tool gives the same image for both (up to a
    constant), so ``E = out_with - out_base - const`` is the error caused by the known gradient:
    leftover gradient on the sky, and signal added or removed inside the nebula region.
    ``signal_height`` (optional, per channel, absolute units) turns the nebula error into a percentage."""
    f = masks.factor
    E = downsample(out_with - out_base, f)
    nch = E.shape[0]
    names = ("R", "G", "B") if nch == 3 else ("L",)
    sky, sig = masks.sky, masks.signal
    res = {"per_channel": {}}
    rms, nebula = [], []
    for c in range(nch):
        e = E[c] - np.median(E[c][sky])
        s = float(masks.sigma[c])
        r = float(np.sqrt(np.mean(e[sky].astype(np.float64) ** 2)))
        g_rms = max(float(np.std(gradient[c])), 1e-12)
        entry = {"residual_rms_sigma": r / s, "injected_p2p_sigma": float(np.ptp(gradient[c])) / s,
                 "removed_pct": 100.0 * (1.0 - r / g_rms)}
        if sig.any():
            err = float(e[sig].mean())
            entry["nebula_error_sigma"] = err / s
            if signal_height and signal_height.get(names[c], 0) > 0:
                entry["signal_lost_pct"] = -100.0 * err / signal_height[names[c]]
                nebula.append(entry["signal_lost_pct"])
        rms.append(r / s)
        res["per_channel"][names[c]] = entry
    res["residual_rms_sigma_mean"] = float(np.mean(rms))
    res["signal_lost_pct_mean"] = float(np.mean(nebula)) if nebula else None
    return res


def lost_fractions(out_with: np.ndarray, out_without: np.ndarray, blobs, factor: int) -> dict:
    """Per blob and channel: fraction of the injected amplitude that did not survive."""
    nch = out_with.shape[0]
    d = downsample(out_with - out_without, factor)
    h, w = d.shape[-2:]
    result = {"blobs": [], "per_channel": {}}
    acc = [[] for _ in range(nch)]
    for b in blobs:
        prof = gaussian_blob((h, w), b.cx / factor, b.cy / factor, b.sigma / factor, b.sigma / factor)
        sel = prof > 0.05
        row = {"colour": b.colour, "sigma_px": b.sigma, "x": b.cx, "y": b.cy, "lost_pct": []}
        for c in range(nch):
            if b.amp[c] <= 0:
                row["lost_pct"].append(None)
                continue
            p = prof[sel].astype(np.float64)
            y = d[c][sel].astype(np.float64)
            A = np.stack([p, np.ones_like(p)], axis=1)       # intercept absorbs a tool's offset change
            slope = np.linalg.lstsq(A, y, rcond=None)[0][0]
            lost = 100.0 * (1.0 - slope / b.amp[c])
            row["lost_pct"].append(float(lost))
            acc[c].append(lost)
        result["blobs"].append(row)
    names = ("R", "G", "B") if nch == 3 else ("L",)
    for c in range(nch):
        result["per_channel"][names[c]] = float(np.mean(acc[c])) if acc[c] else None
    vals = [v for v in result["per_channel"].values() if v is not None]
    result["mean_lost_pct"] = float(np.mean(vals)) if vals else None
    return result
