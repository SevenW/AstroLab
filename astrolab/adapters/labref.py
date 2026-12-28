# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Built-in reference methods for the deconvolution and noise-reduction labs.

They need no external program, so the labs work (and can be tested) everywhere, and they give a
plain, well-understood baseline to compare the specialised tools with:

* Richardson-Lucy deconvolution with a circular Gaussian PSF (Richardson 1972, Lucy 1974);
* starlet (isotropic undecimated wavelet, B3 spline) soft-threshold noise reduction
  (Starck, Murtagh & Fadili, *Sparse Image and Signal Processing*, 2010).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..masks import robust_sigma
from .base import Cancelled, RunContext

B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16.0
# noise sigma of starlet scales 1..6 for unit white noise (Starck & Murtagh)
STARLET_NOISE = (0.889, 0.200, 0.086, 0.041, 0.020, 0.010)


def richardson_lucy(img: np.ndarray, fwhm: float, iterations: int, ctx: RunContext | None = None) -> np.ndarray:
    """Per-channel Richardson-Lucy with a Gaussian PSF of ``fwhm`` pixels (the PSF is symmetric,
    so its adjoint is itself)."""
    sigma = max(float(fwhm), 0.3) / 2.3548
    out = np.empty_like(img, dtype=np.float32)
    eps = 1e-7
    for c in range(img.shape[0]):
        obs = np.maximum(np.asarray(img[c], np.float32), eps)
        est = obs.copy()
        for _ in range(int(iterations)):
            if ctx is not None and ctx.cancel.is_set():
                raise Cancelled()
            blurred = ndimage.gaussian_filter(est, sigma, mode="reflect", truncate=4.0)
            est *= ndimage.gaussian_filter(obs / np.maximum(blurred, eps), sigma, mode="reflect", truncate=4.0)
        out[c] = est
    return out


def _smooth(x: np.ndarray, step: int) -> np.ndarray:
    k = np.zeros(4 * step + 1, np.float32)
    k[::step] = B3
    y = ndimage.convolve1d(x, k, axis=0, mode="mirror")
    return ndimage.convolve1d(y, k, axis=1, mode="mirror")


def starlet_denoise(img: np.ndarray, threshold: float = 2.5, scales: int = 4, amount: float = 1.0,
                    ctx: RunContext | None = None) -> np.ndarray:
    """Soft-threshold the first ``scales`` starlet scales at ``threshold`` noise sigmas; the noise
    sigma of each channel is estimated from the finest scale (MAD)."""
    scales = int(np.clip(scales, 1, len(STARLET_NOISE)))
    out = np.empty_like(img, dtype=np.float32)
    for c in range(img.shape[0]):
        cur = np.asarray(img[c], np.float32)
        rec = np.zeros_like(cur)
        sigma = None
        for j in range(scales):
            if ctx is not None and ctx.cancel.is_set():
                raise Cancelled()
            nxt = _smooth(cur, 2 ** j)
            w = cur - nxt
            if sigma is None:
                sigma = robust_sigma(w) / STARLET_NOISE[0]
            t = threshold * sigma * STARLET_NOISE[j]
            rec += np.sign(w) * np.maximum(np.abs(w) - t, 0.0)
            cur = nxt
        den = rec + cur
        out[c] = amount * den + (1.0 - amount) * img[c]
    return out
