# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Metrics for the deconvolution, noise-reduction and star-removal labs.

All measurements compare a tool's output with the same (preview) input, on luminance (the mean of
the channels), using masks and a star list built once from the input (:func:`analyse_input`):

* **sky**: pixels with no detectable signal (smoothed level below one noise sigma, away from stars);
* **signal**: extended structure (smoothed level above five noise sigmas, away from stars);
* **stars**: isolated, unsaturated stars fitted with a circular Gaussian.

Thresholds use the input's pixel-scale noise sigma, ``MAD(x - mean of the 4 neighbours) * 1.4826 /
sqrt(1.25)`` (exact for white noise).  Noise *metrics* use the sky noise at all scales up to ~8 px,
the clipped standard deviation of ``x - blur(x, 8 px)`` on the sky mask, which, unlike a MAD, stays
honest for smoothed outputs.  "Detail" is the band-pass energy (difference of
Gaussians, sigma 1 and 3 px) on the signal mask with the band-pass noise variance measured on the
sky subtracted, so that amplified or removed noise does not count as detail.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..masks import robust_sigma

FWHM_PER_SIGMA = 2.3548
MAX_STARS = 200
FIT_RADIUS = 7


@dataclass(frozen=True)
class MetricDef:
    key: str
    label: str
    fmt: str                  # format spec for the value
    better: str               # low | high | one | zero | "" (no ranking)
    tip: str
    unit: str = ""


DECONV_METRICS = (
    MetricDef("fwhm", "Star FWHM (median)", ".2f", "low", "Median FWHM of a circular Gaussian fitted to "
              "isolated, unsaturated stars; smaller is sharper.", "px"),
    MetricDef("fwhm_ratio", "FWHM after / before", ".2f", "low", "Median of the per-star FWHM ratio."),
    MetricDef("ring", "Dark rings (median depth)", ".1f", "low", "Deepest dip of the azimuthally averaged "
              "star profile between 1 and 3 FWHM below the local background, as % of the star's peak "
              "(dips within 3 sigma of the noise count as zero).", "%"),
    MetricDef("ring_frac", "Stars with dark rings", ".0f", "low", "Share of stars whose ring dip is "
              "significant (over 3 sigma and over 1% of the peak).", "%"),
    MetricDef("noise_gain", "Noise amplification", ".2f", "low", "Sky noise (scales up to ~8 px) after / "
              "before; deconvolution usually amplifies noise."),
    MetricDef("detail_gain", "Detail gain", ".2f", "high", "Band-pass (1-3 px) contrast on extended "
              "structure after / before, with the noise contribution removed."),
    MetricDef("detail_per_noise", "Detail gain / noise gain", ".2f", "high", "Above 1: structure "
              "gained more contrast than the noise did."),
    MetricDef("flux", "Star flux kept", ".1f", "one", "Median aperture flux (2.5 FWHM) after / before; "
              "deconvolution should conserve flux.", "%"),
    MetricDef("sky_shift", "Sky level shift", "+.2f", "zero", "Change of the sky median in units of "
              "the input noise sigma.", "\u03c3"),
    MetricDef("clipped", "New clipped pixels", ".3f", "low", "Pixels pushed to 0 or to the white point "
              "that were not there in the input.", "%"),
)

DENOISE_METRICS = (
    MetricDef("noise", "Noise sigma (sky)", ".2e", "low", "Clipped standard deviation of the "
              "sky after removing scales above ~8 px."),
    MetricDef("noise_reduction", "Noise reduction", ".2f", "high", "Sky noise before / after.",
              "\u00d7"),
    MetricDef("chroma_reduction", "Colour noise reduction", ".2f", "high", "Sky noise of R-G and B-G, "
              "before / after (RGB only).", "\u00d7"),
    MetricDef("blotch", "Blotchiness", ".2f", "low", "Share of the remaining sky noise at 3-8 px "
              "scales, relative to the same share in the input; above 1 the leftover noise is mottled "
              "or wormy."),
    MetricDef("detail_kept", "Detail kept", ".0f", "one", "Band-pass (1-3 px) contrast on extended "
              "structure after / before, with the noise contribution removed.", "%"),
    MetricDef("residual_corr", "Structure in removed part", ".2f", "low", "Correlation of the removed "
              "component (input - output, 2 px blur) with the input signal outside the sky; near 0 when "
              "only noise was removed."),
    MetricDef("signal_loss", "Signal level lost", "+.1f", "zero", "Mean of the removed component on "
              "extended structure minus its median on the sky, as % of the structure's level above the "
              "sky: lost contrast between structure and sky (a pedestal change does not count).", "%"),
    MetricDef("star_peak", "Star peaks kept", ".0f", "one", "Median fitted peak after / before.", "%"),
    MetricDef("faint_peak", "Faint star peaks kept", ".0f", "one", "The same for the fainter half of the "
              "stars, which noise reduction erodes first.", "%"),
    MetricDef("fwhm_ratio", "Star FWHM after / before", ".2f", "one", "Median per-star FWHM ratio; noise "
              "reduction should not bloat or shrink stars."),
    MetricDef("sky_shift", "Sky level shift", "+.2f", "zero", "Change of the sky median in units of the "
              "input noise sigma.", "\u03c3"),
)

STAR_METRICS = (
    MetricDef("residual_peak", "Residual star contrast", ".1f", "low", "Median positive core contrast "
              "in the starless image, relative to the input star's local core contrast. Noise below "
              "3 sigma is ignored; lower means more complete removal.", "%"),
    MetricDef("residual_stars", "Stars with residuals", ".0f", "low", "Input stars whose remaining "
              "positive core contrast exceeds 3 sigma and 1% of their original contrast.", "%"),
    MetricDef("hole_depth", "Star-hole depth", ".1f", "low", "Median negative core contrast at input "
              "star positions, relative to original contrast. Local annuli define the background; "
              "dips below 3 sigma are ignored.", "%"),
    MetricDef("star_holes", "Stars with holes", ".0f", "low", "Input stars whose core falls below "
              "the local background by over 3 sigma and 1% of original contrast.", "%"),
    MetricDef("nebula_loss", "Nebula level in stars layer", "+.1f", "zero", "Removed signal on the "
              "input's extended-structure mask, away from stars, relative to its level above the sky. "
              "A uniform pedestal shift is excluded; near zero is best.", "%"),
    MetricDef("nebula_corr", "Nebula structure in stars layer", "+.2f", "zero", "Correlation of "
              "input - starless with the input nebulosity, outside the grown star mask. Near zero "
              "means the stars layer does not contain coherent nebula structure."),
    MetricDef("detail_kept", "Nebula detail kept", ".0f", "one", "Noise-corrected 1-3 px band-pass "
              "contrast on the extended-structure mask after / before.", "%"),
    MetricDef("sky_shift", "Sky level shift", "+.2f", "zero", "Change of the smoothed sky median "
              "in units of the input pixel noise.", "\u03c3"),
)

METRICS = {"deconv": DECONV_METRICS, "denoise": DENOISE_METRICS, "stars": STAR_METRICS}


@dataclass
class Reference:
    """Analysis of a lab's (preview) input, shared by all candidates."""
    lum: np.ndarray
    bg: np.ndarray
    sigma: float
    sky: np.ndarray
    signal: np.ndarray | None
    star_mask: np.ndarray
    stars: np.ndarray            # (n, 5): x, y, fwhm, amplitude, flux
    noise: float                 # sky noise at all scales (see sky_noise)
    large: float                 # sky noise at 3-8 px scales
    band_noise: float            # band-pass noise variance on the sky
    band_signal: float           # band-pass variance on the signal mask
    chroma: float | None
    values: dict = field(default_factory=dict)        # metrics of the input itself

    @property
    def fwhm(self) -> float | None:
        return float(np.median(self.stars[:, 2])) if len(self.stars) else None


def luminance(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=0, dtype=np.float32) if a.ndim == 3 else np.asarray(a, np.float32)


def _background(L: np.ndarray) -> np.ndarray:
    """Smooth sky level: 25th percentile in coarse blocks, median filtered, interpolated."""
    H, W = L.shape
    f = max(16, min(H, W) // 8)
    h, w = max(1, H // f), max(1, W // f)
    v = L[:h * f, :w * f].reshape(h, f, w, f).transpose(0, 2, 1, 3).reshape(h, w, -1)
    small = np.percentile(v, 25, axis=2).astype(np.float32)
    small = ndimage.median_filter(small, size=3, mode="nearest")
    if small.size == 1:
        return np.full_like(L, small.item())
    bg = ndimage.zoom(small, (H / h, W / w), order=1, mode="nearest", grid_mode=True)
    out = np.empty_like(L)
    out[:min(H, bg.shape[0]), :min(W, bg.shape[1])] = bg[:H, :W]
    if bg.shape[0] < H:
        out[bg.shape[0]:] = out[bg.shape[0] - 1]
    if bg.shape[1] < W:
        out[:, bg.shape[1]:] = out[:, bg.shape[1] - 1:bg.shape[1]]
    return out


def _sky_offset(d: np.ndarray, sky: np.ndarray, s: float = 8.0, exclude: np.ndarray | None = None) -> float:
    """Median over the sky pixels of ``d`` blurred with a Gaussian of sigma ``s`` (on a 2x2 binned copy).

    The heavy blur matters: the sky mask selects noise dips, which a denoiser lifts, so the median of
    the unblurred difference would be biased. With ``exclude``, normalised masked smoothing prevents
    removed stars from leaking into the sky offset."""
    f = 2 if min(d.shape) >= 64 else 1
    h, w = d.shape[0] // f, d.shape[1] // f
    weight = None if exclude is None else (~exclude[:h * f, :w * f]).astype(np.float32)
    data = d[:h * f, :w * f]
    small = (data if weight is None else data * weight).reshape(h, f, w, f).mean(axis=(1, 3))
    small = ndimage.gaussian_filter(small, s / f, mode="nearest")
    if weight is not None:
        weight = ndimage.gaussian_filter(weight.reshape(h, f, w, f).mean(axis=(1, 3)), s / f, mode="nearest")
        small /= np.maximum(weight, 1e-12)
    ys, xs = np.nonzero(sky[:h * f, :w * f])
    return float(np.median(small[ys // f, xs // f])) if ys.size else 0.0


_LAP = np.array([[0, -0.25, 0], [-0.25, 1, -0.25], [0, -0.25, 0]], np.float32)


def pixel_noise(x: np.ndarray, mask: np.ndarray | None = None) -> float:
    r = ndimage.convolve(x, _LAP, mode="reflect")
    return robust_sigma(r[mask] if mask is not None else r) / np.sqrt(1.25)


def _band(x: np.ndarray) -> np.ndarray:
    return ndimage.gaussian_filter(x, 1.0) - ndimage.gaussian_filter(x, 3.0)


def _detail(L: np.ndarray, sky: np.ndarray, signal: np.ndarray | None) -> tuple[float, float]:
    b = _band(L)
    noise = float(np.var(b[sky])) if sky.any() else 0.0
    sig = float(np.var(b[signal])) if signal is not None else 0.0
    return noise, sig


def _chroma_noise(a: np.ndarray, sky: np.ndarray) -> float | None:
    if a.ndim != 3 or a.shape[0] != 3:
        return None
    return 0.5 * (sky_noise(a[0] - a[1], sky) + sky_noise(a[2] - a[1], sky))


def clipped_std(x: np.ndarray, kappa: float = 3.0, iters: int = 5) -> float:
    """Standard deviation with iterative kappa-sigma clipping around the median.

    Unlike the MAD this does not collapse to zero on heavily smoothed (sparse) data."""
    x = np.asarray(x, np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size < 10:
        return 0.0
    keep = x
    for _ in range(iters):
        m, s = float(np.median(keep)), float(keep.std())
        if s <= 0:
            return 0.0
        nxt = x[np.abs(x - m) < kappa * s]
        if nxt.size == keep.size or nxt.size < 10:
            break
        keep = nxt
    return float(keep.std())


def sky_noise(x: np.ndarray, sky: np.ndarray) -> float:
    """Noise on the sky at all scales up to ~8 px: clipped std of ``x - blur(x, 8)``."""
    return clipped_std((x - ndimage.gaussian_filter(x, 8.0))[sky])


def _large_noise(x: np.ndarray, sky: np.ndarray) -> float:
    """Noise at 3-8 px scales (mottle) on the sky."""
    return clipped_std((ndimage.gaussian_filter(x, 3.0) - ndimage.gaussian_filter(x, 8.0))[sky])


def _cutouts(r: np.ndarray, xy: np.ndarray, R: int) -> np.ndarray:
    H, W = r.shape
    p = np.pad(r, R, mode="reflect")
    xi = np.rint(xy[:, 0]).astype(int) + R
    yi = np.rint(xy[:, 1]).astype(int) + R
    o = np.arange(-R, R + 1)
    return p[(yi[:, None, None] + o[None, :, None]), (xi[:, None, None] + o[None, None, :])]


def _fit(cut: np.ndarray, s0: float, iters: int = 20) -> np.ndarray:
    """Batch Gauss-Newton fit of ``b + A exp(-((x-x0)^2+(y-y0)^2) / 2 s^2)`` to (n, k, k) cutouts.

    Returns (n, 5): dx, dy (from the cutout centre), s, A, b; NaN rows where the fit failed."""
    n, k, _ = cut.shape
    R = k // 2
    if n == 0:
        return np.zeros((0, 5))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float64)
    xx, yy = xx.ravel(), yy.ravel()
    d = cut.reshape(n, -1).astype(np.float64)
    b = np.percentile(d, 20, axis=1)
    A = d[:, (k * k) // 2] - b
    p = np.stack([np.zeros(n), np.zeros(n), np.full(n, s0), np.maximum(A, 1e-9), b], axis=1)
    lam = np.full(n, 1e-3)
    for _ in range(iters):
        dx = xx[None] - p[:, 0:1]
        dy = yy[None] - p[:, 1:2]
        s2 = p[:, 2:3] ** 2
        r2 = dx * dx + dy * dy
        g = np.exp(-r2 / (2 * s2))
        model = p[:, 4:5] + p[:, 3:4] * g
        res = d - model
        Ag = p[:, 3:4] * g
        J = np.stack([Ag * dx / s2, Ag * dy / s2, Ag * r2 / (s2 * p[:, 2:3]), g, np.ones_like(g)], axis=2)
        JT = J.transpose(0, 2, 1)
        M = JT @ J
        M = M + lam[:, None, None] * np.eye(5)[None] * np.maximum(np.diagonal(M, axis1=1, axis2=2), 1e-12)[:, :, None]
        try:
            step = np.linalg.solve(M, (JT @ res[:, :, None]))[:, :, 0]
        except np.linalg.LinAlgError:
            break
        q = p + step
        q[:, 2] = np.clip(q[:, 2], 0.3, R)
        dxq = xx[None] - q[:, 0:1]
        dyq = yy[None] - q[:, 1:2]
        mq = q[:, 4:5] + q[:, 3:4] * np.exp(-(dxq * dxq + dyq * dyq) / (2 * q[:, 2:3] ** 2))
        better = ((d - mq) ** 2).sum(1) < (res ** 2).sum(1)
        p[better] = q[better]
        lam = np.where(better, lam * 0.3, lam * 10)
    bad = (np.abs(p[:, 0]) > 2) | (np.abs(p[:, 1]) > 2) | (p[:, 3] <= 0) | (p[:, 2] >= R * 0.9)
    p[bad] = np.nan
    return p


def _ring_and_flux(r: np.ndarray, xy: np.ndarray, fwhm: float, peak: np.ndarray,
                   sigma: float) -> np.ndarray:
    """(n, 3): ring depth (fraction of the peak), ring significant (0/1), aperture flux."""
    n = len(xy)
    out = np.full((n, 3), np.nan)
    if n == 0 or not np.isfinite(fwhm):
        return out
    R = int(min(40, np.ceil(4.5 * fwhm)))
    cut = _cutouts(r, xy, R).reshape(n, -1).astype(np.float64)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    fx = xy[:, 0] - np.rint(xy[:, 0])
    fy = xy[:, 1] - np.rint(xy[:, 1])
    rad = np.hypot(xx.ravel()[None] - fx[:, None], yy.ravel()[None] - fy[:, None]) / fwhm
    ann = (rad >= 3.5) & (rad <= 4.5)
    local = np.array([np.median(c[a]) if a.any() else np.nan for c, a in zip(cut, ann)])
    edges = np.arange(1.0, 3.01, 0.25)
    depth = np.zeros(n)
    signif = np.zeros(n, bool)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rad >= lo) & (rad < hi)
        cnt = m.sum(1)
        mean = np.where(cnt > 0, (cut * m).sum(1) / np.maximum(cnt, 1), np.nan)
        dip = local - mean
        err = 3 * sigma / np.sqrt(np.maximum(cnt, 1)) + 3 * sigma / np.sqrt(np.maximum(ann.sum(1), 1))
        sig_ok = dip > err
        d = np.where(sig_ok, dip, 0.0) / peak
        depth = np.fmax(depth, d)
        signif |= sig_ok & (dip > 0.01 * peak)
    ap = rad <= 2.5
    flux = (cut * ap).sum(1) - local * ap.sum(1)
    out[:, 0] = depth
    out[:, 1] = signif
    out[:, 2] = flux
    return out


def _measure_stars(r: np.ndarray, xy: np.ndarray, sigma: float, s0: float | None = None) -> np.ndarray:
    """(n, 7): x, y, fwhm, amplitude, flux, ring depth, ring flag (NaN where the fit failed).

    Ring and flux radii scale with the median FWHM of the *input* (``s0``) so before / after use the
    same apertures."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    n = len(xy)
    res = np.full((n, 7), np.nan)
    if n == 0:
        return res
    p = _fit(_cutouts(r, xy, FIT_RADIUS), s0 if s0 else 1.5)
    res[:, 0] = np.rint(xy[:, 0]) + np.nan_to_num(p[:, 0])
    res[:, 1] = np.rint(xy[:, 1]) + np.nan_to_num(p[:, 1])
    res[:, 2] = p[:, 2] * FWHM_PER_SIGMA
    res[:, 3] = p[:, 3]
    ok = np.isfinite(p[:, 2])
    fwhm_ref = s0 * FWHM_PER_SIGMA if s0 else (float(np.median(res[ok, 2])) if ok.any() else np.nan)
    peak = np.where(np.isfinite(p[:, 3]), p[:, 3], np.nan)
    rf = _ring_and_flux(r, res[:, :2], fwhm_ref, peak, sigma)
    res[:, 4] = rf[:, 2]
    res[:, 5] = rf[:, 0]
    res[:, 6] = rf[:, 1]
    res[~ok, 2:] = np.nan
    return res


def _detect(r: np.ndarray, sigma: float, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isolated, unsaturated star positions (n, 2 as x, y) and a mask of all star-like sources."""
    H, W = r.shape
    sm = ndimage.gaussian_filter(r, 1.0)
    ss = sigma * 0.282                       # noise sigma after the 1 px blur
    peaks = (sm == ndimage.maximum_filter(sm, size=5)) & (sm > 5 * ss)
    py, px = np.nonzero(peaks)
    amp = sm[py, px]
    labels, nl = ndimage.label(sm > 3 * ss)
    mask = np.zeros_like(peaks)
    if nl:
        areas = np.bincount(labels.ravel(), minlength=nl + 1)
        lab = labels[py, px]
        compact = np.zeros(nl + 1, bool)
        compact[lab[(amp > 12 * ss) & (areas[lab] <= 2000)]] = True
        compact[0] = False
        mask = compact[labels]
        big = (amp > 12 * ss) & (areas[lab] > 2000)
        if big.any():
            disc = np.zeros_like(peaks)
            disc[py[big], px[big]] = True
            mask |= ndimage.binary_dilation(disc, iterations=8)
    mask = ndimage.binary_dilation(mask, iterations=2)
    strong = amp > 12 * ss
    white = float(np.max(L)) if L.size else 1.0
    lim = min(0.95, 0.98 * white)
    Lmax = ndimage.maximum_filter(L, size=3)
    sat = Lmax[py, px] >= lim
    m = FIT_RADIUS + 1
    inside = (px >= m) & (px < W - m) & (py >= m) & (py < H - m)
    cand = strong & ~sat & inside
    if cand.sum() and len(px) > 1:
        pts = np.stack([px, py], 1).astype(np.float64)
        ci = np.nonzero(cand)[0]
        # isolation: no other >5 sigma peak within FIT_RADIUS + 2
        near = cKDTree(pts).query_ball_point(pts[ci], FIT_RADIUS + 2, return_length=True) - 1
        cand[ci[near > 0]] = False
    ci = np.nonzero(cand)[0]
    ci = ci[np.argsort(-amp[ci])][:MAX_STARS]
    return np.stack([px[ci], py[ci]], 1).astype(np.float64), mask


def analyse_input(inp: np.ndarray) -> Reference:
    inp = np.asarray(inp, np.float32)
    L = luminance(inp)
    bg = _background(L)
    r = L - bg
    sigma0 = max(pixel_noise(L), 1e-9)
    positions, star_mask = _detect(r, sigma0, L)
    sm = ndimage.gaussian_filter(r, 1.5)
    sky = (sm < sigma0 * 0.188) & ~star_mask
    if sky.mean() < 0.02:
        free = ~star_mask if (~star_mask).any() else np.ones_like(star_mask)
        sky = free & (sm <= np.percentile(sm[free], 20))
    sigma = max(pixel_noise(L, sky), 1e-9)
    sm2 = ndimage.gaussian_filter(r, 2.0)
    grown = ndimage.binary_dilation(star_mask, iterations=3)
    signal = (sm2 > 5 * sigma * 0.141) & ~grown
    if signal.mean() < 0.005:
        signal = None
    stars = _measure_stars(r, positions, sigma)
    ok = np.isfinite(stars[:, 2]) if len(stars) else np.zeros(0, bool)
    stars = stars[ok]
    band_noise, band_signal = _detail(L, sky, signal)
    noise = max(sky_noise(L, sky), 1e-12)
    ref = Reference(L, bg, sigma, sky, signal, star_mask, stars, noise, _large_noise(L, sky),
                    band_noise, band_signal, _chroma_noise(inp, sky))
    ref.values = {"fwhm": ref.fwhm, "ring": _median_pct(stars[:, 5]) if len(stars) else None,
                  "ring_frac": _frac_pct(stars[:, 6]) if len(stars) else None, "noise": noise}
    return ref


def _median_pct(a) -> float | None:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.median(a) * 100) if a.size else None


def _frac_pct(a) -> float | None:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(a.mean() * 100) if a.size else None


def _ratio_median(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    return float(np.median(a[ok] / b[ok])) if ok.any() else None


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 50:
        return None
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else None


def _star_removal(ref: Reference, out: np.ndarray) -> dict:
    L = luminance(out)
    removed = ref.lum - L
    offset = _sky_offset(removed, ref.sky, exclude=ref.star_mask)
    v = {"stars": len(ref.stars), "sky_shift": float(-offset / ref.sigma),
         "residual_peak": None, "residual_stars": None, "hole_depth": None, "star_holes": None,
         "nebula_loss": None, "nebula_corr": None, "detail_kept": None}
    if ref.signal is not None:
        level = float((ref.lum - ref.bg)[ref.signal].mean())
        lost = removed[ref.signal] - offset
        v["nebula_loss"] = float(lost.mean() / level * 100) if level > 0 else None
        signal = (ref.lum - ref.bg)[ref.signal]
        corr = _corr(lost, signal)
        if corr is None and lost.size >= 50 and np.var(signal) > 0 and np.var(lost) < 1e-16:
            corr = 0.0
        v["nebula_corr"] = corr
        bn, bs = _detail(L, ref.sky, ref.signal)
        energy = ref.band_signal - ref.band_noise
        if energy > 0.25 * ref.band_noise:
            v["detail_kept"] = float(np.sqrt(max(bs - bn, 0.0) / energy) * 100)
    if len(ref.stars):
        fwhm = float(np.median(ref.stars[:, 2]))
        radius = min(32, max(FIT_RADIUS, int(np.ceil(3 * fwhm))))
        before = _cutouts(ref.lum, ref.stars[:, :2], radius)
        after = _cutouts(L, ref.stars[:, :2], radius)
        y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        dx = ref.stars[:, 0] - np.rint(ref.stars[:, 0])
        dy = ref.stars[:, 1] - np.rint(ref.stars[:, 1])
        r2 = (x[None] - dx[:, None, None]) ** 2 + (y[None] - dy[:, None, None]) ** 2
        widths = ref.stars[:, 2, None, None]
        core = r2 <= np.maximum(widths / 2, 1.0) ** 2
        annulus = (r2 >= (1.5 * widths) ** 2) & (r2 <= (2.5 * widths) ** 2)
        count = core.sum(axis=(1, 2))
        bg_in = np.ma.median(np.ma.array(before, mask=~annulus), axis=(1, 2)).filled(np.nan)
        bg_out = np.ma.median(np.ma.array(after, mask=~annulus), axis=(1, 2)).filled(np.nan)
        contrast = (before * core).sum(axis=(1, 2)) / count - bg_in
        residual = (after * core).sum(axis=(1, 2)) / count - bg_out
        threshold = 3 * ref.sigma * np.sqrt(1 / count + np.pi / (2 * np.maximum(annulus.sum(axis=(1, 2)), 1)))
        valid = np.isfinite(residual) & np.isfinite(contrast) & (contrast > threshold)
        v["stars"] = int(valid.sum())
        if valid.any():
            c, r, t = contrast[valid], residual[valid], threshold[valid]
            v["residual_peak"] = float(np.median(np.maximum(r - t, 0) / c) * 100)
            v["hole_depth"] = float(np.median(np.maximum(-r - t, 0) / c) * 100)
            v["residual_stars"] = float(((r > t) & (r > 0.01 * c)).mean() * 100)
            v["star_holes"] = float(((-r > t) & (-r > 0.01 * c)).mean() * 100)
    return v


def evaluate(step: str, ref: Reference, inp: np.ndarray, out: np.ndarray) -> dict:
    """Metric values (see :data:`METRICS`) of ``out`` against the analysed input ``ref``."""
    out = np.asarray(out, np.float32)
    if step == "stars":
        return _star_removal(ref, out)
    Lo = luminance(out)
    ro = Lo - ref.bg
    sigma_o = max(sky_noise(Lo, ref.sky), 1e-12)
    v: dict = {}
    if len(ref.stars):
        so = _measure_stars(ro, ref.stars[:, :2], sigma_o, s0=float(np.median(ref.stars[:, 2])) / FWHM_PER_SIGMA)
    else:
        so = np.zeros((0, 7))
    si = ref.stars
    sky_shift = (float(np.median(Lo[ref.sky])) - float(np.median(ref.lum[ref.sky]))) / ref.sigma
    bn, bs = _detail(Lo, ref.sky, ref.signal)
    detail_in = ref.band_signal - ref.band_noise
    detail = None
    if ref.signal is not None and detail_in > 0.25 * ref.band_noise:
        detail = float(np.sqrt(max(bs - bn, 0.0) / detail_in))
    if step == "deconv":
        v["fwhm"] = float(np.nanmedian(so[:, 2])) if len(so) and np.isfinite(so[:, 2]).any() else None
        v["fwhm_ratio"] = _ratio_median(so[:, 2], si[:, 2]) if len(so) else None
        v["ring"] = _median_pct(so[:, 5]) if len(so) else None
        v["ring_frac"] = _frac_pct(so[:, 6]) if len(so) else None
        v["noise_gain"] = sigma_o / ref.noise
        v["detail_gain"] = detail
        v["detail_per_noise"] = detail / v["noise_gain"] if detail is not None else None
        flux = _ratio_median(so[:, 4], si[:, 4]) if len(so) else None
        v["flux"] = flux * 100 if flux is not None else None
        v["sky_shift"] = sky_shift
        a, b = np.asarray(inp), out
        lo = (b <= 0) & (a > 0)
        hi = (b >= 0.9999) & (a < 0.9999)
        v["clipped"] = float((lo | hi).mean() * 100)
    else:
        v["noise"] = sigma_o
        v["noise_reduction"] = ref.noise / sigma_o
        co = _chroma_noise(out, ref.sky)
        v["chroma_reduction"] = ref.chroma / co if ref.chroma and co else None
        lf_o = _large_noise(Lo, ref.sky)
        v["blotch"] = (lf_o / sigma_o) / (ref.large / ref.noise) if ref.large > 0 else None
        v["detail_kept"] = detail * 100 if detail is not None else None
        removed = ndimage.gaussian_filter(ref.lum - Lo, 2.0)
        structure = ~ref.sky
        v["residual_corr"] = _corr(removed[structure], ndimage.gaussian_filter(ref.lum - ref.bg, 2.0)[structure])
        if ref.signal is not None:
            level = float((ref.lum - ref.bg)[ref.signal].mean())
            lost = float(removed[ref.signal].mean()) - _sky_offset(ref.lum - Lo, ref.sky)
            v["signal_loss"] = lost / level * 100 if level > 0 else None
        else:
            v["signal_loss"] = None
        if len(so):
            peak = so[:, 3] / si[:, 3]
            ok = np.isfinite(peak)
            v["star_peak"] = float(np.median(peak[ok]) * 100) if ok.any() else None
            faint = ok & (si[:, 3] <= np.median(si[:, 3]))
            v["faint_peak"] = float(np.median(peak[faint]) * 100) if faint.any() else None
            v["fwhm_ratio"] = _ratio_median(so[:, 2], si[:, 2])
        else:
            v["star_peak"] = v["faint_peak"] = v["fwhm_ratio"] = None
        v["sky_shift"] = sky_shift
    v["stars"] = int(np.isfinite(so[:, 2]).sum()) if len(so) else 0
    return v


def rank(step: str, results: dict) -> dict:
    """``{metric key: uid of the best candidate}`` for metrics with a direction."""
    best = {}
    for m in METRICS[step]:
        if not m.better:
            continue
        vals = {uid: v.get(m.key) for uid, v in results.items() if v.get(m.key) is not None}
        if len(vals) < 2:
            continue
        if m.better == "low":
            score = {u: x for u, x in vals.items()}
        elif m.better == "high":
            score = {u: -x for u, x in vals.items()}
        elif m.better == "one":
            target = 100.0 if m.unit == "%" else 1.0
            score = {u: abs(x - target) for u, x in vals.items()}
        else:
            score = {u: abs(x) for u, x in vals.items()}
        best[m.key] = min(score, key=score.get)
    return best
