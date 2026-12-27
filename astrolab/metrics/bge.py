# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Background-extraction metrics: residual gradient, signal loss, over-subtraction, colour patches.

Conventions
-----------
* ``I`` input, ``O`` tool output, ``D = I - O`` the *removed component* (equal to the background
  model for subtract-mode tools, up to a constant offset).  Metrics use ``D`` so that tools which
  add back a pedestal (GraXpert) or write no model are compared on equal terms.
* Everything is evaluated at a coarse *work* resolution (about 400 px on the short side), where
  the background model lives.  "sigma" means the robust per-pixel noise of the input at that
  resolution, measured on the sky mask.  It is a deliberately small unit, so "3 sigma" is a
  clearly visible deviation.
* Masks come from the input only (see ``masks.py``), never from a tool's output.

Absorbed-signal estimate (real data, truth unknown)
---------------------------------------------------
A smooth reference surface is fitted to ``D`` on sky pixels only and evaluated inside the signal
mask ``N``.  ``mean_N(D - D_ref)`` is the extra amount the model removed where the nebulosity is,
compared with what a gradient inferred from clean sky would remove.  Which reference is "right" is
exactly the ambiguity of background extraction, so four are used: polynomials of degree 1-3
(extrapolate the sky trend: highest estimate) and a thin-plate surface (interpolates across the
nebula: lowest).  The result is the **bracket** between them, with the midpoint as headline.  The
nebula's own height above the same reference gives the percentage.  On synthetic ground truth the
true value fell inside the bracket in every case tried; the injection test gives a ground-truth
number that does not depend on this bracket.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.interpolate import RBFInterpolator

from .. import surface
from ..masks import Masks, downsample, robust_sigma
from ..model import SUBTRACT

WORK_SIDE = 400
REF_DEGREES = (1, 2, 3)
CH = ("R", "G", "B")


@dataclass
class BgeOptions:
    small_scale: float = 0.02        # low-pass sigma as a fraction of the work short side
    large_scale: float = 0.10
    dark_sigma: float = 3.0
    patch_sigma: float = 1.0         # colour deviation threshold in noise sigma
    patch_min_area: float = 0.0005   # fraction of valid area
    min_signal_area: float = 0.002   # signal region smaller than this: skip loss estimate


@dataclass
class BgeReport:
    values: dict
    maps: dict = field(default_factory=dict)       # name -> array at work resolution
    patches: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    work_factor: int = 1                           # full-resolution px per work px
    scale: int = 1


def _mask_down(m: np.ndarray, g: int, thr: float) -> np.ndarray:
    return downsample(m.astype(np.float32), g) >= thr


def _lpn(a: np.ndarray, valid: np.ndarray, s: float) -> np.ndarray:
    """Gaussian low-pass of ``a`` using only pixels where ``valid`` (normalised convolution)."""
    m = valid.astype(np.float32)
    num = ndimage.gaussian_filter(a * m, s, mode="nearest")
    den = ndimage.gaussian_filter(m, s, mode="nearest")
    out = np.where(den > 0.05, num / np.maximum(den, 0.05), 0.0)
    return out.astype(np.float32)


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(a, np.float64) ** 2))) if a.size else float("nan")


def _hue(vec) -> str:
    i = int(np.argmax(np.abs(vec)))
    pos = ("red", "green", "blue")
    neg = ("cyan", "magenta", "yellow")
    return pos[i] if vec[i] > 0 else neg[i]


def _fit_ref(z: np.ndarray, sky: np.ndarray, deg: int) -> np.ndarray:
    return surface.eval_surface(surface.fit_surface(z, sky, deg), z.shape, deg)


def _tps_ref(z: np.ndarray, sky: np.ndarray, smoothing: float = 1e-2, max_points: int = 700,
             grid: int = 72) -> np.ndarray:
    """Smooth thin-plate surface through sky pixels: interpolates across the signal region, so it
    gives the *lowest* plausible signal-loss estimate (polynomials, which extrapolate the sky trend,
    give the highest).  Evaluated on a coarse grid and interpolated up, since it is smooth."""
    h, w = z.shape
    idx = np.flatnonzero(sky.ravel())
    idx = idx[np.linspace(0, idx.size - 1, min(max_points, idx.size)).astype(int)]
    ys, xs = np.divmod(idx, w)
    s = float(max(h, w))
    rbf = RBFInterpolator(np.stack([xs, ys], 1) / s, z.ravel()[idx].astype(np.float64),
                          kernel="thin_plate_spline", smoothing=smoothing)
    gh, gw = max(4, min(h, int(round(grid * h / max(h, w))))), max(4, min(w, grid))
    gy, gx = np.meshgrid(np.linspace(0, h - 1, gh), np.linspace(0, w - 1, gw), indexing="ij")
    coarse = rbf(np.stack([gx.ravel(), gy.ravel()], 1) / s).reshape(gh, gw)
    return ndimage.zoom(coarse, (h / gh, w / gw), order=1, mode="nearest")[:h, :w].astype(np.float32)


def _references(z: np.ndarray, sky: np.ndarray) -> list[np.ndarray]:
    return [_fit_ref(z, sky, d) for d in REF_DEGREES] + [_tps_ref(z, sky)]


def _sky_median(lp: np.ndarray, sky: np.ndarray) -> np.ndarray:
    return np.array([np.median(lp[c][sky]) if sky.any() else 0.0 for c in range(lp.shape[0])])


def _colour_deviation(arr: np.ndarray, lpv: np.ndarray, sky: np.ndarray, s: float) -> np.ndarray:
    """Chromatic deviation of a low-passed image: per-channel offset from its sky level with the
    mean over channels removed.  Returns (C, h, w)."""
    lp = np.stack([_lpn(arr[c], lpv, s) for c in range(arr.shape[0])])
    d = lp - _sky_median(lp, sky)[:, None, None]
    return d - d.mean(axis=0, keepdims=True)


def _patches(dev, unit, valid, sig, opts, scale, near_stars):
    mag = np.abs(dev).max(axis=0)
    binary = ndimage.binary_opening((mag > opts.patch_sigma * unit) & valid & ~near_stars, iterations=1)
    lab, n = ndimage.label(binary)
    vsum = max(int(valid.sum()), 1)
    items, keep = [], np.zeros_like(binary)
    if n:
        areas = np.asarray(ndimage.sum(binary, lab, np.arange(1, n + 1)))
        good = np.flatnonzero(areas >= opts.patch_min_area * vsum) + 1
        keep = np.isin(lab, good)
        for i in good:
            sel = lab == i
            ys, xs = np.nonzero(sel)
            vec = dev[:, sel].mean(axis=1) / unit
            items.append({"area_pct": 100.0 * float(areas[i - 1]) / vsum,
                          "x": float(xs.mean() * scale), "y": float(ys.mean() * scale),
                          "peak_sigma": float(mag[sel].max() / unit),
                          "rgb_sigma": [float(v) for v in vec], "hue": _hue(vec),
                          "in_signal": float(sig[sel].mean())})
    items.sort(key=lambda d: -d["area_pct"] * d["peak_sigma"])
    return items, mag, keep


def evaluate(inp: np.ndarray, out: np.ndarray, masks: Masks, model: np.ndarray | None = None,
             correction: str = SUBTRACT, opts: BgeOptions | None = None) -> BgeReport:
    """``inp``/``out`` are full resolution; ``model`` (if the tool wrote one) is a block mean at the
    analysis resolution, i.e. ``downsample(full_model, masks.factor)``."""
    o = opts or BgeOptions()
    f = masks.factor
    C = inp.shape[0]
    A_I, A_O = downsample(inp, f), downsample(out, f)
    g = max(1, int(round(min(masks.ashape) / WORK_SIDE)))
    I, O = downsample(A_I, g), downsample(A_O, g)
    D = I - O
    valid = _mask_down(masks.valid, g, 0.99)
    sky = _mask_down(masks.sky, g, 0.99) & valid
    sig = _mask_down(masks.signal, g, 0.5) & valid
    stars = _mask_down(masks.stars, g, 0.2)
    near_stars = ndimage.binary_dilation(stars, iterations=3)
    ns = valid & ~stars
    ws = min(valid.shape)
    s_small, s_large = max(2.0, o.small_scale * ws), max(4.0, o.large_scale * ws)
    scale = g * f

    warnings: list[str] = []
    flags: list[str] = []
    if sky.sum() < 0.02 * max(valid.sum(), 1):
        warnings.append("sky mask is too small for reliable metrics")

    sigma = np.array([robust_sigma((I[c] - ndimage.gaussian_filter(I[c], 1.5))[sky])
                      if sky.any() else 1e-6 for c in range(C)]) + 1e-12
    unit = float(np.mean(sigma))
    values: dict = {"noise_unit": [float(v) for v in sigma], "work_px_per_side": ws,
                    "correction": correction, "warnings": warnings}

    # ---- model recovery: is the tool's model consistent with input - output?
    if model is not None and correction == SUBTRACT and sky.any():
        B = downsample(model, g)
        res = D - B
        res = res - _sky_median(res, sky)[:, None, None]
        rms = _rms(res[:, sky]) / unit
        values["model_recovery"] = {"residual_rms_sigma": rms, "consistent": bool(rms < 1.0)}
        if rms >= 1.0:
            flags.append("model differs from input - output (offset, clipping or extra processing)")
    else:
        values["model_recovery"] = {"residual_rms_sigma": None, "consistent": None}

    # ---- A. residual gradient on the sky
    grad: dict = {"per_channel": {}}
    rms_o, rms_i = [], []
    for c in range(C):
        li, lo = _lpn(I[c], ns, s_small), _lpn(O[c], ns, s_small)
        ri = _rms(li[sky] - np.median(li[sky])) if sky.any() else float("nan")
        ro = _rms(lo[sky] - np.median(lo[sky])) if sky.any() else float("nan")
        rms_i.append(ri / sigma[c])
        rms_o.append(ro / sigma[c])
        grad["per_channel"][CH[c] if C == 3 else "L"] = {
            "input_rms_sigma": rms_i[-1], "output_rms_sigma": rms_o[-1],
            "improvement": float(ri / ro) if ro else None}
    grad["rms_sigma_mean"] = float(np.nanmean(rms_o))
    grad["input_rms_sigma_mean"] = float(np.nanmean(rms_i))
    grad["improvement"] = float(np.nanmean(rms_i) / max(np.nanmean(rms_o), 1e-12))
    if C == 3 and sky.any():
        cg = {}
        for name, (a, b) in {"R-G": (0, 1), "B-G": (2, 1)}.items():
            li = _lpn(I[a] - I[b], ns, s_small)
            lo = _lpn(O[a] - O[b], ns, s_small)
            cg[name] = {"input_rms_sigma": _rms(li[sky] - np.median(li[sky])) / unit,
                        "output_rms_sigma": _rms(lo[sky] - np.median(lo[sky])) / unit}
        grad["colour_gradient"] = cg
    values["gradient"] = grad
    if grad["rms_sigma_mean"] > 3.0:
        flags.append(f"residual gradient on sky is {grad['rms_sigma_mean']:.1f} sigma")

    # ---- B. signal loss
    Dl = np.stack([_lpn(D[c], valid, s_small) for c in range(C)])
    Il = np.stack([_lpn(I[c], ns, s_small) for c in range(C)])
    area = float(sig.sum() / max(valid.sum(), 1))
    loss: dict = {"signal_area_pct": 100.0 * area, "per_channel": {}}
    maps: dict = {"model_lp": Dl}
    if area < o.min_signal_area or sky.sum() < 200:
        loss["available"] = False
        warnings.append("no signal region (nebula) defined: signal loss not estimated; "
                        "draw a protect region")
    else:
        loss["available"] = True
        dips, pcts = [], []
        absorbed = np.zeros_like(Dl)
        for c in range(C):
            dref_l, iref_l = _references(Dl[c], sky), _references(Il[c], sky)
            dip_l, sig_l, pct_l = [], [], []
            for dref, iref in zip(dref_l, iref_l):
                dip = float(np.mean((Dl[c] - dref)[sig]))
                s_h = float(np.mean((Il[c] - iref)[sig]))
                dip_l.append(dip / sigma[c])
                sig_l.append(s_h / sigma[c])
                pct_l.append(100.0 * dip / s_h if s_h > 0.1 * sigma[c] else float("nan"))
            absorbed[c] = Dl[c] - 0.5 * (dref_l[1] + dref_l[-1])
            have = not np.all(np.isnan(pct_l))
            name = CH[c] if C == 3 else "L"
            lo, hi = (float(np.nanmin(pct_l)), float(np.nanmax(pct_l))) if have else (None, None)
            loss["per_channel"][name] = {
                "dip_sigma": 0.5 * (min(dip_l) + max(dip_l)),
                "dip_sigma_range": [float(min(dip_l)), float(max(dip_l))],
                "signal_sigma": float(np.median(sig_l)),
                "loss_pct": 0.5 * (lo + hi) if have else None,
                "loss_pct_range": [lo, hi] if have else None}
            dips.append(loss["per_channel"][name]["dip_sigma"])
            if have:
                pcts.append(loss["per_channel"][name]["loss_pct"])
        maps["absorbed"] = absorbed
        loss["dip_sigma_mean"] = float(np.mean(dips))
        loss["loss_pct_mean"] = float(np.mean(pcts)) if pcts else None
        loss["loss_pct_spread"] = float(max(pcts) - min(pcts)) if pcts else None
        # structure the removed component has at small scales, inside signal versus on sky
        Dl_big = np.stack([_lpn(D[c], valid, s_large) for c in range(C)])
        detail = Dl - Dl_big
        d_sky = _rms(detail[:, sky]) if sky.any() else float("nan")
        loss["model_detail_signal_over_sky"] = float(_rms(detail[:, sig]) / d_sky) if d_sky > 0 else None
        tot = float(np.var(Dl[:, valid]))
        loss["model_small_scale_fraction"] = float(np.var(detail[:, valid]) / tot) if tot > 0 else 0.0
        if (loss["loss_pct_mean"] or 0) > 10 or loss["dip_sigma_mean"] > 3:
            flags.append("model follows nebulosity (estimated signal loss)")
        if loss["loss_pct_spread"] is not None and loss["loss_pct_spread"] > 5:
            flags.append("signal loss differs between channels (colour change in nebulosity)")
    values["loss"] = loss

    # ---- over-subtraction and clipping
    lum_o = np.stack([_lpn(O[c], ns, s_small) for c in range(C)]).mean(axis=0)
    base = float(np.median(lum_o[sky])) if sky.any() else float(np.median(lum_o[valid]))
    dark = (lum_o - base) < -o.dark_sigma * unit
    halo = ndimage.binary_dilation(stars, iterations=8) & ~stars & valid
    vs = max(int(valid.sum()), 1)
    over = {"dark_frac_all_pct": 100.0 * float((dark & valid).sum() / vs),
            "dark_frac_signal_pct": 100.0 * float((dark & sig).sum() / sig.sum()) if sig.any() else None,
            "dark_frac_star_halo_pct": 100.0 * float((dark & halo).sum() / halo.sum()) if halo.any() else None,
            "min_depth_sigma": float((lum_o[valid] - base).min() / unit) if valid.any() else None}
    neg_o, neg_i = float((out < 0).mean()), float((inp < 0).mean())
    hi_o, hi_i = float((out >= 1.0).mean()), float((inp >= 1.0).mean())
    over.update(negative_pct=100 * neg_o, negative_pct_input=100 * neg_i,
                saturated_pct=100 * hi_o, saturated_pct_input=100 * hi_i)
    values["over_subtraction"] = over
    if (over["dark_frac_signal_pct"] or 0) > 2:
        flags.append("dark regions inside the nebulosity (over-subtraction)")
    if over["dark_frac_all_pct"] > 2:
        flags.append("large dark regions after correction")
    if neg_o > neg_i + 1e-3:
        flags.append("output creates negative values (possible clipping or over-subtraction)")
    if hi_o < hi_i - 1e-4:
        flags.append("output lost saturated pixels (clipped to 1.0)")

    # ---- C. colour
    colour: dict = {}
    patches: list = []
    if C == 3:
        ch = Dl - Dl.mean(axis=0, keepdims=True)
        ch = ch - _sky_median(ch, sky)[:, None, None]
        colour["model_chroma"] = {
            "sky_rms_sigma": _rms(ch[:, sky]) / unit if sky.any() else None,
            "signal_rms_sigma": _rms(ch[:, sig]) / unit if sig.any() else None,
            "max_abs_sigma": float(np.abs(ch[:, valid]).max() / unit) if valid.any() else None}
        p_o, mag_o, keep_o = _patches(_colour_deviation(O, ns, sky, s_small), unit, valid, sig, o,
                                      scale, near_stars)
        _, _, keep_i = _patches(_colour_deviation(I, ns, sky, s_small), unit, valid, sig, o,
                                scale, near_stars)
        sky_n = max(int(sky.sum()), 1)
        colour.update(patch_count=len(p_o),
                      patch_area_pct=100.0 * float(keep_o.sum()) / vs,
                      patch_area_pct_input=100.0 * float(keep_i.sum()) / vs,
                      patch_area_pct_sky=100.0 * float((keep_o & sky).sum()) / sky_n,
                      patch_area_pct_sky_input=100.0 * float((keep_i & sky).sum()) / sky_n,
                      patch_area_pct_signal=(100.0 * float((keep_o & sig).sum()) / sig.sum()
                                             if sig.any() else None),
                      threshold_sigma=o.patch_sigma)
        maps.update(patch_mag=mag_o / unit, patch_mask=keep_o, model_chroma=ch)
        patches = p_o
        # patches on clean sky are the warning sign; coloured nebulosity is legitimate colour
        if colour["patch_area_pct_sky"] > 0.5:
            flags.append("colour patches on the sky after correction")
    else:
        colour.update(patch_count=0, patch_area_pct=0.0)
    values["colour"] = colour

    values["tradeoff"] = {"x_gradient_sigma": grad["rms_sigma_mean"],
                          "y_loss_sigma": loss.get("dip_sigma_mean"),
                          "y_loss_pct": loss.get("loss_pct_mean")}
    maps.update(valid=valid, sky=sky, signal=sig)
    return BgeReport(values, maps, patches, flags, scale, g)
