# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2005-2011 Francois Meyer
# Copyright (C) 2012-2026 team free-astro (see Siril AUTHORS)
# Sample-position optimization is based on AutoDBE, Copyright (C) Franklin Marek.
# Copyright (C) 2026 AstroLab contributors
"""Standalone Python adaptation of Siril's background extraction.

Based on src/algos/background_extraction.c at Siril revision
45cfd57f777eb9b1f3b63fec681d35a8c3a3f83e. See THIRD_PARTY.md.
Images are linear floating-point arrays, either (H, W) or (C, H, W).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist


class BackgroundResult(NamedTuple):
    output: np.ndarray
    background: np.ndarray
    samples: np.ndarray | None  # (x, y), or None for sample-free mode


def _round(value: float) -> int:
    return int(np.floor(value + 0.5))


def _design(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    return np.stack([x ** i * y ** j
                     for i in range(degree + 1)
                     for j in range(degree + 1 - i)], axis=-1)


def _evaluate(coef: np.ndarray, shape: tuple[int, int], degree: int) -> np.ndarray:
    h, w = shape
    x = np.linspace(-1, 1, w)[None, :]
    y = np.linspace(-1, 1, h)[:, None]
    result = np.zeros(shape, dtype=np.float64)
    k = 0
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            result += coef[k] * x ** i * y ** j
            k += 1
    return result.astype(np.float32)


def _polynomial(image: np.ndarray, keep: np.ndarray, degree: int) -> np.ndarray:
    h, w = image.shape
    indices = np.flatnonzero(keep)
    terms = (degree + 1) * (degree + 2) // 2
    if len(indices) < terms:
        raise ValueError("not enough independent pixels for polynomial fit")
    normal = np.zeros((terms, terms))
    target = np.zeros(terms)
    for start in range(0, len(indices), 65536):
        idx = indices[start:start + 65536]
        x = (idx % w) / (w - 1) * 2 - 1
        y = (idx // w) / (h - 1) * 2 - 1
        matrix = _design(x, y, degree)
        normal += matrix.T @ matrix
        target += matrix.T @ image.ravel()[idx]
    if np.linalg.matrix_rank(normal) < terms:
        raise ValueError("not enough independent pixels for polynomial fit")
    # Siril's automatic polynomial uses a small ridge on its normal equations.
    coef = np.linalg.solve(normal + np.eye(terms) * 1e-9, target)
    return _evaluate(coef, image.shape, degree)


def _lowpass(image: np.ndarray, radius: int, passes: int) -> np.ndarray:
    sigma = np.sqrt(passes * radius * (radius + 1) / 3.0)
    r = _round((-1.0 + np.sqrt(1.0 + 4.0 * sigma * sigma)) / 2.0)
    if sigma < 0.25 or r < 1:
        return image.copy()
    result = image.astype(np.float32, copy=True)
    for _ in range(3):
        result = ndimage.uniform_filter(result, size=2 * r + 1, mode="nearest")
    return result


def _auto_fit(image: np.ndarray, radius: int, degree: int | None,
              protect: bool, threshold: float, amount: float,
              smoothness: float) -> np.ndarray:
    def fit(keep: np.ndarray) -> np.ndarray:
        if degree is not None:
            return _polynomial(image, keep, degree)
        if keep.all():
            return _lowpass(image, radius, 2)
        filled = np.where(keep, image, image[keep].mean()).astype(np.float32)
        for _ in range(10):
            filled = np.where(keep, image, _lowpass(filled, radius, 2))
        return _lowpass(filled, radius, 2)

    keep = np.ones(image.shape, dtype=bool)
    model = fit(keep)
    previous = keep.size
    minimum = max(16, int(0.02 * keep.size))
    for iteration in range(20):
        residual = image - model
        reference = residual[keep]
        median = np.median(reference)
        sigma = 1.4826 * np.median(np.abs(reference - median)) + 1e-12
        new_keep = (residual <= median + 2 * sigma) & (residual >= median - 4 * sigma)
        if protect:
            detected = (residual - median > threshold).astype(np.float32)
            grow = max(1, _round(radius * (0.5 + amount)))
            new_keep &= _lowpass(detected, grow, 2) <= (1 - amount) * 0.5 + 1e-3
        count = int(new_keep.sum())
        if count < minimum:
            rank = min(minimum, residual.size - 1)
            cutoff = np.partition(residual.ravel(), rank)[rank]
            new_keep = residual <= cutoff
            count = int(new_keep.sum())
        model = fit(new_keep)
        change = abs(count - previous) / keep.size
        keep, previous = new_keep, count
        if iteration > 0 and change < 1e-4:
            break
    if degree is None and smoothness > 0:
        model = _lowpass(model, max(1, _round(radius * smoothness)), 3)
    return model


def _resize(image: np.ndarray, shape: tuple[int, int], *, aligned: bool) -> np.ndarray:
    h, w = shape
    if aligned:
        y = np.linspace(0, image.shape[0] - 1, h)
        x = np.linspace(0, image.shape[1] - 1, w)
    else:
        y = (np.arange(h) + 0.5) * image.shape[0] / h - 0.5
        x = (np.arange(w) + 0.5) * image.shape[1] / w - 0.5
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return ndimage.map_coordinates(image, [yy, xx], order=1, mode="nearest")


def _auto_model(image: np.ndarray, scale: float, smoothness: float, protect: bool,
                threshold: float, amount: float, simplified: bool, degree: int,
                downsample: int) -> np.ndarray:
    h, w = image.shape
    sh, sw = h // downsample, w // downsample
    if min(sh, sw) < 2:
        raise ValueError("image is too small for the downsample factor")
    small = image[:sh * downsample, :sw * downsample].reshape(
        sh, downsample, sw, downsample).mean(axis=(1, 3)).astype(np.float32)
    radius = max(1, _round(scale / 100 * min(sh, sw)))
    args = (protect, threshold, amount, smoothness)
    if simplified:
        poly = _auto_fit(small, radius, degree, *args)
        model = poly + _auto_fit(small - poly, radius, None, *args)
    else:
        model = _auto_fit(small, radius, None, *args)
    return _resize(model, (h, w), aligned=True)


def _grid_samples(image: np.ndarray, per_line: int, tolerance: float,
                  border: int, optimize: bool) -> np.ndarray:
    h, w = image.shape
    size, radius = 25, 12
    width, height = w - 2 * border, h - 2 * border
    if width < size + 2 or height < size + 2:
        raise ValueError("image or selected border is too small for 25-pixel samples")
    spacing = (width - (per_line * size + 2)) / (per_line - 1)
    step = size + spacing
    if step < 1:
        raise ValueError("too many samples per line for the image size")
    nrows = 1
    while nrows * size + _round((nrows - 1) * spacing) < height - 2:
        nrows += 1
    nrows -= 1
    if nrows < 1:
        raise ValueError("image is too small for the sample grid")
    y_offset = (height - 2 - (nrows * size + (nrows - 1) * _round(spacing))) // 2 + 1
    median = float(np.median(image))
    if median <= 0:
        raise ValueError("sample-based extraction requires a positive image median")

    def patch(x: int, y: int) -> float:
        return float(np.median(image[y - radius:y + radius + 1, x - radius:x + radius + 1]))

    candidates = []
    for i in range(per_line):
        for j in range(nrows):
            x = border + _round(i * step) + radius + 1
            y = border + y_offset + _round(j * step) + radius
            if not (radius <= x < w - radius and radius <= y < h - radius):
                continue
            if optimize:
                for _ in range(100):
                    best, bx, by = patch(x, y), x, y
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            xx, yy = x + dx, y + dy
                            if (dx or dy) and radius <= xx < w - radius and radius <= yy < h - radius:
                                value = patch(xx, yy)
                                if value < best:
                                    best, bx, by = value, xx, yy
                    if (bx, by) == (x, y):
                        break
                    x, y = bx, by
                if not (border <= x < w - border and border <= y < h - border):
                    continue
            candidates.append((x, y, patch(x, y)))
    if not candidates:
        raise ValueError("no background samples fit inside the image")
    mad = np.median([abs(v - median) for _, _, v in candidates])
    threshold = median + mad * tolerance
    accepted = []
    for x, y, value in candidates:
        if value <= 0 or (tolerance > 0 and value >= threshold):
            continue
        if all((x - px) ** 2 + (y - py) ** 2 >= size ** 2 for px, py in accepted):
            accepted.append((x, y))
    if not accepted:
        raise ValueError("no background samples passed the tolerance threshold")
    return np.asarray(accepted, dtype=int)


def _sample_model(image: np.ndarray, points: np.ndarray, method: str,
                  degree: int, smooth: float) -> np.ndarray:
    h, w = image.shape
    values = np.array([np.median(image[y - 12:y + 13, x - 12:x + 13])
                       for x, y in points])
    if method == "poly":
        xy = points / np.array([w - 1, h - 1]) * 2 - 1
        a = _design(xy[:, 0], xy[:, 1], degree)
        coef, _, rank, _ = np.linalg.lstsq(a, values, rcond=None)
        if rank < a.shape[1]:
            raise ValueError("not enough independent background samples for polynomial fit")
        return _evaluate(coef, image.shape, degree)

    ws, hs = _round(w / 4), _round(h / 4)
    # The upstream implementation scales x by height and y by width.
    xy = np.floor(points * np.array([hs / h, ws / w]) + 0.5)

    def kernel(dist2: np.ndarray) -> np.ndarray:
        result = np.zeros_like(dist2)
        valid = dist2 > 1e-5
        result[valid] = 0.5 * dist2[valid] * np.log(dist2[valid])
        return result

    n = len(points)
    if n < 2:
        raise ValueError("RBF requires at least two background samples")
    k = kernel(cdist(xy, xy, "sqeuclidean"))
    smoothing = 1e-4 * 10 ** ((smooth - 0.5) * 3)
    k[np.diag_indices(n)] = smoothing * k.sum() / n
    system = np.ones((n + 1, n + 1))
    system[:n, :n] = k
    system[n, n] = 0
    try:
        coef = np.linalg.solve(system, np.append(values, 0))
    except np.linalg.LinAlgError as exc:
        raise ValueError("background samples do not form a solvable RBF system") from exc
    yy, xx = np.indices((hs, ws))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    out = np.empty(len(grid))
    for start in range(0, len(grid), 4096):
        out[start:start + 4096] = kernel(cdist(grid[start:start + 4096], xy, "sqeuclidean")) @ coef[:n] + coef[n]
    return _resize(out.reshape(hs, ws), (h, w), aligned=False).astype(np.float32)


def extract_background(image: np.ndarray, *, method: str = "auto",
                       correction: str = "subtract", samples: int = 20,
                       tolerance: float = 1.0, border: int = 0, optimize: bool = False,
                       degree: int = 1, rbf_smoothing: float = 0.5,
                       scale: float = 5.0, smoothness: float = 1.0,
                       protect: bool = True, protect_threshold: float = 0.05,
                       protect_amount: float = 0.5, simplified: bool = False,
                       downsample: int = 4) -> BackgroundResult:
    """Return corrected image, absolute background model, and optional sample coordinates.

    ``method`` is ``auto``, ``rbf``, or ``poly``. Inputs must be finite,
    linear float images in Siril's usual 0-1 scale; no clipping is performed.
    Crop stacking borders before using ``auto``.
    """
    data = np.asarray(image)
    if data.ndim == 2:
        data = data[None]
        mono = True
    elif data.ndim == 3 and data.shape[0] in (1, 3):
        mono = False
    else:
        raise ValueError("image must have shape (H, W), (1, H, W), or (3, H, W)")
    if not np.issubdtype(data.dtype, np.floating) or not np.isfinite(data).all():
        raise ValueError("image must contain finite floating-point values")
    if min(data.shape[-2:]) < 2:
        raise ValueError("image must be at least 2 by 2")
    if method not in ("auto", "rbf", "poly") or correction not in ("subtract", "divide"):
        raise ValueError("invalid extraction method or correction")
    if method == "auto":
        if (not isinstance(downsample, int) or downsample not in (1, 2, 4, 8)
                or not isinstance(degree, int) or not 1 <= scale <= 10
                or not np.isfinite(smoothness) or smoothness < 0
                or not np.isfinite(protect_threshold) or protect_threshold < 0
                or not 0 <= protect_amount <= 1 or not 1 <= degree <= 6):
            raise ValueError("invalid automatic extraction parameters")
        points = None
        models = [_auto_model(ch, scale, smoothness, protect, protect_threshold,
                              protect_amount, simplified, degree, downsample) for ch in data]
        background = np.stack(models)
        level = np.median(background, axis=(1, 2))[:, None, None]
    else:
        if (not isinstance(samples, int) or samples < 2 or not isinstance(border, int)
                or border < 0 or not np.isfinite(tolerance) or not isinstance(degree, int)
                or not 1 <= degree <= 4
                or not 0 <= rbf_smoothing <= 1):
            raise ValueError("invalid sample-based extraction parameters")
        points = _grid_samples(data.mean(axis=0), samples, tolerance, border, optimize)
        background = np.stack([_sample_model(ch, points, method, degree, rbf_smoothing) for ch in data])
        values = [np.median(ch[y - 12:y + 13, x - 12:x + 13])
                  for ch in data for x, y in points]
        level = np.mean(values)
    if correction == "subtract":
        output = data - background + level
    elif method == "auto":
        output = data / np.maximum(background, 1e-6) * level
    else:
        if np.any(background == 0):
            raise ValueError("cannot divide by a zero background model")
        output = data / background * data.mean(axis=(1, 2), keepdims=True)
    if mono:
        output, background = output[0], background[0]
    return BackgroundResult(output.astype(np.float32), background.astype(np.float32), points)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="linear FITS or NumPy .npy image")
    parser.add_argument("output", help="output FITS or .npy image (must not already exist)")
    parser.add_argument("--method", choices=("auto", "rbf", "poly"), default="auto")
    parser.add_argument("--correction", choices=("subtract", "divide"), default="subtract")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=1.0)
    parser.add_argument("--border", type=int, default=0)
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--rbf-smoothing", type=float, default=0.5)
    parser.add_argument("--scale", type=float, default=5.0)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--no-protect", action="store_true")
    parser.add_argument("--protect-threshold", type=float, default=0.05)
    parser.add_argument("--protect-amount", type=float, default=0.5)
    parser.add_argument("--simplified", action="store_true")
    parser.add_argument("--downsample", type=int, default=4)
    args = parser.parse_args()
    src, dst = Path(args.input), Path(args.output)
    if dst.exists():
        parser.error("output already exists")
    if src.suffix.lower() == ".npy" and dst.suffix.lower() == ".npy":
        data = np.load(src, allow_pickle=False)
        header = None
    elif src.suffix.lower() in (".fit", ".fits", ".fts") and dst.suffix.lower() in (".fit", ".fits", ".fts"):
        from astropy.io import fits
        data, header = fits.getdata(src, header=True)
        if np.issubdtype(data.dtype, np.integer):
            raise ValueError("convert integer FITS data to linear floating point before processing")
    else:
        parser.error("input and output must both be FITS or both be .npy")
    result = extract_background(data, method=args.method, correction=args.correction,
                                samples=args.samples, tolerance=args.tolerance, border=args.border,
                                optimize=args.optimize, degree=args.degree, rbf_smoothing=args.rbf_smoothing,
                                scale=args.scale, smoothness=args.smoothness, protect=not args.no_protect,
                                protect_threshold=args.protect_threshold, protect_amount=args.protect_amount,
                                simplified=args.simplified, downsample=args.downsample)
    if header is None:
        with dst.open("xb") as stream:
            np.save(stream, result.output)
    else:
        for key in ("BZERO", "BSCALE", "DATAMIN", "DATAMAX"):
            header.remove(key, ignore_missing=True)
        fits.PrimaryHDU(result.output, header=header).writeto(dst, overwrite=False)


if __name__ == "__main__":
    main()
