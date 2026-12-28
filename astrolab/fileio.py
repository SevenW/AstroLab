# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Image loading and saving.

Images are float32 ``(C, H, W)`` arrays in display orientation (top row first).
Unlike a display pipeline the data is **never clipped or normalised**: linear
processing needs negative values and values above 1 to survive.  Integer
files are scaled to [0, 1] by their dtype range; floating point is kept as is.

FITS stores rows bottom-first unless ``ROWORDER = 'TOP-DOWN'``.  The row order
is recorded in ``meta['roworder']`` and rows are flipped on load and on save so
that a file written by AstroLab is read back identically.
"""
from __future__ import annotations

import os

import numpy as np

FITS_EXT = (".fit", ".fits", ".fts", ".fz")
TIFF_EXT = (".tif", ".tiff")


class ImageData:
    def __init__(self, data: np.ndarray, meta: dict | None = None):
        if data.ndim != 3 or data.dtype != np.float32:
            raise ValueError("ImageData needs a float32 (C, H, W) array")
        self.data = data
        self.meta = meta or {}

    @property
    def shape(self):
        return self.data.shape


def _to_float32(arr: np.ndarray) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.integer):
        scale = 1.0 / np.iinfo(arr.dtype).max
        return (arr.astype(np.float32) * np.float32(scale))
    return np.asarray(arr, dtype=np.float32)


def _check(data: np.ndarray, path: str) -> None:
    if data.shape[0] not in (1, 3):
        raise ValueError(f"{os.path.basename(path)}: expected 1 or 3 channels, got {data.shape[0]}")
    if not np.isfinite(data).all():
        raise ValueError(f"{os.path.basename(path)}: image contains NaN or infinite values")


def read_fits(path: str) -> ImageData:
    from astropy.io import fits
    with fits.open(path, memmap=False, do_not_scale_image_data=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None and h.data.ndim >= 2), None)
        if hdu is None:
            raise ValueError(f"{os.path.basename(path)}: no image data")
        raw = hdu.data
        header = hdu.header.copy()
    if raw.ndim == 2:
        raw = raw[None]
    if raw.ndim != 3:
        raise ValueError(f"{os.path.basename(path)}: unsupported FITS shape {raw.shape}")
    data = _to_float32(raw)
    roworder = str(header.get("ROWORDER", "BOTTOM-UP")).strip().upper()
    if roworder != "TOP-DOWN":
        data = data[:, ::-1, :]
    data = np.ascontiguousarray(data)
    _check(data, path)
    return ImageData(data, {"format": "FITS", "path": path, "header": header, "roworder": roworder})


def write_fits(path: str, data: np.ndarray, header=None, roworder: str = "TOP-DOWN") -> None:
    """Write float32 FITS.  ``roworder`` is the order stored in the file."""
    from astropy.io import fits
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if roworder.upper() != "TOP-DOWN":
        arr = arr[..., ::-1, :]
    hdr = header.copy() if header is not None else fits.Header()
    for key in ("BZERO", "BSCALE", "DATAMIN", "DATAMAX"):
        hdr.remove(key, ignore_missing=True)
    hdr["ROWORDER"] = roworder.upper()
    fits.PrimaryHDU(data=np.ascontiguousarray(arr, dtype=">f4"), header=hdr).writeto(path, overwrite=True)


def read_tiff(path: str) -> ImageData:
    import tifffile
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 3:
        if arr.shape[-1] in (1, 3, 4) and arr.shape[0] not in (1, 3):
            arr = np.moveaxis(arr, -1, 0)
    else:
        raise ValueError(f"{os.path.basename(path)}: unsupported TIFF shape {arr.shape}")
    if arr.shape[0] == 4:
        arr = arr[:3]
    data = np.ascontiguousarray(_to_float32(arr))
    _check(data, path)
    return ImageData(data, {"format": "TIFF", "path": path})


def write_tiff(path: str, data: np.ndarray) -> None:
    import tifffile
    arr = np.asarray(data, dtype=np.float32)
    if arr.shape[0] == 1:
        arr = arr[0]
    else:
        arr = np.moveaxis(arr, 0, -1)
    tifffile.imwrite(path, arr, photometric="minisblack" if arr.ndim == 2 else "rgb")


def load(path: str) -> ImageData:
    ext = os.path.splitext(path)[1].lower()
    if ext in FITS_EXT:
        return read_fits(path)
    if ext in TIFF_EXT:
        return read_tiff(path)
    raise ValueError(f"Unsupported file type: {ext or path}")
