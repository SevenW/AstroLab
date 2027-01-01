# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Linear processing workflow (no Qt): the ordered steps and the image handed from step to step.

The order follows StretchLab's ``docs/processing-order.md``: crop the stacking edges, remove the
background, colour-calibrate (plate solve + SPCC), deconvolve, reduce noise, remove stars, and
hand the linear result to StretchLab.  Plate solving only adds a WCS solution to the header, so it
runs together with SPCC on the background-extracted image.

Every step reads the output of the nearest earlier step that has one (or the original) and writes
one output.  Replacing a step's output drops the outputs of all later steps, so a later result is
never based on an outdated input.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    subtitle: str
    kind: str                      # crop | bge | spcc | lab | starless | stretch
    why: str
    tools: str = ""


STEPS: tuple[Step, ...] = (
    Step("crop", "Crop", "Stacking edges", "crop",
         "Ragged or zero-filled stacking borders break background models and statistics. Siril's "
         "automatic background extraction fits the whole frame, so crop before it."),
    Step("bge", "Background", "Gradient removal", "bge",
         "Light pollution adds signal, so subtracting it is valid only on linear data. A gradient "
         "also skews colour, so remove it before colour calibration."),
    Step("color", "Colour", "Plate solve + SPCC", "spcc",
         "SPCC uses star photometry against Gaia spectra. It works only on linear data with the "
         "gradient already gone, and needs the field's coordinates (plate solve)."),
    Step("deconv", "Deconvolution", "Sharpen the PSF", "lab",
         "Blur is modelled as a convolution, which holds only on linear data. Run it after "
         "calibration and before noise reduction.",
         "Compared here: Siril Richardson-Lucy / Wiener / split Bregman, BlurXTerminator (rc-astro "
         "CLI), GraXpert AI, SyQon Parallax; or import a result from PixInsight and others"),
    Step("denoise", "Noise", "Light noise reduction", "lab",
         "Deconvolution amplifies noise, so reduce it afterwards. Keep it gentle: the stretch "
         "exposes the rest, and stronger reduction comes later.",
         "Compared here: Siril denoise (NL-Bayes, VST, DA3D, SOS), NoiseXTerminator (rc-astro "
         "CLI), GraXpert AI, SyQon Prism; or import a result"),
    Step("stars", "Stars", "Starless layer", "starless",
         "Splits the image into a starless layer and a stars layer so that StretchLab can stretch "
         "them separately. Compare removal, residual stars, star holes and nebula leakage before applying.",
         "Compared here: StarNet++ (Siril's reversible linear pre-stretch), StarXTerminator "
         "(rc-astro CLI), SyQon Axiom; or import a starless layer"),
    Step("stretch", "Stretch", "StretchLab hand-off", "stretch",
         "Steps that shape the look of the picture run after the linear stage. StretchLab "
         "compares stretches, optionally star-separated."),
)
STEP_KEYS = tuple(s.key for s in STEPS)
WCS_PREFIXES = ("CTYPE", "CRVAL", "CRPIX", "CDELT", "CUNIT", "CROTA", "CD1_", "CD2_", "PC1_", "PC2_",
                "PV1_", "PV2_", "A_", "B_", "AP_", "BP_")
WCS_KEYS = ("LONPOLE", "LATPOLE", "WCSAXES", "PLTSOLVD")


def step(key: str) -> Step:
    return STEPS[STEP_KEYS.index(key)]


@dataclass
class Stage:
    """An image as it leaves one step of the workflow."""
    data: np.ndarray
    header: object = None
    name: str = "image"
    label: str = "Original"
    step: str = ""
    path: str = ""
    skipped: bool = False
    starless: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


class Pipeline:
    """The original image plus the output of every completed step."""

    def __init__(self):
        self.original: Stage | None = None
        self.outputs: dict[str, Stage] = {}
        self.generation = 0
        self.lock = threading.RLock()

    def reset(self, original: Stage | None) -> None:
        with self.lock:
            self.original = original
            self.outputs = {}
            self.generation += 1

    def input_for(self, key: str) -> Stage | None:
        with self.lock:
            for k in reversed(STEP_KEYS[:STEP_KEYS.index(key)]):
                if k in self.outputs:
                    return self.outputs[k]
            return self.original

    def output(self, key: str) -> Stage | None:
        return self.outputs.get(key)

    def set_output(self, key: str, stage: Stage) -> list[str]:
        """Store ``stage`` as the output of ``key``; return the later steps whose output was dropped."""
        with self.lock:
            if self.original is None:
                raise ValueError("no image is open")
            stage.step = key
            self.outputs[key] = stage
            dropped = [k for k in STEP_KEYS[STEP_KEYS.index(key) + 1:] if self.outputs.pop(k, None) is not None]
            self.generation += 1
            return dropped

    def skip(self, key: str) -> list[str]:
        inp = self.input_for(key)
        if inp is None:
            raise ValueError("no image is open")
        return self.set_output(key, replace(inp, label=f"{step(key).title} skipped", skipped=True,
                                            meta=dict(inp.meta)))

    def clear_output(self, key: str) -> list[str]:
        with self.lock:
            idx = STEP_KEYS.index(key)
            dropped = [k for k in STEP_KEYS[idx:] if self.outputs.pop(k, None) is not None]
            if dropped:
                self.generation += 1
            return dropped

    def state(self, key: str) -> str:
        """done | skipped | todo"""
        out = self.outputs.get(key)
        if out is None:
            return "todo"
        return "skipped" if out.skipped else "done"

    def final(self) -> Stage | None:
        return self.input_for(STEP_KEYS[-1])

    def history(self) -> list[tuple[str, str]]:
        with self.lock:
            return [(k, self.outputs[k].label) for k in STEP_KEYS if k in self.outputs]


# ----------------------------------------------------------------- crop
@dataclass(frozen=True)
class CropBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def margins(self, width: int, height: int) -> tuple[int, int, int, int]:
        """(left, top, right, bottom) pixels removed."""
        return self.x0, self.y0, width - self.x1, height - self.y1

    @classmethod
    def from_margins(cls, width: int, height: int, left: int, top: int, right: int, bottom: int) -> "CropBox":
        box = cls(int(left), int(top), int(width - right), int(height - bottom))
        if min(left, top, right, bottom) < 0 or box.width < 16 or box.height < 16:
            raise ValueError("the crop leaves less than 16 pixels")
        return box

    def is_full(self, width: int, height: int) -> bool:
        return (self.x0, self.y0, self.x1, self.y1) == (0, 0, width, height)


def empty_pixels(data: np.ndarray) -> np.ndarray:
    """Pixels that no frame covered: zero (or negative) in every channel, as stackers fill them."""
    return np.all(data <= 0.0, axis=0)


def detect_crop(data: np.ndarray, tolerance: float = 0.002, margin: int = 0) -> CropBox:
    """Largest box whose edges are (almost) free of empty stacking-border pixels.

    Greedily removes the image edge (row or column) with the largest fraction of empty pixels
    until every edge has at most ``tolerance`` empty pixels, then insets ``margin`` more pixels.
    """
    _, h, w = data.shape
    bad = empty_pixels(data)
    x0, y0, x1, y1 = 0, 0, w, h
    if bad.any():
        while x1 - x0 > 16 and y1 - y0 > 16:
            fractions = (bad[y0, x0:x1].mean(), bad[y1 - 1, x0:x1].mean(),
                         bad[y0:y1, x0].mean(), bad[y0:y1, x1 - 1].mean())
            worst = int(np.argmax(fractions))
            if fractions[worst] <= tolerance:
                break
            if worst == 0:
                y0 += 1
            elif worst == 1:
                y1 -= 1
            elif worst == 2:
                x0 += 1
            else:
                x1 -= 1
    m = max(0, int(margin))
    m = min(m, (x1 - x0 - 16) // 2, (y1 - y0 - 16) // 2)
    return CropBox(x0 + m, y0 + m, x1 - m, y1 - m)


def strip_wcs(header):
    """Copy of ``header`` without its plate solution (pixel coordinates changed)."""
    if header is None:
        return None
    hdr = header.copy()
    for key in list(hdr.keys()):
        if key in WCS_KEYS or any(key.startswith(p) for p in WCS_PREFIXES):
            hdr.remove(key, ignore_missing=True, remove_all=True)
    return hdr


def crop_stage(stage: Stage, box: CropBox) -> Stage:
    _, h, w = stage.data.shape
    if box.is_full(w, h):
        return replace(stage, label="Full image (no crop)", meta=dict(stage.meta, crop=None))
    if not (0 <= box.x0 < box.x1 <= w and 0 <= box.y0 < box.y1 <= h):
        raise ValueError("crop box is outside the image")
    data = np.ascontiguousarray(stage.data[:, box.y0:box.y1, box.x0:box.x1])
    hdr = strip_wcs(stage.header)
    left, top, right, bottom = box.margins(w, h)
    if hdr is not None:
        hdr.add_history(f"AstroLab crop: left {left} top {top} right {right} bottom {bottom} px")
    return replace(stage, data=data, header=hdr, label=f"Cropped to {box.width} x {box.height}",
                   meta=dict(stage.meta, crop=(left, top, right, bottom)))


def has_wcs(header) -> bool:
    return (header is not None and "CRVAL1" in header and "CRVAL2" in header
            and ("CD1_1" in header or "CDELT1" in header or "PC1_1" in header))


# ------------------------------------------------------------ StretchLab
def find_stretchlab(configured: str | None = None) -> str | None:
    """StretchLab launcher script: ``ASTROLAB_STRETCHLAB``, the configured path, or a ``StretchLab``
    folder next to AstroLab's."""
    import os
    import sys
    script = "run_stretchlab.bat" if sys.platform == "win32" else "run_stretchlab.sh"
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for cand in (os.environ.get("ASTROLAB_STRETCHLAB"), configured,
                 os.path.join(os.path.dirname(here), "StretchLab", script)):
        if not cand:
            continue
        if os.path.isdir(cand):
            cand = os.path.join(cand, script)
        if os.path.isfile(cand):
            return cand
    return None


def stretchlab_command(launcher: str, image: str, starless: str | None = None, stars: str | None = None):
    """Command that opens ``image`` (the linear image with its stars) in StretchLab, together with its
    ``--starless`` and ``--stars`` layers when given: an argument list, or for a Windows batch file
    one ``cmd /s /c ""launcher" "args""`` string (cmd's quoting rules)."""
    args = [image] + (["--starless", starless] if starless else []) + (["--stars", stars] if stars else [])
    if launcher.lower().endswith(".sh"):
        return ["/bin/bash", launcher] + args
    if launcher.lower().endswith((".bat", ".cmd")):
        inner = " ".join(f'"{a}"' for a in [launcher] + args)
        return f'cmd.exe /s /c "{inner}"'
    return [launcher] + args


def launch_stretchlab(launcher: str, image: str, starless: str | None = None, stars: str | None = None):
    import os
    import subprocess
    import sys
    cmd = stretchlab_command(launcher, image, starless, stars)
    kw = {"cwd": os.path.dirname(launcher)}
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, **kw)
