# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Comparison labs for deconvolution, noise reduction and star removal (no Qt).

A :class:`Lab` holds candidates (a tool plus its parameters) that run on a *preview* of the step's
input: a region of interest at full resolution, a downscaled copy or the full image.  Runs go
through a :class:`RunQueue` with separate GPU and CPU lanes and concurrency limits, results are
cached by (input, preview, tool, parameters), and every result is measured against the same input
analysis (:mod:`astrolab.metrics.lab`).  The chosen candidate is then applied to the full image.
"""
from __future__ import annotations

import itertools
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .adapters import labref
from .adapters.base import Cancelled, ImageMismatchError, RunContext, RunResult, ToolError, match_orientation
from .metrics import lab as metrics

STEPS = ("deconv", "denoise", "stars")
FAMILIES = {"builtin": "AstroLab", "siril": "Siril", "rcastro": "RC-Astro CLI", "pyscript": "Siril script"}
LANES = ("gpu", "cpu")
DEFAULT_LIMITS = {"gpu": 1, "cpu": 2}


def _memory_error(text: str) -> str:
    for line in text.splitlines():
        if re.search(r"out[\s_-]+of[\s_-]+memory|MemoryError|bad_alloc|"
                     r"(?:failed|unable|cannot) to allocate.*memory|"
                     r"(?:not enough|insufficient) (?:gpu |system |device )?memory|"
                     r"memory allocation failed|CUBLAS_STATUS_ALLOC_FAILED",
                     line, re.IGNORECASE):
            return line.removeprefix("log: ").strip()
    return ""


# ----------------------------------------------------------------------------------- tools
@dataclass(frozen=True)
class Param:
    name: str
    label: str
    kind: str                       # float | int | bool | choice
    default: object
    lo: float | None = None
    hi: float | None = None
    step: float | None = None
    choices: tuple = ()
    tip: str = ""

    def coerce(self, v):
        if self.kind == "bool":
            return bool(v)
        if self.kind == "choice":
            return v if v in self.choices else self.default
        try:
            x = float(v)
        except (TypeError, ValueError):
            return self.default
        if not math.isfinite(x):
            return self.default
        if self.lo is not None:
            x = max(self.lo, x)
        if self.hi is not None:
            x = min(self.hi, x)
        return int(round(x)) if self.kind == "int" else x


@dataclass(frozen=True)
class Tool:
    key: str
    step: str
    label: str
    family: str                     # builtin | siril | rcastro | pyscript
    params: tuple = ()
    accel: bool = False             # can use a GPU
    about: str = ""
    script: str = ""                # pyscript file name
    script_mac: str = ""            # preferred pyscript on macOS (falls back to ``script``)
    native_scale: bool = False      # result depends on pixel scale (downscaled previews mislead)
    launcher: str = ""              # AstroLab launcher (astrolab/sirilscripts) that runs ``script``
    models: str = ""                # Cosmic Clarity model set the tool needs (sharpen | denoise)

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}

    def coerce(self, params: dict | None) -> dict:
        params = params or {}
        return {p.name: p.coerce(params.get(p.name, p.default)) for p in self.params}

    def param(self, name: str) -> Param:
        return next(p for p in self.params if p.name == name)


def _device(choices=("auto", "gpu", "cpu"), default="auto"):
    return Param("device", "Device", "choice", default, choices=choices,
                 tip="Where the network runs. GPU runs share the GPU lane of the run queue.")


_FWHM = Param("fwhm", "PSF FWHM (px)", "float", 0.0, 0.0, 20.0, 0.1,
              tip="Full width at half maximum of the Gaussian PSF; 0 = measured from the stars of the input.")
_PSF = Param("psf", "PSF", "choice", "stars", choices=("stars", "blind", "gaussian"),
             tip="stars: Siril fits the PSF to stars in the image; blind: estimated from the whole image; "
                 "gaussian: a Gaussian of the FWHM below.")
_ALPHA = Param("alpha", "Regularisation alpha (0 = Siril default)", "float", 0.0, 0.0, 100000.0, 100.0,
               tip="Siril's -alpha: lower values regularise more. 0 leaves Siril's default.")
GRAXPERT_AS = "GraXpert-AI-AS.py"   # github.com/SevenW/siril-tools GraXpert-AppleSilicon (CoreML)
CC_SCRIPT = "CosmicClarity_Native.py"
CC_ABOUT = ("siril-scripts CosmicClarity_Native.py (Cosmic Clarity AI4 in Siril's Python: PyTorch on CUDA, "
            "MPS or the CPU), run through its command line. Needs the AI4 models: downloaded on the Models tab "
            "of the script's window, or SetiAstroSuite Pro's models folder.")
CC_SHARPEN_MODES = {"both": "Both", "stellar": "Stellar Only", "non-stellar": "Non-Stellar Only"}

TOOLS: dict[str, Tool] = {t.key: t for t in (
    Tool("builtin_rl", "deconv", "Richardson-Lucy (AstroLab)", "builtin",
         (_FWHM, Param("iterations", "Iterations", "int", 20, 1, 300, 1)),
         about="Plain Richardson-Lucy with a Gaussian PSF, a reference without regularisation."),
    Tool("siril_rl", "deconv", "Siril Richardson-Lucy", "siril",
         (_PSF, _FWHM, Param("iterations", "Iterations", "int", 10, 1, 500, 1),
          Param("method", "Method", "choice", "multiplicative", choices=("multiplicative", "gradient"),
                tip="multiplicative: classic Richardson-Lucy (-mul). gradient: Siril's default gradient "
                    "descent, which changes the image very little at the default step size."),
          Param("gdstep", "Gradient step", "float", 0.0005, 0.00001, 0.01, 0.0001,
                tip="Step size of the gradient method (-gdstep)."),
          Param("reg", "Regularisation", "choice", "none", choices=("none", "tv", "fh"),
                tip="tv: total variation; fh: Frobenius norm of the Hessian."), _ALPHA),
         about="makepsf + rl (Siril 1.2+)."),
    Tool("siril_wiener", "deconv", "Siril Wiener", "siril", (_PSF, _FWHM, _ALPHA),
         about="makepsf + wiener: a one-step linear filter (Siril 1.2+)."),
    Tool("siril_sb", "deconv", "Siril split Bregman", "siril",
         (_PSF, _FWHM, Param("iterations", "Iterations", "int", 1, 1, 100, 1), _ALPHA),
         about="makepsf + sb: total-variation regularised (Siril 1.2+)."),
    Tool("bxt", "deconv", "BlurXTerminator", "rcastro",
         (Param("ss", "Sharpen stars", "float", 0.5, 0.0, 0.7, 0.05),
          Param("ash", "Adjust star halos", "float", 0.0, -0.5, 0.5, 0.05),
          Param("sn", "Sharpen nonstellar", "float", 0.5, 0.0, 1.0, 0.05),
          Param("nsd", "Nonstellar PSF diameter (0 = auto)", "float", 0.0, 0.0, 8.0, 0.1),
          Param("correct_only", "Correct only", "bool", False,
                tip="Correct PSF aberrations without sharpening; the sharpening, halo and PSF diameter "
                    "settings are then ignored."), _device()),
         accel=True, native_scale=True, about="RC-Astro CLI (rc-astro bxt)."),
    Tool("graxpert_deconv", "deconv", "GraXpert AI deconvolution", "pyscript",
         (Param("strength", "Strength", "float", 0.5, 0.0, 1.0, 0.05),
          Param("psfsize", "PSF size (0 = measured FWHM)", "float", 0.0, 0.0, 20.0, 0.1),
          Param("mode", "Model", "choice", "object", choices=("object", "stellar")),
          _device(("gpu", "cpu"), "gpu")),
         accel=True, native_scale=True, script="GraXpert-AI.py", script_mac=GRAXPERT_AS,
         about="siril-scripts GraXpert-AI.py (needs GraXpert and its deconvolution models). On macOS "
               "GraXpert-AI-AS.py is preferred: it runs the models with CoreML when they have been "
               "converted with Onnx2CoreML.py."),
    Tool("cc_sharpen", "deconv", "Cosmic Clarity sharpen", "pyscript",
         (Param("target", "Sharpen", "choice", "both", choices=tuple(CC_SHARPEN_MODES),
                tip="Stars, non-stellar detail or both (--sharpening-mode)."),
          Param("stellar", "Stellar amount", "float", 0.5, 0.0, 1.0, 0.05),
          Param("nonstellar", "Non-stellar amount", "float", 0.5, 0.0, 1.0, 0.05),
          Param("auto_psf", "Auto PSF", "bool", True,
                tip="Measure the non-stellar PSF in each tile; off uses the radius below."),
          Param("psf", "Non-stellar PSF radius (px)", "float", 3.0, 1.0, 8.0, 0.1,
                tip="Used when Auto PSF is off (--nonstellar-psf)."),
          Param("channels", "Channels separately", "bool", False, tip="Sharpen R, G and B on their own."),
          _device(("gpu", "cpu"), "gpu")),
         accel=True, native_scale=True, script=CC_SCRIPT, launcher="cosmic_clarity.py", models="sharpen",
         about=CC_ABOUT),
    Tool("builtin_starlet", "denoise", "Starlet threshold (AstroLab)", "builtin",
         (Param("threshold", "Threshold (sigma)", "float", 2.5, 0.5, 6.0, 0.1),
          Param("scales", "Scales", "int", 4, 1, 6, 1),
          Param("amount", "Amount", "float", 1.0, 0.0, 1.0, 0.05)),
         about="Soft-thresholded isotropic wavelet, a simple reference."),
    Tool("siril_denoise", "denoise", "Siril denoise", "siril",
         (Param("method", "Method", "choice", "nlbayes", choices=("nlbayes", "vst", "da3d", "sos"),
                tip="nlbayes: non-local Bayes; vst: with variance-stabilising transform (photon-limited "
                    "data); da3d: data-adaptive dual-domain refinement; sos: strengthen-operate-subtract "
                    "boosting."),
          Param("mod", "Modulation", "float", 1.0, 0.0, 1.0, 0.05, tip="1 = full effect."),
          Param("sos", "SOS iterations", "int", 3, 1, 10, 1),
          Param("cosmetic", "Cosmetic correction", "bool", True,
                tip="Siril's default. On undersampled stars it also flattens star cores, which shows up "
                    "as 'Structure in removed part'."),
          Param("indep", "Channels independently", "bool", False)),
         about="denoise (Siril 1.2+)."),
    Tool("nxt", "denoise", "NoiseXTerminator", "rcastro",
         (Param("dn", "Denoise", "float", 0.9, 0.0, 1.0, 0.05,
                tip="Overall strength; with a separate colour strength, the intensity strength."),
          Param("split", "Separate colour strength", "bool", False,
                tip="Use --di (intensity) and --dc (colour) instead of one --dn: the CLI rejects --dn "
                    "together with per-band options."),
          Param("dc", "Colour denoise", "float", 0.9, 0.0, 1.0, 0.05),
          Param("fs", "Frequency scale (px)", "float", 5.0, 1.0, 100.0, 0.5),
          Param("it", "Iterations", "int", 2, 1, 5, 1), _device()),
         accel=True, about="RC-Astro CLI (rc-astro nxt)."),
    Tool("graxpert_denoise", "denoise", "GraXpert AI denoise", "pyscript",
         (Param("strength", "Strength", "float", 0.5, 0.0, 1.0, 0.05), _device(("gpu", "cpu"), "gpu")),
         accel=True, script="GraXpert-AI.py", script_mac=GRAXPERT_AS,
         about="siril-scripts GraXpert-AI.py (needs GraXpert). On macOS GraXpert-AI-AS.py is preferred: "
               "it runs the denoise models with CoreML when they have been converted with Onnx2CoreML.py."),
    Tool("prism", "denoise", "SyQon Prism", "pyscript",
         (Param("model", "Model", "choice", "mini", choices=("mini", "deep"),
                tip="deep needs the licensed SyQon model."),
          Param("modulation", "Modulation", "float", 1.0, 0.0, 1.0, 0.05), _device(("gpu", "cpu"), "gpu")),
         accel=True, script="Prism.py", about="siril-scripts SyQon/Prism.py. If GPU output does not match the "
         "input, AstroLab retries on the CPU; this can take much longer on large images."),
    Tool("cc_denoise", "denoise", "Cosmic Clarity denoise", "pyscript",
         (Param("strength", "Luminance strength", "float", 0.5, 0.0, 1.0, 0.05, tip="--denoise-strength"),
          Param("color", "Colour strength", "float", 0.5, 0.0, 1.0, 0.05, tip="--denoise-color"),
          Param("mode", "Mode", "choice", "full", choices=("full", "luminance", "separate"),
                tip="full: luminance and colour; luminance: luminance only; separate: each channel on its "
                    "own with the mono network."),
          Param("model", "Network", "choice", "full", choices=("full", "lite", "walking"),
                tip="full: the AI4 NAFNet; lite: lighter and faster; walking: trained for walking noise. "
                    "lite and walking need their own model files."),
          _device(("gpu", "cpu"), "gpu")),
         accel=True, script=CC_SCRIPT, launcher="cosmic_clarity.py", models="denoise", about=CC_ABOUT),
    Tool("silentium", "denoise", "VeraLux Silentium", "pyscript",
         (Param("intensity", "Noise intensity", "int", 25, 0, 100, 1,
                tip="Slider units as in the window, which shows them divided by 50 as 'Log S'."),
          Param("detail", "Detail guard (%)", "int", 50, 0, 100, 1),
          Param("shadow", "Shadow smoothness (%)", "int", 10, 0, 100, 1),
          Param("chroma", "Chroma denoise", "bool", True),
          Param("chroma_strength", "Chroma strength (%)", "int", 30, 0, 100, 1),
          Param("adaptive", "Adaptive noise model", "bool", True),
          Param("stars", "Protect stars (findstar)", "bool", True)),
         script="VeraLux_Silentium.py", launcher="veralux_silentium.py",
         about="siril-scripts VeraLux/VeraLux_Silentium.py: VeraLux's noise reduction, wavelet (SWT) noise "
               "suppression for linear data with star and structure protection, NumPy on the CPU. The script "
               "only has a window, so AstroLab's launcher calls its engine with the values of the sliders."),
    Tool("starnet", "stars", "StarNet++", "siril",
         (Param("upscale", "Upscale tight stars", "bool", False,
                tip="Upsample 2x for inference and return to the original size."),
          Param("stride", "Stride (px)", "choice", 256, choices=(64, 128, 256),
                tip="StarNet's recommended stride is 256.")),
         accel=True, native_scale=True,
         about="Siril starnet -stretch: reversible pre-stretch for linear images. Install StarNet++ "
               "and configure its CLI path in Siril Preferences > Miscellaneous."),
    Tool("sxt", "stars", "StarXTerminator", "rcastro", (_device(),),
         accel=True, native_scale=True, about="RC-Astro CLI (rc-astro sxt). Requires an SXT CLI licence "
         "and its model; the output is the starless image."),
    Tool("syqon_starless", "stars", "SyQon Starless", "pyscript",
         (Param("model", "Model", "choice", "zenith", choices=("zenith", "axiom3"),
                tip="Zenith downloads on first use; Axiom V3 requires the separately installed model."),
          Param("tile_size", "Tile size (px)", "choice", 512, choices=(256, 320, 384, 512, 640, 768, 896, 1024)),
          Param("overlap", "Tile overlap (px)", "choice", 64, choices=(0, 16, 32, 48, 64, 96, 128)),
          _device(("gpu", "cpu"), "gpu")),
         accel=True, native_scale=True, script="Starless.py",
         about="siril-scripts SyQon/Starless.py (Siril 1.4+), in programmatic mode. Uses reversible "
               "stretching for linear input. Models live in Siril's user-data syqon_starless folder."),
)}

DEFAULTS = {
    "deconv": [("builtin_rl", {}), ("siril_rl", {}), ("siril_wiener", {}), ("bxt", {}), ("graxpert_deconv", {}),
               ("cc_sharpen", {})],
    "denoise": [("builtin_starlet", {}), ("siril_denoise", {}), ("siril_denoise", {"method": "vst"}),
                ("nxt", {}), ("graxpert_denoise", {}), ("prism", {}), ("cc_denoise", {}), ("silentium", {})],
    "stars": [("starnet", {}), ("sxt", {}), ("syqon_starless", {})],
}


def tools_for(step: str) -> list[Tool]:
    return [t for t in TOOLS.values() if t.step == step]


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def label_for(tool: Tool, params: dict) -> str:
    """Tool name plus the parameters that differ from the defaults (device excluded)."""
    diff = [f"{p.label.split(' (')[0].lower()} {_fmt(params.get(p.name))}" for p in tool.params
            if p.name != "device" and params.get(p.name, p.default) != p.default]
    return tool.label + (f" ({', '.join(diff)})" if diff else "")


def lane_for(tool: Tool, params: dict) -> str:
    return "gpu" if tool.accel and params.get("device", "auto") != "cpu" else "cpu"


# ------------------------------------------------------------------------------- environment
class ToolEnv:
    """Runs a tool on an array.  ``siril`` and ``rcastro`` are callables returning the current
    adapters (so that the Settings dialog can replace them)."""

    def __init__(self, siril=lambda: None, rcastro=lambda: None, scripts=None, models=None):
        from .adapters import siril as siril_mod
        self.siril = siril
        self.rcastro = rcastro
        self._scripts = scripts if scripts is not None else (lambda name: siril_mod.find_script(name))
        self._models = models if models is not None else siril_mod.cc_models_dir
        self._script_cache: dict[str, str | None] = {}
        self._models_cache: dict[str, str | None] = {}

    def refresh(self):
        self._script_cache.clear()
        self._models_cache.clear()

    def script(self, name: str) -> str | None:
        if name not in self._script_cache:
            self._script_cache[name] = self._scripts(name)
        return self._script_cache[name]

    def models_dir(self, mode: str) -> str | None:
        """Folder of the Cosmic Clarity AI4 models of ``mode``."""
        if mode not in self._models_cache:
            self._models_cache[mode] = self._models(mode)
        return self._models_cache[mode]

    def script_for(self, tool: Tool) -> str | None:
        """The script that runs ``tool``: on macOS its ``script_mac`` when installed, else ``script``."""
        if tool.script_mac and sys.platform == "darwin":
            path = self.script(tool.script_mac)
            if path:
                return path
        return self.script(tool.script)

    def status(self, tool: Tool) -> tuple[bool, str]:
        from .adapters import siril as siril_mod
        if tool.family == "builtin":
            return True, "built in"
        if tool.family == "rcastro":
            a = self.rcastro()
            return a.available() if a is not None else (False, "rc-astro CLI not configured")
        a = self.siril()
        if a is None:
            return False, "siril-cli not configured"
        ok, msg = a.available()
        if not ok:
            return ok, msg
        if tool.family == "pyscript":
            path = self.script_for(tool)
            if not path:
                alt = f" (or {tool.script_mac})" if tool.script_mac and sys.platform == "darwin" else ""
                return False, (f"{tool.script}{alt} not found: update the scripts in Siril (Scripts > Get "
                               "scripts), add its folder to Siril's script folders, or set the siril-scripts "
                               "folder in Settings")
            v = a._version
            if v is not None and v < siril_mod.MIN_VERSION_PYSCRIPT:
                return False, "Python scripts need Siril 1.4+"
            if tool.models:
                models = self.models_dir(tool.models)
                if not models:
                    return False, ("Cosmic Clarity AI4 models not found: download them on the Models tab of "
                                   "CosmicClarity_Native (Siril's Scripts menu), or set the Cosmic Clarity "
                                   "models folder in Settings (SetiAstroSuite Pro's models folder works too)")
                return True, f"{path}\nModels: {models}"
            return True, path
        return True, msg

    def run(self, tool: Tool, params: dict, inp: np.ndarray, header, ctx: RunContext, info: dict) -> RunResult:
        p = tool.coerce(params)
        ok, msg = self.status(tool)
        if not ok:
            raise ToolError(msg)
        t0 = time.perf_counter()
        fwhm = float(info.get("fwhm") or 0.0) or 3.0
        if tool.family == "builtin":
            if tool.key == "builtin_rl":
                out = labref.richardson_lucy(inp, p["fwhm"] or fwhm, p["iterations"], ctx)
            else:
                out = labref.starlet_denoise(inp, p["threshold"], p["scales"], p["amount"], ctx)
            return RunResult(out, version="AstroLab", runtime_s=time.perf_counter() - t0)
        if tool.family == "rcastro":
            return self.rcastro().run(tool.key, _rc_args(tool.key, p), inp, ctx, p.get("device", "auto"), header)
        siril = self.siril()
        if tool.family == "siril":
            return siril.run_lab(inp, header, _siril_commands(tool.key, p, fwhm), ctx, what=tool.label,
                                 must_change=tool.step == "stars", starless=tool.step == "stars")
        from .adapters.siril import MIN_VERSION_PYSCRIPT, _quote
        args = _script_args(tool.key, p, fwhm)
        path = self.script_for(tool)
        head = ["pyscript", _quote(path)]
        if tool.launcher:
            from .sirilscripts import path as launcher_path
            head = ["pyscript", _quote(launcher_path(tool.launcher)), _quote(path)]
            if tool.models:
                head.append(_quote(f"--models-dir={self.models_dir(tool.models)}"))
        cmd = " ".join(head + args)
        commands = [cmd]
        if tool.key == "syqon_starless":
            commands.append("load starless_in")

        def run_commands(commands):
            try:
                result = siril.run_lab(inp, header, commands, ctx, need=MIN_VERSION_PYSCRIPT, what=tool.label,
                                       must_change=True, starless=tool.step == "stars")
            except ToolError as err:
                log = getattr(err, "log", "")
                problem = _memory_error(f"{err}\n{log}") if tool.key == "syqon_starless" else ""
                if not problem:
                    raise
                failure = ImageMismatchError(f"SyQon Starless ran out of memory: {problem}")
                failure.log = log
                raise failure from err
            problem = _memory_error(result.log) if tool.key == "syqon_starless" else ""
            if problem:
                err = ImageMismatchError(f"SyQon Starless ran out of memory: {problem}")
                err.log = result.log
                raise err
            if tool.key == "syqon_starless" and np.max(result.output) <= 0:
                err = ImageMismatchError("SyQon Starless produced an all-black (non-positive) image")
                err.log = result.log
                raise err
            return result

        try:
            res = run_commands(commands)
        except ImageMismatchError as err:
            if tool.key not in ("prism", "syqon_starless") or p["device"] != "gpu":
                raise
            if ctx.cancel.is_set():
                raise Cancelled() from err
            gpu_log = getattr(err, "log", "")
            err.__traceback__ = None
            warning = ("Prism GPU output did not match the input; retried on CPU" if tool.key == "prism"
                       else f"{err}; retried on CPU")
            ctx.say(warning)
            cpu_args = _script_args(tool.key, {**p, "device": "cpu"}, fwhm)
            cpu_commands = [" ".join(head + cpu_args)]
            if tool.key == "syqon_starless":
                cpu_commands.append("load starless_in")
            try:
                res = run_commands(cpu_commands)
            except ToolError as cpu_err:
                failure = ToolError(f"{warning}; CPU retry failed: {cpu_err}")
                failure.log = "\n".join(filter(None, (gpu_log, warning, getattr(cpu_err, "log", ""))))
                raise failure from cpu_err
            res.log = "\n".join(filter(None, (gpu_log, warning, res.log)))
            res.warnings.append(warning)
            res.runtime_s = time.perf_counter() - t0
        name = " ".join(x for x in (os.path.basename(path), script_version(res.log)) if x)
        res.version = ", ".join(x for x in (res.version, name, script_backend(res.log)) if x)
        return res


def script_version(log: str) -> str:
    """The script version an AstroLab launcher prints (``Cosmic Clarity script 1.6.0: ...``)."""
    m = re.search(r"(?:Cosmic Clarity script|VeraLux Silentium) ([\w.]+):", log or "")
    return m.group(1) if m else ""


def script_backend(log: str) -> str:
    """The inference backend a script reports: ``CoreML (ALL)``, ``ONNX Runtime (CoreML, CPU)`` (GraXpert)
    or ``PyTorch MPS`` (sirilpy's TorchHelper, as used by Cosmic Clarity)."""
    m = None
    for m in re.finditer(r"Using (\w+) CoreML compute units: (?:ComputeUnit\.)?(\w+)", log or ""):
        pass
    if m is not None:
        return f"CoreML ({m.group(2)})"
    for m in re.finditer(r"Using inference providers: \[([^\]]*)\]", log or ""):
        pass
    if m is not None:
        names = [x.strip(" '\"").replace("ExecutionProvider", "") for x in m.group(1).split(",") if x.strip()]
        return f"ONNX Runtime ({', '.join(names)})"
    for m in re.finditer(r"^(?:log: )?Using (CPU|CUDA|MPS|XPU|DirectML)\b", log or "", re.M):
        pass
    if m is not None:
        return f"PyTorch {m.group(1)}"
    return ""


def _psf_command(p: dict, fwhm: float) -> str:
    if p["psf"] == "stars":
        return "makepsf stars"
    if p["psf"] == "blind":
        return "makepsf blind"
    return f"makepsf manual -gaussian -fwhm={p['fwhm'] or fwhm:.2f}"


def _siril_commands(key: str, p: dict, fwhm: float) -> list[str]:
    alpha = [f"-alpha={p['alpha']:g}"] if p.get("alpha") else []
    if key == "siril_rl":
        reg = {"tv": ["-tv"], "fh": ["-fh"]}.get(p["reg"], [])
        method = ["-mul"] if p["method"] == "multiplicative" else [f"-gdstep={p['gdstep']:g}"]
        return [_psf_command(p, fwhm), " ".join(["rl", f"-iters={p['iterations']}", *method, *reg, *alpha])]
    if key == "siril_wiener":
        return [_psf_command(p, fwhm), " ".join(["wiener", *alpha])]
    if key == "siril_sb":
        return [_psf_command(p, fwhm), " ".join(["sb", f"-iters={p['iterations']}", *alpha])]
    if key == "siril_denoise":
        args = ["denoise", f"-mod={p['mod']:g}"]
        if not p["cosmetic"]:
            args.append("-nocosmetic")
        if p["method"] == "vst":
            args.append("-vst")
        elif p["method"] == "da3d":
            args.append("-da3d")
        elif p["method"] == "sos":
            args.append(f"-sos={p['sos']}")
        if p["indep"]:
            args.append("-indep")
        return [" ".join(args)]
    if key == "starnet":
        args = ["starnet", "-stretch", "-nostarmask", f"-stride={p['stride']}"]
        if p["upscale"]:
            args.append("-upscale")
        return [" ".join(args)]
    raise ToolError(f"unknown Siril tool {key}")


def _rc_args(key: str, p: dict) -> list[str]:
    if key == "sxt":
        return []
    if key == "bxt":
        if p["correct_only"]:
            return ["--correct-only"]       # the CLI rejects any sharpening, halo or PSF option with it
        args = ["--ss", f"{p['ss']:g}", "--ash", f"{p['ash']:g}", "--sn", f"{p['sn']:g}"]
        if p["nsd"] > 0:
            args += ["--no-ansp", "--nsd", f"{p['nsd']:g}"]
        return args
    strength = (["--di", f"{p['dn']:g}", "--dc", f"{p['dc']:g}"] if p["split"] else ["--dn", f"{p['dn']:g}"])
    return strength + ["--fs", f"{p['fs']:g}", "--it", str(p["it"])]


def _script_args(key: str, p: dict, fwhm: float) -> list[str]:
    from .adapters.siril import _quote
    cpu = p.get("device") == "cpu"
    if key == "syqon_starless":
        args = ["--tile-size", str(p["tile_size"]), "--overlap", str(p["overlap"])]
        if p["model"] == "axiom3":
            args.append("--axiom3")
        return args + (["--no_gpu"] if cpu else [])
    if key == "cc_sharpen":
        args = ["--mode", "sharpen", _quote(f"--sharpening-mode={CC_SHARPEN_MODES[p['target']]}"),
                f"--stellar-amount={p['stellar']:g}", f"--nonstellar-amount={p['nonstellar']:g}"]
        if not p["auto_psf"]:
            args += ["--no-auto-psf", f"--nonstellar-psf={p['psf']:g}"]
        if p["channels"]:
            args.append("--sharpen-channels")
        return args + (["--cpu"] if cpu else [])
    if key == "cc_denoise":
        args = ["--mode", "denoise", f"--denoise-mode={p['mode']}", f"--denoise-strength={p['strength']:g}",
                f"--denoise-color={p['color']:g}"]
        args += {"lite": ["--lite"], "walking": ["--walking"]}.get(p["model"], [])
        return args + (["--cpu"] if cpu else [])
    if key == "silentium":
        args = [f"--intensity={p['intensity']}", f"--detail={p['detail']}", f"--shadow={p['shadow']}"]
        args.append(f"--chroma={p['chroma_strength']}" if p["chroma"] else "--no-chroma")
        if not p["adaptive"]:
            args.append("--no-adaptive")
        if not p["stars"]:
            args.append("--no-stars")
        return args
    if key == "graxpert_deconv":
        mode = "-deconv_stellar" if p["mode"] == "stellar" else "-deconv_obj"
        args = [mode, f"-strength={p['strength']:g}", f"-psfsize={p['psfsize'] or fwhm:.2f}"]
    elif key == "graxpert_denoise":
        args = ["-denoise", f"-strength={p['strength']:g}"]
    else:
        args = ["--model", p["model"], f"--modulation={p['modulation']:g}"]
        return args + (["--no-gpu"] if cpu else [])
    return args + (["-nogpu"] if cpu else [])


# --------------------------------------------------------------------------------- preview
@dataclass(frozen=True)
class Preview:
    mode: str = "roi"               # roi | downscale | full
    size: int = 1024                # ROI side (px)
    cx: float = 0.5                 # ROI centre, fraction of the width / height
    cy: float = 0.5
    target_mp: float = 1.5          # downscaled preview size (megapixels)

    MODES = ("roi", "downscale", "full")
    SIZES = (512, 768, 1024, 1536, 2048)

    def box(self, shape) -> tuple[int, int, int, int]:
        """(x0, y0, x1, y1) of the ROI in an image of ``shape`` (C, H, W)."""
        H, W = shape[-2:]
        s = int(self.size)
        w, h = min(s, W), min(s, H)
        x0 = int(round(self.cx * W - w / 2))
        y0 = int(round(self.cy * H - h / 2))
        x0 = min(max(0, x0), W - w)
        y0 = min(max(0, y0), H - h)
        return x0, y0, x0 + w, y0 + h

    def factor(self, shape) -> int:
        if self.mode != "downscale":
            return 1
        H, W = shape[-2:]
        return max(1, int(math.ceil(math.sqrt(H * W / (self.target_mp * 1e6)))))

    def key(self, shape) -> tuple:
        if self.mode == "roi":
            return ("roi",) + self.box(shape)
        if self.mode == "downscale":
            return ("down", self.factor(shape))
        return ("full",)

    def extract(self, data: np.ndarray) -> tuple[np.ndarray, int]:
        if self.mode == "roi":
            x0, y0, x1, y1 = self.box(data.shape)
            return np.ascontiguousarray(data[:, y0:y1, x0:x1], np.float32), 1
        if self.mode == "downscale":
            from .masks import downsample
            f = self.factor(data.shape)
            return np.ascontiguousarray(downsample(data, f), np.float32), f
        return data, 1

    def describe(self, shape) -> str:
        if self.mode == "roi":
            x0, y0, x1, y1 = self.box(shape)
            return f"region {x1 - x0}x{y1 - y0} at ({x0}, {y0})"
        if self.mode == "downscale":
            f = self.factor(shape)
            return f"whole image at 1/{f}" if f > 1 else "whole image"
        return "whole image, full resolution"

    def to_dict(self) -> dict:
        return {"mode": self.mode, "size": self.size, "cx": self.cx, "cy": self.cy, "target_mp": self.target_mp}

    @classmethod
    def from_dict(cls, d) -> "Preview":
        if not isinstance(d, dict):
            return cls()
        p = cls()
        mode = d.get("mode") if d.get("mode") in cls.MODES else p.mode
        try:
            size = int(d.get("size", p.size))
            cx = min(1.0, max(0.0, float(d.get("cx", p.cx))))
            cy = min(1.0, max(0.0, float(d.get("cy", p.cy))))
            mp = min(20.0, max(0.25, float(d.get("target_mp", p.target_mp))))
        except (TypeError, ValueError):
            return cls(mode=mode)
        return cls(mode, size if size in cls.SIZES else p.size, cx, cy, mp)


# ----------------------------------------------------------------------------------- cache
def _freeze(params: dict) -> tuple:
    return tuple(sorted(params.items()))


@dataclass
class CachedResult:
    output: np.ndarray
    metrics: dict
    runtime: float
    log: str
    warnings: list
    script: str = ""
    engine: str = ""                # program version and, for scripts, the inference backend


class ResultCache:
    """LRU of preview results, bounded by bytes."""

    def __init__(self, max_bytes: int = 1_500_000_000):
        self.max_bytes = max_bytes
        self._d: OrderedDict = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            r = self._d.get(key)
            if r is not None:
                self._d.move_to_end(key)
            return r

    def put(self, key, r: CachedResult):
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= old.output.nbytes
            self._d[key] = r
            self._bytes += r.output.nbytes
            while self._bytes > self.max_bytes and len(self._d) > 1:
                _, x = self._d.popitem(last=False)
                self._bytes -= x.output.nbytes

    def discard(self, key):
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= old.output.nbytes

    def clear(self):
        with self._lock:
            self._d.clear()
            self._bytes = 0

    def __len__(self):
        return len(self._d)

    @property
    def nbytes(self) -> int:
        return self._bytes


# ----------------------------------------------------------------------------------- queue
class Job:
    _ids = itertools.count(1)

    def __init__(self, lane: str, fn, label: str = ""):
        self.id = next(Job._ids)
        self.lane = lane
        self.fn = fn
        self.label = label
        self.cancel = threading.Event()
        self.state = "queued"           # queued | running | finished | cancelled
        self.done = threading.Event()


class RunQueue:
    """FIFO with a concurrency limit per lane; every job runs on its own daemon thread."""

    def __init__(self, limits: dict | None = None):
        self.limits = dict(DEFAULT_LIMITS, **(limits or {}))
        self._pending: list[Job] = []
        self._running: dict[str, int] = {lane: 0 for lane in LANES}
        self._lock = threading.Lock()
        self.listeners: list = []

    def set_limit(self, lane: str, n: int):
        with self._lock:
            self.limits[lane] = max(1, int(n))
        self._dispatch()

    def submit(self, lane: str, fn, label: str = "") -> Job:
        return self.put(Job(lane, fn, label))

    def put(self, job: Job) -> Job:
        with self._lock:
            self._pending.append(job)
        self._dispatch()
        return job

    def cancel(self, job: Job):
        job.cancel.set()
        with self._lock:
            if job in self._pending:
                self._pending.remove(job)
                job.state = "cancelled"
                job.done.set()

    def stats(self) -> dict:
        with self._lock:
            return {lane: (self._running[lane], sum(j.lane == lane for j in self._pending), self.limits[lane])
                    for lane in LANES}

    def _dispatch(self):
        start = []
        with self._lock:
            for job in list(self._pending):
                if self._running[job.lane] < self.limits.get(job.lane, 1):
                    self._pending.remove(job)
                    self._running[job.lane] += 1
                    job.state = "running"
                    start.append(job)
        for job in start:
            threading.Thread(target=self._run, args=(job,), daemon=True, name=f"lab-{job.lane}-{job.id}").start()
        for fn in list(self.listeners):
            fn()

    def _run(self, job: Job):
        try:
            job.fn(job)
        finally:
            with self._lock:
                self._running[job.lane] -= 1
                job.state = "cancelled" if job.cancel.is_set() else "finished"
            job.done.set()
            self._dispatch()

    def wait_idle(self, timeout: float = 60.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._lock:
                if not self._pending and not any(self._running.values()):
                    return True
            time.sleep(0.02)
        return False


# ------------------------------------------------------------------------------------- lab
@dataclass
class LabCandidate:
    uid: int
    tool: str
    params: dict
    compare: bool = True
    status: str = "pending"         # pending | queued | running | done | failed | cancelled | unavailable
    output: np.ndarray | None = None
    metrics: dict = field(default_factory=dict)
    runtime: float = 0.0
    log: str = ""
    warnings: list = field(default_factory=list)
    error: str = ""
    script: str = ""
    engine: str = ""
    started: float = 0.0
    job: Job | None = None
    cached: bool = False

    @property
    def label(self) -> str:
        return label_for(TOOLS[self.tool], self.params)

    @property
    def ok(self) -> bool:
        return self.status == "done" and self.output is not None

    @property
    def busy(self) -> bool:
        return self.status in ("queued", "running")


class Lab:
    """Candidates for one step, run on a preview of the step's input."""

    def __init__(self, step: str, env: ToolEnv, queue: RunQueue, cache: ResultCache | None = None):
        if step not in STEPS:
            raise ValueError(step)
        self.step = step
        self.env = env
        self.queue = queue
        self.cache = cache or ResultCache()
        self.candidates: list[LabCandidate] = []
        self.preview = Preview()
        self.data: np.ndarray | None = None
        self.header = None
        self.token = 0
        self._uids = itertools.count(1)
        self._refs: dict = {}
        self._previews: dict = {}
        self._lock = threading.Lock()
        self._ref_locks: dict = {}
        self.listeners: list = []      # fn(event, uid or None), called from any thread
        self.input_note = ""

    # ------------------------------------------------------------------ state
    def _emit(self, event: str, uid=None):
        for fn in list(self.listeners):
            fn(event, uid)

    def set_input(self, data: np.ndarray | None, header=None):
        """New step input: cancel everything, drop cached results and re-run nothing."""
        self.cancel_all()
        with self._lock:
            self.token += 1
            self.data = data
            self.header = header
            self._refs.clear()
            self._previews.clear()
            self._ref_locks.clear()
        self.cache.clear()
        for c in self.candidates:
            self._reset(c)
        self._emit("input")

    def set_preview(self, preview: Preview):
        if preview == self.preview:
            return
        old_key = self.preview.key(self.data.shape) if self.data is not None else None
        self.preview = preview
        if self.data is not None and preview.key(self.data.shape) == old_key:
            self._emit("preview")
            return
        for c in self.candidates:
            if c.busy:
                self.cancel(c)
            self._reset(c)
            self._from_cache(c)
        self._emit("preview")

    def _reset(self, c: LabCandidate):
        c.output, c.metrics, c.runtime, c.log, c.warnings, c.error, c.script = None, {}, 0.0, "", [], "", ""
        c.engine = ""
        c.status, c.job, c.cached = "pending", None, False

    def add(self, tool: str, params: dict | None = None, compare: bool = True) -> LabCandidate:
        t = TOOLS[tool]
        if t.step != self.step:
            raise ValueError(f"{tool} is not a {self.step} tool")
        c = LabCandidate(next(self._uids), tool, t.coerce(params), compare)
        self.candidates.append(c)
        self._from_cache(c)
        self._emit("candidates")
        return c

    def add_defaults(self):
        for tool, params in DEFAULTS[self.step]:
            self.add(tool, params)

    def get(self, uid) -> LabCandidate | None:
        return next((c for c in self.candidates if c.uid == uid), None)

    def remove(self, c: LabCandidate):
        if c.busy:
            self.cancel(c)
        if c in self.candidates:
            self.candidates.remove(c)
        self._emit("candidates")

    def duplicate(self, c: LabCandidate) -> LabCandidate:
        return self.add(c.tool, dict(c.params), c.compare)

    def set_params(self, c: LabCandidate, params: dict):
        new = TOOLS[c.tool].coerce(dict(c.params, **params))
        if new == c.params:
            return
        if c.busy:
            self.cancel(c)
        c.params = new
        self._reset(c)
        self._from_cache(c)
        self._emit("candidate", c.uid)

    def status(self, c: LabCandidate) -> tuple[bool, str]:
        return self.env.status(TOOLS[c.tool])

    # ------------------------------------------------------------------ preview + analysis
    def preview_input(self) -> tuple[np.ndarray, int] | None:
        if self.data is None:
            return None
        key = self.preview.key(self.data.shape)
        with self._lock:
            hit = self._previews.get(key)
        if hit is None:
            hit = self.preview.extract(self.data)
            with self._lock:
                self._previews[key] = hit
        return hit

    def reference(self, token=None, key=None, arr=None) -> metrics.Reference | None:
        """Input analysis for the current preview (computed once, thread-safe)."""
        if self.data is None:
            return None
        token = self.token if token is None else token
        key = self.preview.key(self.data.shape) if key is None else key
        with self._lock:
            ref = self._refs.get((token, key))
            if ref is not None:
                return ref
            lock = self._ref_locks.setdefault((token, key), threading.Lock())
        with lock:
            with self._lock:
                ref = self._refs.get((token, key))
            if ref is None:
                if arr is None:
                    arr = self.preview_input()[0]
                ref = metrics.analyse_input(arr)
                with self._lock:
                    if token == self.token:
                        self._refs[(token, key)] = ref
        return ref

    def psf_fwhm(self, token=None) -> float | None:
        """Star FWHM (px) at full resolution for tools that take a PSF size.

        Measured on the preview when it is a region, otherwise on the default central region: a
        downscaled preview undersamples the stars (on M45 0.85 px at 1/5, i.e. 4.2 px when scaled
        back instead of 1.9 px), and the whole-image analysis keeps the brightest stars, whose
        fitted profiles are broader (3.4 px)."""
        if self.data is None:
            return None
        pv = self.preview if self.preview.mode == "roi" else Preview()
        key = pv.key(self.data.shape)
        token = self.token if token is None else token
        with self._lock:
            ref = self._refs.get((token, key))
        if ref is None:
            ref = self.reference(token, key, pv.extract(self.data)[0])
        return ref.fwhm if ref is not None else None

    def _cache_key(self, c: LabCandidate, pkey) -> tuple:
        return (self.token, pkey, c.tool, _freeze(c.params))

    def _from_cache(self, c: LabCandidate) -> bool:
        if self.data is None:
            return False
        r = self.cache.get(self._cache_key(c, self.preview.key(self.data.shape)))
        if r is None:
            return False
        c.output, c.metrics, c.runtime, c.log, c.warnings, c.script = (r.output, r.metrics, r.runtime, r.log,
                                                                        list(r.warnings), r.script)
        c.engine = r.engine
        c.status, c.error, c.cached = "done", "", True
        return True

    # ------------------------------------------------------------------ running
    def run(self, c: LabCandidate, *, force: bool = False) -> bool:
        if self.data is None or c.busy:
            return False
        ok, msg = self.status(c)
        if not ok:
            c.status, c.error = "unavailable", msg
            self._emit("candidate", c.uid)
            return False
        if force:
            self.cache.discard(self._cache_key(c, self.preview.key(self.data.shape)))
        elif self._from_cache(c):
            self._emit("candidate", c.uid)
            return True
        tool = TOOLS[c.tool]
        params = dict(c.params)
        token = self.token
        pkey = self.preview.key(self.data.shape)
        factor = self.preview.factor(self.data.shape)
        c.status, c.error, c.output, c.metrics, c.cached = "queued", "", None, {}, False
        c.started = 0.0

        def work(job: Job):
            self._work(c, job, tool, params, token, pkey, factor)
        c.job = Job(lane_for(tool, params), work, c.label)
        self._emit("candidate", c.uid)
        self.queue.put(c.job)
        return True

    def run_all(self, only_compared: bool = False) -> int:
        n = 0
        for c in self.candidates:
            if only_compared and not c.compare:
                continue
            if c.status in ("pending", "failed", "cancelled", "unavailable") and self.status(c)[0]:
                n += bool(self.run(c))
        return n

    def cancel(self, c: LabCandidate):
        job = c.job
        if job is None:
            return
        self.queue.cancel(job)
        if job.state == "cancelled" or c.status == "queued":
            c.status, c.job = "cancelled", None
        self._emit("candidate", c.uid)

    def cancel_all(self):
        for c in self.candidates:
            if c.busy:
                self.cancel(c)

    def _work(self, c: LabCandidate, job: Job, tool: Tool, params: dict, token, pkey, factor):
        if job.cancel.is_set():
            return
        if c.job is job:
            c.status, c.started = "running", time.time()
            self._emit("candidate", c.uid)
        ctx = RunContext(cancel=job.cancel)
        log = ""
        try:
            prev = self.preview_input() if token == self.token else None
            if prev is None or self.preview.key(self.data.shape) != pkey:
                raise Cancelled()
            arr = prev[0]
            ref = self.reference(token, pkey, arr)
            if job.cancel.is_set():         # the input analysis takes ~10 s on a 26 MP whole-image preview
                raise Cancelled()
            fwhm = self.psf_fwhm(token) if pkey[0] == "full" else (ref.fwhm if ref is not None else None)
            info = {"fwhm": fwhm}
            res = self.env.run(tool, params, arr, None, ctx, info)
            log = res.log
            out = _normalise(arr, res)
            if ctx.cancel.is_set():
                raise Cancelled()
            m = metrics.evaluate(self.step, ref, arr, out)
            warnings = list(res.warnings)
            if factor > 1 and tool.native_scale:
                warnings.append(f"preview downscaled 1/{factor}: this tool depends on the pixel scale, judge it "
                                "on a full-resolution region")
            elif factor > 1 and self.step == "denoise":
                warnings.append(f"preview downscaled 1/{factor}: downscaling already averages most of the noise, "
                                "so noise reduction and star preservation are not representative; judge them on "
                                "a full-resolution region")
            r = CachedResult(out, m, res.runtime_s, res.log, warnings, res.script, res.version)
            if token == self.token:
                self.cache.put((token, pkey, tool.key, _freeze(params)), r)
            if c.job is job:
                c.output, c.metrics, c.runtime, c.log, c.warnings, c.script = (out, m, res.runtime_s, res.log,
                                                                                warnings, res.script)
                c.engine = res.version
                c.status, c.error, c.job = "done", "", None
        except Cancelled:
            if c.job is job:
                c.status, c.job = "cancelled", None
        except Exception as e:  # noqa: BLE001
            if c.job is job:
                if job.cancel.is_set():
                    c.status = "cancelled"
                else:
                    c.status, c.error = "failed", str(e) or type(e).__name__
                    c.log = getattr(e, "log", "") or log or "\n".join(ctx.log)
                c.job = None
        self._emit("candidate", c.uid)

    def apply(self, c: LabCandidate, ctx: RunContext, *, force: bool = False) -> tuple[np.ndarray, RunResult]:
        """Run ``c`` on the full input (synchronously; call from a worker).  Returns the output and
        the tool's result; a full-image preview result is reused."""
        if self.data is None:
            raise ToolError("no input")
        tool = TOOLS[c.tool]
        data = self.data
        keys = [("full",)]
        pv = self.preview
        if ((pv.mode == "downscale" and pv.factor(data.shape) == 1)
                or (pv.mode == "roi" and pv.box(data.shape) == (0, 0) + data.shape[:0:-1])):
            keys.append(self.preview.key(data.shape))          # the preview already covers the whole image
        cache_keys = [self._cache_key(c, k) for k in keys]
        if force:
            for key in cache_keys:
                self.cache.discard(key)
        hit = None if force else next((h for h in map(self.cache.get, cache_keys) if h is not None), None)
        if hit is not None and hit.output.shape == data.shape:
            return hit.output, RunResult(hit.output, runtime_s=hit.runtime, warnings=list(hit.warnings),
                                         log=hit.log, script=hit.script, version=hit.engine)
        res = self.env.run(tool, c.params, data, self.header, ctx, {"fwhm": self.psf_fwhm()})
        return _normalise(data, res), res

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict:
        return {"preview": self.preview.to_dict(),
                "candidates": [{"tool": c.tool, "params": dict(c.params), "compare": c.compare}
                               for c in self.candidates]}

    def load_state(self, d) -> bool:
        """Restore candidates and preview from :meth:`state` output (invalid entries are skipped)."""
        if not isinstance(d, dict):
            return False
        cands = d.get("candidates")
        if not isinstance(cands, list):
            return False
        self.cancel_all()
        self.candidates.clear()
        self.preview = Preview.from_dict(d.get("preview"))
        for e in cands:
            if isinstance(e, dict) and TOOLS.get(e.get("tool")) and TOOLS[e["tool"]].step == self.step:
                params = e.get("params") if isinstance(e.get("params"), dict) else {}
                self.add(e["tool"], params, bool(e.get("compare", True)))
        self._emit("candidates")
        return True


def _normalise(inp: np.ndarray, res: RunResult) -> np.ndarray:
    out = np.asarray(res.output, np.float32)
    if out.ndim == 2:
        out = out[None]
    if out.shape[0] == 1 and inp.shape[0] == 3:
        out = np.repeat(out, 3, axis=0)
    if out.shape != inp.shape:
        out, note, _ = match_orientation(inp, out)
        if note:
            res.warnings.append(note)
    if not np.isfinite(out).all():
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
        res.warnings.append("non-finite output values replaced")
    return np.ascontiguousarray(out)


def stage_meta(lab: Lab, c: LabCandidate, res: RunResult) -> dict:
    return {"tool": c.tool, "params": dict(c.params), "label": c.label, "preview": lab.preview.to_dict(),
            "preview_metrics": dict(c.metrics), "warnings": list(res.warnings), "script": res.script,
            "engine": res.version}


__all__ = ["Param", "Tool", "TOOLS", "DEFAULTS", "ToolEnv", "Preview", "ResultCache", "RunQueue", "Job",
           "LabCandidate", "Lab", "label_for", "lane_for", "tools_for", "stage_meta"]
