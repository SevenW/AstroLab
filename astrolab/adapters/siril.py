# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Siril through ``siril-cli``: background extraction and colour calibration.

Siril has two background-extraction methods, both run by the ``subsky`` command (Siril docs):

* sample-based: samples placed on a grid / randomly, interpolated by RBF or a polynomial
  (``subsky -rbf ...`` or ``subsky <degree> ...``);
* automatic, sample-free: iterative robust fit with structure protection (``subsky -auto ...``,
  Siril 1.5).  The whole image is fitted, so the black stacking border must be cropped first.

The deconvolution and noise labs run ``makepsf`` + ``rl`` / ``sb`` / ``wiener``, ``denoise`` and
Python scripts from the official siril-scripts repository (``pyscript``, Siril 1.4+) in 32-bit
float (``set32bits``); Cosmic Clarity and VeraLux Silentium go through AstroLab's small launchers in
:mod:`astrolab.sirilscripts`, which also run in Siril's Python.

Colour calibration runs ``platesolve`` (when the image has no WCS solution) and ``spcc``
(spectrophotometric colour calibration against Gaia spectra, Siril 1.4+).

Each job runs in its own temporary folder with an explicit argument list (no shell), so file names
with spaces cannot break it and nothing is written next to the user's files.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
from dataclasses import dataclass, asdict

import numpy as np

from .. import fileio
from ..model import SUBTRACT
from .base import (Cancelled, RunContext, RunResult, TempDir, ToolError, find_executable,
                   match_orientation, run_process)

MIN_VERSION_SAMPLE = (1, 2, 0)
MIN_VERSION_AUTO = (1, 5, 0)
MIN_VERSION_SPCC = (1, 4, 0)
SPCC_LISTS = ("monosensor", "redfilter", "greenfilter", "bluefilter", "oscsensor", "oscfilter", "osclpf",
              "whiteref")
PLATESOLVE_MODES = ("auto", "always", "never")
MIN_VERSION_LAB = (1, 2, 0)
MIN_VERSION_PYSCRIPT = (1, 4, 0)


@dataclass
class SirilSample:
    interp: str = "rbf"             # rbf | poly
    degree: int = 2                 # polynomial degree 1-4
    samples: int = 20
    tolerance: float = 1.0
    smooth: float = 0.5             # RBF smoothing 0-1
    random: bool = False
    gradient: bool = False
    border: str = ""                # e.g. "50" or "5%"
    dither: bool = False
    mode: str = SUBTRACT

    method = "samples"

    def args(self, version: tuple[int, int, int] | None = None) -> list[str]:
        if version is not None and version < MIN_VERSION_AUTO:
            if self.mode != SUBTRACT or self.random or self.gradient or self.border:
                raise ToolError("Siril sample-based division, random, gradient and border options require 1.5.0+")
        a = ["-rbf"] if self.interp == "rbf" else [str(int(self.degree))]
        a += [f"-samples={int(self.samples)}", f"-tolerance={self.tolerance:g}"]
        if self.interp == "rbf":
            a.append(f"-smooth={self.smooth:g}")
        for flag, on in (("-random", self.random), ("-gradient", self.gradient), ("-dither", self.dither)):
            if on:
                a.append(flag)
        if self.border:
            a.append(f"-border={self.border}")
        if version is None or version >= MIN_VERSION_AUTO:
            a.append(f"-mode={'divide' if self.mode == 'divide' else 'subtract'}")
        return a

    def label(self) -> str:
        return (f"Siril samples RBF s={self.smooth:g}" if self.interp == "rbf"
                else f"Siril samples poly{int(self.degree)}")


@dataclass
class SirilAuto:
    scale: float = 5.0
    smoothness: float = 1.0
    protect: bool = True
    protect_threshold: float = 0.05
    protect_amount: float = 0.5
    simplified: bool = False
    degree: int = 1
    downsample: int = 4
    mode: str = SUBTRACT

    method = "auto"

    def args(self) -> list[str]:
        a = ["-auto", f"-scale={self.scale:g}", f"-smoothness={self.smoothness:g}"]
        if self.protect:
            a += [f"-protect_threshold={self.protect_threshold:g}", f"-protect_amount={self.protect_amount:g}"]
        else:
            a.append("-noprotect")
        if self.simplified:
            a += ["-simplified", f"-degree={int(self.degree)}"]
        a += [f"-downsample={int(self.downsample)}", f"-mode={'divide' if self.mode == 'divide' else 'subtract'}"]
        return a

    def label(self) -> str:
        return "Siril automatic" + (" (simplified)" if self.simplified else "")


def spec_from_dict(d: dict):
    d = dict(d)
    kind = d.pop("method", "samples")
    return SirilAuto(**d) if kind == "auto" else SirilSample(**d)


def spec_to_dict(spec) -> dict:
    return {"method": spec.method, **asdict(spec)}


@dataclass
class SpccSpec:
    """Plate solve (when needed) and spectrophotometric colour calibration (``spcc``, Siril 1.4+).

    Empty names leave the choice to Siril's own SPCC preferences.
    """
    platesolve: str = "auto"        # auto (only without a WCS solution) | always | never
    center: str = ""                # optional "ra,dec" for the plate solve
    focal: float = 0.0              # mm; 0 = from the image header / Siril settings
    pixelsize: float = 0.0          # micron; 0 = from the image header / Siril settings
    sensor_type: str = "mono"       # mono | osc
    monosensor: str = ""
    rfilter: str = ""
    gfilter: str = ""
    bfilter: str = ""
    oscsensor: str = ""
    oscfilter: str = ""
    osclpf: str = ""
    whiteref: str = "Average Spiral Galaxy"
    catalog: str = ""               # "" (automatic) | gaia | localgaia
    limitmag: str = ""              # "" | "+1" | "-0.5" | "14"

    def validate(self) -> None:
        if self.platesolve not in PLATESOLVE_MODES:
            raise ToolError(f"plate solve mode must be one of {', '.join(PLATESOLVE_MODES)}")
        if self.sensor_type not in ("mono", "osc"):
            raise ToolError("sensor type must be mono or osc")
        if self.catalog not in ("", "gaia", "localgaia"):
            raise ToolError("SPCC catalogue must be automatic, gaia or localgaia")
        for name, value in asdict(self).items():
            if isinstance(value, str) and any(ch in value for ch in '"\r\n'):
                raise ToolError(f"{name} must not contain quotes or line breaks")
        for name in ("focal", "pixelsize"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value < 1e6:
                raise ToolError(f"{name} must be a non-negative number")
        if self.limitmag and not re.fullmatch(r"[+-]?\d+(\.\d+)?", self.limitmag):
            raise ToolError("limit magnitude must be a number, optionally with + or -")
        if self.center and not re.fullmatch(r"[^,\s]+,[^,\s]+", self.center.replace(" ", "")):
            raise ToolError("plate solve centre must be 'ra,dec'")

    def platesolve_args(self, force: bool) -> list[str]:
        a = []
        if force:
            a.append("-force")
        if self.center:
            a.append(self.center.replace(" ", ""))
        if self.focal:
            a.append(f"-focal={self.focal:g}")
        if self.pixelsize:
            a.append(f"-pixelsize={self.pixelsize:g}")
        return a

    def spcc_args(self) -> list[str]:
        pairs = [("limitmag", self.limitmag), ("catalog", self.catalog)]
        if self.sensor_type == "mono":
            pairs += [("monosensor", self.monosensor), ("rfilter", self.rfilter), ("gfilter", self.gfilter),
                      ("bfilter", self.bfilter)]
        else:
            pairs += [("oscsensor", self.oscsensor), ("oscfilter", self.oscfilter), ("osclpf", self.osclpf)]
        pairs.append(("whiteref", self.whiteref))
        return [_quote(f"-{k}={v}") for k, v in pairs if v]


def _quote(arg: str) -> str:
    """Siril script quoting: the whole argument is quoted when it contains a space."""
    return f'"{arg}"' if " " in arg else arg


def spcc_script(spec: SpccSpec, solved: bool) -> str:
    """Siril script that plate-solves ``in.fit`` when needed, runs SPCC and saves ``out``."""
    spec.validate()
    if spec.platesolve == "never" and not solved:
        raise ToolError("the image has no plate solution: choose 'if needed' or 'always' for the plate solve")
    lines = ["requires 1.4.0", "load in.fit"]
    if spec.platesolve == "always" or (spec.platesolve == "auto" and not solved):
        lines.append(" ".join(["platesolve"] + spec.platesolve_args(force=spec.platesolve == "always")))
    lines += [" ".join(["spcc"] + spec.spcc_args()), "save out"]
    return "\n".join(lines) + "\n"


def parse_spcc_summary(text: str) -> dict:
    """Key numbers from a plate solve + SPCC log (missing entries are left out)."""
    lines = [ln[5:].strip() for ln in text.splitlines() if ln.startswith("log: ")]
    out: dict = {}
    section = None
    for line in lines:
        if line.startswith("White balance factors"):
            section = "white_balance"
        elif line.startswith("Background reference"):
            section = "background"
        m = re.fullmatch(r"([KB])([012]):\s*([-+0-9.eE]+)", line)
        if m and section:
            out.setdefault(section, [None, None, None])[int(m.group(2))] = float(m.group(3))
            continue
        for key, pattern in (("resolution", r"Resolution:\s*([0-9.]+) arcsec/px"),
                             ("focal", r"Focal length:\s*([0-9.]+) mm"),
                             ("center", r"Image center: (.+)"),
                             ("rotation", r"Up is ([-+0-9.]+) deg"),
                             ("stars", r"Found a solution for color calibration using (\d+) stars"),
                             ("sensor", r"SPCC will use (.+)")):
            m = re.search(pattern, line)
            if m:
                out[key] = m.group(1).strip()
        if "solve succeeded" in line:
            out["solved"] = True
        if line.startswith("Spectrophotometric Color Calibration succeeded"):
            out["calibrated"] = True
    if "sensor" in out:
        sensor = out["sensor"].replace(" senor ", " sensor ")      # Siril 1.4 typo
        out["sensor"] = sensor + '"' if sensor.count('"') % 2 else sensor     # Siril drops the last quote
    return out


def log_lines(text: str) -> str:
    """Siril's ``log:`` lines only (drops progress chatter)."""
    return "\n".join(ln[5:] for ln in text.splitlines() if ln.startswith("log: "))


def parse_spcc_lists(text: str, kinds=SPCC_LISTS) -> dict[str, list[str]]:
    """Names printed by consecutive ``spcc_list <kind>`` commands (in ``kinds`` order)."""
    out: dict[str, list[str]] = {}
    current = None
    heading = False
    index = -1
    for raw in text.splitlines():
        if not raw.startswith("log: "):
            continue
        line = raw[5:].strip()
        if line.startswith("Running command: spcc_list"):
            index += 1
            current = kinds[index] if index < len(kinds) else None
            heading = True
            if current:
                out[current] = []
            continue
        if line.startswith(("Running command:", "Setting CWD", "Script execution", "Total execution")):
            current = None
            continue
        if current is None:
            continue
        if heading:
            heading = False
            continue
        if line:
            out[current].append(line)
    return out


def parse_version(text: str) -> tuple[int, int, int] | None:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(x) for x in m.groups()) if m else None


def locate() -> str | None:
    dirs = [r"C:\Program Files\Siril\bin", r"C:\Program Files\SiriL\bin", r"C:\Program Files (x86)\Siril\bin",
            "/Applications/Siril.app/Contents/MacOS", "/usr/bin", "/usr/local/bin"]
    return find_executable(("siril-cli",), "ASTROLAB_SIRIL", dirs)


def lab_script(commands: list[str], need: tuple = MIN_VERSION_LAB) -> str:
    """32-bit script: load ``in.fit``, run ``commands``, save ``out``."""
    return "\n".join([f"requires {'.'.join(map(str, need))}", "set32bits", "load in.fit", *commands,
                      "save out"]) + "\n"


def scripts_roots() -> list[str]:
    """Folders that may hold Siril's local copy of the siril-scripts repository, followed by the
    script folders listed in Siril's preferences."""
    from .. import settings
    roots = []
    for value in (os.environ.get("ASTROLAB_SIRIL_SCRIPTS"), settings.folder_path("siril_scripts")):
        if value:
            roots.append(value)
    home = os.path.expanduser("~")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        roots += [os.path.join(local, "siril-scripts"), os.path.join(local, "siril", "siril-scripts")]
    if os.environ.get("APPDATA"):
        roots.append(os.path.join(os.environ["APPDATA"], "siril-scripts"))
    roots += [os.path.join(home, "Library", "Application Support", "org.siril.Siril", "siril-scripts"),
              os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share"),
                           "siril-scripts"),
              os.path.join(home, ".var", "app", "org.siril.Siril", "data", "siril-scripts")]
    roots += config_script_paths()
    seen, out = set(), []
    for r in roots:
        k = os.path.normcase(os.path.abspath(r))
        if k not in seen and os.path.isdir(r):
            seen.add(k)
            out.append(r)
    return out


def config_dirs() -> list[str]:
    """Folders that may hold Siril's preferences (``config.ini``, ``config.<major>.<minor>.ini``)."""
    home = os.path.expanduser("~")
    dirs = [os.path.join(os.environ["LOCALAPPDATA"], "siril")] if os.environ.get("LOCALAPPDATA") else []
    return dirs + [os.path.join(home, "Library", "Application Support", "org.siril.Siril", "siril"),
                   os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config"), "siril"),
                   os.path.join(home, ".var", "app", "org.siril.Siril", "config", "siril")]


def _keyfile_list(value: str) -> list[str]:
    """A GLib key-file string list (``a;b;``, with ``\\;``, ``\\\\`` and ``\\s`` escapes)."""
    escapes = {"s": " ", "n": "\n", "t": "\t", "r": "\r"}
    items, cur, i = [], [], 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            cur.append(escapes.get(value[i + 1], value[i + 1]))
            i += 2
            continue
        if ch == ";":
            items.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    items.append("".join(cur))
    return [x.strip() for x in items if x.strip()]


def config_script_paths(dirs: list[str] | None = None) -> list[str]:
    """The script folders of Siril's preferences (``script_path``), most recently written config first."""
    files = []
    for d in (dirs if dirs is not None else config_dirs()):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        files += [os.path.join(d, n) for n in names if re.fullmatch(r"config(\.\d+\.\d+)?\.ini", n)]
    files.sort(key=lambda f: os.stat(f).st_mtime if os.path.exists(f) else 0.0, reverse=True)
    out = []
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("script_path="):
                        out += [p for p in _keyfile_list(line.split("=", 1)[1].rstrip("\r\n")) if p not in out]
        except OSError:
            continue
    return out


def data_dirs() -> list[str]:
    """Folders that may be Siril's user-data folder (sirilpy ``get_siril_userdatadir``)."""
    home = os.path.expanduser("~")
    dirs = [os.path.join(os.environ["LOCALAPPDATA"], "siril")] if os.environ.get("LOCALAPPDATA") else []
    return dirs + [os.path.join(home, "Library", "Application Support", "org.siril.Siril", "siril"),
                   os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share"), "siril"),
                   os.path.join(home, ".var", "app", "org.siril.Siril", "data", "siril")]


# AI4 networks of siril-scripts' CosmicClarity_Native.py that a mode cannot run without (.pth or .onnx)
CC_MODELS = {"sharpen": ("deep_sharp_stellar_AI4", "deep_nonstellar_sharp_conditional_psf_AI4"),
             "denoise": ("deep_denoise_mono_AI4",)}


def has_cc_models(folder: str, mode: str) -> bool:
    return all(any(os.path.isfile(os.path.join(folder, n + ext)) for ext in (".pth", ".onnx"))
               for n in CC_MODELS[mode])


def cc_models_candidates() -> list[str]:
    """Folders that may hold Cosmic Clarity's AI4 models, in order of preference: AstroLab's setting,
    the folder chosen on the Models tab of CosmicClarity_Native.py, that script's default folder in
    Siril's user data, then SetiAstroSuite Pro's models."""
    from .. import settings
    out = [settings.folder_path("cc_models") or ""]
    for d in config_dirs():
        try:
            with open(os.path.join(d, "CosmicClarity_Native", "settings.json"), encoding="utf-8") as fh:
                out.append(str(json.load(fh).get("models_dir_override") or ""))
        except (OSError, ValueError, AttributeError):
            pass
    out += [os.path.join(d, "cosmic_clarity") for d in data_dirs()]
    home = os.path.expanduser("~")
    bases = [os.path.join(os.environ[v], "SASpro") for v in ("LOCALAPPDATA", "APPDATA") if os.environ.get(v)]
    bases += [os.path.join(home, "Library", "Application Support", "SASpro"),
              os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share"), "SASpro")]
    for b in bases:
        out += sorted(glob.glob(os.path.join(glob.escape(b), "runtime", "*", "models")), reverse=True)
        out.append(os.path.join(b, "models"))
    return [d for d in out if d]


def cc_models_dir(mode: str, candidates: list[str] | None = None) -> str | None:
    """The first folder holding the Cosmic Clarity AI4 models of ``mode`` (sharpen | denoise)."""
    for d in (candidates if candidates is not None else cc_models_candidates()):
        if os.path.isdir(d) and has_cc_models(d, mode):
            return d
    return None


def find_script(name: str, roots: list[str] | None = None, max_depth: int = 4) -> str | None:
    """Path of a siril-scripts file by name (case-insensitive), searching ``roots`` breadth-first."""
    want = name.lower()
    for root in (roots if roots is not None else scripts_roots()):
        base = root.rstrip("\\/").count(os.sep)
        for d, dirs, files in os.walk(root):
            dirs[:] = sorted(x for x in dirs if not x.startswith("."))
            if d.count(os.sep) - base >= max_depth:
                dirs[:] = []
            for f in files:
                if f.lower() == want:
                    return os.path.join(d, f)
    return None


def script_problem(text: str) -> str:
    """The most informative error lines of a failed Python script run (empty if none)."""
    lines = [ln[5:] if ln.startswith("log: ") else ln for ln in text.splitlines()]
    keep = [ln.strip() for ln in lines if re.search(r"Traceback|Error|error:|ERROR|failed|not found|No module",
                                                    ln)]
    return "\n".join(keep[-6:])


def script_text(spec, version: tuple | None) -> str:
    modern = spec.method == "auto" or version is None or version >= MIN_VERSION_AUTO
    args = spec.args(version) if spec.method == "samples" else spec.args()
    lines = ["requires 1.5.0" if modern else "requires 1.2.0",
             "load in.fit", "subsky " + " ".join(args), "save out"]
    return "\n".join(lines) + "\n"


def run_native_auto(inp: np.ndarray, spec: SirilAuto, ctx: RunContext) -> RunResult:
    """Run the separately labelled Python adaptation without invoking Siril."""
    from ..siril_bge import extract_background

    t0 = time.perf_counter()
    output = np.empty_like(inp)
    background = np.empty_like(inp)
    for channel in range(inp.shape[0]):
        if ctx.cancel.is_set():
            raise Cancelled()
        result = extract_background(
            inp[channel], method="auto", correction=spec.mode, scale=spec.scale,
            smoothness=spec.smoothness, protect=spec.protect,
            protect_threshold=spec.protect_threshold, protect_amount=spec.protect_amount,
            simplified=spec.simplified, degree=spec.degree, downsample=spec.downsample)
        output[channel], background[channel] = result.output, result.background
    if ctx.cancel.is_set():
        raise Cancelled()
    return RunResult(output, background, "native", spec.mode, "Siril 1.5 Python adaptation",
                     time.perf_counter() - t0,
                     ["Python adaptation, not the Siril executable; numerical results may differ",
                      "automatic model fits the whole image: crop black stacking borders first"])


class SirilAdapter:
    name = "siril"

    def __init__(self, exe: str | None = None):
        self.exe = exe or locate()
        self._version: tuple | None = None

    def available(self) -> tuple[bool, str]:
        if not self.exe or not os.path.isfile(self.exe):
            return False, "siril-cli not found (set ASTROLAB_SIRIL or the path in Settings)"
        return True, self.exe

    def version(self, ctx: RunContext | None = None) -> tuple | None:
        if self._version is None and self.exe:
            ctx = ctx or RunContext()
            with TempDir() as d:
                _, text = run_process([self.exe, "--version"], d, ctx, timeout=60)
            self._version = parse_version(text)
        return self._version

    def check_spec(self, spec, ctx: RunContext) -> None:
        v = self.version(ctx)
        need = MIN_VERSION_AUTO if spec.method == "auto" else MIN_VERSION_SAMPLE
        if v is not None and v < need:
            raise ToolError(f"{spec.label()} needs Siril {'.'.join(map(str, need))}+, found "
                            f"{'.'.join(map(str, v))}")
        if spec.method == "samples":
            spec.args(v)

    def _run_script(self, inp: np.ndarray, header, script: str, ctx: RunContext, roworder: str = "TOP-DOWN"):
        """Write ``in.fit``, run ``script`` in a private folder and load ``out``: (data, header, log)."""
        with TempDir(ctx.workdir_root) as d:
            fileio.write_fits(os.path.join(d, "in.fit"), inp, header, roworder=roworder)
            with open(os.path.join(d, "script.ssf"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(script)
            code, text = run_process([self.exe, "-d", d, "-s", "script.ssf"], d, ctx)
            out_path = next((os.path.join(d, n) for n in ("out.fit", "out.fits", "out.fts")
                             if os.path.isfile(os.path.join(d, n))), None)
            if out_path is None or code != 0:
                tail = "\n".join(text.strip().splitlines()[-12:])
                err = ToolError(f"Siril failed (exit {code}):\n{tail}")
                err.log = text
                raise err
            img = fileio.load(out_path)
        return img.data, img.meta.get("header"), text

    def run(self, inp: np.ndarray, spec, ctx: RunContext, header=None) -> RunResult:
        ok, msg = self.available()
        if not ok:
            raise ToolError(msg)
        self.check_spec(spec, ctx)
        t0 = time.perf_counter()
        out, _, text = self._run_script(inp, header, script_text(spec, self._version), ctx)
        out, note, _ = match_orientation(inp, out)
        warnings = [note] if note else []
        if spec.method == "auto":
            warnings.append("automatic model fits the whole image: crop black stacking borders first")
        v = self._version
        return RunResult(out.astype(np.float32), None, "derived", spec.mode,
                         "Siril " + ".".join(map(str, v)) if v else "Siril",
                         time.perf_counter() - t0, warnings, text)

    def _require(self, need: tuple, what: str, ctx: RunContext | None = None) -> None:
        ok, msg = self.available()
        if not ok:
            raise ToolError(msg)
        v = self.version(ctx)
        if v is not None and v < need:
            raise ToolError(f"{what} needs Siril {'.'.join(map(str, need))}+, found {'.'.join(map(str, v))}")

    def run_spcc(self, inp: np.ndarray, header, spec: SpccSpec, ctx: RunContext) -> RunResult:
        """Plate solve (if needed) and SPCC.  ``RunResult.model`` is unused; the solved header is
        returned in ``RunResult.header``."""
        from ..workflow import has_wcs

        self._require(MIN_VERSION_SPCC, "SPCC", ctx)
        if inp.shape[0] != 3:
            raise ToolError("SPCC needs an RGB image")
        script = spcc_script(spec, has_wcs(header))
        t0 = time.perf_counter()
        # standard bottom-up rows: with TOP-DOWN input the plate solve flips the image and its WCS
        out, out_header, text = self._run_script(inp, header, script, ctx, roworder="BOTTOM-UP")
        out, note, _ = match_orientation(inp, out)
        warnings = [note] if note else []
        v = self._version
        return RunResult(out.astype(np.float32), None, "none", SUBTRACT,
                         "Siril " + ".".join(map(str, v)) if v else "Siril", time.perf_counter() - t0, warnings, text,
                         out_header, script)

    def run_lab(self, inp: np.ndarray, header, commands: list[str], ctx: RunContext,
                need: tuple = MIN_VERSION_LAB, what: str = "This tool", must_change: bool = False,
                starless: bool = False) -> RunResult:
        """Run lab commands on ``inp`` in 32-bit float.  With ``must_change``, an output identical
        to the input (a Python script that failed without stopping Siril) is an error.
        Starless runs use standard FITS row order rather than content-based orientation matching."""
        self._require(need, what, ctx)
        script = lab_script(commands, need)
        t0 = time.perf_counter()
        out, _, text = self._run_script(inp, header, script, ctx,
                                       roworder="BOTTOM-UP" if starless else "TOP-DOWN")
        if out.shape[0] == 1 and inp.shape[0] == 3:
            out = np.repeat(out, 3, axis=0)
        try:
            out, note, _ = match_orientation(inp, out, starless=starless)
        except ToolError as err:
            err.log = text
            raise
        out = out.astype(np.float32)
        if must_change and np.array_equal(out, inp.astype(np.float32)):
            err = ToolError(f"{what} left the image unchanged" + (f":\n{script_problem(text)}"
                                                                   if script_problem(text) else ""))
            err.log = text
            raise err
        v = self._version
        return RunResult(out, None, "none", SUBTRACT, "Siril " + ".".join(map(str, v)) if v else "Siril",
                         time.perf_counter() - t0, [note] if note else [], text, None, script)

    def spcc_lists(self, ctx: RunContext | None = None) -> dict[str, list[str]]:
        """Sensor, filter and white-reference names known to this Siril (``spcc_list``)."""
        ctx = ctx or RunContext()
        self._require(MIN_VERSION_SPCC, "SPCC", ctx)
        script = "requires 1.4.0\n" + "".join(f"spcc_list {k}\n" for k in SPCC_LISTS)
        with TempDir(ctx.workdir_root) as d:
            with open(os.path.join(d, "list.ssf"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(script)
            code, text = run_process([self.exe, "-d", d, "-s", "list.ssf"], d, ctx, timeout=120)
        if code != 0:
            raise ToolError(f"Siril spcc_list failed (exit {code})")
        return parse_spcc_lists(text)
