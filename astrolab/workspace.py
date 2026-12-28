# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Headless application core: one immutable input, masks, and the candidates compared on it."""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from dataclasses import asdict

import numpy as np

from . import __version__, fileio, inject, settings
from . import masks as masks_mod
from .adapters import graxpert, nox, reference, siril
from .adapters.base import Cancelled, RunContext, ToolError, match_orientation
from .metrics import bge
from .model import DIVIDE, SUBTRACT, Candidate, derive_model

TOOL_LABELS = {"reference": "AstroLab reference", "siril": "Siril", "siril_native": "Siril Python",
               "graxpert": "GraXpert", "nox": "VeraLux Nox",
               "import": "Imported"}
MASK_CHANGED_WARNING = "sky mask changed; rerun this candidate to refit its background"


def _uses_sky_mask(c: Candidate) -> bool:
    return ((c.tool == "reference" and c.params.get("use_mask", True)) or
            (c.tool == "graxpert" and c.params.get("method", "ai") != "ai"))


def default_candidates(siril_available: bool = True, siril_version: tuple | None = None
                       ) -> list[tuple[str, dict, str]]:
    """The recommended first comparison: both Siril BGEs, GraXpert AI, VeraLux Nox and the in-house control."""
    native_auto = not siril_available or (siril_version is not None and siril_version < siril.MIN_VERSION_AUTO)
    return [
        ("siril", siril.spec_to_dict(siril.SirilSample(interp="rbf")), "Siril sample-based (RBF)"),
        ("siril_native" if native_auto else "siril", siril.spec_to_dict(siril.SirilAuto()),
         "Siril automatic (Python)" if native_auto else "Siril automatic"),
        ("graxpert", graxpert.spec_to_dict(graxpert.GraXpertSpec()), "GraXpert AI"),
        ("reference", dict(method="rbf", use_mask=True), "AstroLab reference (RBF, masked)"),
        ("nox", nox.spec_to_dict(nox.NoxSpec()), "VeraLux Nox"),
    ]


class Workspace:
    def __init__(self, siril_exe: str | None = None, graxpert_exe: str | None = None,
                 workdir_root: str | None = None):
        self.input: np.ndarray | None = None
        self.header = None
        self.name = ""
        self.path = ""
        self.regions: list[masks_mod.Region] = []
        self.mask_params = masks_mod.MaskParams()
        self.masks: masks_mod.Masks | None = None
        self.candidates: list[Candidate] = []
        self.siril = siril.SirilAdapter(siril_exe or settings.tool_path("siril"))
        self.graxpert = graxpert.GraXpertAdapter(graxpert_exe or settings.tool_path("graxpert"))
        self.workdir_root = workdir_root
        self.lock = threading.RLock()
        self.listeners: list = []
        self._cancel: dict[int, threading.Event] = {}

    # ------------------------------------------------------------ events
    def emit(self, event: str, payload=None):
        for fn in list(self.listeners):
            try:
                fn(event, payload)
            except Exception:  # noqa: BLE001 - a UI listener must not break processing
                traceback.print_exc()

    # ------------------------------------------------------------- input
    def load(self, path: str) -> None:
        img = fileio.load(path)
        self.set_image(img.data, img.meta.get("header"), os.path.basename(path), path)

    def set_image(self, data: np.ndarray, header=None, name: str = "image", path: str = "") -> None:
        if data.ndim != 3 or data.dtype != np.float32:
            raise ValueError("input must be float32 (C, H, W)")
        with self.lock:
            self.input, self.header, self.name, self.path = data, header, name, path
            self.candidates = []
            self.regions = []
            self.masks = masks_mod.build_masks(data, self.regions, self.mask_params)
        self.emit("image", None)
        self.emit("masks", self.masks)

    def clear(self) -> None:
        """No input: background extraction waits for the previous workflow step."""
        with self.lock:
            self.input, self.header, self.name, self.path = None, None, "", ""
            self.candidates = []
            self.regions = []
            self.masks = None
        self.emit("image", None)

    def set_regions(self, regions, params: masks_mod.MaskParams | None = None) -> None:
        """Rebuild masks from new protect/include/exclude regions and re-score every candidate."""
        with self.lock:
            new_regions = list(regions)
            new_params = params if params is not None else self.mask_params
            self.masks = masks_mod.build_masks(self.input, new_regions, new_params)
            self.mask_params = new_params
            for c in self.candidates:
                if c.ok:
                    self._evaluate(c)
                    if _uses_sky_mask(c) and MASK_CHANGED_WARNING not in c.warnings:
                        c.warnings.append(MASK_CHANGED_WARNING)
            self.regions = new_regions
        self.emit("masks", self.masks)
        for c in self.candidates:
            self.emit("candidate", c)

    # -------------------------------------------------------- candidates
    def add_candidate(self, tool: str, params: dict, label: str | None = None) -> Candidate:
        c = Candidate(label or TOOL_LABELS.get(tool, tool), tool, dict(params))
        with self.lock:
            self.candidates.append(c)
        self.emit("candidate", c)
        return c

    def remove_candidate(self, c: Candidate) -> None:
        with self.lock:
            if c in self.candidates:
                self.candidates.remove(c)
        self.emit("candidates", None)

    def cancel(self, c: Candidate) -> None:
        ev = self._cancel.get(c.uid)
        if ev:
            ev.set()

    def tool_status(self) -> dict:
        s_ok, s_msg = self.siril.available()
        g_ok, g_msg = self.graxpert.available()
        ver = None
        if s_ok:
            try:
                ver = self.siril.version()
            except Exception as e:  # noqa: BLE001
                s_msg = f"{s_msg} (version check failed: {e})"
        return {"siril": (s_ok, s_msg, ver), "siril_native": (True, "in-process Python adaptation", None),
                "graxpert": (g_ok, g_msg, None),
                "nox": (*nox.status(self.siril, ver, nox.locate() if s_ok else None), None),
                "reference": (True, "built in", None)}

    def _dispatch(self, c: Candidate, inp: np.ndarray, ctx: RunContext):
        if not np.isfinite(c.strength) or not 0.0 <= c.strength <= 1.0:
            raise ToolError("correction strength must be between 0 and 1")
        if c.tool == "reference":
            result = reference.run(inp, c.params, ctx)
        elif c.tool == "siril":
            result = self.siril.run(inp, siril.spec_from_dict(c.params), ctx, self.header)
        elif c.tool == "siril_native":
            spec = siril.spec_from_dict(c.params)
            if not isinstance(spec, siril.SirilAuto):
                raise ToolError("Siril Python candidate requires automatic parameters")
            result = siril.run_native_auto(inp, spec, ctx)
        elif c.tool == "graxpert":
            result = self.graxpert.run(inp, graxpert.GraXpertSpec(**c.params), ctx, self.header)
        elif c.tool == "nox":
            result = nox.run(self.siril, inp, nox.NoxSpec(**c.params), ctx, self.header)
        else:
            raise ToolError(f"unknown tool {c.tool!r}")
        if c.strength != 1.0:
            if ctx.cancel.is_set():
                raise Cancelled()
            blended = np.empty_like(inp)
            np.subtract(result.output, inp, out=blended)
            blended *= np.float32(c.strength)
            blended += inp
            result.output = blended
            result.model = None
            result.model_source = "derived"
            result.warnings.append(
                f"output blended with input at {c.strength * 100:g}% strength; model derived from the blended result")
        return result

    def run(self, c: Candidate, cancel: threading.Event | None = None) -> Candidate:
        """Run one candidate synchronously (call from a worker thread) and score it."""
        if self.input is None or self.masks is None:
            raise RuntimeError("no input image")
        ev = cancel if cancel is not None else threading.Event()
        self._cancel[c.uid] = ev
        ctx = RunContext(cancel=ev, masks=self.masks, workdir_root=self.workdir_root)
        c.status, c.error, c.warnings = "running", "", []
        self.emit("candidate", c)
        try:
            if ev.is_set():
                raise Cancelled()
            res = self._dispatch(c, self.input, ctx)
            with self.lock:
                self._store(c, res)
                self._evaluate(c)
                if self.masks is not ctx.masks and _uses_sky_mask(c):
                    c.warnings.append(MASK_CHANGED_WARNING)
                c.status = "done"
        except Cancelled:
            c.status, c.error = "cancelled", "cancelled"
        except (ToolError, ValueError, MemoryError) as e:
            c.status, c.error = "failed", str(e)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            c.status, c.error = "failed", f"{type(e).__name__}: {e}"
        finally:
            c.log = "\n".join(ctx.log)[-20000:]
            self._cancel.pop(c.uid, None)
        self.emit("candidate", c)
        return c

    def _store(self, c: Candidate, res) -> None:
        f = self.masks.factor
        inp_a = masks_mod.downsample(self.input, f)
        out_a = masks_mod.downsample(res.output, f)
        c.output = res.output
        c.correction = res.correction
        c.tool_version, c.runtime_s, c.warnings = res.version, res.runtime_s, list(res.warnings)
        c.model_factor = f
        if res.model is not None:
            c.model = masks_mod.downsample(res.model, f)
            c.model_source = "native"
        else:
            c.model = derive_model(inp_a, out_a, res.correction)
            c.model_source = "derived"

    def _evaluate(self, c: Candidate) -> None:
        model = c.model if c.model_source == "native" else None
        c.report = bge.evaluate(self.input, c.output, self.masks, model, c.correction)
        for w in c.report.values.get("warnings", []):
            if w not in c.warnings:
                c.warnings.append(w)

    def import_result(self, path: str, label: str | None = None, correction: str = SUBTRACT) -> Candidate:
        """Load an externally processed linear result (PixInsight, APP, ...) as a candidate."""
        c = self.add_candidate("import", {"path": path, "correction": correction},
                               label or os.path.splitext(os.path.basename(path))[0])
        c.status = "running"
        try:
            out = fileio.load(path).data
            out, note, _ = match_orientation(self.input, out)
            ctx_res = type("R", (), {})()
            ctx_res.output, ctx_res.model, ctx_res.correction = out, None, correction
            ctx_res.version, ctx_res.runtime_s = "imported", 0.0
            ctx_res.warnings = [note] if note else []
            self._store(c, ctx_res)
            self._evaluate(c)
            c.status = "done"
        except (ToolError, ValueError) as e:
            c.status, c.error = "failed", str(e)
        self.emit("candidate", c)
        return c

    # --------------------------------------------------------- injection
    def run_injection(self, c: Candidate, amp_sigma: float = 8.0) -> dict | None:
        """Ground-truth lost fraction: run the same tool again on input + known blobs."""
        if not c.ok or c.tool == "import":
            raise ToolError("injection needs a candidate this program can run again")
        blobs = inject.place_blobs(self.masks, amp_sigma)
        img2 = (self.input + inject.blob_image(self.input.shape[1:], blobs, self.input.shape[0])
                ).astype(np.float32)
        probe = Candidate(c.label + " (injected)", c.tool, dict(c.params), strength=c.strength)
        ev = threading.Event()
        self._cancel[c.uid] = ev
        ctx = RunContext(cancel=ev, masks=self.masks, workdir_root=self.workdir_root)
        try:
            res = self._dispatch(probe, img2, ctx)
        finally:
            self._cancel.pop(c.uid, None)
        result = inject.lost_fractions(res.output, c.output, blobs, self.masks.factor)
        result["amp_sigma"] = amp_sigma
        c.report.values["injection"] = result
        self.emit("candidate", c)
        return result

    def run_gradient_test(self, c: Candidate, amp_sigma: float = 40.0) -> dict:
        """Differential gradient test: add a known skyglow, run the tool again and compare."""
        if not c.ok or c.tool == "import":
            raise ToolError("the gradient test needs a candidate this program can run again")
        grad = inject.make_gradient(self.input.shape[1:], self.masks, amp_sigma)
        probe = Candidate(c.label + " (gradient)", c.tool, dict(c.params), strength=c.strength)
        ev = threading.Event()
        self._cancel[c.uid] = ev
        ctx = RunContext(cancel=ev, masks=self.masks, workdir_root=self.workdir_root)
        try:
            res = self._dispatch(probe, (self.input + grad).astype(np.float32), ctx)
        finally:
            self._cancel.pop(c.uid, None)
        height = None
        L = c.report.values["loss"]
        if L.get("available"):
            units = c.report.values["noise_unit"]
            height = {k: d["signal_sigma"] * units[i] for i, (k, d) in enumerate(L["per_channel"].items())}
        result = inject.gradient_test(res.output, c.output, grad, self.masks, height)
        result["amp_sigma"] = amp_sigma
        c.report.values["gradient_test"] = result
        self.emit("candidate", c)
        return result

    # ------------------------------------------------------------ export
    def export(self, c: Candidate, folder: str) -> dict:
        """Write the chosen result (linear float32 FITS), its model and a reproducibility manifest."""
        if not c.ok:
            raise ToolError("candidate has no result")
        os.makedirs(folder, exist_ok=True)
        stem = os.path.splitext(self.name)[0] or "image"
        tag = "".join(ch if ch.isalnum() else "_" for ch in c.label).strip("_")
        out_path = os.path.join(folder, f"{stem}_{tag}.fit")
        hdr = self.header.copy() if self.header is not None else None
        if hdr is not None:
            hdr.add_history(f"AstroLab {__version__} background extraction: {c.label}")
        fileio.write_fits(out_path, c.output, hdr)
        model_path = os.path.join(folder, f"{stem}_{tag}_model.fit")
        fileio.write_fits(model_path, c.model, None)
        manifest = {
            "astrolab": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "input": self.path, "candidate": {"label": c.label, "tool": c.tool, "params": c.params,
                                              "version": c.tool_version, "runtime_s": c.runtime_s,
                                              "correction_strength": c.strength,
                                              "correction": c.correction, "model_source": c.model_source,
                                              "warnings": c.warnings},
            "regions": [{"kind": r.kind, "points": r.points} for r in self.regions],
            "mask_params": asdict(self.mask_params), "mask_summary": self.masks.summary(),
            "analysis_factor": self.masks.factor, "model_file_resolution": f"1/{c.model_factor}",
            "metrics": c.report.values, "patches": c.report.patches, "flags": c.report.flags}
        with open(os.path.join(folder, f"{stem}_{tag}.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, default=float)
        return {"image": out_path, "model": model_path}
