# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""GUI session: wraps the headless Workspace, runs work on a thread pool and builds display sources.

All heavy work runs off the GUI thread.  Results come back through :class:`Bus`, and a request
for a display source that is not built yet returns None and triggers a background build, so
panning and zooming never wait.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from .. import display, fileio, labs, settings, workflow
from .. import masks as masks_mod
from ..adapters.siril import log_lines
from ..workspace import Workspace

MODES = ("corrected", "model", "absorbed", "patches")
MODE_LABELS = {"corrected": "Corrected image", "model": "Background model",
               "absorbed": "Absorbed signal (model minus smooth sky trend)",
               "patches": "Colour patches"}
INPUT = 0                                           # source key of the original image


class Bus(QObject):
    call = Signal(object)

    def __init__(self):
        super().__init__()
        self.call.connect(self._run)

    @Slot(object)
    def _run(self, payload):
        fn, arg = payload
        try:
            fn(arg)
        except RuntimeError as e:                   # widget already deleted
            if "deleted" not in str(e):
                raise


class UiSession(QObject):
    imageChanged = Signal()
    candidatesChanged = Signal()
    candidateUpdated = Signal(int)
    masksChanged = Signal()
    sourcesChanged = Signal()
    pipelineChanged = Signal(str)                   # reason: "opened" or the step key that changed
    stepFinished = Signal(str, object)              # step key, {"ok", "log", ...} (colour step)
    labChanged = Signal(str, str, object)           # step key, event, candidate uid or None
    message = Signal(str)
    busy = Signal(bool)

    def __init__(self):
        super().__init__()
        self.ws = Workspace()
        self.pipeline = workflow.Pipeline()
        self.auto_crop = True
        self.crop_margin = 0
        self.spcc_ctx = None
        self.bus = Bus()
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="astrolab")
        self.stretch: display.Stretch | None = None
        self.sources: dict[tuple, display.Source] = {}
        self._building: set[tuple] = set()
        self._generation = 0
        self._jobs = 0
        self._run_futures = {}
        self._lock = threading.Lock()
        self.ws.listeners.append(self._on_workspace_event)
        from ..adapters.rcastro import RcAstroAdapter
        self.rcastro = RcAstroAdapter(settings.tool_path("rcastro"))
        self.lab_env = labs.ToolEnv(lambda: self.ws.siril, lambda: self.rcastro)
        self.lab_queue = labs.RunQueue()
        self.lab_queue.listeners.append(lambda: self.bus.call.emit((self._lab_event, ("", "queue", None))))
        self.labs: dict[str, labs.Lab] = {}
        self.lab_apply: dict[str, object] = {}
        self.apply_logs: dict[tuple[str, object], str] = {}     # (step, candidate uid) -> full-image run log
        for key in labs.STEPS:
            lab = labs.Lab(key, self.lab_env, self.lab_queue)
            lab.add_defaults()
            lab.listeners.append(lambda e, u, k=key: self.bus.call.emit((self._lab_event, (k, e, u))))
            self.labs[key] = lab

    # ------------------------------------------------------------- jobs
    def submit(self, fn, *args, on_done=None, on_error=None, track=True):
        if track:
            self._jobs += 1
            self.busy.emit(True)

        def job():
            try:
                res = fn(*args)
                if on_done is not None:
                    self.bus.call.emit((on_done, res))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.bus.call.emit((on_error or self._error, e))
            finally:
                if track:
                    self.bus.call.emit((self._job_done, None))
        return self.pool.submit(job)

    def _job_done(self, _):
        self._jobs = max(0, self._jobs - 1)
        if self._jobs == 0:
            self.busy.emit(False)

    def _error(self, e):
        self.message.emit(f"Error: {e}")

    def _on_workspace_event(self, event, payload):
        # called from worker threads: hop to the GUI thread
        self.bus.call.emit((self._handle_event, (event, payload)))

    def _handle_event(self, arg):
        event, payload = arg
        if event == "image":
            with self._lock:
                self._generation += 1
                self._building.clear()
                self.sources.clear()
            self.stretch = display.make_stretch(self.ws.input) if self.ws.input is not None else None
            if self.ws.input is not None:
                self.source(INPUT, "corrected")
            self.imageChanged.emit()
        elif event == "masks":
            self._drop_sources(modes=("patches",))
            self.masksChanged.emit()
        elif event == "candidate":
            c = payload
            if c.status == "done":
                self._drop_sources(uid=c.uid)
                self._drop_sources(modes=("model", "absorbed"))
            self.candidateUpdated.emit(c.uid)
            self.candidatesChanged.emit()
        elif event == "candidates":
            self.candidatesChanged.emit()

    def _drop_sources(self, uid=None, modes=None):
        for k in list(self.sources):
            if (uid is not None and k[0] == uid) or (modes and k[1] in modes):
                del self.sources[k]
        self.sourcesChanged.emit()

    # ------------------------------------------------------------ actions
    def _can_open(self) -> bool:
        if self._jobs:
            self.message.emit("Wait for current jobs to finish before opening another image.")
            return False
        return True

    def open(self, path: str):
        if not self._can_open():
            return
        self.message.emit(f"Loading {os.path.basename(path)} ...")
        self.submit(self._open_file, path, on_done=self._loaded)

    def open_demo(self):
        if not self._can_open():
            return
        from ..synth import make_field
        f = make_field((900, 1300), seed=1)
        self.submit(self._start, f.image, None, "synthetic demo", "", on_done=self._loaded)

    def open_array(self, data, name: str = "Siril image"):
        if not self._can_open():
            return
        self.submit(self._start, data, None, name, "", on_done=self._loaded)

    def _open_file(self, path: str):
        img = fileio.load(path)
        return self._start(img.data, img.meta.get("header"), os.path.basename(path), path)

    def _start(self, data, header, name: str, path: str):
        """New original image: reset the workflow, crop the stacking edges automatically when enabled
        and load the background-extraction step."""
        if data.ndim != 3 or data.dtype != np.float32:
            raise ValueError("input must be float32 (C, H, W)")
        original = workflow.Stage(data, header, name, "Original", path=path)
        self.pipeline.reset(original)
        crop = None
        if self.auto_crop:
            crop = workflow.crop_stage(original, workflow.detect_crop(data, margin=self.crop_margin))
            self.pipeline.set_output("crop", crop)
        self._pipeline_event("opened")
        if crop is not None:
            self._load_bge(crop)
        else:
            self.ws.clear()
        return crop

    def _loaded(self, crop):
        p = self.pipeline.original
        if p is None:
            return
        size = f"{p.data.shape[2]}x{p.data.shape[1]}x{p.data.shape[0]}"
        if crop is None:
            self.message.emit(f"Loaded {p.name}: {size}. Set the crop, then apply it to start background extraction.")
        else:
            self.message.emit(f"Loaded {p.name}: {size}; {crop.label.lower()}; "
                              f"analysis 1/{self.ws.masks.factor}")

    def _load_bge(self, stage):
        self.ws.set_image(stage.data, stage.header, stage.name, stage.path)

    def _pipeline_event(self, reason: str):
        self.bus.call.emit((self.pipelineChanged.emit, reason))

    # ---------------------------------------------------------- workflow
    def apply_crop(self, box):
        """Crop the original (``None`` keeps the full image) and restart background extraction."""
        if self.pipeline.original is None or not self._can_open():
            return

        def job():
            original = self.pipeline.original
            _, h, w = original.data.shape
            stage = workflow.crop_stage(original, box or workflow.CropBox(0, 0, w, h))
            self.pipeline.set_output("crop", stage)
            self._pipeline_event("crop")
            self._load_bge(stage)
            return stage
        self.submit(job, on_done=lambda s: self.message.emit(f"{s.label}. Background extraction restarted."))

    def accept_candidate(self, c) -> bool:
        """Use a finished background-extraction candidate as the input of the next step."""
        if self.pipeline.original is None or c is None or not c.ok:
            self.message.emit("Select a finished candidate first.")
            return False
        from .. import __version__
        hdr = self.ws.header.copy() if self.ws.header is not None else None
        if hdr is not None:
            hdr.add_history(f"AstroLab {__version__} background extraction: {c.label}")
        stage = workflow.Stage(c.output, hdr, self.ws.name, f"Background: {c.label}", path=self.ws.path,
                               meta={"candidate": c.settings_id, "uid": c.uid, "tool": c.tool,
                                     "params": dict(c.params), "strength": c.strength})
        self.set_stage("bge", stage)
        return True

    def set_stage(self, key: str, stage, expected_input=None) -> bool:
        """Store a step result.  With ``expected_input``, a result computed from an input that has
        since been replaced is discarded."""
        if expected_input is not None and self.pipeline.input_for(key) is not expected_input:
            self.message.emit(f"{workflow.step(key).title}: the input changed while it ran; result discarded.")
            return False
        dropped = self.pipeline.set_output(key, stage)
        if dropped:
            names = ", ".join(workflow.step(k).title for k in dropped)
            self.message.emit(f"{stage.label}. Later results were reset: {names}.")
        else:
            self.message.emit(f"{stage.label}.")
        self.pipelineChanged.emit(key)
        return True

    def skip_step(self, key: str):
        if self.pipeline.original is None:
            return
        if key == "crop":
            self.apply_crop(None)
            return
        self.pipeline.skip(key)
        self.message.emit(f"{workflow.step(key).title} skipped: the next step uses the unchanged image.")
        self.pipelineChanged.emit(key)

    def clear_step(self, key: str):
        if self.pipeline.clear_output(key):
            self.message.emit(f"{workflow.step(key).title} result removed.")
            self.pipelineChanged.emit(key)

    def run_spcc(self, spec) -> bool:
        """Plate solve (when needed) and SPCC with Siril on the colour step's input."""
        from ..adapters.base import RunContext
        from ..adapters.siril import log_lines, parse_spcc_summary
        inp = self.pipeline.input_for("color")
        if inp is None or self.spcc_ctx is not None:
            return False
        ctx = RunContext()
        self.spcc_ctx = ctx
        self.message.emit("Colour calibration: plate solve and SPCC running in Siril ...")

        def job():
            return self.ws.siril.run_spcc(inp.data, inp.header, spec, ctx)

        def done(res):
            self.spcc_ctx = None
            summary = parse_spcc_summary(res.log)
            meta = dict(inp.meta, spcc=summary, script=res.script, warnings=list(res.warnings))
            stage = workflow.Stage(res.output, res.header, inp.name, "Colour calibrated (Siril SPCC)",
                                   path=inp.path, starless=None, meta=meta)
            self.stepFinished.emit("color", {"ok": True, "log": log_lines(res.log), "summary": summary,
                                             "script": res.script, "runtime": res.runtime_s})
            self.set_stage("color", stage, expected_input=inp)

        def failed(e):
            self.spcc_ctx = None
            log = getattr(e, "log", "") or "\n".join(ctx.log)
            self.stepFinished.emit("color", {"ok": False, "error": str(e), "log": log_lines(log) or log})
            self.message.emit("Colour calibration cancelled." if ctx.cancel.is_set()
                              else f"Colour calibration failed: {e}")
        self.submit(job, on_done=done, on_error=failed)
        return True

    def cancel_spcc(self):
        if self.spcc_ctx is not None:
            self.spcc_ctx.cancel.set()

    def import_step(self, key: str, path: str, starless: bool = False):
        """Load a file processed elsewhere as the result of ``key`` (or as the starless layer)."""
        inp = self.pipeline.input_for(key)
        if inp is None:
            return
        from ..adapters.base import match_orientation

        def job():
            img = fileio.load(path)
            data = img.data
            if data.shape[0] != inp.data.shape[0] and data.shape[0] == 1:
                data = np.repeat(data, inp.data.shape[0], axis=0)
            data, note, _ = match_orientation(inp.data, data, starless=starless)
            name = os.path.basename(path)
            if starless:
                return replace(inp, label=f"Starless layer: {name}", starless=data,
                               meta=dict(inp.meta, starless_path=path)), note
            hdr = img.meta.get("header") or inp.header
            return workflow.Stage(data, hdr, inp.name, f"{workflow.step(key).title}: {name}", path=path,
                                  starless=inp.starless, meta=dict(inp.meta, imported=path)), note

        def done(result):
            stage, note = result
            if self.set_stage(key, stage, expected_input=inp) and note:
                self.message.emit(f"{stage.label} ({note}).")
        self.submit(job, on_done=done)

    # -------------------------------------------------------------- labs
    def _lab_event(self, arg):
        self.labChanged.emit(*arg)

    def set_rcastro(self, exe: str | None):
        from ..adapters.rcastro import RcAstroAdapter
        self.rcastro = RcAstroAdapter(exe)
        self.lab_env.refresh()

    def sync_lab(self, key: str):
        """Point the lab of ``key`` at the step's current input (resets it when the input changed)."""
        lab = self.labs[key]
        inp = self.pipeline.input_for(key)
        data = inp.data if inp is not None else None
        if lab.data is not data:
            lab.set_input(data, inp.header if inp is not None else None)
        return inp

    def apply_lab(self, key: str, c, *, force: bool = False) -> bool:
        """Run lab candidate ``c`` on the full input of ``key`` and store the result."""
        from .. import __version__
        from ..adapters.base import RunContext
        lab = self.labs[key]
        inp = self.sync_lab(key)
        if inp is None or c is None or key in self.lab_apply:
            return False
        ok, msg = lab.status(c)
        if not ok:
            self.message.emit(f"{c.label}: {msg}")
            return False
        ctx = RunContext()
        self.lab_apply[key] = ctx
        title = workflow.step(key).title
        self.message.emit(f"{title}: running {c.label} on the full image ...")
        t0 = time.monotonic()
        stamp = lambda: time.strftime("%H:%M:%S")                      # noqa: E731
        self.apply_logs[(key, c.uid)] = f"[{stamp()}] Full image: running {c.label} ..."
        self.labChanged.emit(key, "apply", c.uid)

        def record(status, res=None, err=None):
            parts = [f"[{stamp()}] Full image: {c.label} {status} after {time.monotonic() - t0:.1f} s"
                     + (f" ({inp.data.shape[-1]}x{inp.data.shape[-2]} px)" if inp.data.ndim >= 2 else "")]
            if err:
                parts.append(f"Error: {err}")
            if res is not None:
                parts += [f"Warning: {w}" for w in res.warnings]
                if res.version:
                    parts.append(f"Ran with: {res.version}")
                if res.script:
                    parts.append(f"Script / command:\n{res.script}")
                if res.log:
                    parts.append(log_lines(res.log) or res.log)
            extra = "\n".join(ctx.log)
            if err and extra:
                parts.append(log_lines(extra) or extra)
            self.apply_logs[(key, c.uid)] = "\n".join(parts)

        def job():
            return lab.apply(c, ctx, force=force)

        def done(result):
            self.lab_apply.pop(key, None)
            out, res = result
            record("finished", res)
            hdr = inp.header.copy() if inp.header is not None else None
            if hdr is not None:
                hdr.add_history(f"AstroLab {__version__} {title.lower()}: {c.label}")
            meta = dict(inp.meta)
            meta[key] = labs.stage_meta(lab, c, res)
            stage = workflow.Stage(inp.data if key == "stars" else out, hdr, inp.name, f"{title}: {c.label}",
                                   path=inp.path, starless=out if key == "stars" else inp.starless, meta=meta)
            self.labChanged.emit(key, "applied", c.uid)
            self.set_stage(key, stage, expected_input=inp)

        def failed(e):
            self.lab_apply.pop(key, None)
            record("cancelled" if ctx.cancel.is_set() else "failed", err=e)
            self.labChanged.emit(key, "applied", None)
            self.message.emit(f"{title}: full-image run cancelled." if ctx.cancel.is_set()
                              else f"{title}: {c.label} failed: {e}")
        self.submit(job, on_done=done, on_error=failed)
        return True

    def cancel_lab_apply(self, key: str):
        ctx = self.lab_apply.get(key)
        if ctx is not None:
            ctx.cancel.set()

    def shutdown_labs(self):
        for lab in self.labs.values():
            lab.cancel_all()
        for ctx in list(self.lab_apply.values()):
            ctx.cancel.set()

    def export_stage(self, stage, path: str, on_done=None):
        """Write a stage as standard (bottom-up) float32 FITS, so that a plate solution in the
        header stays valid for other programs."""
        def job():
            fileio.write_fits(path, stage.data, stage.header, roworder="BOTTOM-UP")
            return path
        self.submit(job, on_done=on_done or (lambda p: self.message.emit(f"Exported {p}")))

    def export_final(self, folder: str, on_done=None):
        """The linear result (with stars), its starless layer, the signed stars layer (image - starless)
        and a JSON record of the workflow, for StretchLab."""
        final = self.pipeline.final()
        if final is None:
            return
        history = self.pipeline.history()
        stem = os.path.splitext(final.name)[0] or "image"

        def job():
            import json
            from .. import __version__
            os.makedirs(folder, exist_ok=True)
            out = {"image": os.path.join(folder, f"{stem}_linear.fit")}
            fileio.write_fits(out["image"], final.data, final.header, roworder="BOTTOM-UP")
            if final.starless is not None:
                out["starless"] = os.path.join(folder, f"{stem}_starless.fit")
                fileio.write_fits(out["starless"], final.starless, final.header, roworder="BOTTOM-UP")
                out["stars"] = os.path.join(folder, f"{stem}_stars.fit")
                fileio.write_fits(out["stars"], final.data - final.starless, final.header, roworder="BOTTOM-UP")
            out["manifest"] = os.path.join(folder, f"{stem}_workflow.json")
            record = {"astrolab": __version__, "source": self.pipeline.original.path or self.pipeline.original.name,
                      "steps": [{"step": k, "result": label} for k, label in history],
                      "files": {k: os.path.basename(v) for k, v in out.items() if k != "manifest"}}
            spcc = final.meta.get("spcc")
            if spcc:
                record["spcc"] = spcc
            with open(out["manifest"], "w", encoding="utf-8") as fh:
                json.dump(record, fh, indent=2, default=str)
            return out
        self.submit(job, on_done=on_done or (lambda r: self.message.emit(f"Exported {r['image']}")))

    def export_star_layers(self, folder: str, candidate=None, on_done=None):
        """Export full-resolution linear starless and signed stars layers, not display stretches."""
        from ..adapters.base import RunContext
        inp = self.sync_lab("stars")
        stage = self.pipeline.output("stars")
        if candidate is not None and stage is not None and stage.starless is not None:
            # already applied to the full image (same input, tool and parameters): reuse, don't re-run
            m = stage.meta.get("stars") or {}
            if (stage.data is inp.data and m.get("tool") == candidate.tool
                    and m.get("params") == dict(candidate.params)):
                candidate = None
        if inp is None or (candidate is None and (stage is None or stage.starless is None)):
            self.message.emit("Select a finished Stars candidate or apply/import a starless layer before exporting.")
            return
        lab = self.labs["stars"]
        ctx = RunContext()
        warnings = []
        stem = os.path.splitext(inp.name)[0] or "image"

        def job():
            if candidate is not None:
                starless, res = lab.apply(candidate, ctx)
                warnings.extend(res.warnings)
            else:
                starless = stage.starless
            os.makedirs(folder, exist_ok=True)
            out = {layer: os.path.join(folder, f"{stem}_{layer}.fit") for layer in ("starless", "stars")}
            fileio.write_fits(out["starless"], starless, inp.header, roworder="BOTTOM-UP")
            fileio.write_fits(out["stars"], inp.data - starless, inp.header, roworder="BOTTOM-UP")
            return out

        def done(files):
            for warning in warnings:
                self.message.emit(warning)
            if on_done is not None:
                on_done(files)
            else:
                self.message.emit(f"Exported {files['starless']} and {files['stars']}")
        self.submit(job, on_done=done)

    def run(self, c):
        if self.ws.input is None:
            self.message.emit("Open an image before running a candidate.")
            return
        if c.status == "running":
            self.message.emit(f"{c.label} is already running.")
            return
        c.status = "running"
        self._drop_sources(uid=c.uid)
        self.ws.emit("candidate", c)
        cancel = threading.Event()

        def finished(_):
            if self._run_futures.get(c.uid) == (future, cancel):
                self._run_futures.pop(c.uid)

        def failed(error):
            finished(None)
            c.status, c.error = "failed", str(error)
            self.ws.emit("candidate", c)
            self._error(error)

        future = self.submit(self.ws.run, c, cancel, on_done=finished, on_error=failed)
        self._run_futures[c.uid] = (future, cancel)

    def cancel(self, c):
        job = self._run_futures.get(c.uid)
        if job is None:
            self.ws.cancel(c)
            return
        future, cancel = job
        cancel.set()
        if future.cancel():
            self._run_futures.pop(c.uid)
            c.status, c.error = "cancelled", "cancelled"
            self.ws.emit("candidate", c)
            self._job_done(None)

    def run_with_strength(self, c, strength: float):
        c.strength = strength
        self.message.emit(f"Running {c.label} at {strength * 100:g}% strength ...")
        self.run(c)

    def run_all(self):
        for c in self.ws.candidates:
            if c.enabled and c.status in ("pending", "failed", "cancelled"):
                self.run(c)

    def run_injection(self, c):
        self.message.emit(f"Injection test on {c.label} ...")
        self.submit(self.ws.run_injection, c, on_done=lambda r: self.message.emit(
            f"{c.label}: injected signal lost {r['mean_lost_pct']:.1f}% on average"))

    def run_gradient_test(self, c):
        self.message.emit(f"Gradient test on {c.label} ...")
        self.submit(self.ws.run_gradient_test, c, on_done=lambda r: self.message.emit(
            f"{c.label}: {r['residual_rms_sigma_mean']:.2f} sigma of the added gradient left on the sky"))

    def set_regions(self, regions, params=None):
        self.message.emit("Rebuilding masks and re-scoring ...")
        def updated(_):
            warnings = self.ws.masks.warnings
            note = " Warning: " + "; ".join(warnings) if warnings else ""
            self.message.emit("Masks updated. Select and run mask-dependent candidates to refit their background." + note)
        self.submit(self.ws.set_regions, regions, params, on_done=updated)

    # ---------------------------------------------------- display sources
    def source(self, key: int, mode: str):
        """Cached display source, or None while it is being built in the background."""
        if self.ws.input is None or self.stretch is None:
            return None
        k = (key, mode)
        src = self.sources.get(k)
        if src is not None:
            return src
        with self._lock:
            generation = self._generation
            token = (generation, k)
            if token in self._building:
                return None
            self._building.add(token)
        self.submit(self._build, key, mode,
                    on_done=lambda s: self._built(k, generation, s),
                    on_error=lambda e: self._built(k, generation, None), track=False)
        return None

    def _built(self, k, generation, src):
        with self._lock:
            self._building.discard((generation, k))
            if generation != self._generation:
                return
        if src is not None:
            self.sources[k] = src
            self.sourcesChanged.emit()

    def _build(self, key: int, mode: str):
        ws = self.ws
        m = ws.masks
        st = self.stretch
        ped_to = display.sky_medians(ws.input, m.sky, m.factor)
        if key == INPUT:
            if mode != "corrected":
                return None
            return display.build_source_linear(ws.input, st, None, None, 1, "Original")
        c = next((x for x in ws.candidates if x.uid == key), None)
        if c is None or not c.ok:
            return None
        if mode == "corrected":
            ped = display.sky_medians(c.output, m.sky, m.factor)
            return display.build_source_linear(c.output, st, ped, ped_to, 1, c.label)
        sky = m.sky
        if mode == "model":
            mod = c.model - display.sky_medians(c.model, sky, 1)[:, None, None]
            half = self._shared_half_range(lambda x: x.model - display.sky_medians(x.model, sky, 1)[:, None, None])
            return display.build_source(display.render_signed(mod, half), c.model_factor, c.label)
        rep = c.report
        if mode == "absorbed":
            if "absorbed" not in rep.maps:
                return None
            half = self._shared_half_range(lambda x: x.report.maps["absorbed"]
                                           if x.report and "absorbed" in x.report.maps else None)
            return display.build_source(display.render_signed(rep.maps["absorbed"], half),
                                        rep.work_factor, c.label, min_side=1_000_000)
        if mode == "patches":
            f = m.factor
            small = masks_mod.downsample(c.output, f)
            ped = display.sky_medians(small, m.sky, 1)
            base = display.render_image(small, st, ped, ped_to)
            pm = rep.maps.get("patch_mask")
            if pm is not None:
                g = rep.scale
                up = np.repeat(np.repeat(pm, g, axis=0), g, axis=1)
                mask = np.zeros(base.shape[:2], bool)
                h, w = min(mask.shape[0], up.shape[0]), min(mask.shape[1], up.shape[1])
                mask[:h, :w] = up[:h, :w]
                base = display.overlay_mask(base, mask)
            return display.build_source(base, f, c.label)
        return None

    def _shared_half_range(self, getter) -> float:
        vals = []
        for x in self.ws.candidates:
            if not x.ok:
                continue
            a = getter(x)
            if a is not None and a.size:
                vals.append(np.percentile(np.abs(a[:, ::4, ::4]), 99))
        return float(max(vals)) if vals else 1e-3
