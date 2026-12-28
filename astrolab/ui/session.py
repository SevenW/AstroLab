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
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from .. import display
from .. import masks as masks_mod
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
    message = Signal(str)
    busy = Signal(bool)

    def __init__(self):
        super().__init__()
        self.ws = Workspace()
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
            self.stretch = display.make_stretch(self.ws.input)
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
        self.submit(self.ws.load, path, on_done=lambda _: self.message.emit(
            f"Loaded {self.ws.name}: {self.ws.input.shape[2]}x{self.ws.input.shape[1]}x{self.ws.input.shape[0]}; "
            f"analysis 1/{self.ws.masks.factor}"))

    def open_demo(self):
        if not self._can_open():
            return
        from ..synth import make_field
        f = make_field((900, 1300), seed=1)
        self.submit(self.ws.set_image, f.image, None, "synthetic demo", "")

    def open_array(self, data, name: str = "Siril image"):
        if not self._can_open():
            return
        self.submit(self.ws.set_image, data, None, name, "")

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
