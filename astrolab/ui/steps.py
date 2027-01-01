# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Workflow step pages.  Each page owns a left panel (controls), a centre view and a right panel
(information); the main window shows the pages of the active step.  Background extraction keeps
its own comparison panels in ``mainwindow.py``."""
from __future__ import annotations

import html
import os
import tempfile

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QSpinBox,
                               QSplitter, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget)

from .. import workflow
from ..adapters.siril import PLATESOLVE_MODES, SpccSpec, ToolError
from . import style
from .stageview import StageViewer

STATE_MARK = {"done": "\u2713", "skipped": "\u2013", "todo": "\u2022"}


def step_header(key: str) -> QWidget:
    s = workflow.step(key)
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 6)
    title = QLabel(f"{workflow.STEP_KEYS.index(key) + 1}. {s.title} \u2014 {s.subtitle}")
    title.setObjectName("stepHeader")
    why = QLabel(s.why)
    why.setObjectName("stepWhy")
    why.setWordWrap(True)
    lay.addWidget(title)
    lay.addWidget(why)
    if s.tools:
        tools = QLabel(f"Typical tools: {s.tools}")
        tools.setObjectName("hint")
        tools.setWordWrap(True)
        lay.addWidget(tools)
    return w


def primary(text: str) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName("primary")
    return b


def hint(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("hint")
    lab.setWordWrap(True)
    return lab


def _size(stage) -> str:
    return f"{stage.data.shape[2]} x {stage.data.shape[1]} px" if stage is not None else "-"


def history_html(pipeline) -> str:
    rows = []
    for s in workflow.STEPS:
        state = pipeline.state(s.key)
        out = pipeline.output(s.key)
        colour = {"done": style.DONE, "skipped": style.SKIPPED}.get(state, style.TODO)
        rows.append(f"<tr><td style='color:{colour}'>{STATE_MARK[state]}</td><td>{html.escape(s.title)}</td>"
                    f"<td style='color:#b0b0b0'>{html.escape(out.label) if out else 'not done'}</td></tr>")
    return "<table cellspacing=4>" + "".join(rows) + "</table>"


class StepPage(QObject):
    """Base page: ``left``, ``center`` and ``right`` widgets and ``refresh()``."""
    key = ""
    left_title = "Step"
    right_title = "Details"

    def __init__(self, session, window):
        super().__init__()
        self.session, self.window = session, window

    def refresh(self):
        pass

    def settings(self) -> dict:
        return {}


# ------------------------------------------------------------------ crop
class CropPage(StepPage):
    key = "crop"
    left_title = "Crop"
    right_title = "Image"

    def __init__(self, session, window):
        super().__init__(session, window)
        self._original_id = None
        self._detected = None
        self._stats = None
        self.viewer = StageViewer(session, 1)
        self.viewer.hovered.connect(window.show_coords)
        self.center = self.viewer

        self.left = QWidget()
        lay = QVBoxLayout(self.left)
        lay.addWidget(step_header("crop"))
        box = QGroupBox("Pixels removed from each edge")
        form = QFormLayout(box)
        self.spins = {}
        for name in ("left", "top", "right", "bottom"):
            sp = QSpinBox()
            sp.setRange(0, 100000)
            sp.valueChanged.connect(self._margins_changed)
            form.addRow(name.capitalize(), sp)
            self.spins[name] = sp
        self.size_label = QLabel("-")
        form.addRow("Result", self.size_label)
        row = QHBoxLayout()
        self.detect_button = QPushButton("Detect borders")
        self.detect_button.clicked.connect(self.use_detected)
        self.full_button = QPushButton("Full image")
        self.full_button.clicked.connect(lambda: self._set_margins((0, 0, 0, 0)))
        row.addWidget(self.detect_button)
        row.addWidget(self.full_button)
        form.addRow(row)
        lay.addWidget(box)

        opts = QGroupBox("When opening an image")
        ol = QFormLayout(opts)
        self.auto_check = QCheckBox("Crop detected borders automatically and go to background extraction")
        self.auto_check.setChecked(session.auto_crop)
        self.auto_check.toggled.connect(self._options_changed)
        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 500)
        self.margin_spin.setSuffix(" px")
        self.margin_spin.setValue(session.crop_margin)
        self.margin_spin.setToolTip("Extra pixels removed inside the detected border (edge artefacts, "
                                    "dithering steps).")
        self.margin_spin.valueChanged.connect(self._options_changed)
        ol.addRow(self.auto_check)
        ol.addRow("Extra margin", self.margin_spin)
        lay.addWidget(opts)

        self.apply_button = primary("Apply crop \u2192 Background")
        self.apply_button.clicked.connect(self.apply)
        lay.addWidget(self.apply_button)
        lay.addWidget(hint("Applying the crop restarts background extraction, and every later result is "
                           "discarded. Cropping also removes a plate solution; the Colour step solves the "
                           "image again."))
        lay.addStretch(1)

        self.right = QTextBrowser()

    def settings(self):
        return {"auto_crop": self.auto_check.isChecked(), "crop_margin": self.margin_spin.value()}

    def _options_changed(self, *_):
        self.session.auto_crop = self.auto_check.isChecked()
        self.session.crop_margin = self.margin_spin.value()
        self.window.save_workflow_settings()

    def refresh(self):
        orig = self.session.pipeline.original
        self.viewer.show_images([("Original (as stacked)", orig.data if orig is not None else None)])
        for w in (self.apply_button, self.detect_button, self.full_button, *self.spins.values()):
            w.setEnabled(orig is not None)
        if orig is None:
            self._original_id = None
            self.viewer.set_crop(None)
            self.right.setHtml("<p>No image open.</p>")
            return
        if id(orig) != self._original_id:
            self._original_id = id(orig)
            _, h, w = orig.data.shape
            for name, sp in self.spins.items():
                sp.blockSignals(True)
                sp.setMaximum((w if name in ("left", "right") else h) - 16)
                sp.blockSignals(False)
            crop = self.session.pipeline.output("crop")
            margins = (crop.meta.get("crop") if crop is not None else None) or (0, 0, 0, 0)
            self._set_margins(margins)
            self._detected, self._stats = None, None
            data, margin = orig.data, self.session.crop_margin
            generation = self._original_id

            def analyse():
                empty = workflow.empty_pixels(data)
                return float(empty.mean()), workflow.detect_crop(data, margin=margin)

            self.session.submit(analyse, on_done=lambda r: self._analysed(generation, r), track=False)
        self._margins_changed()

    def _analysed(self, generation, result):
        if generation != self._original_id:
            return
        self._stats, self._detected = result
        self._info()

    def _box(self):
        orig = self.session.pipeline.original
        if orig is None:
            return None
        _, h, w = orig.data.shape
        try:
            return workflow.CropBox.from_margins(w, h, *(self.spins[k].value()
                                                         for k in ("left", "top", "right", "bottom")))
        except ValueError:
            return None

    def _set_margins(self, margins):
        for name, v in zip(("left", "top", "right", "bottom"), margins):
            self.spins[name].blockSignals(True)
            self.spins[name].setValue(int(v))
            self.spins[name].blockSignals(False)
        self._margins_changed()

    def _margins_changed(self, *_):
        box = self._box()
        orig = self.session.pipeline.original
        self.viewer.set_crop(box if box is not None and orig is not None
                             and not box.is_full(orig.data.shape[2], orig.data.shape[1]) else None)
        self.size_label.setText(f"{box.width} x {box.height} px" if box else "invalid (too small)")
        self.apply_button.setEnabled(box is not None)
        self._info()

    def use_detected(self):
        orig = self.session.pipeline.original
        if orig is None:
            return
        if self._detected is None:
            self.session.message.emit("Border detection is still running.")
            return
        _, h, w = orig.data.shape
        self._set_margins(self._detected.margins(w, h))

    def apply(self):
        box = self._box()
        if box is not None:
            self.session.apply_crop(box)

    def _info(self):
        p = self.session.pipeline
        orig = p.original
        if orig is None:
            return
        lines = [f"<h3>{html.escape(orig.name)}</h3>",
                 f"<p>Original: {_size(orig)}, {orig.data.shape[0]} channel(s)</p>"]
        if self._stats is not None:
            _, h, w = orig.data.shape
            lines.append(f"<p>Empty pixels (no frame coverage): {self._stats * 100:.2f}%<br>"
                         f"Detected border: left {self._detected.x0}, top {self._detected.y0}, "
                         f"right {w - self._detected.x1}, bottom {h - self._detected.y1} px</p>")
        else:
            lines.append("<p>Analysing borders ...</p>")
        crop = p.output("crop")
        lines.append(f"<p>Current crop: {html.escape(crop.label) if crop else 'not applied'}</p>")
        lines.append(f"<p>Plate solution in the original: {'yes' if workflow.has_wcs(orig.header) else 'no'}</p>")
        lines.append("<h4>Workflow</h4>" + history_html(p))
        self.right.setHtml("".join(lines))


# --------------------------------------------------------------- colour
SPCC_FIELDS = ("monosensor", "rfilter", "gfilter", "bfilter", "oscsensor", "oscfilter", "osclpf", "whiteref")
SPCC_LIST_NAMES = {"rfilter": "redfilter", "gfilter": "greenfilter", "bfilter": "bluefilter"}
PLATESOLVE_LABELS = {"auto": "If the image has no solution", "always": "Always (re-solve)",
                     "never": "Never (use the existing solution)"}
CATALOGS = (("", "Siril default"), ("localgaia", "Local Gaia DR3"), ("gaia", "Online Gaia DR3"))


class ColourPage(StepPage):
    key = "color"
    left_title = "Colour calibration"
    right_title = "SPCC result"

    def __init__(self, session, window, saved: dict | None = None):
        super().__init__(session, window)
        self._lists_loaded = False
        self.viewer = StageViewer(session, 2)
        self.viewer.hovered.connect(window.show_coords)
        self.center = self.viewer

        self.left = QWidget()
        lay = QVBoxLayout(self.left)
        lay.addWidget(step_header("color"))

        ps = QGroupBox("Plate solve (Siril platesolve)")
        pf = QFormLayout(ps)
        self.platesolve = QComboBox()
        for mode in PLATESOLVE_MODES:
            self.platesolve.addItem(PLATESOLVE_LABELS[mode], mode)
        self.center_edit = QLineEdit()
        self.center_edit.setToolTip("Field centre as 'ra,dec' (degrees or hh:mm:ss,dd:mm:ss). "
                                    "Empty uses the image header.")
        self.focal_edit = QLineEdit()
        self.pixel_edit = QLineEdit()
        pf.addRow("Solve", self.platesolve)
        pf.addRow("Centre", self.center_edit)
        pf.addRow("Focal length (mm)", self.focal_edit)
        pf.addRow("Pixel size (\u00b5m)", self.pixel_edit)
        lay.addWidget(ps)

        sp = QGroupBox("SPCC (Siril spcc)")
        sf = QFormLayout(sp)
        self.sensor_type = QComboBox()
        self.sensor_type.addItem("Mono camera + RGB filters", "mono")
        self.sensor_type.addItem("One-shot colour camera", "osc")
        sf.addRow("Camera", self.sensor_type)
        self.combos = {}
        self.sensor_stack = QStackedWidget()
        mono, osc = QWidget(), QWidget()
        mf, of = QFormLayout(mono), QFormLayout(osc)
        for form, fields in ((mf, (("monosensor", "Sensor"), ("rfilter", "Red filter"), ("gfilter", "Green filter"),
                                   ("bfilter", "Blue filter"))),
                             (of, (("oscsensor", "Sensor"), ("oscfilter", "Filter"), ("osclpf", "UV/IR filter")))):
            form.setContentsMargins(0, 0, 0, 0)
            for name, label in fields:
                form.addRow(label, self._combo(name))
        self.sensor_stack.addWidget(mono)
        self.sensor_stack.addWidget(osc)
        self.sensor_type.currentIndexChanged.connect(self.sensor_stack.setCurrentIndex)
        sf.addRow(self.sensor_stack)
        sf.addRow("White reference", self._combo("whiteref"))
        self.catalog = QComboBox()
        for value, label in CATALOGS:
            self.catalog.addItem(label, value)
        self.limitmag = QLineEdit()
        self.limitmag.setPlaceholderText("automatic (e.g. +1 or 13)")
        sf.addRow("Catalogue", self.catalog)
        sf.addRow("Limit magnitude", self.limitmag)
        lay.addWidget(sp)
        lay.addWidget(hint("Empty sensor and filter fields use Siril's own SPCC preferences. Names come "
                           "from Siril's database (spcc_list)."))

        row = QHBoxLayout()
        self.run_button = primary("Run plate solve + SPCC")
        self.run_button.clicked.connect(self.run)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(session.cancel_spcc)
        row.addWidget(self.run_button, 1)
        row.addWidget(self.cancel_button)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.skip_button = QPushButton("Skip step")
        self.skip_button.clicked.connect(lambda: session.skip_step("color"))
        self.next_button = QPushButton("Next \u2192")
        self.next_button.clicked.connect(lambda: window.goto("deconv"))
        row.addWidget(self.skip_button)
        row.addWidget(self.next_button)
        lay.addLayout(row)
        self.status = hint("")
        lay.addWidget(self.status)
        lay.addStretch(1)

        self.summary = QTextBrowser()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Siril log")
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.right = QSplitter(Qt.Orientation.Vertical)
        self.right.addWidget(self.summary)
        self.right.addWidget(self.log)
        self.right.setSizes([300, 500])
        session.stepFinished.connect(self._finished)
        session.busy.connect(lambda _: self._buttons())
        self._restore(saved or {})
        for w in (self.platesolve, self.sensor_type, self.catalog):
            w.currentIndexChanged.connect(lambda _=0: window.save_workflow_settings())
        for w in (self.center_edit, self.focal_edit, self.pixel_edit, self.limitmag):
            w.editingFinished.connect(window.save_workflow_settings)
        for c in self.combos.values():
            c.currentTextChanged.connect(lambda _="": window.save_workflow_settings())

    def _combo(self, name):
        c = QComboBox()
        c.setEditable(True)
        c.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        c.lineEdit().setPlaceholderText("Siril preference")
        c.setMinimumContentsLength(18)
        c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combos[name] = c
        return c

    def _restore(self, saved):
        spec = SpccSpec()
        for k, v in saved.items():
            if isinstance(getattr(spec, k, None), float) and isinstance(v, int) and not isinstance(v, bool):
                v = float(v)
            if hasattr(spec, k) and isinstance(v, type(getattr(spec, k))):
                setattr(spec, k, v)
        self.platesolve.setCurrentIndex(max(0, self.platesolve.findData(spec.platesolve)))
        self.center_edit.setText(spec.center)
        self.focal_edit.setText(f"{spec.focal:g}" if spec.focal else "")
        self.pixel_edit.setText(f"{spec.pixelsize:g}" if spec.pixelsize else "")
        self.sensor_type.setCurrentIndex(max(0, self.sensor_type.findData(spec.sensor_type)))
        self.sensor_stack.setCurrentIndex(self.sensor_type.currentIndex())
        for name in SPCC_FIELDS:
            self.combos[name].setEditText(getattr(spec, name))
        self.catalog.setCurrentIndex(max(0, self.catalog.findData(spec.catalog)))
        self.limitmag.setText(spec.limitmag)

    def spec(self) -> SpccSpec:
        def number(edit, what):
            t = edit.text().strip()
            if not t:
                return 0.0
            try:
                return float(t)
            except ValueError:
                raise ToolError(f"{what} must be a number") from None
        spec = SpccSpec(platesolve=self.platesolve.currentData(), center=self.center_edit.text().strip(),
                        focal=number(self.focal_edit, "focal length"),
                        pixelsize=number(self.pixel_edit, "pixel size"),
                        sensor_type=self.sensor_type.currentData(), catalog=self.catalog.currentData(),
                        limitmag=self.limitmag.text().strip(),
                        **{name: self.combos[name].currentText().strip() for name in SPCC_FIELDS})
        spec.validate()
        return spec

    def settings(self):
        try:
            spec = self.spec()
        except ToolError:
            return self.window.workflow_settings.get("spcc", {})
        from dataclasses import asdict
        return asdict(spec)

    def _load_lists(self):
        siril = self.session.ws.siril
        if self._lists_loaded or not siril.available()[0]:
            return
        self._lists_loaded = True
        self.session.submit(siril.spcc_lists, on_done=self._fill_lists,
                            on_error=lambda e: self.status.setText(f"Could not read Siril's SPCC lists: {e}"),
                            track=False)

    def _fill_lists(self, lists):
        for name, combo in self.combos.items():
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("")
            combo.addItems(lists.get(SPCC_LIST_NAMES.get(name, name), []))
            combo.setEditText(current)
            combo.blockSignals(False)

    def refresh(self):
        p = self.session.pipeline
        inp = p.input_for("color")
        out = p.output("color")
        self._load_lists()
        result = out.data if out is not None and not out.skipped else None
        self.viewer.show_images(
            [(f"Input: {inp.label}" if inp else "", inp.data if inp else None),
             ("Colour calibrated (same stretch)" if result is not None else "", result)],
            ["Open an image (Ctrl+O)",
             "Run plate solve + SPCC to compare" if out is None else "Step skipped: the input is passed on"])
        if inp is not None:
            hdr = inp.header
            ra, dec = (hdr.get("RA"), hdr.get("DEC")) if hdr is not None else (None, None)
            self.center_edit.setPlaceholderText(f"header: {ra:.4f}, {dec:.4f}" if isinstance(ra, (int, float))
                                                and isinstance(dec, (int, float)) else "from header")
            fl = hdr.get("FOCALLEN") if hdr is not None else None
            px = hdr.get("XPIXSZ") if hdr is not None else None
            self.focal_edit.setPlaceholderText(f"header: {fl:g}" if isinstance(fl, (int, float)) else "header / Siril")
            self.pixel_edit.setPlaceholderText(f"header: {px:g}" if isinstance(px, (int, float)) else "header / Siril")
        self._buttons()
        self._summary()

    def _buttons(self):
        p = self.session.pipeline
        inp = p.input_for("color")
        ok, why = self.session.ws.siril.available()
        running = self.session.spcc_ctx is not None
        rgb = inp is not None and inp.data.shape[0] == 3
        self.run_button.setEnabled(ok and rgb and not running)
        self.cancel_button.setEnabled(running)
        self.skip_button.setEnabled(inp is not None and not running)
        self.next_button.setEnabled(p.output("color") is not None)
        if inp is None:
            self.status.setText("")
        elif not ok:
            self.status.setText(f"Siril is needed for this step: {why}")
        elif not rgb:
            self.status.setText("SPCC needs an RGB image; skip this step for mono data.")
        elif running:
            self.status.setText("Running in Siril ...")
        elif p.output("bge") is None and p.output("crop") is not None:
            self.status.setText("Background extraction has not been accepted: SPCC would use the cropped image "
                                "with its gradient.")
        else:
            self.status.setText("")

    def run(self):
        try:
            spec = self.spec()
        except ToolError as e:
            self.session.message.emit(f"Colour calibration: {e}")
            return
        self.window.save_workflow_settings()
        if self.session.run_spcc(spec):
            self.log.setPlainText("")
            self._buttons()

    def _finished(self, key, info):
        if key != "color":
            return
        self.log.setPlainText(info.get("log", ""))
        if not info.get("ok"):
            self.summary.setHtml(f"<h3 style='color:#f07a70'>SPCC failed</h3><p>{html.escape(info.get('error', ''))}"
                                 .replace("\n", "<br>") + "</p>")
        self._buttons()

    def _summary(self):
        out = self.session.pipeline.output("color")
        if out is None or out.skipped:
            if out is not None:
                self.summary.setHtml("<p>Colour calibration skipped.</p>")
            elif not self.log.toPlainText():
                self.summary.setHtml("<p>Not run yet.</p><p>The plate solve uses the coordinates, focal length "
                                     "and pixel size from the FITS header unless given here.</p>")
            return
        s = out.meta.get("spcc", {})
        rows = [("Stars used", s.get("stars")), ("Sensor / filters", s.get("sensor")),
                ("White balance K (R, G, B)", ", ".join(f"{k:.3f}" for k in s["white_balance"])
                 if s.get("white_balance") else None),
                ("Background B (R, G, B)", ", ".join(f"{b:+.2e}" for b in s["background"])
                 if s.get("background") else None),
                ("Image centre", s.get("center")), ("Resolution", f"{s['resolution']} arcsec/px"
                                                    if s.get("resolution") else None),
                ("Focal length (solved)", f"{s['focal']} mm" if s.get("focal") else None),
                ("Rotation (up vs. north)", f"{s['rotation']} deg" if s.get("rotation") else None),
                ("Plate solution", "in the header" if workflow.has_wcs(out.header) else "no")]
        body = "".join(f"<tr><td style='color:#9a9a9a'>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>"
                       for k, v in rows if v)
        warn = "".join(f"<p style='color:#e8b84a'>{html.escape(w)}</p>" for w in out.meta.get("warnings", []))
        self.summary.setHtml(f"<h3 style='color:{style.DONE}'>Colour calibrated</h3><table cellspacing=4>{body}"
                             f"</table>{warn}")


# -------------------------------------------------------- external steps
class ExternalPage(StepPage):
    """Deconvolution, noise reduction and star removal: done in another program, imported here."""

    def __init__(self, session, window, key: str):
        super().__init__(session, window)
        self.key = key
        s = workflow.step(key)
        self.starless = s.kind == "starless"
        self.left_title = s.title
        self.right_title = "Details"
        self.viewer = StageViewer(session, 2)
        self.viewer.hovered.connect(window.show_coords)
        self.center = self.viewer

        self.left = QWidget()
        lay = QVBoxLayout(self.left)
        lay.addWidget(step_header(key))
        lay.addWidget(hint("Export the input, process it in your tool of choice (keep it linear and do not "
                           "crop or resize), then import the result here."))
        self.export_button = QPushButton("Export input ...")
        self.export_button.clicked.connect(self.export_input)
        self.import_button = primary("Import starless layer ..." if self.starless else "Import result ...")
        self.import_button.clicked.connect(self.import_result)
        self.skip_button = QPushButton("Skip step")
        self.skip_button.clicked.connect(lambda: session.skip_step(key))
        self.clear_button = QPushButton("Remove result")
        self.clear_button.clicked.connect(lambda: session.clear_step(key))
        nxt = workflow.STEP_KEYS[workflow.STEP_KEYS.index(key) + 1]
        self.next_button = QPushButton(f"Next: {workflow.step(nxt).title} \u2192")
        self.next_button.clicked.connect(lambda: window.goto(nxt))
        lay.addWidget(self.export_button)
        lay.addWidget(self.import_button)
        row = QHBoxLayout()
        row.addWidget(self.skip_button)
        row.addWidget(self.clear_button)
        lay.addLayout(row)
        lay.addWidget(self.next_button)
        if self.starless:
            lay.addWidget(hint("The image itself is passed on unchanged together with its starless layer; "
                               "StretchLab derives the stars layer. Keep imported starless data linear."))
        lay.addStretch(1)
        self.right = QTextBrowser()

    def refresh(self):
        p = self.session.pipeline
        inp, out = p.input_for(self.key), p.output(self.key)
        if self.starless:
            result = out.starless if out is not None and not out.skipped else None
            label = "Starless layer"
        else:
            result = out.data if out is not None and not out.skipped else None
            label = f"Result: {out.label}" if out is not None else ""
        self.viewer.show_images(
            [(f"Input: {inp.label}" if inp else "", inp.data if inp else None), (label if result is not None else "",
                                                                                result)],
            ["Open an image (Ctrl+O)",
             "Step skipped: the input is passed on" if out is not None and out.skipped
             else "Import a result to compare"])
        for b in (self.export_button, self.import_button, self.skip_button):
            b.setEnabled(inp is not None)
        self.clear_button.setEnabled(out is not None)
        self.next_button.setEnabled(out is not None)
        if inp is None:
            self.right.setHtml("<p>No image open.</p>")
            return
        state = {"todo": "not done", "skipped": "skipped", "done": "done"}[p.state(self.key)]
        self.right.setHtml(f"<h3>{html.escape(workflow.step(self.key).title)}: {state}</h3>"
                           f"<p>Input: {html.escape(inp.label)} ({_size(inp)})</p>"
                           + (f"<p>Result: {html.escape(out.label)}</p>" if out is not None else "")
                           + "<h4>Workflow</h4>" + history_html(p))

    def _default_dir(self):
        orig = self.session.pipeline.original
        return os.path.dirname(orig.path) if orig is not None and orig.path else ""

    def export_input(self):
        inp = self.session.pipeline.input_for(self.key)
        if inp is None:
            return
        stem = os.path.splitext(inp.name)[0] or "image"
        path, _ = QFileDialog.getSaveFileName(self.window, "Export input (linear float32 FITS)",
                                              os.path.join(self._default_dir(), f"{stem}_before_{self.key}.fit"),
                                              "FITS (*.fit *.fits)")
        if path:
            self.session.export_stage(inp, path)

    def import_result(self):
        path, _ = QFileDialog.getOpenFileName(self.window, "Import processed image (same size, linear)",
                                              self._default_dir(), "Images (*.fit *.fits *.fts *.tif *.tiff)")
        if path:
            self.session.import_step(self.key, path, starless=self.starless)


# ------------------------------------------------------------- stretch
class StretchPage(StepPage):
    key = "stretch"
    left_title = "Hand-off"
    right_title = "Summary"

    def __init__(self, session, window):
        super().__init__(session, window)
        self.viewer = StageViewer(session, 2)
        self.viewer.hovered.connect(window.show_coords)
        self.center = self.viewer
        self.left = QWidget()
        lay = QVBoxLayout(self.left)
        lay.addWidget(step_header("stretch"))
        self.history = QListWidget()
        self.history.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        lay.addWidget(QLabel("Linear workflow"))
        lay.addWidget(self.history, 1)
        self.export_button = QPushButton("Export linear result ...")
        self.export_button.clicked.connect(self.export)
        self.open_button = primary("Open in StretchLab ...")
        self.open_button.clicked.connect(self.open_stretchlab)
        lay.addWidget(self.export_button)
        lay.addWidget(self.open_button)
        self.launcher_label = hint("")
        lay.addWidget(self.launcher_label)
        lay.addWidget(hint("Exports a standard (bottom-up) float32 FITS with the plate solution, the starless "
                           "and stars layers when there is a starless layer, and a JSON record of the steps."))
        self.right = QTextBrowser()
        self._folder = ""

    def refresh(self):
        p = self.session.pipeline
        final = p.final()
        self.history.clear()
        for s in workflow.STEPS[:-1]:
            state = p.state(s.key)
            out = p.output(s.key)
            it = QListWidgetItem(f"{STATE_MARK[state]}  {out.label if out else s.title + ': not done'}")
            it.setForeground({"done": Qt.GlobalColor.green, "skipped": Qt.GlobalColor.gray}.get(state,
                                                                                                Qt.GlobalColor.darkGray))
            self.history.addItem(it)
        starless = final.starless if final is not None else None
        self.viewer.show_images([(f"Final linear: {final.label}" if final else "", final.data if final else None),
                                 ("Starless layer" if starless is not None else "", starless)],
                                ["Open an image (Ctrl+O)", "No starless layer (see the Stars step)"])
        launcher = self.window.stretchlab_launcher()
        self.launcher_label.setText(f"StretchLab: {launcher}" if launcher else
                                    "StretchLab not found: set its launcher in File > Tool locations.")
        self.export_button.setEnabled(final is not None)
        self.open_button.setEnabled(final is not None and launcher is not None)
        if final is None:
            self.right.setHtml("<p>No image open.</p>")
            return
        spcc = final.meta.get("spcc") or {}
        wb = spcc.get("white_balance")
        self.right.setHtml(f"<h3>{html.escape(final.name)}</h3><p>{_size(final)}, {final.data.shape[0]} channel(s)"
                           f"<br>Plate solution: {'yes' if workflow.has_wcs(final.header) else 'no'}"
                           + (f"<br>SPCC white balance: {', '.join(f'{k:.3f}' for k in wb)}" if wb else "")
                           + f"<br>Starless layer: {'yes' if starless is not None else 'no'}</p>"
                           "<h4>Workflow</h4>" + history_html(p))

    def _ask_folder(self):
        orig = self.session.pipeline.original
        start = self._folder or (os.path.dirname(orig.path) if orig is not None and orig.path else "")
        folder = QFileDialog.getExistingDirectory(self.window, "Export folder", start)
        if folder:
            self._folder = folder
        return folder

    def export(self):
        folder = self._ask_folder()
        if folder:
            self.session.export_final(folder)

    def open_stretchlab(self):
        launcher = self.window.stretchlab_launcher()
        if launcher is None:
            return
        if self.session.pipeline.final() is None:
            return
        try:
            folder = tempfile.mkdtemp(prefix="astrolab_stretchlab_")
        except OSError as e:
            self.session.message.emit(f"Could not create StretchLab hand-off folder: {e}")
            return

        def launch(files):
            try:
                workflow.launch_stretchlab(launcher, files["image"], files.get("starless"),
                                          files.get("stars"))
                self.session.message.emit(f"Opened {os.path.basename(files['image'])} in StretchLab.")
            except OSError as e:
                self.session.message.emit(f"Could not start StretchLab: {e}")
        self.session.export_final(folder, on_done=launch)
