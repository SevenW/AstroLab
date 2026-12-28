# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""AstroLab main window: candidate list, 2x2 comparison, metrics and trade-off plot."""
from __future__ import annotations

import os
import sys
from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QDockWidget, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QPushButton, QSlider, QSplitter, QVBoxLayout, QWidget)

from .. import __version__, settings
from .. import masks as masks_mod
from ..adapters import graxpert, siril
from ..adapters.graxpert import GraXpertAdapter
from ..adapters.siril import SirilAdapter
from ..workspace import TOOL_LABELS, default_candidates
from .panels import MetricsPanel, ParamDialog, TradeoffPlot
from .session import MODE_LABELS, MODES, UiSession
from .views import CompareGrid

STATUS_COLOURS = {"done": "#7ddc8c", "running": "#e8b84a", "failed": "#f07a70", "pending": "#aaaaaa",
                  "cancelled": "#aaaaaa"}


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tool locations")
        self.setMinimumWidth(560)
        form = QFormLayout(self)
        self.edits = {}
        cfg = settings.load().get("tools", {})
        for name, label, detect in (("siril", "siril-cli", siril.locate), ("graxpert", "GraXpert", graxpert.locate)):
            row = QHBoxLayout()
            e = QLineEdit(cfg.get(name) or detect() or "")
            b = QPushButton("Browse ...")
            b.clicked.connect(lambda _=False, e=e: self._browse(e))
            row.addWidget(e, 1)
            row.addWidget(b)
            form.addRow(label, row)
            self.edits[name] = e
        note = QLabel("Environment variables ASTROLAB_SIRIL / ASTROLAB_GRAXPERT take precedence.")
        note.setStyleSheet("color:#999")
        form.addRow(note)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _browse(self, edit):
        p, _ = QFileDialog.getOpenFileName(self, "Select executable", os.path.dirname(edit.text()) or "")
        if p:
            edit.setText(p)


class MainWindow(QMainWindow):
    def __init__(self, session: UiSession):
        super().__init__()
        self.session = session
        self.siril = None
        self._busy = False
        self._strength_uid = None
        self._strength_applied = None
        self.setWindowTitle(f"AstroLab {__version__} - background extraction comparison")
        self.resize(1700, 1000)
        self.grid = CompareGrid(session)
        self.setCentralWidget(self.grid)
        self.coord_label = QLabel("")
        self.busy_label = QLabel("")
        self._build_docks()
        self._build_menus()
        self.statusBar().showMessage("Open a linear RGB image (Ctrl+O) or try the synthetic demo (Ctrl+Shift+D).")
        self.statusBar().addPermanentWidget(self.coord_label)
        self.statusBar().addPermanentWidget(self.busy_label)
        session.message.connect(self.statusBar().showMessage)
        session.busy.connect(lambda b: self.busy_label.setText("working ..." if b else ""))
        session.busy.connect(self._experiment_busy)
        session.imageChanged.connect(self._on_image)
        session.masksChanged.connect(self._update_mask_summary)
        session.candidatesChanged.connect(self._refresh_list)
        session.candidateUpdated.connect(lambda _: self._show_metrics())
        self.grid.selectionChanged.connect(lambda _: self._show_metrics())
        self.grid.hovered.connect(lambda x, y: self.coord_label.setText(f"x {x:.0f}  y {y:.0f}"))
        self.grid.regionFinished.connect(self._region_finished)
        self.setAcceptDrops(True)
        self._update_experiment_controls()

    # --------------------------------------------------------------- layout
    def _build_docks(self):
        left = QWidget()
        lay = QVBoxLayout(left)
        self.list = QListWidget()
        self.list.itemSelectionChanged.connect(self._show_metrics)
        self.list.itemDoubleClicked.connect(lambda it: self.grid.assign_selected(it.data(Qt.ItemDataRole.UserRole)))
        lay.addWidget(self.list, 1)
        for buttons in ((("Run all", self.run_all), ("Run", self.run_selected), ("Cancel", self.cancel_selected)),
                        (("Parameters ...", self.edit_selected), ("Remove", self.remove_selected)),
                        (("Injection test", self.inject_selected), ("Gradient test", self.gradient_selected))):
            row = QHBoxLayout()
            for text, fn in buttons:
                b = QPushButton(text)
                b.clicked.connect(lambda _=False, fn=fn: fn())
                row.addWidget(b)
            lay.addLayout(row)
        hint = QLabel("Double-click: show in the selected tile")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#888")
        lay.addWidget(hint)

        experiments = QGroupBox("Experiment")
        controls = QVBoxLayout(experiments)
        self.sensitivity_label = QLabel()
        self.mask_summary = QLabel("Sky and nebula: no image loaded")
        self.sensitivity_label.setWordWrap(True)
        self.mask_summary.setWordWrap(True)
        self.sensitivity_slider = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity_slider.setRange(5, 40)
        self.sensitivity_slider.setInvertedAppearance(True)
        self.sensitivity_slider.setInvertedControls(True)
        self.sensitivity_slider.setValue(20)
        self.sensitivity_slider.setToolTip(
            "Move right to detect fainter potential nebulosity. Changes affect scoring and mask-dependent fits.")
        self.sensitivity_slider.valueChanged.connect(self._sensitivity_changed)
        self.mask_button = QPushButton("Apply mask")
        self.mask_button.clicked.connect(self.apply_sensitivity)
        controls.addWidget(self.sensitivity_label)
        controls.addWidget(self.sensitivity_slider)
        controls.addWidget(self.mask_summary)
        controls.addWidget(self.mask_button)
        self._sensitivity_changed(self.sensitivity_slider.value())

        self.strength_label = QLabel()
        self.strength_label.setWordWrap(True)
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setValue(100)
        self.strength_slider.setToolTip(
            "Blend the selected tool's result with the input: 0% is input; 100% is the tool output.")
        self.strength_slider.valueChanged.connect(self._strength_changed)
        self.strength_button = QPushButton("Apply strength and rerun")
        self.strength_button.clicked.connect(self.apply_strength)
        controls.addWidget(self.strength_label)
        controls.addWidget(self.strength_slider)
        controls.addWidget(self.strength_button)
        self._strength_changed(self.strength_slider.value())
        lay.addWidget(experiments)

        dock = QDockWidget("Candidates", self)
        dock.setWidget(left)
        dock.setMinimumWidth(330)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

        right = QSplitter(Qt.Orientation.Vertical)
        self.plot = TradeoffPlot(self.session)
        self.plot.picked.connect(self._pick_candidate)
        self.metrics = MetricsPanel()
        right.addWidget(self.plot)
        right.addWidget(self.metrics)
        right.setSizes([230, 700])
        dock2 = QDockWidget("Metrics", self)
        dock2.setWidget(right)
        dock2.setMinimumWidth(430)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock2)
        self.session.candidatesChanged.connect(self.plot.update)

    def _act(self, menu, text, fn, shortcut=None, checkable=False, checked=False):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
            a.toggled.connect(fn)
        else:
            a.triggered.connect(lambda _=False: fn())
        menu.addAction(a)
        return a

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self._act(m, "Open image ...", self.open_image, "Ctrl+O")
        self._act(m, "Open synthetic demo", self.session.open_demo, "Ctrl+Shift+D")
        m.addSeparator()
        self._act(m, "Import processed result ...", self.import_result, "Ctrl+I")
        self._act(m, "Export selected result ...", self.export_selected, "Ctrl+E")
        self.send_action = self._act(m, "Send selected result to Siril", self.send_to_siril, "Ctrl+Shift+S")
        self.send_action.setEnabled(False)
        m.addSeparator()
        self._act(m, "Tool locations ...", self.edit_settings)
        self._act(m, "Quit", self.close, "Ctrl+Q")

        m = mb.addMenu("&Candidates")
        add = m.addMenu("Add")
        for text, tool, params, label in self._add_choices():
            self._act(add, text, lambda t=tool, p=params, l=label: self.add_candidate(t, p, l))
        m.addSeparator()
        self._act(m, "Run all", self.run_all, "Ctrl+R")
        self._act(m, "Run selected", self.run_selected, "Ctrl+Shift+R")
        self._act(m, "Injection test on selected (known blobs)", self.inject_selected, "Ctrl+T")
        self._act(m, "Gradient test on selected (known skyglow)", self.gradient_selected, "Ctrl+G")

        m = mb.addMenu("&Regions")
        self._act(m, "Draw protect region (nebulosity) ...", lambda: self.start_region("protect"), "P")
        self._act(m, "Draw include region (clean sky only) ...", lambda: self.start_region("include"))
        self._act(m, "Draw exclude region ...", lambda: self.start_region("exclude"))
        self._act(m, "Clear all regions", self.clear_regions)
        m.addSeparator()
        self.mask_action = self._act(m, "Show masks (sky green, nebula magenta, stars yellow)",
                                     self.grid.set_show_masks, "K", checkable=True)

        m = mb.addMenu("&View")
        group = QActionGroup(self)
        for i, mode in enumerate(MODES):
            a = QAction(MODE_LABELS[mode], self)
            a.setCheckable(True)
            a.setChecked(mode == "corrected")
            a.setShortcut(QKeySequence(f"F{i + 1}"))
            a.triggered.connect(lambda _=False, mo=mode: self.grid.set_mode(mo))
            group.addAction(a)
            m.addAction(a)
        m.addSeparator()
        self._act(m, "Fit", lambda: self.grid.zoom_to(None), "Ctrl+0")
        self._act(m, "100 %", lambda: self.grid.zoom_to(1.0), "Ctrl+1")
        self._act(m, "Synchronized zoom", self.grid.set_sync, "L", checkable=True, checked=True)
        self._act(m, "Focus selected tile", self.grid.set_focus, "F", checkable=True)

    @staticmethod
    def _add_choices():
        return [
            ("Siril sample-based, RBF", "siril", siril.spec_to_dict(siril.SirilSample(interp="rbf")),
             "Siril sample-based (RBF)"),
            ("Siril sample-based, polynomial", "siril", siril.spec_to_dict(siril.SirilSample(interp="poly", degree=2)),
             "Siril sample-based (poly 2)"),
            ("Siril automatic (sample-free)", "siril", siril.spec_to_dict(siril.SirilAuto()), "Siril automatic"),
            ("Siril automatic (Python)", "siril_native", siril.spec_to_dict(siril.SirilAuto()),
             "Siril automatic (Python)"),
            ("GraXpert AI", "graxpert", graxpert.spec_to_dict(graxpert.GraXpertSpec()), "GraXpert AI"),
            ("GraXpert RBF (sample points from sky mask)", "graxpert",
             graxpert.spec_to_dict(graxpert.GraXpertSpec(method="rbf", smoothing=0.1)), "GraXpert RBF"),
            ("AstroLab reference, RBF (masked)", "reference", dict(method="rbf", use_mask=True),
             "AstroLab reference (RBF, masked)"),
            ("AstroLab reference, polynomial", "reference", dict(method="poly", degree=2, use_mask=True),
             "AstroLab reference (poly 2)"),
        ]

    # ---------------------------------------------------------------- slots
    def open_image(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open linear image", "", "Images (*.fit *.fits *.fts *.tif *.tiff)")
        if p:
            self.session.open(p)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.session.open(urls[0].toLocalFile())

    def _on_image(self):
        ws = self.session.ws
        self.sensitivity_slider.setValue(round(ws.mask_params.signal_sigma * 10))
        status = ws.tool_status()
        added = 0
        for tool, params, label in default_candidates(status["siril"][0], status["siril"][2]):
            if status[tool][0]:
                ws.add_candidate(tool, params, label)
                added += 1
        missing = [TOOL_LABELS[t] for t in ("siril", "graxpert") if not status[t][0]]
        extra = f"  Not available: {', '.join(missing)} (install tools/models; see File > Tool locations)." if missing else ""
        warn = ("  Warning: " + "; ".join(ws.masks.warnings)) if ws.masks.warnings else ""
        self.session.message.emit(f"Loaded {ws.name}. Press Ctrl+R to run {added} candidates.{extra}{warn}")
        self.grid.assign_defaults()
        self.setWindowTitle(f"AstroLab {__version__} - {ws.name}")

    def _refresh_list(self):
        keep = self._selected_uid()
        self.list.blockSignals(True)
        self.list.clear()
        for c in self.session.ws.candidates:
            it = QListWidgetItem(f"{c.label}  -  {c.status}" + (f"  ({c.runtime_s:.0f} s)" if c.ok else ""))
            it.setData(Qt.ItemDataRole.UserRole, c.uid)
            it.setForeground(QColor(STATUS_COLOURS.get(c.status, "#ccc")))
            if c.error:
                it.setToolTip(c.error)
            self.list.addItem(it)
            if c.uid == keep:
                it.setSelected(True)
        self.list.blockSignals(False)
        self._show_metrics()

    def _selected_uid(self):
        it = self.list.selectedItems()
        return it[0].data(Qt.ItemDataRole.UserRole) if it else None

    def _selected(self):
        uid = self._selected_uid()
        if uid is None:
            uid = self.grid.selected_key()
        return next((c for c in self.session.ws.candidates if c.uid == uid), None)

    def _show_metrics(self):
        c = self._selected()
        self.metrics.show_candidate(c)
        self.plot.selected = c.uid if c else -1
        self.plot.update()
        self._update_experiment_controls(c)

    def _sensitivity_changed(self, value):
        self.sensitivity_label.setText(f"Nebula threshold: {value / 10:.1f} sigma (right = more nebula)")

    def _update_mask_summary(self):
        masks = self.session.ws.masks
        if masks is not None:
            summary = masks.summary()
            self.mask_summary.setText(f"Sky {summary['sky'] * 100:.1f}% | "
                                      f"nebula {summary['signal'] * 100:.1f}% of valid pixels")

    def _strength_changed(self, value):
        self.strength_label.setText(f"Correction strength: {value}% (selected candidate)")

    def _experiment_busy(self, busy):
        self._busy = busy
        self._update_experiment_controls()

    def _update_experiment_controls(self, candidate=None):
        c = candidate if candidate is not None else self._selected()
        uid = c.uid if c else None
        strength = c.strength if c else None
        if uid != self._strength_uid or strength != self._strength_applied:
            self._strength_uid, self._strength_applied = uid, strength
            self.strength_slider.setValue(round(100 * strength) if strength is not None else 100)
        image_ready = self.session.ws.input is not None and not self._busy
        self.sensitivity_slider.setEnabled(image_ready)
        self.mask_button.setEnabled(image_ready)
        can_run = image_ready and c is not None and c.tool != "import" and c.status != "running"
        self.strength_slider.setEnabled(can_run)
        self.strength_button.setEnabled(can_run)

    def apply_sensitivity(self):
        ws = self.session.ws
        if ws.input is None:
            return
        self.mask_action.setChecked(True)
        params = replace(ws.mask_params, signal_sigma=self.sensitivity_slider.value() / 10)
        self.session.set_regions(list(ws.regions), params)

    def apply_strength(self):
        c = self._selected()
        if c is not None and c.tool != "import" and c.status != "running":
            self.session.run_with_strength(c, self.strength_slider.value() / 100)

    def _pick_candidate(self, uid):
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == uid:
                self.list.setCurrentRow(i)

    def add_candidate(self, tool, params, label):
        if self.session.ws.input is not None:
            self.session.ws.add_candidate(tool, dict(params), label)

    def run_all(self):
        if self.session.ws.input is not None:
            self.session.run_all()

    def run_selected(self):
        c = self._selected()
        if c:
            if c.status == "running":
                self.session.message.emit(f"{c.label} is already running.")
            else:
                self.session.run(c)

    def cancel_selected(self):
        c = self._selected()
        if c:
            self.session.ws.cancel(c)

    def remove_selected(self):
        c = self._selected()
        if c:
            self.session.ws.remove_candidate(c)

    def edit_selected(self):
        c = self._selected()
        if c is None or c.tool == "import":
            return
        d = ParamDialog(f"Parameters: {c.label}", c.tool, {"label": c.label, **c.params}, self)
        if d.exec():
            vals = d.values()
            c.label = vals.pop("label") or c.label
            c.params.update(vals)
            c.status = "pending"
            self.session.ws.emit("candidates", None)

    def inject_selected(self):
        if self._busy:
            self.session.message.emit("Wait for current jobs to finish before running the injection test.")
            return
        c = self._selected()
        if c is None or not c.ok:
            QMessageBox.information(self, "Injection test", "Run the candidate first.")
            return
        self.session.run_injection(c)

    def gradient_selected(self):
        if self._busy:
            self.session.message.emit("Wait for current jobs to finish before running the gradient test.")
            return
        c = self._selected()
        if c is None or not c.ok:
            QMessageBox.information(self, "Gradient test", "Run the candidate first.")
            return
        self.session.run_gradient_test(c)

    def import_result(self):
        if self.session.ws.input is None:
            return
        p, _ = QFileDialog.getOpenFileName(self, "Import processed result (same size as the input)", "",
                                           "Images (*.fit *.fits *.fts *.tif *.tiff)")
        if p:
            self.session.submit(self.session.ws.import_result, p)

    def export_selected(self):
        c = self._selected()
        if c is None or not c.ok:
            QMessageBox.information(self, "Export", "Select a finished candidate.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Export folder")
        if folder:
            self.session.submit(self.session.ws.export, c, folder,
                                on_done=lambda r: self.session.message.emit(f"Exported {r['image']}"))

    def edit_settings(self):
        d = SettingsDialog(self)
        if d.exec():
            ws = self.session.ws
            for name, e in d.edits.items():
                if e.text():
                    settings.set_tool_path(name, e.text())
            ws.siril = SirilAdapter(d.edits["siril"].text() or None)
            ws.graxpert = GraXpertAdapter(d.edits["graxpert"].text() or None)
            self.session.message.emit("Tool locations saved.")

    def _region_finished(self, kind, pts):
        ws = self.session.ws
        self.session.set_regions(list(ws.regions) + [masks_mod.Region(kind, pts)])

    def start_region(self, kind):
        if self._busy:
            self.session.message.emit("Wait for current jobs to finish before drawing a region.")
        else:
            self.grid.start_drawing(kind)

    def send_to_siril(self):
        c = self._selected()
        if self.siril is None or c is None or not c.ok:
            QMessageBox.information(self, "Send to Siril", "Select a finished candidate (AstroLab started from Siril).")
            return
        self.session.submit(self.siril.send, c.output, f"AstroLab: {c.label}",
                            on_done=lambda _: self.session.message.emit(f"Sent {c.label} to Siril (undo available)."))

    def attach_siril(self):
        from .. import siril_bridge
        self.siril = siril_bridge.SirilBridge()
        self.send_action.setEnabled(True)
        self.session.open_array(self.siril.get_image(), "Siril image")

    def clear_regions(self):
        if self._busy:
            self.session.message.emit("Wait for current jobs to finish before clearing regions.")
        else:
            self.session.set_regions([])


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication(["astrolab"])
    app.setStyle("Fusion")
    session = UiSession()
    win = MainWindow(session)
    win.show()
    for a in argv:
        if a == "--demo":
            session.open_demo()
        elif a == "--siril":
            try:
                win.attach_siril()
            except Exception as e:  # noqa: BLE001
                QMessageBox.critical(win, "Siril", f"Could not connect to Siril: {e}")
        elif os.path.isfile(a):
            session.open(a)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
