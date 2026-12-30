# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""AstroLab main window: the linear processing workflow as a row of steps.

Every step shows its own left panel, centre view and right panel.  Background extraction (the
candidate list, 2x2 comparison, metrics and trade-off plot) is one of the steps; the chosen
candidate is handed to colour calibration and onwards to StretchLab.
"""
from __future__ import annotations

import json
import math
import os
import sys
import uuid
from dataclasses import replace

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QKeySequence
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QDockWidget, QFileDialog, QFormLayout,
                               QAbstractSpinBox, QComboBox, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QSplitter, QStackedWidget, QTextEdit, QToolBar,
                               QToolButton, QVBoxLayout, QWidget)

from .. import __version__, labs, settings, workflow
from .. import masks as masks_mod
from ..adapters import graxpert, nox, rcastro, siril
from ..adapters.graxpert import GraXpertAdapter
from ..adapters.siril import SirilAdapter
from ..workspace import TOOL_LABELS, default_candidates
from . import steps, style
from .labpage import LabPage
from .panels import MetricsPanel, ParamDialog, TradeoffPlot
from .session import MODE_LABELS, MODES, UiSession
from .views import CompareGrid

STATUS_COLOURS = {"done": "#7ddc8c", "running": "#e8b84a", "failed": "#f07a70", "pending": "#aaaaaa",
                  "cancelled": "#aaaaaa"}


def _validate_comparison(value):
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError("unsupported comparison settings")
    candidates = value.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("candidate settings must be a list")
    ids = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("invalid candidate settings")
        ident, tool, label = candidate.get("id"), candidate.get("tool"), candidate.get("label")
        strength, enabled = candidate.get("strength"), candidate.get("enabled")
        if (not isinstance(ident, str) or not ident or ident == "original" or ident in ids
                or tool not in ("siril", "siril_native", "graxpert", "nox", "reference")
                or not isinstance(label, str) or not label or not isinstance(candidate.get("params"), dict)
                or not isinstance(enabled, bool) or isinstance(strength, bool)
                or not isinstance(strength, (int, float)) or not math.isfinite(strength)
                or not 0 <= strength <= 1):
            raise ValueError("invalid candidate settings")
        ids.add(ident)
    presets = value.get("presets", [])
    if not isinstance(presets, list) or any(not isinstance(p, str) for p in presets):
        raise ValueError("invalid preset list")
    viewports, mode, sigma = value.get("viewports"), value.get("mode"), value.get("signal_sigma")
    if (not isinstance(viewports, list) or len(viewports) != 4
            or any(not isinstance(slot, str) or (slot != "original" and slot not in ids) for slot in viewports)
            or mode not in MODES or isinstance(sigma, bool)
            or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or not 0.5 <= sigma <= 4.0):
        raise ValueError("invalid viewport or mask settings")
    return value


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tool locations")
        self.setMinimumWidth(560)
        form = QFormLayout(self)
        self.edits = {}
        cfg = settings.load().get("tools", {})
        roots = siril.scripts_roots
        folders = ("siril_scripts", "cc_models")
        for name, label, detect in (("siril", "siril-cli", siril.locate), ("graxpert", "GraXpert", graxpert.locate),
                                    ("stretchlab", "StretchLab launcher", workflow.find_stretchlab),
                                    ("rcastro", "rc-astro CLI (RC-Astro)", rcastro.locate),
                                    ("siril_scripts", "siril-scripts folder", lambda: next(iter(roots()), None)),
                                    ("cc_models", "Cosmic Clarity models folder",
                                     lambda: siril.cc_models_dir("sharpen") or siril.cc_models_dir("denoise"))):
            row = QHBoxLayout()
            e = QLineEdit(cfg.get(name) or detect() or "")
            b = QPushButton("Browse ...")
            b.clicked.connect(lambda _=False, e=e, d=name in folders: self._browse(e, d))
            row.addWidget(e, 1)
            row.addWidget(b)
            form.addRow(label, row)
            self.edits[name] = e
        note = QLabel("Environment variables ASTROLAB_SIRIL / ASTROLAB_GRAXPERT / ASTROLAB_STRETCHLAB / "
                      "ASTROLAB_RCASTRO / ASTROLAB_SIRIL_SCRIPTS / ASTROLAB_CC_MODELS take precedence. The "
                      "StretchLab launcher is run_stretchlab.bat (Windows) or run_stretchlab.sh (macOS). The "
                      "siril-scripts folder is Siril's local copy of the script repository (Scripts > Get "
                      "scripts); background extraction runs VeraLux_Nox.py from it, and the deconvolution and "
                      "noise labs run GraXpert-AI.py, SyQon_Studio_Complete.py, CosmicClarity_Native.py and "
                      "VeraLux_Silentium.py. The star-removal lab runs SyQon_Studio_Complete.py, RC-Astro SXT, "
                      "and StarNet++ through Siril (configure StarNet's CLI in Siril's preferences). The Cosmic "
                      "Clarity models folder holds its AI4 models (found automatically in the script's own "
                      "folder or SetiAstroSuite Pro's).")
        note.setWordWrap(True)
        note.setStyleSheet("color:#999")
        form.addRow(note)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _browse(self, edit, folder=False):
        if folder:
            p = QFileDialog.getExistingDirectory(self, "Select folder", edit.text() or "")
        else:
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
        self._restoring = True
        self._tool_status = self.session.ws.tool_status()
        self._settings_error = ""
        try:
            saved = settings.load(strict=True).get("comparison")
            self._comparison = (self._with_new_presets(_validate_comparison(saved)) if saved is not None
                                else self._default_comparison())
        except (OSError, ValueError) as e:
            self._settings_error = f"Could not restore comparison settings: {e}. Default candidates are unchecked."
            self._comparison = self._default_comparison(enable_defaults=False)
        self.workflow_settings = self._load_workflow_settings()
        session.auto_crop = self.workflow_settings.get("auto_crop", True)
        session.crop_margin = self.workflow_settings.get("crop_margin", 0)
        self.step = "bge"
        self.setWindowTitle(f"AstroLab {__version__} - linear workflow")
        self.resize(1700, 1000)
        self.grid = CompareGrid(session)
        self.coord_label = QLabel("")
        self.busy_label = QLabel("")
        self._build_docks()
        self._build_pages()
        self._build_menus()
        self._build_step_bar()
        self.statusBar().showMessage("Open a linear RGB image (Ctrl+O) or try the synthetic demo (Ctrl+Shift+D).")
        self.statusBar().addPermanentWidget(self.coord_label)
        self.statusBar().addPermanentWidget(self.busy_label)
        session.message.connect(self.statusBar().showMessage)
        session.busy.connect(lambda b: self.busy_label.setText("working ..." if b else ""))
        session.busy.connect(self._experiment_busy)
        session.imageChanged.connect(self._on_image)
        session.masksChanged.connect(self._update_mask_summary)
        session.masksChanged.connect(self._save_comparison)
        session.candidatesChanged.connect(self._refresh_list)
        session.candidateUpdated.connect(lambda _: self._show_metrics())
        session.pipelineChanged.connect(self._on_pipeline)
        self.grid.selectionChanged.connect(self._viewport_selected)
        self.grid.assignmentChanged.connect(self._save_comparison)
        self.grid.modeChanged.connect(self._sync_mode_actions)
        self.grid.modeChanged.connect(self._save_comparison)
        self.grid.hovered.connect(self.show_coords)
        self.grid.regionFinished.connect(self._region_finished)
        self.setAcceptDrops(True)
        QApplication.instance().installEventFilter(self)
        self._restore_comparison()
        self._restoring = False
        self._update_experiment_controls()
        self.goto("bge")
        self.resizeDocks([self.left_dock, self.right_dock], [380, 460], Qt.Orientation.Horizontal)
        if self._settings_error:
            self.session.message.emit(self._settings_error)

    def show_coords(self, x, y):
        self.coord_label.setText(f"x {x:.0f}  y {y:.0f}")

    # -------------------------------------------------------------- workflow
    def _load_workflow_settings(self) -> dict:
        try:
            saved = settings.load(strict=True).get("workflow")
        except (OSError, ValueError):
            return {}
        if not isinstance(saved, dict) or saved.get("version") != 1:
            return {}
        out = {"version": 1}
        if isinstance(saved.get("auto_crop"), bool):
            out["auto_crop"] = saved["auto_crop"]
        margin = saved.get("crop_margin")
        if isinstance(margin, int) and not isinstance(margin, bool) and 0 <= margin <= 500:
            out["crop_margin"] = margin
        if isinstance(saved.get("spcc"), dict):
            out["spcc"] = saved["spcc"]
        if isinstance(saved.get("labs"), dict):
            out["labs"] = saved["labs"]
        return out

    def _restore_labs(self):
        saved = self.workflow_settings.get("labs") or {}
        limits = saved.get("limits")
        if isinstance(limits, dict):
            for lane in labs.LANES:
                n = limits.get(lane)
                if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 8:
                    self.session.lab_queue.set_limit(lane, n)
        for key in labs.STEPS:
            if key in saved:
                self.session.labs[key].load_state(saved[key])

    def _labs_settings(self) -> dict:
        return {**{key: self.pages[key].settings() for key in labs.STEPS},
                "limits": dict(self.session.lab_queue.limits)}

    def save_workflow_settings(self, *_):
        if self._restoring or not hasattr(self, "pages"):
            return
        value = {"version": 1, **self.pages["crop"].settings(), "spcc": self.pages["color"].settings(),
                 "labs": self._labs_settings()}
        if value == self.workflow_settings:
            return
        self.workflow_settings = value
        try:
            settings.set_section("workflow", value)
        except (OSError, TypeError, ValueError) as e:
            self.session.message.emit(f"Could not save workflow settings: {e}")

    def stretchlab_launcher(self):
        return workflow.find_stretchlab(settings.tool_path("stretchlab"))

    def _build_pages(self):
        self._restore_labs()
        self.pages = {"crop": steps.CropPage(self.session, self),
                      "color": steps.ColourPage(self.session, self, self.workflow_settings.get("spcc")),
                      "deconv": LabPage(self.session, self, "deconv"),
                      "denoise": LabPage(self.session, self, "denoise"),
                      "stars": LabPage(self.session, self, "stars"),
                      "stretch": steps.StretchPage(self.session, self)}
        self._page_index = {}
        for key in workflow.STEP_KEYS:
            if key == "bge":
                left, center, right = self.bge_left, self.grid, self.bge_right
            else:
                page = self.pages[key]
                left, center, right = page.left, page.center, page.right
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setFrameShape(QFrame.Shape.NoFrame)
                scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                scroll.setWidget(left)
                left = scroll
            for w in (left, right):
                w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self._page_index[key] = self.left_stack.addWidget(left)
            self.center_stack.addWidget(center)
            self.right_stack.addWidget(right)

    def _build_step_bar(self):
        bar = QToolBar("Workflow", self)
        bar.setObjectName("workflow")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.toggleViewAction().setEnabled(False)
        self.step_buttons = {}
        for i, s in enumerate(workflow.STEPS):
            if i:
                arrow = QLabel("\u203a")
                arrow.setObjectName("stepArrow")
                bar.addWidget(arrow)
            b = QToolButton()
            b.setProperty("step", True)
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            b.setToolTip(f"{s.title}: {s.subtitle} (Alt+{i + 1})\n\n{s.why}")
            b.clicked.connect(lambda _=False, k=s.key: self.goto(k))
            bar.addWidget(b)
            self.step_buttons[s.key] = b
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)
        self.step_bar = bar
        self._update_step_bar()

    def _update_step_bar(self):
        p = self.session.pipeline
        for i, s in enumerate(workflow.STEPS):
            b = self.step_buttons[s.key]
            state = p.state(s.key)
            mark = {"done": " \u2713", "skipped": " \u2013"}.get(state, "")
            b.setText(f"{i + 1}  {s.title}{mark}")
            b.setChecked(s.key == self.step)
            if b.property("state") != state:
                b.setProperty("state", state)
                b.style().unpolish(b)
                b.style().polish(b)

    def goto(self, key: str):
        if key not in workflow.STEP_KEYS:
            return
        if key != "bge":
            self.grid.set_show_original(False)
            self.grid.cancel_drawing()
        self.step = key
        idx = self._page_index[key]
        self.left_stack.setCurrentIndex(idx)
        self.center_stack.setCurrentIndex(idx)
        self.right_stack.setCurrentIndex(idx)
        if key == "bge":
            self.left_dock.setWindowTitle("Candidates")
            self.right_dock.setWindowTitle("Metrics")
        else:
            page = self.pages[key]
            self.left_dock.setWindowTitle(page.left_title)
            self.right_dock.setWindowTitle(page.right_title)
            page.refresh()
        for a in self.bge_actions:
            a.setEnabled(key == "bge")
        self.send_action.setEnabled(key == "bge" and self.siril is not None)
        self.step_actions[key].setChecked(True)
        self._update_step_bar()

    def goto_offset(self, delta: int):
        i = workflow.STEP_KEYS.index(self.step) + delta
        if 0 <= i < len(workflow.STEP_KEYS):
            self.goto(workflow.STEP_KEYS[i])

    def _on_pipeline(self, reason: str):
        p = self.session.pipeline
        if reason == "opened":
            self.goto("bge" if p.output("crop") is not None else "crop")
        elif reason == "crop":
            self.goto("bge")
        elif reason == "bge" and p.output("bge") is not None and self.step == "bge":
            self.goto("color")
        else:
            self.goto(self.step)
        self._refresh_list()

    def accept_selected(self):
        c = self._selected()
        if c is None or not c.ok:
            self.session.message.emit("Select a finished candidate to use for the next step.")
            return
        self.session.accept_candidate(c)

    def eventFilter(self, obj, event):
        if obj is self and event.type() in (QEvent.Type.WindowDeactivate, QEvent.Type.Hide):
            self.grid.set_show_original(False)
        if (event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
                and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up, Qt.Key.Key_PageUp,
                                    Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_PageDown)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and isinstance(obj, QWidget) and obj.window() is self
                and self.step in ("bge", *labs.STEPS)):
            page = self.pages[self.step] if self.step != "bge" else None
            viewer = page.viewer if page is not None else self.grid
            candidate_list = page.list if page is not None else self.list
            focus = QApplication.focusWidget()
            if (viewer.focus and not (viewer.picking if page is not None else viewer.drawing)
                    and focus is not None
                    and not isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit,
                                               QAbstractSpinBox, QComboBox))
                    and (focus is viewer or viewer.isAncestorOf(focus)
                         or focus is candidate_list or candidate_list.isAncestorOf(focus))):
                if event.type() == QEvent.Type.KeyPress:
                    backwards = event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up, Qt.Key.Key_PageUp)
                    self._navigate_focus_candidate(-1 if backwards else 1)
                return True
        if (event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
                and event.key() in ((Qt.Key.Key_B, Qt.Key.Key_F, Qt.Key.Key_F1, Qt.Key.Key_F2)
                                    if self.step == "stars" else (Qt.Key.Key_B, Qt.Key.Key_F))
                and self.step in labs.STEPS
                and isinstance(obj, QWidget) and obj.window() is self):
            focus = QApplication.focusWidget()
            if (isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox))
                    or (isinstance(focus, QComboBox) and focus.isEditable())
                    or event.modifiers() != Qt.KeyboardModifier.NoModifier):
                return False
            viewer = self.pages[self.step].viewer
            if viewer.picking:
                return False
            if event.type() == QEvent.Type.KeyPress and not event.isAutoRepeat():
                if event.key() == Qt.Key.Key_B:
                    viewer.set_show_original(not viewer.show_original)
                elif event.key() == Qt.Key.Key_F:
                    viewer.set_focus(not viewer.focus)
                else:
                    viewer.set_mode("starless" if event.key() == Qt.Key.Key_F1 else "stars")
            return True
        if (event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
                and event.key() == Qt.Key.Key_B and isinstance(obj, QWidget) and obj.window() is self):
            if event.type() == QEvent.Type.KeyRelease and self.grid.show_original:
                if not event.isAutoRepeat():
                    self.grid.set_show_original(False)
                return True
            focus = QApplication.focusWidget()
            if (isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox))
                    or (isinstance(focus, QComboBox) and focus.isEditable())):
                return False
            if (event.modifiers() != Qt.KeyboardModifier.NoModifier or self.grid.mode != "corrected"
                    or self.step != "bge"):
                return False
            if not event.isAutoRepeat():
                self.grid.set_show_original(event.type() == QEvent.Type.KeyPress)
            return True
        return super().eventFilter(obj, event)

    def _navigate_focus_candidate(self, delta: int):
        page = self.pages[self.step] if self.step != "bge" else None
        candidates = page.lab.candidates if page is not None else self.session.ws.candidates
        keys = [c.uid for c in candidates if (c.compare if page is not None else c.enabled)]
        if not keys:
            self.session.message.emit("No candidates are checked.")
            return
        viewer = page.viewer if page is not None else self.grid
        current = viewer.slots[viewer.active] if page is not None else viewer.selected_key()
        index = keys.index(current) if current in keys else (-1 if delta > 0 else 0)
        key = keys[(index + delta) % len(keys)]
        if page is not None:
            viewer.assign_active(key)
        else:
            viewer.set_show_original(False)
            viewer.assign_selected(key)

    def closeEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        self.grid.set_show_original(False)
        self.session.shutdown_labs()
        super().closeEvent(event)

    # --------------------------------------------------------------- layout
    def _build_docks(self):
        left = QWidget()
        lay = QVBoxLayout(left)
        self.list = QListWidget()
        self.list.itemSelectionChanged.connect(self._candidate_selection_changed)
        self.list.itemChanged.connect(self._candidate_checked)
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
        hint = QLabel("Check candidates to run; double-click to show in the selected tile. Hold B for original.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        lay.addWidget(hint)
        self.accept_button = QPushButton("Use selected result \u2192 Colour")
        self.accept_button.setObjectName("primary")
        self.accept_button.setToolTip("Hand the selected candidate to colour calibration (Ctrl+Return).")
        self.accept_button.clicked.connect(self.accept_selected)
        lay.addWidget(self.accept_button)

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
        self.bge_left = left

        self.left_stack = QStackedWidget()
        self.left_dock = QDockWidget("Candidates", self)
        self.left_dock.setObjectName("leftDock")
        self.left_dock.setWidget(self.left_stack)
        self.left_dock.setMinimumWidth(330)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.left_dock)

        right = QSplitter(Qt.Orientation.Vertical)
        self.plot = TradeoffPlot(self.session)
        self.plot.picked.connect(self._pick_candidate)
        self.metrics = MetricsPanel()
        right.addWidget(self.plot)
        right.addWidget(self.metrics)
        right.setSizes([230, 700])
        self.bge_right = right
        self.right_stack = QStackedWidget()
        self.right_dock = QDockWidget("Metrics", self)
        self.right_dock.setObjectName("rightDock")
        self.right_dock.setWidget(self.right_stack)
        self.right_dock.setMinimumWidth(430)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.right_dock)
        self.center_stack = QStackedWidget()
        self.setCentralWidget(self.center_stack)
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
        imp = self._act(m, "Import processed background result ...", self.import_result, "Ctrl+I")
        exp = self._act(m, "Export selected background result ...", self.export_selected, "Ctrl+E")
        self.send_action = self._act(m, "Send selected result to Siril", self.send_to_siril, "Ctrl+Shift+S")
        self.send_action.setEnabled(False)
        m.addSeparator()
        self._act(m, "Tool locations ...", self.edit_settings)
        self._act(m, "Quit", self.close, "Ctrl+Q")

        m = mb.addMenu("&Workflow")
        group = QActionGroup(self)
        self.step_actions = {}
        for i, s in enumerate(workflow.STEPS):
            a = QAction(f"{i + 1}. {s.title} \u2014 {s.subtitle}", self)
            a.setCheckable(True)
            a.setShortcut(QKeySequence(f"Alt+{i + 1}"))
            a.triggered.connect(lambda _=False, k=s.key: self.goto(k))
            group.addAction(a)
            m.addAction(a)
            self.step_actions[s.key] = a
        m.addSeparator()
        self._act(m, "Previous step", lambda: self.goto_offset(-1), "Ctrl+PgUp")
        self._act(m, "Next step", lambda: self.goto_offset(1), "Ctrl+PgDown")
        m.addSeparator()
        accept = self._act(m, "Use selected background result for colour calibration", self.accept_selected,
                           "Ctrl+Return")
        self.bge_actions = [accept, imp, exp]

        m = mb.addMenu("&Candidates")
        self.bge_menus = [m]
        self.bge_actions.append(m.menuAction())
        add = m.addMenu("Add")
        for text, tool, params, label in self._add_choices():
            self._act(add, text, lambda t=tool, p=params, l=label: self.add_candidate(t, p, l))
        m.addSeparator()
        self._act(m, "Run all", self.run_all, "Ctrl+R")
        self._act(m, "Run selected", self.run_selected, "Ctrl+Shift+R")
        self._act(m, "Injection test on selected (known blobs)", self.inject_selected, "Ctrl+T")
        self._act(m, "Gradient test on selected (known skyglow)", self.gradient_selected, "Ctrl+G")

        m = mb.addMenu("&Regions")
        self.bge_menus.append(m)
        self.bge_actions.append(m.menuAction())
        self._act(m, "Draw protect region (nebulosity) ...", lambda: self.start_region("protect"), "P")
        self._act(m, "Draw include region (clean sky only) ...", lambda: self.start_region("include"))
        self._act(m, "Draw exclude region ...", lambda: self.start_region("exclude"))
        self._act(m, "Clear all regions", self.clear_regions)
        m.addSeparator()
        self.mask_action = self._act(m, "Show masks (sky green, nebula magenta, stars yellow)",
                                     self.grid.set_show_masks, "K", checkable=True)

        m = mb.addMenu("&View")
        group = QActionGroup(self)
        self.mode_actions = {}
        for i, mode in enumerate(MODES):
            a = QAction(MODE_LABELS[mode], self)
            a.setCheckable(True)
            a.setChecked(mode == "corrected")
            a.setShortcut(QKeySequence(f"F{i + 1}"))
            a.triggered.connect(lambda _=False, mo=mode: self.grid.set_mode(mo))
            group.addAction(a)
            m.addAction(a)
            self.mode_actions[mode] = a
        self.bge_actions += [*self.mode_actions.values(), self.mask_action]
        m.addSeparator()
        self._act(m, "Fit", self.zoom_fit, "Ctrl+0")
        self._act(m, "100 %", lambda: self.zoom_to(1.0), "Ctrl+1")
        sync = self._act(m, "Synchronized zoom", self.grid.set_sync, "L", checkable=True, checked=True)
        self.focus_action = self._act(m, "Focus selected tile", self.grid.set_focus, "F", checkable=True)
        self.bge_actions += [sync, self.focus_action]
        m.addSeparator()
        m.addAction(self.left_dock.toggleViewAction())
        m.addAction(self.right_dock.toggleViewAction())
        for menu in self.bge_menus:
            for a in menu.actions():
                if a.menu() is not None:
                    self.bge_actions += a.menu().actions()
                elif not a.isSeparator():
                    self.bge_actions.append(a)

    def zoom_fit(self):
        self.zoom_to(None)

    def zoom_to(self, scale):
        if self.step == "bge":
            self.grid.zoom_to(scale)
        else:
            self.pages[self.step].viewer.zoom_to(scale)

    def _sync_mode_actions(self):
        self.mode_actions[self.grid.mode].setChecked(True)

    @staticmethod
    def _add_choices():
        return [
            ("Siril sample-based, RBF", "siril", siril.spec_to_dict(siril.SirilSample(interp="rbf")),
             "Siril sample-based (RBF)"),
            ("Siril sample-based, polynomial degree 2", "siril",
             siril.spec_to_dict(siril.SirilSample(interp="poly", degree=2)), "Siril sample-based (poly 2)"),
            ("Siril sample-based, polynomial degree 3", "siril",
             siril.spec_to_dict(siril.SirilSample(interp="poly", degree=3)), "Siril sample-based (poly 3)"),
            ("Siril automatic (sample-free)", "siril", siril.spec_to_dict(siril.SirilAuto()), "Siril automatic"),
            ("Siril automatic (Python)", "siril_native", siril.spec_to_dict(siril.SirilAuto()),
             "Siril automatic (Python)"),
            ("GraXpert AI", "graxpert", graxpert.spec_to_dict(graxpert.GraXpertSpec()), "GraXpert AI"),
            ("GraXpert RBF (sample points from sky mask)", "graxpert",
             graxpert.spec_to_dict(graxpert.GraXpertSpec(method="rbf", smoothing=0.1)), "GraXpert RBF"),
            ("VeraLux Nox (auto-calculate)", "nox", nox.spec_to_dict(nox.NoxSpec()), "VeraLux Nox"),
            ("AstroLab reference, RBF (masked)", "reference", dict(method="rbf", use_mask=True),
             "AstroLab reference (RBF, masked)"),
            ("AstroLab reference, polynomial degree 2", "reference", dict(method="poly", degree=2, use_mask=True),
             "AstroLab reference (poly 2)"),
            ("AstroLab reference, polynomial degree 3", "reference", dict(method="poly", degree=3, use_mask=True),
             "AstroLab reference (poly 3)"),
        ]

    @staticmethod
    def _preset_key(tool, params):
        return f"{tool}:{json.dumps(params, sort_keys=True)}"

    def _with_new_presets(self, comparison):
        """Append presets added since the settings were saved, unchecked, without touching the user's list."""
        known = set(comparison.get("presets", ()))
        present = {self._preset_key(c["tool"], c["params"]) for c in comparison["candidates"]}
        added = [{"id": uuid.uuid4().hex, "tool": tool, "params": dict(params), "label": label,
                  "enabled": False, "strength": 1.0}
                 for _, tool, params, label in self._add_choices()
                 if self._preset_key(tool, params) not in known | present]
        return {**comparison, "candidates": comparison["candidates"] + added}

    def _default_comparison(self, enable_defaults=True):
        status = self._tool_status
        defaults = [(tool, params) for tool, params, _ in
                    default_candidates(status["siril"][0], status["siril"][2])]
        candidates = []
        for _, tool, params, label in self._add_choices():
            enabled = enable_defaults and status[tool][0] and (tool, params) in defaults
            candidates.append({"id": uuid.uuid4().hex, "tool": tool, "params": dict(params),
                               "label": label, "enabled": enabled, "strength": 1.0})
        ids = [c["id"] for c in candidates if c["enabled"]][:3]
        viewports = (["original"] + ids + ["original"] * 4)[:4]
        return {"version": 1, "candidates": candidates, "viewports": viewports,
                "mode": "corrected", "signal_sigma": 2.0, "presets": self._preset_keys()}

    def _preset_keys(self):
        return [self._preset_key(tool, params) for _, tool, params, _ in self._add_choices()]

    def _restore_comparison(self):
        ws = self.session.ws
        self._restoring = True
        try:
            with ws.lock:
                ws.candidates = []
                ws.mask_params = replace(ws.mask_params, signal_sigma=self._comparison["signal_sigma"])
                for entry in self._comparison["candidates"]:
                    c = ws.add_candidate(entry["tool"], entry["params"], entry["label"])
                    c.settings_id = entry["id"]
                    c.enabled = entry["enabled"]
                    c.strength = entry["strength"]
            self.grid.refresh_candidates()
            keys = {c.settings_id: c.uid for c in ws.candidates}
            for tile, ident in zip(self.grid.tiles, self._comparison["viewports"]):
                tile.assign(keys.get(ident, 0))
            self.grid.set_mode(self._comparison["mode"])
            self._refresh_list()
            self.sensitivity_slider.setValue(round(ws.mask_params.signal_sigma * 10))
        finally:
            self._restoring = False

    def _save_comparison(self, *_):
        if self._restoring:
            return
        ws = self.session.ws
        candidates = [c for c in ws.candidates if c.tool != "import"]
        keys = {c.uid: c.settings_id for c in candidates}
        self._comparison = {
            "version": 1,
            "candidates": [{"id": c.settings_id, "tool": c.tool, "params": dict(c.params), "label": c.label,
                            "enabled": c.enabled, "strength": c.strength} for c in candidates],
            "viewports": [keys.get(tile.view.key, "original") for tile in self.grid.tiles],
            "mode": self.grid.mode,
            "signal_sigma": ws.mask_params.signal_sigma,
            "presets": self._preset_keys(),
        }
        try:
            settings.set_comparison(self._comparison)
        except (OSError, TypeError, ValueError) as e:
            self.session.message.emit(f"Could not save comparison settings: {e}")

    def _candidate_checked(self, item):
        c = next((c for c in self.session.ws.candidates if c.uid == item.data(Qt.ItemDataRole.UserRole)), None)
        if c is not None and c.tool != "import":
            c.enabled = item.checkState() == Qt.CheckState.Checked
            self._save_comparison()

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
        self._tool_status = ws.tool_status()
        self._restore_comparison()
        if ws.input is None:
            self.setWindowTitle(f"AstroLab {__version__} - {self.session.pipeline.original.name}"
                                if self.session.pipeline.original is not None else f"AstroLab {__version__}")
            return
        selected = sum(c.enabled for c in ws.candidates)
        missing = [TOOL_LABELS[t] for t in ("siril", "graxpert") if not self._tool_status[t][0]]
        extra = f"  Not available: {', '.join(missing)} (install tools/models; see File > Tool locations)." if missing else ""
        warn = ("  Warning: " + "; ".join(ws.masks.warnings)) if ws.masks.warnings else ""
        self.session.message.emit(f"Loaded {ws.name}. Running {selected} checked candidates.{extra}{warn}")
        self.setWindowTitle(f"AstroLab {__version__} - {ws.name}")
        self.session.run_all()

    def _refresh_list(self):
        keep = self._selected_uid()
        bge = self.session.pipeline.output("bge")
        used = bge.meta.get("uid") if bge is not None and not bge.skipped else None
        self.list.blockSignals(True)
        self.list.clear()
        for c in self.session.ws.candidates:
            text = f"{c.label}  -  {c.status}" + (f"  ({c.runtime_s:.0f} s)" if c.ok else "")
            if c.uid == used:
                text += "  \u2192 used for colour"
            it = QListWidgetItem(text)
            if c.uid == used:
                font = QFont(it.font())
                font.setBold(True)
                it.setFont(font)
            it.setData(Qt.ItemDataRole.UserRole, c.uid)
            if c.tool != "import":
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked if c.enabled else Qt.CheckState.Unchecked)
            it.setForeground(QColor(STATUS_COLOURS.get(c.status, "#ccc")))
            if c.error:
                it.setToolTip(c.error)
            elif c.tool in self._tool_status and not self._tool_status[c.tool][0]:
                it.setToolTip(self._tool_status[c.tool][1])
            self.list.addItem(it)
            if c.uid == keep:
                it.setSelected(True)
        self.list.blockSignals(False)
        if self._selected_uid() is not None:
            self.grid.select_candidate(self._selected_uid())
        else:
            self._viewport_selected(self.grid.selected)
        self._show_metrics()

    def _selected_uid(self):
        it = self.list.selectedItems()
        return it[0].data(Qt.ItemDataRole.UserRole) if it else None

    def _selected(self):
        uid = self._selected_uid()
        return next((c for c in self.session.ws.candidates if c.uid == uid), None)

    def _candidate_selection_changed(self):
        uid = self._selected_uid()
        if uid is None:
            self.grid.select(-1)
        else:
            self.grid.select_candidate(uid)
        self._show_metrics()

    def _viewport_selected(self, _):
        self.focus_action.setChecked(self.grid.focus)
        uid = self.grid.selected_key()
        if uid is None:
            self._show_metrics()
            return
        self.list.blockSignals(True)
        self.list.setCurrentRow(-1)
        self._pick_candidate(uid)
        self.list.blockSignals(False)
        self._show_metrics()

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
            self._save_comparison()

    def _pick_candidate(self, uid):
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == uid:
                self.list.setCurrentRow(i)

    def add_candidate(self, tool, params, label):
        self.session.ws.add_candidate(tool, dict(params), label)
        self.grid.refresh_candidates()
        self._save_comparison()

    def run_all(self):
        if self.session.ws.input is not None:
            if not any(c.enabled for c in self.session.ws.candidates):
                self.session.message.emit("No candidates are checked.")
                return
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
            self.session.cancel(c)

    def remove_selected(self):
        c = self._selected()
        if c:
            if c.status == "running":
                self.session.message.emit(f"Wait for {c.label} to finish before removing it.")
                return
            self.session.ws.remove_candidate(c)
            self._save_comparison()

    def edit_selected(self):
        c = self._selected()
        if c is None or c.tool == "import":
            return
        if c.status == "running":
            self.session.message.emit(f"Wait for {c.label} to finish before editing it.")
            return
        d = ParamDialog(f"Parameters: {c.label}", c.tool, {"label": c.label, **c.params}, self)
        if d.exec():
            vals = d.values()
            c.label = vals.pop("label") or c.label
            c.params.update(vals)
            c.status = "pending"
            self.session.ws.emit("candidates", None)
            self._save_comparison()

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
            self.session.set_rcastro(settings.tool_path("rcastro") or d.edits["rcastro"].text() or None)
            for key in labs.STEPS:
                self.pages[key]._licence.clear()
            self._tool_status = ws.tool_status()
            self._refresh_list()
            self.pages["color"]._lists_loaded = False
            self.goto(self.step)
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
    style.apply_theme(app)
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
