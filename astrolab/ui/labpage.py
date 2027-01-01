# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Comparison labs for deconvolution, noise reduction and star removal (GUI).

The left panel holds the candidate list, the selected candidate's parameters, the preview region
and the run queue; the centre shows 1-4 synchronised views (slots A-D) or one view switched between
slots with the keys 1-4 and Space; the right panel shows the metrics of every finished candidate.
"""
from __future__ import annotations

import html
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFontDatabase, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPlainTextEdit,
                               QPushButton, QSpinBox, QSplitter, QTextBrowser, QToolButton, QVBoxLayout, QWidget)

from .. import display, labs, workflow
from ..adapters.siril import log_lines
from ..adapters.rcastro import PRODUCTS
from ..metrics.lab import METRICS, rank
from . import style
from .stageview import StagePane
from .steps import ExternalPage, StepPage, hint, history_html, primary, step_header
from .views import ViewState

SLOTS = "ABCD"
INPUT = "input"
IMPORTED = "imported"
STATUS_COLOUR = {"done": style.DONE, "failed": "#f07a70", "unavailable": style.MUTED, "cancelled": style.MUTED,
                 "running": "#e8b84a", "queued": "#e8b84a"}
PREVIEW_LABELS = {"roi": "Region at full resolution", "downscale": "Whole image, downscaled",
                  "full": "Whole image, full resolution (slow)"}


class _Box:
    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1


class LabPane(StagePane):
    def __init__(self, viewer: "LabViewer", index: int):
        super().__init__(viewer, index)
        self._press = None

    def mousePressEvent(self, e):
        self.viewer.setFocus(Qt.FocusReason.MouseFocusReason)
        self._press = e.position()
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if self._press is not None and (e.position() - self._press).manhattanLength() < 4:
            if self.viewer.picking:
                self.viewer.picked.emit(*self.to_image(e.position()))
            else:
                self.viewer.pane_clicked(self.index)
        self._press = None
        super().mouseReleaseEvent(e)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        v = self.viewer
        if not v.single and v.selection_active and not v.picking and self.index == v.active:
            p = QPainter(self)
            p.setPen(QPen(QColor(style.SELECT), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(1, 1, self.width() - 2, self.height() - 2))
            p.end()


class LabViewer(QWidget):
    """1-4 synchronised panes showing slots A-D; with one pane, keys 1-4 / Space switch the slot.

    All images are stretched with one stretch derived from the preview input, so differences in
    brightness, noise and sharpness stay visible. F2 stars layers use the same stretch strength
    with a zero black point to preserve faint star wings."""
    hovered = Signal(float, float)
    picked = Signal(float, float)
    activeChanged = Signal(object)          # key shown in the active slot
    controlsChanged = Signal()

    def __init__(self, session, parent=None, star_removal=False):
        super().__init__(parent)
        self.session = session
        self.star_removal = star_removal
        self.mode = "starless"
        self._layers = {}
        self.state = ViewState()
        self.size = None
        self.crop = None
        self.labels = [""] * 4
        self.sources = [None] * 4
        self.placeholders = [""] * 4
        self.items: dict = {}               # key -> (label, array)
        self.order: list = []
        self.slots: list = [INPUT, None, None, None]
        self.manual = [False] * 4
        self.count = 2
        self.focus = False
        self.show_original = False
        self.active = 0
        self.selection_active = True
        self.previous = 1
        self.picking = False
        self.overview = None                # full input while choosing the region
        self._ref = None
        self._stretch = None
        self._gen = 0
        self._cache: dict = {}              # id(array) -> (array, Source)
        self._pending: set = set()
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        self.controls = QWidget()
        control_layout = QVBoxLayout(self.controls)
        control_layout.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        control_layout.addLayout(top)
        top.addWidget(QLabel("Views"))
        self.layout_group = QButtonGroup(self)
        for n in (1, 2, 3, 4):
            b = QToolButton()
            b.setText(str(n))
            b.setCheckable(True)
            b.setToolTip("One view switched between slots (keys 1-4, Space = previous)" if n == 1
                         else f"{n} synchronised views")
            self.layout_group.addButton(b, n)
            top.addWidget(b)
        self.layout_group.idClicked.connect(self.set_count)
        self.original_button = QToolButton()
        self.original_button.setText("B")
        self.original_button.setToolTip("Toggle original / processed (B)")
        self.original_button.setCheckable(True)
        self.original_button.clicked.connect(self.set_show_original)
        top.addWidget(self.original_button)
        self.focus_button = QToolButton()
        self.focus_button.setText("F")
        self.focus_button.setToolTip("Focus active viewport / restore layout (F)")
        self.focus_button.setCheckable(True)
        self.focus_button.clicked.connect(self.set_focus)
        top.addWidget(self.focus_button)
        self.mode_group = QButtonGroup(self)
        if self.star_removal:
            modes = QHBoxLayout()
            control_layout.addLayout(modes)
            for i, mode in enumerate(("starless", "stars")):
                b = QToolButton()
                b.setText(f"{mode.title()} (F{i + 1})")
                b.setCheckable(True)
                b.setChecked(i == 0)
                self.mode_group.addButton(b, i)
                modes.addWidget(b)
            self.mode_group.idClicked.connect(lambda i: self.set_mode(("starless", "stars")[i]))
        self.slot_buttons, self.slot_combos = [], []
        self.tiles = []
        self.slot_group = QButtonGroup(self)
        self.slot_group.setExclusive(True)
        for i, letter in enumerate(SLOTS):
            b = QToolButton()
            b.setText(letter)
            b.setCheckable(True)
            b.setToolTip(f"Show slot {letter} (key {i + 1})")
            self.slot_group.addButton(b, i)
            c = QComboBox()
            c.setMinimumContentsLength(14)
            c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            c.activated.connect(lambda _=0, i=i: self._combo_chosen(i))
            self.slot_buttons.append(b)
            self.slot_combos.append(c)
        self.slot_group.idClicked.connect(lambda i: self.set_active(self.active if self.single else i))
        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
        self.panes = [LabPane(self, i) for i in range(4)]
        for i, pane in enumerate(self.panes):
            pane.hovered.connect(self.hovered)
            tile = QWidget(self)
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(0, 0, 0, 0)
            tl.setSpacing(2)
            header = QHBoxLayout()
            header.addWidget(self.slot_buttons[i])
            header.addWidget(self.slot_combos[i], 1)
            tl.addLayout(header)
            tl.addWidget(pane, 1)
            self.tiles.append(tile)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addLayout(self.grid, 1)
        for i in range(4):
            sc = QShortcut(QKeySequence(str(i + 1)), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda i=i: self.set_active(i))
        sc = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc.activated.connect(self.flip)
        self._place()

    # ------------------------------------------------------------ layout and slots
    def set_count(self, n: int):
        self.count = max(1, min(4, int(n)))
        self.focus = False
        if self.count > 1 and self.active >= self.count:
            self.active = 0
        self._place()
        self._update()
        self.controlsChanged.emit()

    @property
    def single(self):
        return self.focus or self.count == 1

    def set_focus(self, on: bool):
        self.focus = bool(on) and self.selection_active
        if not self.focus and self.count > 1 and self.active >= self.count:
            self.active = 0
        self._place()
        self._update()
        self.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.controlsChanged.emit()

    def set_show_original(self, on: bool):
        self.show_original = bool(on)
        self.original_button.setChecked(self.show_original)
        self._update()

    def set_mode(self, mode: str):
        if not self.star_removal or mode not in ("starless", "stars"):
            raise ValueError(f"unsupported star-removal view mode: {mode}")
        self.mode = mode
        self.mode_group.button(("starless", "stars").index(mode)).setChecked(True)
        self.set_show_original(False)
        self.controlsChanged.emit()

    def _place(self):
        for tile in self.tiles:
            self.grid.removeWidget(tile)
            tile.hide()
        n = 1 if self.picking or self.single else self.count
        pos = {1: [(0, 0)], 2: [(0, 0), (0, 1)], 3: [(0, 0), (0, 1), (1, 0)], 4: [(0, 0), (0, 1), (1, 0), (1, 1)]}[n]
        for tile, (r, c) in zip(self.tiles, pos):
            self.grid.addWidget(tile, r, c)
            tile.show()
        self.layout_group.button(self.count).setChecked(True)
        self.focus_button.setChecked(self.focus)
        for i, (b, c) in enumerate(zip(self.slot_buttons, self.slot_combos)):
            used = self.single or i < self.count
            b.setEnabled(used and not self.picking)
            c.setEnabled(used and not self.picking)
        self.slot_buttons[self.active].setChecked(True)
        self.original_button.setEnabled(not self.picking)
        self.focus_button.setEnabled(not self.picking)
        for b in self.mode_group.buttons():
            b.setEnabled(not self.picking)

    def set_active(self, i: int):
        if not 0 <= i < 4 or (not self.single and i >= self.count) or self.picking:
            return
        if i != self.active:
            self.previous, self.active = self.active, i
        self.selection_active = True
        self.slot_buttons[i].setChecked(True)
        self._update()
        self.activeChanged.emit(self.slots[i])
        self.controlsChanged.emit()

    def select_candidate(self, key):
        visible = [self.active] if self.single else list(range(self.count))
        if self.single and key in self.slots:
            visible = list(range(4))
        index = next((i for i in visible if key is not None and self.slots[i] == key), None)
        if index is None:
            self.selection_active = False
            if self.focus:
                self.set_focus(False)
            self._update()
        elif not self.selection_active or index != self.active:
            self.set_active(index)

    def flip(self):
        self.set_active(self.previous)

    def pane_clicked(self, index: int):
        self.set_active(self.active if self.single else index)

    def _combo_chosen(self, i: int):
        slot = self.active if self.single else i
        key = self.slot_combos[i].currentData()
        self.show_original = False
        self.original_button.setChecked(False)
        self.slots[slot] = key
        self.manual[slot] = True
        self.set_active(slot)

    def show_key(self, key):
        """Put ``key`` in the active slot (or activate the slot that already shows it)."""
        self.show_original = False
        self.original_button.setChecked(False)
        if key in self.slots and (self.single or self.slots.index(key) < self.count):
            slot = self.slots.index(key)
            self.manual[slot] = True
            self.set_active(slot)
            return
        self.assign_active(key)

    def assign_active(self, key):
        """Replace the active slot without switching to another slot showing the same key."""
        self.set_show_original(False)
        self.slots[self.active] = key
        self.manual[self.active] = True
        self.set_active(self.active)

    def set_content(self, items: list, auto: list, ref):
        """``items``: (key, label, array or None) for the input and every candidate; ``auto``:
        keys that fill slots the user has not set; ``ref``: preview input (stretch reference)."""
        if ref is not self._ref:
            self._ref = ref
            self._gen += 1
            self._stretch = None
            self._cache.clear()
            self._pending.clear()
            self._layers.clear()
            if not self.picking:
                self._set_size(ref)
        self.items = {k: (label, arr) for k, label, arr in items}
        self.order = [k for k, _, _ in items]
        current = {id(arr) for _, arr in self.items.values() if arr is not None}
        for key in list(self._layers):
            if key not in current:
                del self._layers[key]
        for i, k in enumerate(self.slots):
            if k is not None and k not in self.items:
                self.slots[i], self.manual[i] = None, False
        taken = {k for i, k in enumerate(self.slots) if self.manual[i] and k is not None}
        queue = [k for k in [INPUT] + list(auto) if k not in taken and k in self.items]
        for i in range(4):
            if not self.manual[i]:
                self.slots[i] = queue.pop(0) if queue else None
        self._fill_combos()
        self._update()
        for key in self.items:
            _, arr = self._image(key)
            if arr is not None:
                self._source(arr, stars=self.star_removal and self.mode == "stars" and key != INPUT)

    def _image(self, key):
        label, arr = self.items[key]
        if not self.star_removal or key == INPUT:
            return label, arr
        if self.mode == "stars" and arr is not None and self._ref is not None:
            hit = self._layers.get(id(arr))
            if hit is None:
                hit = (arr, self._ref - arr)
                self._layers[id(arr)] = hit
            arr = hit[1]
        return f"{label} \u2014 {self.mode}", arr

    def _fill_combos(self):
        for i, c in enumerate(self.slot_combos):
            c.blockSignals(True)
            c.clear()
            c.addItem("(empty)", None)
            for k in self.order:
                c.addItem(self._image(k)[0], k)
            slot = self.active if self.single and i == 0 else i
            idx = c.findData(INPUT if self.show_original or self.picking else self.slots[slot])
            self.slot_buttons[i].setText(SLOTS[slot])
            self.slot_buttons[i].setToolTip(f"Show slot {SLOTS[slot]} (key {slot + 1})")
            c.setCurrentIndex(max(0, idx))
            c.setToolTip(c.currentText())
            c.blockSignals(False)
        self.slot_group.setExclusive(False)
        for b in self.slot_buttons:
            b.setChecked(False)
        if self.selection_active:
            self.slot_buttons[0 if self.single else self.active].setChecked(True)
        self.slot_group.setExclusive(True)

    def set_picking(self, on: bool, overview=None, box=None):
        self.picking = bool(on)
        self.overview = overview if on else None
        self.crop = _Box(*box) if on and box is not None else None
        self._place()
        self._set_size(overview if on else self._ref)
        self._update()

    def set_box(self, box):
        if self.picking and box is not None:
            self.crop = _Box(*box)
            self.panes[0].update()

    def _set_size(self, arr):
        size = None if arr is None else (arr.shape[2], arr.shape[1])
        if size != self.size:
            self.size = size
            self.state.set(True)

    # ------------------------------------------------------------ rendering
    def _source(self, arr, *, stars=False):
        hit = self._cache.get(id(arr))
        if hit is not None and hit[0] is arr:
            return hit[1]
        if self._ref is None or id(arr) in self._pending:
            return None
        k = id(arr)
        self._pending.add(k)
        gen, ref, stretch = self._gen, self._ref, self._stretch

        def build():
            s = stretch or display.make_stretch(ref)
            curve = display.Stretch(0.0, s.mid, s.white) if stars else s
            return s, display.build_source_linear(arr, curve)
        self.session.submit(build, on_done=lambda r: self._built(gen, k, arr, r),
                            on_error=lambda e: self._failed(gen, k, e), track=False)
        return None

    def _built(self, gen, k, arr, result):
        if gen != self._gen:
            return
        self._pending.discard(k)
        stretch, src = result
        if self._stretch is None:
            self._stretch = stretch
        self._cache[k] = (arr, src)
        if len(self._cache) > 24:
            keep = {id(a) for _, a in self.items.values()} | ({id(self.overview)} if self.overview is not None else set())
            keep |= {id(a) for _, a in self._layers.values()}
            for key in [x for x in self._cache if x not in keep][: len(self._cache) - 24]:
                del self._cache[key]
        self._update()

    def _failed(self, gen, k, e):
        if gen == self._gen:
            self._pending.discard(k)
            self.placeholders = [f"Could not display: {e}"] * 4
            self.update_all()

    def _update(self):
        self._fill_combos()
        if self.picking:
            arr = self.overview
            self.labels = ["Click to centre the preview region; drag to pan, wheel to zoom", "", "", ""]
            self.sources = [self._source(arr) if arr is not None else None, None, None, None]
            self.placeholders = ["Rendering the full image ..." if arr is not None else "Open an image (Ctrl+O)",
                                 "", "", ""]
            self.update_all()
            return
        for pane in range(4):
            slot = self.active if self.single else pane
            key = INPUT if self.show_original else self.slots[slot]
            if key is None or key not in self.items:
                self.labels[pane], self.sources[pane] = "", None
                self.placeholders[pane] = (f"Slot {SLOTS[slot]} is empty: choose a result above"
                                           if self._ref is not None else "Open an image (Ctrl+O)")
                continue
            label, arr = self._image(key)
            self.labels[pane] = f"{SLOTS[slot]}: {label}"
            self.sources[pane] = (self._source(arr, stars=self.star_removal and self.mode == "stars"
                                             and key != INPUT) if arr is not None else None)
            self.placeholders[pane] = ("Rendering ..." if arr is not None else
                                       "Open an image (Ctrl+O)" if self._ref is None else
                                       "Candidate has not finished yet")
        self.update_all()

    def update_all(self):
        for pane in self.panes:
            pane.update()

    def zoom_to(self, scale):
        if scale is None:
            self.state.set(True)
            return
        s, cx, cy = self.panes[0].effective()
        self.state.set(False, scale / self.devicePixelRatioF(), cx, cy)


# ---------------------------------------------------------------------------- page
def _decimals(x: float) -> int:
    text = f"{x:f}".rstrip("0")
    return min(6, len(text.split(".")[1])) if "." in text else 0


def _param_widget(p: labs.Param):
    if p.kind == "bool":
        w = QCheckBox()
    elif p.kind == "choice":
        w = QComboBox()
        for c in p.choices:
            w.addItem(str(c), c)
    elif p.kind == "int":
        w = QSpinBox()
        w.setRange(int(p.lo), int(p.hi))
        w.setSingleStep(int(p.step or 1))
        w.setKeyboardTracking(False)
    else:
        w = QDoubleSpinBox()
        w.setRange(float(p.lo), float(p.hi))
        step = float(p.step or 0.1)
        w.setSingleStep(step)
        w.setDecimals(max(_decimals(step), _decimals(p.lo or 0.0)))
        w.setKeyboardTracking(False)
    if p.tip:
        w.setToolTip(p.tip)
    return w


def _set_widget(w, p: labs.Param, value):
    w.blockSignals(True)
    if p.kind == "bool":
        w.setChecked(bool(value))
    elif p.kind == "choice":
        w.setCurrentIndex(max(0, w.findData(value)))
    else:
        w.setValue(value)
    w.blockSignals(False)


def _widget_value(w, p: labs.Param):
    if p.kind == "bool":
        return w.isChecked()
    if p.kind == "choice":
        return w.currentData()
    return w.value()


def fmt_metric(m, v) -> str:
    if v is None:
        return "\u2013"
    try:
        return format(v, m.fmt)
    except (TypeError, ValueError):
        return str(v)


class LabPage(ExternalPage):
    """Comparison lab (replaces the export / import page for these steps;
    export, import and skip stay available)."""

    def __init__(self, session, window, key: str):
        StepPage.__init__(self, session, window)
        self.key = key
        self.starless = key == "stars"
        s = workflow.step(key)
        self.left_title = s.title
        self.right_title = "Metrics"
        self.lab: labs.Lab = session.labs[key]
        self._param_widgets: dict = {}
        self._param_uid = None
        self._refresh_pending = False
        self._ref_requested = None
        self._licence = {}
        self._imported_preview = None

        self.viewer = LabViewer(session, star_removal=self.starless)
        self.viewer.hovered.connect(window.show_coords)
        self.viewer.picked.connect(self._picked)
        self.viewer.activeChanged.connect(self._slot_activated)
        self.center = self.viewer

        self.left = QWidget()
        lay = QVBoxLayout(self.left)
        lay.addWidget(step_header(key))
        lay.addWidget(self.viewer.controls)
        lay.addWidget(hint("B: original / processed. F: focus / restore views. "
                           "In focus: arrows / PgUp / PgDn cycle ticked candidates. "
                           "Keys 1-4: select slot. Space: previous slot."))
        if self.starless:
            lay.addWidget(hint("F1: starless. F2: stars (input minus starless). Look for nebula structure "
                               "in the stars layer and residual stars or dark holes in the starless image. "
                               "Applying preserves the full original image together with its starless layer."))

        cand = QGroupBox("Candidates")
        cl = QVBoxLayout(cand)
        self.list = QListWidget()
        self.list.setMinimumHeight(150)
        self.list.setToolTip("Tick to include in the automatic view slots. Double-click a finished "
                             "candidate to show it in the active slot.")
        self.list.currentItemChanged.connect(lambda *_: self._selection_changed())
        self.list.itemChanged.connect(self._item_changed)
        self.list.itemDoubleClicked.connect(self._item_double_clicked)
        cl.addWidget(self.list)
        row = QHBoxLayout()
        self.tool_combo = QComboBox()
        for t in labs.tools_for(key):
            self.tool_combo.addItem(t.label, t.key)
        add = QPushButton("Add")
        add.clicked.connect(self.add_candidate)
        row.addWidget(self.tool_combo, 1)
        row.addWidget(add)
        cl.addLayout(row)
        row = QHBoxLayout()
        self.dup_button = QPushButton("Duplicate")
        self.dup_button.clicked.connect(self.duplicate)
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove)
        row.addWidget(self.dup_button)
        row.addWidget(self.remove_button)
        cl.addLayout(row)
        lay.addWidget(cand)

        self.param_box = QGroupBox("Parameters")
        self.param_form = QFormLayout(self.param_box)
        lay.addWidget(self.param_box)

        prev = QGroupBox("Preview")
        pf = QFormLayout(prev)
        self.preview_mode = QComboBox()
        for m in labs.Preview.MODES:
            self.preview_mode.addItem(PREVIEW_LABELS[m], m)
        self.preview_mode.setToolTip("Candidates run on this preview. A full-resolution region keeps the "
                                     "pixel scale, which deconvolution and AI tools depend on.")
        self.preview_size = QComboBox()
        for s_ in labs.Preview.SIZES:
            self.preview_size.addItem(f"{s_} px", s_)
        self.pick_button = QPushButton("Choose region ...")
        self.pick_button.setCheckable(True)
        self.pick_button.toggled.connect(self._pick_toggled)
        self.preview_info = hint("")
        pf.addRow("Mode", self.preview_mode)
        pf.addRow("Region size", self.preview_size)
        pf.addRow(self.pick_button)
        pf.addRow(self.preview_info)
        self.preview_mode.currentIndexChanged.connect(lambda _=0: self._preview_changed())
        self.preview_size.currentIndexChanged.connect(lambda _=0: self._preview_changed())
        lay.addWidget(prev)

        qbox = QGroupBox("Run queue")
        qf = QFormLayout(qbox)
        self.gpu_limit = QSpinBox()
        self.gpu_limit.setRange(1, 4)
        self.gpu_limit.setToolTip("Simultaneous runs of GPU tools (rc-astro, GraXpert, StarNet++, SyQon). "
                                  "One is safest: GPU memory is shared.")
        self.cpu_limit = QSpinBox()
        self.cpu_limit.setRange(1, 8)
        self.cpu_limit.setToolTip("Simultaneous CPU runs (Siril, AstroLab, tools set to CPU). Siril already "
                                  "uses all cores per run.")
        self.gpu_limit.setValue(session.lab_queue.limits["gpu"])
        self.cpu_limit.setValue(session.lab_queue.limits["cpu"])
        self.gpu_limit.valueChanged.connect(lambda v: self._limit_changed("gpu", v))
        self.cpu_limit.valueChanged.connect(lambda v: self._limit_changed("cpu", v))
        self.queue_info = hint("")
        qf.addRow("GPU lane", self.gpu_limit)
        qf.addRow("CPU lane", self.cpu_limit)
        qf.addRow(self.queue_info)
        lay.addWidget(qbox)

        row = QHBoxLayout()
        self.run_button = QPushButton("Run selected")
        self.run_button.setToolTip("Run the selected preview again, even if a cached result exists.")
        self.run_button.clicked.connect(self.run_selected)
        self.run_all_button = primary("Run all ticked")
        self.run_all_button.clicked.connect(self.run_all)
        row.addWidget(self.run_button)
        row.addWidget(self.run_all_button, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.cancel_button = QPushButton("Cancel selected")
        self.cancel_button.clicked.connect(self.cancel_selected)
        self.cancel_all_button = QPushButton("Cancel all")
        self.cancel_all_button.clicked.connect(self.lab.cancel_all)
        row.addWidget(self.cancel_button)
        row.addWidget(self.cancel_all_button)
        lay.addLayout(row)

        self.apply_button = primary("Use selected on the full image")
        self.apply_button.setToolTip("Run the selected candidate on the whole image at full resolution and pass "
                                     "the result to the next step.")
        self.apply_button.clicked.connect(self.apply_selected)
        self.cancel_apply_button = QPushButton("Cancel")
        self.cancel_apply_button.clicked.connect(lambda: session.cancel_lab_apply(key))
        row = QHBoxLayout()
        row.addWidget(self.apply_button, 1)
        row.addWidget(self.cancel_apply_button)
        lay.addLayout(row)
        self.force_apply = QCheckBox("Reprocess full image (ignore cache)")
        self.force_apply.setToolTip("Run the tool again instead of reusing a full-image preview result.")
        lay.addWidget(self.force_apply)

        self.export_button = QPushButton("Export input ...")
        self.export_button.clicked.connect(self.export_input)
        self.import_button = QPushButton("Import starless layer ..." if self.starless else "Import result ...")
        self.import_button.clicked.connect(self.import_result)
        if self.starless:
            self.import_button.setToolTip("Load a full-resolution linear starless image made elsewhere. "
                                         "The original is kept unchanged; stars are input minus this layer.")
        row = QHBoxLayout()
        row.addWidget(self.export_button)
        row.addWidget(self.import_button)
        lay.addLayout(row)
        if self.starless:
            self.export_layers_button = QPushButton("Export Starless & Stars ...")
            self.export_layers_button.setToolTip("Export the selected candidate at full resolution, or the "
                                                 "applied/imported layers if no candidate is selected. "
                                                 "Writes linear float32 FITS, not display stretches.")
            self.export_layers_button.clicked.connect(self.export_layers)
            lay.addWidget(self.export_layers_button)
        self.skip_button = QPushButton("Skip step")
        self.skip_button.clicked.connect(lambda: session.skip_step(key))
        self.clear_button = QPushButton("Remove result")
        self.clear_button.clicked.connect(lambda: session.clear_step(key))
        row = QHBoxLayout()
        row.addWidget(self.skip_button)
        row.addWidget(self.clear_button)
        lay.addLayout(row)
        nxt = workflow.STEP_KEYS[workflow.STEP_KEYS.index(key) + 1]
        self.next_button = QPushButton(f"Next: {workflow.step(nxt).title} \u2192")
        self.next_button.clicked.connect(lambda: window.goto(nxt))
        lay.addWidget(self.next_button)
        self.status = hint("")
        lay.addWidget(self.status)
        lay.addStretch(1)

        self.metrics_view = QTextBrowser()
        self.metrics_view.setOpenLinks(False)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Log of the selected candidate")
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.right = QSplitter(Qt.Orientation.Vertical)
        self.right.addWidget(self.metrics_view)
        self.right.addWidget(self.log)
        self.right.setSizes([520, 280])

        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick)
        session.labChanged.connect(self._lab_changed)
        self._sync_preview_controls()
        saved = window.workflow_settings.get("labs", {}).get(key, {}).get("viewer", {})
        if isinstance(saved, dict):
            count = saved.get("count")
            if isinstance(count, int) and not isinstance(count, bool) and 1 <= count <= 4:
                self.viewer.set_count(count)
            if self.starless and saved.get("mode") in ("starless", "stars"):
                self.viewer.set_mode(saved["mode"])
            slots = saved.get("slots")
            if isinstance(slots, list) and len(slots) == 4:
                for i, index in enumerate(slots):
                    if index == INPUT:
                        self.viewer.slots[i], self.viewer.manual[i] = INPUT, True
                    elif (isinstance(index, int) and not isinstance(index, bool)
                          and 0 <= index < len(self.lab.candidates)):
                        self.viewer.slots[i] = self.lab.candidates[index].uid
                        self.viewer.manual[i] = True
        self.viewer.controlsChanged.connect(self._viewer_controls_changed)

    # ------------------------------------------------------------------ helpers
    def settings(self) -> dict:
        indices = {c.uid: i for i, c in enumerate(self.lab.candidates)}
        slots = [INPUT if key == INPUT else indices.get(key) if manual else None
                 for key, manual in zip(self.viewer.slots, self.viewer.manual)]
        viewer = {"count": self.viewer.count, "slots": slots}
        if self.starless:
            viewer["mode"] = self.viewer.mode
        return {**self.lab.state(), "viewer": viewer}

    def _viewer_controls_changed(self):
        c = self._selected()
        if c is not None:
            self.viewer.select_candidate(c.uid)
        self.window.save_workflow_settings()

    def _selected(self) -> labs.LabCandidate | None:
        item = self.list.currentItem()
        return self.lab.get(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None

    def _select(self, uid):
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == uid:
                self.list.setCurrentRow(i)
                return

    def _number(self, c) -> int:
        return self.lab.candidates.index(c) + 1

    def _status_text(self, c) -> str:
        ok, msg = self.lab.status(c)
        if c.status == "running":
            t = time.time() - c.started if c.started else 0.0
            return ("cancelling ..." if c.job is not None and c.job.cancel.is_set() else f"running {t:.0f} s")
        if c.status == "queued":
            return "queued"
        if c.status == "done":
            return f"{c.runtime:.1f} s" + (" (cached)" if c.cached else "")
        if c.status == "failed":
            return "failed"
        if c.status == "cancelled":
            return "cancelled"
        if not ok:
            return "unavailable"
        return "not run"

    def _lab_changed(self, step, event, uid):
        if step not in (self.key, ""):
            return
        if not self._refresh_pending:
            self._refresh_pending = True
            QTimer.singleShot(0, self._deferred_refresh)

    def _deferred_refresh(self):
        self._refresh_pending = False
        self.refresh()

    def _tick(self):
        running = False
        for i in range(self.list.count()):
            item = self.list.item(i)
            c = self.lab.get(item.data(Qt.ItemDataRole.UserRole))
            if c is not None and c.busy:
                running = True
                item.setText(f"{self._number(c)}. {c.label} \u2014 {self._status_text(c)}")
        self._queue_text()
        if not running and self.session.lab_apply.get(self.key) is None:
            self._timer.stop()

    def _queue_text(self):
        st = self.session.lab_queue.stats()
        parts = [f"{lane.upper()}: {r} running, {w} waiting (limit {lim})" for lane, (r, w, lim) in st.items()]
        self.queue_info.setText("; ".join(parts))

    # ------------------------------------------------------------------ refresh
    def refresh(self):
        inp = self.session.sync_lab(self.key)
        p = self.session.pipeline
        out = p.output(self.key)
        lab = self.lab
        self._fill_list()
        prev = lab.preview_input()
        ref_arr = prev[0] if prev is not None else None
        items, auto = [(INPUT, "Input (preview)", ref_arr)], []
        for c in lab.candidates:
            items.append((c.uid, f"{self._number(c)}. {c.label}", c.output if c.ok else None))
            if c.ok and c.compare:
                auto.append(c.uid)
        if self.starless and out is not None and out.starless is not None and out.meta.get("starless_path"):
            preview_key = lab.preview.key(out.starless.shape)
            hit = self._imported_preview
            if hit is None or hit[0] is not out.starless or hit[1] != preview_key:
                hit = (out.starless, preview_key, lab.preview.extract(out.starless)[0])
                self._imported_preview = hit
            items.append((IMPORTED, f"Imported: {out.label}", hit[2]))
            auto.insert(0, IMPORTED)
        else:
            self._imported_preview = None
        self.viewer.set_content(items, auto, ref_arr)
        selected = self._selected()
        if selected is not None:
            self.viewer.select_candidate(selected.uid)
        if self.pick_button.isChecked():
            self.viewer.set_picking(True, inp.data if inp is not None else None,
                                    lab.preview.box(inp.data.shape) if inp is not None else None)
        self._sync_preview_controls()
        self._show_params()
        self._show_metrics()
        self._buttons(inp, out)
        self._queue_text()
        if any(c.busy for c in lab.candidates) or self.key in self.session.lab_apply:
            self._timer.start()
        self._request_reference()
        self._request_licence()

    def _fill_list(self):
        sel = self._selected()
        sel_uid = sel.uid if sel is not None else None
        self.list.blockSignals(True)
        self.list.clear()
        for c in self.lab.candidates:
            ok, msg = self.lab.status(c)
            item = QListWidgetItem(f"{self._number(c)}. {c.label} \u2014 {self._status_text(c)}")
            item.setData(Qt.ItemDataRole.UserRole, c.uid)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if c.compare else Qt.CheckState.Unchecked)
            state = c.status if c.status != "pending" or ok else "unavailable"
            colour = STATUS_COLOUR.get(state)
            if colour:
                item.setForeground(QBrush(QColor(colour)))
            tip = [labs.TOOLS[c.tool].about]
            if not ok:
                tip.append(f"Unavailable: {msg}")
            if c.error:
                tip.append(f"Error: {c.error}")
            tip += c.warnings
            item.setToolTip("\n".join(t for t in tip if t))
            self.list.addItem(item)
        if sel_uid is not None:
            self._select(sel_uid)
        self.list.blockSignals(False)

    def _request_reference(self):
        lab = self.lab
        if lab.data is None:
            return
        key = (lab.token, lab.preview.key(lab.data.shape))
        with lab._lock:
            have = key in lab._refs
        if have or self._ref_requested == key:
            return
        self._ref_requested = key
        self.session.submit(lambda: lab.reference(), on_done=lambda _: self._show_metrics(),
                            on_error=lambda e: None, track=False)

    def _request_licence(self):
        rc = self.session.rcastro
        product = {"deconv": "bxt", "denoise": "nxt", "stars": "sxt"}[self.key]
        if rc is None or not rc.available()[0] or product in self._licence:
            return
        self._licence[product] = "checking the licence ..."
        self.session.submit(lambda: rc.licence(product), on_done=lambda t: self._set_licence(product, t),
                            on_error=lambda e: self._set_licence(product, str(e)), track=False)

    def _set_licence(self, product, text):
        self._licence[product] = text
        self._show_metrics()

    # ------------------------------------------------------------------ candidates
    def add_candidate(self):
        c = self.lab.add(self.tool_combo.currentData())
        self.window.save_workflow_settings()
        self.refresh()
        self._select(c.uid)

    def duplicate(self):
        c = self._selected()
        if c is not None:
            d = self.lab.duplicate(c)
            self.window.save_workflow_settings()
            self.refresh()
            self._select(d.uid)

    def remove(self):
        c = self._selected()
        if c is not None:
            self.lab.remove(c)
            self.window.save_workflow_settings()
            self.refresh()

    def _item_changed(self, item):
        c = self.lab.get(item.data(Qt.ItemDataRole.UserRole))
        if c is not None:
            c.compare = item.checkState() == Qt.CheckState.Checked
            self.window.save_workflow_settings()
            self.refresh()

    def _item_double_clicked(self, item):
        c = self.lab.get(item.data(Qt.ItemDataRole.UserRole))
        if c is not None and c.ok:
            self.viewer.show_key(c.uid)

    def _selection_changed(self):
        c = self._selected()
        self._show_params()
        self._show_log()
        self._buttons()
        self.viewer.select_candidate(c.uid if c is not None else None)

    def _slot_activated(self, key):
        self.list.blockSignals(True)
        if key is not None and key != INPUT and self.lab.get(key) is not None:
            self._select(key)
        else:
            self.list.setCurrentRow(-1)
        self.list.blockSignals(False)
        self._show_params()
        self._show_log()
        self._buttons()

    def _show_params(self):
        c = self._selected()
        uid = c.uid if c is not None else None
        if uid == self._param_uid and c is not None:
            tool = labs.TOOLS[c.tool]
            for p in tool.params:
                _set_widget(self._param_widgets[p.name], p, c.params[p.name])
            self._update_param_visibility(c)
            return
        while self.param_form.rowCount():
            self.param_form.removeRow(0)
        self._param_widgets = {}
        self._param_uid = uid
        if c is None:
            self.param_box.setTitle("Parameters")
            return
        tool = labs.TOOLS[c.tool]
        self.param_box.setTitle(f"Parameters: {tool.label}")
        for p in tool.params:
            w = _param_widget(p)
            _set_widget(w, p, c.params[p.name])
            if p.kind == "bool":
                w.toggled.connect(lambda _=None, p=p: self._param_changed(p))
            elif p.kind == "choice":
                w.currentIndexChanged.connect(lambda _=None, p=p: self._param_changed(p))
            else:
                w.valueChanged.connect(lambda _=None, p=p: self._param_changed(p))
            self._param_widgets[p.name] = w
            self.param_form.addRow(p.label, w)
        self._update_param_visibility(c)
        about = hint(tool.about)
        self.param_form.addRow(about)
        ok, msg = self.lab.status(c)
        if not ok:
            self.param_form.addRow(hint(f"Unavailable: {msg}"))
        elif tool.family == "pyscript":
            self.param_form.addRow(hint(f"Script: {msg}"))

    def _update_param_visibility(self, c):
        if c.tool == "syqon_starless":
            self.param_form.setRowVisible(self._param_widgets["studio_quality"], c.params["model"] == "v4")

    def _param_changed(self, p):
        c = self._selected()
        if c is None or p.name not in self._param_widgets:
            return
        self.lab.set_params(c, {p.name: _widget_value(self._param_widgets[p.name], p)})
        self._update_param_visibility(c)
        self.window.save_workflow_settings()

    def _show_log(self):
        c = self._selected()
        if c is None:
            self.log.setPlainText("")
            return
        parts = []
        if c.error:
            parts.append(f"Error: {c.error}")
        parts += [f"Warning: {w}" for w in c.warnings]
        if c.engine:
            parts.append(f"Ran with: {c.engine}")
        if c.script:
            parts.append(f"Script / command:\n{c.script}")
        if c.log:
            parts.append(log_lines(c.log) or c.log)
        applied = self.session.apply_logs.get((self.key, c.uid))
        if applied:
            parts.append(applied)
        self.log.setPlainText("\n\n".join(parts))

    # ------------------------------------------------------------------ preview
    def _sync_preview_controls(self):
        pv = self.lab.preview
        for w, v in ((self.preview_mode, pv.mode), (self.preview_size, pv.size)):
            w.blockSignals(True)
            w.setCurrentIndex(max(0, w.findData(v)))
            w.blockSignals(False)
        self.preview_size.setEnabled(pv.mode == "roi")
        self.pick_button.setEnabled(pv.mode == "roi" and self.lab.data is not None)
        if self.lab.data is not None:
            note = pv.describe(self.lab.data.shape)
            if pv.mode == "downscale" and self.key == "deconv":
                note += ". Deconvolution depends on the pixel scale: prefer a full-resolution region."
            self.preview_info.setText(note)
        else:
            self.preview_info.setText("")

    def _preview_changed(self):
        pv = self.lab.preview
        new = labs.Preview(self.preview_mode.currentData(), self.preview_size.currentData(), pv.cx, pv.cy,
                           pv.target_mp)
        self.lab.set_preview(new)
        if new.mode != "roi" and self.pick_button.isChecked():
            self.pick_button.setChecked(False)
        self.window.save_workflow_settings()
        self.refresh()

    def _pick_toggled(self, on):
        inp = self.session.pipeline.input_for(self.key)
        if on and inp is not None:
            self.viewer.set_picking(True, inp.data, self.lab.preview.box(inp.data.shape))
        else:
            self.viewer.set_picking(False)
            self.refresh()

    def _picked(self, x, y):
        data = self.lab.data
        if data is None:
            return
        H, W = data.shape[1:]
        pv = self.lab.preview
        self.lab.set_preview(labs.Preview(pv.mode, pv.size, min(1.0, max(0.0, x / W)), min(1.0, max(0.0, y / H)),
                                          pv.target_mp))
        self.viewer.set_box(self.lab.preview.box(data.shape))
        self.window.save_workflow_settings()
        self.refresh()

    # ------------------------------------------------------------------ running
    def _limit_changed(self, lane, v):
        self.session.lab_queue.set_limit(lane, v)
        self.window.save_workflow_settings()
        self._queue_text()

    def run_selected(self):
        c = self._selected()
        if c is None:
            return
        if not self.lab.run(c, force=True) and c.status == "unavailable":
            self.session.message.emit(f"{c.label}: {c.error}")
        self.refresh()

    def run_all(self):
        n = self.lab.run_all(only_compared=True)
        skipped = [c.label for c in self.lab.candidates if c.compare and not self.lab.status(c)[0]]
        msg = f"{workflow.step(self.key).title}: {n} run(s) queued."
        if skipped:
            msg += f" Unavailable: {', '.join(skipped)}."
        self.session.message.emit(msg)
        self.refresh()

    def cancel_selected(self):
        c = self._selected()
        if c is not None:
            self.lab.cancel(c)

    def apply_selected(self):
        c = self._selected()
        if c is None:
            return
        if self.session.apply_lab(self.key, c, force=self.force_apply.isChecked()):
            self._timer.start()
        self.refresh()

    def export_layers(self):
        c = self._selected()
        out = self.session.pipeline.output("stars")
        if c is not None and not c.ok:
            self.session.message.emit("Run the selected Stars candidate before exporting its layers.")
            return
        if c is None and (out is None or out.starless is None):
            self.session.message.emit("Select a finished Stars candidate or apply/import a starless layer.")
            return
        folder = QFileDialog.getExistingDirectory(self.window, "Export Starless & Stars", self._default_dir())
        if folder:
            self.session.export_star_layers(folder, candidate=c)

    def _buttons(self, inp=None, out=None):
        p = self.session.pipeline
        inp = inp if inp is not None else p.input_for(self.key)
        out = out if out is not None else p.output(self.key)
        c = self._selected()
        have = inp is not None
        applying = self.key in self.session.lab_apply
        ok = c is not None and self.lab.status(c)[0]
        self.run_button.setEnabled(have and ok and not c.busy)
        self.run_all_button.setEnabled(have)
        self.cancel_button.setEnabled(c is not None and c.busy)
        self.cancel_all_button.setEnabled(any(x.busy for x in self.lab.candidates))
        self.apply_button.setEnabled(have and ok and not c.busy and not applying)
        self.force_apply.setEnabled(have and not applying)
        self.cancel_apply_button.setEnabled(applying)
        self.dup_button.setEnabled(c is not None)
        self.remove_button.setEnabled(c is not None)
        for b in (self.export_button, self.import_button, self.skip_button):
            b.setEnabled(have and not applying)
        if self.starless:
            layers = c.ok if c is not None else out is not None and out.starless is not None
            self.export_layers_button.setEnabled(have and not applying and layers)
        self.clear_button.setEnabled(out is not None)
        self.next_button.setEnabled(out is not None)
        if not have:
            self.status.setText("Open an image (Ctrl+O).")
        elif applying:
            self.status.setText("Running the selected candidate on the full image ...")
        elif out is not None:
            self.status.setText(f"Result: {out.label}")
        else:
            self.status.setText("Run candidates on the preview, compare, then use one on the full image "
                                "(or skip the step).")

    # ------------------------------------------------------------------ metrics
    def _show_metrics(self):
        lab = self.lab
        p = self.session.pipeline
        out = p.output(self.key)
        title = html.escape(workflow.step(self.key).title)
        if lab.data is None:
            self.metrics_view.setHtml("<p>No image open.</p>")
            return
        with lab._lock:
            ref = lab._refs.get((lab.token, lab.preview.key(lab.data.shape)))
        done = [c for c in lab.candidates if c.ok]
        ranked = rank(self.key, {c.uid: c.metrics for c in done})
        slot_of = {k: SLOTS[i] for i, k in enumerate(self.viewer.slots) if k is not None}
        head = "<th align=left>Metric</th><th>In</th>" + "".join(
            f"<th title='{html.escape(c.label)}'>#{self._number(c)}"
            f"{('<br>' + slot_of[c.uid]) if c.uid in slot_of else ''}</th>" for c in done)
        rows = []
        for m in METRICS[self.key]:
            unit = f" ({html.escape(m.unit)})" if m.unit else ""
            cells = [f"<td title='{html.escape(m.tip)}'>{html.escape(m.label)}{unit}</td>",
                     f"<td align=right style='color:{style.MUTED}'>"
                     f"{fmt_metric(m, ref.values.get(m.key)) if ref is not None else ''}</td>"]
            for c in done:
                v = c.metrics.get(m.key)
                best = ranked.get(m.key) == c.uid
                colour = f"color:{style.DONE};font-weight:bold" if best else ""
                cells.append(f"<td align=right style='{colour}'>{fmt_metric(m, v)}</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        stars = "".join(f"<td align=right>{c.metrics.get('stars', '')}</td>" for c in done)
        star_tip = ("Input star positions measured in the starless output" if self.starless else
                    "Stars matched and fitted in the output")
        rows.append(f"<tr><td title='{star_tip}'>Stars measured</td>"
                    f"<td align=right style='color:{style.MUTED}'>{len(ref.stars) if ref is not None else ''}</td>"
                    f"{stars}</tr>")
        runtime = "".join(f"<td align=right>{c.runtime:.1f}</td>" for c in done)
        rows.append(f"<tr><td>Run time (s)</td><td></td>{runtime}</tr>")
        legend = "".join(f"<li>#{self._number(c)} {html.escape(c.label)}"
                         + (f" <span style='color:{style.MUTED}'>[{html.escape(c.engine)}]</span>"
                            if c.engine else "")
                         + (f" <span style='color:#e8b84a'>({html.escape('; '.join(c.warnings))})</span>"
                            if c.warnings else "") + "</li>" for c in done)
        prev = html.escape(lab.preview.describe(lab.data.shape))
        parts = [f"<h3>{title} lab</h3><p style='color:{style.MUTED}'>Measured on the preview ({prev}). "
                 "Best value per row in green; hover a metric for its definition.</p>"]
        if ref is None:
            parts.append("<p>Analysing the preview input ...</p>")
        elif ref.fwhm is None:
            parts.append("<p style='color:#e8b84a'>No isolated, unsaturated stars found in the preview: star "
                         "metrics are not available. Choose a region with stars.</p>")
        if done:
            parts.append(f"<table cellspacing=3 cellpadding=1 style='font-size:small'><tr>{head}</tr>"
                         + "".join(rows) + f"</table><ul style='font-size:small'>{legend}</ul>")
        else:
            parts.append("<p>No finished candidates yet: run some to compare.</p>")
        failed = [c for c in lab.candidates if c.status == "failed"]
        if failed:
            parts.append("<h4>Failed</h4>" + "".join(
                f"<p><b>#{self._number(c)} {html.escape(c.label)}</b>: "
                f"{html.escape(c.error).replace(chr(10), '<br>')}</p>" for c in failed))
        lic = [f"{PRODUCTS[k]}: {html.escape(v)}"
               for k, v in self._licence.items()]
        if lic:
            parts.append(f"<p style='color:{style.MUTED}'>RC-Astro CLI \u2014 {'; '.join(lic)}</p>")
        if out is not None:
            parts.append(f"<h4>Step result</h4><p>{html.escape(out.label)}</p>")
        parts.append("<h4>Workflow</h4>" + history_html(p))
        self.metrics_view.setHtml("".join(parts))
        self._show_log()
