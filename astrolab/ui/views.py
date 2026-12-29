# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Synchronized comparison tiles (2x2 by default).

Adapted from the tile / shared pan-zoom approach of StretchLab (``stretchlab/ui/views.py``):
all tiles share one view state in full-resolution image coordinates, so zooming or panning any
tile compares the same region everywhere.  Each tile draws from an 8-bit resolution pyramid
(see ``display.py``), choosing the level that matches its zoom, so interaction never waits for
computation.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QComboBox, QFrame, QGridLayout, QVBoxLayout, QWidget

from .session import INPUT, MODE_LABELS, UiSession

MAX_SCALE = 32.0
REGION_COLOURS = {"protect": QColor(255, 80, 255), "include": QColor(80, 255, 120),
                  "exclude": QColor(255, 90, 70)}


class ViewState(QObject):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.fit = True
        self.scale = 1.0           # device px per full-resolution px
        self.cx = 0.0
        self.cy = 0.0

    def set(self, fit: bool, scale=None, cx=None, cy=None):
        self.fit = fit
        if scale is not None:
            self.scale = scale
        if cx is not None:
            self.cx = cx
        if cy is not None:
            self.cy = cy
        self.changed.emit()


def _qimage(u8: np.ndarray) -> QImage:
    h, w, c = u8.shape
    img = QImage(u8.data, w, h, w * c, QImage.Format.Format_RGB888)
    img._keep = u8                      # keep the numpy buffer alive
    return img


def qimage_level(src, lvl: int) -> QImage:
    cache = src.__dict__.setdefault("_q", {})
    if lvl not in cache:
        cache[lvl] = _qimage(src.levels[lvl])
    return cache[lvl]


def draw_source(p: QPainter, src, W: int, H: int, s: float, cx: float, cy: float) -> None:
    """Draw the pyramid level of ``src`` that matches scale ``s`` (device px per full-res px),
    centred on full-resolution image coordinate (cx, cy) in a W x H widget."""
    per_px = s * src.scale                       # device px per level-0 source px
    lvl = 0
    if per_px < 1.0:
        lvl = min(len(src.levels) - 1, int(math.floor(math.log2(1.0 / per_px) + 1e-9)))
    step = src.scale * (2 ** lvl)                # full-res px per pixel of this level
    img = qimage_level(src, lvl)
    x0, y0 = (cx - W / 2 / s) / step, (cy - H / 2 / s) / step
    x1, y1 = (cx + W / 2 / s) / step, (cy + H / 2 / s) / step
    sx0, sy0 = max(0.0, x0), max(0.0, y0)
    sx1, sy1 = min(float(img.width()), x1), min(float(img.height()), y1)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    dx0, dy0 = (sx0 - x0) / (x1 - x0) * W, (sy0 - y0) / (y1 - y0) * H
    dx1, dy1 = (sx1 - x0) / (x1 - x0) * W, (sy1 - y0) / (y1 - y0) * H
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, per_px * (2 ** lvl) < 1.5)
    p.drawImage(QRectF(dx0, dy0, dx1 - dx0, dy1 - dy0), img, QRectF(sx0, sy0, sx1 - sx0, sy1 - sy0))


class TileView(QWidget):
    clicked = Signal(int)
    vertex = Signal(float, float)
    finished = Signal()
    hovered = Signal(float, float)

    def __init__(self, session: UiSession, index: int, state: ViewState, grid, parent=None):
        super().__init__(parent)
        self.session, self.index, self.state, self.grid = session, index, state, grid
        self.key = INPUT
        self.mode = "corrected"
        self.selected = False
        self._drag = None
        self.setMouseTracking(True)
        self.setMinimumSize(80, 60)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        state.changed.connect(self.update)

    # ------------------------------------------------------------ geometry
    def full_size(self):
        ws = self.session.ws
        if ws.input is None:
            return None
        return ws.input.shape[2], ws.input.shape[1]

    def fit_scale(self) -> float:
        fs = self.full_size()
        return 1.0 if fs is None else min(self.width() / fs[0], self.height() / fs[1])

    def effective(self):
        fs = self.full_size()
        if fs is None:
            return 1.0, 0.0, 0.0
        if self.state.fit:
            return self.fit_scale(), fs[0] / 2, fs[1] / 2
        return self.state.scale, self.state.cx, self.state.cy

    def to_image(self, pos: QPointF):
        s, cx, cy = self.effective()
        return (pos.x() - self.width() / 2) / s + cx, (pos.y() - self.height() / 2) / s + cy

    def to_widget(self, x: float, y: float) -> QPointF:
        s, cx, cy = self.effective()
        return QPointF((x - cx) * s + self.width() / 2, (y - cy) * s + self.height() / 2)

    # --------------------------------------------------------------- paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(14, 14, 16))
        ws = self.session.ws
        if ws.input is None:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Apply or skip the crop step first" if self.session.pipeline.original is not None
                       else "Open an image (Ctrl+O)")
            p.end()
            return
        key = self.display_key()
        src = self.session.source(key, self.mode)
        if src is not None:
            self._draw_source(p, src)
        else:
            p.setPen(QColor(120, 120, 120))
            c = self.grid.candidate(key)
            if key == INPUT and self.mode != "corrected":
                msg = "the original has no background model"
            elif key == INPUT or (c and c.ok):
                msg = "preparing ..."
            else:
                msg = c.error.splitlines()[0] if c and c.error else "no result yet"
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, msg)
        if self.grid.show_masks:
            self._draw_masks(p)
        self._draw_regions(p)
        self._draw_labels(p, key)
        if self.selected:
            p.setPen(QPen(QColor(74, 163, 255), 3))
            p.drawRect(self.rect().adjusted(1, 1, -2, -2))
        p.end()

    def _draw_source(self, p: QPainter, src):
        s, cx, cy = self.effective()
        draw_source(p, src, self.width(), self.height(), s, cx, cy)

    def _draw_masks(self, p: QPainter):
        m = self.session.ws.masks
        if m is None:
            return
        img = self.grid.mask_image(m)
        s, cx, cy = self.effective()
        W, H = self.width(), self.height()
        target = QRectF(-cx * s + W / 2, -cy * s + H / 2, img.width() * m.factor * s, img.height() * m.factor * s)
        p.drawImage(target, img)

    def _draw_regions(self, p: QPainter):
        for r in self.session.ws.regions:
            poly = QPolygonF([self.to_widget(x, y) for x, y in r.points])
            p.setPen(QPen(REGION_COLOURS.get(r.kind, QColor(255, 255, 0)), 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(poly)
        if self.grid.drawing:
            pts = [self.to_widget(x, y) for x, y in self.grid.drawing_points]
            p.setPen(QPen(REGION_COLOURS[self.grid.drawing], 2))
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
            for a in pts:
                p.drawEllipse(a, 3, 3)

    def display_key(self):
        return INPUT if self.grid.show_original and self.mode == "corrected" else self.key

    def _draw_labels(self, p: QPainter, key: int):
        c = self.grid.candidate(key)
        name = "Original" if key == INPUT else (c.label if c else "-")
        f = QFont(self.font())
        f.setPointSizeF(max(8.0, min(10.5, self.width() / 45)))
        p.setFont(f)
        fm = p.fontMetrics()
        pad = 4
        text = name if self.mode == "corrected" else f"{name}: {MODE_LABELS[self.mode].split(' (')[0]}"
        p.fillRect(QRectF(0, 0, fm.horizontalAdvance(text) + 2 * pad, fm.height() + 2 * pad), QColor(0, 0, 0, 160))
        p.setPen(QColor(235, 235, 235))
        p.drawText(QPointF(pad, pad + fm.ascent()), text)
        if c is not None and c.ok and c.report is not None:
            line = metric_line(c)
            y = self.height() - fm.height() - 2 * pad
            p.fillRect(QRectF(0, y, min(self.width(), fm.horizontalAdvance(line) + 2 * pad), fm.height() + 2 * pad),
                       QColor(0, 0, 0, 150))
            p.setPen(QColor(210, 210, 210))
            p.drawText(QPointF(pad, y + pad + fm.ascent()), line)
        elif c is not None and c.status in ("running", "failed", "pending", "cancelled"):
            p.setPen(QColor(230, 190, 70) if c.status != "failed" else QColor(240, 100, 90))
            p.drawText(QPointF(pad, self.height() - pad - 2), c.status)

    # -------------------------------------------------------------- events
    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.index)
            if self.grid.drawing:
                x, y = self.to_image(e.position())
                self.vertex.emit(x, y)
                return
            self._drag = (e.position(), self.effective())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.unsetCursor()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            p0, (s, cx, cy) = self._drag
            d = e.position() - p0
            self.state.set(False, s, cx - d.x() / s, cy - d.y() / s)
        else:
            x, y = self.to_image(e.position())
            self.hovered.emit(x, y)

    def mouseDoubleClickEvent(self, e):
        if self.grid.drawing:
            self.finished.emit()

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        if steps == 0 or self.full_size() is None:
            return
        s, cx, cy = self.effective()
        ns = min(max(s * (1.25 ** steps), self.fit_scale() * 0.5), MAX_SCALE)
        pos = e.position()
        ix, iy = self.to_image(pos)
        self.state.set(False, ns, ix - (pos.x() - self.width() / 2) / ns, iy - (pos.y() - self.height() / 2) / ns)

    def keyPressEvent(self, e):
        if self.grid.drawing and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finished.emit()
        elif self.grid.drawing and e.key() == Qt.Key.Key_Escape:
            self.grid.cancel_drawing()
        else:
            super().keyPressEvent(e)

    def zoom_to(self, scale):
        if scale is None:
            self.state.set(True)
            return
        s, cx, cy = self.effective()
        self.state.set(False, scale / self.devicePixelRatioF(), cx, cy)


def metric_line(c) -> str:
    v = c.report.values
    L = v["loss"]
    line = f"gradient {v['gradient']['rms_sigma_mean']:.2f} sigma"
    ranges = [x["loss_pct_range"] for x in L.get("per_channel", {}).values() if x["loss_pct_range"]]
    if L.get("loss_pct_mean") is not None and ranges:
        line += (f" | est. signal loss {L['loss_pct_mean']:.0f}% "
                 f"({min(r[0] for r in ranges):.0f}..{max(r[1] for r in ranges):.0f})")
    inj = v.get("injection")
    if inj:
        line += f" | injected lost {inj['mean_lost_pct']:.0f}%"
    line += f" | sky patches {v['colour'].get('patch_area_pct_sky', 0):.2f}%"
    if c.report.flags:
        line += "  [!]"
    return line


class Tile(QFrame):
    """A view plus its header: candidate selector."""

    def __init__(self, session: UiSession, index: int, state: ViewState, grid):
        super().__init__()
        self.session, self.index, self.grid = session, index, grid
        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.view = TileView(session, index, state, grid)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.combo)
        lay.addWidget(self.view, 1)
        self.combo.activated.connect(self._chosen)
        self.refresh()

    def refresh(self):
        keep = self.view.key
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("Original", INPUT)
        for c in self.session.ws.candidates:
            tag = "" if c.status == "done" else f"  [{c.status}]"
            self.combo.addItem(c.label + tag, c.uid)
        i = self.combo.findData(keep)
        self.combo.setCurrentIndex(i if i >= 0 else 0)
        if i < 0:
            self.view.key = INPUT
        self.combo.blockSignals(False)

    def _chosen(self, _):
        self.view.key = self.combo.currentData()
        self.view.update()
        self.grid.assignmentChanged.emit()
        self.grid.select(self.index)

    def assign(self, key: int):
        i = self.combo.findData(key)
        if i >= 0:
            self.combo.setCurrentIndex(i)
            self.view.key = key
            self.view.update()


class CompareGrid(QWidget):
    """2x2 grid (any slot can show any candidate); focus mode shows only the selected tile."""
    selectionChanged = Signal(int)
    assignmentChanged = Signal()
    modeChanged = Signal()
    regionFinished = Signal(str, list)
    hovered = Signal(float, float)

    def __init__(self, session: UiSession, parent=None):
        super().__init__(parent)
        self.session = session
        self.shared = ViewState()
        self.sync = True
        self._own: dict[int, ViewState] = {}
        self.mode = "corrected"
        self.show_original = False
        self.show_masks = False
        self.drawing: str | None = None
        self.drawing_points: list = []
        self._mask_img: tuple | None = None
        self.selected = 0
        self.focus = False
        self.grid_layout = QGridLayout(self)
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_layout.setSpacing(4)
        self.tiles: list[Tile] = []
        for i in range(4):
            t = Tile(session, i, self.shared, self)
            t.view.clicked.connect(self.select)
            t.view.vertex.connect(self._vertex)
            t.view.finished.connect(self.finish_drawing)
            t.view.hovered.connect(self.hovered)
            self.tiles.append(t)
            self.grid_layout.addWidget(t, i // 2, i % 2)
        self.tiles[0].view.selected = True
        session.candidatesChanged.connect(self.refresh_candidates)
        session.sourcesChanged.connect(self.update_all)
        session.imageChanged.connect(self._on_image)
        session.masksChanged.connect(self._on_masks)

    # ------------------------------------------------------------ helpers
    def candidate(self, key: int):
        return next((c for c in self.session.ws.candidates if c.uid == key), None)

    def update_all(self):
        for t in self.tiles:
            t.view.update()

    def refresh_candidates(self):
        for t in self.tiles:
            t.refresh()
        self.update_all()

    def _on_image(self):
        self.shared.set(True)
        for st in self._own.values():
            st.set(True)
        self._mask_img = None
        self.refresh_candidates()

    def _on_masks(self):
        self._mask_img = None
        self.update_all()

    def mask_image(self, m) -> QImage:
        if self._mask_img is None or self._mask_img[0] is not m:
            h, w = m.ashape
            rgba = np.zeros((h, w, 4), np.uint8)
            rgba[m.sky] = (60, 220, 110, 55)
            rgba[m.signal] = (255, 70, 255, 90)
            rgba[m.stars] = (255, 220, 60, 70)
            rgba[~m.valid] = (0, 0, 0, 160)
            img = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
            img._keep = rgba
            self._mask_img = (m, img)
        return self._mask_img[1]

    # ------------------------------------------------------------ actions
    def set_mode(self, mode: str):
        self.mode = mode
        if mode != "corrected":
            self.show_original = False
        for t in self.tiles:
            t.view.mode = mode
            t.view.update()
        self.modeChanged.emit()

    def set_show_original(self, on: bool):
        self.show_original = on and self.mode == "corrected"
        self.update_all()

    def set_show_masks(self, on: bool):
        self.show_masks = on
        self.update_all()

    def select(self, index: int):
        if index == -1 and self.focus:
            self.set_focus(False)
        self.selected = index
        for t in self.tiles:
            t.view.selected = (t.index == index)
            t.view.update()
            t.setVisible(not self.focus or t.index == index)
        self.selectionChanged.emit(index)

    def select_candidate(self, key):
        if self.selected >= 0 and self.selected_key() == key:
            return
        index = next((t.index for t in self.tiles if t.view.key == key), -1)
        self.select(index)

    def selected_key(self) -> int | None:
        return self.tiles[self.selected].view.key if self.selected >= 0 else None

    def assign_selected(self, key: int):
        if self.selected < 0:
            self.selected = 0
        self.tiles[self.selected].assign(key)
        self.assignmentChanged.emit()
        self.select(self.selected)

    def assign_defaults(self):
        keys = [INPUT] + [c.uid for c in self.session.ws.candidates if c.enabled][:3]
        for t, k in zip(self.tiles, keys + [INPUT] * (4 - len(keys))):
            t.assign(k)

    def set_sync(self, on: bool):
        self.sync = on
        for t in self.tiles:
            st = self.shared if on else self._own.setdefault(t.index, ViewState())
            if st is not self.shared:
                st.fit, st.scale, st.cx, st.cy = self.shared.fit, self.shared.scale, self.shared.cx, self.shared.cy
            t.view.state.changed.disconnect(t.view.update)
            t.view.state = st
            st.changed.connect(t.view.update)
        self.update_all()

    def set_focus(self, on: bool):
        self.focus = on and self.selected >= 0
        for t in self.tiles:
            t.setVisible(not self.focus or t.index == self.selected)

    def zoom_to(self, scale):
        for t in self.tiles:
            t.view.zoom_to(scale)
            if self.sync:
                break

    # ----------------------------------------------------------- drawing
    def start_drawing(self, kind: str):
        self.drawing, self.drawing_points = kind, []
        self.update_all()

    def cancel_drawing(self):
        self.drawing, self.drawing_points = None, []
        self.update_all()

    def _vertex(self, x: float, y: float):
        self.drawing_points.append((x, y))
        self.update_all()

    def finish_drawing(self):
        kind, pts = self.drawing, self.drawing_points
        self.drawing, self.drawing_points = None, []
        self.update_all()
        if kind and len(pts) >= 3:
            self.regionFinished.emit(kind, pts)
