# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Before/after viewer for the workflow steps outside background extraction.

One or two panes share pan and zoom (same approach as the comparison grid).  All panes use one
linked stretch computed from the step input, so a change in colour or brightness made by the step
stays visible instead of being normalised away.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QWidget

from .. import display
from .views import MAX_SCALE, ViewState, draw_source


class StagePane(QWidget):
    hovered = Signal(float, float)

    def __init__(self, viewer: "StageViewer", index: int):
        super().__init__(viewer)
        self.viewer, self.index = viewer, index
        self._drag = None
        self.setMouseTracking(True)
        self.setMinimumSize(80, 60)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        viewer.state.changed.connect(self.update)

    def effective(self):
        size = self.viewer.size
        if size is None:
            return 1.0, 0.0, 0.0
        if self.viewer.state.fit:
            return self.fit_scale(), size[0] / 2, size[1] / 2
        st = self.viewer.state
        return st.scale, st.cx, st.cy

    def fit_scale(self) -> float:
        size = self.viewer.size
        return 1.0 if size is None else min(self.width() / size[0], self.height() / size[1])

    def to_image(self, pos: QPointF):
        s, cx, cy = self.effective()
        return (pos.x() - self.width() / 2) / s + cx, (pos.y() - self.height() / 2) / s + cy

    def to_widget(self, x: float, y: float) -> QPointF:
        s, cx, cy = self.effective()
        return QPointF((x - cx) * s + self.width() / 2, (y - cy) * s + self.height() / 2)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(14, 14, 16))
        v = self.viewer
        label, src = v.labels[self.index], v.sources[self.index]
        if src is not None:
            s, cx, cy = self.effective()
            draw_source(p, src, self.width(), self.height(), s, cx, cy)
            if self.index == 0 and v.crop is not None:
                self._draw_crop(p)
        else:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect().adjusted(20, 0, -20, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       v.placeholders[self.index])
        if label:
            f = QFont(self.font())
            f.setPointSizeF(max(8.0, min(10.5, self.width() / 45)))
            p.setFont(f)
            fm = p.fontMetrics()
            pad = 4
            p.fillRect(QRectF(0, 0, fm.horizontalAdvance(label) + 2 * pad, fm.height() + 2 * pad),
                       QColor(0, 0, 0, 160))
            p.setPen(QColor(235, 235, 235))
            p.drawText(QPointF(pad, pad + fm.ascent()), label)
        p.end()

    def _draw_crop(self, p: QPainter):
        box = self.viewer.crop
        w, h = self.viewer.size
        a, b = self.to_widget(box.x0, box.y0), self.to_widget(box.x1, box.y1)
        inner = QRectF(a, b)
        outer = QRectF(self.to_widget(0, 0), self.to_widget(w, h))
        shade = QColor(0, 0, 0, 150)
        p.fillRect(QRectF(outer.left(), outer.top(), outer.width(), inner.top() - outer.top()), shade)
        p.fillRect(QRectF(outer.left(), inner.bottom(), outer.width(), outer.bottom() - inner.bottom()), shade)
        p.fillRect(QRectF(outer.left(), inner.top(), inner.left() - outer.left(), inner.height()), shade)
        p.fillRect(QRectF(inner.right(), inner.top(), outer.right() - inner.right(), inner.height()), shade)
        p.setPen(QPen(QColor(74, 163, 255), 2, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(inner)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.viewer.size is not None:
            self._drag = (e.position(), self.effective())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.unsetCursor()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            p0, (s, cx, cy) = self._drag
            d = e.position() - p0
            self.viewer.state.set(False, s, cx - d.x() / s, cy - d.y() / s)
        elif self.viewer.size is not None:
            self.hovered.emit(*self.to_image(e.position()))

    def mouseDoubleClickEvent(self, e):
        self.viewer.state.set(True)

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        if steps == 0 or self.viewer.size is None:
            return
        s, _, _ = self.effective()
        ns = min(max(s * (1.25 ** steps), self.fit_scale() * 0.5), MAX_SCALE)
        pos = e.position()
        ix, iy = self.to_image(pos)
        self.viewer.state.set(False, ns, ix - (pos.x() - self.width() / 2) / ns,
                              iy - (pos.y() - self.height() / 2) / ns)


class StageViewer(QWidget):
    """``panes`` synchronized views of same-sized images, stretched with the first image's stretch."""
    hovered = Signal(float, float)

    def __init__(self, session, panes: int = 2, parent=None):
        super().__init__(parent)
        self.session = session
        self.state = ViewState()
        self.size: tuple[int, int] | None = None
        self.crop = None
        self.labels = [""] * panes
        self.sources: list = [None] * panes
        self.placeholders = ["Open an image (Ctrl+O)"] * panes
        self._key = None
        self._generation = 0
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.panes = [StagePane(self, i) for i in range(panes)]
        for pane in self.panes:
            pane.hovered.connect(self.hovered)
            lay.addWidget(pane)

    def show_images(self, images, placeholders=None):
        """``images``: one ``(label, array or None)`` per pane; the first non-empty array sets the
        stretch.  Arrays are rendered in the background; the same arrays are not rendered twice."""
        images = list(images) + [("", None)] * (len(self.panes) - len(images))
        self.labels = [label for label, _ in images]
        if placeholders:
            self.placeholders = list(placeholders) + self.placeholders[len(placeholders):]
        key = tuple(id(a) if a is not None else None for _, a in images)
        arrays = [a for _, a in images]
        ref = next((a for a in arrays if a is not None), None)
        if key == self._key:
            self.update_all()
            return
        self._key = key
        self._generation += 1
        generation = self._generation
        new_size = None if ref is None else (ref.shape[2], ref.shape[1])
        if new_size != self.size:
            self.size = new_size
            self.state.set(True)
        self.sources = [None] * len(self.panes)
        self.update_all()
        if ref is None:
            return

        def build():
            stretch = display.make_stretch(ref)
            return [None if a is None else display.build_source_linear(a, stretch) for a in arrays]

        self.session.submit(build, on_done=lambda srcs: self._built(generation, srcs),
                            on_error=lambda e: self._failed(generation, e), track=False)

    def _built(self, generation, sources):
        if generation == self._generation:
            self.sources = sources
            self.update_all()

    def _failed(self, generation, e):
        if generation == self._generation:
            self.placeholders = [f"Could not display: {e}"] * len(self.panes)
            self.update_all()

    def set_crop(self, box):
        self.crop = box
        self.panes[0].update()

    def update_all(self):
        for pane in self.panes:
            pane.update()

    def zoom_to(self, scale):
        if scale is None:
            self.state.set(True)
            return
        s, cx, cy = self.panes[0].effective()
        self.state.set(False, scale / self.devicePixelRatioF(), cx, cy)
