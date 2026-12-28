# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Side panels: candidate list, metrics report, trade-off plot and the parameter dialog."""
from __future__ import annotations

import html

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QComboBox,
                               QLineEdit, QSpinBox, QTextBrowser, QWidget)

CHOICES = {"interp": ["rbf", "poly"], "mode": ["subtract", "divide"],
           ("graxpert", "method"): ["ai", "rbf", "splines", "kriging"],
           ("reference", "method"): ["rbf", "poly"], ("reference", "correction"): ["subtract", "divide"]}
LABELS = {("nox", "auto"): "auto-calculate (sets the two below)", ("nox", "rejection"): "signal rejection (%)",
          ("nox", "automask"): "PSF auto-masking"}
RANGES = {("nox", "stiffness"): (1.0, 4.0), ("nox", "rejection"): (0, 100)}
PALETTE = [QColor(80, 170, 255), QColor(255, 170, 60), QColor(110, 220, 130), QColor(240, 90, 120),
           QColor(190, 130, 255), QColor(70, 220, 220), QColor(230, 220, 90), QColor(200, 200, 200)]


class ParamDialog(QDialog):
    """Generic parameter editor built from a dict of defaults (bool, int, float, str)."""

    def __init__(self, title: str, tool: str, params: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.tool = tool
        self.widgets: dict = {}
        form = QFormLayout(self)
        for key, val in params.items():
            if key == "method" and tool in ("siril", "siril_native"):
                continue                                   # fixed by the candidate type
            w = self._widget(key, val)
            self.widgets[key] = (w, val)
            form.addRow(LABELS.get((tool, key), key.replace("_", " ")), w)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _widget(self, key, val):
        choices = CHOICES.get((self.tool, key)) or CHOICES.get(key)
        lo, hi = RANGES.get((self.tool, key), (-1_000_000, 1_000_000))
        if isinstance(val, bool):
            w = QCheckBox()
            w.setChecked(val)
        elif choices:
            w = QComboBox()
            w.addItems(choices)
            w.setCurrentText(str(val))
        elif isinstance(val, int):
            w = QSpinBox()
            w.setRange(int(lo), int(hi))
            w.setValue(val)
        elif isinstance(val, float):
            w = QDoubleSpinBox()
            w.setDecimals(4)
            w.setRange(lo, hi)
            w.setSingleStep(0.1 if abs(val) >= 0.1 else 0.01)
            w.setValue(val)
        else:
            w = QLineEdit(str(val))
        return w

    def values(self) -> dict:
        out = {}
        for key, (w, orig) in self.widgets.items():
            if isinstance(w, QCheckBox):
                out[key] = w.isChecked()
            elif isinstance(w, QComboBox):
                out[key] = w.currentText()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                out[key] = w.value()
            else:
                out[key] = w.text()
        return out


def _f(v, spec=".1f", none="-"):
    return none if v is None else format(v, spec)


def metrics_html(c) -> str:
    if c is None:
        return "<i>No candidate selected.</i>"
    out = [f"<h3>{html.escape(c.label)}</h3>"]
    out.append(f"<p>{html.escape(c.tool_version or c.tool)} &middot; {c.runtime_s:.1f} s &middot; "
               f"strength: {c.strength * 100:g}% &middot; model: {c.model_source}"
               + (" (output minus input)" if c.model_source == "derived" else " (written by the tool)") + "</p>")
    if c.status == "failed":
        return "".join(out) + f"<p style='color:#e66'>Failed:<br><pre>{html.escape(c.error)}</pre></p>"
    if c.status != "done" or c.report is None:
        return "".join(out) + f"<p>{html.escape(c.status)}</p>"
    v = c.report.values
    if c.report.flags:
        out.append("<p style='color:#e8b84a'><b>Flags</b><ul>" +
                   "".join(f"<li>{html.escape(x)}</li>" for x in c.report.flags) + "</ul></p>")
    if c.warnings:
        out.append("<p style='color:#aaa'>" + "<br>".join(html.escape(w) for w in c.warnings) + "</p>")
    g = v["gradient"]
    out.append("<b>Residual gradient on sky</b> (smaller is better; units: noise sigma)<table cellpadding=2>"
               "<tr><td></td><td>input</td><td>output</td></tr>")
    for k, d in g["per_channel"].items():
        out.append(f"<tr><td>{k}</td><td>{_f(d['input_rms_sigma'], '.2f')}</td><td>{_f(d['output_rms_sigma'], '.2f')}</td></tr>")
    out.append("</table>")
    L = v["loss"]
    out.append("<br><b>Signal loss</b> (nebulosity absorbed by the model)")
    if not L.get("available"):
        out.append("<p style='color:#aaa'>No nebula region defined. Draw a <i>protect</i> region around the "
                   "nebulosity (Regions menu).</p>")
    else:
        out.append(f"<p style='color:#aaa'>nebula region = {L['signal_area_pct']:.1f}% of the image. Estimate = bracket "
                   "between a sky-trend extrapolation and a smooth interpolation; midpoint first.</p>"
                   "<table cellpadding=2><tr><td></td><td>loss %</td><td>bracket %</td><td>dip (sigma)</td>"
                   "<td>nebula height (sigma)</td></tr>")
        for k, d in L["per_channel"].items():
            rng = d["loss_pct_range"]
            out.append(f"<tr><td>{k}</td><td><b>{_f(d['loss_pct'], '.0f')}</b></td>"
                       f"<td>{'-' if not rng else f'{rng[0]:.0f} .. {rng[1]:.0f}'}</td>"
                       f"<td>{_f(d['dip_sigma'], '.2f')}</td><td>{_f(d['signal_sigma'], '.1f')}</td></tr>")
        out.append("</table>")
        if L.get("model_detail_signal_over_sky") is not None:
            out.append(f"<p>model detail inside nebula / on sky: {_f(L['model_detail_signal_over_sky'], '.1f')}x "
                       f"(near 1 = smooth)</p>")
    inj = v.get("injection")
    if inj:
        out.append("<br><b>Injection test</b> (known synthetic signal, ground truth)<table cellpadding=2>"
                   "<tr><td>blob</td><td>sigma px</td>" +
                   "".join(f"<td>{k} lost %</td>" for k in inj["per_channel"]) + "</tr>")
        for b in inj["blobs"]:
            out.append(f"<tr><td>{b['colour']}</td><td>{b['sigma_px']:.0f}</td>" +
                       "".join(f"<td>{_f(x, '.0f')}</td>" for x in b["lost_pct"]) + "</tr>")
        out.append(f"<tr><td><b>mean</b></td><td></td>" +
                   "".join(f"<td><b>{_f(x, '.1f')}</b></td>" for x in inj["per_channel"].values()) + "</tr></table>")
    gt = v.get("gradient_test")
    if gt:
        out.append(f"<br><b>Gradient test</b> (known skyglow of {gt['amp_sigma']:g} sigma added; ideal = no change)"
                   "<table cellpadding=2><tr><td></td><td>left over (sigma rms)</td><td>removed %</td>"
                   "<td>nebula signal lost %</td></tr>")
        for k, d in gt["per_channel"].items():
            out.append(f"<tr><td>{k}</td><td>{_f(d['residual_rms_sigma'], '.2f')}</td><td>{_f(d['removed_pct'], '.0f')}</td>"
                       f"<td>{_f(d.get('signal_lost_pct'), '.1f')}</td></tr>")
        out.append("</table>")
    o = v["over_subtraction"]
    out.append("<br><b>Over-subtraction and clipping</b><table cellpadding=2>"
               f"<tr><td>dark area, all</td><td>{_f(o['dark_frac_all_pct'], '.2f')} %</td></tr>"
               f"<tr><td>dark area, in nebula</td><td>{_f(o['dark_frac_signal_pct'], '.2f')} %</td></tr>"
               f"<tr><td>dark area, star halos</td><td>{_f(o['dark_frac_star_halo_pct'], '.2f')} %</td></tr>"
               f"<tr><td>negative pixels</td><td>{o['negative_pct']:.3f} % (input {o['negative_pct_input']:.3f})</td></tr>"
               f"<tr><td>saturated pixels</td><td>{o['saturated_pct']:.3f} % (input {o['saturated_pct_input']:.3f})</td></tr></table>")
    col = v["colour"]
    if "model_chroma" in col:
        mc = col["model_chroma"]
        out.append("<br><b>Colour</b><table cellpadding=2>"
                   f"<tr><td>model colour variation, sky / nebula (sigma)</td><td>{_f(mc['sky_rms_sigma'], '.2f')} / {_f(mc['signal_rms_sigma'], '.2f')}</td></tr>"
                   f"<tr><td>colour patches on sky</td><td>{_f(col['patch_area_pct_sky'], '.2f')} % (input {_f(col['patch_area_pct_sky_input'], '.2f')})</td></tr>"
                   f"<tr><td>colour patches in nebula</td><td>{_f(col['patch_area_pct_signal'], '.1f')} %</td></tr>"
                   f"<tr><td>patch threshold</td><td>{col['threshold_sigma']:g} sigma</td></tr></table>")
        if c.report.patches:
            out.append("<p>Largest patches:</p><table cellpadding=2><tr><td>x,y</td><td>area %</td><td>peak sigma</td>"
                       "<td>hue</td><td>in nebula</td></tr>")
            for p in c.report.patches[:8]:
                out.append(f"<tr><td>{p['x']:.0f},{p['y']:.0f}</td><td>{p['area_pct']:.2f}</td>"
                           f"<td>{p['peak_sigma']:.1f}</td><td>{p['hue']}</td><td>{100 * p['in_signal']:.0f}%</td></tr>")
            out.append("</table>")
    mr = v["model_recovery"]
    if mr["residual_rms_sigma"] is not None:
        out.append(f"<p style='color:#aaa'>model vs input-output: {mr['residual_rms_sigma']:.2f} sigma "
                   f"({'consistent' if mr['consistent'] else 'inconsistent'})</p>")
    return "".join(out)


class MetricsPanel(QTextBrowser):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenLinks(False)
        self.setStyleSheet("QTextBrowser { background:#1b1b1e; color:#ddd; }")

    def show_candidate(self, c):
        self.setHtml(metrics_html(c))


class TradeoffPlot(QWidget):
    """Residual gradient (x) against estimated signal loss (y); the Pareto front is drawn."""
    picked = Signal(int)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setMinimumHeight(190)
        self.setMouseTracking(True)
        self._pts: list = []
        self.selected = -1

    def _data(self):
        rows = []
        for i, c in enumerate(self.session.ws.candidates):
            if not c.ok or c.report is None:
                continue
            v = c.report.values
            L = v["loss"]
            if L.get("loss_pct_mean") is None:
                continue
            ranges = [d["loss_pct_range"] for d in L["per_channel"].values() if d["loss_pct_range"]]
            inj = v.get("injection")
            rows.append((c, v["gradient"]["rms_sigma_mean"], L["loss_pct_mean"],
                         min(r[0] for r in ranges), max(r[1] for r in ranges),
                         inj["mean_lost_pct"] if inj else None, i))
        return rows

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(27, 27, 30))
        rows = self._data()
        self._pts = []
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        p.setFont(f)
        L, R, T, B = 46, 10, 18, 30
        W, H = self.width() - L - R, self.height() - T - B
        p.setPen(QColor(170, 170, 170))
        p.drawText(QPointF(L, 12), "Trade-off: lower left is better")
        if not rows or W < 20 or H < 20:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Run candidates and define a nebula region\nto see the trade-off")
            p.end()
            return
        xs = [r[1] for r in rows]
        ys = [r[3] for r in rows] + [r[4] for r in rows] + [r[2] for r in rows] + [r[5] for r in rows if r[5] is not None]
        xmax = max(max(xs) * 1.15, 0.5)
        ymin, ymax = min(min(ys), 0.0) - 3, max(max(ys), 10.0) + 3

        def X(x):
            return L + x / xmax * W

        def Y(y):
            return T + H - (y - ymin) / (ymax - ymin) * H
        p.setPen(QPen(QColor(70, 70, 75), 1))
        p.drawRect(QRectF(L, T, W, H))
        p.setPen(QColor(150, 150, 150))
        p.drawText(QPointF(L, self.height() - 8), "residual gradient on sky (noise sigma)")
        p.save()
        p.translate(12, T + H)
        p.rotate(-90)
        p.drawText(QPointF(0, 0), "estimated signal loss %")
        p.restore()
        for yv in (0, 25, 50, 75, 100):
            if ymin < yv < ymax:
                p.setPen(QPen(QColor(55, 55, 60), 1))
                p.drawLine(QPointF(L, Y(yv)), QPointF(L + W, Y(yv)))
                p.setPen(QColor(130, 130, 130))
                p.drawText(QPointF(L - 28, Y(yv) + 4), f"{yv}")
        pareto = sorted(((r[1], r[2]) for r in rows), key=lambda t: t[0])
        front, best = [], float("inf")
        for x, y in pareto:
            if y < best:
                front.append((x, y))
                best = y
        if len(front) > 1:
            p.setPen(QPen(QColor(120, 120, 130), 1, Qt.PenStyle.DashLine))
            for a, b in zip(front, front[1:]):
                p.drawLine(QPointF(X(a[0]), Y(a[1])), QPointF(X(b[0]), Y(b[1])))
        for k, (c, x, y, lo, hi, inj, idx) in enumerate(rows):
            col = PALETTE[idx % len(PALETTE)]
            p.setPen(QPen(col, 1.5))
            p.drawLine(QPointF(X(x), Y(lo)), QPointF(X(x), Y(hi)))
            p.setBrush(col)
            r = 6 if c.uid == self.selected else 4.5
            p.drawEllipse(QPointF(X(x), Y(y)), r, r)
            if inj is not None:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(QRectF(X(x) - 4, Y(inj) - 4, 8, 8))
            p.setPen(QColor(220, 220, 220))
            p.drawText(QPointF(X(x) + 8, Y(y) - 4), c.label[:26])
            self._pts.append((X(x), Y(y), c.uid))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QColor(130, 130, 130))
        p.drawText(QPointF(L + 4, T + H - 5), "dot = estimate, bar = bracket, square = injection test")
        p.end()

    def mousePressEvent(self, e):
        best = min(self._pts, key=lambda t: (t[0] - e.position().x()) ** 2 + (t[1] - e.position().y()) ** 2,
                   default=None)
        if best and (best[0] - e.position().x()) ** 2 + (best[1] - e.position().y()) ** 2 < 400:
            self.picked.emit(best[2])
