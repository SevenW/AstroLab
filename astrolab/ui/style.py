# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Dark theme shared with StretchLab (same Fusion palette and accent colour) plus the workflow
step bar styling."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

ACCENT = "#3478c8"            # StretchLab highlight (52, 120, 200)
SELECT = "#4aa3ff"            # selected tile border
DONE = "#7ddc8c"
SKIPPED = "#9a9a9a"
TODO = "#6e6e6e"
MUTED = "#9a9a9a"

STYLESHEET = f"""
QToolBar#workflow {{ background: #1e1e22; border: none; border-bottom: 1px solid #2c2c32; spacing: 2px;
                     padding: 3px 6px; }}
QToolButton[step="true"] {{ color: #c8c8c8; background: transparent; border: none;
                            border-bottom: 3px solid transparent; padding: 5px 12px 4px 12px; }}
QToolButton[step="true"]:hover {{ background: #2a2a30; }}
QToolButton[step="true"]:checked {{ color: #ffffff; background: #26303c; border-bottom: 3px solid {ACCENT}; }}
QToolButton[state="done"] {{ color: {DONE}; }}
QToolButton[state="skipped"] {{ color: {SKIPPED}; }}
QLabel#stepArrow {{ color: #555; padding: 0 1px; }}
QLabel#stepHeader {{ font-size: 13pt; font-weight: 600; color: #e6e6e6; }}
QLabel#stepWhy, QLabel#hint {{ color: {MUTED}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: 1px solid #4a8ad6; border-radius: 3px;
                       padding: 5px 10px; font-weight: 600; }}
QPushButton#primary:hover {{ background: #3f86d8; }}
QPushButton#primary:disabled {{ background: #2c3a4a; color: #8a8a8a; border-color: #34465a; }}
QGroupBox {{ border: 1px solid #34343a; border-radius: 4px; margin-top: 14px; padding-top: 4px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #bdbdbd; }}
QTextBrowser, QPlainTextEdit {{ background: #1b1b1e; color: #dddddd; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    base, alt, text = QColor(30, 30, 34), QColor(40, 40, 46), QColor(220, 220, 220)
    pal.setColor(QPalette.ColorRole.Window, base)
    pal.setColor(QPalette.ColorRole.WindowText, text)
    pal.setColor(QPalette.ColorRole.Base, QColor(22, 22, 26))
    pal.setColor(QPalette.ColorRole.AlternateBase, alt)
    pal.setColor(QPalette.ColorRole.ToolTipBase, alt)
    pal.setColor(QPalette.ColorRole.ToolTipText, text)
    pal.setColor(QPalette.ColorRole.Text, text)
    pal.setColor(QPalette.ColorRole.Button, alt)
    pal.setColor(QPalette.ColorRole.ButtonText, text)
    pal.setColor(QPalette.ColorRole.Highlight, QColor(52, 120, 200))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(110, 110, 110))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(110, 110, 110))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(110, 110, 110))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)
