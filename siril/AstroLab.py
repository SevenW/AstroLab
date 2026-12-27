# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Siril (>= 1.4) script: open the current Siril image in AstroLab.

Install: in Siril, Preferences > Scripts, add the folder containing this file to the script
directories, then run it from the Scripts menu.  Choose a result in AstroLab and use
File > Send selected result to Siril (undo works in Siril).

NOTE: first version, not yet tested against a live Siril instance.
"""
import os
import sys

import sirilpy

for pkg in ("numpy", "scipy", "PySide6", "astropy", "tifffile"):
    try:
        sirilpy.ensure_installed(pkg)
    except Exception as e:  # noqa: BLE001
        print(f"AstroLab: could not ensure {pkg}: {e}")

try:
    REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:   # some script runners do not define __file__
    REPO = os.environ.get("ASTROLAB_HOME", "")
if REPO and REPO not in sys.path:
    sys.path.insert(0, REPO)

from astrolab.ui.mainwindow import main  # noqa: E402

main(["--siril"])
