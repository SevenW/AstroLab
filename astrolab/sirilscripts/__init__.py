# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Small sirilpy launchers that AstroLab runs with Siril's ``pyscript`` command.

They run inside Siril's own Python, never in AstroLab's, and import the siril-scripts file whose path
is their first argument.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def path(name: str) -> str:
    """Absolute path of a launcher in this folder."""
    return os.path.join(HERE, name)
