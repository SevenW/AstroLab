# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Run siril-scripts' CosmicClarity_Native.py from its own command line, with a models folder.

Siril runs this file with ``pyscript``::

    pyscript cosmic_clarity.py <path of CosmicClarity_Native.py> [--models-dir=DIR] <CLI arguments>

The CLI arguments go unchanged to the script's ``run_cli`` (``--mode sharpen|denoise ...``), exactly as
``pyscript CosmicClarity_Native.py ...`` would.  The only addition is ``--models-dir``: the folder
of the AI4 models, which the script itself would take from the Models tab of its window.
"""
import importlib.util
import sys
from pathlib import Path


def split_argv(argv: list[str]) -> tuple[str, str, list[str]]:
    """(script path, models folder or "", the script's CLI arguments)."""
    if not argv:
        raise SystemExit("usage: cosmic_clarity.py CosmicClarity_Native.py [--models-dir=DIR] ARGS...")
    script, rest = argv[0], list(argv[1:])
    models = ""
    if rest and rest[0].startswith("--models-dir="):
        models, rest = rest[0].split("=", 1)[1], rest[1:]
    return script, models, rest


def main(argv: list[str] | None = None) -> int:
    script, models, cli = split_argv(sys.argv[1:] if argv is None else argv)
    spec = importlib.util.spec_from_file_location("cosmic_clarity_native", script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    print(f"Cosmic Clarity script {getattr(mod, 'VERSION', '?')}: {script}", flush=True)
    if models:
        def use_models_dir(_siril):
            mod.set_models_dir_override(Path(models))
        mod.load_models_dir_setting = use_models_dir
        print(f"Cosmic Clarity models folder: {models}", flush=True)
    return int(mod.run_cli(cli) or 0)


if __name__ == "__main__":
    sys.exit(main())
