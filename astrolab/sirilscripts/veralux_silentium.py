# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Run the engine of siril-scripts' VeraLux_Silentium.py without its window.

Silentium has no command line: its PROCESS button calls ``SilentiumCore.apply_noise_reduction`` on
the linear image with a star mask built from Siril's ``findstar`` list.  This launcher does the same
with the values of its sliders and check boxes given as arguments.  Siril runs it with ``pyscript``::

    pyscript veralux_silentium.py <path of VeraLux_Silentium.py> [--intensity=25] [--detail=50]
        [--chroma=30 | --no-chroma] [--shadow=10] [--no-adaptive] [--no-stars] [--no-auto-starless]

The numbers are slider units (0-100) as in the window; Silentium's defaults are those above.
"""
import argparse
import importlib.util
import os
import sys


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="veralux_silentium.py")
    p.add_argument("script")
    p.add_argument("--intensity", type=float, default=25.0, help="Noise Intensity slider (0-100)")
    p.add_argument("--detail", type=float, default=50.0, help="Detail Guard slider (0-100)")
    p.add_argument("--chroma", type=float, default=30.0, help="Chroma Strength slider (0-100)")
    p.add_argument("--no-chroma", action="store_true", help="Luminance only (Chroma Denoise off)")
    p.add_argument("--shadow", type=float, default=10.0, help="Shadow Smoothness slider (0-100)")
    p.add_argument("--no-adaptive", action="store_true", help="Adaptive Noise Model off")
    p.add_argument("--no-stars", action="store_true", help="Do not protect stars found by findstar")
    p.add_argument("--no-auto-starless", action="store_true",
                   help="Keep the star mask even on fields with few stars")
    return p


def _star_list(siril, wd: str) -> str | None:
    name = "astrolab_silentium"
    for f in (name + ".lst", name):
        try:
            os.remove(os.path.join(wd, f))
        except OSError:
            pass
    try:
        siril.cmd("findstar", f"-out={name}.lst")
    except Exception as exc:
        print(f"Silentium: findstar failed ({exc})", flush=True)
        return None
    for f in (name + ".lst", name + ".lst.lst", name):
        if os.path.exists(os.path.join(wd, f)):
            return os.path.join(wd, f)
    return None


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(sys.argv[1:] if argv is None else argv)
    import numpy as np
    import sirilpy as s

    spec = importlib.util.spec_from_file_location("veralux_silentium", args.script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    core = mod.SilentiumCore
    version = getattr(getattr(mod, "SilentiumDefaults", None), "VERSION", "?")
    print(f"VeraLux Silentium {version}: {args.script}", flush=True)

    siril = s.SirilInterface()
    siril.connect()
    with siril.image_lock():
        img = siril.get_image_pixeldata()
    if img is None:
        print("ERROR: no image loaded in Siril", file=sys.stderr)
        return 1
    linear = core.normalize_input(img)
    h, w = linear.shape[-2:]

    star_mask = None
    if not args.no_stars:
        wd = siril.get_siril_wd() or os.getcwd()
        lst = _star_list(siril, wd)
        star_mask = mod.build_star_mask_from_lst(lst, (h, w)) if lst else None
        if star_mask is None:
            print("Silentium: no star list, running without star protection", flush=True)
        elif not args.no_auto_starless and float(np.max(star_mask)) < 0.1:
            print("Silentium: starless mode (few stars)", flush=True)
            star_mask = None

    rgb = linear if linear.ndim == 3 else np.array([linear, linear, linear])

    def progress(val, msg="", silent=False):
        if not silent and msg:
            print(f"Silentium: {msg} ({val}%)", flush=True)

    out = core.apply_noise_reduction(
        rgb, args.intensity, args.detail, use_adaptive_noise=not args.no_adaptive, star_mask=star_mask,
        enable_chroma=not args.no_chroma, chroma_strength=args.chroma, deep_smooth=args.shadow,
        progress_callback=progress, job_id=None, gui=None, tile_processing=True)
    if out is None:
        print("ERROR: Silentium returned no image", file=sys.stderr)
        return 1
    try:
        print(core.calculate_shadow_report(rgb, out), flush=True)
    except Exception as exc:
        print(f"Silentium: no shadow report ({exc})", flush=True)
    if linear.ndim == 2 and out.ndim == 3:
        out = out[0]
    with siril.image_lock():
        siril.set_image_pixeldata(np.ascontiguousarray(out, dtype=np.float32))
    print("VeraLux Silentium: noise reduction applied.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
