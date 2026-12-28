# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Run the engine of siril-scripts' VeraLux_Nox.py without its window.

VeraLux Nox is VeraLux's gradient reduction: an elastic-membrane model of the background, subtracted
from the linear image.  It has no command line.  Its window runs ``findstar``, removes the stars from
a copy of the image (used only to model the background), optionally sets stiffness and signal
rejection with AUTO-CALCULATE, and solves the membrane in ``NoxWorker.run``.  This launcher takes the
same steps with the same functions, without Qt.  Siril runs it with ``pyscript``::

    pyscript veralux_nox.py <path of VeraLux_Nox.py> [--auto] [--stiffness=2.0] [--aggression=50]
        [--no-automask]

``--auto`` computes stiffness and signal rejection as AUTO-CALCULATE does (the two values given are
then ignored).  Otherwise they are the sliders' values; 2.0 and 50% are what the window opens with.
"""
import argparse
import importlib.util
import os
import sys
import types

STAR_LIST = "astrolab_nox_stars.lst"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="veralux_nox.py")
    p.add_argument("script")
    p.add_argument("--auto", action="store_true", help="AUTO-CALCULATE stiffness and signal rejection")
    p.add_argument("--stiffness", type=float, default=2.0, help="Membrane stiffness (1.0-4.0)")
    p.add_argument("--aggression", type=float, default=50.0, help="Signal rejection power (0-100%%)")
    p.add_argument("--no-automask", action="store_true",
                   help="PSF auto-masking off: model the background on the image with its stars")
    return p


def _remove(path: str):
    for f in (path, path + ".lst"):
        try:
            os.remove(f)
        except OSError:
            pass


def _stars(siril, mod, wd: str) -> list:
    """Stars of Siril's ``findstar``, parsed by the script (``[]`` when there are none)."""
    path = os.path.join(wd, STAR_LIST)
    _remove(path)
    try:
        siril.cmd("findstar", f"-out={STAR_LIST}")
    except Exception as exc:
        print(f"Nox: findstar failed ({exc})", flush=True)
        return []
    found = next((f for f in (path, path + ".lst") if os.path.exists(f)), None)
    stars = mod.parse_lst(found) if found else []
    try:
        siril.cmd("clearstar")
    except Exception:
        pass
    _remove(path)
    return stars


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(sys.argv[1:] if argv is None else argv)
    import numpy as np
    import sirilpy as s

    spec = importlib.util.spec_from_file_location("veralux_nox", args.script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    core = mod.NoxCore
    print(f"VeraLux Nox {getattr(mod, 'VERSION', '?')}: {args.script}", flush=True)

    siril = s.SirilInterface()
    siril.connect()
    with siril.image_lock():
        img = siril.get_image_pixeldata()
    if img is None:
        print("ERROR: no image loaded in Siril", file=sys.stderr)
        return 1
    shape = img.shape
    if img.ndim == 3:
        img = img[0] if shape[0] == 1 else img.transpose(1, 2, 0)
    raw_peak = float(np.nanmax(img)) if img.size else 0.0
    full = core.normalize_input_img(img)
    norm_peak = float(np.nanmax(full)) if full.size else 0.0
    data_scale = norm_peak / raw_peak if raw_peak > 0 else 1.0

    wd = siril.get_siril_wd() or os.getcwd()
    stars = _stars(siril, mod, wd)
    fwhm = 4.0
    if stars:
        fwhm = max(1.0, float(np.median([(st["FWHMx"] + st["FWHMy"]) / 2.0 for st in stars])))
        print(f"Nox: measured FWHM = {fwhm:.2f} px ({len(stars)} stars)", flush=True)
    else:
        print(f"Nox: findstar returned no stars; using the default FWHM of {fwhm:.1f} px", flush=True)

    star_free, removal = None, "OFF"
    if not args.no_automask and stars:
        try:
            g = full[:, :, 1] if full.ndim == 3 else full
            sky_sigma = core.estimate_sky_noise(g)
            if sky_sigma > 0:
                copy, frac = core.remove_stars(full, stars, sky_sigma, data_scale)
                if frac > 0.4:
                    print(f"Nox: star mask would cover {frac * 100:.0f}% of the frame; star removal skipped",
                          flush=True)
                else:
                    star_free, removal = copy, f"{len(stars)} stars, {frac * 100:.1f}% of pixels"
                    print(f"Nox: {removal} removed for the background estimate", flush=True)
        except Exception as exc:
            print(f"Nox: star removal skipped: {exc}", flush=True)

    stiffness, aggression = args.stiffness, args.aggression
    if args.auto:
        tune = star_free if star_free is not None else full
        stiff, aggr = core.calculate_heuristics(tune, star_mask=None, fwhm_val=fwhm)
        # The window puts the values on its sliders: stiffness in tenths (1.0-4.0), rejection in whole %.
        stiffness = max(10, min(40, int(round(stiff * 10)))) / 10.0
        aggression = int(round(aggr))
        print(f"Auto-Tune (Linear Physics): Stiffness={stiff:.2f}, Rejection Power={aggr:.1f}%", flush=True)

    result = {}

    def progress(msg, val):
        print(f"Nox: {msg} ({val}%)", flush=True)

    def finished(corrected, model, report):
        result.update(corrected=corrected, report=report)

    # NoxWorker is a QThread; its run() only uses these attributes, so it runs here without Qt.
    worker = types.SimpleNamespace(
        siril=siril, wd=wd, img=full, user_mask=None, model_img=star_free,
        p={"aggression": aggression, "stiffness": stiffness, "automask": not args.no_automask,
           "star_mask_data": None, "fwhm_val": fwhm, "star_removal_info": removal},
        progress=types.SimpleNamespace(emit=progress), finished=types.SimpleNamespace(emit=finished))
    mod.NoxWorker.run(worker)
    out = result.get("corrected")
    if out is None:
        print(f"ERROR: VeraLux Nox failed: {result.get('report', 'no result')}", file=sys.stderr)
        return 1
    for line in str(result.get("report", "")).splitlines():
        if line.strip():
            print(line, flush=True)
    if out.ndim == 3:
        out = out.transpose(2, 0, 1)
    with siril.image_lock():
        siril.set_image_pixeldata(np.ascontiguousarray(out.reshape(shape), dtype=np.float32))
    print("VeraLux Nox: gradient reduction applied.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
