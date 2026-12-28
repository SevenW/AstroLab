# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""Command line: ``python -m astrolab bge image.fit`` runs the background-extraction comparison
without the GUI and prints/stores the metrics."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import masks as masks_mod
from .workspace import Workspace, default_candidates


def _fmt(v, spec=".1f", none="-"):
    return none if v is None else format(v, spec)


def table(ws: Workspace) -> str:
    rows = [("candidate", "status", "time s", "grad sigma", "loss sigma", "loss % R/G/B", "inj % R/G/B",
             "skyglow left sigma", "patches sky %", "flags")]
    for c in ws.candidates:
        if not c.ok:
            rows.append((c.label, c.status, "", "", "", "", "", "", "", c.error.splitlines()[0] if c.error else ""))
            continue
        v = c.report.values
        L = v["loss"]
        pc = L.get("per_channel", {})
        loss = "/".join(_fmt(pc[k]["loss_pct"], ".0f") for k in pc) if pc else "-"
        inj = v.get("injection")
        inj_s = "/".join(_fmt(x, ".0f") for x in inj["per_channel"].values()) if inj else "-"
        gt = v.get("gradient_test")
        rows.append((c.label, "ok", _fmt(c.runtime_s), _fmt(v["gradient"]["rms_sigma_mean"], ".2f"),
                     _fmt(L.get("dip_sigma_mean"), ".2f"), loss, inj_s,
                     _fmt(gt["residual_rms_sigma_mean"], ".2f") if gt else "-",
                     _fmt(v["colour"].get("patch_area_pct_sky"), ".2f"), "; ".join(c.report.flags)))
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(str(x).ljust(w) for x, w in zip(r, widths)) for r in rows)


def cmd_bge(args) -> int:
    ws = Workspace(args.siril, args.graxpert)
    print(f"loading {args.image} ...", flush=True)
    ws.load(args.image)
    print(f"  {ws.input.shape[2]}x{ws.input.shape[1]}x{ws.input.shape[0]}, analysis 1/{ws.masks.factor}, "
          f"masks {ws.masks.summary()}", flush=True)
    for w in ws.masks.warnings:
        print("  warning:", w)
    if args.regions:
        with open(args.regions, encoding="utf-8") as fh:
            regs = [masks_mod.Region(r["kind"], [tuple(p) for p in r["points"]]) for r in json.load(fh)]
        ws.set_regions(regs)
    status = ws.tool_status()
    wanted = set(args.tools.split(","))
    for tool, params, label in default_candidates(status["siril"][0], status["siril"][2]):
        if tool not in wanted and not (tool == "siril_native" and "siril" in wanted):
            continue
        ok, msg, _ = status[tool]
        if not ok:
            print(f"skipping {label}: {msg}")
            continue
        c = ws.add_candidate(tool, params, label)
        print(f"running {label} ...", flush=True)
        ws.run(c)
        if c.ok and args.inject:
            try:
                ws.run_injection(c)
            except Exception as e:  # noqa: BLE001
                print(f"  injection failed: {e}")
        if c.ok and args.gradient_test:
            try:
                ws.run_gradient_test(c)
            except Exception as e:  # noqa: BLE001
                print(f"  gradient test failed: {e}")
    for path in args.import_:
        ws.import_result(path)
    print()
    print(table(ws))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for c in ws.candidates:
            if c.ok:
                ws.export(c, args.out)
        print(f"\nresults written to {args.out}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("bge",):
        from .ui.mainwindow import main as gui
        return gui(argv)
    p = argparse.ArgumentParser(prog="astrolab bge")
    p.add_argument("cmd")
    p.add_argument("image")
    p.add_argument("--siril", help="path to siril-cli")
    p.add_argument("--graxpert", help="path to GraXpert")
    p.add_argument("--tools", default="siril,graxpert,reference,nox",
                   help="comma-separated: siril, graxpert, reference, nox (VeraLux Nox)")
    p.add_argument("--regions", help="JSON file with protect/include/exclude polygons")
    p.add_argument("--import", dest="import_", action="append", default=[], help="externally processed result")
    p.add_argument("--inject", action="store_true", help="run the ground-truth injection test (known blobs)")
    p.add_argument("--gradient-test", action="store_true", help="run the known-skyglow test")
    p.add_argument("--out", help="folder for results, models and manifests")
    return cmd_bge(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
