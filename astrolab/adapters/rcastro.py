# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
"""RC-Astro CLI: BlurXTerminator, NoiseXTerminator and StarXTerminator.

The CLI is a separate RC-Astro product with its own (trial) licences per tool.  Each run writes the
input as float32 FITS in a private folder and runs::

    rc-astro <bxt|nxt|sxt> --device <auto|gpu|cpu> -o out.fits --overwrite --depth 32F [options] in.fits
"""
from __future__ import annotations

import os
import re
import time

import numpy as np

from .. import fileio
from .base import RunContext, RunResult, TempDir, ToolError, find_executable, match_orientation, run_process

PRODUCTS = {"bxt": "BlurXTerminator", "nxt": "NoiseXTerminator", "sxt": "StarXTerminator"}
DEVICES = ("auto", "gpu", "cpu")


def locate() -> str | None:
    dirs = [r"C:\Program Files\RC-Astro\CLI", r"C:\Program Files\RC-Astro", "/Applications/RC-Astro/CLI",
            "/opt/rc-astro", "/usr/local/bin"]
    return find_executable(("rc-astro",), "ASTROLAB_RCASTRO", dirs)


def parse_license(text: str, product: str) -> str:
    """One line about the licence of ``product`` from the CLI banner or ``--license`` output."""
    name = PRODUCTS.get(product, product)
    for line in text.splitlines():
        if name in line and ("licen" in line.lower() or "trial" in line.lower()):
            return line.strip()
    m = re.search(r"(trial[^\n]*|not licensed[^\n]*|licensed[^\n]*)", text, re.IGNORECASE)
    return m.group(1).strip() if m else ""


class RcAstroAdapter:
    name = "rcastro"

    def __init__(self, exe: str | None = None):
        self.exe = exe or locate()
        self._licence: dict[str, str] = {}

    def available(self) -> tuple[bool, str]:
        if not self.exe or not os.path.isfile(self.exe):
            return False, "rc-astro CLI not found (install the RC-Astro CLI or set ASTROLAB_RCASTRO)"
        return True, self.exe

    def licence(self, product: str, ctx: RunContext | None = None) -> str:
        """Licence status line (cached); runs ``rc-astro <product> --license`` once."""
        if product not in self._licence:
            ok, msg = self.available()
            if not ok:
                return msg
            with TempDir() as d:
                try:
                    _, text = run_process([self.exe, product, "--license"], d, ctx or RunContext(), timeout=60)
                except ToolError as e:
                    text = str(e)
            self._licence[product] = parse_license(text, product) or "licence status unknown"
        return self._licence[product]

    def run(self, product: str, args: list[str], inp: np.ndarray, ctx: RunContext, device: str = "auto",
            header=None) -> RunResult:
        ok, msg = self.available()
        if not ok:
            raise ToolError(msg)
        if product not in PRODUCTS:
            raise ToolError(f"unknown RC-Astro product {product!r}")
        if device not in DEVICES:
            raise ToolError(f"device must be one of {', '.join(DEVICES)}")
        t0 = time.perf_counter()
        with TempDir(ctx.workdir_root) as d:
            src, dst = os.path.join(d, "in.fits"), os.path.join(d, "out.fits")
            fileio.write_fits(src, inp, header, roworder="BOTTOM-UP")
            cmd = [self.exe, product, "--device", device, "-o", dst, "--overwrite", "--depth", "32F", *args, src]
            code, text = run_process(cmd, d, ctx)
            if code != 0 or not os.path.isfile(dst):
                tail = "\n".join(text.strip().splitlines()[-8:])
                err = ToolError(f"rc-astro {product} failed (exit {code}):\n{tail}")
                err.log = text
                raise err
            img = fileio.load(dst)
        lic = parse_license(text, product)
        if lic:
            self._licence[product] = lic
        out = img.data
        if out.shape[0] == 1 and inp.shape[0] == 3:
            out = np.repeat(out, 3, axis=0)
        try:
            out, note, _ = match_orientation(inp, out, starless=product == "sxt")
        except ToolError as err:
            err.log = text
            raise
        warnings = [note] if note else []
        return RunResult(out.astype(np.float32), version=f"rc-astro {product}", runtime_s=time.perf_counter() - t0,
                         warnings=warnings, log=text, script=" ".join(os.path.basename(c) if c in (src, dst) else c
                                                                       for c in cmd))
