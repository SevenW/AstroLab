# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
import json
import os
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from astrolab import fileio, inject, masks as M, surface, synth, workflow
from astrolab.adapters import graxpert, nox, reference, siril
from astrolab.adapters.base import Cancelled, RunContext, RunResult, ToolError, match_orientation
from astrolab.metrics import bge
from astrolab.model import DIVIDE, derive_model
from astrolab.workspace import Workspace, default_candidates


def rect(cx, cy, hx, hy):
    return M.Region("protect", [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)])


class FileIO(unittest.TestCase):
    def test_roundtrip_preserves_range_and_orientation(self):
        rng = np.random.default_rng(0)
        d = rng.normal(0.1, 0.5, (3, 40, 60)).astype(np.float32)   # negatives and > 1 survive
        d[0, 0, 0], d[1, 5, 7] = -3.5, 12.0
        with tempfile.TemporaryDirectory() as t:
            for order in ("TOP-DOWN", "BOTTOM-UP"):
                p = os.path.join(t, f"a_{order}.fit")
                fileio.write_fits(p, d, None, roworder=order)
                back = fileio.load(p)
                np.testing.assert_array_equal(back.data, d)
                self.assertEqual(back.meta["roworder"], order)
            p = os.path.join(t, "m.fit")
            fileio.write_fits(p, d[:1], None)
            self.assertEqual(fileio.load(p).data.shape, (1, 40, 60))
            tp = os.path.join(t, "a.tif")
            fileio.write_tiff(tp, d)
            np.testing.assert_array_equal(fileio.load(tp).data, d)

    def test_rejects_nan_and_bad_channels(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "n.fit")
            d = np.zeros((3, 8, 8), np.float32)
            d[0, 0, 0] = np.nan
            fileio.write_fits(p, d)
            with self.assertRaises(ValueError):
                fileio.load(p)
            fileio.write_fits(p, np.zeros((2, 8, 8), np.float32))
            with self.assertRaises(ValueError):
                fileio.load(p)

    def test_write_fits_does_not_mutate_shared_input_during_write(self):
        from astropy.io.fits.file import _File

        data = np.linspace(0.01, 0.9, 3 * 40 * 60, dtype=np.float32).reshape(3, 40, 60)
        original = data.copy()
        writearray = _File.writearray
        observed = []

        def verify_input(file, array):
            if array.ndim >= 2:
                np.testing.assert_array_equal(data, original)
                observed.append(True)
            return writearray(file, array)

        with tempfile.TemporaryDirectory() as t, patch.object(_File, "writearray", verify_input):
            for channels in (1, 3):
                for order in ("TOP-DOWN", "BOTTOM-UP"):
                    observed.clear()
                    path = os.path.join(t, f"shared_{channels}_{order}.fit")
                    fileio.write_fits(path, data[:channels], roworder=order)
                    np.testing.assert_array_equal(fileio.load(path).data, original[:channels])
                    self.assertTrue(observed)


class Geometry(unittest.TestCase):
    def test_polygon_area(self):
        m = M.rasterize_polygon([(10, 10), (50, 10), (50, 30), (10, 30)], 1, (60, 80))
        self.assertAlmostEqual(m.sum(), 40 * 20, delta=45)
        m2 = M.rasterize_polygon([(10, 10), (50, 10), (50, 30), (10, 30)], 2, (30, 40))
        self.assertAlmostEqual(m2.sum(), 20 * 10, delta=25)

    def test_surface_fit_recovers_polynomial(self):
        X, Y = np.meshgrid(np.linspace(-1, 1, 80), np.linspace(-1, 1, 60))
        z = (0.3 + 0.2 * X - 0.1 * Y + 0.05 * X * Y + 0.02 * X ** 2).astype(np.float32)
        z2 = z.copy()
        z2[20:30, 30:50] += 1.0                                   # outlier patch
        mask = np.ones(z.shape, bool)
        mask[20:30, 30:50] = False
        c = surface.fit_surface(z2, mask, 2)
        np.testing.assert_allclose(surface.eval_surface(c, z.shape, 2), z, atol=1e-4)

    def test_masks_exclude_stars_and_border(self):
        f = synth.make_field((300, 400), stars=40)
        img = f.image.copy()
        img[:, :, :12] = 0.0                                      # zero stacking border
        m = M.build_masks(img)
        self.assertFalse(m.valid[:, :6].any())
        self.assertFalse((m.sky & m.stars).any())
        self.assertFalse((m.sky & ~m.valid).any())
        self.assertGreater(m.sky.sum(), 0.2 * m.valid.sum())

    def test_protect_region_becomes_signal_and_leaves_sky(self):
        f = synth.make_field((300, 400), stars=20)
        m = M.build_masks(f.image, [rect(200, 150, 40, 30)])
        self.assertTrue(m.signal[150 // m.factor, 200 // m.factor])
        self.assertFalse(m.sky[150 // m.factor, 200 // m.factor])


class Orientation(unittest.TestCase):
    def test_flip_corrected_and_mismatch_rejected(self):
        f = synth.make_field((200, 300), stars=60)
        fixed, note, fix = match_orientation(f.image, f.image[:, ::-1].copy())
        np.testing.assert_array_equal(fixed, f.image)
        self.assertIn("flipped", note)
        np.testing.assert_array_equal(fix(f.image[:, ::-1]), f.image)
        other = synth.make_field((200, 300), seed=99, stars=60).image
        with self.assertRaises(ToolError):
            match_orientation(f.image, other)
        with self.assertRaises(ToolError):
            match_orientation(f.image, f.image[:, :100])

    def test_strong_change_with_unambiguous_orientation_accepted(self):
        f = synth.make_field((200, 300), stars=60)
        L = f.image.mean(0)
        noise = np.random.default_rng(0).normal(0, (L - L.mean()).std(), f.image.shape[1:]).astype(np.float32)
        changed = f.image + 0.75 * noise[None]         # correlation 0.80; the flips are below 0.07
        out, note, _ = match_orientation(f.image, changed)
        self.assertIs(out, changed)
        self.assertEqual(note, "")
        changed = f.image + 1.68 * noise[None]         # correlation approximately 0.51
        correlation = np.corrcoef(L.ravel(), changed.mean(0).ravel())[0, 1]
        self.assertGreater(correlation, 0.50)
        self.assertLess(correlation, 0.52)
        for candidate in (changed, changed[:, ::-1]):
            out, _, _ = match_orientation(f.image, candidate)
            np.testing.assert_array_equal(out, changed)
        with self.assertRaises(ToolError):              # correlation below 0.50
            match_orientation(f.image, f.image + 1.9 * noise[None])
        ambiguous = f.image + 1.43 * noise[None] + 0.7 * f.image[:, ::-1]
        best = np.corrcoef(L.ravel(), ambiguous.mean(0).ravel())[0, 1]
        second = np.corrcoef(L.ravel(), ambiguous.mean(0)[::-1].ravel())[0, 1]
        self.assertGreater(best, 0.50)
        self.assertLess(best - second, 0.20)
        with self.assertRaisesRegex(ToolError, "next best .*lead of 0.20"):
            match_orientation(f.image, ambiguous)
        with self.assertRaises(ToolError):              # ambiguous vertical orientation
            match_orientation(f.image, f.image + f.image[:, ::-1])
        with self.assertRaises(ToolError):              # blank output (SyQon Prism on a 26 MP image)
            match_orientation(f.image, np.full_like(f.image, 0.0375))


class Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = synth.make_field((500, 700), seed=3, nebula_amp=0.012, stars=120)
        H, W = cls.f.image.shape[1:]
        cls.regions = [rect(0.55 * W, 0.45 * H, 0.36 * W, 0.32 * H), rect(0.30 * W, 0.70 * H, 0.20 * W, 0.16 * H)]
        cls.masks = M.build_masks(cls.f.image, cls.regions)

    def run_ref(self, **spec):
        r = reference.run(self.f.image, spec, RunContext(masks=self.masks))
        a = M.downsample(r.model, self.masks.factor)
        return r, bge.evaluate(self.f.image, r.output, self.masks, a)

    def test_reference_flattens_gradient_and_model_is_consistent(self):
        r, rep = self.run_ref(method="rbf", use_mask=True)
        g = rep.values["gradient"]
        self.assertGreater(g["improvement"], 5.0)
        self.assertLess(g["rms_sigma_mean"], 1.0)
        self.assertTrue(rep.values["model_recovery"]["consistent"])
        self.assertIn("absorbed", rep.maps)

    def test_overfitting_model_scores_higher_signal_loss_than_stiff_model(self):
        _, naive = self.run_ref(method="rbf", use_mask=False, grid=24, smoothing=0.0)
        _, stiff = self.run_ref(method="poly", degree=2, use_mask=True)
        n, s = naive.values["loss"]["loss_pct_mean"], stiff.values["loss"]["loss_pct_mean"]
        self.assertGreater(n, 40.0)
        self.assertLess(s, 5.0)                                   # a stiff model cannot copy the nebula
        self.assertGreater(n - s, 40.0)
        self.assertIn("model follows nebulosity (estimated signal loss)", naive.flags)

    def test_loss_estimate_brackets_truth(self):
        r, rep = self.run_ref(method="rbf", use_mask=True)
        sky = self.masks.full("sky")
        removed = self.f.image - r.output
        truth = []
        for c in range(3):
            err = ((removed[c] - removed[c][sky].mean())
                   - (self.f.gradient[c] - self.f.gradient[c][sky].mean())).ravel()
            n = self.f.nebula[c].ravel()
            truth.append(100 * np.linalg.lstsq(np.stack([n, np.ones_like(n)], 1), err, rcond=None)[0][0])
        per = [rep.values["loss"]["per_channel"][k] for k in "RGB"]
        est = [p["loss_pct"] for p in per]
        self.assertEqual(int(np.argmax(est)), int(np.argmax(truth)))
        for p, t in zip(per, truth):
            lo, hi = p["loss_pct_range"]
            self.assertLessEqual(lo - 3, t)
            self.assertGreaterEqual(hi + 3, t)
            self.assertLess(abs(p["loss_pct"] - t), 20.0)

    def test_clipping_and_dark_regions_are_flagged(self):
        out = self.f.image.copy()
        out[:, 100:260, 150:420] -= 0.05
        out = np.clip(out, 0, 1)
        rep = bge.evaluate(self.f.image, out, self.masks, None)
        self.assertTrue(any("dark" in x or "negative" in x for x in rep.flags))

    def test_colour_patches_on_sky_are_detected(self):
        clean, base = self.run_ref(method="rbf", use_mask=True)
        self.assertLess(base.values["colour"]["patch_area_pct_sky"], 0.5)
        self.assertFalse(any("colour patches" in x for x in base.flags))
        out = clean.output.copy()
        y0, y1, x0, x1 = 20, 90, 30, 130                          # reddish patch on clean sky
        out[0, y0:y1, x0:x1] += 0.006
        out[2, y0:y1, x0:x1] -= 0.006
        rep = bge.evaluate(self.f.image, out, self.masks, None)
        self.assertGreater(rep.values["colour"]["patch_area_pct_sky"], 0.5)
        self.assertTrue(any("colour patches" in x for x in rep.flags))
        self.assertEqual(rep.patches[0]["hue"], "red")


class Injection(unittest.TestCase):
    def test_lost_fraction_matches_known_attenuation(self):
        f = synth.make_field((400, 600), seed=5, nebula_amp=0.0, stars=50)
        m = M.build_masks(f.image)
        blobs = inject.place_blobs(m, amp_sigma=10)
        add = inject.blob_image(f.image.shape[1:], blobs, 3)
        base = f.image
        res = inject.lost_fractions(base + add, base, blobs, m.factor)
        self.assertLess(abs(res["mean_lost_pct"]), 1.0)
        res = inject.lost_fractions(base + 0.6 * add, base, blobs, m.factor)
        self.assertAlmostEqual(res["mean_lost_pct"], 40.0, delta=1.0)

    def test_blobs_are_placed_on_clean_sky(self):
        f = synth.make_field((400, 600), seed=6, stars=80)
        m = M.build_masks(f.image)
        for b in inject.place_blobs(m):
            self.assertTrue(m.sky[int(b.cy // m.factor), int(b.cx // m.factor)])


class DeriveModel(unittest.TestCase):
    def test_subtract_and_divide(self):
        i = np.full((1, 4, 4), 0.5, np.float32)
        o = np.full((1, 4, 4), 0.4, np.float32)
        np.testing.assert_allclose(derive_model(i, o), 0.1, atol=1e-6)
        np.testing.assert_allclose(derive_model(i, o, DIVIDE), 1.25, atol=1e-6)


class SirilSpec(unittest.TestCase):
    def test_commands_match_documented_syntax(self):
        self.assertEqual(" ".join(siril.SirilSample(interp="rbf", samples=30, smooth=0.3).args()),
                         "-rbf -samples=30 -tolerance=1 -smooth=0.3 -mode=subtract")
        self.assertEqual(siril.SirilSample(interp="poly", degree=3, random=True, border="5%").args(),
                         ["3", "-samples=20", "-tolerance=1", "-random", "-border=5%", "-mode=subtract"])
        a = siril.SirilAuto(protect=False, simplified=True, degree=2).args()
        self.assertEqual(a[0], "-auto")
        self.assertIn("-noprotect", a)
        self.assertNotIn("-protect_threshold=0.05", a)
        self.assertIn("-simplified", a)
        self.assertIn("-degree=2", a)
        self.assertEqual(siril.spec_from_dict(siril.spec_to_dict(siril.SirilAuto(scale=7))).scale, 7)

    def test_script_requires_version_and_uses_legacy_sample_syntax(self):
        self.assertTrue(siril.script_text(siril.SirilAuto(), None).startswith("requires 1.5.0"))
        txt = siril.script_text(siril.SirilSample(), None)
        self.assertTrue(txt.startswith("requires 1.5.0"))
        self.assertIn("load in.fit", txt)
        self.assertIn("save out", txt)
        legacy = siril.script_text(siril.SirilSample(), (1, 4, 6))
        self.assertTrue(legacy.startswith("requires 1.2.0"))
        self.assertIn("subsky -rbf -samples=20 -tolerance=1 -smooth=0.5", legacy)
        self.assertNotIn("-mode", legacy)
        for spec in (siril.SirilSample(mode=DIVIDE), siril.SirilSample(random=True),
                     siril.SirilSample(gradient=True), siril.SirilSample(border="50")):
            with self.assertRaisesRegex(ToolError, "require 1.5.0"):
                siril.script_text(spec, (1, 4, 6))
        self.assertEqual(siril.parse_version("siril 1.5.0-rc1 (x)"), (1, 5, 0))

    def test_spcc_script_quotes_names_and_plate_solves_only_when_needed(self):
        spec = siril.SpccSpec(monosensor="Sony IMX411/455/461/533/571", focal=265, catalog="localgaia")
        txt = siril.spcc_script(spec, solved=False)
        self.assertEqual(txt.splitlines(), [
            "requires 1.4.0", "load in.fit", "platesolve -focal=265",
            'spcc -catalog=localgaia "-monosensor=Sony IMX411/455/461/533/571" "-whiteref=Average Spiral Galaxy"',
            "save out"])
        self.assertNotIn("platesolve", siril.spcc_script(spec, solved=True))
        self.assertIn("platesolve -force", siril.spcc_script(replace(spec, platesolve="always"), solved=True))
        with self.assertRaisesRegex(ToolError, "no plate solution"):
            siril.spcc_script(replace(spec, platesolve="never"), solved=False)
        with self.assertRaisesRegex(ToolError, "quotes"):
            siril.spcc_script(replace(spec, whiteref='x" -y'), solved=True)
        osc = siril.SpccSpec(sensor_type="osc", oscsensor="ZWO ASI2600MC", monosensor="ignored")
        line = siril.spcc_script(osc, solved=True).splitlines()[2]
        self.assertIn('"-oscsensor=ZWO ASI2600MC"', line)
        self.assertNotIn("monosensor", line)

    def test_spcc_log_parsing(self):
        log = "\n".join([
            "log: Running command: spcc_list monosensor", "log: Mono Sensors", "log: Generic mono sensor",
            "log: Sony IMX411/455/461/533/571", "log: Running command: spcc_list redfilter", "log: Red Filters",
            "log: Astronomik R", "progress: 10%", "log: Script execution finished successfully."])
        self.assertEqual(siril.parse_spcc_lists(log, ("monosensor", "redfilter")),
                         {"monosensor": ["Generic mono sensor", "Sony IMX411/455/461/533/571"],
                          "redfilter": ["Astronomik R"]})
        run = "\n".join([   # excerpt of a Siril 1.4.6 run on M45
            "log: Up is +177.91 deg CounterclockWise wrt. N", "log: Resolution:      2.986 arcsec/px",
            "log: Focal length:  259.73 mm", "log: Siril solve succeeded.", "T", "progress: 0.46%",
            'log: SPCC will use mono senor "Sony IMX411/455/461/533/571" and filters "ToupTek R" and "ToupTek B',
            "log: Found a solution for color calibration using 1673 stars. Factors:",
            "log: K0: 0.900", "log: White balance factors:", "log: K0: 0.922", "log: K1: 0.944", "log: K2: 1.000",
            "log: Background reference:", "log: B0: +3.00079e-03", "log: B1: +2.14966e-03", "log: B2: +5.27129e-06",
            "log: Spectrophotometric Color Calibration succeeded."])
        s = siril.parse_spcc_summary(run)
        self.assertEqual(s["white_balance"], [0.922, 0.944, 1.0])
        self.assertAlmostEqual(s["background"][0], 3.00079e-3)
        self.assertEqual((s["stars"], s["resolution"], s["focal"], s["rotation"]), ("1673", "2.986", "259.73", "+177.91"))
        self.assertTrue(s["solved"] and s["calibrated"])
        self.assertEqual(s["sensor"], 'mono sensor "Sony IMX411/455/461/533/571" and filters "ToupTek R" and "ToupTek B"')
        self.assertNotIn("progress", siril.log_lines(run))


FAKE_TOOL = r'''
import json, os, sys
import numpy as np
from astropy.io import fits
args = sys.argv[1:]
log = os.path.join(os.environ["FAKE_LOG"])
with open(log, "a") as fh:
    fh.write(json.dumps(args) + "\n")
if args == ["--version"]:
    print("siril 1.5.0"); sys.exit(0)
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "fail":
    print("error: boom"); sys.exit(3)
if mode == "slow":
    import time; time.sleep(30)
if "-s" in args:       # siril: -d dir -s script
    d = args[args.index("-d") + 1]
    script = open(os.path.join(d, args[args.index("-s") + 1])).read()
    with open(log, "a") as fh:
        fh.write(json.dumps({"script": script, "cwd": os.getcwd()}) + "\n")
    data = fits.getdata(os.path.join(d, "in.fit")).astype(np.float32)
    fits.PrimaryHDU(data - 0.01, header=fits.getheader(os.path.join(d, "in.fit"))).writeto(os.path.join(d, "out.fit"), overwrite=True)
else:                  # graxpert: in.fits -cli ... -output out
    d = os.getcwd()
    if os.environ.get("FAKE_GRA_WARNING") == "1":
        print("LinAlgWarning: Ill-conditioned matrix: result may not be accurate.")
    data = fits.getdata(os.path.join(d, args[0])).astype(np.float32)
    hdr = fits.getheader(os.path.join(d, args[0]))
    flip = os.environ.get("FAKE_FLIP") == "1"
    out = data[:, ::-1] if flip else data
    fits.PrimaryHDU(out - 0.02, header=hdr).writeto(os.path.join(d, "out.fits"), overwrite=True)
    fits.PrimaryHDU(np.full_like(data, 0.02), header=hdr).writeto(os.path.join(d, "out_background.fits"), overwrite=True)
'''


def make_fake(tmp: str) -> str:
    py = os.path.join(tmp, "fake_tool.py")
    with open(py, "w") as fh:
        fh.write(FAKE_TOOL)
    if os.name == "nt":
        exe = os.path.join(tmp, "fake tool.cmd")                  # a space in the path on purpose
        with open(exe, "w") as fh:
            fh.write(f'@"{sys.executable}" "{py}" %*\r\n')
    else:
        exe = os.path.join(tmp, "fake tool.sh")
        with open(exe, "w") as fh:
            fh.write(f'#!/bin/sh\nexec "{sys.executable}" "{py}" "$@"\n')
        os.chmod(exe, 0o755)
    return exe


class ExternalAdapters(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.exe = make_fake(self.tmp.name)
        self.log = os.path.join(self.tmp.name, "calls.log")
        os.environ["FAKE_LOG"] = self.log
        os.environ.pop("FAKE_MODE", None)
        os.environ.pop("FAKE_FLIP", None)
        os.environ.pop("FAKE_GRA_WARNING", None)
        self.img = synth.make_field((120, 160), stars=40).image

    def tearDown(self):
        for k in ("FAKE_MODE", "FAKE_FLIP", "FAKE_LOG", "FAKE_GRA_WARNING"):
            os.environ.pop(k, None)
        self.tmp.cleanup()

    def calls(self):
        with open(self.log) as fh:
            return [json.loads(x) for x in fh.read().splitlines()]

    def test_siril_runs_script_in_isolated_folder_and_derives_model(self):
        ad = siril.SirilAdapter(self.exe)
        res = ad.run(self.img, siril.SirilAuto(scale=6), RunContext())
        np.testing.assert_allclose(self.img - res.output, 0.01, atol=1e-6)
        self.assertEqual(res.model_source, "derived")
        self.assertIn("1.5.0", res.version)
        script = next(c for c in self.calls() if isinstance(c, dict))
        self.assertIn("subsky -auto -scale=6", script["script"])
        self.assertTrue(any("automatic model fits the whole image" in w for w in res.warnings))
        self.assertFalse(os.path.exists(script["cwd"]))            # temp folder removed

    def test_siril_failure_and_cancel_and_version_gate(self):
        ad = siril.SirilAdapter(self.exe)
        os.environ["FAKE_MODE"] = "fail"
        with self.assertRaises(ToolError) as e:
            ad.run(self.img, siril.SirilSample(), RunContext())
        self.assertIn("boom", str(e.exception))
        os.environ["FAKE_MODE"] = "slow"
        ctx = RunContext()
        threading.Timer(1.0, ctx.cancel.set).start()
        with self.assertRaises(Cancelled):
            ad.run(self.img, siril.SirilSample(), ctx)
        ad._version = (1, 4, 0)
        with self.assertRaises(ToolError) as e:
            ad.run(self.img, siril.SirilAuto(), RunContext())
        self.assertIn("1.5.0", str(e.exception))

    def test_graxpert_ai_runs_installed_model_directly(self):
        root = os.path.join(self.tmp.name, "bge-ai-models")
        for version in ("1.9.0", "1.10.0"):
            directory = os.path.join(root, version)
            os.makedirs(directory)
            with open(os.path.join(directory, "model.onnx"), "wb"):
                pass

        test = self

        class FakeSession:
            def __init__(self, path, providers):
                test.assertIn("1.9.0", path)
                test.assertEqual(providers, ["CPUExecutionProvider"])

            def run(self, outputs, feed):
                test.assertEqual(feed["gen_input_image"].shape, (1, 256, 256, 3))
                return [np.zeros((1, 256, 256, 3), dtype=np.float32)]

        ad = graxpert.GraXpertAdapter(self.exe)
        with patch.object(graxpert, "user_data_dir", return_value=self.tmp.name), \
             patch.object(graxpert.onnxruntime, "InferenceSession", FakeSession):
            self.assertTrue(ad.available()[0])
            self.assertEqual(graxpert.locate_model()[1], "1.10.0")
            for image in (self.img, self.img[:1]):
                res = ad.run(image, graxpert.GraXpertSpec(smoothing=0.1, ai_version="1.9.0"), RunContext())
                self.assertEqual(res.model.shape, image.shape)
                self.assertEqual(res.model_source, "native")
                self.assertIn("1.9.0", res.version)
                np.testing.assert_allclose(res.output, np.clip(image - res.model + res.model.mean(), 0, 1),
                                           atol=1e-6)
            res = ad.run(self.img, graxpert.GraXpertSpec(mode=DIVIDE, ai_version="1.9.0"), RunContext())
            expected = self.img / res.model * self.img.mean(axis=(1, 2), keepdims=True)
            np.testing.assert_allclose(res.output, np.clip(expected, 0, 1), atol=1e-6)
            with self.assertRaisesRegex(ToolError, "not found"):
                ad.run(self.img, graxpert.GraXpertSpec(ai_version="2.0.0"), RunContext())
            with self.assertRaisesRegex(ToolError, "zero median absolute deviation"):
                ad.run(np.full((1, 64, 64), 0.1, np.float32), graxpert.GraXpertSpec(), RunContext())

    def test_graxpert_ai_reports_missing_model_and_cancellation(self):
        ad = graxpert.GraXpertAdapter(self.exe)
        with patch.object(graxpert, "user_data_dir", return_value=self.tmp.name):
            self.assertFalse(ad.available()[0])
            with self.assertRaisesRegex(ToolError, "models unavailable"):
                ad.run(self.img, graxpert.GraXpertSpec(), RunContext())
            directory = os.path.join(self.tmp.name, "bge-ai-models", "1.0.1")
            os.makedirs(directory)
            with open(os.path.join(directory, "model.onnx"), "wb"):
                pass
            ctx = RunContext()
            ctx.cancel.set()
            with self.assertRaises(Cancelled):
                ad.run(self.img, graxpert.GraXpertSpec(), ctx)

    def test_graxpert_classical_writes_preferences_from_sky_mask(self):
        ad = graxpert.GraXpertAdapter(self.exe)
        m = M.build_masks(self.img)
        os.environ["FAKE_FLIP"] = "1"
        res = ad.run(self.img, graxpert.GraXpertSpec(method="rbf", grid=8), RunContext(masks=m))
        args = self.calls()[-1]
        self.assertIn("-preferences_file", args)
        self.assertTrue(any("not fully validated" in w for w in res.warnings))
        self.assertFalse(any("ill-conditioned" in w for w in res.warnings))
        self.assertTrue(any("flipped" in w for w in res.warnings))
        self.assertEqual(res.model_source, "native")
        np.testing.assert_allclose(self.img - res.output, 0.02, atol=1e-6)
        pts = graxpert.classical_points(m, 8)
        self.assertGreater(len(pts), 10)
        for x, y in pts:
            self.assertTrue(m.sky[y // m.factor, x // m.factor])

    def test_graxpert_classical_surfaces_ill_conditioning_warning(self):
        os.environ["FAKE_GRA_WARNING"] = "1"
        ad = graxpert.GraXpertAdapter(self.exe)
        m = M.build_masks(self.img)
        res = ad.run(self.img, graxpert.GraXpertSpec(method="rbf", grid=8), RunContext(masks=m))
        self.assertTrue(any("ill-conditioned" in w for w in res.warnings))


class GradientTest(unittest.TestCase):
    def test_ideal_and_do_nothing_tools(self):
        f = synth.make_field((400, 600), seed=4, stars=50)
        m = M.build_masks(f.image, [rect(300, 200, 120, 80)])
        g = inject.make_gradient(f.image.shape[1:], m, 40.0)
        self.assertLess(abs(float(g.mean())), 1e-6)
        self.assertAlmostEqual(float(np.ptp(g[1]) / m.sigma[1]), 40.0 * 0.7, delta=0.5)   # tint 0.7 on G
        base = f.image
        ideal = inject.gradient_test(base + 0.0, base, g, m, {"R": 0.003, "G": 0.003, "B": 0.003})
        self.assertLess(ideal["residual_rms_sigma_mean"], 0.01)
        self.assertGreater(ideal["per_channel"]["R"]["removed_pct"], 99.0)
        lazy = inject.gradient_test(base + g, base, g, m, {"R": 0.003, "G": 0.003, "B": 0.003})
        self.assertGreater(lazy["residual_rms_sigma_mean"], 5.0)
        self.assertLess(abs(lazy["per_channel"]["R"]["removed_pct"]), 5.0)

    def test_workspace_gradient_test_prefers_flexible_model(self):
        f = synth.make_field((400, 600), seed=4, stars=50)
        H, W = f.image.shape[1:]
        ws = Workspace()
        ws.set_image(f.image, None, "s.fit")
        ws.set_regions([rect(0.55 * W, 0.45 * H, 0.3 * W, 0.28 * H)])
        res = {}
        for name, spec in (("poly1", dict(method="poly", degree=1)), ("rbf", dict(method="rbf", use_mask=True))):
            c = ws.add_candidate("reference", spec, name)
            ws.run(c)
            res[name] = ws.run_gradient_test(c)
            self.assertIn("gradient_test", c.report.values)
        # a glow is not a plane: the flexible model leaves less of it behind
        self.assertLess(res["rbf"]["residual_rms_sigma_mean"], res["poly1"]["residual_rms_sigma_mean"])


class SirilBridgeTest(unittest.TestCase):
    def test_round_trip_flips_rows_and_keeps_range(self):
        import types
        from astrolab import siril_bridge
        sent = {}

        class Iface:
            def __init__(self):
                self.arr = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5)[:1].repeat(3, 0)
                self.arr[0, 0, 0] = -2.0

            def connect(self):
                return True

            def get_image_pixeldata(self):
                return self.arr

            def image_lock(self):
                import contextlib
                return contextlib.nullcontext()

            def undo_save_state(self, label):
                sent["undo"] = label

            def set_image_pixeldata(self, a):
                sent["data"] = a
        fake = types.SimpleNamespace(SirilInterface=Iface)
        sys.modules["sirilpy"] = fake
        try:
            b = siril_bridge.SirilBridge()
            data = b.get_image()
            np.testing.assert_array_equal(data, b.s.arr[:, ::-1])       # bottom-up -> top-down, unclipped
            self.assertEqual(data[0, -1, 0], -2.0)
            b.send(data, "label")
            np.testing.assert_array_equal(sent["data"], b.s.arr)
            self.assertEqual(sent["undo"], "label")
        finally:
            del sys.modules["sirilpy"]


class WorkspaceFlow(unittest.TestCase):
    def test_regions_are_published_after_the_mask_rebuild(self):
        ws = Workspace()
        ws.set_image(synth.make_field((120, 160), stars=10).image)
        region = rect(80, 60, 10, 10)
        started, finish = threading.Event(), threading.Event()
        build_masks = M.build_masks

        def delayed_build(*args, **kwargs):
            started.set()
            if not finish.wait(30):
                raise RuntimeError("test timed out waiting to rebuild masks")
            return build_masks(*args, **kwargs)

        with patch.object(M, "build_masks", side_effect=delayed_build):
            worker = threading.Thread(target=ws.set_regions, args=([region],))
            worker.start()
            try:
                self.assertTrue(started.wait(30))
                self.assertEqual(ws.regions, [])
            finally:
                finish.set()
                worker.join(timeout=30)
        self.assertFalse(worker.is_alive())
        self.assertEqual(ws.regions, [region])

    def test_sensitivity_rebuilds_masks_and_marks_masked_fit_for_rerun(self):
        ws = Workspace()
        ws.set_image(synth.make_field((180, 240), stars=20).image)
        region = rect(120, 90, 12, 12)
        ws.set_regions([region], replace(ws.mask_params, signal_sigma=3.0))
        c = ws.add_candidate("reference", dict(method="poly", degree=2, use_mask=True), "poly")
        ws.run(c)
        self.assertTrue(c.ok, c.error)
        old_signal, old_sky = ws.masks.signal.sum(), ws.masks.sky.sum()
        ws.set_regions(ws.regions, replace(ws.mask_params, signal_sigma=0.8))
        self.assertGreater(ws.masks.signal.sum(), old_signal)
        self.assertLess(ws.masks.sky.sum(), old_sky)
        self.assertTrue(ws.masks.signal[90, 120])
        self.assertTrue(any("rerun" in warning for warning in c.warnings))
        ws.run(c)
        self.assertTrue(c.ok, c.error)
        self.assertFalse(any("sky mask changed" in warning for warning in c.warnings))

    def test_mask_change_during_fit_marks_result_for_rerun(self):
        ws = Workspace()
        ws.set_image(synth.make_field((120, 160), stars=10).image)
        c = ws.add_candidate("reference", dict(use_mask=True), "masked")
        started, finish = threading.Event(), threading.Event()

        def delayed_run(inp, spec, ctx):
            started.set()
            if not finish.wait(30):
                raise RuntimeError("test timed out waiting for mask update")
            return RunResult(inp.copy(), np.zeros_like(inp))

        with patch.object(reference, "run", side_effect=delayed_run):
            worker = threading.Thread(target=ws.run, args=(c,))
            worker.start()
            try:
                self.assertTrue(started.wait(30))
                ws.set_regions([], replace(ws.mask_params, signal_sigma=1.5))
            finally:
                finish.set()
                worker.join(timeout=30)
        self.assertFalse(worker.is_alive())
        self.assertTrue(c.ok, c.error)
        self.assertTrue(any("sky mask changed" in warning for warning in c.warnings))

    def test_correction_strength_and_injection_use_the_same_blend(self):
        img = synth.make_field((180, 240), stars=20).image
        ws = Workspace()
        ws.set_image(img)
        c = ws.add_candidate("reference", dict(method="poly"), "blend")

        def fake_run(inp, spec, ctx):
            return RunResult(inp * np.float32(0.8), np.full_like(inp, 0.01))

        with patch.object(reference, "run", side_effect=fake_run):
            for strength, factor in ((0.0, 1.0), (0.5, 0.9), (1.0, 0.8)):
                c.strength = strength
                ws.run(c)
                self.assertTrue(c.ok, c.error)
                np.testing.assert_allclose(c.output, img * np.float32(factor), atol=1e-7)
                self.assertEqual(c.model_source, "native" if strength == 1.0 else "derived")
            c.strength = 0.5
            ws.run(c)
            result = ws.run_injection(c)
            self.assertAlmostEqual(result["mean_lost_pct"], 10.0, delta=0.1)
            with patch.object(inject, "gradient_test", wraps=inject.gradient_test) as gradient_test:
                ws.run_gradient_test(c)
                with_gradient, without_gradient, gradient = gradient_test.call_args.args[:3]
                np.testing.assert_allclose(with_gradient, (img + gradient) * np.float32(0.9), atol=1e-7)
                np.testing.assert_array_equal(without_gradient, c.output)
            with tempfile.TemporaryDirectory() as t:
                paths = ws.export(c, t)
                np.testing.assert_array_equal(fileio.load(paths["image"]).data, c.output)
                with open(os.path.splitext(paths["image"])[0] + ".json", encoding="utf-8") as fh:
                    self.assertEqual(json.load(fh)["candidate"]["correction_strength"], 0.5)
        c.strength = 1.1
        ws.run(c)
        self.assertEqual(c.status, "failed")
        self.assertIn("correction strength", c.error)

    def test_partial_divide_result_uses_an_effective_derived_model(self):
        img = synth.make_field((120, 160), stars=10).image
        ws = Workspace()
        ws.set_image(img)
        c = ws.add_candidate("reference", {}, "divide")
        c.strength = 0.5
        with patch.object(reference, "run",
                          side_effect=lambda inp, spec, ctx: RunResult(
                              inp * np.float32(0.8), np.full_like(inp, 1.25), correction=DIVIDE)):
            ws.run(c)
        self.assertTrue(c.ok, c.error)
        self.assertEqual(c.model_source, "derived")
        np.testing.assert_allclose(c.model, derive_model(img, c.output, DIVIDE), atol=1e-6)

    def test_default_auto_candidate_depends_on_siril_version(self):
        for available, version in ((False, None), (True, (1, 4, 6))):
            candidates = default_candidates(available, version)
            self.assertEqual(candidates[1][0], "siril_native")
            self.assertIn("Python", candidates[1][2])
        self.assertEqual(default_candidates(True, (1, 5, 0))[1][0], "siril")

    def test_python_auto_runs_without_siril_and_honours_cancellation(self):
        from astrolab.siril_bge import extract_background

        img = synth.make_field((96, 128), stars=10).image
        ws = Workspace()
        ws.siril.exe = None
        ws.set_image(img)
        spec = siril.SirilAuto(simplified=True, degree=2)
        c = ws.add_candidate("siril_native", siril.spec_to_dict(spec), "Siril automatic (Python)")
        ws.run(c)
        self.assertTrue(c.ok, c.error)
        expected = extract_background(img, method="auto", simplified=True, degree=2)
        np.testing.assert_allclose(c.output, expected.output)
        self.assertTrue(any("Python adaptation" in warning for warning in c.warnings))
        ctx = RunContext()
        ctx.cancel.set()
        with self.assertRaises(Cancelled):
            siril.run_native_auto(img, spec, ctx)

    def test_run_inject_export_and_rescoring_on_new_regions(self):
        f = synth.make_field((400, 560), seed=8, stars=60)
        ws = Workspace()
        ws.set_image(f.image, None, "synthetic.fit")
        events = []
        ws.listeners.append(lambda e, p: events.append(e))
        c = ws.add_candidate("reference", dict(method="rbf", use_mask=True), "ref")
        ws.run(c)
        self.assertTrue(c.ok, c.error)
        self.assertEqual(c.model.shape[1:], tuple(s // ws.masks.factor for s in f.image.shape[1:]))
        res = ws.run_injection(c)
        self.assertIn("mean_lost_pct", res)
        before = c.report.values["loss"].get("available")
        H, W = f.image.shape[1:]
        ws.set_regions([rect(0.55 * W, 0.45 * H, 0.3 * W, 0.28 * H)])
        self.assertTrue(c.report.values["loss"]["available"])
        self.assertNotEqual(before, None)
        with tempfile.TemporaryDirectory() as t:
            paths = ws.export(c, t)
            self.assertTrue(os.path.isfile(paths["image"]) and os.path.isfile(paths["model"]))
            manifest = json.load(open(os.path.splitext(paths["image"])[0] + ".json"))
            self.assertEqual(manifest["candidate"]["tool"], "reference")
            self.assertEqual(manifest["regions"][0]["kind"], "protect")
            np.testing.assert_allclose(fileio.load(paths["image"]).data, c.output)
        self.assertIn("candidate", events)

    def test_unavailable_tool_fails_cleanly(self):
        ws = Workspace(siril_exe="Z:/nope/siril-cli.exe")
        ws.siril.exe = None
        ws.set_image(synth.make_field((200, 300), stars=20).image)
        c = ws.add_candidate("siril", siril.spec_to_dict(siril.SirilAuto()), "x")
        ws.run(c)
        self.assertEqual(c.status, "failed")
        self.assertIn("not found", c.error)

    def test_import_result_aligned_and_scored(self):
        f = synth.make_field((300, 420), seed=9, stars=40)
        ws = Workspace()
        ws.set_image(f.image, None, "s.fit")
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "pix.fit")
            fileio.write_fits(p, (f.image - 0.01)[:, ::-1], None)       # flipped, as some tools save
            c = ws.import_result(p, "PixInsight ABE")
        self.assertTrue(c.ok, c.error)
        self.assertTrue(any("flipped" in w for w in c.warnings))
        self.assertEqual(c.model_source, "derived")


class NoxBackground(unittest.TestCase):
    class FakeSiril:
        def __init__(self, version=(1, 4, 6)):
            self._version, self.commands = version, []

        def available(self):
            return True, "siril"

        def version(self):
            return self._version

        def run_lab(self, inp, header, commands, ctx, need=None, what="", must_change=False,
                    starless=False):
            self.commands += commands
            out = (inp - self.ramp + np.float32(0.001)).astype(np.float32)
            return RunResult(out, version="Siril 1.4.6", log="log: VeraLux Nox 1.1.0: /s/VeraLux_Nox.py")

    def test_spec_args_and_validation(self):
        self.assertEqual(nox.NoxSpec().args(), ["--auto"])
        self.assertEqual(nox.NoxSpec(auto=False, stiffness=3.25, rejection=20, automask=False).args(),
                         ["--stiffness=3.25", "--aggression=20", "--no-automask"])
        for bad in (dict(stiffness=0.5), dict(rejection=101)):
            with self.assertRaises(ToolError):
                nox.NoxSpec(**bad).validate()

    def test_workspace_runs_nox_launcher_and_derives_model(self):
        img = synth.make_field((120, 160), stars=10).image
        ramp = np.linspace(0, 0.02, img.shape[-1], dtype=np.float32)[None, None, :]
        fake = self.FakeSiril()
        fake.ramp = ramp
        ws = Workspace()
        ws.siril = fake
        ws.set_image(img + ramp)
        with patch.object(nox, "locate", return_value="/s/VeraLux_Nox.py"):
            self.assertEqual(ws.tool_status()["nox"], (True, "/s/VeraLux_Nox.py", None))
            c = ws.add_candidate("nox", nox.spec_to_dict(nox.NoxSpec()), "VeraLux Nox")
            ws.run(c)
        self.assertTrue(c.ok, c.error)
        launcher = os.path.join(os.path.dirname(nox.__file__), "..", "sirilscripts", "veralux_nox.py")
        self.assertTrue(os.path.isfile(launcher))
        self.assertEqual(fake.commands, [f"pyscript {siril._quote(os.path.abspath(launcher))} /s/VeraLux_Nox.py --auto"])
        self.assertEqual(c.tool_version, "Siril 1.4.6, VeraLux_Nox.py 1.1.0")
        self.assertEqual(c.model_source, "derived")
        expected = M.downsample(np.broadcast_to(ramp, img.shape), ws.masks.factor) - np.float32(0.001)
        np.testing.assert_allclose(c.model, expected, atol=1e-5)
        self.assertTrue(any("whole image" in w for w in c.warnings))

    def test_status_needs_script_and_python_capable_siril(self):
        ws = Workspace()
        ws.siril = self.FakeSiril()
        with patch.object(nox, "locate", return_value=None):
            ok, msg, _ = ws.tool_status()["nox"]
            self.assertFalse(ok)
            self.assertIn("VeraLux_Nox.py not found", msg)
            ws.set_image(synth.make_field((96, 128), stars=10).image)
            c = ws.add_candidate("nox", nox.spec_to_dict(nox.NoxSpec()), "VeraLux Nox")
            ws.run(c)
            self.assertEqual(c.status, "failed")
            self.assertIn("not found", c.error)
        ws.siril = self.FakeSiril((1, 3, 6))
        with patch.object(nox, "locate", return_value="/s/VeraLux_Nox.py"):
            ok, msg, _ = ws.tool_status()["nox"]
        self.assertFalse(ok)
        self.assertIn("1.4", msg)

    def test_nox_launcher_runs_engine_without_window(self):
        import contextlib
        import types
        from astrolab.sirilscripts import veralux_nox
        fake = ("import numpy as np\nVERSION = '1.1.0'\nSEEN = {}\n"
                "def parse_lst(path):\n"
                "    with open(path) as fh:\n"
                "        return [{'FWHMx': 2.0, 'FWHMy': 3.0}] if fh.read() == 'stars' else []\n"
                "class NoxCore:\n"
                "    normalize_input_img = staticmethod(lambda img: img.astype(np.float32))\n"
                "    estimate_sky_noise = staticmethod(lambda ch: 0.01)\n"
                "    remove_stars = staticmethod(lambda img, stars, sigma, scale=1.0: (img * 0 + 0.5, 0.02))\n"
                "    @staticmethod\n"
                "    def calculate_heuristics(img, star_mask=None, fwhm_val=3.0):\n"
                "        SEEN['tune'] = (float(img.mean()), fwhm_val)\n"
                "        return 2.26, 40.6\n"
                "class NoxWorker:\n"
                "    def run(self):\n"
                "        SEEN['p'] = dict(self.p)\n"
                "        SEEN['model'] = None if self.model_img is None else float(self.model_img.mean())\n"
                "        self.progress.emit('Solving', 30)\n"
                "        self.finished.emit(self.img - 0.1, None, 'REPORT')\n")
        rgb = np.random.default_rng(1).random((3, 6, 8)).astype(np.float32) + 0.2
        with tempfile.TemporaryDirectory() as d:
            script = os.path.join(d, "VeraLux_Nox.py")
            with open(script, "w", encoding="utf-8") as fh:
                fh.write(fake)
            state = {}

            class Iface:
                def connect(self):
                    pass

                def image_lock(self):
                    return contextlib.nullcontext()

                def get_image_pixeldata(self):
                    return state["img"].copy()

                def set_image_pixeldata(self, a):
                    state["out"] = a

                def get_siril_wd(self):
                    return d

                def cmd(self, *a):
                    state["cmds"].append(" ".join(a))
                    if a[0] == "findstar":
                        with open(os.path.join(d, a[1].split("=", 1)[1]), "w") as fh:
                            fh.write("stars")
            with patch.dict(sys.modules, {"sirilpy": types.SimpleNamespace(SirilInterface=Iface)}):
                state.update(img=rgb, cmds=[])
                self.assertEqual(veralux_nox.main([script, "--auto"]), 0)
                seen = sys.modules["veralux_nox"].SEEN
                self.assertEqual(state["cmds"], [f"findstar -out={veralux_nox.STAR_LIST}", "clearstar"])
                self.assertFalse(os.path.exists(os.path.join(d, veralux_nox.STAR_LIST)))
                self.assertEqual(state["out"].shape, (3, 6, 8))
                np.testing.assert_allclose(state["out"], rgb - 0.1, rtol=1e-6)
                self.assertEqual(seen["tune"], (0.5, 2.5))          # auto-tune on the star-free copy
                self.assertEqual((seen["p"]["stiffness"], seen["p"]["aggression"], seen["model"]), (2.3, 41, 0.5))
                state.update(img=rgb[1], cmds=[])
                self.assertEqual(veralux_nox.main([script, "--stiffness=3", "--aggression=20", "--no-automask"]), 0)
                seen = sys.modules["veralux_nox"].SEEN
                self.assertEqual(state["out"].shape, (6, 8))
                self.assertEqual((seen["p"]["stiffness"], seen["p"]["aggression"], seen["p"]["automask"],
                                  seen["model"]), (3.0, 20.0, False, None))


class WorkflowCore(unittest.TestCase):
    def test_detect_crop_removes_ragged_stacking_borders(self):
        img = synth.make_field((200, 300), seed=3, stars=20).image
        clean = workflow.detect_crop(img)
        self.assertTrue(clean.is_full(300, 200))
        img[:, :9, :] = 0
        img[:, :, 290:] = 0
        img[:, 9:60, :4] = 0                          # ragged: only part of the left edge is empty
        box = workflow.detect_crop(img)
        self.assertEqual(box.margins(300, 200), (4, 9, 10, 0))
        self.assertFalse(workflow.empty_pixels(img[:, box.y0:box.y1, box.x0:box.x1]).any())
        self.assertEqual(workflow.detect_crop(img, margin=3).margins(300, 200), (7, 12, 13, 3))

    def test_crop_stage_strips_plate_solution(self):
        from astropy.io import fits
        hdr = fits.Header({"CTYPE1": "RA---TAN", "CRVAL1": 56.7, "CRVAL2": 24.1, "CD1_1": 1e-3, "FOCALLEN": 265})
        self.assertTrue(workflow.has_wcs(hdr))
        stage = workflow.Stage(np.ones((3, 64, 80), np.float32), hdr, "m45.fit")
        out = workflow.crop_stage(stage, workflow.CropBox.from_margins(80, 64, 2, 3, 4, 5))
        self.assertEqual(out.data.shape, (3, 56, 74))
        self.assertEqual(out.meta["crop"], (2, 3, 4, 5))
        self.assertFalse(workflow.has_wcs(out.header))
        self.assertEqual(out.header["FOCALLEN"], 265)
        self.assertTrue(workflow.has_wcs(stage.header))     # the original is untouched
        self.assertIs(workflow.crop_stage(stage, workflow.CropBox(0, 0, 80, 64)).data, stage.data)
        with self.assertRaises(ValueError):
            workflow.CropBox.from_margins(80, 64, 40, 0, 30, 0)

    def test_pipeline_passes_nearest_output_and_drops_later_results(self):
        p = workflow.Pipeline()
        a = np.zeros((3, 32, 32), np.float32)
        p.reset(workflow.Stage(a, label="Original"))
        self.assertIs(p.input_for("color").data, a)
        p.set_output("crop", workflow.Stage(a + 1, label="crop"))
        p.set_output("bge", workflow.Stage(a + 2, label="bge"))
        p.skip("color")
        self.assertEqual(p.state("color"), "skipped")
        self.assertEqual(float(p.input_for("deconv").data[0, 0, 0]), 2.0)
        p.set_output("stars", workflow.Stage(a + 3, label="stars"))
        self.assertEqual(p.final().label, "stars")
        dropped = p.set_output("bge", workflow.Stage(a + 4, label="bge 2"))
        self.assertEqual(dropped, ["color", "stars"])
        self.assertEqual(p.final().label, "bge 2")
        self.assertEqual(p.history(), [("crop", "crop"), ("bge", "bge 2")])
        self.assertEqual(p.clear_output("crop"), ["crop", "bge"])
        self.assertEqual(p.final().label, "Original")

    def test_stretchlab_command(self):
        self.assertEqual(workflow.stretchlab_command("/x/run_stretchlab.sh", "/d/a b.fit", "/d/s.fit", "/d/t.fit"),
                         ["/bin/bash", "/x/run_stretchlab.sh", "/d/a b.fit", "--starless", "/d/s.fit",
                          "--stars", "/d/t.fit"])
        self.assertEqual(workflow.stretchlab_command(r"C:\S L\run_stretchlab.bat", r"C:\d\a b.fit"),
                         'cmd.exe /s /c ""C:\\S L\\run_stretchlab.bat" "C:\\d\\a b.fit""')
        with tempfile.TemporaryDirectory() as t:
            script = os.path.join(t, "run_stretchlab.bat" if sys.platform == "win32" else "run_stretchlab.sh")
            open(script, "w").close()
            with patch.dict(os.environ, {"ASTROLAB_STRETCHLAB": t}):
                self.assertEqual(workflow.find_stretchlab(), script)


if __name__ == "__main__":
    unittest.main()
