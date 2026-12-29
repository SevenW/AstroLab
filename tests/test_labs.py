# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
import os
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from astrolab import labs, synth
from astrolab.adapters import labref, rcastro, siril
from astrolab.adapters.base import Cancelled, ImageMismatchError, RunContext, RunResult, ToolError, match_orientation
from astrolab.metrics import lab as lm


def field(shape=(256, 256), stars=70, seed=3):
    return synth.make_field(shape, seed=seed, stars=stars, noise=0.003).image


class LabMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = field()
        cls.ref = lm.analyse_input(cls.img)

    def test_reference_finds_stars_and_noise(self):
        self.assertGreater(len(self.ref.stars), 10)
        self.assertGreater(self.ref.fwhm, 1.5)
        self.assertGreater(self.ref.noise, 0)

    def test_identity_output_is_neutral(self):
        for step in ("deconv", "denoise"):
            v = lm.evaluate(step, self.ref, self.img, self.img.copy())
            self.assertAlmostEqual(v["fwhm_ratio"], 1.0, places=3)
            self.assertAlmostEqual(v["sky_shift"], 0.0, places=6)
        self.assertAlmostEqual(lm.evaluate("denoise", self.ref, self.img, self.img)["noise_reduction"], 1.0, 5)

    def test_richardson_lucy_sharpens_and_amplifies_noise(self):
        out = labref.richardson_lucy(self.img, self.ref.fwhm, 30, RunContext())
        v = lm.evaluate("deconv", self.ref, self.img, out)
        self.assertLess(v["fwhm_ratio"], 0.95)
        self.assertGreater(v["noise_gain"], 1.0)

    def test_denoise_reduces_noise_and_blur_widens_stars(self):
        from scipy import ndimage
        out = labref.starlet_denoise(self.img, 3.0, 4, 1.0, RunContext())
        v = lm.evaluate("denoise", self.ref, self.img, out)
        self.assertGreater(v["noise_reduction"], 2.0)
        blur = ndimage.gaussian_filter(self.img, (0, 2, 2))
        b = lm.evaluate("denoise", self.ref, self.img, blur)
        self.assertGreater(b["fwhm_ratio"], v["fwhm_ratio"])
        best = lm.rank("denoise", {1: v, 2: b})
        self.assertEqual(best["fwhm_ratio"], 1)

    def test_signal_loss_ignores_pedestal_but_sees_lost_structure(self):
        f = synth.make_field((256, 256), seed=3, stars=70, noise=0.003)
        ref = lm.analyse_input(f.image)
        lowered = lm.evaluate("denoise", ref, f.image, f.image - 0.02)
        self.assertAlmostEqual(lowered["signal_loss"], 0.0, places=3)
        self.assertLess(lowered["sky_shift"], -5)
        halved = lm.evaluate("denoise", ref, f.image, f.image - 0.5 * f.nebula + 0.01)
        self.assertGreater(halved["signal_loss"], 25)

    def test_star_removal_metrics_distinguish_residuals_holes_and_nebula_loss(self):
        f = synth.make_field((256, 256), seed=8, stars=0, gradient_amp=0, noise=0.0005, nebula_amp=0.03)
        stars = np.zeros_like(f.image)
        for y in range(32, 225, 32):
            for x in range(32, 225, 32):
                stars += 0.08 * synth.gaussian_blob((256, 256), x, y, 1.6, 1.6)[None]
        inp = f.image + stars
        ref = lm.analyse_input(inp)
        self.assertGreater(len(ref.stars), 20)
        good = lm.evaluate("stars", ref, inp, f.image)
        unchanged = lm.evaluate("stars", ref, inp, inp)
        holes = lm.evaluate("stars", ref, inp, f.image - 0.3 * stars)
        leaked = lm.evaluate("stars", ref, inp, f.image - 0.5 * f.nebula)
        blank = lm.evaluate("stars", ref, inp, np.zeros_like(inp))
        self.assertLess(good["residual_peak"], 2)
        self.assertLess(good["residual_stars"], 10)
        self.assertGreater(unchanged["residual_peak"], 90)
        self.assertGreater(unchanged["residual_stars"], 90)
        self.assertLess(good["star_holes"], 10)
        self.assertGreater(holes["star_holes"], 90)
        self.assertGreater(holes["hole_depth"], 20)
        self.assertLess(abs(good["nebula_loss"]), 1)
        self.assertGreater(leaked["nebula_loss"], 30)
        self.assertGreater(leaked["nebula_corr"], 0.8)
        self.assertGreater(blank["nebula_loss"], 90)
        self.assertGreater(abs(blank["sky_shift"]), 10)
        ranked = lm.rank("stars", {1: good, 2: holes, 3: leaked})
        self.assertEqual(ranked["nebula_loss"], 1)
        self.assertEqual(ranked["star_holes"], 1)
        shifted = lm.evaluate("stars", ref, inp, f.image - 0.01)
        self.assertAlmostEqual(shifted["nebula_loss"], good["nebula_loss"], delta=0.05)
        self.assertAlmostEqual(shifted["hole_depth"], good["hole_depth"], delta=0.05)

    def test_star_metrics_without_stars_or_nebula_are_unavailable(self):
        inp = np.full((1, 64, 64), 0.05, np.float32)
        ref = lm.analyse_input(inp)
        v = lm.evaluate("stars", ref, inp, inp)
        self.assertEqual(v["stars"], 0)
        for key in ("residual_peak", "residual_stars", "hole_depth", "star_holes", "nebula_loss", "nebula_corr"):
            self.assertIsNone(v[key])
        self.assertEqual(v["sky_shift"], 0)


class LabCommands(unittest.TestCase):
    def test_cosmic_sharpen_accepts_reported_correlation_pair(self):
        inp = synth.make_field((200, 300), stars=60).image
        ref = inp.mean(0)
        noise = np.random.default_rng(0).normal(0, (ref - ref.mean()).std(), ref.shape).astype(np.float32)
        expected = (inp + 1.48 * noise[None] + 0.58 * inp[:, ::-1]).astype(np.float32)
        scores = [np.corrcoef(ref.ravel(), candidate.mean(0).ravel())[0, 1]
                  for candidate in (expected, expected[:, ::-1], expected[:, :, ::-1],
                                    expected[:, ::-1, ::-1])]
        self.assertEqual(f"{scores[0]:.2f}", "0.51")
        self.assertEqual(f"{max(scores[1:]):.2f}", "0.27")
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: name, models=lambda mode: "models")
        for output in (expected, expected[:, ::-1]):
            with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                    patch.object(adapter, "_run_script", return_value=(output, None, "GPU log")):
                result = env.run(labs.TOOLS["cc_sharpen"], {}, inp, None, RunContext(), {})
            np.testing.assert_array_equal(result.output, expected)

    def test_denoise_accepts_unambiguous_lower_correlation(self):
        inp = field((200, 300), stars=60)
        ref = inp.mean(0)
        ref = ref - ref.mean()
        noise = np.random.default_rng(42).normal(size=ref.shape).astype(np.float32)
        noise -= noise.mean()
        noise -= (noise * ref).sum() / (ref * ref).sum() * ref
        noise *= np.linalg.norm(ref) / np.linalg.norm(noise)
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: name, models=lambda mode: "models")

        for tool, target in (("cc_denoise", 0.54), ("prism", 0.56)):
            with self.subTest(tool=tool):
                expected = (inp + np.sqrt(1 / target ** 2 - 1) * noise[None]).astype(np.float32)
                correlation = np.corrcoef(inp.mean(0).ravel(), expected.mean(0).ravel())[0, 1]
                self.assertAlmostEqual(correlation, target, places=2)
                with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                        patch.object(adapter, "_run_script", return_value=(expected, None, "GPU log")) as run:
                    result = env.run(labs.TOOLS[tool], {"device": "gpu"}, inp, None, RunContext(), {})
                np.testing.assert_array_equal(result.output, expected)
                self.assertEqual(run.call_count, 1)

    def test_prism_retries_mismatched_gpu_output_on_cpu(self):
        inp = field((64, 80), stars=20)
        expected = inp * 0.9
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        scripts = []

        def run_script(image, header, script, ctx, roworder="TOP-DOWN"):
            scripts.append(script)
            if "--no-gpu" in script:
                return expected, None, "CPU log"
            return np.full_like(image, 0.0375), None, "GPU log"

        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: "Prism.py")
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", side_effect=run_script):
            result = env.run(labs.TOOLS["prism"], {"device": "gpu"}, inp, None, RunContext(), {})
        np.testing.assert_array_equal(result.output, expected)
        self.assertEqual(len(scripts), 2)
        self.assertNotIn("--no-gpu", scripts[0])
        self.assertIn("--no-gpu", scripts[1])
        self.assertIn("--no-gpu", result.script)
        self.assertIn("retried on CPU", result.warnings[0])
        self.assertIn("GPU log", result.log)
        self.assertIn("CPU log", result.log)

    def test_prism_retry_failure_and_cpu_selection_do_not_hide_errors(self):
        inp = field((64, 80), stars=20)
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: "Prism.py")
        blank = np.full_like(inp, 0.0375)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", side_effect=[
                    (blank, None, "GPU log"), (blank, None, "CPU log")]) as run:
            with self.assertRaisesRegex(ToolError, "CPU retry failed") as raised:
                env.run(labs.TOOLS["prism"], {"device": "gpu"}, inp, None, RunContext(), {})
            self.assertEqual(run.call_count, 2)
            self.assertIn("GPU log", raised.exception.log)
            self.assertIn("CPU log", raised.exception.log)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", return_value=(blank, None, "CPU log")) as run:
            with self.assertRaises(ImageMismatchError):
                env.run(labs.TOOLS["prism"], {"device": "cpu"}, inp, None, RunContext(), {})
            self.assertEqual(run.call_count, 1)

    def test_prism_does_not_retry_other_errors_or_other_tools(self):
        inp = field((64, 80), stars=20)
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: name)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", side_effect=ToolError("script failed")) as run:
            with self.assertRaisesRegex(ToolError, "script failed"):
                env.run(labs.TOOLS["prism"], {"device": "gpu"}, inp, None, RunContext(), {})
            self.assertEqual(run.call_count, 1)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script",
                             return_value=(np.zeros_like(inp), None, "GPU log")) as run:
            with self.assertRaises(ImageMismatchError):
                env.run(labs.TOOLS["graxpert_denoise"], {"device": "gpu"}, inp, None, RunContext(), {})
            self.assertEqual(run.call_count, 1)

    def test_syqon_retries_all_black_gpu_output_on_cpu(self):
        inp = field((64, 80), stars=20)
        expected = inp * 0.75
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: "Starless.py")
        for black in (0.0, -0.001):
            scripts = []

            def run_script(image, header, script, ctx, roworder="TOP-DOWN"):
                scripts.append(script)
                self.assertIn("load starless_in", script)
                self.assertEqual(roworder, "BOTTOM-UP")
                return (expected, None, "CPU log") if "--no_gpu" in script else (
                    np.full_like(image, black), None, "GPU log")

            with self.subTest(black=black), \
                    patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                    patch.object(adapter, "_run_script", side_effect=run_script):
                result = env.run(labs.TOOLS["syqon_starless"], {}, inp, None, RunContext(), {})
            np.testing.assert_array_equal(result.output, expected)
            self.assertEqual(len(scripts), 2)
            self.assertNotIn("--no_gpu", scripts[0])
            self.assertIn("--no_gpu", result.script)
            self.assertIn("retried on CPU", result.warnings[0])
            self.assertIn("GPU log", result.log)
            self.assertIn("CPU log", result.log)

    def test_syqon_black_cpu_output_fails_without_further_retry(self):
        inp = field((64, 80), stars=20)
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: "Starless.py")
        black = np.zeros_like(inp)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", side_effect=[
                    (black, None, "GPU log"), (black, None, "CPU log")]) as run:
            with self.assertRaisesRegex(ToolError, "CPU retry failed.*all-black") as raised:
                env.run(labs.TOOLS["syqon_starless"], {}, inp, None, RunContext(), {})
            self.assertEqual(run.call_count, 2)
            self.assertIn("GPU log", raised.exception.log)
            self.assertIn("CPU log", raised.exception.log)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", return_value=(black, None, "CPU log")) as run:
            with self.assertRaisesRegex(ImageMismatchError, "all-black"):
                env.run(labs.TOOLS["syqon_starless"], {"device": "cpu"}, inp, None, RunContext(), {})
            self.assertEqual(run.call_count, 1)

    def test_syqon_retries_reported_memory_failure_even_with_positive_output(self):
        inp = field((64, 80), stars=20)
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: "Starless.py")
        bad = np.zeros_like(inp)
        bad[0, 0, 0] = 0.001
        expected = inp * 0.75
        oom_log = "log: RuntimeError: CUDA out of memory. Tried to allocate 2 GiB"
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", side_effect=[
                    (bad, None, oom_log), (expected, None, "CPU log")]) as run:
            result = env.run(labs.TOOLS["syqon_starless"], {}, inp, None, RunContext(), {})
        np.testing.assert_array_equal(result.output, expected)
        self.assertEqual(run.call_count, 2)
        self.assertIn("out of memory", result.warnings[0])
        self.assertIn(oom_log, result.log)
        self.assertIn("CPU log", result.log)

        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", side_effect=[
                    (bad, None, oom_log), (bad, None, "log: MemoryError")]):
            with self.assertRaisesRegex(ToolError, "CPU retry failed.*out of memory") as raised:
                env.run(labs.TOOLS["syqon_starless"], {}, inp, None, RunContext(), {})
            self.assertIn(oom_log, raised.exception.log)
            self.assertIn("MemoryError", raised.exception.log)

        error = ToolError("Siril failed")
        error.log = oom_log
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", side_effect=[error, (expected, None, "CPU log")]):
            result = env.run(labs.TOOLS["syqon_starless"], {}, inp, None, RunContext(), {})
        self.assertIn("out of memory", result.warnings[0])

        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script",
                             return_value=(bad, None, "log: Failed to allocate memory")) as run:
            with self.assertRaisesRegex(ToolError, "out of memory") as raised:
                env.run(labs.TOOLS["syqon_starless"], {"device": "cpu"}, inp, None, RunContext(), {})
            self.assertIn("Failed to allocate memory", raised.exception.log)
            self.assertEqual(run.call_count, 1)

    def test_syqon_does_not_retry_valid_dim_results_errors_or_cancellation(self):
        inp = field((64, 80), stars=20)
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        env = labs.ToolEnv(lambda: adapter, scripts=lambda name: "Starless.py")
        dim = inp * 1e-8
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", return_value=(dim, None, "GPU log")) as run:
            result = env.run(labs.TOOLS["syqon_starless"], {}, inp, None, RunContext(), {})
            np.testing.assert_array_equal(result.output, dim)
            self.assertEqual(run.call_count, 1)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", side_effect=ToolError("model missing")) as run:
            with self.assertRaisesRegex(ToolError, "model missing"):
                env.run(labs.TOOLS["syqon_starless"], {}, inp, None, RunContext(), {})
            self.assertEqual(run.call_count, 1)
        ctx = RunContext()
        ctx.cancel.set()
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", return_value=(np.zeros_like(inp), None, "GPU log")) as run:
            with self.assertRaises(Cancelled):
                env.run(labs.TOOLS["syqon_starless"], {}, inp, None, ctx, {})
            self.assertEqual(run.call_count, 1)

    def test_star_tools_use_documented_commands_and_saved_starless_output(self):
        seen = []

        class FakeSiril:
            _version = (1, 4, 6)

            def available(self):
                return True, "siril 1.4.6"

            def run_lab(self, inp, header, commands, ctx, **kwargs):
                seen.append((commands, kwargs))
                return RunResult(inp * 0.5)

        class FakeRc:
            def available(self):
                return True, "rc-astro"

            def run(self, product, args, inp, ctx, device, header):
                seen.append((product, args, device))
                return RunResult(inp * 0.5)

        script = r"C:\scripts with spaces\SyQon\Starless.py"
        env = labs.ToolEnv(lambda: FakeSiril(), lambda: FakeRc(), scripts=lambda name: script)
        inp = np.ones((3, 32, 32), np.float32)
        env.run(labs.TOOLS["starnet"], {"upscale": True}, inp, None, RunContext(), {})
        self.assertEqual(seen[-1][0], ["starnet -stretch -nostarmask -stride=256 -upscale"])
        self.assertTrue(seen[-1][1]["must_change"])
        self.assertTrue(seen[-1][1]["starless"])
        env.run(labs.TOOLS["sxt"], {"device": "cpu"}, inp, None, RunContext(), {})
        self.assertEqual(seen[-1], ("sxt", [], "cpu"))
        env.run(labs.TOOLS["syqon_starless"], {"device": "cpu", "model": "axiom3"},
                inp, None, RunContext(), {})
        self.assertEqual(seen[-1][0], [f"pyscript {siril._quote(script)} --tile-size 512 --overlap 64 "
                                      "--axiom3 --no_gpu", "load starless_in"])
        self.assertEqual(seen[-1][1]["need"], siril.MIN_VERSION_PYSCRIPT)
        self.assertTrue(seen[-1][1]["must_change"])
        self.assertTrue(seen[-1][1]["starless"])

    def test_sxt_adapter_loads_starless_pixels_and_reports_failure(self):
        from astrolab import fileio
        from astrolab.adapters.base import ToolError
        inp = field((64, 80), stars=4)
        expected = inp * 0.75

        def process(cmd, folder, ctx):
            self.assertEqual(cmd[1], "sxt")
            self.assertIn("--depth", cmd)
            fileio.write_fits(cmd[cmd.index("-o") + 1], expected, roworder="BOTTOM-UP")
            return 0, "StarXTerminator permanently licensed."
        adapter = rcastro.RcAstroAdapter("rc-astro")
        with patch.object(adapter, "available", return_value=(True, "rc-astro")), \
                patch.object(rcastro, "run_process", side_effect=process):
            result = adapter.run("sxt", [], inp, RunContext())
        np.testing.assert_allclose(result.output, expected)
        self.assertEqual(result.version, "rc-astro sxt")
        with patch.object(adapter, "available", return_value=(True, "rc-astro")), \
                patch.object(rcastro, "run_process", return_value=(1, "SXT licence missing")):
            with self.assertRaisesRegex(ToolError, "SXT licence missing"):
                adapter.run("sxt", [], inp, RunContext())

    def test_all_star_tools_accept_low_correlation_and_preserve_fits_orientation(self):
        from astrolab import fileio
        inp = synth.make_field((96, 128), seed=4, stars=150, gradient_amp=0,
                               nebula_amp=0.0005, noise=0).image
        expected = synth.make_field((96, 128), seed=4, stars=0, gradient_amp=0,
                                    nebula_amp=0.0005, noise=0).image
        self.assertLess(abs(np.corrcoef(inp.mean(0).ravel(), expected.mean(0).ravel())[0, 1]), 0.1)
        with self.assertRaises(ImageMismatchError):
            match_orientation(inp, expected)
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        rc = rcastro.RcAstroAdapter("rc-astro")
        env = labs.ToolEnv(lambda: adapter, lambda: rc, scripts=lambda name: "Starless.py")

        def process(cmd, folder, ctx):
            if cmd[1] == "sxt":
                src, dst = cmd[-1], cmd[cmd.index("-o") + 1]
            else:
                src, dst = os.path.join(folder, "in.fit"), os.path.join(folder, "out.fit")
                with open(os.path.join(folder, "script.ssf"), encoding="utf-8") as fh:
                    script = fh.read()
                if "pyscript" in script:
                    self.assertIn("load starless_in", script)
            image = fileio.load(src)
            self.assertEqual(image.meta["roworder"], "BOTTOM-UP")
            np.testing.assert_array_equal(image.data, inp)
            fileio.write_fits(dst, expected, roworder="BOTTOM-UP")
            return 0, "star removal completed"

        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(rc, "available", return_value=(True, "rc-astro")), \
                patch.object(siril, "run_process", side_effect=process), \
                patch.object(rcastro, "run_process", side_effect=process):
            for key in ("starnet", "sxt", "syqon_starless"):
                with self.subTest(tool=key):
                    result = env.run(labs.TOOLS[key], {}, inp, None, RunContext(), {})
                    np.testing.assert_array_equal(result.output, expected)
                    self.assertEqual(result.log, "star removal completed")

    def test_starless_validation_keeps_shape_and_script_failure_checks(self):
        inp = field((64, 80), stars=20)
        with self.assertRaisesRegex(ToolError, "shape"):
            match_orientation(inp, inp[:, :32], starless=True)
        adapter = siril.SirilAdapter("siril-cli")
        adapter._version = (1, 4, 6)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", return_value=(inp.copy(), None, "Error: model missing")):
            with self.assertRaisesRegex(ToolError, "left the image unchanged") as raised:
                adapter.run_lab(inp, None, ["starnet"], RunContext(), must_change=True, starless=True)
            self.assertIn("model missing", raised.exception.log)
        with patch.object(adapter, "available", return_value=(True, "siril-cli")), \
                patch.object(adapter, "_run_script", return_value=(inp[:, :32], None, "tool log")):
            with self.assertRaisesRegex(ToolError, "shape") as raised:
                adapter.run_lab(inp, None, ["starnet"], RunContext(), starless=True)
            self.assertEqual(raised.exception.log, "tool log")

    def test_siril_commands(self):
        p = labs.TOOLS["siril_rl"].coerce({"psf": "gaussian", "fwhm": 0, "iterations": 15, "reg": "tv",
                                           "alpha": 3000})
        self.assertEqual(labs._siril_commands("siril_rl", p, 2.5),
                         ["makepsf manual -gaussian -fwhm=2.50", "rl -iters=15 -mul -tv -alpha=3000"])
        p = labs.TOOLS["siril_denoise"].coerce({"method": "sos", "sos": 4, "cosmetic": False, "mod": 0.8})
        self.assertEqual(labs._siril_commands("siril_denoise", p, 3), ["denoise -mod=0.8 -nocosmetic -sos=4"])
        self.assertEqual(labs._siril_commands("siril_wiener", labs.TOOLS["siril_wiener"].defaults(), 3),
                         ["makepsf stars", "wiener"])
        script = siril.lab_script(["denoise -mod=1"], siril.MIN_VERSION_LAB)
        self.assertLess(script.index("set32bits"), script.index("load"))
        self.assertLess(script.index("load"), script.index("denoise -mod=1"))

    def test_rc_and_script_args(self):
        bxt = labs.TOOLS["bxt"]
        self.assertEqual(labs._rc_args("bxt", bxt.coerce({"nsd": 2.5})),
                         ["--ss", "0.5", "--ash", "0", "--sn", "0.5", "--no-ansp", "--nsd", "2.5"])
        # rc-astro rejects --ss, --ash, --sn and --ansp together with --correct-only
        self.assertEqual(labs._rc_args("bxt", bxt.coerce({"nsd": 2.5, "ss": 0.3, "correct_only": True})),
                         ["--correct-only"])
        self.assertEqual(labs._script_args("graxpert_deconv", labs.TOOLS["graxpert_deconv"].defaults(), 3.2),
                         ["-deconv_obj", "-strength=0.5", "-psfsize=3.20"])
        self.assertEqual(labs._script_args("prism", labs.TOOLS["prism"].coerce({"device": "cpu"}), 3),
                         ["--model", "mini", "--modulation=1", "--no-gpu"])
        self.assertEqual(labs.TOOLS["bxt"].coerce({"ss": 9, "device": "tpu"})["ss"], 0.7)
        nxt = labs.TOOLS["nxt"]
        self.assertEqual(labs._rc_args("nxt", nxt.defaults())[:2], ["--dn", "0.9"])
        self.assertEqual(labs._rc_args("nxt", nxt.coerce({"split": True, "dc": 0.5}))[:4],
                         ["--di", "0.9", "--dc", "0.5"])
        cc = labs.TOOLS["cc_sharpen"].coerce({"target": "stellar", "auto_psf": False, "psf": 2.5, "device": "cpu"})
        self.assertEqual(labs._script_args("cc_sharpen", cc, 3),
                         ["--mode", "sharpen", '"--sharpening-mode=Stellar Only"', "--stellar-amount=0.5",
                          "--nonstellar-amount=0.5", "--no-auto-psf", "--nonstellar-psf=2.5", "--cpu"])
        cc = labs.TOOLS["cc_denoise"].coerce({"color": 0.3, "model": "walking"})
        self.assertEqual(labs._script_args("cc_denoise", cc, 3),
                         ["--mode", "denoise", "--denoise-mode=full", "--denoise-strength=0.5",
                          "--denoise-color=0.3", "--walking"])
        vs = labs.TOOLS["silentium"]
        self.assertEqual(labs._script_args("silentium", vs.defaults(), 3),
                         ["--intensity=25", "--detail=50", "--shadow=10", "--chroma=30"])
        self.assertEqual(labs._script_args("silentium", vs.coerce({"chroma": False, "stars": False}), 3)[3:],
                         ["--no-chroma", "--no-stars"])

    def test_cosmic_clarity_models_dir(self):
        with tempfile.TemporaryDirectory() as d:
            own, saspro = os.path.join(d, "cosmic_clarity"), os.path.join(d, "SASpro", "runtime", "py312", "models")
            for folder, names in ((own, ["deep_denoise_mono_AI4.pth"]),
                                  (saspro, ["deep_denoise_mono_AI4.onnx", "deep_sharp_stellar_AI4.pth",
                                            "deep_nonstellar_sharp_conditional_psf_AI4.onnx"])):
                os.makedirs(folder)
                for n in names:
                    open(os.path.join(folder, n), "w").close()
            dirs = [os.path.join(d, "missing"), own, saspro]
            self.assertEqual(siril.cc_models_dir("denoise", dirs), own)
            self.assertEqual(siril.cc_models_dir("sharpen", dirs), saspro)
            self.assertIsNone(siril.cc_models_dir("sharpen", dirs[:2]))

    def test_launcher_tools_run_through_astrolab_launcher(self):
        seen = {}

        class FakeSiril:
            _version = (1, 4, 6)

            def available(self):
                return True, "siril 1.4.6"

            def run_lab(self, inp, header, commands, ctx, need=None, what="", must_change=False,
                        starless=False):
                seen["cmd"] = commands[0]
                log = ("log: Cosmic Clarity script 1.6.0: /s/CosmicClarity_Native.py\n"
                       "log: Using MPS (Apple Silicon)\nlog: Done.")
                return RunResult(inp * 0.5, version="Siril 1.4.6", log=log)
        scripts = {"CosmicClarity_Native.py": "/s/CosmicClarity_Native.py"}
        env = labs.ToolEnv(lambda: FakeSiril(), scripts=scripts.get, models=lambda mode: f"/m/{mode} models")
        tool = labs.TOOLS["cc_denoise"]
        self.assertEqual(env.status(tool), (True, "/s/CosmicClarity_Native.py\nModels: /m/denoise models"))
        res = env.run(tool, {}, np.ones((1, 4, 4), np.float32), None, RunContext(), {"fwhm": 2.0})
        launcher = os.path.join(os.path.dirname(labs.__file__), "sirilscripts", "cosmic_clarity.py")
        self.assertTrue(os.path.isfile(launcher))
        self.assertTrue(seen["cmd"].startswith(f"pyscript {siril._quote(launcher)} /s/CosmicClarity_Native.py "
                                               '"--models-dir=/m/denoise models" --mode denoise '))
        self.assertEqual(res.version, "Siril 1.4.6, CosmicClarity_Native.py 1.6.0, PyTorch MPS")
        env = labs.ToolEnv(lambda: FakeSiril(), scripts=scripts.get, models=lambda mode: None)
        ok, msg = env.status(tool)
        self.assertFalse(ok)
        self.assertIn("models not found", msg)

    def test_cosmic_clarity_launcher_sets_models_folder(self):
        from astrolab.sirilscripts import cosmic_clarity
        self.assertEqual(cosmic_clarity.split_argv(["cc.py", "--models-dir=/m", "--mode", "denoise"]),
                         ("cc.py", "/m", ["--mode", "denoise"]))
        self.assertEqual(cosmic_clarity.split_argv(["cc.py", "--mode", "sharpen"]), ("cc.py", "", ["--mode", "sharpen"]))
        fake = ("VERSION = '9.9'\nOVERRIDE = None\n"
                "def set_models_dir_override(p):\n    global OVERRIDE\n    OVERRIDE = p\n"
                "def load_models_dir_setting(siril):\n    pass\n"
                "def run_cli(argv):\n    load_models_dir_setting(None)\n"
                "    return 0 if (OVERRIDE.as_posix(), argv) == ('/m', ['--mode', 'denoise']) else 3\n")
        with tempfile.TemporaryDirectory() as d:
            script = os.path.join(d, "CosmicClarity_Native.py")
            with open(script, "w", encoding="utf-8") as fh:
                fh.write(fake)
            self.assertEqual(cosmic_clarity.main([script, "--models-dir=/m", "--mode", "denoise"]), 0)

    def test_find_script_case_insensitive(self):
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "processing", "GraXpert")
            os.makedirs(sub)
            open(os.path.join(sub, "graxpert-ai.py"), "w").close()
            self.assertEqual(siril.find_script("GraXpert-AI.py", [d]), os.path.join(sub, "graxpert-ai.py"))
            self.assertIsNone(siril.find_script("Prism.py", [d]))

    def test_siril_config_script_paths(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = os.path.join(d, "config.ini"), os.path.join(d, "config.1.4.ini")
            with open(old, "w", encoding="utf-8") as fh:
                fh.write("[core]\nscript_path=/old;\n")
            with open(new, "w", encoding="utf-8") as fh:
                fh.write("[scripts]\nscript_path=C:\\\\Siril\\\\scripts;/a\\;b;/with\\sspace;\nwarn=true\n")
            os.utime(old, (1, 1))
            self.assertEqual(siril.config_script_paths([d]),
                             ["C:\\Siril\\scripts", "/a;b", "/with space", "/old"])

    def test_graxpert_prefers_coreml_script_on_macos(self):
        found = {"GraXpert-AI.py": "/s/GraXpert-AI.py", "GraXpert-AI-AS.py": "/f/GraXpert-AI-AS.py"}
        tool = labs.TOOLS["graxpert_denoise"]
        for platform, scripts, want in (("darwin", found, "/f/GraXpert-AI-AS.py"),
                                        ("darwin", {"GraXpert-AI.py": "/s/GraXpert-AI.py"}, "/s/GraXpert-AI.py"),
                                        ("win32", found, "/s/GraXpert-AI.py")):
            env = labs.ToolEnv(scripts=scripts.get)
            with patch.object(labs.sys, "platform", platform):
                self.assertEqual(env.script_for(tool), want)

    def test_script_backend_from_log(self):
        self.assertEqual(labs.script_backend(
            "log: Using mlmodelc CoreML compute units: ComputeUnit.ALL | input='input_1', batch_size=4"),
            "CoreML (ALL)")
        self.assertEqual(labs.script_backend(
            "Using inference providers: ['CoreMLExecutionProvider', 'CPUExecutionProvider']"),
            "ONNX Runtime (CoreML, CPU)")
        self.assertEqual(labs.script_backend("log: Running: denoise …\nlog: Using MPS (Apple Silicon)"), "PyTorch MPS")
        self.assertEqual(labs.script_backend("log: Using cached execution providers from x.json"), "")
        self.assertEqual(labs.script_backend("no backend line"), "")

    def test_rcastro_run_writes_fits_and_reads_result(self):
        seen = {}

        def fake(cmd, cwd, ctx, timeout=None):
            seen["cmd"] = cmd
            shutil.copy(cmd[-1], cmd[cmd.index("-o") + 1])
            return 0, "NoiseXTerminator: Trial license expires in 8 days"
        img = field((40, 60), stars=5)
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "rc-astro")
            open(exe, "w").close()
            a = rcastro.RcAstroAdapter(exe)
            with patch.object(rcastro, "run_process", side_effect=fake):
                res = a.run("nxt", ["--dn", "0.5"], img, RunContext(), "cpu")
        np.testing.assert_allclose(res.output, img, rtol=1e-6)
        self.assertEqual(seen["cmd"][1:4], ["nxt", "--device", "cpu"])
        self.assertIn("--dn", seen["cmd"])
        self.assertEqual(a.licence("nxt"), "NoiseXTerminator: Trial license expires in 8 days")


class FakeEnv(labs.ToolEnv):
    """Built-in tools as they are; every other tool 'runs' by scaling the input (with a gate)."""

    def __init__(self):
        super().__init__(scripts=lambda name: None)
        self.gate = threading.Event()
        self.gate.set()
        self.calls = []

    def status(self, tool):
        return True, "fake"

    def run(self, tool, params, inp, header, ctx, info):
        self.calls.append((tool.key, inp.shape, info.get("fwhm")))
        if tool.family == "builtin":
            return super().run(tool, params, inp, header, ctx, info)
        while not self.gate.wait(0.01):
            if ctx.cancel.is_set():
                from astrolab.adapters.base import Cancelled
                raise Cancelled()
        return RunResult(inp * 0.99, runtime_s=0.0)


class LabEngine(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.queue = labs.RunQueue({"gpu": 1, "cpu": 2})
        self.lab = labs.Lab("denoise", self.env, self.queue)
        self.lab.set_input(field((300, 400), stars=40))
        self.lab.set_preview(labs.Preview("roi", 512))

    def test_run_cache_and_preview_change(self):
        lab = self.lab
        c = lab.add("builtin_starlet")
        self.assertTrue(lab.run(c))
        self.assertTrue(self.queue.wait_idle(60))
        self.assertTrue(c.ok, c.error)
        self.assertEqual(c.output.shape, (3, 300, 400))
        self.assertGreater(c.metrics["noise_reduction"], 1.0)
        self.assertEqual(c.engine, "AstroLab")
        d = lab.add("builtin_starlet")                          # same parameters: served from the cache
        self.assertTrue(d.ok and d.cached)
        self.assertEqual(d.engine, "AstroLab")
        lab.set_preview(labs.Preview("downscale", target_mp=0.03))
        self.assertEqual(c.status, "pending")
        self.assertTrue(lab.run(c))
        self.assertTrue(self.queue.wait_idle(60))
        self.assertEqual(c.output.shape[1:], (150, 200))
        lab.set_preview(labs.Preview("roi", 512))               # back to the first preview: cached again
        self.assertTrue(c.ok and c.cached)

    def test_device_change_and_explicit_rerun_do_not_reuse_cache(self):
        lab = self.lab
        lab.set_preview(labs.Preview("full"))
        c = lab.add("prism", {"device": "gpu"})
        self.assertTrue(lab.run(c))
        self.assertTrue(self.queue.wait_idle(30))
        self.assertTrue(c.ok, c.error)
        self.assertEqual(len(self.env.calls), 1)
        lab.set_params(c, {"device": "cpu"})
        self.assertEqual(c.status, "pending")
        self.assertTrue(lab.run(c))
        self.assertTrue(self.queue.wait_idle(30))
        self.assertTrue(c.ok, c.error)
        self.assertEqual(len(self.env.calls), 2)
        self.assertTrue(lab.run(c, force=True))
        self.assertTrue(self.queue.wait_idle(30))
        self.assertTrue(c.ok, c.error)
        self.assertEqual(len(self.env.calls), 3)
        lab.apply(c, RunContext(), force=True)
        self.assertEqual(len(self.env.calls), 4)
        lab.apply(c, RunContext())
        self.assertEqual(len(self.env.calls), 5)

    def test_failed_forced_rerun_does_not_restore_stale_cache(self):
        lab = self.lab
        c = lab.add("prism")
        self.assertTrue(lab.run(c))
        self.assertTrue(self.queue.wait_idle(30))
        self.assertTrue(c.ok, c.error)
        with patch.object(self.env, "run", side_effect=ToolError("out of memory")):
            self.assertTrue(lab.run(c, force=True))
            self.assertTrue(self.queue.wait_idle(30))
        self.assertEqual(c.status, "failed")
        self.assertIn("out of memory", c.error)
        self.assertTrue(lab.run(c))
        self.assertTrue(self.queue.wait_idle(30))
        self.assertTrue(c.ok, c.error)
        self.assertEqual(len(self.env.calls), 2)

    def test_gpu_lane_limit_and_cancel(self):
        lab = self.lab
        self.env.gate.clear()
        a, b = lab.add("nxt"), lab.add("nxt", {"dn": 0.5})
        lab.run(a)
        lab.run(b)
        self.assertTrue(_wait(lambda: a.status == "running" and self.env.calls))   # past the input analysis
        self.assertEqual(b.status, "queued")                    # one GPU job at a time
        self.assertEqual(self.queue.stats()["gpu"][:2], (1, 1))
        lab.cancel(b)
        self.assertEqual(b.status, "cancelled")
        lab.cancel(a)
        self.assertTrue(self.queue.wait_idle(10))
        self.assertEqual(a.status, "cancelled")
        self.assertEqual([k for k, _, _ in self.env.calls], ["nxt"])
        cpu = lab.add("nxt", {"device": "cpu"})
        self.assertEqual(labs.lane_for(labs.TOOLS["nxt"], cpu.params), "cpu")

    def test_apply_reuses_full_result_and_uses_full_resolution_fwhm(self):
        lab = labs.Lab("deconv", self.env, self.queue)
        data = field((300, 400), stars=40)
        lab.set_input(data)
        lab.set_preview(labs.Preview("downscale", target_mp=0.03))
        c = lab.add("siril_wiener")
        out, _ = lab.apply(c, RunContext())
        self.assertEqual(out.shape, (3, 300, 400))
        key, shape, fwhm = self.env.calls[-1]
        self.assertEqual(shape, (3, 300, 400))
        # measured at full resolution, not the downscaled preview's FWHM times the factor
        full_res = lm.analyse_input(labs.Preview().extract(data)[0]).fwhm
        self.assertAlmostEqual(fwhm, full_res, places=5)
        self.assertNotAlmostEqual(fwhm, lab.reference().fwhm * 2, places=2)
        lab.set_preview(labs.Preview("full"))
        lab.run(c)
        self.assertTrue(self.queue.wait_idle(30))
        self.assertAlmostEqual(self.env.calls[-1][2], full_res, places=5)
        n = len(self.env.calls)
        out2, _ = lab.apply(c, RunContext())
        self.assertEqual(len(self.env.calls), n)              # full-resolution preview result reused
        self.assertIs(out2, c.output)

    def test_downscaled_denoise_preview_warns(self):
        lab = self.lab
        lab.set_preview(labs.Preview("downscale", target_mp=0.03))
        c = lab.add("builtin_starlet")
        lab.run(c)
        self.assertTrue(self.queue.wait_idle(60))
        self.assertTrue(any("downscaled 1/2" in w and "noise" in w for w in c.warnings), c.warnings)

    def test_state_round_trip_skips_invalid_entries(self):
        lab = self.lab
        lab.candidates.clear()
        lab.add("nxt", {"dn": 0.4}, compare=False)
        state = lab.state()
        state["candidates"] += [{"tool": "bxt"}, {"tool": "nope"}, "x"]
        other = labs.Lab("denoise", self.env, self.queue)
        self.assertTrue(other.load_state(state))
        self.assertEqual([(c.tool, c.params["dn"], c.compare) for c in other.candidates], [("nxt", 0.4, False)])
        self.assertEqual(other.preview, lab.preview)
        self.assertFalse(other.load_state({"candidates": "x"}))
        self.assertEqual(labs.Preview.from_dict({"mode": "zz", "size": 7, "cx": 9}), labs.Preview(cx=1.0))


def _wait(cond, timeout=10.0):
    import time
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


if __name__ == "__main__":
    unittest.main()
