# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
import os
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from astrolab import display, synth  # noqa: E402
from astrolab.ui.mainwindow import MainWindow  # noqa: E402
from astrolab.ui.session import MODES, UiSession  # noqa: E402


def pump(app, cond, timeout=120.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


class DisplayLogic(unittest.TestCase):
    def test_stretch_is_monotonic_and_bounded(self):
        rng = np.random.default_rng(0)
        img = (0.04 + 0.002 * rng.standard_normal((3, 200, 300))).astype(np.float32)
        st = display.make_stretch(img)
        x = np.linspace(0.0, 1.0, 1000, dtype=np.float32)
        y = st.apply(x)
        self.assertTrue(np.all(np.diff(y) >= -1e-6))
        self.assertGreaterEqual(y.min(), 0.0)
        self.assertLessEqual(y.max(), 1.0)
        self.assertAlmostEqual(float(st.apply(np.float32(0.04))), 0.22, delta=0.03)

    def test_pyramid_and_pedestal_matching(self):
        a = np.full((3, 300, 500), 0.05, np.float32)
        st = display.make_stretch(a + 0.001 * np.random.default_rng(1).standard_normal(a.shape).astype(np.float32))
        u = display.render_image(a + 0.02, st, np.full(3, 0.07, np.float32), np.full(3, 0.05, np.float32))
        v = display.render_image(a, st)
        np.testing.assert_array_equal(u, v)                       # offsets are matched away
        src = display.build_source(u, 1, "x")
        self.assertGreater(len(src.levels), 1)
        self.assertEqual(src.levels[1].shape[:2], (150, 250))


class UiSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["test"])

    def test_experiment_controls_update_mask_and_selected_result(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        with patch.object(s.ws.siril, "available", return_value=(False, "disabled")), \
             patch.object(s.ws.graxpert, "available", return_value=(False, "disabled")):
            s.open_array(synth.make_field((180, 240), stars=20).image)
            self.assertTrue(pump(self.app, lambda: len(s.ws.candidates) == 2 and s._jobs == 0))
        c = next(c for c in s.ws.candidates if c.tool == "reference")
        w._pick_candidate(c.uid)
        s.run(c)
        self.assertTrue(pump(self.app, lambda: c.ok and s._jobs == 0))
        full = c.output.copy()
        w.strength_slider.setValue(50)
        w.strength_button.click()
        self.assertTrue(pump(self.app, lambda: c.ok and c.strength == 0.5 and s._jobs == 0))
        np.testing.assert_allclose(c.output, s.ws.input + 0.5 * (full - s.ws.input), atol=1e-7)
        self.assertIn("50%", w.metrics.toPlainText())
        other = next(c for c in s.ws.candidates if c.tool == "siril_native")
        w._pick_candidate(other.uid)
        self.assertEqual(w.strength_slider.value(), 100)
        w._pick_candidate(c.uid)
        self.assertEqual(w.strength_slider.value(), 50)

        old_signal = s.ws.masks.signal.sum()
        w.sensitivity_slider.setValue(8)
        w.mask_button.click()
        self.assertTrue(pump(self.app, lambda: s.ws.mask_params.signal_sigma == 0.8 and s._jobs == 0))
        self.assertGreater(s.ws.masks.signal.sum(), old_signal)
        self.assertTrue(w.grid.show_masks)
        self.assertIn(f"Sky {s.ws.masks.summary()['sky'] * 100:.1f}%", w.mask_summary.text())
        self.assertTrue(any("rerun" in warning for warning in c.warnings))
        w.close()
        s.pool.shutdown(wait=True)

    def test_demo_flow_modes_regions_and_screenshots(self):
        app = self.app
        s = UiSession()
        w = MainWindow(s)
        w.resize(1500, 900)
        w.show()
        with patch.object(s.ws.siril, "available", return_value=(False, "disabled for UI test")), \
             patch.object(s.ws.graxpert, "available", return_value=(False, "disabled for UI test")):
            s.open_demo()
            self.assertTrue(pump(app, lambda: s.ws.input is not None and s.ws.candidates))
        self.assertGreaterEqual(len(s.ws.candidates), 1)
        s.ws.add_candidate("reference", dict(method="poly", degree=2, use_mask=True), "ref poly")
        s.ws.add_candidate("reference", dict(method="rbf", use_mask=False, grid=24, smoothing=0.0), "ref naive rbf")
        s.run_all()
        self.assertTrue(pump(app, lambda: all(c.status == "done" for c in s.ws.candidates), 180),
                        [(c.label, c.status, c.error) for c in s.ws.candidates])
        w.grid.assign_defaults()
        out = os.path.join(tempfile.gettempdir(), "astrolab_ui")
        os.makedirs(out, exist_ok=True)
        # draw a protect region around the nebula via the tile API
        H, W = s.ws.input.shape[1:]
        w.grid.regionFinished.emit("protect", [(0.35 * W, 0.25 * H), (0.78 * W, 0.25 * H), (0.78 * W, 0.65 * H), (0.35 * W, 0.65 * H)])
        self.assertTrue(pump(app, lambda: s.ws.masks.signal.any() and len(s.ws.regions) == 1 and s._jobs == 0))
        self.assertTrue(pump(app, lambda: all(c.report is not None for c in s.ws.candidates)))
        for c in s.ws.candidates:
            s.run_injection(c)
        self.assertTrue(pump(app, lambda: all("injection" in c.report.values for c in s.ws.candidates), 120))
        for mode in MODES:
            w.grid.set_mode(mode)
            keys = [t.view.key for t in w.grid.tiles]
            self.assertTrue(pump(app, lambda: all(s.sources.get((k, mode)) is not None for k in set(keys)
                                                  if (k != 0 or mode == "corrected")), 120), mode)
            app.processEvents()
            pm = w.grab()
            pm.save(os.path.join(out, f"ui_{mode}.png"))
            img = pm.toImage()
            self.assertGreater(img.width(), 800)
        w.grid.set_mode("corrected")
        w.grid.set_show_masks(True)
        app.processEvents()
        w.grab().save(os.path.join(out, "ui_masks.png"))
        # shared zoom: all tiles follow one state
        w.grid.tiles[0].view.state.set(False, 2.0, 400, 300)
        self.assertEqual({id(t.view.state) for t in w.grid.tiles}, {id(w.grid.shared)})
        w.grid.set_sync(False)
        w.grid.tiles[1].view.state.set(False, 1.0, 100, 100)
        self.assertNotEqual(w.grid.tiles[0].view.state.cx, w.grid.tiles[1].view.state.cx)
        w.grid.set_sync(True)
        w.grid.select(1)
        app.processEvents()
        self.assertIn("Signal loss", w.metrics.toPlainText())
        w.close()


if __name__ == "__main__":
    unittest.main()
