# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 AstroLab contributors
import json
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit  # noqa: E402

from astrolab import display, fileio, settings, synth  # noqa: E402
from astrolab.adapters.base import ToolError  # noqa: E402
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

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for p in (patch.object(settings, "path", return_value=os.path.join(tmp.name, "settings.json")),
                  patch("astrolab.adapters.siril.SirilAdapter.available", return_value=(False, "disabled")),
                  patch("astrolab.adapters.graxpert.GraXpertAdapter.available", return_value=(False, "disabled")),
                  patch("astrolab.adapters.rcastro.RcAstroAdapter.available", return_value=(False, "disabled"))):
            p.start()
            self.addCleanup(p.stop)

    def test_hold_b_shows_original_only_in_corrected_view(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.app.processEvents()
        tile = w.grid.tiles[1].view
        original_key = tile.key
        self.assertNotEqual(original_key, 0)
        tile.setFocus()
        self.app.processEvents()
        QTest.keyPress(tile, Qt.Key.Key_B)
        self.assertTrue(w.grid.show_original)
        self.assertTrue(all(t.view.display_key() == 0 for t in w.grid.tiles))
        repeat = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_B, Qt.KeyboardModifier.NoModifier, "b", True)
        self.app.sendEvent(tile, repeat)
        self.assertTrue(w.grid.show_original)
        QTest.keyRelease(tile, Qt.Key.Key_B)
        self.assertFalse(w.grid.show_original)
        self.assertEqual(tile.key, original_key)
        combo = w.grid.tiles[1].combo
        combo.setFocus()
        QTest.keyPress(combo, Qt.Key.Key_B)
        self.assertTrue(w.grid.show_original)
        QTest.keyRelease(combo, Qt.Key.Key_B)
        self.assertFalse(w.grid.show_original)
        tile.setFocus()
        QTest.keyPress(tile, Qt.Key.Key_B)
        self.app.sendEvent(w, QEvent(QEvent.Type.WindowDeactivate))
        self.assertFalse(w.grid.show_original)
        QTest.keyRelease(tile, Qt.Key.Key_B)
        w.grid.set_mode("model")
        QTest.keyPress(tile, Qt.Key.Key_B)
        self.assertFalse(w.grid.show_original)
        QTest.keyRelease(tile, Qt.Key.Key_B)
        w.grid.set_mode("corrected")
        editor = QLineEdit(w)
        editor.show()
        editor.setFocus()
        self.app.processEvents()
        QTest.keyClick(editor, Qt.Key.Key_B)
        self.assertEqual(editor.text(), "b")
        self.assertFalse(w.grid.show_original)
        w.close()
        s.pool.shutdown(wait=True)

    def test_focus_keys_cycle_all_ticked_candidates_in_every_comparison_tab(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        for step in ("bge", "deconv", "denoise", "stars"):
            with self.subTest(step=step):
                w.goto(step)
                page = w.pages[step] if step != "bge" else None
                candidates = page.lab.candidates if page is not None else s.ws.candidates
                first, unchecked, hidden = candidates[:3]
                for c in candidates:
                    if page is not None:
                        c.compare = c in (first, hidden)
                    else:
                        c.enabled = c in (first, hidden)
                if page is not None:
                    page.refresh()
                    viewer = page.viewer
                    viewer.set_count(4)
                    viewer.slots = ["input"] * 4
                    viewer.assign_active(first.uid)
                    candidate_list = page.list
                else:
                    w._refresh_list()
                    viewer = w.grid
                    for tile in viewer.tiles:
                        tile.assign(0)
                    viewer.assign_selected(first.uid)
                    candidate_list = w.list
                viewer.set_focus(True)
                active = viewer.active if page is not None else viewer.selected
                before = list(viewer.slots) if page is not None else [t.view.key for t in viewer.tiles]
                self.assertNotIn(hidden.uid, before)

                def current():
                    return viewer.slots[viewer.active] if page is not None else viewer.selected_key()

                target = viewer.panes[0] if page is not None else viewer.tiles[active].view
                target.setFocus()
                self.app.processEvents()
                if page is not None:
                    viewer.assign_active("input")
                else:
                    viewer.assign_selected(0)
                QTest.keyClick(target, Qt.Key.Key_PageUp)
                self.assertEqual(current(), hidden.uid)
                QTest.keyClick(target, Qt.Key.Key_PageDown)
                self.assertEqual(current(), first.uid)
                for key, expected in ((Qt.Key.Key_Right, hidden), (Qt.Key.Key_Down, first),
                                      (Qt.Key.Key_PageDown, hidden), (Qt.Key.Key_Left, first),
                                      (Qt.Key.Key_Up, hidden), (Qt.Key.Key_PageUp, first)):
                    QTest.keyClick(target, key)
                    self.assertEqual(current(), expected.uid)
                    self.assertIs(page._selected() if page is not None else w._selected(), expected)
                    self.assertTrue(viewer.focus)
                    self.assertEqual(viewer.active if page is not None else viewer.selected, active)
                    assignments = viewer.slots if page is not None else [t.view.key for t in viewer.tiles]
                    self.assertEqual([k for i, k in enumerate(assignments) if i != active],
                                     [k for i, k in enumerate(before) if i != active])
                after = list(viewer.slots) if page is not None else [t.view.key for t in viewer.tiles]
                self.assertEqual(after, before)
                candidate_list.setFocus()
                self.app.processEvents()
                repeat = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_PageDown,
                                   Qt.KeyboardModifier.NoModifier, "", True)
                self.app.sendEvent(candidate_list, repeat)
                self.assertEqual(current(), hidden.uid)

                editor = QLineEdit(page.left if page is not None else w)
                editor.setText("abc")
                editor.show()
                editor.setFocus()
                self.app.processEvents()
                QTest.keyClick(editor, Qt.Key.Key_Left)
                self.assertEqual(editor.cursorPosition(), 2)
                self.assertEqual(current(), hidden.uid)
                editor.hide()
                combo = viewer.slot_combos[0] if page is not None else viewer.tiles[active].combo
                combo.setFocus()
                self.app.processEvents()
                with patch.object(w, "_navigate_focus_candidate") as navigate:
                    QTest.keyClick(combo, Qt.Key.Key_Up)
                navigate.assert_not_called()
                if page is not None:
                    viewer.assign_active(hidden.uid)
                else:
                    viewer.assign_selected(hidden.uid)
                target.setFocus()
                self.app.processEvents()
                viewer.set_focus(False)
                QTest.keyClick(target, Qt.Key.Key_Right)
                self.assertEqual(current(), hidden.uid)
                viewer.set_focus(True)
                if page is not None:
                    first.compare = False
                else:
                    first.enabled = False
                QTest.keyClick(target, Qt.Key.Key_Right)
                self.assertEqual(current(), hidden.uid)
                if page is not None:
                    hidden.compare = False
                else:
                    hidden.enabled = False
                messages = []
                s.message.connect(messages.append)
                QTest.keyClick(target, Qt.Key.Key_PageDown)
                s.message.disconnect(messages.append)
                self.assertEqual(messages, ["No candidates are checked."])
                self.assertEqual(current(), hidden.uid)
                self.assertTrue(viewer.focus)

    def test_comparison_settings_restore_and_auto_run_checked_candidates(self):
        settings.save({"tools": {"siril": "unchanged"}})
        img = synth.make_field((180, 240), stars=10).image
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.app.processEvents()
        self.assertEqual(w.list.count(), len(w._add_choices()))
        poly = next(c for c in s.ws.candidates
                    if c.tool == "reference" and c.params["method"] == "poly")
        for i in range(w.list.count()):
            item = w.list.item(i)
            item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) == poly.uid
                               else Qt.CheckState.Unchecked)
        w._pick_candidate(poly.uid)
        with patch("astrolab.ui.mainwindow.ParamDialog") as dialog:
            dialog.return_value.exec.return_value = 1
            dialog.return_value.values.return_value = {"label": "Faint sky poly", "degree": 3}
            w.edit_selected()
        w.grid.select(1)
        w.grid.assign_selected(poly.uid)
        ident = poly.settings_id
        with patch.object(s.ws, "_dispatch", wraps=s.ws._dispatch) as dispatch:
            s.open_array(img)
            self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0
                                 and any(c.ok for c in s.ws.candidates)))
            poly = next(c for c in s.ws.candidates if c.settings_id == ident)
            self.assertTrue(poly.ok, poly.error)
            self.assertEqual(dispatch.call_count, 1)
            self.assertTrue(all(c.status == "pending" for c in s.ws.candidates if not c.enabled))
            w._pick_candidate(poly.uid)
            w.strength_slider.setValue(40)
            w.strength_button.click()
            self.assertTrue(pump(self.app, lambda: poly.ok and poly.strength == 0.4 and s._jobs == 0))
            w.sensitivity_slider.setValue(15)
            w.mask_button.click()
            self.assertTrue(pump(self.app, lambda: s.ws.mask_params.signal_sigma == 1.5 and s._jobs == 0))
        w.grid.set_mode("model")
        self.assertEqual(settings.load()["tools"]["siril"], "unchanged")
        w.close()
        s.pool.shutdown(wait=True)

        s2 = UiSession()
        w2 = MainWindow(s2)
        w2.show()
        self.app.processEvents()
        restored = next(c for c in s2.ws.candidates if c.settings_id == ident)
        self.assertEqual(restored.label, "Faint sky poly")
        self.assertEqual(restored.params["degree"], 3)
        self.assertEqual(restored.strength, 0.4)
        self.assertEqual(sum(c.enabled for c in s2.ws.candidates), 1)
        self.assertEqual(w2.grid.tiles[1].view.key, restored.uid)
        self.assertEqual(w2.grid.mode, "model")
        self.assertTrue(w2.mode_actions["model"].isChecked())
        self.assertEqual(s2.ws.mask_params.signal_sigma, 1.5)
        with patch.object(s2.ws, "_dispatch", wraps=s2.ws._dispatch) as dispatch:
            s2.open_array(img)
            self.assertTrue(pump(self.app, lambda: s2.ws.input is not None and s2._jobs == 0
                                 and any(c.ok for c in s2.ws.candidates)))
            restored = next(c for c in s2.ws.candidates if c.settings_id == ident)
            self.assertTrue(restored.ok, restored.error)
            self.assertEqual(w2.grid.tiles[1].view.key, restored.uid)
            self.assertEqual(dispatch.call_count, 1)
            self.assertTrue(all(c.status == "pending" for c in s2.ws.candidates if not c.enabled))
        w2.close()
        s2.pool.shutdown(wait=True)

    def test_invalid_settings_are_reported_without_overwriting_bad_json(self):
        with open(settings.path(), "w", encoding="utf-8") as fh:
            fh.write("{broken")
        s = UiSession()
        messages = []
        s.message.connect(messages.append)
        w = MainWindow(s)
        self.assertIn("Could not restore comparison settings", messages[-1])
        self.assertFalse(any(c.enabled for c in s.ws.candidates))
        w.list.item(0).setCheckState(Qt.CheckState.Checked)
        self.assertIn("Could not save comparison settings", messages[-1])
        with open(settings.path(), encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "{broken")
        w.close()
        s.pool.shutdown(wait=True)

    def test_invalid_comparison_uses_unchecked_defaults_and_preserves_tool_settings(self):
        settings.save({"comparison": {"version": 99}, "tools": {"siril": "unchanged"}})
        s = UiSession()
        messages = []
        s.message.connect(messages.append)
        w = MainWindow(s)
        self.assertIn("Could not restore comparison settings", messages[-1])
        self.assertEqual(w.list.count(), len(w._add_choices()))
        self.assertFalse(any(c.enabled for c in s.ws.candidates))
        w.list.item(0).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(settings.load()["tools"]["siril"], "unchanged")
        self.assertEqual(settings.load()["comparison"]["version"], 1)
        w.close()
        s.pool.shutdown(wait=True)

    def test_new_presets_are_added_unchecked_once_to_saved_comparison(self):
        probe = UiSession()
        window = MainWindow(probe)
        legacy = window._default_comparison()
        window.close()
        probe.pool.shutdown(wait=True)
        degree3 = [c for c in legacy["candidates"] if c["params"].get("degree") == 3]
        self.assertEqual({c["tool"] for c in degree3}, {"siril", "reference"})
        keep = [c for c in legacy["candidates"] if c not in degree3]
        keep[0]["enabled"] = True
        legacy.update(candidates=keep, viewports=["original"] * 4)
        legacy.pop("presets")
        settings.save({"comparison": legacy})

        s = UiSession()
        w = MainWindow(s)
        added = [c for c in s.ws.candidates if c.params.get("degree") == 3]
        self.assertEqual({c.tool for c in added}, {"siril", "reference"})
        self.assertFalse(any(c.enabled for c in added))
        self.assertEqual([c.settings_id for c in s.ws.candidates[:len(keep)]], [c["id"] for c in keep])
        self.assertTrue(s.ws.candidates[0].enabled)
        w._pick_candidate(added[0].uid)
        w.remove_selected()
        w.close()
        s.pool.shutdown(wait=True)

        s2 = UiSession()
        w2 = MainWindow(s2)
        self.assertEqual(sum(c.params.get("degree") == 3 for c in s2.ws.candidates), 1)
        w2.close()
        s2.pool.shutdown(wait=True)

    def test_open_is_blocked_while_jobs_are_active(self):
        s = UiSession()
        messages = []
        s.message.connect(messages.append)
        s._jobs = 1
        with patch.object(s, "submit") as submit:
            s.open_array(synth.make_field((64, 64), stars=1).image)
            submit.assert_not_called()
        self.assertIn("Wait for current jobs", messages[-1])
        s._jobs = 0
        s.pool.shutdown(wait=True)

    def test_cancel_candidate_queued_for_execution(self):
        s = UiSession()
        s.ws.input = np.zeros((1, 16, 16), dtype=np.float32)
        c = s.ws.add_candidate("reference", {"method": "poly"})
        release = threading.Event()
        for _ in range(3):
            s.pool.submit(release.wait)
        try:
            s.run(c)
            self.assertEqual(c.status, "running")
            s.cancel(c)
            self.assertEqual(c.status, "cancelled")
            self.assertEqual(s._jobs, 0)
        finally:
            release.set()
            s.pool.shutdown(wait=True)

    def test_candidate_cancelled_before_worker_starts_is_not_dispatched(self):
        s = UiSession()
        s.ws.set_image(synth.make_field((64, 64), stars=1).image)
        c = s.ws.add_candidate("reference", {"method": "poly"})
        cancel = threading.Event()
        cancel.set()
        with patch.object(s.ws, "_dispatch") as dispatch:
            s.ws.run(c, cancel)
            dispatch.assert_not_called()
        self.assertEqual(c.status, "cancelled")
        s.pool.shutdown(wait=True)

    def test_unavailable_selection_fails_visibly_and_empty_selection_runs_nothing(self):
        s = UiSession()
        w = MainWindow(s)
        for i in range(w.list.count()):
            c = s.ws.candidates[i]
            w.list.item(i).setCheckState(Qt.CheckState.Checked if c.tool == "siril"
                                         and c.params.get("interp") == "rbf" else Qt.CheckState.Unchecked)
        chosen = next(c for c in s.ws.candidates if c.enabled)
        s.run(chosen)
        self.assertEqual(chosen.status, "pending")
        img = synth.make_field((180, 240), stars=10).image
        with patch.object(s.ws.siril, "run", side_effect=ToolError("Siril unavailable")), \
             patch.object(s.ws, "_dispatch", wraps=s.ws._dispatch) as dispatch:
            s.open_array(img)
            self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
            chosen = next(c for c in s.ws.candidates if c.enabled)
            self.assertEqual(chosen.status, "failed")
            self.assertIn("Siril unavailable", chosen.error)
            self.assertEqual(dispatch.call_count, 1)
            self.assertTrue(all(c.status == "pending" for c in s.ws.candidates if not c.enabled))
            for i in range(w.list.count()):
                w.list.item(i).setCheckState(Qt.CheckState.Unchecked)
            dispatch.reset_mock()
            s.open_array(img, "second")
            self.assertTrue(pump(self.app, lambda: s.ws.name == "second" and s._jobs == 0))
            self.assertEqual(dispatch.call_count, 0)
        w.close()
        s.pool.shutdown(wait=True)

    def test_stale_original_preview_is_not_restored_after_image_change(self):
        s = UiSession()
        s._generation = 2
        key = (0, "corrected")
        s._building.add((1, key))
        s._built(key, 1, object())
        self.assertNotIn(key, s.sources)
        s.pool.shutdown(wait=True)

    def test_experiment_controls_update_mask_and_selected_result(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        with patch.object(s.ws.siril, "available", return_value=(False, "disabled")), \
             patch.object(s.ws.graxpert, "available", return_value=(False, "disabled")):
            s.open_array(synth.make_field((180, 240), stars=20).image)
            self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0
                                 and any(c.ok for c in s.ws.candidates)))
        c = next(c for c in s.ws.candidates if c.tool == "reference" and c.enabled)
        w._pick_candidate(c.uid)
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
            self.assertTrue(pump(app, lambda: s.ws.input is not None and s._jobs == 0
                                 and any(c.ok for c in s.ws.candidates)))
        self.assertGreaterEqual(len(s.ws.candidates), 1)
        s.ws.add_candidate("reference", dict(method="poly", degree=2, use_mask=True), "ref poly")
        s.ws.add_candidate("reference", dict(method="rbf", use_mask=False, grid=24, smoothing=0.0), "ref naive rbf")
        s.run_all()
        self.assertTrue(pump(app, lambda: all(c.status == "done" for c in s.ws.candidates if c.enabled), 180),
                        [(c.label, c.status, c.error) for c in s.ws.candidates])
        w.grid.assign_defaults()
        out = os.path.join(tempfile.gettempdir(), "astrolab_ui")
        os.makedirs(out, exist_ok=True)
        # draw a protect region around the nebula via the tile API
        H, W = s.ws.input.shape[1:]
        w.grid.regionFinished.emit("protect", [(0.35 * W, 0.25 * H), (0.78 * W, 0.25 * H), (0.78 * W, 0.65 * H), (0.35 * W, 0.65 * H)])
        self.assertTrue(pump(app, lambda: s.ws.masks.signal.any() and len(s.ws.regions) == 1 and s._jobs == 0))
        self.assertTrue(pump(app, lambda: all(c.report is not None for c in s.ws.candidates if c.enabled)))
        for c in (c for c in s.ws.candidates if c.enabled):
            s.run_injection(c)
        self.assertTrue(pump(app, lambda: all("injection" in c.report.values
                                             for c in s.ws.candidates if c.enabled), 120))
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
        s.pool.shutdown(wait=True)


class WorkflowUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["test"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        for p in (patch.object(settings, "path", return_value=os.path.join(tmp.name, "settings.json")),
                  patch("astrolab.adapters.siril.SirilAdapter.available", return_value=(False, "disabled")),
                  patch("astrolab.adapters.graxpert.GraXpertAdapter.available", return_value=(False, "disabled")),
                  patch("astrolab.adapters.rcastro.RcAstroAdapter.available", return_value=(False, "disabled"))):
            p.start()
            self.addCleanup(p.stop)
        self.img = synth.make_field((160, 220), stars=10).image
        self.img[:, :7, :] = 0                       # stacking borders
        self.img[:, :, -5:] = 0

    def test_colour_filter_combos_use_siril_filter_lists(self):
        s = UiSession()
        w = MainWindow(s)
        page = w.pages["color"]
        page.combos["rfilter"].setEditText("Custom red")
        page._fill_lists({"redfilter": ["Siril red"], "greenfilter": ["Siril green"],
                          "bluefilter": ["Siril blue"]})
        for field, expected in (("rfilter", "Siril red"), ("gfilter", "Siril green"),
                                ("bfilter", "Siril blue")):
            self.assertEqual(page.combos[field].itemText(1), expected)
        self.assertEqual(page.combos["rfilter"].currentText(), "Custom red")
        w.close()
        s.pool.shutdown(wait=True)

    def test_steps_from_auto_crop_to_export(self):
        from astrolab.adapters.base import RunResult
        from astrolab.adapters.siril import SpccSpec
        s = UiSession()
        w = MainWindow(s)
        w.show()
        s.open_array(self.img, "m45.fit")
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0
                             and any(c.ok for c in s.ws.candidates)))
        self.assertEqual(w.step, "bge")
        self.assertEqual(s.ws.input.shape, (3, 153, 215))
        c = next(c for c in s.ws.candidates if c.ok)
        w._pick_candidate(c.uid)
        w.accept_selected()
        self.assertEqual(w.step, "color")
        self.assertIs(s.pipeline.output("bge").data, c.output)
        item = next(w.list.item(i) for i in range(w.list.count())
                    if w.list.item(i).data(Qt.ItemDataRole.UserRole) == c.uid)
        self.assertIn("used for colour", item.text())

        log = "log: White balance factors:\nlog: K0: 0.9\nlog: K1: 1.0\nlog: K2: 1.1"
        res = RunResult(output=c.output * 1.5, log=log, script="spcc")
        with patch.object(s.ws.siril, "run_spcc", return_value=res) as run:
            self.assertTrue(s.run_spcc(SpccSpec()))
            self.assertTrue(pump(self.app, lambda: s.pipeline.output("color") is not None))
        self.assertIs(run.call_args.args[0], c.output)
        self.assertEqual(s.pipeline.output("color").meta["spcc"]["white_balance"], [0.9, 1.0, 1.1])
        self.assertIn("0.900", w.pages["color"].summary.toPlainText())
        for key in ("deconv", "denoise", "stars"):
            s.skip_step(key)
        self.assertIs(s.pipeline.final().data, res.output)
        w.goto("stretch")
        self.assertEqual(w.pages["stretch"].history.count(), 6)

        files = []
        s.export_final(os.path.join(self.tmp, "out"), on_done=files.append)
        self.assertTrue(pump(self.app, lambda: files and s._jobs == 0))
        with open(files[0]["manifest"], encoding="utf-8") as fh:
            record = json.load(fh)
        self.assertEqual([st["step"] for st in record["steps"]], ["crop", "bge", "color", "deconv", "denoise", "stars"])
        self.assertEqual(record["spcc"]["white_balance"], [0.9, 1.0, 1.1])
        out = fileio.load(files[0]["image"])
        np.testing.assert_allclose(out.data, res.output, rtol=1e-6)

        w.goto("bge")
        s.accept_candidate(c)                    # a new background result invalidates the later steps
        self.assertEqual([s.pipeline.state(k) for k in ("color", "deconv", "stars")], ["todo"] * 3)

    def test_background_selection_and_colour_use_the_same_candidate(self):
        from astrolab.adapters.base import RunResult
        from astrolab.adapters.siril import SpccSpec
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(self.img)
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0
                             and any(c.ok for c in s.ws.candidates)))
        first = next(c for c in s.ws.candidates if c.ok)
        second = s.ws.add_candidate("reference", {"method": "poly", "degree": 2}, "Second result")
        s.run(second)
        self.assertTrue(pump(self.app, lambda: second.ok and s._jobs == 0))
        for index, c in ((1, first), (2, second), (3, first)):
            w.grid.select(index)
            w.grid.assign_selected(c.uid)
        w._pick_candidate(first.uid)
        self.assertIn(w.grid.selected, (1, 3))
        w.grid.tiles[1].combo.activated.emit(w.grid.tiles[1].combo.currentIndex())
        self.assertEqual(w.grid.selected, 1)
        self.assertIs(w._selected(), first)
        QTest.mouseClick(w.grid.tiles[2].view, Qt.MouseButton.LeftButton)
        self.assertIs(w._selected(), second)
        self.assertEqual(w._selected_uid(), second.uid)
        w._refresh_list()
        self.assertIs(w._selected(), second)
        self.assertEqual(w.grid.selected, 2)
        w.accept_selected()
        self.assertEqual(w.step, "color")
        self.assertIs(s.pipeline.input_for("color").data, second.output)
        self.assertEqual(s.pipeline.output("bge").meta["uid"], second.uid)
        with patch.object(s.ws.siril, "run_spcc", return_value=RunResult(second.output.copy())) as run:
            self.assertTrue(s.run_spcc(SpccSpec()))
            self.assertTrue(pump(self.app, lambda: s.pipeline.output("color") is not None and s._jobs == 0))
        self.assertIs(run.call_args.args[0], second.output)

        w.goto("bge")
        for index in (1, 2, 3):
            w.grid.select(index)
            w.grid.assign_selected(second.uid)
        assignments = [t.view.key for t in w.grid.tiles]
        w._pick_candidate(first.uid)
        self.assertIs(w._selected(), first)
        self.assertEqual(w.grid.selected, -1)
        self.assertFalse(any(t.view.selected for t in w.grid.tiles))
        self.assertEqual([t.view.key for t in w.grid.tiles], assignments)
        w.accept_selected()
        self.assertIs(s.pipeline.input_for("color").data, first.output)
        w.goto("bge")
        w.grid.select(0)
        self.assertIsNone(w._selected())
        self.assertEqual(w.list.selectedItems(), [])
        w.accept_selected()
        self.assertIs(s.pipeline.input_for("color").data, first.output)
        self.assertEqual(w.step, "bge")

    def test_labs_link_candidate_and_viewport_selection(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(self.img)
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        for key in ("deconv", "denoise"):
            with self.subTest(lab=key):
                w.goto(key)
                page = w.pages[key]
                viewer = page.viewer
                first, second, hidden = page.lab.candidates[:3]
                viewer.set_count(3)
                for i, c in ((1, first), (2, second)):
                    viewer.slot_combos[i].setCurrentIndex(viewer.slot_combos[i].findData(c.uid))
                    viewer._combo_chosen(i)
                page._select(first.uid)
                self.assertEqual(viewer.active, 1)
                self.assertTrue(viewer.selection_active)
                QTest.mouseClick(viewer.panes[2], Qt.MouseButton.LeftButton)
                self.assertIs(page._selected(), second)
                self.assertEqual(viewer.active, 2)
                viewer.set_count(2)
                self.assertIs(page._selected(), second)
                self.assertFalse(viewer.selection_active)
                viewer.set_count(3)
                self.assertTrue(viewer.selection_active)
                self.assertEqual(viewer.active, 2)
                with patch.object(s, "apply_lab", return_value=False) as apply:
                    page.apply_selected()
                apply.assert_called_once_with(key, second, force=False)
                assignments = list(viewer.slots)
                page._select(hidden.uid)
                self.assertIs(page._selected(), hidden)
                self.assertFalse(viewer.selection_active)
                self.assertFalse(any(b.isChecked() for b in viewer.slot_buttons))
                self.assertEqual(viewer.slots, assignments)
                page.refresh()
                self.assertFalse(viewer.selection_active)
                QTest.mouseClick(viewer.panes[1], Qt.MouseButton.LeftButton)
                self.assertIs(page._selected(), first)
                self.assertTrue(viewer.selection_active)
                viewer.set_focus(True)
                page._select(hidden.uid)
                self.assertFalse(viewer.selection_active)
                self.assertFalse(viewer.focus)
                viewer.set_count(4)
                QTest.mouseClick(viewer.panes[3], Qt.MouseButton.LeftButton)
                self.assertIsNone(page._selected())
                self.assertEqual(viewer.active, 3)
                QTest.mouseClick(viewer.panes[0], Qt.MouseButton.LeftButton)
                self.assertIsNone(page._selected())
                self.assertTrue(viewer.selection_active)
                self.assertEqual(viewer.active, 0)
                page.refresh()
                self.assertIsNone(page._selected())
        w.close()
        s.pool.shutdown(wait=True)

    def test_axiom_studio_quality_only_shown_for_v4(self):
        from astrolab import labs

        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(self.img)
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        w.goto("stars")
        page = w.pages["stars"]
        candidate = next(c for c in page.lab.candidates if c.tool == "syqon_starless")
        page._select(candidate.uid)
        self.app.processEvents()
        model = page._param_widgets["model"]
        quality = page._param_widgets["studio_quality"]
        self.assertFalse(page.param_form.isRowVisible(quality))

        model.setCurrentIndex(model.findData("v4"))
        self.assertTrue(page.param_form.isRowVisible(quality))
        quality.setChecked(True)
        args = labs._script_args(candidate.tool, candidate.params, 3)
        self.assertEqual(args[-1], "--axiom-studio-quality")

        model.setCurrentIndex(model.findData("mini"))
        self.assertFalse(page.param_form.isRowVisible(quality))
        self.assertNotIn("--axiom-studio-quality", labs._script_args(candidate.tool, candidate.params, 3))
        page._select(page.lab.candidates[0].uid)
        page._select(candidate.uid)
        quality = page._param_widgets["studio_quality"]
        self.assertFalse(page.param_form.isRowVisible(quality))
        model = page._param_widgets["model"]
        model.setCurrentIndex(model.findData("v4"))
        self.assertTrue(page.param_form.isRowVisible(quality))
        self.assertTrue(quality.isChecked())
        quality.setChecked(False)
        self.assertNotIn("--axiom-studio-quality", labs._script_args(candidate.tool, candidate.params, 3))

    def test_star_lab_modes_selection_and_full_image_handoff(self):
        from astrolab.adapters.base import RunResult
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(self.img)
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        w.goto("stars")
        page = w.pages["stars"]
        lab, viewer = page.lab, page.viewer
        self.assertEqual([c.tool for c in lab.candidates], ["starnet", "sxt", "syqon_starless"])
        inp = s.pipeline.input_for("stars")

        def run(tool, params, data, header, ctx, info):
            factor = {"starnet": 0.85, "sxt": 0.9, "syqon_starless": 0.95}[tool.key]
            return RunResult(data * factor, version=f"test {tool.key}", runtime_s=0.01)

        with patch.object(s.lab_env, "status", return_value=(True, "test tool")), \
                patch.object(s.lab_env, "run", side_effect=run) as dispatch:
            page.run_all()
            self.assertTrue(pump(self.app, lambda: all(c.ok for c in lab.candidates)
                                 and s.lab_queue.wait_idle(0.01) and viewer.sources[1] is not None))
            first, second, third = lab.candidates
            self.assertIn("Residual star contrast", page.metrics_view.toPlainText())
            self.assertIn("Nebula level in stars layer", page.metrics_view.toPlainText())
            page._select(second.uid)
            self.assertFalse(viewer.selection_active)
            viewer.set_count(4)
            self.assertEqual(viewer.active, 2)
            QTest.mouseClick(viewer.panes[1], Qt.MouseButton.LeftButton)
            self.assertIs(page._selected(), first)
            before = list(viewer.slots)
            viewer.setFocus()
            QTest.keyClick(viewer, Qt.Key.Key_F2)
            self.assertEqual(viewer.mode, "stars")
            self.assertIn("stars", viewer.labels[1])
            np.testing.assert_array_equal(viewer._image(first.uid)[1], lab.preview_input()[0] - first.output)
            self.assertEqual(viewer.slots, before)
            QTest.keyClick(viewer, Qt.Key.Key_B)
            self.assertTrue(viewer.show_original)
            self.assertIn("Input", viewer.labels[1])
            QTest.keyClick(viewer, Qt.Key.Key_F1)
            self.assertEqual(viewer.mode, "starless")
            self.assertFalse(viewer.show_original)
            self.assertIs(viewer._image(first.uid)[1], first.output)
            QTest.keyClick(viewer, Qt.Key.Key_F)
            self.assertTrue(viewer.focus)
            QTest.keyClick(viewer, Qt.Key.Key_F)
            self.assertFalse(viewer.focus)
            self.assertEqual(viewer.count, 4)
            page.apply_selected()
            self.assertTrue(pump(self.app, lambda: s.pipeline.output("stars") is not None and s._jobs == 0))
            stage = s.pipeline.output("stars")
            self.assertIs(stage.data, inp.data)
            self.assertIs(stage.starless, first.output)
            self.assertEqual(stage.meta["stars"]["tool"], "starnet")
            self.assertEqual(dispatch.call_count, 3)        # the whole-image preview is reused
            page.force_apply.setChecked(True)
            page.apply_selected()
            self.assertTrue(pump(self.app, lambda: s._jobs == 0 and not s.lab_apply))
            self.assertEqual(dispatch.call_count, 4)
            self.assertIs(s.pipeline.final().data, inp.data)
            np.testing.assert_array_equal(s.pipeline.final().starless, first.output)
            exported = []
            s.export_final(os.path.join(self.tmp, "star-output"), on_done=exported.append)
            self.assertTrue(pump(self.app, lambda: exported and s._jobs == 0))
            np.testing.assert_allclose(fileio.load(exported[0]["image"]).data, inp.data)
            np.testing.assert_allclose(fileio.load(exported[0]["starless"]).data, first.output)
            viewer.set_mode("stars")
        w.close()
        s.pool.shutdown(wait=True)
        s2 = UiSession()
        w2 = MainWindow(s2)
        self.addCleanup(s2.pool.shutdown, wait=True)
        self.addCleanup(w2.close)
        self.assertEqual(w2.pages["stars"].viewer.mode, "stars")
        self.assertEqual(w2.pages["stars"].viewer.count, 4)

    def test_star_full_image_failure_can_be_reprocessed(self):
        from astrolab.adapters.base import RunResult
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(self.img)
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        w.goto("stars")
        page = w.pages["stars"]
        candidate = page.lab.candidates[2]
        messages = []
        s.message.connect(messages.append)

        def run(tool, params, data, header, ctx, info):
            return RunResult(data * 0.9)

        with patch.object(s.lab_env, "status", return_value=(True, "test tool")), \
                patch.object(s.lab_env, "run", side_effect=run) as dispatch:
            page._select(candidate.uid)
            page.run_selected()
            self.assertTrue(pump(self.app, lambda: candidate.ok and s.lab_queue.wait_idle(0.01)))
            page.force_apply.setChecked(True)
            dispatch.side_effect = ToolError("SyQon Starless ran out of memory")
            page.apply_selected()
            self.assertTrue(pump(self.app, lambda: s._jobs == 0 and not s.lab_apply))
            self.assertIsNone(s.pipeline.output("stars"))
            self.assertTrue(any("out of memory" in msg for msg in messages))
            dispatch.side_effect = run
            page.apply_selected()
            self.assertTrue(pump(self.app, lambda: s.pipeline.output("stars") is not None and s._jobs == 0))
            self.assertEqual(dispatch.call_count, 3)

    def test_star_lab_displays_imported_starless_and_signed_stars(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(self.img)
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        w.goto("stars")
        inp = s.pipeline.input_for("stars")
        imported = inp.data + 0.001
        path = os.path.join(self.tmp, "starless.fit")
        fileio.write_fits(path, imported, roworder="BOTTOM-UP")
        s.import_step("stars", path, starless=True)
        page = w.pages["stars"]
        self.assertTrue(pump(self.app, lambda: s.pipeline.output("stars") is not None
                             and s._jobs == 0 and page.viewer.sources[1] is not None))
        self.assertEqual(page.viewer.slots[1], "imported")
        self.assertIn("Imported", page.viewer.labels[1])
        page.viewer.pane_clicked(1)
        self.assertIsNone(page._selected())
        page.viewer.set_mode("stars")
        stars = page.viewer._image("imported")[1]
        np.testing.assert_allclose(stars, inp.data - imported, atol=1e-7)
        self.assertLess(float(stars.max()), 0)
        self.assertIs(s.pipeline.output("stars").data, inp.data)
        np.testing.assert_allclose(s.pipeline.output("stars").starless, imported)

    def test_export_starless_and_signed_stars_uses_full_resolution_without_applying(self):
        from astrolab.adapters.base import RunResult
        from astrolab import labs
        s = UiSession()
        w = MainWindow(s)
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(self.img, "m45.fit")
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        w.goto("stars")
        page = w.pages["stars"]
        self.assertFalse(page.export_layers_button.isEnabled())
        inp = s.pipeline.input_for("stars")
        expected = inp.data + np.float32(0.001)
        c = page.lab.candidates[0]
        page.lab.preview = labs.Preview(size=64)
        c.output, c.status = expected[:, :64, :64], "done"
        page.refresh()
        page._select(c.uid)
        self.assertTrue(page.export_layers_button.isEnabled())
        folder = os.path.join(self.tmp, "selected-layers")
        with patch("astrolab.ui.labpage.QFileDialog.getExistingDirectory", return_value=folder), \
                patch.object(s.lab_env, "run", return_value=RunResult(expected)) as run:
            page.export_layers_button.click()
            self.assertTrue(pump(self.app, lambda: s._jobs == 0))
            self.assertEqual(run.call_count, 1)
            np.testing.assert_array_equal(run.call_args.args[2], inp.data)
        starless_path = os.path.join(folder, "m45_starless.fit")
        stars_path = os.path.join(folder, "m45_stars.fit")
        starless, stars = fileio.load(starless_path), fileio.load(stars_path)
        self.assertEqual(starless.meta["roworder"], "BOTTOM-UP")
        self.assertEqual(stars.meta["roworder"], "BOTTOM-UP")
        np.testing.assert_array_equal(starless.data, expected)
        np.testing.assert_array_equal(stars.data, inp.data - expected)
        self.assertLess(float(stars.data.max()), 0)
        # applied to the full image: exporting the same selected candidate must not run the tool again
        with patch.object(s.lab_env, "run", return_value=RunResult(expected)) as run:
            with patch.object(s.labs["stars"], "status", return_value=(True, "")):
                self.assertTrue(s.apply_lab("stars", c, force=True))
            self.assertTrue(pump(self.app, lambda: "stars" not in s.lab_apply and s._jobs == 0))
            self.assertEqual(run.call_count, 1)
            page._show_log()
            self.assertIn("Full image", page.log.toPlainText())
            self.assertIn("finished", page.log.toPlainText())
            again = os.path.join(self.tmp, "applied-layers")
            with patch("astrolab.ui.labpage.QFileDialog.getExistingDirectory", return_value=again):
                page.export_layers_button.click()
            self.assertTrue(pump(self.app, lambda: os.path.isfile(os.path.join(again, "m45_stars.fit"))))
            self.assertEqual(run.call_count, 1)
        s.clear_step("stars")
        self.assertIsNone(s.pipeline.output("stars"))
        s.import_step("stars", starless_path, starless=True)
        self.assertTrue(pump(self.app, lambda: s._jobs == 0))
        page.list.setCurrentRow(-1)
        page.refresh()
        self.assertTrue(page.export_layers_button.isEnabled())
        imported_folder = os.path.join(self.tmp, "imported-layers")
        with patch("astrolab.ui.labpage.QFileDialog.getExistingDirectory", return_value=imported_folder), \
                patch.object(s.lab_env, "run") as run:
            page.export_layers_button.click()
            self.assertTrue(pump(self.app, lambda: s._jobs == 0))
            run.assert_not_called()
        np.testing.assert_array_equal(fileio.load(os.path.join(imported_folder, "m45_starless.fit")).data, expected)
        np.testing.assert_array_equal(fileio.load(os.path.join(imported_folder, "m45_stars.fit")).data,
                                      inp.data - expected)

    def test_open_stretchlab_hands_off_both_layers_without_folder_dialog(self):
        s = UiSession()
        w = MainWindow(s)
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(self.img, "m45.fit")
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        inp = s.pipeline.input_for("stars")
        expected = inp.data * 0.8
        path = os.path.join(self.tmp, "imported.fit")
        fileio.write_fits(path, expected, roworder="BOTTOM-UP")
        s.import_step("stars", path, starless=True)
        self.assertTrue(pump(self.app, lambda: s._jobs == 0))
        w.goto("stretch")
        page = w.pages["stretch"]
        folder = os.path.join(self.tmp, "handoff")
        with patch.object(w, "stretchlab_launcher", return_value="run_stretchlab.bat"), \
                patch("astrolab.ui.steps.tempfile.mkdtemp", return_value=folder), \
                patch("astrolab.ui.steps.QFileDialog.getExistingDirectory",
                      side_effect=AssertionError("unexpected folder dialog")), \
                patch("astrolab.workflow.launch_stretchlab") as launch:
            page.open_stretchlab()
            self.assertTrue(pump(self.app, lambda: launch.called and s._jobs == 0))
            launcher, image, starless, stars = launch.call_args.args
            self.assertEqual(launcher, "run_stretchlab.bat")
            np.testing.assert_array_equal(fileio.load(image).data, inp.data)
            np.testing.assert_array_equal(fileio.load(starless).data, expected)
            np.testing.assert_allclose(fileio.load(stars).data, inp.data - expected, atol=1e-6)
            self.assertTrue(os.path.isfile(os.path.join(folder, "m45_workflow.json")))
        messages = []
        s.message.connect(messages.append)
        with patch.object(w, "stretchlab_launcher", return_value="run_stretchlab.bat"), \
                patch("astrolab.ui.steps.tempfile.mkdtemp", side_effect=OSError("disk full")):
            page.open_stretchlab()
        self.assertIn("Could not create StretchLab hand-off folder: disk full", messages[-1])
        with patch("astrolab.ui.steps.QFileDialog.getExistingDirectory", return_value="") as dialog, \
                patch.object(s, "export_final") as export:
            page.export()
            dialog.assert_called_once()
            export.assert_not_called()

    def test_f2_stretch_preserves_coloured_wings_without_changing_other_views(self):
        from astrolab.ui.labpage import LabViewer
        s = UiSession()
        self.addCleanup(s.pool.shutdown, wait=True)
        viewer = LabViewer(s, star_removal=True)
        self.addCleanup(viewer.close)
        inp = synth.make_field((192, 256), stars=0, gradient_amp=0,
                               nebula_amp=0.001, noise=0.001).image
        wings = synth.gaussian_blob((192, 256), 128, 96, 4, 4)
        stars = np.array([0.015, 0.006, 0.002], np.float32)[:, None, None] * wings
        starless, weaker = inp - stars, inp - stars * 0.5
        original = inp.copy()
        viewer.set_content([("input", "Input", inp), ("one", "One", starless),
                            ("two", "Two", weaker)], ["one", "two"], inp)
        viewer.set_count(3)
        self.assertTrue(pump(self.app, lambda: all(src is not None for src in viewer.sources[:3])))
        input_source, starless_source = viewer.sources[:2]
        curve = display.make_stretch(inp)
        np.testing.assert_array_equal(input_source.levels[0], display.render_image(inp, curve))
        np.testing.assert_array_equal(starless_source.levels[0], display.render_image(starless, curve))
        viewer.set_mode("stars")
        self.assertTrue(pump(self.app, lambda: all(src is not None for src in viewer.sources[:3])))
        halo = viewer.sources[1].levels[0][96, 133].astype(int)
        self.assertGreater(halo[0], 30)
        self.assertGreater(halo[0] - halo[1], 10)
        self.assertGreater(halo[1] - halo[2], 10)
        self.assertGreater(halo[0], int(viewer.sources[2].levels[0][96, 133, 0]))
        np.testing.assert_array_equal(display.render_image(stars, curve)[96, 133], [0, 0, 0])
        self.assertIs(viewer.sources[0], input_source)
        self.assertAlmostEqual(viewer._stretch.black, curve.black)
        viewer.set_show_original(True)
        self.assertIs(viewer.sources[1], input_source)
        viewer.set_mode("starless")
        self.assertIs(viewer.sources[1], starless_source)
        np.testing.assert_array_equal(inp, original)
        np.testing.assert_array_equal(viewer._image("one")[1], starless)

    def test_import_starless_accepts_low_correlation_in_file_orientation(self):
        s = UiSession()
        self.addCleanup(s.pool.shutdown, wait=True)
        inp = synth.make_field((96, 128), seed=4, stars=150, gradient_amp=0,
                               nebula_amp=0.0005, noise=0).image
        expected = synth.make_field((96, 128), seed=4, stars=0, gradient_amp=0,
                                    nebula_amp=0.0005, noise=0).image
        self.assertLess(abs(np.corrcoef(inp.mean(0).ravel(), expected.mean(0).ravel())[0, 1]), 0.1)
        s.open_array(inp)
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        stage_input = s.pipeline.input_for("stars")
        path = os.path.join(self.tmp, "starless.fit")
        fileio.write_fits(path, expected, roworder="BOTTOM-UP")
        s.import_step("stars", path, starless=True)
        self.assertTrue(pump(self.app, lambda: s._jobs == 0))
        stage = s.pipeline.output("stars")
        self.assertIsNotNone(stage)
        self.assertIs(stage.data, stage_input.data)
        np.testing.assert_array_equal(stage.starless, expected)

    def test_manual_crop_step_and_persisted_options(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        crop = w.pages["crop"]
        crop.auto_check.setChecked(False)
        self.assertFalse(settings.load()["workflow"]["auto_crop"])
        s.open_array(self.img)
        self.assertTrue(pump(self.app, lambda: s.pipeline.original is not None and s._jobs == 0
                             and crop._detected is not None))
        self.assertEqual(w.step, "crop")
        self.assertIsNone(s.ws.input)
        crop.use_detected()
        self.assertEqual(crop.size_label.text(), "215 x 153 px")
        crop.apply()
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        self.assertEqual(w.step, "bge")
        self.assertEqual(s.ws.input.shape, (3, 153, 215))
        w.close()
        s.pool.shutdown(wait=True)

        s2 = UiSession()
        w2 = MainWindow(s2)
        self.assertFalse(s2.auto_crop)
        self.assertFalse(w2.pages["crop"].auto_check.isChecked())
        w2.close()
        s2.pool.shutdown(wait=True)

    def test_deconvolution_lab_compare_apply_and_restore(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        s.open_array(synth.make_field((300, 400), stars=60).image, "m45.fit")
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        w.goto("deconv")
        page = w.pages["deconv"]
        lab = s.labs["deconv"]
        self.assertIs(lab.data, s.pipeline.input_for("deconv").data)
        rl = next(c for c in lab.candidates if c.tool == "builtin_rl")
        bxt = next(c for c in lab.candidates if c.tool == "bxt")
        self.assertIn("disabled", page.list.item(lab.candidates.index(bxt)).toolTip())
        page.preview_size.setCurrentIndex(page.preview_size.findData(512))
        self.assertEqual(lab.preview.size, 512)
        page.run_all()                                       # only the built-in tool is available
        w.goto("color")
        self.assertTrue(pump(self.app, lambda: rl.ok and s.lab_queue.wait_idle(0.01)))
        self.assertTrue(pump(self.app, lambda: page.viewer.sources[1] is not None))
        self.assertEqual(w.step, "color")
        w.goto("deconv")
        self.assertEqual(rl.output.shape, (3, 300, 400))
        self.assertTrue(pump(self.app, lambda: "Star FWHM" in page.metrics_view.toPlainText()))
        self.assertEqual(page.viewer.slots[:2], ["input", rl.uid])
        page.viewer.set_show_original(True)
        page.viewer.show_key(rl.uid)
        self.assertFalse(page.viewer.show_original)
        self.assertTrue(page.viewer.manual[1])
        page.viewer.set_count(1)
        page.viewer.set_active(1)
        self.assertEqual(page.viewer.labels[0], f"B: 1. {rl.label}")
        page.viewer.flip()
        self.assertEqual(page.viewer.labels[0], "A: Input (preview)")

        parallax = next(c for c in lab.candidates if c.tool == "parallax")
        page._select(parallax.uid)
        model = page._param_widgets["model"]
        model.setCurrentIndex(model.findData("ultra"))
        page._param_widgets["strength"].setValue(0.7)
        page._param_widgets["deblur"].setValue(0.2)
        self.assertEqual(parallax.params, {"model": "ultra", "strength": 0.7, "deblur": 0.2})

        page._select(rl.uid)
        page.apply_selected()
        self.assertTrue(pump(self.app, lambda: s.pipeline.output("deconv") is not None and s._jobs == 0))
        out = s.pipeline.output("deconv")
        self.assertIs(out.data, rl.output)                   # the preview covered the image: reused
        self.assertEqual(out.meta["deconv"]["tool"], "builtin_rl")
        lab.set_params(rl, {"iterations": 7})
        w.save_workflow_settings()
        w.close()
        s.pool.shutdown(wait=True)
        saved = settings.load()["workflow"]["labs"]
        self.assertEqual(saved["deconv"]["preview"]["size"], 512)

        s2 = UiSession()
        w2 = MainWindow(s2)
        rl2 = next(c for c in s2.labs["deconv"].candidates if c.tool == "builtin_rl")
        self.assertEqual(rl2.params["iterations"], 7)
        self.assertEqual(s2.labs["deconv"].preview.size, 512)
        w2.close()
        s2.pool.shutdown(wait=True)

    def test_lab_viewport_controls_shortcuts_and_assignments_restore(self):
        s = UiSession()
        w = MainWindow(s)
        w.show()
        self.addCleanup(s.pool.shutdown, wait=True)
        self.addCleanup(w.close)
        s.open_array(synth.make_field((64, 80), stars=5).image)
        self.assertTrue(pump(self.app, lambda: s.ws.input is not None and s._jobs == 0))
        s.skip_step("bge")
        chosen = {}
        for key in ("deconv", "denoise"):
            with self.subTest(lab=key):
                w.goto(key)
                page = w.pages[key]
                viewer = page.viewer
                c = page.lab.candidates[0]
                chosen[key] = c.tool
                viewer.layout_group.button(3).click()
                self.assertEqual(viewer.count, 3)
                self.assertTrue(page.left.isAncestorOf(viewer.controls))
                self.assertTrue(viewer.tiles[1].isAncestorOf(viewer.slot_combos[1]))
                combo = viewer.slot_combos[1]
                combo.setCurrentIndex(combo.findData(c.uid))
                viewer._combo_chosen(1)
                self.assertEqual(viewer.slots[1], c.uid)
                self.assertTrue(viewer.manual[1])
                viewer.set_active(1)
                tile = viewer.panes[1]
                tile.setFocus()
                self.app.processEvents()
                QTest.keyClick(tile, Qt.Key.Key_F)
                self.assertTrue(viewer.focus)
                self.assertEqual(viewer.count, 3)
                self.assertTrue(viewer.tiles[0].isVisible())
                self.assertFalse(viewer.tiles[1].isVisible())
                self.assertEqual(viewer.slot_combos[0].currentData(), c.uid)
                viewer.slot_buttons[0].click()
                self.assertEqual(viewer.active, 1)
                QTest.keyClick(viewer.panes[0], Qt.Key.Key_F)
                self.assertFalse(viewer.focus)
                self.assertEqual(viewer.count, 3)
                QTest.keyClick(viewer.panes[1], Qt.Key.Key_F)
                self.assertTrue(viewer.focus)
                before = list(viewer.slots)
                QTest.keyClick(viewer.panes[0], Qt.Key.Key_B)
                self.assertTrue(viewer.show_original)
                self.assertIn("Input", viewer.labels[0])
                self.assertEqual(viewer.slot_combos[0].currentData(), "input")
                self.assertEqual(viewer.slots, before)
                QTest.keyClick(viewer.panes[0], Qt.Key.Key_B)
                self.assertFalse(viewer.show_original)
                self.assertIn(c.label, viewer.labels[0])
                viewer.original_button.click()
                self.assertTrue(viewer.show_original)
                viewer.original_button.click()
                viewer.focus_button.click()
                self.assertFalse(viewer.focus)
                self.assertTrue(viewer.tiles[2].isVisible())
                editor = QLineEdit(page.left)
                editor.show()
                editor.setFocus()
                self.app.processEvents()
                QTest.keyClick(editor, Qt.Key.Key_B)
                QTest.keyClick(editor, Qt.Key.Key_F)
                self.assertEqual(editor.text(), "bf")
                self.assertFalse(viewer.show_original)
                self.assertFalse(viewer.focus)
                page._select(c.uid)
                page.list.currentItem().setCheckState(Qt.CheckState.Unchecked)
        w.close()
        s.pool.shutdown(wait=True)

        s2 = UiSession()
        w2 = MainWindow(s2)
        self.addCleanup(s2.pool.shutdown, wait=True)
        self.addCleanup(w2.close)
        for key, tool in chosen.items():
            page = w2.pages[key]
            w2.goto(key)
            c = next(c for c in page.lab.candidates if c.tool == tool)
            self.assertFalse(c.compare)
            self.assertEqual(page.viewer.count, 3)
            self.assertEqual(page.viewer.slots[1], c.uid)
            self.assertTrue(page.viewer.manual[1])
        s2.open_array(synth.make_field((64, 80), stars=5).image)
        self.assertTrue(pump(self.app, lambda: s2.ws.input is not None and s2._jobs == 0))
        s2.skip_step("bge")
        for key in chosen:
            w2.goto(key)
            page = w2.pages[key]
            self.assertEqual(page.viewer.slots[1], page.lab.candidates[0].uid)
            self.assertTrue(page.viewer.manual[1])


if __name__ == "__main__":
    unittest.main()
