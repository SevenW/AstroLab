# SPDX-License-Identifier: GPL-3.0-or-later
import subprocess
import sys

import numpy as np
import pytest

from astrolab.siril_bge import extract_background


def field(shape=(200, 300)):
    y, x = np.indices(shape)
    return (0.25 + 0.0002 * x + 0.0001 * y).astype(np.float32)


@pytest.mark.parametrize("method", ["poly", "rbf"])
def test_sample_methods_generate_grid_and_remove_gradient(method):
    image = field()
    result = extract_background(image, method=method, samples=8, tolerance=0, degree=1)
    assert len(result.samples) >= 16
    assert result.background.shape == image.shape
    assert np.std(result.output) < np.std(image) * 0.15
    np.testing.assert_allclose(result.output, image - result.background + result.background.mean(),
                               atol=0.003)


def test_sample_rejection_and_border():
    image = field()
    image[40:100, 100:180] += 0.6
    all_samples = extract_background(image, method="poly", samples=8, tolerance=0, border=15)
    filtered = extract_background(image, method="poly", samples=8, tolerance=1, border=15)
    assert len(filtered.samples) < len(all_samples.samples)
    assert np.all(filtered.samples[:, 0] >= 15)
    assert np.all(filtered.samples[:, 0] < image.shape[1] - 15)
    assert np.all(filtered.samples[:, 1] >= 15)
    assert np.all(filtered.samples[:, 1] < image.shape[0] - 15)


@pytest.mark.parametrize("simplified", [False, True])
def test_auto_rgb_preserves_bright_structure(simplified):
    gradient = field()
    y, x = np.indices(gradient.shape)
    nebula = (0.16 * np.exp(-((x - 150) ** 2 + (y - 100) ** 2) / 300)).astype(np.float32)
    image = np.stack([gradient + nebula, gradient * 0.9 + nebula, gradient * 1.1 + nebula])
    result = extract_background(image, simplified=simplified)
    assert result.samples is None
    assert result.output.shape == image.shape
    assert np.isfinite(result.output).all()
    sky = (x < 75) | (x > 225)
    if simplified:
        assert np.std(result.output[0][sky]) < np.std(image[0][sky]) * 0.1
    assert result.output[0, 100, 150] - np.median(result.output[0][sky]) > 0.1
    np.testing.assert_allclose(result.output, image - result.background
                               + np.median(result.background, axis=(1, 2))[:, None, None], atol=1e-6)


@pytest.mark.parametrize("method", ["auto", "rbf", "poly"])
def test_division_correction(method):
    image = field()
    result = extract_background(image, method=method, correction="divide",
                                samples=8, tolerance=0)
    level = (np.median(result.background) if method == "auto" else image.mean())
    np.testing.assert_allclose(result.output, image / result.background * level, atol=1e-6)


def test_invalid_and_insufficient_inputs_are_rejected():
    with pytest.raises(ValueError, match="floating-point"):
        extract_background(np.zeros((40, 40), dtype=int))
    with pytest.raises(ValueError, match="downsample"):
        extract_background(np.ones((4, 4), dtype=np.float32), downsample=4)
    with pytest.raises(ValueError, match="samples"):
        extract_background(np.ones((20, 20), dtype=np.float32), method="poly")
    with pytest.raises(ValueError, match="tolerance"):
        extract_background(np.ones((100, 100), dtype=np.float32), method="poly")
    with pytest.raises(ValueError, match="parameters"):
        extract_background(field(), method="auto", degree=1.5)


def test_standalone_cli_npy(tmp_path):
    source, output = tmp_path / "input.npy", tmp_path / "output.npy"
    np.save(source, field())
    cmd = [sys.executable, "-m", "astrolab.siril_bge", str(source), str(output),
           "--method", "poly", "--samples", "8", "--tolerance", "0"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert np.std(np.load(output)) < np.std(np.load(source)) * 0.15
    assert subprocess.run(cmd, capture_output=True, text=True).returncode != 0


def test_standalone_cli_fits(tmp_path):
    from astropy.io import fits

    source, output = tmp_path / "input.fit", tmp_path / "output.fit"
    fits.writeto(source, field(), fits.Header({"OBJECT": "test target"}))
    subprocess.run([sys.executable, "-m", "astrolab.siril_bge", str(source), str(output),
                    "--method", "poly", "--samples", "8", "--tolerance", "0"],
                   check=True, capture_output=True, text=True)
    data, header = fits.getdata(output, header=True)
    assert header["OBJECT"] == "test target"
    assert data.shape == field().shape
    assert np.std(data) < np.std(field()) * 0.15
