# AstroLab

Compare astrophotography processing tools side by side, with measurable criteria, and carry the chosen result through the linear processing workflow. Start point: a linear, already-composed RGB image (mono also loads). Each processing step works on the **same immutable input** for every tool it compares.

**Workflow:** 1 Crop → 2 Background (side-by-side BGE comparison) → 3 Colour (plate solve + SPCC in Siril) → 4 Deconvolution → 5 Noise → 6 Stars → 7 Stretch (hand-off to StretchLab). See [docs/workflow.md](docs/workflow.md).

Adapted from [StretchLab](https://github.com/SevenW/StretchLab) (synchronized tiles, pyramid rendering, latest-wins workers, transparent metrics). GPL-3.0-or-later, see [THIRD_PARTY.md](THIRD_PARTY.md).

## Run

Windows:

```
run_astrolab.bat                       # GUI (creates %LOCALAPPDATA%\AstroLab\venv on first run)
run_astrolab.bat path\to\stack.fit
run_astrolab.bat --demo                # synthetic field
run_astrolab.bat bge image.fit --inject --gradient-test --out runs\m45     # headless
```

macOS (also works on Linux):

```sh
./run_astrolab.sh                      # GUI
./run_astrolab.sh path/to/stack.fit
./run_astrolab.sh --demo               # synthetic field
./run_astrolab.sh bge image.fit --inject --gradient-test --out runs/m45
```

The macOS launcher creates its virtual environment in `~/Library/Application Support/AstroLab/venv`
(on Linux, `~/.local/share/AstroLab/venv`). Set `ASTROLAB_VENV` to use another location.
Both launchers install dependencies on first run and when `requirements.txt` changes.

Python 3.10+. Tests: `python -m pytest tests` (set `QT_QPA_PLATFORM=offscreen`).
Local images in `testimages/` and generated results in `runs/` are not included in the repository.

## Workflow

The step bar at the top of the window (`Alt+1` … `Alt+7`, `Ctrl+PgUp` / `Ctrl+PgDown`) switches
between the steps; each step has its own left (controls) and right (information) panel. A step
uses the output of the nearest earlier step that has one, so steps can be skipped, and replacing a
step's result resets every later result.

1. **Crop**: stacking borders are detected and cropped automatically on open (option on the
   Crop page). Turn this off to set the margins yourself and press **Apply crop**.
2. **Background**: the comparison described below. Select the best candidate and press
   **Use selected result → Colour** (`Ctrl+Return`).
3. **Colour**: Siril (1.4+) plate-solves the image when it has no solution and runs SPCC with the
   chosen sensor, filters, white reference and catalogue; the white-balance and background
   factors and the Siril log are shown, with the input and result side by side.
4. **Deconvolution**, 5. **Noise**: comparison labs. Candidates (Siril `rl` / `wiener` / `sb` /
   `denoise`, RC-Astro BlurXTerminator / NoiseXTerminator CLI, GraXpert AI, SyQon Prism, Cosmic
   Clarity and VeraLux Silentium through the official Siril scripts, plus in-process references) run on a full-resolution region, a
   downscaled copy or the whole image, through a cached run queue with GPU/CPU limits and cancel.
   Compare them in 1–4 synchronised views or blink A/B/C/D in one view, with metrics such as star
   FWHM, ringing, noise amplification, noise reduction and detail and star preservation; then
   **Use selected on the full image**. Export / import / skip remain available. See
   [docs/M45_lab_comparison.md](docs/M45_lab_comparison.md) for measured results, timings and ratings.
6. **Stars**: compare StarNet++ (through Siril), StarXTerminator CLI and SyQon Axiom in the same
   lab layout. **F1** shows starless results; **F2** shows the stars layer (input minus starless).
   Metrics flag residual stars, star holes and nebula leakage into the stars layer. Apply the
   chosen tool to the full image, keeping the original together with its starless layer; export /
   import / skip remain available. See [docs/workflow.md](docs/workflow.md#6-stars) for setup.
7. **Stretch**: export the linear result (plus starless and stars layers and a JSON record of the steps)
   and open it in [StretchLab](https://github.com/SevenW/StretchLab). The launcher is found next
   to the AstroLab folder, in File > Tool locations, or with `ASTROLAB_STRETCHLAB`.

## Tools compared

| Candidate | How it runs | Status |
|---|---|---|
| Siril **sample-based** BGE (RBF or polynomial) | `siril-cli -s` script, `subsky -rbf ...` / `subsky <degree> ...` | sample-based methods tested against Siril 1.4.6; some options require 1.5 |
| Siril **automatic** (sample-free) BGE | `subsky -auto ...` (Siril 1.5; crop black borders first) | external automatic mode requires Siril 1.5 |
| Siril automatic **(Python)** | in-process adaptation; crop black borders first | available without Siril; not yet compared against a real Siril 1.5 build |
| GraXpert AI | installed GraXpert ONNX model, run directly on CPU | classical methods use the GraXpert CLI; RBF smoke-tested on Mac, other settings unverified |
| VeraLux Nox (gradient reduction) | siril-scripts `VeraLux_Nox.py` engine via `siril-cli` `pyscript` and AstroLab's launcher; auto-calculate or manual stiffness / signal rejection (Siril 1.4+) | tested with Nox 1.1.0 and Siril 1.4.6 on macOS; suited to residual gradients, removes little of a strong skyglow ([M45_comparison.md](docs/M45_comparison.md)) |
| AstroLab reference (RBF / polynomial, honours your regions) | in process | verified |
| Imported results (PixInsight, APP, GradientXTerminator in Photoshop, ...) | File > Import | verified |

Set executable locations in File > Tool locations (or `ASTROLAB_SIRIL`, `ASTROLAB_GRAXPERT`; VeraLux Nox is found in Siril's script folders or with `ASTROLAB_SIRIL_SCRIPTS`). External commands run in isolated temp folders; your files are never touched. Orientation flips in their output are detected and corrected.

The **Experiment** controls let you explore the sky/nebula trade-off:

* **Nebula sensitivity** lowers or raises the detection threshold (in robust smoothed-residual
  sigma). Move right for more potential nebulosity, then press **Apply mask** to rebuild the masks and scores.
  The mask overlay appears automatically: green is sky, magenta is possible nebulosity.
  User-drawn regions remain in place. Select and run the masked AstroLab reference or classical
  GraXpert candidate to refit it; the mask does not control GraXpert AI or Siril.
* **Correction strength** applies to the selected candidate. Press **Apply strength and
  rerun** to blend the input and that tool's full result: 0% is the input, 100% is the
  original result. This blends any pedestal or clipping as well as the background correction;
  it does not change the tool's fit. Imported candidates cannot be rerun this way. Scores,
  injection and gradient tests, displayed model, and exported output use the selected strength;
  the exported manifest records it. For divide corrections the displayed model at partial
  strength is derived from the blended output. Add a second candidate to compare strengths
  side by side, and use **Parameters** to give the candidates distinct labels.

Automatic detection is only a proxy: broad faint nebulosity and skyglow can be ambiguous.
Use protect and clean-sky include regions to provide guidance, and inspect the resulting masks.

The candidate list shows the available presets, including tools that are not installed. Check the
candidates you want to run; opening an image automatically runs the checked candidates, and
**Run all** runs checked pending, failed, or cancelled candidates. An unavailable checked tool
reports a failure. You can still run an individual unchecked candidate with **Run**.
Choose each viewport's candidate using its selector or double-click a candidate to assign it to
the selected viewport. In the corrected-image view (`F1`), hold **B** to show the original in
all viewports and release it to return to the corrected results. See [docs/candidates.md](docs/candidates.md)
for what each candidate does and [docs/M45_comparison.md](docs/M45_comparison.md) for a measured comparison.

Candidate selections, parameters, labels, correction strengths, viewport assignments, view mode,
and the applied nebula threshold are saved for the next run. Imported results are specific to
their image and are not restored automatically. Opening another image waits until current jobs
have finished.

When Siril is unavailable or older than 1.5, the default automatic candidate is explicitly
labelled **Siril automatic (Python)** instead of invoking the external Siril automatic mode.
It can also be added separately when Siril 1.5 is installed. On Siril 1.4, sample-based
division, random sampling, gradient optimization and border options require an upgrade to 1.5.

For GraXpert AI, install a background-extraction model through GraXpert first. AstroLab discovers
models in GraXpert's user data folder, selects the latest installed version by default, and does
not download or bundle models. AI BGE runs on CPU, following the Siril GraXpert AI interface;
the GPU option applies only to the GraXpert CLI. Classical methods still require the executable.
On the M45 test image, GraXpert 3.0.2 RBF completed but reported an ill-conditioned fit;
AstroLab displays this warning when GraXpert reports it.

## Standalone Siril background extraction

`astrolab/siril_bge.py` adapts Siril's algorithms to Python; it does not require Siril
and powers the separately labelled Python automatic candidate. It accepts linear floating-point
mono `(H, W)` or channel-first RGB `(3, H, W)` NumPy arrays, normally scaled to 0-1:

```python
from astrolab.siril_bge import extract_background
result = extract_background(image, method="rbf", samples=20, tolerance=1.0)
corrected, background, sample_xy = result
result = extract_background(image, method="poly", degree=2)
result = extract_background(image, method="auto", simplified=True, degree=1)
```

`rbf` and `poly` generate and filter a 25-pixel sample grid; `optimize=True` moves samples
to nearby darker patches and `border=50` excludes a 50-pixel border. Set `tolerance=0`
to keep all positive samples. `auto` is Siril's separate sample-free multiscale method;
its optional simplified stage first fits a polynomial. Crop black stacking borders before
using `auto`. Both methods can remove real nebulosity; inspect the background model.
The returned model is the absolute background, not the offset-corrected subtraction.
Use `correction="divide"` for multiplicative correction.
On a synthetic linear-gradient test, the default sample-free fit left much of the gradient,
whereas its simplified polynomial-first option removed it; check the result rather than
assuming either option works for every image.

The module can also run directly on floating-point FITS or `.npy` files:

```text
python -m astrolab.siril_bge input.fit output.fit --method auto
python -m astrolab.siril_bge input.fit output.fit --method rbf --samples 20 --border 50
python -m astrolab.siril_bge input.npy output.npy --method poly --degree 2
python -m astrolab.siril_bge --help
```

Inputs and outputs must have matching formats; output files are never overwritten.
NumPy and SciPy are required, plus Astropy for FITS. This adaptation covers regular-grid
sampling, not Siril's random/CFA/dither options. Numerical differences from Siril are possible
and direct comparison against a real Siril 1.5 build has not yet been performed.

## What is measured

All masks come from the *input* only: valid, stars, sky, nebula (auto proxy, extend it with **protect** regions: Regions menu or `P`; `K` shows the masks). Metrics are offset-invariant (GraXpert adds a pedestal and clips to [0, 1]).

* **Residual gradient** on the sky, per channel, plus colour gradient.
* **Background model** image for every candidate (native when the tool writes one, otherwise input minus output, checked for consistency). View: `F2`.
* **Signal loss** (nebulosity absorbed by the model), per R/G/B: the model inside the nebula is compared with a smooth trend inferred from clean sky. Reference surfaces disagree (that *is* the BGE ambiguity), so the result is a **bracket** (polynomial extrapolation .. thin-plate interpolation) with the midpoint first. On synthetic ground truth the truth fell inside the bracket. Absorbed-signal map: `F3`.
* **Injection test** (ground truth): known faint blobs (neutral, blue, red) are added to clean sky, the tool is re-run, and the fraction lost is measured per channel.
* **Gradient test** (ground truth): a known skyglow is added, the tool is re-run, and the leftover gradient and the nebula signal lost because of it are measured. Useful when the supplied image is already flat, as the M45 test image is.
* **Over-subtraction / clipping**: dark regions in nebula and star halos, negative and saturated pixels.
* **Colour patches**: low-passed chroma deviation above a threshold, listed with position, size, hue and whether it lies in the nebula; overlay `F4`. Patches on clean sky raise a flag.

Ranking is the trade-off plot (residual gradient vs estimated loss, Pareto front) with raw numbers and flags, not a single score. Display is a shared STF-style stretch with the sky pedestal matched between tiles, so differences you see are structure, not offsets.

## Siril

Add the `siril/` folder to Siril's script folders (Preferences > Scripts) and run **AstroLab**. File > Send selected result to Siril replaces the pixel data under an image lock with undo. This bridge is **untested with a live Siril**.

## Layout

```
astrolab/
  fileio.py        unclipped float32 FITS/TIFF I/O
  masks.py         valid / stars / sky / nebula masks, regions
  metrics/bge.py   BGE metrics
  metrics/lab.py   deconvolution, noise-reduction and star-removal metrics
  inject.py        injection and gradient tests
  adapters/        siril (BGE, plate solve + SPCC, lab commands and scripts), graxpert, rcastro,
                   nox (VeraLux Nox BGE), reference and labref (in-process methods), shared process runner
  workspace.py     headless BGE core (candidates, scoring, export + manifest)
  labs.py          deconvolution / noise / stars labs: tools, previews, result cache, run queue
  workflow.py      workflow steps, pipeline of step outputs, crop detection, StretchLab launch
  display.py       shared stretch, pedestal matching, 8-bit pyramids
  ui/              PySide6 app (mainwindow: step shell; steps: per-step panels; stageview: before/after;
                   labpage: deconvolution / noise / stars labs)
  cli.py           headless `bge` command
```

## Known limitations

* The auto nebula mask is a proxy; the signal-loss estimate is only as good as the nebula region. Draw protect regions on the real nebulosity.
* Divide-mode (multiplicative) corrections are scored on input minus output; interpret with care.
* Not yet verified live: real Siril (output offset/clipping of `subsky`, availability of `-auto`), GraXpert splines/Kriging and other classical settings, the Siril bridge.
* The deconvolution and noise labs were tested headless on macOS (Siril 1.4.6, RC-Astro CLI 2.7,
  GraXpert 3.0.2, CosmicClarity_Native.py 1.6.0, VeraLux Silentium 1.0.4, SyQon Prism mini; see
  [docs/M45_lab_comparison.md](docs/M45_lab_comparison.md)); on Windows only the built-in
  candidates have been run.
* The Colour step was tested headless with Siril 1.4.6 on macOS; the StretchLab hand-off is untested on macOS.
