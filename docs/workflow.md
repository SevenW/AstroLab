# Linear workflow

AstroLab follows the linear part of StretchLab's
[processing order](https://github.com/SevenW/StretchLab/blob/main/docs/processing-order.md):

| # | Step | Done by | Why here |
|---|------|---------|----------|
| 1 | Crop | AstroLab (automatic border detection) | Empty stacking borders break background models and statistics. |
| 2 | Background | AstroLab comparison of Siril, GraXpert, VeraLux Nox and the reference methods | A gradient is additive and skews colour, so it is removed on linear data, before colour calibration. |
| 3 | Colour | Siril `platesolve` + `spcc` | SPCC measures star photometry against Gaia spectra; it needs linear, gradient-free data and the field's coordinates. |
| 4 | Deconvolution | AstroLab lab comparing Siril (RL, Wiener, split Bregman), BlurXTerminator, GraXpert AI, Cosmic Clarity and a reference RL; or an imported result | Blur is a convolution only on linear data. |
| 5 | Noise | AstroLab lab comparing Siril denoise, NoiseXTerminator, GraXpert AI, SyQon Prism, Cosmic Clarity, VeraLux Silentium and a reference wavelet; or an imported result | Deconvolution amplifies noise; keep this reduction gentle. |
| 6 | Stars | AstroLab lab comparing StarNet++, StarXTerminator CLI and SyQon Starless; or an imported layer | A starless layer lets StretchLab stretch stars and nebula separately. |
| 7 | Stretch | StretchLab | Everything that shapes the look comes after the linear stage. |

## How results flow

Every step reads the output of the nearest earlier step that has one (or the original image)
and writes one output. **Skip step** passes the input on unchanged. Replacing a result, for
example accepting another background candidate, resets the results of all later steps, so a later
result is never based on an outdated input. The step bar marks done steps with ✓ and skipped
steps with –.

| Action | Where |
|--------|-------|
| Go to a step | Click the step bar, `Alt+1` … `Alt+7`, `Ctrl+PgUp` / `Ctrl+PgDown` |
| Use the selected background candidate | **Use selected result → Colour** in the Candidates panel, `Ctrl+Return` |
| Zoom / fit in step views | Mouse wheel, double-click to fit, View > Fit / 100% |

Pages other than Background show the step's input and result side by side with the input's
stretch, so the effect of a step is visible at the same display levels.

## 1. Crop

On open, AstroLab finds the largest box whose edges have (almost) no empty pixels: pixels that
are zero or negative in every channel, as stackers fill areas that no frame covered. It then
crops to that box plus an optional extra margin, and starts background extraction. Turn off
**Crop detected borders automatically** to inspect the original first; the page then shows the
detected margins (**Detect borders**), lets you edit them, and **Apply crop → Background**
restarts the comparison. Cropping changes the pixel coordinates, so any plate solution in the
header is removed; the Colour step solves the image again.

## 2. Background

The comparison view described in the [README](../README.md) and in [candidates.md](candidates.md).
The accepted candidate is used at its current correction strength. Its label, parameters and
strength are stored with the result and written to the FITS history and the workflow record.
Candidate and viewport selection are linked: selecting a viewport selects its candidate in the
left panel, and selecting a displayed candidate highlights its viewport. Selecting a candidate
that is not displayed clears the viewport highlight without changing the displayed images.
Selecting an original viewport clears the candidate selection. **Use selected result** passes
the selected candidate's actual processed pixels to colour calibration, not the displayed stretch,
background model or temporary original view.

In **Focus** mode (**F**), use **Left**, **Up** or **Page Up** for the previous ticked candidate,
and **Right**, **Down** or **Page Down** for the next. Navigation wraps through all ticked candidates
in list order, including those not assigned to a viewport, replacing only the focused slot.
These keys work from the viewport or candidate list, not parameter editors or image selectors.

**VeraLux Nox.** VeraLux's gradient reduction (siril-scripts `VeraLux/VeraLux_Nox.py`) is a
background candidate. The script only has a window, so Siril runs it with `pyscript` through
AstroLab's launcher (`astrolab/sirilscripts/veralux_nox.py`), which does what the window does: it
measures the FWHM with `findstar`, removes the stars from a copy for the background estimate (PSF
auto-masking), runs *auto-calculate* (stiffness and signal rejection from the image) unless it is
turned off, and calls the script's engine (`NoxWorker.run`). The engine fits an asymmetric,
smoothness-penalised membrane on a grid of at most 50 cells to the lower envelope of the sky,
down-weighting areas whose multi-scale variance marks them as signal. The result is the script's
output; the background model shown is input minus output.
Nox adds back one pedestal (the 0.1 percentile becomes 0.001) and clips to [0, 1]; the metrics are
offset-invariant. The model fits the whole frame, so crop black stacking borders first. Manual
settings (Parameters): stiffness 1–4 (2.0) and signal rejection 0–100% (50%); PSF auto-masking can
be turned off. Nox needs Siril 1.4+ and the script; see [M45_comparison.md](M45_comparison.md) for
measurements, including its limits with a strong added skyglow.

## 3. Colour: plate solve + SPCC

AstroLab writes a Siril script and runs it with `siril-cli` in a temporary folder:

```text
requires 1.4.0
load in.fit
platesolve -focal=265                  # only when the image has no plate solution (mode "if needed")
spcc -catalog=localgaia "-monosensor=Sony IMX411/455/461/533/571" "-whiteref=Average Spiral Galaxy"
save out
```

* **Plate solve**: *if needed* (default), *always* (`-force`), or *never* (the image must
  already be solved). Centre, focal length and pixel size are optional; empty fields use the
  FITS header (`RA`/`DEC`, `FOCALLEN`, `XPIXSZ`) and Siril's settings.
* **Sensor**: mono (sensor plus R, G, B filters) or OSC (sensor, filter, optional LPF). The
  lists come from Siril's `spcc_list` and can be edited; empty names use Siril's SPCC preferences.
* **White reference**, **catalogue** (automatic, Gaia online, local Gaia) and **limit magnitude**.

The right panel shows the number of stars, the white-balance factors K and background reference B
per channel, the solved resolution, focal length and rotation, and the Siril log. The SPCC settings
are saved for the next run.

The image is passed to Siril bottom-up (standard FITS orientation). Siril flips a top-down image
before solving and reports "output was flipped vertically"; with bottom-up input the WCS solution
refers to the standard orientation, and AstroLab exports bottom-up files so the solution stays
valid in other programs.

Test on macOS with Siril 1.4.6 and the M45 LRGB stack (local Gaia DR3 catalogue): plate solve and
SPCC took about 4 s and used 1673 stars; white balance K = 0.922 / 0.944 / 1.000, background
B = 3.0e-3 / 2.1e-3 / 5.3e-6. With an empty filter selection Siril used the filters from its
preferences.

## 4–5. Deconvolution and noise labs

Both steps are comparison labs: candidates (a tool plus its parameters) run on a preview of the
step's input, are shown side by side and measured against the same input, and the chosen
candidate is then applied to the full image. **Export input**, **Import result** and **Skip step**
remain available for programs AstroLab cannot run (PixInsight, ...).

### Tools

| Step | Candidate | How it runs | Default settings |
|------|-----------|-------------|------------------|
| Deconv | Richardson-Lucy (AstroLab) | in process, Gaussian PSF, no regularisation | FWHM measured from the input, 20 iterations |
| Deconv | Siril Richardson-Lucy | `makepsf stars` + `rl -iters=10 -mul` | multiplicative RL; *gradient* uses Siril's default gradient descent (`-gdstep=`), which hardly changes the image at the default step |
| Deconv | Siril Wiener / split Bregman | `makepsf` + `wiener` / `sb` | PSF fitted to stars; also *blind* or *gaussian* |
| Deconv | BlurXTerminator | RC-Astro CLI `rc-astro bxt` | sharpen stars 0.5, halos 0, nonstellar 0.5, automatic PSF |
| Deconv | GraXpert AI deconvolution | `GraXpert-AI-AS.py` (macOS, CoreML) or siril-scripts `GraXpert-AI.py`, via `pyscript` | object model, strength 0.5, PSF size = measured FWHM |
| Deconv | Cosmic Clarity sharpen | siril-scripts `CosmicClarity_Native.py --mode sharpen`, via `pyscript` and AstroLab's launcher | stars and non-stellar, both 0.5, automatic PSF, AI4 models |
| Noise | Starlet threshold (AstroLab) | in process, soft-thresholded wavelet | 2.5 sigma, 4 scales |
| Noise | Siril denoise | `denoise -mod=1` (NL-Bayes; also `-vst`, `-da3d`, `-sos=`) | NL-Bayes and VST candidates |
| Noise | NoiseXTerminator | RC-Astro CLI `rc-astro nxt` | `--dn 0.9 --fs 5 --it 2`; *separate colour strength* uses `--di` / `--dc` (the CLI rejects `--dn` with per-band options) |
| Noise | GraXpert AI denoise | `GraXpert-AI-AS.py` / `GraXpert-AI.py -denoise` | strength 0.5 |
| Noise | SyQon Prism | siril-scripts `SyQon/Prism.py` | *mini* model (*deep* needs a licence) |
| Noise | Cosmic Clarity denoise | `CosmicClarity_Native.py --mode denoise`, via `pyscript` and AstroLab's launcher | luminance and colour 0.5, *full* mode, AI4 network (also *lite* and *walking*) |
| Noise | VeraLux Silentium | engine of siril-scripts `VeraLux/VeraLux_Silentium.py`, via `pyscript` and AstroLab's launcher | the script's defaults: intensity 25, detail guard 50%, shadow smoothness 10%, chroma 30%, adaptive noise model, stars protected with `findstar` |

Siril tools need `siril-cli` 1.2+; script tools need Siril 1.4+, the script from the official
[siril-scripts](https://gitlab.com/free-astro/siril-scripts) repository (Siril: Scripts > Get
scripts), and the program it calls (GraXpert with its AI models, or the SyQon models). AstroLab
looks for scripts in Siril's copy of the siril-scripts repository, in the script folders of
Siril's preferences (`script_path` in `config.ini` / `config.1.4.ini`), or in the folder set in
File > Tool locations or `ASTROLAB_SIRIL_SCRIPTS`. The RC-Astro CLI is found in its default install folder, in File > Tool
locations, or with `ASTROLAB_RCASTRO`; the right panel shows its licence state. Unavailable tools
stay in the list and report why they cannot run. Other scripts found during the inventory
(SCUNet, DeepSNR) are not offered: they need separate installs or work on stretched data.

Prism can produce a blank GPU result on large images. If its GPU output fails the image-matching
check, AstroLab retries on the CPU and reports the retry in the result warnings and log. CPU
processing can take substantially longer; selecting CPU directly avoids the failed GPU attempt.
An invalid CPU result is still rejected.

**Cosmic Clarity and VeraLux.** Siril runs the scripts in its own Python, and AstroLab
does the same: `pyscript` starts a small launcher from `astrolab/sirilscripts`, which imports the
installed siril-scripts file and calls it. For Cosmic Clarity this is the command line of
`CosmicClarity_Native.py` (`--mode sharpen|denoise`, `--cpu`, ...), the same code as the script's
window, on PyTorch with CUDA, MPS or the CPU. The launcher only adds the AI4 models folder. AstroLab
looks for it in this order: File > Tool locations (*Cosmic Clarity models folder*) or
`ASTROLAB_CC_MODELS`; the script's own setting (`CosmicClarity_Native/settings.json` in Siril's
configuration folder); Siril's `cosmic_clarity` data folder, where the script's *Download models*
puts them; and SetiAstroSuite Pro's `SASpro/runtime/*/models`. The first run may install the
script's own requirements (`sep`, `cryptography`) into Siril's Python, as it does when started from
Siril. The paid AI5 models are not used. VeraLux Silentium has only a window, so its launcher reads
the image, builds the star mask from `findstar`, calls the script's engine
(`apply_noise_reduction`) with the slider values, and writes the result back. VeraLux Nox, the
gradient reduction, is a candidate of the Background step (see above).

**GraXpert on Apple Silicon.** The official `GraXpert-AI.py` runs the models with ONNX Runtime;
on macOS its denoise model ran on the CPU only, even with GPU acceleration on. On macOS AstroLab
therefore prefers
[`GraXpert-AI-AS.py`](https://github.com/SevenW/siril-tools/tree/main/GraXpert-AppleSilicon)
when it is in one of Siril's script folders. It takes the same arguments and runs denoise and
deconvolution models with CoreML when they have been converted with `Onnx2CoreML.py` (a sibling
`model.mlmodelc` bundle), and falls back to ONNX Runtime otherwise. The device *cpu* (`-nogpu`)
limits CoreML to the CPU. The parameter panel shows which script will run, and the legend under
the metrics and the log show the backend the script reported, for example
`Siril 1.4.6, GraXpert-AI-AS.py, CoreML (ALL)`.

### Preview, cache and run queue

* **Preview**: a *region* at full resolution (512–2048 px; **Choose region ...** then click the
  image), the *whole image downscaled* to about 1.5 megapixels, or the *whole image* at full
  resolution. Deconvolution depends on the pixel scale, so tools such as BlurXTerminator and
  GraXpert are only meaningful on a region or the full image. Downscaling also averages away most
  of the noise, so denoisers look ineffective. The page warns about downscaled previews in both
  labs.
* **Cache**: results are cached (up to 1.5 GB, least recently used first) by input, preview,
  tool and parameters, including the device. Changing a parameter back, or returning to an earlier
  region, shows the stored result without running again. **Run selected** explicitly reruns the preview.
* **Run queue**: jobs that can use a GPU (BlurXTerminator, NoiseXTerminator, GraXpert, Prism,
  Cosmic Clarity, unless their device is *cpu*) share a GPU lane, the others a CPU lane. Each lane has a
  concurrency limit (defaults: GPU 1, CPU 2). **Run selected** / **Run all ticked** queue jobs;
  **Cancel selected** / **Cancel all** remove queued jobs and stop running ones (the external
  process is terminated).
* **Use selected on the full image** runs the chosen candidate on the whole input (reusing the
  preview result when the preview already was the whole image) and makes it the step's result.
  Select **Reprocess full image (ignore cache)** to run it again instead of reusing a cached result.
  Tools that take a PSF size get the star FWHM of a full-resolution region: the preview's region,
  or the default centre region after a downscaled or whole-image preview. This applies to AstroLab
  Richardson-Lucy, Siril's *gaussian* PSF and GraXpert's PSF size. The candidate's label (tool plus
  changed parameters) is written to the FITS history and the workflow record.

### Viewer

The buttons **1**–**4** next to *Views* in the left control panel show one to four synchronised views.
Each viewport has its image selector directly above it. The slots **A**–**D**
hold the input and the ticked (*compare*) candidates, or any candidate chosen in a slot's list.
Click a view to make it active; in single view, keys `1`–`4` show slot
A–D and **Space** returns to the previous slot, for quick A/B blinking. All views share zoom, pan
and the input's stretch, so differences are not display differences. **B** (or the B button) toggles
between the original input and the assigned processed images without changing the assignments.
**F** (or the F button) focuses the active slot in one viewport; press it again to restore the
selected number of viewports. As in Background, **Left** / **Up** / **Page Up** and
**Right** / **Down** / **Page Down** cycle backwards and forwards through all ticked candidates
in Focus mode, wrapping in list order and replacing only the active slot. This also applies to
the Stars lab; candidates without a finished preview show their usual status placeholder.
Candidate parameters, comparison checkboxes, the viewport count
and manually chosen images are remembered. Finished results load immediately, even while another
workflow page is open.
Selection follows the same rules as background extraction: the left-panel candidate and highlighted
viewport agree, and an undisplayed candidate leaves no viewport highlighted. Selecting an input or
empty viewport clears the candidate selection. **Use selected on the full image** uses that same
selected candidate.

### Metrics

All measurements are made on luminance, against masks and a star list built once from the preview
input: *sky* (no detectable signal, away from stars), *signal* (extended structure above five noise
sigmas), and up to 200 isolated, unsaturated stars fitted with a circular Gaussian. Noise is the
clipped standard deviation of the sky after removing scales above about 8 px; *detail* is the
1–3 px band-pass contrast on the signal mask with the band-pass noise subtracted. The table marks
the best value of each row in green and shows each metric's definition as a tooltip.

| Deconvolution | Meaning |
|---------------|---------|
| Star FWHM, FWHM after / before | sharpening of stars (lower is sharper) |
| Dark rings, stars with dark rings | depth of the dip 1–3 FWHM around stars below the local background (% of peak), and the share of stars with a significant dip |
| Noise amplification | sky noise after / before |
| Detail gain, detail gain / noise gain | contrast gained by extended structure, and whether it outpaces the noise |
| Star flux kept, sky level shift, new clipped pixels | artefacts: flux not conserved, pedestal changes, clipping |

| Noise | Meaning |
|-------|---------|
| Noise sigma, noise reduction, colour noise reduction | how much (colour) noise was removed |
| Blotchiness | share of the remaining noise at 3–8 px relative to the input; above 1 the leftover is mottled |
| Detail kept, structure in removed part, signal level lost | detail preservation: the removed component should be uncorrelated with the image; *signal level lost* is the removed part on extended structure minus its median on the sky, as % of the structure's level, so a pedestal change does not count |
| Star peaks kept, faint star peaks kept, star FWHM after / before | star preservation |
| Sky level shift | pedestal change |

Siril's denoise applies cosmetic correction by default, which flattens the cores of undersampled
stars and shows up as *structure in removed part*; turn it off in the candidate's parameters to
compare the denoiser alone.

### Measured on M45

[M45_lab_comparison.md](M45_lab_comparison.md) has the full measurements on macOS (Apple M1 Pro,
Siril 1.4.6, RC-Astro CLI 2.7, GraXpert 3.0.2, Cosmic Clarity 1.6.0, VeraLux Silentium 1.0.4,
SyQon Prism mini). It covers every candidate on two 1024 px regions, GPU and CPU times, the
downscaled and whole-image previews, whole image versus region, run queue limits, cache and cancel,
and ratings. In short, on a 1024 px region:

* BlurXTerminator: FWHM ×0.72, no rings, no extra noise, 2.8 s on the GPU.
* Siril split Bregman and Siril RL with total variation are the best free deconvolutions; Siril
  Wiener raises the noise ×4–5.
* Cosmic Clarity sharpen brightens stars (star flux 191–523%).
* NoiseXTerminator (×1.8, 2.2 s) and Siril denoise with cosmetic correction off (×1.8, 0.7 s)
  remove the most noise without harming stars. GraXpert and Silentium are gentler (×1.4).
* Prism and Cosmic Clarity denoise also sharpen and brighten stars.
* All default candidates of a lab run in 20–35 s.

GraXpert with the official script and with `GraXpert-AI-AS.py` (CoreML) on the same region,
including Siril's start-up:

| | `GraXpert-AI.py` (ONNX Runtime) | `GraXpert-AI-AS.py` (CoreML) |
|---|---|---|
| Deconvolution, GPU / CPU | 18–20 s / 34 s | 9–11 s / 20 s |
| Denoise, GPU / CPU | 47 s / 47 s (CPU provider only) | 16–17 s / 31 s |

The metrics of both scripts were identical. The outputs differed by at most 2.8e-5 for denoise.
For deconvolution the mean difference was 1.9e-6 and the maximum 5.8e-3, at a few pixels.

## 6. Stars

The Stars page uses the same candidates, cached preview queue, GPU/CPU limits and linked viewport
selection as the other comparison labs. **B** toggles the original, **F** focuses the selected
viewport and restores the chosen layout, **F1** shows starless images, and **F2** shows the signed
stars layer (`input - starless`). Both views share the input's stretch strength, but F2 stars layers
use a zero black point so faint star wings and colour halos are not clipped by the input sky level.
The input and F1 starless views keep their usual stretch. Negative differences
are retained in the arrays and metrics, although the display renders values below black as black.
Check the F2 view for nebula structure accidentally removed with the stars.

| Tool | Setup and execution |
|---|---|
| StarNet++ | Install its CLI and configure its path in Siril Preferences > Miscellaneous. AstroLab runs `starnet -stretch -nostarmask`: Siril temporarily stretches linear data and inversely stretches the starless result. Optional 2x upscaling and stride controls are available. |
| StarXTerminator | Install the RC-Astro CLI and activate its SXT licence. AstroLab runs `rc-astro sxt` with the selected device and float32 FITS output. |
| SyQon Starless | Install/update `SyQon/Starless.py` with Siril's Scripts > Get scripts, or set the siril-scripts folder in AstroLab. Siril 1.4+ is required. Zenith downloads on first use; Axiom V3 needs its model in Siril's user-data `syqon_starless` folder. Tile size, overlap and GPU/CPU controls map to the script's programmatic interface. AstroLab explicitly loads the saved `starless_in` result so a failed in-place update cannot be mistaken for success. |

Starless layers are checked for matching dimensions, not pixel correlation with the input:
removing bright stars can leave almost no correlation in a star-dominated field. Orientation
comes from the file's row order, and AstroLab passes standard bottom-up FITS to all three tools.
Imported starless layers must likewise have the correct file orientation and dimensions.
Tool failures, missing outputs and unchanged Siril script results still report errors. The F2
stars layer is derived from the input minus this loaded starless image, not a separate starmask file.
SyQon Starless output with no positive pixels or a reported out-of-memory error is rejected. A GPU
run is retried once on CPU, with both logs retained and a warning; an invalid CPU result still fails.

Use a full-resolution region for comparisons: downscaling alters small stars and their artefacts.
Unavailable tools and model/licence errors are shown rather than replaced with another algorithm.
Model downloads, network access and licence activation are managed by the installed tools, not
bundled or performed by AstroLab itself.

### Star-removal metrics

The input's isolated stars and extended-structure masks are shared by all candidates. Best values
per row are highlighted in green; these are diagnostics, not a calibrated overall quality score.

* **Residual star contrast / stars with residuals:** positive core contrast in the starless image,
  relative to the input star, measured against a local annulus. Residuals must exceed three input
  noise sigmas and 1% of the original contrast to count.
* **Star-hole depth / stars with holes:** negative core contrast below the local annulus at the same
  star positions, with the same significance thresholds. This catches over-removal rather than
  rewarding it as perfect star removal.
* **Nebula level / structure in stars layer:** removed signal on the input nebula mask away from
  stars, as a fraction of its level above the sky, and its correlation with the input nebulosity.
  The sky offset uses masked smoothing to exclude removed stars. Near zero is best; a uniform
  pedestal change does not count as nebula leakage.
* **Nebula detail kept / sky level shift:** noise-corrected band-pass contrast should stay near
  100%, and sky shifts near zero. These help reject destructive or blank outputs.

Star metrics are unavailable when no suitable stars are detected; nebula metrics are unavailable
without enough measurable extended structure. These cannot prove that all faint, blended or
saturated stars were removed, or distinguish every compact nebula feature from a star, so inspect
both layer views before choosing a result.

**Use selected on the full image** runs the selected candidate at full resolution (or reuses a
whole-image preview). The step keeps the original input pixels and attaches the chosen starless
layer, including tool/parameter provenance. StretchLab therefore receives both the original and
starless layers for independent stretching. **Import starless layer** loads a same-size linear
FITS/TIFF made in another program (with mono expansion and file row-order handling), attaches it
to the unchanged input and makes it available to StretchLab. It does not import a stars-only image.
**Export Starless & Stars** writes `<name>_starless.fit` and `<name>_stars.fit` as full-resolution,
bottom-up float32 FITS. With a finished candidate selected, it runs that candidate at full
resolution (or reuses a whole-image preview) without changing the applied workflow result.
With no candidate selected, it exports the applied/imported layer. The stars file is the signed
input-minus-starless difference; neither file contains the display stretch.
**Export input** and **Skip step** remain available.

Interfaces verified against [Siril's StarNet command](https://siril.readthedocs.io/en/stable/Commands.html#starnet),
[RC-Astro's CLI installation guide](https://www.rc-astro.com/stand-alone-rc-astro-tools-installation-instructions/)
and [SyQon Starless.py](https://gitlab.com/free-astro/siril-scripts/-/blob/main/SyQon/Starless.py).
Automated tests cover commands and workflow integration with test adapters; the three external
neural-network tools still require validation with your installed executables, licences and models.

## 7. Stretch: StretchLab hand-off

**Export linear result** writes `<name>_linear.fit`, `<name>_starless.fit` (when there is a
starless layer) and `<name>_workflow.json` with the steps, the files and the SPCC summary.
**Open in StretchLab** automatically exports to a unique `astrolab_stretchlab_` folder in the
system temporary directory (kept for StretchLab to read) and starts StretchLab without a
folder dialog. **Export linear result** still asks for your chosen destination. The launch command is
`run_stretchlab.bat|.sh <name>_linear.fit [--starless <name>_starless.fit]`. The launcher is taken
from `ASTROLAB_STRETCHLAB`, File > Tool locations, or a `StretchLab` folder next to AstroLab.
