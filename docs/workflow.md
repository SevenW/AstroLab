# Linear workflow

AstroLab follows the linear part of StretchLab's
[processing order](https://github.com/SevenW/StretchLab/blob/main/docs/processing-order.md):

| # | Step | Done by | Why here |
|---|------|---------|----------|
| 1 | Crop | AstroLab (automatic border detection) | Empty stacking borders break background models and statistics. |
| 2 | Background | AstroLab comparison of Siril, GraXpert and the reference methods | A gradient is additive and skews colour, so it is removed on linear data, before colour calibration. |
| 3 | Colour | Siril `platesolve` + `spcc` | SPCC measures star photometry against Gaia spectra; it needs linear, gradient-free data and the field's coordinates. |
| 4 | Deconvolution | External (BlurXTerminator, Siril, PixInsight) | Blur is a convolution only on linear data. |
| 5 | Noise | External (NoiseXTerminator, GraXpert denoise, ...) | Deconvolution amplifies noise; keep this reduction gentle. |
| 6 | Stars | External (StarXTerminator on linear data) | A starless layer lets StretchLab stretch stars and nebula separately. |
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

## 4–6. Deconvolution, noise, stars

These steps use other programs. **Export input** writes the step's input as a float32 FITS file;
**Import result** loads the processed file (a mono result is repeated over RGB; flips are detected
and undone). On the Stars step, **Import starless layer** keeps the image and adds the starless
layer, which StretchLab can use for separate star and nebula stretches. StarNet++ needs stretched
data, so leave it to StretchLab.

## 7. Stretch: StretchLab hand-off

**Export linear result** writes `<name>_linear.fit`, `<name>_starless.fit` (when there is a
starless layer) and `<name>_workflow.json` with the steps, the files and the SPCC summary.
**Open in StretchLab** exports to a folder you choose and starts StretchLab with
`run_stretchlab.bat|.sh <name>_linear.fit [--starless <name>_starless.fit]`. The launcher is taken
from `ASTROLAB_STRETCHLAB`, File > Tool locations, or a `StretchLab` folder next to AstroLab.
