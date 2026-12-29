# M45 deconvolution and noise-reduction comparison

Every candidate of the Deconvolution and Noise labs was run on the macOS test machine with
`M45_LRGB.fit` and measured with the lab's own metrics. The tests cover three things:

* what each tool does to stars, noise and structure;
* how long it takes on the GPU and on the CPU, and for each preview mode;
* how well the run queue, the result cache and cancel work.

See [workflow.md](workflow.md#45-deconvolution-and-noise-labs) for how the labs work and for the
metric definitions. This page reports the measurements, the conclusions, and the changes they led to.

## Setup

### Machine and tools

| | |
|---|---|
| Machine | Apple M1 Pro (10 cores, 16 GB), macOS |
| Siril | 1.4.6 (`siril-cli`) |
| RC-Astro | `rc-astro` CLI 2.7.0, BlurXTerminator and NoiseXTerminator on a trial licence |
| GraXpert | 3.0.2, run through `GraXpert-AI-AS.py` with CoreML models (see [workflow.md](workflow.md#measured-on-m45) for the comparison with ONNX Runtime) |
| Cosmic Clarity | `CosmicClarity_Native.py` 1.6.0 with the AI4 models, PyTorch on MPS (GPU) or the CPU |
| VeraLux Silentium | `VeraLux_Silentium.py` 1.0.4, NumPy on the CPU |
| SyQon Prism | `Prism.py` with the free *mini* model |

The GraXpert *stellar* deconvolution model and the licensed Prism *deep* model were not installed.
Windows numbers are not included: on Windows only the built-in candidates have been run.

### Image and previews

`M45_LRGB.fit` is a linear LRGB stack of 3 × 4161 × 6206 pixels (26 megapixels). The benchmark fed
the stack straight into the labs, with no crop, background extraction or colour calibration first.

Star sharpness varies little across the frame. In the 24 tiles of 1024 px the median star FWHM is
1.82–2.06 px. Two full-resolution regions were therefore used: the lab's default centre region,
and the tile with the widest stars.

| Preview | Size | Reference star FWHM | Stars measured | Sky noise | Input analysis |
|---|---|---|---|---|---|
| Region 1: the default centre region, x 2591–3615, y 1568–2592 | 1024 × 1024 | 1.86 px | 200 | 1.04e-4 | 0.43 s |
| Region 2: the corner tile, x 5120–6144, y 0–1024 | 1024 × 1024 | 2.06 px | 200 | 8.7e-5 | not timed |
| Whole image downscaled 1/5 | 1241 × 832 (1.0 MP) | 0.85 px | 187 | 1.16e-4 | 0.10 s extract + 0.34 s |
| Whole image | 6206 × 4161 (26 MP) | 3.45 px (see below) | 199 | 9.3e-5 | 9.9 s |

In region 1, 25% of the pixels are sky and 9% are extended signal. In region 2 the figures are 11%
and 13%.

On the whole image, the analysis keeps the 200 brightest isolated stars, whose fitted profiles are
broader. Its 3.45 px FWHM is therefore not the typical star size, and whole-image metrics describe
those bright stars only.

### How the numbers were made

Headless scripts on the Mac called the same code as the GUI:

* `ToolEnv.run` to run a tool;
* `metrics.lab.evaluate` for the metrics;
* `Lab` and `RunQueue` for the queue, cache and cancel tests.

Unless a row names a parameter, every candidate used the lab's default settings (see the tool table
in [workflow.md](workflow.md#tools)).

**Times** are the run time the lab shows. This covers:

* writing the input file;
* starting `siril-cli` or `rc-astro`, including Siril's start-up and the script's model loading;
* the processing;
* reading the result back;
* the orientation check.

The metrics are not included. On region 1 every candidate ran twice and both times are given, for
example 2.7–2.8. The other runs ran once. First runs that installed a script's requirements are
excluded.

"GPU" is the tool's default device:

* *auto* for the RC-Astro CLI;
* CoreML for GraXpert;
* MPS for Cosmic Clarity;
* the GPU setting for Prism.

"CPU" is the same candidate with device *cpu*. Silentium, Siril and the AstroLab references always
run on the CPU.

**Metric cost.** Computing the metrics for one candidate took 0.12 s (deconvolution) and 0.3 s
(noise) on a 1024 px region, and 2.1 s and 6.2–6.7 s on the whole image.

## Reading the metrics

All metrics are measured on luminance, against the same input and the same star list. The table
in [workflow.md](workflow.md#metrics) gives the definitions. A few points matter for the tables
below.

* **FWHM after / before** is the median of the per-star ratios. It is not the ratio of the two
  median FWHM columns.
* **Dark rings**: the median dip depth (% of the star's peak) / the share of stars with a
  significant dip.
* **Star flux kept** should stay near 100% for deconvolution. Well above 100% means stars were
  brightened, not just made narrower.
* **Blotchiness** is above 1 for every denoiser, because all of them remove pixel-scale noise more
  than 3–8 px noise. Compare the tools with each other; lower is better.
* **Structure in removed part** near 0 means only noise was removed. A positive value means image
  structure was removed. A negative value means the tool changed structure in the other direction,
  for example by sharpening stars.
* **Detail gain** and **detail kept** mostly measure star halos on this image, not nebula texture.
  See [Limits](#limits).

## Deconvolution

### Region 1 (centre, FWHM 1.86 px)

| Candidate | GPU (s) | CPU (s) | FWHM (px) | FWHM after / before | Rings: depth % / stars % | Noise ampl. | Detail gain | Detail / noise | Star flux % | Sky shift (σ) |
|---|---|---|---|---|---|---|---|---|---|---|
| Richardson-Lucy (AstroLab), 20 iterations | | 1.2 | 1.20 | 0.65 | 1.9 / 72 | 1.98 | 1.00 | 0.50 | 102.2 | +0.10 |
| Richardson-Lucy (AstroLab), 50 iterations | | 2.9 | 1.01 | 0.55 | 1.3 / 63 | 2.68 | 1.00 | 0.37 | 100.9 | +0.23 |
| Siril RL, 10 iterations, multiplicative | | 0.8 | 1.34 | 0.72 | 1.6 / 65 | 1.64 | 1.00 | 0.61 | 101.2 | +0.03 |
| Siril RL + total variation | | 0.9 | 1.34 | 0.72 | 1.5 / 65 | 1.05 | 1.00 | 0.95 | 101.1 | −0.03 |
| Siril RL, gradient method | | 0.8 | 1.86 | 1.00 | 0 / 1 | 1.00 | 1.00 | 1.00 | 99.4 | −0.00 |
| Siril Wiener | | 0.4 | 0.87 | 0.47 | 0.1 / 14 | 3.88 | 1.00 | 0.26 | 100.0 | −0.79 |
| Siril split Bregman | | 0.6 | 0.99 | 0.55 | 0.1 / 7 | 1.14 | 1.00 | 0.88 | 100.5 | −0.03 |
| BlurXTerminator | 2.7–2.8 | 4.8–4.9 | 1.32 | 0.72 | 0 / 0 | 1.00 | 0.58 | 0.58 | 100.7 | −0.31 |
| BlurXTerminator, correct only | 2.8 | | 1.55 | 0.84 | 0 / 0 | 1.00 | 0.98 | 0.98 | 101.1 | −0.03 |
| GraXpert AI deconvolution (object model) | 8.8–10.9 | 19.4–20.4 | 1.86 | 1.00 | 0 / 0.5 | 1.04 | 1.02 | 0.99 | 100.4 | −0.00 |
| Cosmic Clarity sharpen | 8.4–8.5 | 11.6–11.9 | 1.34 | 0.72 | 0 / 0 | 1.26 | 1.52 | 1.21 | 190.9 | −0.24 |
| Cosmic Clarity sharpen, stars only 0.8 | 5.8–5.9 | | 1.26 | 0.68 | 0 / 0 | 1.19 | 1.75 | 1.47 | 264.3 | −0.18 |
| GraXpert AI deconvolution (stellar model) | – | – | – | – | – | – | – | – | – | – |

GraXpert's stellar mode failed with "No models found", because the model was not installed. New
clipped pixels stayed below 0.08% for every candidate.

### Region 2 (corner, FWHM 2.06 px)

One run each, on the default device:

| Candidate | Time (s) | FWHM (px) | FWHM after / before | Rings: depth % / stars % | Noise ampl. | Detail gain | Detail / noise | Star flux % | Sky shift (σ) |
|---|---|---|---|---|---|---|---|---|---|
| Richardson-Lucy (AstroLab) | 1.2 | 1.34 | 0.66 | 2.1 / 80 | 2.02 | 0.91 | 0.45 | 102.2 | −0.20 |
| Siril RL | 0.8 | 1.49 | 0.73 | 1.4 / 68 | 1.66 | 0.92 | 0.55 | 101.3 | −0.17 |
| Siril RL + total variation | 0.8 | 1.49 | 0.73 | 1.4 / 67 | 0.93 | 0.92 | 0.98 | 101.3 | −0.07 |
| Siril Wiener | 0.4 | 0.86 | 0.42 | 0.3 / 4 | 5.33 | 0.92 | 0.17 | 101.2 | −1.36 |
| Siril split Bregman | 0.5 | 0.95 | 0.46 | 0 / 4 | 1.12 | 0.92 | 0.82 | 100.5 | −0.13 |
| BlurXTerminator | 2.7 | 1.31 | 0.64 | 0 / 0 | 1.00 | 0.39 | 0.39 | 100.1 | −0.08 |
| GraXpert AI deconvolution | 9.2 | 2.05 | 1.00 | 0 / 0 | 1.02 | 1.01 | 0.99 | 100.1 | +0.00 |
| Cosmic Clarity sharpen | 11.5 | 1.16 | 0.56 | 0 / 0 | 1.41 | 1.77 | 1.25 | 522.9 | −0.11 |

AstroLab first rejected the Cosmic Clarity result in region 2 as "output does not match the input
image" (correlation 0.87). The orientation check was then relaxed (see
[Changes](#changes-made-after-these-measurements)) and the row above is from the rerun.

### Observations

* **BlurXTerminator** narrows stars as much as Siril's Richardson-Lucy: ×0.72 in the centre and
  ×0.64 in the corner, where the stars are wider. It does so without rings, without extra noise and
  with the star flux kept. It shows the lowest *detail gain* (0.58 and 0.39) because it shrinks the
  star halos that dominate this metric on M45 (see [Limits](#limits)). Correct-only mode only
  corrects the PSF (×0.84). The GPU is 1.8 times faster than the CPU.
* **Siril split Bregman** is the strongest Siril method with few artefacts: ×0.55 and ×0.46, rings
  around 4–7% of the stars, noise ×1.1. Its stars become very small (0.95–0.99 px), so check that
  they are not over-sharpened.
* **Siril Richardson-Lucy** narrows stars to ×0.72, but leaves dark rings around 65–68% of the stars
  and raises the noise ×1.6. *Total variation* regularisation removes the extra noise (×1.05, and
  ×0.93 in the corner) at no cost in sharpness, but it does not remove the rings. The *gradient*
  method changes nothing at Siril's default step size.
* **Siril Wiener** gives the smallest FWHM but raises the noise ×3.9–5.3 and lowers the sky by
  0.8–1.4σ.
* **AstroLab Richardson-Lucy**, a plain reference without regularisation, rings around 72–80% of the
  stars and doubles the noise. 50 iterations sharpen more but add more noise (×2.7).
* **GraXpert AI deconvolution** with the *object* model leaves stars unchanged (×1.00) and changes
  noise by only 2–4%. The stellar model is needed for star sharpening and was not tested.
* **Cosmic Clarity sharpen** sharpens as much as BlurXTerminator, or more in the corner (×0.56), with
  no rings. But it brightens stars: star flux was 191% in the centre, 264% with the stars-only
  setting, and 523% in the corner, and noise rose ×1.2–1.4. Its result also depends on the area
  it sees (see [Whole image versus region](#whole-image-versus-region)).

### Ratings

The ratings reward narrower stars without dark rings, extra noise, flux change or sky shift.

| Rating | Candidate | Summary |
|---|---|---|
| 4.5/5 | BlurXTerminator | Sharp, clean and flux-conserving; 3 s on the GPU. Needs a licence. |
| 4/5 | Siril split Bregman | Strongest free method with few rings and little noise; check for over-sharpened stars. |
| 3.5/5 | Siril RL + total variation | Same sharpening as Siril RL without the extra noise; rings remain. |
| 3/5 | Siril RL (default) | Rings around two thirds of the stars, noise ×1.6. |
| 2.5/5 | AstroLab Richardson-Lucy | A reference: rings around three quarters of the stars, noise ×2. |
| 2/5 | Cosmic Clarity sharpen | Sharp and ring-free, but stars brightened 2–5 times, and the result depends on the region. |
| 2/5 | Siril Wiener | Smallest FWHM, but noise ×4–5 and a sky shift. |
| – | GraXpert AI deconvolution (object) | No measurable effect on stars or noise. |
| – | Siril RL, gradient method | No effect at the default step size. |

## Noise reduction

### Region 1 (centre)

| Candidate | GPU (s) | CPU (s) | Noise red. | Colour noise red. | Blotchiness | Detail kept % | Structure removed | Signal lost % | Star peaks % | Faint star peaks % | FWHM after / before | Sky shift (σ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Starlet threshold (AstroLab) | | 0.2 | 2.02 | 9.6 | 1.97 | 99.8 | −0.08 | −0.9 | 99.3 | 98.4 | 1.00 | +0.67 |
| Siril denoise (NL-Bayes) | | 0.7 | 1.83 | 9.7 | 1.74 | 97.6 | 0.83 | +0.2 | 100.0 | 100.0 | 1.00 | +0.17 |
| Siril denoise, cosmetic correction off | | 0.7 | 1.83 | 9.7 | 1.74 | 100.0 | −0.01 | +0.2 | 100.0 | 100.0 | 1.00 | +0.17 |
| Siril denoise, VST | | 0.7–0.8 | 1.82 | 8.7 | 1.74 | 97.6 | 0.83 | +0.2 | 100.0 | 100.0 | 1.00 | +0.22 |
| Siril denoise, DA3D | | 11.0–11.4 | 2.01 | 8.9 | 1.86 | 97.6 | 0.83 | +0.3 | 100.0 | 100.0 | 1.00 | +0.23 |
| Siril denoise, SOS | | 1.6 | 1.86 | 10.2 | 1.77 | 97.6 | 0.83 | +0.2 | 100.0 | 100.0 | 1.00 | +0.18 |
| NoiseXTerminator | 2.2 | 3.6–3.7 | 1.79 | 6.1 | 1.72 | 99.4 | 0.48 | +0.2 | 103.4 | 102.5 | 0.97 | +0.08 |
| NoiseXTerminator, separate colour 1.0 | 2.2–2.3 | | 1.79 | 11.0 | 1.72 | 99.4 | 0.47 | +0.2 | 103.4 | 102.5 | 0.97 | +0.08 |
| GraXpert AI denoise | 15.2–15.6 | 29.4–31.6 | 1.40 | 1.8 | 1.37 | 100.0 | −0.07 | +0.1 | 100.0 | 100.0 | 1.00 | +0.08 |
| SyQon Prism (mini) | 7.3–7.7 | 13.9–14.2 | 1.70 | 8.3 | 1.90 | 90.7 | 0.21 | +1.2 | 166 | 208 | 0.88 | +0.10 |
| Cosmic Clarity denoise (full network) | 11.1–11.2 | 25.9 | 1.42 | 1.9 | 1.45 | 87.5 | 0.63 | +2.5 | 119 | 117 | 0.96 | +0.07 |
| Cosmic Clarity denoise, lite network | 8.4 | | 1.44 | 1.8 | 1.45 | 81.0 | 0.58 | +2.7 | 141 | 140 | 0.92 | +0.05 |
| Cosmic Clarity denoise, walking network | 11.1–11.2 | | 1.45 | 1.9 | 1.44 | 100.8 | −0.31 | +0.8 | 109 | 106 | 0.98 | +0.12 |
| VeraLux Silentium | | 3.1–3.2 | 1.39 | 1.4 | 1.35 | 99.7 | 0.48 | +0.0 | 99.8 | 99.5 | 1.00 | +0.16 |
| VeraLux Silentium, intensity 60, shadow 40% | | 3.1 | 1.49 | 1.7 | 1.40 | 99.3 | 0.51 | +0.0 | 99.1 | 97.8 | 1.00 | +0.28 |

### Region 2 (corner)

| Candidate | Time (s) | Noise red. | Colour noise red. | Blotchiness | Detail kept % | Structure removed | Signal lost % | Star peaks % | Faint star peaks % | FWHM after / before | Sky shift (σ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Starlet threshold (AstroLab) | 0.2 | 2.62 | 12.2 | 2.71 | 99.4 | −0.16 | +7.9 | 98.8 | 97.9 | 1.00 | +0.83 |
| Siril denoise (NL-Bayes) | 0.7 | 2.41 | 16.5 | 2.33 | 98.9 | 0.63 | +5.9 | 100.0 | 100.0 | 1.00 | +0.49 |
| Siril denoise, cosmetic correction off | 0.6 | 2.41 | 16.5 | 2.33 | 99.7 | 0.01 | +5.9 | 100.0 | 100.0 | 1.00 | +0.49 |
| Siril denoise, VST | 0.7 | 2.44 | 15.0 | 2.35 | 98.9 | 0.63 | +5.8 | 100.0 | 99.9 | 1.00 | +0.55 |
| NoiseXTerminator | 2.4 | 2.74 | 9.0 | 2.64 | 97.9 | −0.16 | +5.1 | 99.7 | 98.9 | 0.99 | +0.41 |
| GraXpert AI denoise | 13.5 | 1.56 | 1.8 | 1.52 | 99.9 | −0.03 | +2.7 | 100.0 | 100.0 | 1.00 | +0.21 |
| SyQon Prism (mini) | 7.8 | 2.57 | 23.3 | 2.84 | 98.1 | −0.38 | +9.9 | 244 | 171 | 0.76 | +0.57 |
| Cosmic Clarity denoise | 11.0 | 1.58 | 1.9 | 1.65 | 116 | −0.63 | +5.8 | 151 | 129 | 0.89 | +0.17 |
| VeraLux Silentium | 3.2 | 1.42 | 1.4 | 1.39 | 99.8 | 0.23 | +2.8 | 99.9 | 99.9 | 1.00 | +0.32 |

### Observations

* **Siril denoise** reduces noise ×1.8 in the centre and ×2.4 in the corner, and colour noise ×10–16,
  in 0.7 s. It leaves stars untouched. With Siril's default cosmetic correction, the removed part
  correlates with the image (0.83). That correction flattens the cores of the undersampled stars.
  With cosmetic correction off, the removed part is pure noise (−0.01) and detail kept rises to
  100%. VST and SOS change little; DA3D reduces noise slightly more (×2.0) but takes 11 s.
* **NoiseXTerminator** removes as much noise as Siril: ×1.8 in the centre and the most in the corner,
  ×2.7. It runs in 2.2 s on the GPU. It slightly sharpens stars (peaks +3%, FWHM ×0.97 in the
  centre). Colour noise reduction is weaker (×6) unless *separate colour strength* is used: colour
  1.0 gives ×11.
* **GraXpert AI denoise** and **VeraLux Silentium** are gentle: ×1.4–1.6. They keep stars and detail
  completely, and they leave the least mottled residual (blotchiness 1.35–1.52). Silentium takes
  3 s on the CPU. GraXpert takes 13–16 s on the GPU and twice that on the CPU.
* **Starlet threshold**, the AstroLab reference, removes the most noise for its cost (×2.0–2.6 in
  0.2 s). But its residual is the most mottled of the classical methods (blotchiness 1.97–2.71), and
  it raises the sky by 0.7–0.8σ.
* **SyQon Prism** (mini) reduces noise strongly (×1.7–2.6, colour noise ×8–23). But it also sharpens
  and brightens stars: peaks were 166–244% and faint star peaks 171–208%, with FWHM ×0.76–0.88. It
  removed 9% of the detail in the centre. It behaves like a deconvolution as well as a denoiser.
* **Cosmic Clarity denoise** reduces noise ×1.4–1.6 and also changes stars: peaks were 119–151%,
  FWHM ×0.89–0.96. In the centre it kept 88% of the detail (81% for the lite network); in the
  corner it raised detail to 116%. The *walking* network is the most neutral variant (detail kept
  101%, star peaks 109%).
* Every tool loses more signal level in the corner (2.7–9.9%) than in the centre (−0.9 to 2.7%).
  The gentle tools, GraXpert and Silentium, lose the least. This was not investigated further.

### Ratings

The ratings reward noise reduction that leaves stars, detail and the sky level unchanged.

| Rating | Candidate | Summary |
|---|---|---|
| 4.5/5 | NoiseXTerminator | Strong, fast, detail kept; slight star sharpening. Needs a licence. |
| 4/5 | Siril denoise, cosmetic correction off | As strong as NXT, stars untouched, 0.7 s, free. With cosmetic correction on (Siril's default), star cores are flattened. |
| 3.5/5 | VeraLux Silentium | Gentle, nothing harmed, 3 s on the CPU. |
| 3.5/5 | GraXpert AI denoise | Gentle, nothing harmed, the cleanest residual; slow (13–16 s per region, 157 s for the whole image). |
| 3/5 | Starlet threshold (AstroLab) | Strong and instant, but a mottled residual and a sky shift. |
| 2/5 | Cosmic Clarity denoise | Changes stars and detail; result depends on the region. The walking network is more neutral. |
| 2/5 | SyQon Prism (mini) | Strong, but stars are sharpened and brightened up to 2.4 times; blank output on the GPU for the whole image. |

## Preview modes

### Run time by preview

The region and the downscaled preview both have about one megapixel; the whole image has 26.

| Candidate | Downscaled 1/5 | Region 1024 px | Whole image | Whole / region |
|---|---|---|---|---|
| Richardson-Lucy (AstroLab) | 0.5 s | 1.2 s | 33.4 s | 28× |
| Siril RL | 0.9 s | 0.8 s | 16.5 s | 21× |
| Siril Wiener | 0.4 s | 0.4 s | 4.8 s | 12× |
| BlurXTerminator | 3.0 s | 2.8 s | 18.4 s | 7× |
| GraXpert AI deconvolution | 7.2 s | 8.8–10.9 s | 82.9 s | 8× |
| Cosmic Clarity sharpen | 8.6 s | 8.5 s | 95.9 s | 11× |
| Starlet threshold (AstroLab) | 0.2 s | 0.2 s | 6.5 s | 33× |
| Siril denoise | 0.7 s | 0.7 s | 10.3 s | 15× |
| Siril denoise, VST | 0.7 s | 0.8 s | 10.8 s | 14× |
| NoiseXTerminator | 2.6 s | 2.2 s | 17.8 s | 8× |
| GraXpert AI denoise | 12.9 s | 15.2–15.6 s | 156.9 s | 10× |
| SyQon Prism (mini) | 9.4 s | 7.3–7.7 s (CPU 13.9–14.2 s) | blank output on the GPU; 228 s on the CPU | 16× (CPU) |
| Cosmic Clarity denoise | 10.0 s | 11.1–11.2 s | 147.4 s | 13× |
| VeraLux Silentium | 2.8 s | 3.1–3.2 s | 44.3 s | 14× |

The external tools have a fixed cost: starting Siril or `rc-astro`, and loading the model. This makes
them grow less than the 25-fold pixel count; BlurXTerminator, for example, grew only 7 times. The
whole-image input analysis adds 9.9 s per preview, and the whole-image metrics add 2–7 s per
candidate. A region preview runs the default candidates of both labs in about a minute (see
[Run queue](#run-queue-cache-and-cancel)); the whole image needs several minutes per GPU tool.

### What a downscaled preview shows

Binning by 5 averages the noise and makes stars 0.85 px wide. That changes what the tools see.

* **Deconvolution** is not meaningful at that scale:
  * FWHM ratios are only 0.86–1.02;
  * Siril RL and Wiener leave rings around 67–71% of the stars;
  * Wiener shifts the sky by −3.9σ.
  The page already warned about this for BlurXTerminator, GraXpert and Cosmic Clarity, the tools
  that depend on the pixel scale.
* **Noise reduction** shows almost nothing for most tools: ×1.03–1.06, because the binning already
  removed most of the noise. The exceptions changed the image strongly:
  * Prism ×1.46, with star peaks at 37% and FWHM ×1.35;
  * Cosmic Clarity ×1.34, with star peaks at 56%.
  Faint star peaks also fall, for example to 84% with GraXpert. The noise lab now warns about
  downscaled previews too (see [Changes](#changes-made-after-these-measurements)).

Use the downscaled preview for a quick look at the whole frame, and judge both steps on a
full-resolution region.

### Whole image versus region

To check that a region predicts the full result, the whole-image output of each candidate was
cropped to region 1 and measured against region 1's input. The whole-image runs used the region's
1.86 px FWHM, as **Use selected on the full image** now does.

| Candidate | Region preview | Crop of the whole-image result |
|---|---|---|
| Richardson-Lucy (AstroLab) | FWHM ×0.65, noise ×1.98 | identical |
| Siril RL | ×0.72, noise ×1.64 | ×0.72, noise ×1.64 |
| Siril Wiener | ×0.47, noise ×3.88 | ×0.45, noise ×4.48 |
| BlurXTerminator | ×0.72, flux 100.7% | ×0.70, flux 101.8% |
| GraXpert AI deconvolution | ×1.00, noise ×1.04 | ×1.00, noise ×1.05 |
| Cosmic Clarity sharpen | ×0.72, noise ×1.26, flux 191% | **×0.90, noise ×1.40, flux 101%** |
| Starlet threshold | noise reduced ×2.02 | ×2.01 |
| Siril denoise | ×1.83 | ×1.77 |
| Siril denoise, VST | ×1.82 | ×1.76 |
| NoiseXTerminator | ×1.79, star peaks 103% | ×1.68, star peaks 104% |
| GraXpert AI denoise | ×1.40 | ×1.38 |
| Cosmic Clarity denoise | ×1.42, detail kept 88%, star peaks 119% | **×1.45, detail kept 98%, star peaks 107%** |
| VeraLux Silentium | ×1.39 | **×1.25** |

* For the Siril tools, the AstroLab references, BlurXTerminator and GraXpert, the region predicts the
  full result within a few percent. Wiener's noise is the exception: ×4.5 on the whole image against
  ×3.9 on the region.
* NoiseXTerminator and Silentium remove 6–11% less noise on the whole image. Both adapt to the noise
  of the whole input.
* **Cosmic Clarity** gives a different result on the whole image. On the whole image, sharpen hardly
  brightens stars, and denoise keeps more detail. The likely reason: `CosmicClarity_Native.py`
  stretches each channel of a linear input so that its median becomes 0.25. It uses the input's own
  median and minimum, then undoes the stretch, so a region and the whole image reach the network
  with different stretches. Judge Cosmic Clarity on the whole image, or on a larger region, before
  applying it.
* **Prism** returned a flat image on the GPU for the whole 26-megapixel image (values 0.03745–0.03748).
  AstroLab rejected it ("best correlation 0.00"). A 4096 px region on the GPU (61 s) and the whole
  image on the CPU (228 s) worked. The tool's description in the lab now says so.

The whole-image metrics themselves, which are based on the brightest stars, are not comparable with
the region metrics. For example, BlurXTerminator keeps only 61% of the flux of those bright stars,
against 101% in the region.

## Run queue, cache and cancel

The lab's default candidates ran on region 1 through `Lab` and `RunQueue`:

* Deconvolution has 6 candidates: 3 on the CPU lane and 3 on the GPU lane.
* Noise has 8 candidates: 4 on each lane.

The wall time from **Run all ticked** to the last result is compared with the sum of the individual
run times:

| Lane limits | Deconvolution: wall (sum of runs) | Noise: wall (sum of runs) |
|---|---|---|
| GPU 1, CPU 1 | 22.0 s (23.6 s) | 38.6 s (41.8 s) |
| **GPU 1, CPU 2** (default) | 20.6 s (22.4 s) | 35.2 s (38.7 s) |
| GPU 2, CPU 4 | 16.8 s (28.2 s) | 28.0 s (49.1 s) |

* The GPU lane sets the pace. With one GPU job at a time, the wall time is close to the sum of the
  GPU tools' times, and the CPU tools finish alongside them.
* Two GPU jobs at once saved 4–7 s, but made each job about 25% slower, because both compete for the
  same GPU and memory. The run times shown in the lab would then no longer be comparable. The default
  therefore stays at one GPU job.
* **Cache.** Switching to another region and back restored all 6 deconvolution results (75 MB) and
  all 8 noise results (101 MB) in 0.1 ms or less. A 1024 px RGB result takes 12.6 MB, so the 1.5 GB
  cache holds about 120 region results. A whole-image result takes 310 MB.
* **Cancel.** A running job stopped within 0.1 s, and no `siril-cli`, `rc-astro` or Python process
  was left behind:
  * GraXpert denoise: 0.07 s;
  * Cosmic Clarity denoise: 0.07 s;
  * Siril DA3D: 0.09 s.

  NoiseXTerminator on a whole-image preview took 6.1 s to stop, because it was cancelled while the
  10 s input analysis was running. The job now checks for a cancel after the analysis and does not
  start the tool. The analysis itself still runs to the end. This change has unit tests but was not
  re-timed on the Mac.

## Changes made after these measurements

| Finding | Change |
|---|---|
| BlurXTerminator *correct only* failed: the CLI rejects the sharpening options together with `--correct-only` | Only `--correct-only` is passed; the parameter's tip says the other settings are ignored |
| **Use selected on the full image** gave AstroLab RL, Siril's Gaussian PSF and GraXpert's PSF size the wrong FWHM: 4.25 px after a downscaled preview (0.85 × 5) and 3.45 px after a whole-image preview, against 1.86 px measured on a region | Whole-image runs and apply now use the FWHM of a full-resolution region: the preview's region, or the default centre region |
| Downscaled previews make every denoiser look ineffective | The noise lab now warns on downscaled previews, as the deconvolution lab already did for scale-dependent tools |
| Cancelling during the whole-image analysis still started the tool | The job checks for a cancel after the analysis |
| Cosmic Clarity sharpen in region 2 was rejected by the orientation check (as is 0.87, flips 0.00) | The check accepts the best orientation from a correlation of 0.6 when it beats every other orientation by 0.4; blank or unrelated output still fails |
| Prism returned a blank image on the GPU for the whole image | Invalid GPU output is rejected and retried on the CPU, with a warning; selecting *cpu* avoids the GPU attempt |

The relaxed orientation check applies to every step, including the Background step. Siril's RBF
result with 1000σ of added skyglow (0.57) is still rejected. Nox at stiffness 1.0 with 160σ (0.90,
just under the old threshold) was not re-run with the new rule (see
[M45_comparison.md](M45_comparison.md#limits-of-this-comparison)).

## Recommendations

* Compare on a full-resolution **region** of about 1024 px: all default candidates of a lab run in
  20–35 s on the test Mac. Move the region to the corners too; the tools react differently where
  stars are wider.
* Before **Use selected on the full image**, check Cosmic Clarity on a larger region, because its
  result depends on the area it sees. For Prism on very large images, set the device to *cpu*.
* Deconvolution: BlurXTerminator if licensed. Otherwise use Siril split Bregman, or Siril RL with
  total-variation regularisation, and inspect the stars for rings or over-sharpening.
* Noise: NoiseXTerminator if licensed. Otherwise use Siril denoise with cosmetic correction off. For
  a gentle result that keeps everything, use GraXpert or Silentium.
* On a 16 GB Apple Silicon machine, keep one GPU job at a time.

## Limits

* **One image, one machine.** The numbers are for M45 on an M1 Pro. CUDA on Windows and Linux was
  not measured.
* **Detail metric.** On M45, *detail gain* and *detail kept* mostly measure star halos:
  * Region 1 has 5,267 peaks above 12σ; 4,463 of them lie in connected bright areas of more than
    2,000 px, where the star mask removes only an 8 px disc around each star.
  * Excluding 20 px around every peak leaves only 1.4–1.7% of the signal mask.
  * On that remaining nebula, the 1–3 px detail is at 0.3–0.5 times the noise, too faint to measure.
  The low detail gain of BlurXTerminator therefore means tighter halos, not lost nebula texture. The
  metric still separates tools that alter structure (Prism, Cosmic Clarity).
* **Numbers only.** The ratings are based on the metrics; the outputs were not judged visually.
* **Untested options.** GraXpert's stellar deconvolution model, Prism's deep model and Cosmic
  Clarity's paid AI5 models were not installed. RC-Astro ran on a trial licence.
* **Timing.** Times include tool start-up. The first run of a script that installs its requirements
  (Cosmic Clarity: 17 s once) or downloads models is slower.
* **Input.** The stack was used as it is. In the workflow, the labs receive the cropped,
  background-extracted and colour-calibrated image, so numbers measured there can differ.
