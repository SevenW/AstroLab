# M45 background extraction comparison

The ten original background-extraction presets were run on the macOS test machine with `M45_LRGB.fit`
(3 × 4161 × 6206, linear LRGB) at a **nebula sensitivity of 0.7**. The first eight ran with AstroLab commit
`ba3f3eb`; the two degree-3 polynomial presets were added afterwards and run separately on the same image
and settings (the masks came out identical), as was VeraLux Nox (`VeraLux_Nox.py` 1.1.0, two settings).
Siril was version 1.4.6 and GraXpert used its 1.0.1 background-extraction model. See
[candidates.md](candidates.md) for how each candidate works.

At 0.7 the masks mark about 38% of the valid area as possible nebula, 40% as sky and 10% as stars.
The input is already flat (0.61 sigma residual sky gradient), so differences between methods are small.

## Results

| Rating | Method | Gradient on sky (sigma) | Est. signal loss | Observations |
|---|---|---|---|---|
| 4.5/5 | AstroLab reference RBF (masked) | 0.61 → 0.14 | about −5% | Best balance: flat sky and no faint nebula removed. It fits only the sky mask, so the 0.7 setting helps it directly. Weak red-channel warning. |
| 4.5/5 | AstroLab reference poly3 (masked) | 0.15 | about −5% | Flattens almost as well as the reference RBF and kept the nebula; same weak red-channel warning. |
| 4/5 | VeraLux Nox (auto-calculate) | 0.19 | about 2% | Flat, no flags, and the small loss is even across R, G and B (2/2/2%). Auto-calculate chose stiffness 1.12 and rejection 44.6%. But it removes little of a strong added skyglow (see below). |
| 4/5 | AstroLab reference poly2 (masked) | 0.22 | about −5% | Same behaviour, less flattening. |
| 3.5/5 | Siril sample poly3 | 0.30 | about −2% | Clean (no flags) and slightly flatter than poly2, but still leaves twice the residual of the masked fits. |
| 3.5/5 | Siril sample poly2 | 0.34 | about −2% | Safest and cleanest (no flags), but leaves the most residual gradient. |
| 3/5 | VeraLux Nox (stiffness 2.0, rejection 50%) | 0.42 | about 0% | The window's starting values: no loss, but leaves more gradient than any other method. |
| 3.5/5 | GraXpert RBF | 0.17 | about −4% | Good numbers, but GraXpert reported an ill-conditioned fit, so the model may be inaccurate. |
| 3/5 | Siril sample RBF | 0.25 | about 10% (5–17%) | The model starts to follow the nebula and is flagged. |
| 2.5/5 | GraXpert AI | 0.13 | about 18% | Flattest result, but it removes more nebula in G/B (about 20%) than in R (12%), so colour shifts. |
| 2.5/5 | Siril automatic (Python adaptation) | 0.14 | about 21% | Flat, but it takes the most nebula and unevenly: R 29%, G 19%, B 14%. It visibly dims the faint dust around the cluster. This is the unvalidated Python port, not real Siril. |
| – | Siril automatic (external) | – | – | Not run: needs Siril 1.5.0 or newer, found 1.4.6. |

Ratings reflect the goal of flattening the sky while keeping faint nebulosity.

## Conclusions

* Methods that fit only the sky (reference RBF and polynomial, GraXpert RBF) kept the weak nebulosity.
* The sample-free methods (GraXpert AI, Siril automatic) flatten most but take 18–21% of the faint signal.
* For M45, a low-order polynomial or a masked fit suits best. Raising the masked polynomial from degree 2 to 3
  cut the residual gradient from 0.22 to 0.15 sigma without extra signal loss; the Siril polynomial improved
  less (0.34 to 0.30); the reason was not investigated.
* The reference methods and GraXpert RBF use the sky mask, so the sensitivity setting affects them directly.
  GraXpert AI and Siril do not use it, except through the metrics.
* VeraLux Nox flattens M45's own small gradient with little, colour-neutral loss, but it is meant for residual
  gradients: it does not remove a strong skyglow (see below).

## VeraLux Nox and added skyglow

The gradient test adds a known smooth skyglow (peak to peak in noise sigmas), re-runs the candidate and
measures what is left on the sky. At the default 40 sigma:

| Candidate | Skyglow left (sigma) | Removed R / G / B |
|---|---|---|
| GraXpert AI | 0.16 | 97 / 98 / 96% |
| AstroLab reference RBF (masked) | 0.24 | 96% |
| Siril sample RBF | 1.06 | 81 / 82 / 81% |
| VeraLux Nox (auto-calculate) | 4.83 | −2 / 29 / 32% |
| VeraLux Nox (stiffness 2.0, rejection 50%) | 5.55 | 0 / 2 / 9% |

Nox's share depends on the strength of the skyglow, and mostly on its automatic signal mask (the *PSF
auto-masking* option, which also down-weights areas with multi-scale structure):

| Nox setting | 10 sigma | 40 sigma | 160 sigma |
|---|---|---|---|
| auto-calculate | 0.67 left, 44–68% removed | 4.83, −2–32% | 28.7, −44 to −8% (worse than the input) |
| stiffness 2.0, rejection 50% | 1.11, 18–31% | 5.55, 0–9% | 24.7, −11 to −5% |
| stiffness 1.0, rejection 0% | 0.55, 57–71% | 4.48, 6–38% | not scored (output rejected, see below) |
| auto-calculate, PSF auto-masking off | 0.20, 85–88% | 1.41, 71–82% | 19.6, 12–18% |

Most likely a strong skyglow raises the local variance at the large scales of that mask, so Nox treats it as
signal and protects it; even without the mask, the share removed falls at 160 sigma. With the auto-masking
off, Nox removes a 40 sigma skyglow nearly as well as Siril's RBF. AstroLab runs the script's own engine with
the window's settings, so this is the script's behaviour, not the launcher's.

Run times on the full 26-megapixel image, including Siril's start-up: Nox 9.5 s (auto-calculate) and 7.8 s
(manual), Siril sample RBF 1.9 s, reference RBF 1.5 s. Nox's injection test lost 0.63%, like the other
methods.

## Limits of this comparison

* The injection test reported about 0.6–0.7% loss for every method, so it does not separate them on this image.
* AstroLab rejects an output that does not correlate with the input (it checks for flips this way): the best
  orientation needs a correlation of 0.9, or 0.5 when it beats every other orientation by 0.4. A very strong
  removed gradient can trip this check for any tool: Siril's RBF output with 1000 sigma of added skyglow
  (correlation 0.57, rejected before the threshold was lowered) and Nox at stiffness 1.0 with 160 sigma
  (0.90, measured before the 0.6 rule was added) were rejected.
* Signal-loss figures are estimates with a range, not exact values; negative values mean the model is smoother
  than the sky-trend reference inside the nebula.
* Visual impressions come from downscaled previews with a shared stretch. The background-model renderings were
  flat grey at the display range used, so they were not used.
* Results are for one image and one sensitivity setting; the signal-loss estimate depends on the nebula mask.
