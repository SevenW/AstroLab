# M45 background extraction comparison

All ten background-extraction presets were run on the macOS test machine with `M45_LRGB.fit`
(3 × 4161 × 6206, linear LRGB) at a **nebula sensitivity of 0.7**. The first eight ran with AstroLab commit
`ba3f3eb`; the two degree-3 polynomial presets were added afterwards and run separately on the same image
and settings (the masks came out identical). Siril was version 1.4.6 and GraXpert used its 1.0.1
background-extraction model. See [candidates.md](candidates.md) for how each candidate works.

At 0.7 the masks mark about 38% of the valid area as possible nebula, 40% as sky and 10% as stars.
The input is already flat (0.61 sigma residual sky gradient), so differences between methods are small.

## Results

| Rating | Method | Gradient on sky (sigma) | Est. signal loss | Observations |
|---|---|---|---|---|
| 4.5/5 | AstroLab reference RBF (masked) | 0.61 → 0.14 | about −5% | Best balance: flat sky and no faint nebula removed. It fits only the sky mask, so the 0.7 setting helps it directly. Weak red-channel warning. |
| 4.5/5 | AstroLab reference poly3 (masked) | 0.15 | about −5% | Flattens almost as well as the reference RBF and kept the nebula; same weak red-channel warning. |
| 4/5 | AstroLab reference poly2 (masked) | 0.22 | about −5% | Same behaviour, less flattening. |
| 3.5/5 | Siril sample poly3 | 0.30 | about −2% | Clean (no flags) and slightly flatter than poly2, but still leaves twice the residual of the masked fits. |
| 3.5/5 | Siril sample poly2 | 0.34 | about −2% | Safest and cleanest (no flags), but leaves the most residual gradient. |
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

## Limits of this comparison

* The injection test reported about 0.6–0.7% loss for every method, so it does not separate them on this image.
* Signal-loss figures are estimates with a range, not exact values; negative values mean the model is smoother
  than the sky-trend reference inside the nebula.
* Visual impressions come from downscaled previews with a shared stretch. The background-model renderings were
  flat grey at the display range used, so they were not used.
* Results are for one image and one sensitivity setting; the signal-loss estimate depends on the nebula mask.
