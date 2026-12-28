# Background extraction candidates

Overview of every candidate AstroLab can run in the background-extraction step. Candidates are
listed in the left panel; check the ones to run automatically when an image opens. All candidates
receive the same immutable input, and the same masks are used to score each result.

## Candidate list

| Candidate | Runs as | How it works | Uses the sky mask | Needs |
|---|---|---|---|---|
| Siril sample-based (RBF) | `siril-cli`, `subsky -rbf` | Boxes on a grid (20 per row) rejected when too bright (tolerance 1.0), interpolated by Siril's RBF with smoothing 0.5 | No | Siril 1.2 or newer |
| Siril sample-based (poly 2) | `siril-cli`, `subsky 2` | Same sample grid, fitted with a degree-2 polynomial | No | Siril 1.2 or newer |
| Siril sample-based (poly 3) | `siril-cli`, `subsky 3` | Same sample grid, fitted with a degree-3 polynomial | No | Siril 1.2 or newer |
| Siril automatic | `siril-cli`, `subsky -auto` | Siril's sample-free iterative fit with structure protection | No | Siril 1.5.0 or newer |
| Siril automatic (Python) | In process | Python adaptation of the Siril 1.5 automatic method in `astrolab/siril_bge.py`. Crop black stacking borders first. Not yet compared against a real Siril 1.5 build | No | Nothing external |
| GraXpert AI | In process (ONNX, CPU) | Runs the installed GraXpert background-extraction model directly, following the Siril GraXpert interface | No | A GraXpert BGE model |
| GraXpert RBF | GraXpert CLI | AstroLab places sample points on the sky mask and passes them to GraXpert's RBF | Yes | The GraXpert executable and a model |
| VeraLux Nox (auto-calculate) | `siril-cli`, `pyscript` with AstroLab's launcher and siril-scripts `VeraLux_Nox.py` | Asymmetric smoothness-penalised membrane fitted to the lower envelope of the sky on a coarse grid; stars removed with `findstar` and areas with multi-scale structure down-weighted; stiffness and signal rejection auto-calculated from the image (manual: stiffness 1–4, rejection 0–100%). Adds a pedestal and clips to [0, 1]. Crop black stacking borders first | No | Siril 1.4 or newer and `VeraLux_Nox.py` (Siril: Scripts > Get scripts) |
| AstroLab reference (RBF, masked) | In process | Median patches on a 16-point grid, kept only where at least 60% of the cell is sky, interpolated by a thin-plate-spline RBF (smoothing 0.01) | Yes | Nothing external |
| AstroLab reference (poly 2) | In process | The same masked samples, fitted by least squares with a degree-2 polynomial | Yes | Nothing external |
| AstroLab reference (poly 3) | In process | The same masked samples, fitted with a degree-3 polynomial | Yes | Nothing external |

Presets for tools that are not installed stay in the list and fail visibly if checked. By default the
recommended candidates are checked when the tools exist: Siril RBF, Siril automatic (the Python version
when Siril is older than 1.5 or missing), GraXpert AI, the reference RBF and VeraLux Nox. The headless
`bge` command runs the same set (`--tools siril,graxpert,reference,nox`) and skips Nox when it is not
installed.

Imported results (PixInsight, APP, ...) are also candidates, but they are specific to their image and are
not saved between runs.

## AstroLab reference RBF versus Siril sample-based RBF

The reference RBF runs in Python inside AstroLab; the Siril RBF runs through `siril-cli`.

| | AstroLab reference RBF (masked) | Siril sample-based RBF |
|---|---|---|
| Sample placement | A 16-point grid across the long side. A cell is kept only if at least 60% of it is sky mask, so samples avoid stars and nebula at the current sensitivity | A 20-per-row grid of 25 px boxes. Boxes that are too bright (tolerance 1.0) are rejected. Siril does not know where the nebula is, so samples can land on faint nebulosity |
| Sample values | Median of a 15 × 15 patch, per channel | Siril's own sample statistics |
| Interpolation | SciPy thin-plate-spline RBF, small smoothing (0.01) | Siril's RBF, smoothing 0.5 |
| Effect of nebula sensitivity | Directly changes which cells are used | None |

The practical difference is that the reference RBF is told where the nebula is, while Siril infers it only
from brightness. This is not a clean comparison: the mask, grid, patch size and smoothing all differ, and the
two have not been run with matched settings or with Siril given a mask. Siril's internal behaviour is taken from
its documentation and the earlier port, not re-checked against its source.

## Polynomial degree

Degree is the order of the fitted surface. Degree 1 is a tilted plane, degree 2 adds smooth curvature (a bowl or
vignetting-like shape), degree 3 adds an S-shaped bend. Higher degrees flatten more but can begin to follow
faint nebulosity. Degree 2 was the original preset, chosen as a low-order starting point rather than tuned;
degree 3 was added so the trade-off can be compared. Other degrees can be set with the Parameters dialog
(Siril accepts degrees 1–4).

## Results on M45

See [M45_comparison.md](M45_comparison.md) for ratings and measurements of these candidates on the
`M45_LRGB.fit` test image at nebula sensitivity 0.7.
