# Third-party code and references

AstroLab is `GPL-3.0-or-later`. Every reuse is recorded here.

| Source | License | Use in AstroLab |
|---|---|---|
| StretchLab (https://github.com/SevenW/StretchLab) | GPL-3.0-or-later | `astrolab/display.py` and `astrolab/ui/views.py` follow the pyramid/viewport and synchronized-tile approach of `stretchlab/image.py` and `stretchlab/ui/views.py`; `astrolab/siril_bridge.py` is adapted from `stretchlab/siril_bridge.py`. |
| Siril (https://siril.org) | GPL-3.0-or-later | Run as an external program (`siril-cli`); documentation of `subsky` used for the adapter. No Siril code is copied. |
| GraXpert (https://github.com/Steffenhir/GraXpert) | GPL-3 source; check the model's separate licence | The classical methods use the external program. AI background extraction uses an installed GraXpert model; models are never bundled. |
| Siril GraXpert AI Model Interface (Adrian Knagg-Baugh, 2025) | GPL-3.0-or-later | `astrolab/adapters/graxpert.py` adapts its ONNX background-extraction preprocessing, postprocessing and correction. The script identifies GraXpert models as CC-BY-NC-SA-4.0; check the licence of the installed model. |
| RC-Astro tools | Commercial | Optional, user-licensed, run as external programs in later milestones. Nothing bundled. |

Algorithms are implemented from published descriptions (thin-plate-spline RBF, polynomial surface fits, sigma clipping, robust statistics).
