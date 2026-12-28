# Third-party code and references

AstroLab is `GPL-3.0-or-later`. Every reuse is recorded here.

| Source | License | Use in AstroLab |
|---|---|---|
| StretchLab (https://github.com/SevenW/StretchLab) | GPL-3.0-or-later | `astrolab/display.py` and `astrolab/ui/views.py` follow the pyramid/viewport and synchronized-tile approach of `stretchlab/image.py` and `stretchlab/ui/views.py`; `astrolab/siril_bridge.py` is adapted from `stretchlab/siril_bridge.py`. |
| Siril (https://siril.org) | GPL-3.0-or-later | `astrolab/siril_bge.py` adapts `src/algos/background_extraction.c` and `.h` from [revision 45cfd57f777eb9b1f3b63fec681d35a8c3a3f83e](https://gitlab.com/free-astro/siril/-/blob/45cfd57f777eb9b1f3b63fec681d35a8c3a3f83e/src/algos/background_extraction.c) to Python; copyright 2005-2011 Francois Meyer and 2012-2026 team free-astro. The external adapter also runs `siril-cli`. |
| SetiAstro AutoDBE (Franklin Marek) | GPL-3.0-or-later | The optional sample-position optimization in Siril's background extraction is based on AutoDBE; adapted through Siril in `astrolab/siril_bge.py`. |
| GraXpert (https://github.com/Steffenhir/GraXpert) | GPL-3 source; check the model's separate licence | The classical methods use the external program. AI background extraction uses an installed GraXpert model; models are never bundled. |
| Siril GraXpert AI Model Interface (Adrian Knagg-Baugh, 2025) | GPL-3.0-or-later | `astrolab/adapters/graxpert.py` adapts its ONNX background-extraction preprocessing, postprocessing and correction. The script identifies GraXpert models as CC-BY-NC-SA-4.0; check the licence of the installed model. |
| RC-Astro tools | Commercial | Optional, user-licensed, run as external programs in later milestones. Nothing bundled. |

Algorithms are implemented from published descriptions (thin-plate-spline RBF, polynomial surface fits, sigma clipping, robust statistics).
