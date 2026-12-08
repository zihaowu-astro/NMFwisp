# NMFwisp

The morphology of JWST wisp artifacts can vary between observations, making single-template subtraction methods prone to residual artifacts. NMFwisp uses a multi-component template approach that captures these morphological variations effectively, resulting in cleaner wisp subtraction and reduced residuals compared to the standard STScI method.

NMFwisp is developed as part of the data reduction pipeline for the JWST Advanced Deep Extragalactic Survey (JADES), one of the largest and deepest JWST programs.

This package is easy to install and use. For installation instructions, usage examples, and detailed documentation, please visit: https://zihaowu-astro.github.io/NMFwisp/

## Installation

Install from PyPI:

```bash
pip install nmfwisp
```

Development install from source:

```bash
git clone https://github.com/zihaowu-astro/NMFwisp.git
cd NMFwisp
pip install -e .
```

## Wisp Figures

Example wisp subtraction:

![Example NMFwisp subtraction](docs/example.png)

Multi-component NMF wisp features:

![Multi-component NMF wisp features](docs/wisp_components.png)

Wisp morphology in all contaminated NIRCam detectors:

![Wisp morphology across affected NIRCam detectors](docs/all_wisps.jpg)

## Reference

If you use NMFwisp, please cite the paper:

```bibtex
@ARTICLE{2026AJ....172..105W,
       author = {{Wu}, Zihao and {Johnson}, Benjamin D. and {Eisenstein}, Daniel J. and {Cargile}, Phillip and {Hainline}, Kevin and {Hausen}, Ryan and {Rinaldi}, Pierluigi and {Robertson}, Brant E. and {Tacchella}, Sandro and {Williams}, Christina C. and et al.},
        title = "{JWST Advanced Deep Extragalactic Survey (JADES) Data Release 5: Wisp Subtraction with the Nonnegative Matrix Factorization Algorithm}",
      journal = {\aj},
     keywords = {Astronomy image processing, James Webb Space Telescope, Instrumentation and Methods for Astrophysics, Astrophysics of Galaxies},
         year = 2026,
        month = aug,
       volume = {172},
       number = {2},
          eid = {105},
        pages = {105},
          doi = {10.3847/1538-3881/ae8254},
archivePrefix = {arXiv},
       eprint = {2601.15958},
 primaryClass = {astro-ph.IM},
       adsurl = {https://scixplorer.org/abs/2026AJ....172..105W},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```
