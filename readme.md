# NMFwisp

[![PyPI](https://img.shields.io/pypi/v/nmfwisp.svg)](https://pypi.org/project/nmfwisp/)
[![AJ](https://img.shields.io/badge/AJ-172%2C%20105-blue.svg)](https://doi.org/10.3847/1538-3881/ae8254)
[![arXiv](https://img.shields.io/badge/arXiv-2601.15958-b31b1b.svg)](https://arxiv.org/abs/2601.15958)
[![Docs](https://img.shields.io/badge/docs-online-brightgreen.svg)](https://zihaowu-astro.github.io/NMFwisp/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/zihaowu-astro/NMFwisp/blob/main/LICENSE)

**Subtract wisp artifacts from JWST/NIRCam images with multi-component NMF templates.**

![Example data, wisp-subtracted data, and fitted wisp model](https://raw.githubusercontent.com/zihaowu-astro/NMFwisp/main/docs/example.png)

Wisps are scattered-light artifacts in NIRCam short-wavelength images. Their morphology varies between observations, so subtraction with a single template can leave residuals. NMFwisp fits each exposure with a multi-component template basis built with non-negative matrix factorization (NMF), which captures this variation and gives cleaner subtraction than the standard STScI single-template method.

NMFwisp is the wisp-subtraction step of the JADES Data Release 5 reduction pipeline. The bundled templates are learned from deep JADES data and are included in the package.

## Installation

```bash
pip install nmfwisp
```

Requires Python ≥ 3.10, NumPy, Astropy, and SciPy.

## Quickstart

Apply NMFwisp in Stage 2 of the JWST calibration, before 1/f correction. Most users only need `fit_wisp`.

Download the example data (one NIRCam exposure and its source mask):

```bash
curl -L -O https://github.com/zihaowu-astro/NMFwisp/releases/download/v1.0/example-data.tar.gz
tar -xzf example-data.tar.gz
```

Fit and subtract the wisp:

```python
from astropy.io import fits
from nmfwisp import fit_wisp

filename = "./data/jw01286001001_07201_00003_nrcb4_rate.fits"
maskfile = "./data/jw01286001001_07201_00003_nrcb4_cal_bkgsub_tweak_smask-full.fits"

data = fits.open(filename)["SCI"].data
err = fits.open(filename)["ERR"].data
mask = fits.open(maskfile)[0].data.astype(bool)  # True = source or bad pixel

wisp, wisp_e = fit_wisp(
    data,
    err,
    mask,
    detector_name="nrcb4",
    filter_name="F150W",
    correct_1f=False,
)
corrected = data - wisp
```

`fit_wisp` returns the wisp model and its uncertainty. Set `correct_1f=True` to fit the wisp and 1/f noise together (recommended; see [Advanced Usage](https://zihaowu-astro.github.io/NMFwisp/#advanced)).

The source mask can be built from the long-wavelength images taken at the same time, with the script in [Source Masks](https://zihaowu-astro.github.io/NMFwisp/source-mask.html). Detectors and filters with bundled templates are listed in [Templates](https://zihaowu-astro.github.io/NMFwisp/#templates); wisp-free detectors (nrca1, nrca2, nrcb1, nrcb2) and F070W return a zero model.

## How it works

Each wisp is modeled as a non-negative combination of several template components, fitted per exposure:

![Multi-component NMF wisp features](https://raw.githubusercontent.com/zihaowu-astro/NMFwisp/main/docs/wisp_components.png)

Wisp morphology in all affected NIRCam detectors (F150W):

![Wisp morphology across affected NIRCam detectors](https://raw.githubusercontent.com/zihaowu-astro/NMFwisp/main/docs/all_wisps.jpg)

Full documentation: https://zihaowu-astro.github.io/NMFwisp/

## Citation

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

Questions and bug reports are welcome on the [issue tracker](https://github.com/zihaowu-astro/NMFwisp/issues).
