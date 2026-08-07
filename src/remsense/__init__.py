"""
remsense — reusable machinery for the RemSense GeoInt Research record.

Why this package exists
-----------------------
The notebooks in `notebooks/` are narrative: they explain, plot, and argue. Any logic
that a notebook would otherwise paste twice lives here instead and is imported. That
keeps the notebooks readable and makes the numeric core testable under pytest.

Modules
-------
indices    : spectral index math (NDVI, NDBI, NDWI, MNDWI, NBR, BSI) over numpy arrays.
changedet  : classical bitemporal change-detection operators and thresholding.
metrics    : confusion matrix and the detection metrics derived from it.
io_stac    : reading real satellite imagery from STAC / COG endpoints and local files.

Import contract
---------------
Absolute imports only, from the package root:

    from remsense.indices import ndvi

This resolves in notebooks, scripts, and pytest alike because the project is installed
editable into `.venv` (`uv pip install -e .`). There is no `sys.path` manipulation
anywhere in this repository, by design.

Author: autonomous research run
Date: 2026-07-28
"""

__all__ = ["indices", "changedet", "metrics", "io_stac"]

__version__ = "0.1.0"
