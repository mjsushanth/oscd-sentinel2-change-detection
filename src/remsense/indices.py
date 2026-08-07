"""
indices.py — spectral indices computed from scratch in numpy.

Why this module exists
----------------------
A spectral index compresses several bands into one number per pixel that isolates one
physical property: how much vegetation is here, is this water, is this a built surface.
Every index in this module is a **normalized difference**,

    ND(a, b) = (a - b) / (a + b)

which has two properties worth understanding before reading any formula below:

1. It is bounded in [-1, 1] whenever `a` and `b` are non-negative, so results from
   different scenes are directly comparable.
2. It largely **cancels overall brightness**. Multiply both bands by the same factor and
   the result is unchanged. That is exactly what is needed across two acquisition dates
   with different sun angles, which is the whole problem in change detection.

Three correctness requirements drive the implementation, all of them learned the hard way
in `notebooks/00_environment_smoke.ipynb`:

- **Cast to float32 before arithmetic.** Inputs are `uint16`; `uint16` subtraction wraps
  around, so `1200 - 1600` silently becomes 65136 instead of -400.
- **Never divide by zero silently.** When `a + b == 0` the index is genuinely undefined,
  not zero. Zero is a legitimate index value (it means "the two bands are equal"), so
  returning 0 for an undefined pixel would be indistinguishable from a real measurement.
  This module returns **NaN**, which propagates visibly and is excluded by `np.nanmean`.
- **Honour a validity mask.** Invalid pixels must become NaN rather than contribute to
  statistics. See `notebooks/01_imagery_foundations.ipynb`: in OSCD, 82.8% of DN==0 pixels
  sit within 2 px of an image border.

Provenance of the formulas
--------------------------
VERIFIED (fetched 2026-07-28):
    NDVI  (B08-B04)/(B08+B04)  -- indexdatabase.de rsindex_id=58 and Sentinel Hub
                                  custom-scripts id_58.js, both HTTP 200. Attributed by
                                  indexdatabase.de to Rouse et al., 1973.
    NBR   (B08-B12)/(B08+B12)  -- Sentinel Hub custom-scripts id_53.js, HTTP 200.

UNVERIFIED ATTRIBUTION (formulas are the standard, widely used definitions, but the
originating papers were NOT fetched in this repository, so the author/year attributions
below must be treated as unchecked):
    NDWI  (B03-B08)/(B03+B08)                              -- commonly McFeeters, 1996
    MNDWI (B03-B11)/(B03+B11)                              -- commonly Xu, 2006
    NDBI  (B11-B08)/(B11+B08)                              -- commonly Zha et al., 2003
    BSI   ((B11+B04)-(B08+B02))/((B11+B04)+(B08+B02))       -- commonly Rikimaru et al., 2002

**BSI in particular varies between publications.** The variant implemented here is stated
explicitly in `INDEX_SPECS` so that a reader can see precisely what was computed rather
than trusting the acronym. Do not compare a BSI number from this module against a
published BSI number without first checking that the formulas match.

Because the attributions are partly unchecked, `notebooks/02_spectral_indices.ipynb`
validates every index **empirically** instead of on authority: it checks that each one
actually separates the surface type it claims to, using the unsupervised spectral clusters
measured in notebook 01. A citation asserts that someone published a formula; the
empirical check demonstrates the formula works on this data.

Resolution caveat
-----------------
Sentinel-2 bands are not all at the same ground sample distance (10 m: B02 B03 B04 B08;
20 m: B05 B06 B07 B8A B11 B12; 60 m: B01 B09 B10 -- VERIFIED against ESA documentation and
against on-disk raster sizes in notebook 01). So NDBI, MNDWI, NBR and BSI all mix 10 m and
20 m bands and **cannot be computed at all** until one band is resampled onto the other's
grid. This module does no resampling: it requires arrays that already share a shape, and
raises if they do not. Whoever resamples owns the consequence, which is that an index built
from upsampled 20 m data has 10 m pixel dimensions while carrying 20 m information.

Inputs : 2-D numpy arrays of one band each, any numeric dtype, same shape.
Outputs: float32 arrays in [-1, 1], with NaN wherever the index is undefined or masked.

Usage
-----
    from remsense.indices import ndvi, compute_all_indices

    vegetation = ndvi(nir=b08, red=b04)
    everything = compute_all_indices(band_cube, band_order)

Author: autonomous research run
Date: 2026-07-28
"""

# Group 1: standard library
import logging
from typing import Callable

# Group 2: third-party
import numpy as np

LOGGER = logging.getLogger(__name__)

# Per-index metadata, so a notebook can iterate rather than hard-coding six special cases.
# `expected_high` / `expected_low` record which surface types the index is SUPPOSED to
# separate. Notebook 02 tests those expectations against measured cluster spectra, which is
# what turns this table from documentation into a falsifiable claim.
INDEX_SPECS: dict[str, dict[str, object]] = {
    "NDVI": {
        "full_name": "Normalized Difference Vegetation Index",
        "formula": "(B08 - B04) / (B08 + B04)",
        "bands": ("B08", "B04"),
        "detects": "living vegetation",
        "why": (
            "Chlorophyll absorbs red light for photosynthesis, so red reflectance is low. "
            "Leaf internal structure scatters near-infrared strongly, so NIR is high. A big "
            "NIR-minus-red gap therefore means dense healthy foliage."
        ),
        "expected_high": ("dense vegetation", "sparse vegetation"),
        "expected_low": ("water", "built-up / bare"),
        "provenance": "VERIFIED (indexdatabase.de id=58, Sentinel Hub id_58.js)",
    },
    "NDWI": {
        "full_name": "Normalized Difference Water Index",
        "formula": "(B03 - B08) / (B03 + B08)",
        "bands": ("B03", "B08"),
        "detects": "open water",
        "why": (
            "Water absorbs near-infrared almost completely, so NIR over water is near zero, "
            "while green still reflects a little. Green-minus-NIR is therefore positive over "
            "water and negative over almost everything else."
        ),
        "expected_high": ("water",),
        "expected_low": ("dense vegetation", "sparse vegetation", "built-up / bare"),
        "provenance": "UNVERIFIED attribution (commonly McFeeters, 1996); formula is standard",
    },
    "MNDWI": {
        "full_name": "Modified Normalized Difference Water Index",
        "formula": "(B03 - B11) / (B03 + B11)",
        "bands": ("B03", "B11"),
        "detects": "open water, with built-up surfaces suppressed",
        "why": (
            "NDWI can misread concrete as water, because built surfaces are also dark in NIR. "
            "Swapping NIR for shortwave-infrared fixes it: dry built surfaces reflect SWIR "
            "strongly, so they go firmly negative while water stays positive."
        ),
        "expected_high": ("water",),
        "expected_low": ("built-up / bare", "dense vegetation"),
        "provenance": "UNVERIFIED attribution (commonly Xu, 2006); formula is standard",
    },
    "NDBI": {
        "full_name": "Normalized Difference Built-up Index",
        "formula": "(B11 - B08) / (B11 + B08)",
        "bands": ("B11", "B08"),
        "detects": "built-up / impervious surfaces",
        "why": (
            "Dry mineral surfaces -- concrete, asphalt, roofing -- reflect shortwave-infrared "
            "more than near-infrared. Vegetation does the exact opposite. So NDBI is roughly "
            "an inverted NDVI and rises over construction."
        ),
        "expected_high": ("built-up / bare",),
        "expected_low": ("dense vegetation", "water"),
        "provenance": "UNVERIFIED attribution (commonly Zha et al., 2003); formula is standard",
        "redundancy_warning": (
            "EXACTLY REDUNDANT with NDWI and MNDWI. Because every two-band normalised difference "
            "is tanh(0.5*ln(h/l)), artanh(NDBI) = artanh(NDWI) - artanh(MNDWI) identically, i.e. "
            "NDBI = (NDWI - MNDWI) / (1 - NDWI*MNDWI). VERIFIED to 2.2e-16 over 159,120 real OSCD "
            "pixels in float64 and 4.5e-15 on random triples (E015). NDBI is fine to use on its "
            "own or as an interpretable layer, but do NOT stack it alongside both NDWI and MNDWI "
            "as an independent feature: the resulting cube has one fewer degree of freedom than it "
            "has channels, and the extra channel contributes noise only. The 5-index cube used by "
            "the cva_indices scorer carries 4 degrees of freedom across 5 channels for this reason."
        ),
    },
    "NBR": {
        "full_name": "Normalized Burn Ratio",
        "formula": "(B08 - B12) / (B08 + B12)",
        "bands": ("B08", "B12"),
        "detects": "burned area (as a drop between two dates)",
        "why": (
            "Fire destroys foliage, which lowers NIR, and dries the surface, which raises the "
            "longer shortwave-infrared band. Both push NBR down, so a large NBR decrease "
            "between two dates indicates burn severity."
        ),
        "expected_high": ("dense vegetation",),
        "expected_low": ("built-up / bare", "water"),
        "provenance": "VERIFIED (Sentinel Hub id_53.js)",
    },
    "BSI": {
        "full_name": "Bare Soil Index",
        "formula": "((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02))",
        "bands": ("B11", "B04", "B08", "B02"),
        "detects": "exposed bare soil",
        "why": (
            "Bare soil is bright in shortwave-infrared and red, and comparatively dim in "
            "near-infrared and blue. Vegetation inverts that pattern. Summing two bands on "
            "each side makes the contrast more robust than any single pair."
        ),
        "expected_high": ("built-up / bare",),
        "expected_low": ("dense vegetation", "water"),
        "provenance": (
            "UNVERIFIED attribution (commonly Rikimaru et al., 2002). NOTE: the BSI formula "
            "varies between publications; this specific variant is what is computed here."
        ),
    },
}


def normalized_difference(
    high_band: np.ndarray,
    low_band: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute `(high - low) / (high + low)` safely.

    This is the single numeric core of every index in this module. Getting it right once is
    the reason the individual index functions are three lines each.

    Args:
        high_band: the band expected to be LARGER for the feature being detected.
        low_band: the band expected to be smaller. Must have the same shape as `high_band`.
        valid_mask: optional boolean array, True where the pixel is usable. Pixels that are
            False become NaN.

    Returns:
        float32 array of the same shape, values in [-1, 1], NaN where the result is
        undefined (denominator zero) or where `valid_mask` is False.

    Raises:
        ValueError: if the two bands have different shapes, or the mask shape does not match.
            This is deliberately fatal rather than broadcast: two bands of different shapes in
            this domain almost always means two different resolutions were mixed by accident,
            and silently broadcasting that would produce a plausible, wrong image.
    """
    if high_band.shape != low_band.shape:
        raise ValueError(
            f"band shapes differ: {high_band.shape} vs {low_band.shape}. "
            "Sentinel-2 bands sit at 10/20/60 m, so this usually means two resolutions were "
            "mixed without resampling. Resample onto a common grid first."
        )
    if valid_mask is not None and valid_mask.shape != high_band.shape:
        raise ValueError(
            f"valid_mask shape {valid_mask.shape} does not match band shape {high_band.shape}"
        )

    # Cast FIRST. uint16 arithmetic wraps around; see the module docstring.
    high = high_band.astype(np.float32)
    low = low_band.astype(np.float32)

    denominator = high + low
    numerator = high - low

    # Undefined where the denominator is zero. Note this is not paranoia: for a normalized
    # difference of two non-negative reflectances, denominator == 0 requires BOTH bands to be
    # 0, which in Sentinel-2 L1C means both are the reserved NO_DATA value.
    undefined = denominator == 0

    # `np.errstate` suppresses the divide warning; the zeros are handled explicitly below,
    # so the warning would be noise rather than information.
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator

    result[undefined] = np.nan
    if valid_mask is not None:
        result[~valid_mask] = np.nan

    return result.astype(np.float32)


def ndvi(nir: np.ndarray, red: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Normalized Difference Vegetation Index: (NIR - red) / (NIR + red). High over foliage."""
    return normalized_difference(nir, red, valid_mask)


def ndwi(green: np.ndarray, nir: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Normalized Difference Water Index: (green - NIR) / (green + NIR). High over water."""
    return normalized_difference(green, nir, valid_mask)


def mndwi(green: np.ndarray, swir1: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Modified NDWI: (green - SWIR1) / (green + SWIR1). Water, with built-up suppressed."""
    return normalized_difference(green, swir1, valid_mask)


def ndbi(swir1: np.ndarray, nir: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Normalized Difference Built-up Index: (SWIR1 - NIR) / (SWIR1 + NIR). High over concrete."""
    return normalized_difference(swir1, nir, valid_mask)


def nbr(nir: np.ndarray, swir2: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Normalized Burn Ratio: (NIR - SWIR2) / (NIR + SWIR2). Drops sharply over burns."""
    return normalized_difference(nir, swir2, valid_mask)


def bsi(
    swir1: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    blue: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Bare Soil Index: ((SWIR1 + red) - (NIR + blue)) / ((SWIR1 + red) + (NIR + blue)).

    Unlike the others this combines four bands, but it is still a normalized difference --
    of two SUMS rather than two single bands. Reusing `normalized_difference` keeps the
    zero-handling and masking identical across all six indices.

    Note the formula varies between publications; see `INDEX_SPECS["BSI"]["provenance"]`.
    """
    for name, array in (("red", red), ("nir", nir), ("blue", blue)):
        if array.shape != swir1.shape:
            raise ValueError(f"{name} shape {array.shape} does not match swir1 {swir1.shape}")

    bright_side = swir1.astype(np.float32) + red.astype(np.float32)
    dark_side = nir.astype(np.float32) + blue.astype(np.float32)
    return normalized_difference(bright_side, dark_side, valid_mask)


def compute_all_indices(
    band_cube: np.ndarray,
    band_order: tuple[str, ...],
    valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute all six indices from a stacked band cube.

    Args:
        band_cube: array shaped (n_bands, height, width).
        band_order: band names in the same order as `band_cube`'s first axis, so bands are
            located by NAME rather than by a hard-coded index. Notebook 00 established why
            that matters: positional assumptions about this data are how silent errors start.
        valid_mask: optional (height, width) boolean array, True where usable.

    Returns:
        dict mapping index name -> float32 array of shape (height, width).

    Raises:
        ValueError: if `band_order` length does not match the cube, or a required band is
            missing from `band_order`.
    """
    if band_cube.ndim != 3:
        raise ValueError(f"expected a 3-D (bands, height, width) cube, got shape {band_cube.shape}")
    if len(band_order) != band_cube.shape[0]:
        raise ValueError(
            f"band_order has {len(band_order)} names but the cube has "
            f"{band_cube.shape[0]} bands"
        )

    def band(name: str) -> np.ndarray:
        if name not in band_order:
            raise ValueError(f"band {name} not present in band_order {band_order}")
        return band_cube[band_order.index(name)]

    return {
        "NDVI": ndvi(band("B08"), band("B04"), valid_mask),
        "NDWI": ndwi(band("B03"), band("B08"), valid_mask),
        "MNDWI": mndwi(band("B03"), band("B11"), valid_mask),
        "NDBI": ndbi(band("B11"), band("B08"), valid_mask),
        "NBR": nbr(band("B08"), band("B12"), valid_mask),
        "BSI": bsi(band("B11"), band("B04"), band("B08"), band("B02"), valid_mask),
    }


def index_from_spectrum(index_name: str, spectrum: np.ndarray, band_order: tuple[str, ...]) -> float:
    """Evaluate one index on a single 1-D spectrum (one pixel, or a cluster mean).

    Convenience for validating indices against the cluster centres from notebook 01, where
    the input is one 13-value spectrum rather than an image. Reuses the exact same code path
    by treating the spectrum as a cube of 1x1 images, so there is no second implementation
    to drift out of sync.
    """
    if index_name not in INDEX_SPECS:
        raise ValueError(f"unknown index {index_name!r}; known: {sorted(INDEX_SPECS)}")
    cube = spectrum.reshape(len(band_order), 1, 1)
    return float(compute_all_indices(cube, band_order)[index_name][0, 0])


if __name__ == "__main__":
    # Standalone verification on tiny hand-built arrays where the right answer is knowable
    # by mental arithmetic, plus the edge cases that matter.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 68)
    print("indices.py self-check on hand-computed toy arrays")
    print("=" * 68)

    # A 2x2 toy: one vegetation pixel, one water pixel, one concrete pixel, one nodata.
    # Values chosen so every index is computable by hand.
    toy_nir = np.array([[8000, 200], [2000, 0]], dtype=np.uint16)
    toy_red = np.array([[1000, 400], [2500, 0]], dtype=np.uint16)

    result = ndvi(toy_nir, toy_red)
    print(f"\nNDVI toy input NIR=\n{toy_nir}\nred=\n{toy_red}")
    print(f"NDVI =\n{result}")

    # (8000-1000)/(8000+1000) = 7000/9000 = 0.7778
    expected = (8000 - 1000) / (8000 + 1000)
    assert abs(result[0, 0] - expected) < 1e-6, f"{result[0, 0]} != {expected}"
    # (200-400)/(200+400) = -200/600 = -0.3333  -> negative, as water should be
    assert abs(result[0, 1] - (-200 / 600)) < 1e-6
    # 0/0 must be NaN, NOT zero
    assert np.isnan(result[1, 1]), "0/0 must yield NaN, not a legitimate-looking 0.0"
    print("\n  vegetation pixel NDVI  = %.4f (hand-computed %.4f) OK" % (result[0, 0], expected))
    print("  water pixel NDVI       = %.4f (negative, as expected) OK" % result[0, 1])
    print("  nodata pixel NDVI      = NaN (not 0.0) OK")

    # The uint16 wraparound trap: red > NIR must give a NEGATIVE index, not a huge positive.
    dark_nir = np.array([[1200]], dtype=np.uint16)
    bright_red = np.array([[1600]], dtype=np.uint16)
    wrap_check = ndvi(dark_nir, bright_red)
    assert wrap_check[0, 0] < 0, "uint16 wraparound not prevented"
    print("  red > NIR gives %.4f  (negative, so no uint16 wraparound) OK" % wrap_check[0, 0])

    # Brightness invariance: scaling both bands must not change a normalized difference.
    scaled = ndvi(toy_nir.astype(np.float32) * 3.7, toy_red.astype(np.float32) * 3.7)
    finite = ~np.isnan(result)
    assert np.allclose(result[finite], scaled[finite], atol=1e-6), "index is not scale-invariant"
    print("  scaling both bands by 3.7x leaves the index unchanged OK")

    # Range bound: every normalized difference of non-negative inputs lies in [-1, 1].
    rng = np.random.default_rng(0)
    random_cube = rng.integers(0, 12000, size=(13, 40, 40)).astype(np.uint16)
    band_names = (
        "B01", "B02", "B03", "B04", "B05", "B06", "B07",
        "B08", "B8A", "B09", "B10", "B11", "B12",
    )
    everything = compute_all_indices(random_cube, band_names)
    print()
    for name, array in everything.items():
        finite_values = array[np.isfinite(array)]
        assert finite_values.min() >= -1.0 - 1e-6, f"{name} below -1"
        assert finite_values.max() <= 1.0 + 1e-6, f"{name} above +1"
        print(f"  {name:<6} range {finite_values.min():+.4f} .. {finite_values.max():+.4f}  "
              f"in [-1, 1] OK")

    # Shape mismatch must raise rather than broadcast.
    try:
        normalized_difference(np.zeros((4, 4)), np.zeros((2, 2)))
    except ValueError as exc:
        print(f"\n  mismatched shapes correctly raised ValueError OK")
    else:
        raise AssertionError("mismatched shapes should have raised")

    # Mask must propagate as NaN.
    mask = np.array([[True, False], [True, True]])
    masked = ndvi(toy_nir, toy_red, valid_mask=mask)
    assert np.isnan(masked[0, 1]), "masked pixel should be NaN"
    print("  valid_mask=False produces NaN OK")

    print("\n" + "=" * 68)
    print("all self-checks passed")
    print("=" * 68)
