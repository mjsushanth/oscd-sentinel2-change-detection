"""
io_stac.py — reading real satellite rasters, and measuring things before downloading them.

Why this module exists
----------------------
Two jobs that notebooks kept needing:

1. **Measure before you fetch.** `measure_remote_size` issues an HTTP HEAD (following
   redirects) so a dataset's real size is known before any bytes are committed to disk.
   Guessing a download size is how a 10 GB budget disappears.

2. **Open a raster and report what is actually in it.** `describe_raster` returns the
   metadata that determines whether arithmetic between two rasters is even valid: shape,
   dtype, CRS, resolution, nodata. `read_oscd_native_bands` applies that to the OSCD
   directory layout, where the bands genuinely have three different sizes on disk.

Design note: nothing here silently "fixes" data. A raster with no CRS is reported as having
no CRS, not quietly assigned one. The notebooks are where interpretation happens; this module
only reports observed facts.

Inputs : filesystem paths to GeoTIFFs, or HTTP(S) URLs.
Outputs: plain dicts and numpy arrays. No global state, no caching.

Usage
-----
    from remsense.io_stac import describe_raster, measure_remote_size

    info = describe_raster("data/oscd/.../B04.tif")
    n_bytes = measure_remote_size("https://example.org/archive.zip")

Author: autonomous research run
Date: 2026-07-28
"""

# Group 1: standard library
import logging
import os
from pathlib import Path
from typing import Any

# Group 2: third-party
import numpy as np
import rasterio
import requests

LOGGER = logging.getLogger(__name__)

# Sentinel-2 band names in the order torchgeo uses for OSCD. Note B8A sorts after B08 and
# before B09 numerically, which plain lexicographic sorting of filenames gets wrong -- that
# is exactly why this explicit ordering exists rather than a call to sorted().
SENTINEL2_BAND_ORDER: tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
)

# Ground sample distance per Sentinel-2 band, in metres, as inferred FROM THE OSCD FILES
# THEMSELVES by comparing on-disk raster sizes (ratios came out 1:2:6). This is an observed
# grouping, not a quotation from ESA documentation -- the authoritative per-band wavelengths
# and resolutions must be checked against ESA docs before being stated as fact.
OSCD_OBSERVED_GSD_GROUPS: dict[int, tuple[str, ...]] = {
    10: ("B02", "B03", "B04", "B08"),
    20: ("B05", "B06", "B07", "B8A", "B11", "B12"),
    60: ("B01", "B09", "B10"),
}

# Sentinel-2 MSI band specifications.
#
# SOURCE (VERIFIED, fetched 2026-07-28, HTTP 200): ESA Copernicus SentiWiki, Sentinel-2
# mission page, https://sentiwiki.copernicus.eu/web/s2-mission (Tables 3 and 4).
#
# These are quoted from that page, not recalled. Central wavelengths differ slightly between
# the two satellites (Sentinel-2A and Sentinel-2B) because their instruments are separately
# calibrated, so both are recorded. Bandwidths given as a range on the source page are recorded
# as (A, B) pairs likewise.
#
# Cross-check performed in notebook 01: the `resolution_m` column below matches, band for band,
# the three distinct raster sizes measured on disk in the OSCD archive (785x799 / 393x399 /
# 131x133, ratios 1:2:6). Two independent sources agreeing is why this table is labelled
# VERIFIED rather than merely cited.
SENTINEL2_BANDS: dict[str, dict[str, float | int | str]] = {
    "B01": {"wavelength_nm_a": 442.7, "wavelength_nm_b": 442.2, "bandwidth_nm_a": 20,
            "bandwidth_nm_b": 20, "resolution_m": 60, "common_name": "coastal aerosol"},
    "B02": {"wavelength_nm_a": 492.7, "wavelength_nm_b": 492.3, "bandwidth_nm_a": 65,
            "bandwidth_nm_b": 64, "resolution_m": 10, "common_name": "blue"},
    "B03": {"wavelength_nm_a": 559.8, "wavelength_nm_b": 558.9, "bandwidth_nm_a": 35,
            "bandwidth_nm_b": 35, "resolution_m": 10, "common_name": "green"},
    "B04": {"wavelength_nm_a": 664.6, "wavelength_nm_b": 664.9, "bandwidth_nm_a": 30,
            "bandwidth_nm_b": 31, "resolution_m": 10, "common_name": "red"},
    "B05": {"wavelength_nm_a": 704.1, "wavelength_nm_b": 703.8, "bandwidth_nm_a": 14,
            "bandwidth_nm_b": 15, "resolution_m": 20, "common_name": "red edge 1"},
    "B06": {"wavelength_nm_a": 740.5, "wavelength_nm_b": 739.1, "bandwidth_nm_a": 14,
            "bandwidth_nm_b": 14, "resolution_m": 20, "common_name": "red edge 2"},
    "B07": {"wavelength_nm_a": 782.8, "wavelength_nm_b": 779.7, "bandwidth_nm_a": 20,
            "bandwidth_nm_b": 20, "resolution_m": 20, "common_name": "red edge 3"},
    "B08": {"wavelength_nm_a": 832.8, "wavelength_nm_b": 832.9, "bandwidth_nm_a": 118,
            "bandwidth_nm_b": 115, "resolution_m": 10, "common_name": "NIR (wide)"},
    "B8A": {"wavelength_nm_a": 864.7, "wavelength_nm_b": 864.0, "bandwidth_nm_a": 20,
            "bandwidth_nm_b": 20, "resolution_m": 20, "common_name": "NIR (narrow)"},
    "B09": {"wavelength_nm_a": 945.1, "wavelength_nm_b": 943.2, "bandwidth_nm_a": 20,
            "bandwidth_nm_b": 20, "resolution_m": 60, "common_name": "water vapour"},
    "B10": {"wavelength_nm_a": 1373.5, "wavelength_nm_b": 1376.9, "bandwidth_nm_a": 30,
            "bandwidth_nm_b": 30, "resolution_m": 60, "common_name": "cirrus (SWIR)"},
    "B11": {"wavelength_nm_a": 1613.7, "wavelength_nm_b": 1610.4, "bandwidth_nm_a": 88,
            "bandwidth_nm_b": 93, "resolution_m": 20, "common_name": "SWIR 1"},
    "B12": {"wavelength_nm_a": 2202.4, "wavelength_nm_b": 2185.7, "bandwidth_nm_a": 179,
            "bandwidth_nm_b": 181, "resolution_m": 20, "common_name": "SWIR 2"},
}

# Sentinel-2 L1C digital-number to reflectance conversion.
#
# SOURCE (VERIFIED, fetched 2026-07-28): ESA Copernicus SentiWiki products page,
# https://sentiwiki.copernicus.eu/web/s2-products, which states the formula
#     L1C_TOA_i = (L1C_DN_i + RADIO_ADD_OFFSET_i) / QUANTIFICATION_VALUE
# with DN in [1, 2**15 - 1], DN = 0 reserved as NO_DATA, and both the per-band offset and the
# quantification value recorded in the product metadata under
# General_Info/Product_Image_Characteristics.
#
# RADIO_ADD_OFFSET was introduced with Processing Baseline 04.00 on 2022-01-25 to allow negative
# reflectances over dark surfaces to be encoded without truncation. OSCD's imagery is Copernicus
# data from 2015-2018 (VERIFIED from the dataset's own README and from the Sentinel-2 product ids
# embedded in its filenames), i.e. predating that baseline, so the offset term is taken as 0 for
# this dataset. That is an inference from verified dates, not a value read out of OSCD metadata --
# OSCD ships no product XML. Labelled accordingly wherever it is used.
SENTINEL2_L1C_QUANTIFICATION_VALUE: int = 10_000
SENTINEL2_L1C_DN_MIN: int = 1
SENTINEL2_L1C_DN_MAX: int = 2**15 - 1
SENTINEL2_L1C_NODATA_DN: int = 0


def dn_to_reflectance(
    digital_numbers: np.ndarray, quantification_value: int = SENTINEL2_L1C_QUANTIFICATION_VALUE,
    radio_add_offset: float = 0.0,
) -> np.ndarray:
    """Convert Sentinel-2 L1C digital numbers to top-of-atmosphere reflectance.

    Applies `(DN + offset) / quantification_value` per the ESA formula. Casts to float32 first,
    because the inputs are `uint16` and any arithmetic on them risks wrapping around.

    Does NOT mask DN == 0. ESA reserves 0 as NO_DATA, but OSCD's rasters declare no nodata value,
    so whether a given 0 is truly missing data or a resampling artefact is a judgement the caller
    must make with its own context. Silently masking here would hide that.
    """
    values = digital_numbers.astype(np.float32)
    return (values + np.float32(radio_add_offset)) / np.float32(quantification_value)


def measure_remote_size(url: str, timeout: float = 45.0) -> int | None:
    """Return the `Content-Length` of a URL in bytes, or None if the server withholds it.

    Follows redirects, because dataset mirrors (HuggingFace in particular) redirect to a CDN
    and only the final response carries the true length. Returns None rather than raising or
    guessing when the header is absent -- an unknown size should stay visibly unknown.
    """
    try:
        response = requests.head(url, allow_redirects=True, timeout=timeout)
    except requests.RequestException as exc:
        LOGGER.warning("HEAD %s failed: %s", url, exc)
        return None

    raw_length = response.headers.get("Content-Length")
    if raw_length is None:
        LOGGER.warning("HEAD %s returned no Content-Length (status %s)", url, response.status_code)
        return None
    return int(raw_length)


def describe_raster(path: str | Path) -> dict[str, Any]:
    """Open one raster and report the metadata that governs whether it can be used.

    Every field returned is read from the file. `crs` and `nodata` are reported as None when
    genuinely absent, which is a meaningful finding rather than a defect to paper over: the
    OSCD `_rect` files really do lack a CRS.
    """
    path = Path(path)
    with rasterio.open(path) as src:
        return {
            "path": str(path),
            "name": path.stem,
            "driver": src.driver,
            "count": src.count,
            "width": src.width,
            "height": src.height,
            "dtype": src.dtypes[0],
            "crs": str(src.crs) if src.crs else None,
            "has_crs": src.crs is not None,
            "resolution": tuple(src.res),
            "nodata": src.nodata,
            "bounds": tuple(src.bounds),
            "size_bytes": path.stat().st_size,
        }


def read_band(path: str | Path, band_index: int = 1) -> np.ndarray:
    """Read a single band as a 2-D array, exactly as stored.

    No dtype conversion and no scaling. OSCD bands are `uint16`, and the caller decides when
    to cast -- because casting to float32 is required before arithmetic (uint16 subtraction
    wraps around) but is wasteful if all you want is a shape.
    """
    with rasterio.open(path) as src:
        return src.read(band_index)


def read_oscd_native_bands(
    city_dir: str | Path, date_index: int, rectified: bool = False
) -> dict[str, dict[str, Any]]:
    """Describe every band of one OSCD city at one date, keyed by band name.

    Args:
        city_dir: path to an OSCD city folder, e.g. `.../Images/abudhabi`.
        date_index: 1 for the earlier acquisition, 2 for the later one.
        rectified: if True read the `imgs_N_rect` folder (all bands resampled to 10 m,
            but stripped of CRS); if False read `imgs_N` (native resolutions, CRS intact).

    Returns:
        A dict mapping band name -> the `describe_raster` output for that band. Bands are
        inserted in `SENTINEL2_BAND_ORDER`, so iteration order is the physical band order
        rather than filesystem order.

    Raises:
        FileNotFoundError: if the expected image subfolder does not exist.
    """
    city_dir = Path(city_dir)
    suffix = "_rect" if rectified else ""
    image_dir = city_dir / f"imgs_{date_index}{suffix}"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"no such OSCD image folder: {image_dir}")

    # Filenames differ between the native and rectified folders: the rectified files are
    # plain "B04.tif", while the native ones carry the full Sentinel-2 product id as a
    # prefix. Matching on the band token as a suffix handles both.
    by_band: dict[str, dict[str, Any]] = {}
    tif_paths = sorted(image_dir.glob("*.tif"))
    for band in SENTINEL2_BAND_ORDER:
        matches = [p for p in tif_paths if p.stem.endswith(band)]
        if not matches:
            LOGGER.warning("band %s not found in %s", band, image_dir)
            continue
        if len(matches) > 1:
            LOGGER.warning("band %s matched %d files in %s; using the first",
                           band, len(matches), image_dir)
        by_band[band] = describe_raster(matches[0])

    return by_band


def read_oscd_dates(city_dir: str | Path) -> dict[str, str]:
    """Parse a city's `dates.txt` into {'date_1': 'YYYYMMDD', 'date_2': 'YYYYMMDD'}.

    The acquisition dates are what make a pair *bitemporal* and what determine how much
    seasonal difference to expect, so they are worth reading rather than ignoring.
    """
    dates_path = Path(city_dir) / "dates.txt"
    parsed: dict[str, str] = {}
    for line in dates_path.read_text(encoding="utf-8").strip().splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        parsed[key.strip()] = value.strip()
    return parsed


def directory_size_bytes(path: str | Path) -> int:
    """Sum the size of every file beneath `path`. Returns 0 for a missing path."""
    path = Path(path)
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def human_bytes(n_bytes: int | float) -> str:
    """Format a byte count for a report. Uses decimal MB/GB, matching what `du -h` shows."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(n_bytes) >= scale:
            return f"{n_bytes / scale:.1f} {unit}"
    return f"{int(n_bytes)} B"


if __name__ == "__main__":
    # Standalone smoke check against a small subset, not the whole corpus.
    logging.basicConfig(level=logging.INFO)
    project_root = Path(__file__).resolve().parents[2]
    images_root = (
        project_root / "data" / "oscd"
        / "Onera Satellite Change Detection dataset - Images"
    )
    if not images_root.is_dir():
        LOGGER.error("OSCD not found at %s -- run scripts/acquire_datasets.py first", images_root)
        raise SystemExit(1)

    city = images_root / "abudhabi"
    print(f"dates: {read_oscd_dates(city)}")
    for rectified in (False, True):
        bands = read_oscd_native_bands(city, date_index=1, rectified=rectified)
        sizes = {name: (info["width"], info["height"]) for name, info in bands.items()}
        distinct = sorted(set(sizes.values()))
        label = "rectified" if rectified else "native"
        print(f"{label:>9}: {len(bands)} bands, {len(distinct)} distinct size(s) {distinct}, "
              f"has_crs={ {info['has_crs'] for info in bands.values()} }")
    print(f"OSCD on disk: {human_bytes(directory_size_bytes(project_root / 'data' / 'oscd'))}")
