"""
test_indices.py — pytest coverage for `remsense.indices`.

What these tests are actually for
---------------------------------
The numeric core of this project is one function, `normalized_difference`. Every index is a
thin wrapper on it, so these tests concentrate on the properties that must hold rather than
on re-checking six near-identical wrappers:

- the arithmetic matches hand computation;
- `uint16` inputs do not wrap around;
- `0/0` yields NaN and never a legitimate-looking 0.0;
- results stay bounded in [-1, 1];
- brightness scaling leaves the result unchanged;
- mismatched shapes raise instead of broadcasting.

A passing suite proves *preservation*, not correctness of the science. It cannot tell whether
NDVI is the right index for a task — only that this implementation still does what it did.
The scientific validation lives in `notebooks/02_spectral_indices.ipynb`, which tests the
indices against measured spectra.

Run with:
    .venv/bin/python -m pytest tests/ -v

Author: autonomous research run
Date: 2026-07-28
"""

# Group 1: standard library
import math

# Group 2: third-party
import numpy as np
import pytest

# Group 3: internal
from remsense.indices import (
    INDEX_SPECS,
    bsi,
    compute_all_indices,
    index_from_spectrum,
    mndwi,
    nbr,
    ndbi,
    ndvi,
    ndwi,
    normalized_difference,
)
from remsense.io_stac import SENTINEL2_BAND_ORDER


# --------------------------------------------------------------------------------------
# normalized_difference: the numeric core
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "high, low, expected",
    [
        (4000, 500, 3500 / 4500),
        (500, 4000, -3500 / 4500),
        (2000, 2000, 0.0),
        (1000, 3000, -2000 / 4000),
        (1, 0, 1.0),
        (0, 1, -1.0),
    ],
)
def test_normalized_difference_matches_hand_arithmetic(high: int, low: int, expected: float) -> None:
    """Each case is small enough to verify by mental arithmetic."""
    result = normalized_difference(
        np.array([[high]], dtype=np.float32), np.array([[low]], dtype=np.float32)
    )
    assert result[0, 0] == pytest.approx(expected, abs=1e-6)


def test_zero_over_zero_is_nan_not_zero() -> None:
    """0/0 must be NaN.

    This is the single most important test in the file. A real 0.0 means "the two bands are
    equal" and is a valid measurement, so returning 0.0 for an undefined pixel would make
    invalid data indistinguishable from valid data.
    """
    result = normalized_difference(np.zeros((2, 2)), np.zeros((2, 2)))
    assert np.isnan(result).all()
    assert not (result == 0).any(), "undefined pixels must not masquerade as legitimate zeros"


def test_real_zero_is_distinguishable_from_undefined() -> None:
    """A genuine 0.0 and an undefined NaN must not be conflated."""
    high = np.array([[2000, 0]], dtype=np.uint16)
    low = np.array([[2000, 0]], dtype=np.uint16)
    result = normalized_difference(high, low)

    assert result[0, 0] == 0.0
    assert not np.isnan(result[0, 0]), "equal bands are a real measurement of zero"
    assert np.isnan(result[0, 1]), "both bands zero is undefined"


def test_uint16_does_not_wrap_around() -> None:
    """`uint16` subtraction wraps; the implementation must cast to float first.

    Without the cast, 1200 - 1600 becomes 65136 and the index comes out strongly positive
    instead of negative. That failure raises nothing, which is what makes it dangerous.
    """
    nir = np.array([[1200]], dtype=np.uint16)
    red = np.array([[1600]], dtype=np.uint16)
    result = ndvi(nir, red)

    assert result[0, 0] < 0, "red > NIR must give a negative index"
    assert result[0, 0] == pytest.approx((1200 - 1600) / (1200 + 1600), abs=1e-6)


def test_result_is_float32() -> None:
    """Downstream code and saved artifacts assume float32."""
    result = normalized_difference(
        np.array([[100]], dtype=np.uint16), np.array([[50]], dtype=np.uint16)
    )
    assert result.dtype == np.float32


@pytest.mark.parametrize("scale", [0.001, 0.5, 2.0, 137.0, 10_000.0])
def test_brightness_invariance(scale: float) -> None:
    """Scaling both bands by the same factor must not change the index.

    This is the property that makes indices usable across two acquisition dates with
    different illumination, so it is worth pinning down explicitly.
    """
    high = np.array([[3000.0, 900.0]], dtype=np.float32)
    low = np.array([[1000.0, 1500.0]], dtype=np.float32)

    base = normalized_difference(high, low)
    scaled = normalized_difference(high * scale, low * scale)

    np.testing.assert_allclose(base, scaled, atol=1e-5)


def test_bounded_in_minus_one_to_one_over_random_sweep() -> None:
    """Over a wide random sweep of non-negative inputs, results stay within [-1, 1]."""
    rng = np.random.default_rng(12345)
    high = rng.integers(0, 30_000, size=50_000).astype(np.float32)
    low = rng.integers(0, 30_000, size=50_000).astype(np.float32)

    result = normalized_difference(high, low)
    finite = result[np.isfinite(result)]

    assert finite.min() >= -1.0 - 1e-6
    assert finite.max() <= 1.0 + 1e-6


def test_mismatched_shapes_raise_rather_than_broadcast() -> None:
    """Two different shapes almost always means two resolutions were mixed by accident.

    numpy would happily broadcast (4,1) against (1,4) into (4,4) and produce a plausible,
    entirely wrong image. Raising is the correct behaviour.
    """
    with pytest.raises(ValueError, match="band shapes differ"):
        normalized_difference(np.zeros((4, 4)), np.zeros((2, 2)))

    with pytest.raises(ValueError, match="band shapes differ"):
        normalized_difference(np.zeros((4, 1)), np.zeros((1, 4)))


def test_valid_mask_produces_nan() -> None:
    """Masked-out pixels must become NaN, not retain a computed value."""
    high = np.array([[4000, 4000]], dtype=np.uint16)
    low = np.array([[1000, 1000]], dtype=np.uint16)
    mask = np.array([[True, False]])

    result = normalized_difference(high, low, valid_mask=mask)

    assert np.isfinite(result[0, 0])
    assert np.isnan(result[0, 1])


def test_valid_mask_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="valid_mask shape"):
        normalized_difference(np.zeros((2, 2)), np.zeros((2, 2)), valid_mask=np.ones((3, 3), bool))


# --------------------------------------------------------------------------------------
# The individual indices: correct band ordering and sign conventions
# --------------------------------------------------------------------------------------

# Representative DN values per surface, shaped like the cluster centres measured in
# notebooks 01 and 02.  Order: B02 blue, B03 green, B04 red, B08 NIR, B11 SWIR1, B12 SWIR2.
SURFACES: dict[str, dict[str, int]] = {
    "vegetation": {"B02": 600, "B03": 900, "B04": 650, "B08": 2800, "B11": 1500, "B12": 700},
    "water": {"B02": 700, "B03": 1000, "B04": 750, "B08": 650, "B11": 400, "B12": 300},
    "built_up": {"B02": 1400, "B03": 1500, "B04": 1550, "B08": 2150, "B11": 2400, "B12": 2100},
}


def _band(surface: str, name: str) -> np.ndarray:
    return np.array([[SURFACES[surface][name]]], dtype=np.uint16)


def _index_on(surface: str, index_name: str) -> float:
    calls = {
        "NDVI": lambda s: ndvi(_band(s, "B08"), _band(s, "B04")),
        "NDWI": lambda s: ndwi(_band(s, "B03"), _band(s, "B08")),
        "MNDWI": lambda s: mndwi(_band(s, "B03"), _band(s, "B11")),
        "NDBI": lambda s: ndbi(_band(s, "B11"), _band(s, "B08")),
        "NBR": lambda s: nbr(_band(s, "B08"), _band(s, "B12")),
        "BSI": lambda s: bsi(_band(s, "B11"), _band(s, "B04"), _band(s, "B08"), _band(s, "B02")),
    }
    return float(calls[index_name](surface)[0, 0])


def test_ndvi_is_highest_over_vegetation() -> None:
    scores = {s: _index_on(s, "NDVI") for s in SURFACES}
    assert max(scores, key=scores.get) == "vegetation"
    assert scores["vegetation"] > 0
    assert scores["water"] < scores["vegetation"]


def test_ndwi_and_mndwi_are_highest_over_water() -> None:
    for index_name in ("NDWI", "MNDWI"):
        scores = {s: _index_on(s, index_name) for s in SURFACES}
        assert max(scores, key=scores.get) == "water", f"{index_name} failed"
        assert scores["water"] > 0, f"{index_name} should be positive over water"


def test_mndwi_separates_water_from_builtup_better_than_ndwi() -> None:
    """MNDWI's entire reason for existing.

    Notebook 02 measures this on real cluster spectra (1.60x on hongkong). Here it is pinned
    as a unit test on the representative values, so a future edit that swapped MNDWI's bands
    would be caught.
    """
    ndwi_separation = _index_on("water", "NDWI") - _index_on("built_up", "NDWI")
    mndwi_separation = _index_on("water", "MNDWI") - _index_on("built_up", "MNDWI")
    assert mndwi_separation > ndwi_separation


def test_ndbi_is_positive_over_builtup_and_negative_over_vegetation() -> None:
    """NDBI inverts NDVI's logic: SWIR over NIR rather than NIR over red."""
    assert _index_on("built_up", "NDBI") > 0
    assert _index_on("vegetation", "NDBI") < 0


def test_ndvi_and_ndbi_disagree_by_construction() -> None:
    """Vegetation cannot be high in both. If it were, one of them has its bands swapped."""
    assert _index_on("vegetation", "NDVI") > 0 > _index_on("vegetation", "NDBI")


def test_bsi_is_highest_over_builtup_of_these_three_surfaces() -> None:
    scores = {s: _index_on(s, "BSI") for s in SURFACES}
    assert max(scores, key=scores.get) == "built_up"


def test_bsi_requires_matching_shapes() -> None:
    ok = np.ones((3, 3), dtype=np.uint16)
    bad = np.ones((2, 2), dtype=np.uint16)
    with pytest.raises(ValueError, match="does not match swir1"):
        bsi(ok, bad, ok, ok)


# --------------------------------------------------------------------------------------
# compute_all_indices and index_from_spectrum
# --------------------------------------------------------------------------------------

def _random_cube(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(1, 15_000, size=(13, 12, 10)).astype(np.uint16)


def test_compute_all_indices_returns_every_documented_index() -> None:
    result = compute_all_indices(_random_cube(), SENTINEL2_BAND_ORDER)
    assert set(result) == set(INDEX_SPECS), "compute_all_indices must cover INDEX_SPECS exactly"


def test_compute_all_indices_shapes_and_ranges() -> None:
    cube = _random_cube()
    result = compute_all_indices(cube, SENTINEL2_BAND_ORDER)
    for name, array in result.items():
        assert array.shape == cube.shape[1:], f"{name} wrong shape"
        assert array.dtype == np.float32, f"{name} wrong dtype"
        finite = array[np.isfinite(array)]
        assert finite.min() >= -1.0 - 1e-6, f"{name} below -1"
        assert finite.max() <= 1.0 + 1e-6, f"{name} above +1"


def test_compute_all_indices_rejects_wrong_band_order_length() -> None:
    with pytest.raises(ValueError, match="band_order has"):
        compute_all_indices(_random_cube(), SENTINEL2_BAND_ORDER[:5])


def test_compute_all_indices_rejects_missing_band() -> None:
    """Bands are located by name, so a band_order lacking B08 must fail loudly."""
    order = tuple("X" if b == "B08" else b for b in SENTINEL2_BAND_ORDER)
    with pytest.raises(ValueError, match="band B08 not present"):
        compute_all_indices(_random_cube(), order)


def test_compute_all_indices_rejects_non_3d_input() -> None:
    with pytest.raises(ValueError, match="expected a 3-D"):
        compute_all_indices(np.zeros((13, 5)), SENTINEL2_BAND_ORDER)


def test_compute_all_indices_locates_bands_by_name_not_position() -> None:
    """Reordering the cube AND its band_order together must give identical results.

    This is the regression test for the class of bug found in notebook 00, where positional
    assumptions about this data silently pointed at the wrong thing.
    """
    cube = _random_cube()
    baseline = compute_all_indices(cube, SENTINEL2_BAND_ORDER)

    permutation = np.random.default_rng(7).permutation(13)
    shuffled_cube = cube[permutation]
    shuffled_order = tuple(SENTINEL2_BAND_ORDER[i] for i in permutation)
    shuffled_result = compute_all_indices(shuffled_cube, shuffled_order)

    for name in baseline:
        np.testing.assert_allclose(baseline[name], shuffled_result[name], atol=1e-6)


def test_valid_mask_propagates_through_compute_all_indices() -> None:
    cube = _random_cube()
    mask = np.ones(cube.shape[1:], dtype=bool)
    mask[0, 0] = False

    for name, array in compute_all_indices(cube, SENTINEL2_BAND_ORDER, valid_mask=mask).items():
        assert np.isnan(array[0, 0]), f"{name} did not honour the mask"
        assert np.isfinite(array[1, 1]), f"{name} masked an unmasked pixel"


def test_index_from_spectrum_agrees_with_image_path() -> None:
    """The 1-D convenience path must not drift from the image path.

    They share an implementation by construction; this test is what keeps that true.
    """
    cube = _random_cube()
    spectrum = cube[:, 3, 4]
    image_results = compute_all_indices(cube, SENTINEL2_BAND_ORDER)

    for name in INDEX_SPECS:
        from_spectrum = index_from_spectrum(name, spectrum, SENTINEL2_BAND_ORDER)
        from_image = float(image_results[name][3, 4])
        assert from_spectrum == pytest.approx(from_image, abs=1e-6), name


def test_index_from_spectrum_rejects_unknown_index() -> None:
    with pytest.raises(ValueError, match="unknown index"):
        index_from_spectrum("NDXYZ", np.ones(13), SENTINEL2_BAND_ORDER)


# --------------------------------------------------------------------------------------
# Metadata consistency
# --------------------------------------------------------------------------------------

def test_index_specs_reference_only_real_sentinel2_bands() -> None:
    for name, spec in INDEX_SPECS.items():
        for band in spec["bands"]:
            assert band in SENTINEL2_BAND_ORDER, f"{name} references unknown band {band}"


def test_index_specs_declare_provenance_honestly() -> None:
    """Every index must say whether its provenance was verified.

    Four of the six have unverified attributions. That is acceptable; silently omitting the
    distinction is not.
    """
    for name, spec in INDEX_SPECS.items():
        provenance = str(spec["provenance"])
        assert "VERIFIED" in provenance or "UNVERIFIED" in provenance, (
            f"{name} provenance must be explicitly labelled"
        )


def test_expected_high_and_low_do_not_overlap() -> None:
    """An index cannot claim the same surface is both high and low."""
    for name, spec in INDEX_SPECS.items():
        overlap = set(spec["expected_high"]) & set(spec["expected_low"])
        assert not overlap, f"{name} has contradictory expectations: {overlap}"


# --------------------------------------------------------------------------------------
# A deliberately failing case, to prove the suite discriminates
# --------------------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason=(
    "DELIBERATE: encodes the WRONG behaviour (0/0 returning 0.0 instead of NaN). "
    "pytest reports this as xfail. If it ever XPASSes, the implementation has regressed to "
    "the dangerous behaviour and strict=True turns that into a suite failure. This test "
    "exists to prove the suite can tell right from wrong, rather than passing vacuously."
))
def test_deliberately_wrong_zero_over_zero_returns_zero() -> None:
    """This asserts the buggy behaviour on purpose, and must therefore fail."""
    result = normalized_difference(np.zeros((2, 2)), np.zeros((2, 2)))
    assert (result == 0).all(), "0/0 correctly returns NaN, so this deliberate assertion fails"


@pytest.mark.xfail(strict=True, reason=(
    "DELIBERATE: encodes the WRONG claim that uint16 arithmetic wraps around in this "
    "implementation. It does not, because the code casts to float32 first. Proves the "
    "wraparound guard is genuinely load-bearing."
))
def test_deliberately_wrong_uint16_wraps() -> None:
    nir = np.array([[1200]], dtype=np.uint16)
    red = np.array([[1600]], dtype=np.uint16)
    assert ndvi(nir, red)[0, 0] > 0, "the cast to float32 prevents wraparound, so this fails"
