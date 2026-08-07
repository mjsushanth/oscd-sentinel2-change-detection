"""
test_changedet.py — pytest coverage for `remsense.changedet`.

What these tests protect
------------------------
- `estimate_radiometric_offset` recovers a known synthetic shift, using no labels.
- Offset correction actually suppresses a scene-wide nuisance while preserving real change.
- `band_ratio` converts a MULTIPLICATIVE nuisance into a constant rather than a
  brightness-proportional one. (An earlier draft of the module claimed the nuisance "cancels";
  it does not, and one of these tests pins the correct behaviour so the claim cannot drift back.)
- Otsu agrees with an independent implementation, and its documented failure mode under class
  imbalance is reproduced rather than described.
- Thresholding treats NaN conservatively and rejects a NaN cutoff.
- Every scorer in the `SCORERS` registry runs and returns the right shape and dtype.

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
from remsense.changedet import (
    SCORERS,
    absolute_difference,
    adjusted_count,
    adjusted_count_variance,
    apply_threshold,
    band_ratio,
    change_vector_magnitude,
    compute_score,
    estimate_radiometric_offset,
    median_sweep,
    otsu_threshold,
    percentile_threshold,
)

BACKGROUND = 2000.0
OBJECT = 3200.0
NUISANCE = 450.0
SIZE = 48


def _synthetic_pair(nuisance: float = NUISANCE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A 3-band pair: uniform background plus a scene-wide shift, and one real object at T2."""
    date1 = np.full((3, SIZE, SIZE), BACKGROUND, dtype=np.float32)
    date2 = np.full((3, SIZE, SIZE), BACKGROUND + nuisance, dtype=np.float32)
    date2[:, 10:20, 10:20] = OBJECT + nuisance
    truth = np.zeros((SIZE, SIZE), dtype=bool)
    truth[10:20, 10:20] = True
    return date1, date2, truth


# --------------------------------------------------------------------------------------
# Radiometric offset estimation
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("nuisance", [-800.0, -150.0, 0.0, 300.0, 900.0])
def test_offset_estimator_recovers_known_shift(nuisance: float) -> None:
    """The whole basis of the label-free correction: it must recover a shift it never saw labelled."""
    date1, date2, _ = _synthetic_pair(nuisance)
    estimated = estimate_radiometric_offset(date1, date2)
    assert estimated.shape == (3,)
    np.testing.assert_allclose(estimated, nuisance, atol=1.0)


def test_offset_estimator_uses_no_labels() -> None:
    """Sanity check on the API: the signature takes only the two images.

    Notebook 03 verified empirically that the all-pixel median matches an unchanged-pixels-only
    median to within 23 DN on OSCD, because change is only 3.22% of pixels. This test pins the
    weaker but structural property: there is nowhere for a label to enter.
    """
    import inspect

    parameters = set(inspect.signature(estimate_radiometric_offset).parameters)
    assert parameters == {"date1", "date2"}


def test_offset_is_per_band_not_scalar() -> None:
    """Illumination effects are wavelength dependent, so each band needs its own offset."""
    date1 = np.stack([
        np.full((8, 8), 1000.0, dtype=np.float32),
        np.full((8, 8), 2000.0, dtype=np.float32),
    ])
    date2 = np.stack([
        np.full((8, 8), 1100.0, dtype=np.float32),   # +100
        np.full((8, 8), 2500.0, dtype=np.float32),   # +500
    ])
    estimated = estimate_radiometric_offset(date1, date2)
    np.testing.assert_allclose(estimated, [100.0, 500.0], atol=1e-3)


# --------------------------------------------------------------------------------------
# Offset correction suppresses nuisance while keeping signal
# --------------------------------------------------------------------------------------

def test_offset_correction_suppresses_background_and_keeps_object() -> None:
    date1, date2, truth = _synthetic_pair()
    raw = change_vector_magnitude(date1, date2, correct_offset=False)
    corrected = change_vector_magnitude(date1, date2, correct_offset=True)

    background = (0, 0)
    object_pixel = (15, 15)

    assert raw[background] > 100, "uncorrected background scores high -- that IS the problem"
    assert corrected[background] < 1.0, "corrected background should collapse to ~0"
    assert corrected[object_pixel] > 1000, "the real object must survive correction"


def test_offset_correction_improves_object_to_background_contrast() -> None:
    date1, date2, _ = _synthetic_pair()
    raw = change_vector_magnitude(date1, date2, correct_offset=False)
    corrected = change_vector_magnitude(date1, date2, correct_offset=True)

    raw_contrast = raw[15, 15] / max(raw[0, 0], 1e-6)
    corrected_contrast = corrected[15, 15] / max(corrected[0, 0], 1e-6)
    assert corrected_contrast > raw_contrast


def test_absolute_difference_also_supports_correction() -> None:
    date1, date2, _ = _synthetic_pair()
    raw = absolute_difference(date1, date2, correct_offset=False)
    corrected = absolute_difference(date1, date2, correct_offset=True)
    assert corrected[0, 0] < raw[0, 0]


# --------------------------------------------------------------------------------------
# band_ratio: the nuisance becomes CONSTANT, not zero
# --------------------------------------------------------------------------------------

def test_log_ratio_turns_multiplicative_nuisance_into_a_constant() -> None:
    """The corrected claim.

    Under a scene-wide scaling by k, differencing's nuisance is proportional to brightness
    while a log-ratio's is the constant log(k). This test pins BOTH halves, because an earlier
    draft of the module wrongly claimed the nuisance "cancels" to zero.
    """
    scale = 1.25
    dark, bright = 800.0, 4000.0

    date1 = np.empty((2, 8, 8), dtype=np.float32)
    date1[:, :, :4] = dark
    date1[:, :, 4:] = bright
    date2 = date1 * scale                      # no real change anywhere

    difference = absolute_difference(date1, date2)
    log_ratio = band_ratio(date1, date2)

    dark_pixel, bright_pixel = (2, 1), (2, 6)

    # Differencing: nuisance scales with brightness (4000/800 = 5x).
    assert difference[bright_pixel] == pytest.approx(5.0 * difference[dark_pixel], rel=1e-4)

    # Log-ratio: nuisance is the SAME in both halves, and equals log(scale).
    assert log_ratio[dark_pixel] == pytest.approx(log_ratio[bright_pixel], abs=1e-5)
    assert log_ratio[dark_pixel] == pytest.approx(math.log(scale), abs=1e-5)

    # And explicitly NOT zero -- the nuisance does not vanish.
    assert log_ratio[dark_pixel] > 0.2


def test_band_ratio_is_symmetric_under_inversion() -> None:
    """Doubling and halving must count as changes of equal size."""
    base = np.full((1, 4, 4), 1000.0, dtype=np.float32)
    doubled = base * 2.0
    halved = base / 2.0
    assert band_ratio(base, doubled)[0, 0] == pytest.approx(band_ratio(base, halved)[0, 0], abs=1e-6)


def test_band_ratio_survives_zero_valued_pixels() -> None:
    """DN == 0 is Sentinel-2's reserved NO_DATA value and does occur in OSCD."""
    date1 = np.array([[[0.0, 1000.0]]], dtype=np.float32)
    date2 = np.array([[[1000.0, 0.0]]], dtype=np.float32)
    result = band_ratio(date1, date2)
    assert np.isfinite(result).all(), "epsilon guard should prevent inf/NaN"


# --------------------------------------------------------------------------------------
# CVA
# --------------------------------------------------------------------------------------

def test_cva_is_euclidean_distance_across_bands() -> None:
    """Verify against Pythagoras on a hand-chosen 3-4-5 case."""
    date1 = np.zeros((2, 1, 1), dtype=np.float32)
    date2 = np.array([[[3.0]], [[4.0]]], dtype=np.float32)
    assert change_vector_magnitude(date1, date2)[0, 0] == pytest.approx(5.0)


def test_cva_uses_more_information_than_single_band() -> None:
    """A change visible only in band 2 must still be detected by CVA."""
    date1 = np.full((3, 4, 4), 1000.0, dtype=np.float32)
    date2 = date1.copy()
    date2[2, 1, 1] = 3000.0                      # change in band 2 only

    cva = change_vector_magnitude(date1, date2)
    band0_only = absolute_difference(date1[0], date2[0])

    assert cva[1, 1] > 1900, "CVA should see the band-2 change"
    assert band0_only[1, 1] == 0.0, "band 0 alone sees nothing"


def test_mismatched_date_shapes_raise() -> None:
    with pytest.raises(ValueError, match="different shapes"):
        change_vector_magnitude(np.zeros((3, 8, 8)), np.zeros((3, 4, 4)))


def test_2d_single_band_input_is_accepted() -> None:
    """A 2-D array should be promoted to a (1, H, W) cube rather than rejected."""
    date1 = np.full((6, 6), 1000.0, dtype=np.float32)
    date2 = np.full((6, 6), 1200.0, dtype=np.float32)
    result = change_vector_magnitude(date1, date2)
    assert result.shape == (6, 6)
    assert result[0, 0] == pytest.approx(200.0)


def test_uint16_input_does_not_wrap() -> None:
    """Inputs arrive as uint16; subtraction must happen in float."""
    date1 = np.full((1, 4, 4), 1600, dtype=np.uint16)
    date2 = np.full((1, 4, 4), 1200, dtype=np.uint16)
    result = absolute_difference(date1, date2)
    assert result[0, 0] == pytest.approx(400.0), "should be |1200-1600| = 400, not a wrapped value"


# --------------------------------------------------------------------------------------
# Otsu
# --------------------------------------------------------------------------------------

def test_otsu_cuts_inside_the_gap_of_a_bimodal_histogram() -> None:
    rng = np.random.default_rng(0)
    values = np.concatenate([
        rng.normal(10.0, 1.5, size=20_000),
        rng.normal(30.0, 1.5, size=20_000),
    ]).astype(np.float32)
    cut = otsu_threshold(values)
    assert 13.0 < cut < 27.0, f"cut should land between the modes, got {cut}"


def test_otsu_agrees_with_scikit_image() -> None:
    """Cross-check against an independent implementation."""
    skimage_filters = pytest.importorskip("skimage.filters")
    rng = np.random.default_rng(0)
    values = np.concatenate([
        rng.normal(10.0, 1.5, size=20_000),
        rng.normal(30.0, 1.5, size=20_000),
    ]).astype(np.float32)
    assert otsu_threshold(values) == pytest.approx(
        float(skimage_filters.threshold_otsu(values)), abs=0.5
    )


def test_otsu_fails_under_heavy_class_imbalance() -> None:
    """Otsu's documented failure mode, reproduced.

    With a 1% minority the histogram is not bimodal, so Otsu's cut is pulled into the dominant
    mode. This is exactly OSCD's regime (3.22% change), which is why notebook 04 does not rely
    on Otsu alone. The test asserts the FAILURE, so a future change that accidentally "fixed"
    it would be noticed and would need explaining.
    """
    rng = np.random.default_rng(1)
    majority = rng.normal(10.0, 3.0, size=99_000)
    minority = rng.normal(22.0, 2.0, size=1_000)
    values = np.concatenate([majority, minority]).astype(np.float32)

    otsu_cut = otsu_threshold(values)
    percentile_cut = percentile_threshold(values, 99.0)

    assert otsu_cut < 16.0, f"Otsu should be dragged toward the dominant mode, got {otsu_cut}"
    assert percentile_cut > otsu_cut, "the percentile threshold should sit much higher"


def test_otsu_returns_nan_for_degenerate_input() -> None:
    assert math.isnan(otsu_threshold(np.full((4, 4), 5.0)))
    assert math.isnan(otsu_threshold(np.array([np.nan, np.nan])))


def test_otsu_ignores_nan() -> None:
    rng = np.random.default_rng(2)
    clean = np.concatenate([rng.normal(5.0, 1.0, 5_000), rng.normal(20.0, 1.0, 5_000)])
    with_nan = np.concatenate([clean, np.full(500, np.nan)])
    assert otsu_threshold(clean.astype(np.float32)) == pytest.approx(
        otsu_threshold(with_nan.astype(np.float32)), abs=0.3
    )


# --------------------------------------------------------------------------------------
# Thresholding mechanics
# --------------------------------------------------------------------------------------

def test_apply_threshold_is_strictly_greater_than() -> None:
    score = np.array([[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(apply_threshold(score, 2.0), [[False, False, True]])


def test_apply_threshold_treats_nan_as_not_detected() -> None:
    """Conservative by design: an undefined score is not evidence of change."""
    score = np.array([[1.0, np.nan], [np.nan, 9.0]], dtype=np.float32)
    np.testing.assert_array_equal(
        apply_threshold(score, 4.0), [[False, False], [False, True]]
    )


def test_apply_threshold_rejects_nan_cutoff() -> None:
    with pytest.raises(ValueError, match="finite"):
        apply_threshold(np.zeros((2, 2)), float("nan"))


def test_percentile_threshold_matches_numpy() -> None:
    rng = np.random.default_rng(4)
    values = rng.normal(size=(50, 50)).astype(np.float32)
    for percentile in (50.0, 90.0, 99.0):
        assert percentile_threshold(values, percentile) == pytest.approx(
            float(np.percentile(values, percentile)), abs=1e-5
        )


def test_percentile_threshold_flags_the_expected_fraction() -> None:
    """p97.5 should flag about 2.5% of pixels -- the property notebook 04 relies on."""
    rng = np.random.default_rng(5)
    values = rng.normal(size=200_000).astype(np.float32)
    mask = apply_threshold(values, percentile_threshold(values, 97.5))
    assert mask.mean() == pytest.approx(0.025, abs=0.002)


def test_percentile_threshold_ignores_nan() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, np.nan], dtype=np.float32)
    assert math.isfinite(percentile_threshold(values, 50.0))


# --------------------------------------------------------------------------------------
# The SCORERS registry
# --------------------------------------------------------------------------------------

def test_every_registered_scorer_runs() -> None:
    date1, date2, _ = _synthetic_pair()
    for name in SCORERS:
        result = compute_score(name, date1, date2)
        assert result.shape == (SIZE, SIZE), f"{name} wrong shape"
        assert result.dtype == np.float32, f"{name} wrong dtype"
        assert np.isfinite(result).all(), f"{name} produced non-finite values"


def test_compute_score_rejects_unknown_name() -> None:
    date1, date2, _ = _synthetic_pair()
    with pytest.raises(ValueError, match="unknown scorer"):
        compute_score("not_a_scorer", date1, date2)


def test_registry_entries_are_well_formed() -> None:
    for name, spec in SCORERS.items():
        assert callable(spec["function"]), f"{name} has no callable"
        assert isinstance(spec["label"], str) and spec["label"], f"{name} has no label"
        assert "correct_offset" in spec, f"{name} must declare correct_offset (may be None)"


def test_corrected_variants_differ_from_uncorrected() -> None:
    """If a *_corrected scorer produced identical output, the flag would be doing nothing."""
    date1, date2, _ = _synthetic_pair()
    for raw_name, corrected_name in (
        ("absdiff", "absdiff_corrected"),
        ("cva", "cva_corrected"),
    ):
        raw = compute_score(raw_name, date1, date2)
        corrected = compute_score(corrected_name, date1, date2)
        assert not np.allclose(raw, corrected), f"{corrected_name} matches {raw_name}"


# --------------------------------------------------------------------------------------
# Quantification: adjusted count and median sweep
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("prevalence", [0.0, 0.00444, 0.0322, 0.0992, 0.5, 1.0])
def test_adjusted_count_inverts_the_count_map_exactly(prevalence: float) -> None:
    """Whatever fraction a detector flags, inverting the affine map must return the true rate."""
    tpr, fpr = 0.7184, 0.1648               # E020's robust_z Youden calibration
    flagged = prevalence * tpr + (1.0 - prevalence) * fpr
    assert adjusted_count(flagged, tpr, fpr) == pytest.approx(prevalence, abs=1e-12)


def test_count_compression_equals_the_slope() -> None:
    """The whole analytic point of E020: counting compresses variation by exactly tpr - fpr.

    This is why E012's rate predictions had a dead output range, and it is arithmetic rather than
    an empirical quirk, so it belongs in a test.
    """
    tpr, fpr = 0.7184, 0.1648
    low, high = 0.00444, 0.09922            # OSCD's true test-rate span
    flagged_low = low * tpr + (1.0 - low) * fpr
    flagged_high = high * tpr + (1.0 - high) * fpr
    compression = (flagged_high - flagged_low) / (high - low)
    assert compression == pytest.approx(tpr - fpr, abs=1e-12)
    assert compression < 1.0, "any imperfect detector must compress, never expand"


def test_adjusted_count_returns_nan_when_the_map_is_not_invertible() -> None:
    """A zero or inverted slope has no inverse, and a silent number there would be a fabrication."""
    assert math.isnan(adjusted_count(0.05, 0.30, 0.30))
    assert math.isnan(adjusted_count(0.05, 0.20, 0.50))
    assert math.isnan(adjusted_count_variance(0.05, 0.30, 0.30, 1000))


def test_adjusted_count_clipping_is_optional_and_off_switch_reveals_the_excursion() -> None:
    """Clipping must not hide that the raw estimate left [0, 1] -- E020 counts those excursions."""
    tpr, fpr = 0.7184, 0.1648
    # Flagging less than fpr implies a negative prevalence: impossible, so it signals broken
    # calibration rather than a rare scene.
    assert adjusted_count(0.05, tpr, fpr, clip=False) < 0.0
    assert adjusted_count(0.05, tpr, fpr, clip=True) == 0.0


def test_adjusted_count_variance_carries_the_slope_squared() -> None:
    """The slope enters squared in the denominator, and pixel count enters linearly.

    A first draft of this test asserted that halving the slope quadruples the variance outright.
    That is wrong: the slope cannot be moved without moving `tpr`, which also changes the
    numerator `p*tpr*(1-tpr) + (1-p)*fpr*(1-fpr)`. Halving 0.50 to 0.25 gives 3.974x, not 4x, and
    the 0.65% shortfall is the numerator, not an error. The test now pins the full expression, so
    it fails if either factor is dropped.
    """
    prevalence, fpr, pixels = 0.05, 0.10, 100_000

    def expected(tpr: float, n: int) -> float:
        numerator = prevalence * tpr * (1.0 - tpr) + (1.0 - prevalence) * fpr * (1.0 - fpr)
        return numerator / (n * (tpr - fpr) ** 2)

    wide = adjusted_count_variance(prevalence, 0.60, fpr, pixels)
    narrow = adjusted_count_variance(prevalence, 0.35, fpr, pixels)
    assert wide == pytest.approx(expected(0.60, pixels), rel=1e-12)
    assert narrow == pytest.approx(expected(0.35, pixels), rel=1e-12)
    assert narrow > wide, "a narrower slope must cost variance"

    # Pixel count enters linearly, which is what makes the sampling term negligible on imagery.
    assert adjusted_count_variance(prevalence, 0.60, fpr, 10 * pixels) == pytest.approx(
        wide / 10.0, rel=1e-12
    )


def test_median_sweep_recovers_a_prevalence_shift_it_saw_no_labels_for() -> None:
    """Under genuine label shift, median sweep must find the target prevalence from scores alone."""
    rng = np.random.default_rng(11)
    source_rate, target_rate, sample = 0.05, 0.15, 200_000

    def draw(rate: float) -> tuple[np.ndarray, np.ndarray]:
        n_positive = int(round(rate * sample))
        return (
            rng.normal(2.5, 1.0, n_positive),
            rng.normal(0.0, 1.0, sample - n_positive),
        )

    source_positive, source_negative = draw(source_rate)
    target_positive, target_negative = draw(target_rate)
    target = np.concatenate([target_positive, target_negative])

    thresholds = np.linspace(-1.0, 5.0, 61)
    tpr = np.array([(source_positive > t).mean() for t in thresholds])
    fpr = np.array([(source_negative > t).mean() for t in thresholds])
    observed = np.array([(target > t).mean() for t in thresholds])

    result = median_sweep(observed, tpr, fpr)
    assert result["estimate"] == pytest.approx(target_rate, abs=0.01)
    assert 0 < result["n_thresholds_used"] < result["n_thresholds_offered"]


def test_median_sweep_guard_discards_low_separation_thresholds() -> None:
    """`min_separation` is part of Forman's method, not a tuning knob: raising it must discard more."""
    observed = np.array([0.40, 0.30, 0.20, 0.10])
    tpr = np.array([0.90, 0.70, 0.50, 0.30])
    fpr = np.array([0.50, 0.30, 0.10, 0.05])          # separations 0.40, 0.40, 0.40, 0.25
    lenient = median_sweep(observed, tpr, fpr, min_separation=0.20)
    strict = median_sweep(observed, tpr, fpr, min_separation=0.30)
    assert lenient["n_thresholds_used"] == 4
    assert strict["n_thresholds_used"] == 3, "the 0.25-separation threshold must be dropped"
    assert math.isnan(median_sweep(observed, tpr, fpr, min_separation=0.99)["estimate"])


def test_median_sweep_rejects_mismatched_inputs() -> None:
    """Three arrays indexed by the same thresholds must actually be the same length."""
    with pytest.raises(ValueError, match="shape mismatch"):
        median_sweep(np.array([0.1, 0.2]), np.array([0.5]), np.array([0.1]))
    with pytest.raises(ValueError, match="1-D"):
        median_sweep(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)))


def test_percentile_threshold_is_degenerate_for_quantification() -> None:
    """Why E020 uses absolute cutoffs: a percentile flags the same fraction of every scene.

    Two scenes with wildly different prevalence produce the same observed positive rate, so the
    count carries no information to correct. This pins the reason, not just the choice.
    """
    rng = np.random.default_rng(3)
    sparse = np.concatenate([rng.normal(0.0, 1.0, 99_500), rng.normal(4.0, 1.0, 500)])
    dense = np.concatenate([rng.normal(0.0, 1.0, 90_000), rng.normal(4.0, 1.0, 10_000)])
    rates = [
        float(np.mean(scene > percentile_threshold(scene, 97.5))) for scene in (sparse, dense)
    ]
    assert abs(rates[0] - rates[1]) < 1e-4, "a percentile cannot distinguish 0.5% from 10% change"


# --------------------------------------------------------------------------------------
# A deliberately failing case, to prove the suite discriminates
# --------------------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason=(
    "DELIBERATE: encodes the WRONG claim that a multiplicative nuisance CANCELS to zero under "
    "a log ratio. It becomes the constant log(k), not zero. This exact mistake was made in an "
    "earlier draft of changedet.py and caught by a self-check assertion; the test is kept so it "
    "cannot silently return."
))
def test_deliberately_wrong_log_ratio_cancels_multiplicative_nuisance() -> None:
    base = np.full((1, 6, 6), 2000.0, dtype=np.float32)
    scaled = base * 1.25
    assert band_ratio(base, scaled)[0, 0] == pytest.approx(0.0, abs=1e-5), (
        "the nuisance becomes log(1.25) = 0.2231, not 0, so this deliberate assertion fails"
    )
