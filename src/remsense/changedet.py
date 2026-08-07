"""
changedet.py — classical bitemporal change-detection operators and thresholding.

Why this module exists
----------------------
Before any learned model, it is worth knowing what simple arithmetic achieves. These are the
classical baselines, and they all share one shape:

    1. SCORE   -- turn a pair of images into one "how much did this pixel change" number
    2. THRESHOLD -- turn that score into a binary changed/unchanged mask

Separating those two steps matters more than it looks. Notebook 03 measured that a score can be
informative while a threshold is badly placed, or the score can carry no information at all
(AUC 0.50). Keeping them apart lets each failure be diagnosed separately: AUC judges the score
alone, F1 and IoU judge the score *and* the threshold together.

What notebook 03 established, and which this module is built around
-------------------------------------------------------------------
- The two dates of a pair differ radiometrically even where nothing changed: **-654 to +609 DN**
  on B08 across OSCD's 14 train pairs. That nuisance term is what a raw difference measures
  alongside real change.
- Correcting it with a **label-free** median offset raised mean AUC from 0.660 to 0.713, and the
  blind estimate matched the ground-truth-informed one to within 23 DN (correlation 0.99982),
  because change is only 3.22% of pixels. So `estimate_radiometric_offset` needs no labels and is
  legitimate at inference time.
- Using all 13 bands (CVA) rather than one raised mean AUC to 0.765 raw, **0.830** with offset
  correction.

Every scorer here therefore takes an explicit `correct_offset` flag rather than hiding the
choice, so an experiment can measure what it is worth instead of assuming.

Inputs : `(n_bands, height, width)` float arrays for each date, or 2-D single-band arrays.
Outputs: float32 score arrays, or boolean masks.

Usage
-----
    from remsense.changedet import change_vector_magnitude, otsu_threshold, apply_threshold

    score = change_vector_magnitude(date1, date2, correct_offset=True)
    cutoff = otsu_threshold(score)
    mask = apply_threshold(score, cutoff)

Author: autonomous research run
Date: 2026-07-28
"""

# Group 1: standard library
import logging

# Group 2: third-party
import numpy as np

LOGGER = logging.getLogger(__name__)


def _as_cube(array: np.ndarray) -> np.ndarray:
    """Promote a 2-D single-band image to a (1, H, W) cube so one code path handles both."""
    if array.ndim == 2:
        return array[np.newaxis, :, :]
    if array.ndim == 3:
        return array
    raise ValueError(f"expected a 2-D or 3-D array, got shape {array.shape}")


def _check_pair(date1: np.ndarray, date2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalise a bitemporal pair to matching float32 cubes."""
    cube1, cube2 = _as_cube(date1), _as_cube(date2)
    if cube1.shape != cube2.shape:
        raise ValueError(
            f"the two dates have different shapes: {cube1.shape} vs {cube2.shape}. "
            "Bitemporal analysis requires pixel-aligned images covering the same ground."
        )
    # Cast before arithmetic: uint16 subtraction wraps around (notebook 00).
    return cube1.astype(np.float32), cube2.astype(np.float32)


def estimate_radiometric_offset(date1: np.ndarray, date2: np.ndarray) -> np.ndarray:
    """Estimate the per-band brightness shift between two dates, WITHOUT using labels.

    Returns one offset per band: `median(date2) - median(date1)`, computed over every pixel.

    Why the median over all pixels is legitimate rather than leaky: the ideal estimate would use
    only unchanged pixels, but that needs the ground truth. Notebook 03 verified that the
    all-pixel median matches the unchanged-only median to within 23 DN (correlation 0.99982) on
    OSCD, because change occupies just 3.22% of pixels and a median ignores a minority that
    small. So this is usable on unlabelled imagery, which is the whole point.

    Why per-band rather than one scalar: illumination and atmospheric effects are wavelength
    dependent, so a single offset would undercorrect some bands and overcorrect others.
    """
    cube1, cube2 = _check_pair(date1, date2)
    n_bands = cube1.shape[0]
    median1 = np.median(cube1.reshape(n_bands, -1), axis=1)
    median2 = np.median(cube2.reshape(n_bands, -1), axis=1)
    return (median2 - median1).astype(np.float32)


def absolute_difference(
    date1: np.ndarray, date2: np.ndarray, correct_offset: bool = False
) -> np.ndarray:
    """Simplest baseline: `|date2 - date1|`, summed across bands if there are several.

    For a single band this is literally "how much did this pixel's brightness change".
    """
    cube1, cube2 = _check_pair(date1, date2)
    difference = cube2 - cube1
    if correct_offset:
        difference = difference - estimate_radiometric_offset(cube1, cube2)[:, None, None]
    return np.abs(difference).sum(axis=0).astype(np.float32)


def band_ratio(
    date1: np.ndarray, date2: np.ndarray, epsilon: float = 1e-6
) -> np.ndarray:
    """Ratioing: `date2 / date1`, expressed as a distance from "no change".

    The score returned is `|log(date2 / date1)|`, averaged over bands. The logarithm makes the
    measure symmetric: doubling and halving are both a change of the same size, whereas the raw
    ratio treats them as 2.0 and 0.5, unequal distances from 1.0.

    **What dividing actually buys you, stated precisely.** A common claim is that a multiplicative
    illumination change "cancels" in a ratio. It does not cancel -- it becomes a **constant**:

        multiplicative nuisance, scene scaled by k
          differencing : nuisance = |k*x - x| = (k-1)*x    -> PROPORTIONAL to brightness x
          log-ratioing : nuisance = |log(k*x / x)| = log k  -> CONSTANT, independent of x

    That distinction is the whole point. Under differencing, a 25% brightening adds a large
    nuisance to bright pixels and a small one to dark pixels, so no single threshold suits both.
    Under log-ratioing the nuisance is the same everywhere, so one threshold (or one constant
    subtraction) removes it scene-wide.

    On a *uniform-brightness* scene the two are comparable, and differencing can even show better
    contrast -- verified in this module's `__main__` block. Ratioing wins when the scene contains
    a wide range of brightnesses, which real imagery always does.

    `epsilon` guards against division by zero, which matters here because DN == 0 is Sentinel-2's
    reserved NO_DATA value and does occur in OSCD (notebook 01).
    """
    cube1, cube2 = _check_pair(date1, date2)
    safe1 = np.maximum(cube1, epsilon)
    safe2 = np.maximum(cube2, epsilon)
    log_ratio = np.abs(np.log(safe2 / safe1))
    return log_ratio.mean(axis=0).astype(np.float32)


def change_vector_magnitude(
    date1: np.ndarray, date2: np.ndarray, correct_offset: bool = False
) -> np.ndarray:
    """Change Vector Analysis: the Euclidean length of the per-pixel change vector.

    Treat each pixel's band values as a point in n-dimensional space; the score is how far the
    point moved between dates:

        magnitude = sqrt( sum_over_bands( (band_at_T2 - band_at_T1)^2 ) )

    In two dimensions that is just Pythagoras. Using every band at once is what makes this
    stronger than single-band differencing -- notebook 03 measured mean AUC 0.765 versus 0.660.

    Set `correct_offset=True` to subtract the per-band radiometric offset first, which notebook 03
    measured as worth a further +0.065 mean AUC and, more importantly, rescued the two pairs that
    were otherwise at or below chance.
    """
    cube1, cube2 = _check_pair(date1, date2)
    difference = cube2 - cube1
    if correct_offset:
        difference = difference - estimate_radiometric_offset(cube1, cube2)[:, None, None]
    return np.sqrt((difference ** 2).sum(axis=0)).astype(np.float32)


def otsu_threshold(score: np.ndarray, n_bins: int = 256) -> float:
    """Otsu's method, implemented from scratch: the cut that best splits the histogram in two.

    The idea, in plain terms: try every possible cut point. For each one, the pixels fall into a
    "low" group and a "high" group. A good cut makes those two groups as *different from each
    other* as possible. Otsu formalises "different" as the **between-class variance**

        sigma_b^2(t) = w_low(t) * w_high(t) * (mean_low(t) - mean_high(t))^2

    where `w` are the group weights (their share of all pixels). Maximising this is equivalent to
    minimising the variance *within* the groups, which is the more intuitive statement: find the
    cut that makes each side as internally consistent as possible.

    Note what Otsu assumes: that the histogram is genuinely **bimodal** -- two overlapping humps.
    Change detection under heavy imbalance often violates that badly. With 3.22% changed pixels
    (notebook 00), the "changed" hump is a barely visible bump on the shoulder of a huge
    "unchanged" peak, and Otsu will place its cut inside the dominant mode instead. That is not a
    bug in this implementation, it is the method being applied outside its assumptions, and it is
    exactly why notebook 04 compares it against percentile and oracle thresholds.

    NaN values are excluded. Returns NaN if fewer than two distinct finite values exist.
    """
    values = score[np.isfinite(score)].ravel()
    if values.size == 0:
        return float("nan")

    low, high = float(values.min()), float(values.max())
    if low == high:
        return float("nan")

    counts, bin_edges = np.histogram(values, bins=n_bins, range=(low, high))
    bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    total = counts.sum()
    # Cumulative weight and cumulative mean of the "low" group as the cut sweeps rightwards.
    weight_low = np.cumsum(counts) / total
    weight_high = 1.0 - weight_low

    cumulative_sum = np.cumsum(counts * bin_centres)
    grand_total = cumulative_sum[-1]

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_low = cumulative_sum / np.cumsum(counts)
        mean_high = (grand_total - cumulative_sum) / (total - np.cumsum(counts))
        between_class_variance = weight_low * weight_high * (mean_low - mean_high) ** 2

    # The last bin leaves the high group empty, giving NaN; exclude non-finite candidates.
    between_class_variance[~np.isfinite(between_class_variance)] = -np.inf
    best_bin = int(np.argmax(between_class_variance))
    return float(bin_centres[best_bin])


def percentile_threshold(score: np.ndarray, percentile: float) -> float:
    """Threshold at a given percentile of the score, ignoring NaN.

    Useful precisely because it encodes a *prior about how much change to expect*. Setting
    `percentile=96.78` on OSCD asks for the top 3.22% of scores, matching the measured change
    rate. That is a weaker form of oracle knowledge than tuning on labels -- it uses one
    dataset-level statistic rather than per-pair ground truth -- and notebook 04 labels it as
    such rather than presenting it as label-free.
    """
    values = score[np.isfinite(score)]
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, percentile))


def apply_threshold(score: np.ndarray, cutoff: float) -> np.ndarray:
    """Turn a score array into a boolean change mask: True where `score > cutoff`.

    NaN scores become False -- not detected. That is the conservative choice: an undefined score
    is not evidence of change. NaN comparisons are already False in numpy, so this is explicit
    rather than accidental.
    """
    if not np.isfinite(cutoff):
        raise ValueError(f"cutoff must be finite, got {cutoff}")
    return np.nan_to_num(score, nan=-np.inf) > cutoff


# --------------------------------------------------------------------------------------
# Quantification: estimating a scene's change RATE without its labels
# --------------------------------------------------------------------------------------
# `percentile_threshold` above needs a prior about how much change to expect, and E012 measured
# that supplying the true rate reaches 98.2% of the achievable F1 -- so estimating that rate is
# nearly the whole remaining thresholding problem. Estimating an unlabelled sample's class
# prevalence from a scorer fitted elsewhere is a named task: **quantification**, equivalently
# prior-shift or label-shift estimation. The functions below are the two classical estimators.
#
# Sources, verified against primary text (see EXPERIMENT_LOG E020):
#   Forman, "Quantifying Trends Accurately despite Classifier Error and Class Imbalance", KDD 2006,
#     pp. 157-166, doi:10.1145/1150402.1150423 -- where Median Sweep appears.
#   Forman, "Quantifying counts and costs via classification", Data Mining and Knowledge Discovery
#     17(2):164-206, 2008, doi:10.1007/s10618-008-0097-y -- elaborates Adjusted Count, T50, MAX.
#   Kuha and Skinner, "Categorical Data Analysis and Misclassification", 1997,
#     doi:10.1002/9781118490013.ch28 -- the same correction, earlier, in survey methodology.
#
# One structural warning, because it is easy to get backwards: these estimators need a threshold
# held FIXED IN SCORE UNITS, not a per-scene percentile. A percentile threshold flags a constant
# fraction of every scene by construction, so its observed positive rate carries **no** information
# about that scene's prevalence. The threshold used to estimate the rate and the threshold used to
# draw the map need not be the same threshold.


def adjusted_count(observed_positive_rate: float, tpr: float, fpr: float, clip: bool = True) -> float:
    """Adjusted Classify and Count: invert the affine bias that makes raw counts wrong.

    A thresholded detector applied to a scene of true prevalence `p` flags a fraction

        c = p * tpr + (1 - p) * fpr

    which is affine in `p` with **slope `tpr - fpr`**. Since that slope is below 1 for any
    imperfect detector, `c` moves *less* than `p` does: counting positives systematically
    compresses variation toward the rate the detector was calibrated at. Inverting the map,

        p_hat = (c - fpr) / (tpr - fpr)

    restores the scale by multiplying observed variation by `1 / (tpr - fpr)`. `tpr` and `fpr`
    belong to the *same fixed threshold*, measured on the labelled source split.

    The correction is exact in expectation and costs nothing in bias, but the same
    `1 / (tpr - fpr)` factor multiplies every error in `c`, `tpr` and `fpr` -- see
    `adjusted_count_variance`. A weak detector has a small slope and therefore a large
    amplification, which is the whole tradeoff.

    Returns NaN when the slope is zero or inverted (`tpr <= fpr`), because the map is then not
    invertible and no estimate exists. With `clip=True` the estimate is confined to [0, 1];
    the raw value can fall outside it, and how often it does is itself a diagnostic.
    """
    slope = tpr - fpr
    if not np.isfinite(slope) or slope <= 0.0:
        return float("nan")
    estimate = (observed_positive_rate - fpr) / slope
    if clip:
        estimate = min(max(estimate, 0.0), 1.0)
    return float(estimate)


def adjusted_count_variance(prevalence: float, tpr: float, fpr: float, n_target: int) -> float:
    """Sampling variance of `adjusted_count`, from Kuha and Skinner (1997).

        V = [p * tpr * (1 - tpr) + (1 - p) * fpr * (1 - fpr)] / [n * (tpr - fpr)^2]

    Two things this is useful for. First, it makes the `1 / (tpr - fpr)` penalty quantitative:
    the variance carries that factor **squared**. Second, and more usefully here, `n` is in the
    denominator -- and a satellite scene contributes millions of pixels. So on this project's data
    the sampling term is negligible, which means any observed error in an adjusted count is
    **bias**, from `tpr` and `fpr` not transferring to the target scene, rather than noise.

    Assumes `tpr` and `fpr` are known exactly; error in estimating them on the source split is a
    separate term this expression does not include. Also assumes independent pixels, which
    spatially autocorrelated imagery violates -- so treat it as a floor on the variance.
    """
    slope = tpr - fpr
    if not np.isfinite(slope) or slope <= 0.0 or n_target <= 0:
        return float("nan")
    numerator = prevalence * tpr * (1.0 - tpr) + (1.0 - prevalence) * fpr * (1.0 - fpr)
    return float(numerator / (n_target * slope**2))


def median_sweep(
    observed_positive_rates: np.ndarray,
    source_tpr: np.ndarray,
    source_fpr: np.ndarray,
    min_separation: float = 0.25,
) -> dict[str, object]:
    """Median Sweep: an Adjusted Count at every usable threshold, then take the median.

    Single-threshold Adjusted Count forces a choice of threshold that there is no label-free way
    to make well, and the estimate depends violently on it. Median Sweep removes the choice: it
    computes an estimate at each candidate threshold and reports the median, so a few thresholds
    with pathological slopes cannot drag the answer.

    `min_separation` is Forman's guard, and it is part of the method rather than an addition:
    thresholds whose `tpr - fpr` does not exceed it are **discarded before** the median, because
    those are exactly the ones whose `1 / (tpr - fpr)` amplification is worst. Forman's value is
    1/4. Kloos et al. note it is heuristic; lowering it admits noisier estimates and raising it can
    empty the set entirely, so the count of surviving thresholds is reported and must be checked.

    All three arrays are indexed by the same candidate thresholds: `observed_positive_rates` from
    the unlabelled target, `source_tpr`/`source_fpr` from the labelled source split.

    Returns the estimate, the surviving count, and the per-threshold estimates, so a caller can
    see the spread the median hides.
    """
    rates = np.asarray(observed_positive_rates, dtype=np.float64)
    tpr = np.asarray(source_tpr, dtype=np.float64)
    fpr = np.asarray(source_fpr, dtype=np.float64)
    if not (rates.shape == tpr.shape == fpr.shape):
        raise ValueError(f"shape mismatch: {rates.shape}, {tpr.shape}, {fpr.shape}")
    if rates.ndim != 1:
        raise ValueError(f"expected 1-D arrays indexed by threshold, got {rates.ndim}-D")

    usable = np.isfinite(tpr) & np.isfinite(fpr) & np.isfinite(rates) & ((tpr - fpr) > min_separation)
    estimates = np.full(rates.shape, np.nan, dtype=np.float64)
    for index in np.flatnonzero(usable):
        estimates[index] = adjusted_count(rates[index], tpr[index], fpr[index], clip=True)

    kept = estimates[np.isfinite(estimates)]
    return {
        "estimate": float(np.median(kept)) if kept.size else float("nan"),
        "n_thresholds_used": int(kept.size),
        "n_thresholds_offered": int(rates.size),
        "min_separation": float(min_separation),
        "per_threshold_estimate": estimates,
    }


SCORERS: dict[str, dict[str, object]] = {
    "absdiff": {
        "function": absolute_difference,
        "label": "absolute difference, summed over bands",
        "correct_offset": False,
    },
    "absdiff_corrected": {
        "function": absolute_difference,
        "label": "absolute difference, offset-corrected",
        "correct_offset": True,
    },
    "ratio": {
        "function": band_ratio,
        "label": "log band ratio (multiplicative)",
        "correct_offset": None,
    },
    "cva": {
        "function": change_vector_magnitude,
        "label": "change vector magnitude (all bands)",
        "correct_offset": False,
    },
    "cva_corrected": {
        "function": change_vector_magnitude,
        "label": "change vector magnitude, offset-corrected",
        "correct_offset": True,
    },
}


def compute_score(name: str, date1: np.ndarray, date2: np.ndarray) -> np.ndarray:
    """Compute one named scorer from `SCORERS`, so notebooks can iterate over baselines."""
    if name not in SCORERS:
        raise ValueError(f"unknown scorer {name!r}; known: {sorted(SCORERS)}")
    spec = SCORERS[name]
    function = spec["function"]
    if spec["correct_offset"] is None:
        return function(date1, date2)
    return function(date1, date2, correct_offset=bool(spec["correct_offset"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 72)
    print("changedet.py self-check on synthetic bitemporal pairs")
    print("=" * 72)

    rng = np.random.default_rng(0)
    height = width = 64

    # A synthetic pair: flat background, a bright square appearing at T2, plus a scene-wide
    # brightness shift standing in for the illumination nuisance measured in notebook 03.
    BACKGROUND, OBJECT, NUISANCE_OFFSET = 2000.0, 3200.0, 450.0
    date1 = np.full((3, height, width), BACKGROUND, dtype=np.float32)
    date2 = np.full((3, height, width), BACKGROUND + NUISANCE_OFFSET, dtype=np.float32)
    date2[:, 20:30, 20:30] = OBJECT + NUISANCE_OFFSET      # the real change
    truth = np.zeros((height, width), dtype=bool)
    truth[20:30, 20:30] = True

    print(f"\nsynthetic pair: {height}x{width}, 3 bands")
    print(f"  background {BACKGROUND:.0f} -> {BACKGROUND + NUISANCE_OFFSET:.0f} "
          f"(nuisance shift of {NUISANCE_OFFSET:.0f}, no real change)")
    print(f"  a 10x10 object appears at {OBJECT + NUISANCE_OFFSET:.0f}")
    print(f"  real change: {truth.sum()} of {truth.size} px "
          f"({100 * truth.mean():.2f}%)")

    # The offset estimator must recover the nuisance shift, using no labels.
    estimated = estimate_radiometric_offset(date1, date2)
    print(f"\nestimated per-band offset: {estimated}")
    assert np.allclose(estimated, NUISANCE_OFFSET, atol=1.0), estimated
    print(f"  recovered the {NUISANCE_OFFSET:.0f} DN nuisance shift without labels        OK")

    # Uncorrected CVA gives every pixel a large score; corrected CVA isolates the object.
    raw = change_vector_magnitude(date1, date2, correct_offset=False)
    corrected = change_vector_magnitude(date1, date2, correct_offset=True)
    print(f"\nCVA magnitude, background pixel:  raw {raw[0, 0]:8.1f}   corrected {corrected[0, 0]:8.1f}")
    print(f"CVA magnitude, object pixel    :  raw {raw[25, 25]:8.1f}   corrected {corrected[25, 25]:8.1f}")
    assert raw[0, 0] > 100, "uncorrected background should score high (that is the problem)"
    assert corrected[0, 0] < 1.0, "corrected background should score ~0"
    assert corrected[25, 25] > 1000, "corrected object should still score high"
    print("  offset correction collapses the background score and keeps the object   OK")

    contrast_raw = raw[25, 25] / raw[0, 0]
    contrast_corrected = corrected[25, 25] / max(corrected[0, 0], 1e-6)
    print(f"\n  object/background score ratio: raw {contrast_raw:.2f}x, "
          f"corrected {contrast_corrected:.3g}x")
    assert contrast_corrected > contrast_raw

    # Ratioing vs differencing under a MULTIPLICATIVE shift, on a scene with varying brightness.
    # The point is NOT that the nuisance disappears under ratioing -- it does not. It becomes
    # CONSTANT rather than brightness-proportional, and that is what makes it thresholdable.
    print("\n" + "-" * 72)
    print("ratioing vs differencing under a multiplicative illumination change")
    print("-" * 72)
    SCALE = 1.25

    # A scene with a dark half and a bright half, so brightness-dependence is visible.
    varying1 = np.empty((3, height, width), dtype=np.float32)
    varying1[:, :, : width // 2] = 800.0     # dark half
    varying1[:, :, width // 2:] = 4000.0     # bright half
    varying2 = varying1 * SCALE              # whole scene brightens; NO real change anywhere

    diff_score = absolute_difference(varying1, varying2)
    ratio_score = band_ratio(varying1, varying2)

    dark_pixel, bright_pixel = (10, 5), (10, width - 5)
    print(f"  scene has a dark half ({varying1[0, dark_pixel[0], dark_pixel[1]]:.0f} DN) and a "
          f"bright half ({varying1[0, bright_pixel[0], bright_pixel[1]]:.0f} DN),")
    print(f"  uniformly scaled by {SCALE}x. There is NO real change anywhere, so an ideal")
    print("  nuisance-robust score would be identical in both halves.\n")
    print(f"  {'':<12} {'dark half':>12} {'bright half':>13} {'ratio':>9}")
    print(f"  {'difference':<12} {diff_score[dark_pixel]:>12.2f} "
          f"{diff_score[bright_pixel]:>13.2f} "
          f"{diff_score[bright_pixel] / diff_score[dark_pixel]:>8.2f}x")
    print(f"  {'log-ratio':<12} {ratio_score[dark_pixel]:>12.4f} "
          f"{ratio_score[bright_pixel]:>13.4f} "
          f"{ratio_score[bright_pixel] / ratio_score[dark_pixel]:>8.2f}x")

    # Differencing's nuisance scales with brightness; log-ratioing's does not.
    assert diff_score[bright_pixel] > 4 * diff_score[dark_pixel], (
        "differencing's nuisance should be much larger on the bright half"
    )
    assert abs(ratio_score[bright_pixel] - ratio_score[dark_pixel]) < 1e-4, (
        "log-ratio nuisance should be constant regardless of brightness"
    )
    assert abs(ratio_score[dark_pixel] - np.log(SCALE)) < 1e-4, (
        f"log-ratio nuisance should equal log({SCALE}) = {np.log(SCALE):.4f}"
    )
    print(f"\n  differencing: nuisance is {diff_score[bright_pixel] / diff_score[dark_pixel]:.0f}x "
          f"larger on the bright half -- no single threshold suits both.")
    print(f"  log-ratio   : nuisance is log({SCALE}) = {np.log(SCALE):.4f} in BOTH halves, "
          f"i.e. constant.")
    print("  So ratioing does not remove a multiplicative nuisance; it converts it from")
    print("  brightness-proportional into a constant, which IS removable scene-wide.      OK")

    # Otsu, cross-checked against an independent implementation.
    print("\n" + "-" * 72)
    print("Otsu threshold, cross-checked against scikit-image")
    print("-" * 72)
    bimodal = np.concatenate([
        rng.normal(10.0, 1.5, size=20_000),
        rng.normal(30.0, 1.5, size=20_000),
    ]).astype(np.float32)
    ours = otsu_threshold(bimodal)
    try:
        from skimage.filters import threshold_otsu as skimage_otsu

        theirs = float(skimage_otsu(bimodal))
        print(f"  ours {ours:.4f}   scikit-image {theirs:.4f}   difference {abs(ours - theirs):.4f}")
        assert abs(ours - theirs) < 0.5, f"our Otsu disagrees with skimage: {ours} vs {theirs}"
        print("  independent implementations agree on a clean bimodal histogram          OK")
    except ImportError:
        print("  scikit-image unavailable; skipping the cross-check (UNVERIFIED)")
    # The cut must land in the empty gap between the two modes. Note it need NOT land at the
    # midpoint: when two modes are well separated, EVERY cut inside the gap separates them
    # perfectly, so the between-class variance is flat across the gap and `argmax` returns the
    # first bin of that plateau. Both this implementation and scikit-image return 15.94 rather
    # than the midpoint 20.0 for exactly that reason -- it is a tie, not an error.
    assert 13.0 < ours < 27.0, f"expected a cut inside the gap between 10 and 30, got {ours}"
    print(f"  cut landed at {ours:.2f}, inside the empty gap between the modes           OK")

    # Show the plateau explicitly, so the arbitrariness is visible rather than surprising.
    gap_cuts = np.linspace(14.0, 26.0, 7)
    separations = [
        float(((bimodal < cut).mean()) * ((bimodal >= cut).mean()))
        for cut in gap_cuts
    ]
    print(f"  any cut in the gap splits the data ~50/50, so all are equally optimal:")
    print("    cut    " + "".join(f"{c:>8.1f}" for c in gap_cuts))
    print("    w0*w1  " + "".join(f"{s:>8.4f}" for s in separations))
    assert max(separations) - min(separations) < 0.01, "expected a flat plateau across the gap"
    print("  -> the plateau is why the exact value is arbitrary within the gap        OK")

    # Otsu's failure mode under heavy imbalance, demonstrated rather than described.
    imbalanced = np.concatenate([
        rng.normal(10.0, 3.0, size=99_000),   # 99% unchanged, wide
        rng.normal(22.0, 2.0, size=1_000),    # 1% changed
    ]).astype(np.float32)
    otsu_imbalanced = otsu_threshold(imbalanced)
    percentile_imbalanced = percentile_threshold(imbalanced, 99.0)
    print(f"\n  under 1% imbalance: Otsu cut {otsu_imbalanced:.2f}, "
          f"99th-percentile cut {percentile_imbalanced:.2f}")
    print("  Otsu is pulled INTO the dominant mode because the minority hump barely")
    print("  dents the histogram -- the assumption of bimodality is violated.")

    # apply_threshold behaviour, including NaN.
    print("\n" + "-" * 72)
    print("thresholding mechanics")
    print("-" * 72)
    score_with_nan = np.array([[1.0, 5.0], [np.nan, 9.0]], dtype=np.float32)
    mask = apply_threshold(score_with_nan, 4.0)
    print(f"  score {score_with_nan.tolist()} at cutoff 4.0 -> {mask.tolist()}")
    assert mask.tolist() == [[False, True], [False, True]]
    print("  NaN scores are treated as NOT detected (conservative)                   OK")

    try:
        apply_threshold(score_with_nan, float("nan"))
    except ValueError:
        print("  a NaN cutoff correctly raised ValueError                                OK")
    else:
        raise AssertionError("NaN cutoff should have raised")

    # Quantification: recovering a scene's change rate without its labels.
    print("\n" + "-" * 72)
    print("quantification -- adjusted count and median sweep")
    print("-" * 72)

    # With tpr and fpr known exactly, adjusted count must invert the count map exactly.
    TPR, FPR = 0.217, 0.0145          # roughly absdiff_corrected on OSCD test, from E012
    print(f"  a detector with tpr {TPR:.4f}, fpr {FPR:.4f}  ->  slope tpr-fpr = {TPR - FPR:.4f}")
    print(f"  {'true rate':>10} {'flagged':>10} {'adj. count':>12}")
    true_rates = [0.005, 0.020, 0.050, 0.100]
    flagged = [p * TPR + (1.0 - p) * FPR for p in true_rates]
    for p, c in zip(true_rates, flagged):
        recovered = adjusted_count(c, TPR, FPR)
        print(f"  {p:>10.4f} {c:>10.4f} {recovered:>12.4f}")
        assert abs(recovered - p) < 1e-9, f"adjusted count failed to invert: {recovered} vs {p}"
    print("  adjusted count inverts the count map exactly                            OK")

    # The compression this corrects is the E012 failure, stated as arithmetic.
    span_true = max(true_rates) - min(true_rates)
    span_flagged = max(flagged) - min(flagged)
    print(f"\n  true rates span {span_true:.4f}; flagged fractions span only {span_flagged:.4f}")
    print(f"  compression = {span_flagged / span_true:.4f}, which IS the slope tpr-fpr = {TPR - FPR:.4f}")
    assert abs(span_flagged / span_true - (TPR - FPR)) < 1e-9
    print("  so counting positives compresses variation by exactly the slope         OK")

    # Sampling variance is negligible at image scale; error at that point must be bias.
    for pixel_count in (10_000, 4_000_000):
        variance = adjusted_count_variance(0.05, TPR, FPR, pixel_count)
        print(f"  n = {pixel_count:>9,} px  ->  standard error {np.sqrt(variance):.6f}")
    assert np.sqrt(adjusted_count_variance(0.05, TPR, FPR, 4_000_000)) < 0.001
    print("  at image scale the sampling term is under 0.001                         OK")

    # A zero or inverted slope has no inverse, and must not silently return a number.
    assert not np.isfinite(adjusted_count(0.05, 0.3, 0.3)), "zero slope must give NaN"
    assert not np.isfinite(adjusted_count(0.05, 0.2, 0.5)), "inverted slope must give NaN"
    print("  a non-invertible slope returns NaN rather than a number                 OK")

    # Median sweep on a synthetic scorer, under genuine label shift: the class-conditional
    # score distributions are identical between source and target, only the prevalence moves.
    NEG_MEAN, POS_MEAN, SPREAD = 0.0, 2.5, 1.0
    SOURCE_RATE, TARGET_RATE, SAMPLE = 0.05, 0.12, 200_000

    def _synthetic_scores(rate: float, generator: np.random.Generator) -> np.ndarray:
        n_positive = int(round(rate * SAMPLE))
        return (
            generator.normal(POS_MEAN, SPREAD, n_positive),
            generator.normal(NEG_MEAN, SPREAD, SAMPLE - n_positive),
        )

    sweep_rng = np.random.default_rng(7)
    source_positive, source_negative = _synthetic_scores(SOURCE_RATE, sweep_rng)
    target_positive, target_negative = _synthetic_scores(TARGET_RATE, sweep_rng)
    target_all = np.concatenate([target_positive, target_negative])

    sweep_thresholds = np.linspace(-1.0, 5.0, 61)
    sweep_tpr = np.array([(source_positive > t).mean() for t in sweep_thresholds])
    sweep_fpr = np.array([(source_negative > t).mean() for t in sweep_thresholds])
    sweep_observed = np.array([(target_all > t).mean() for t in sweep_thresholds])

    result = median_sweep(sweep_observed, sweep_tpr, sweep_fpr)
    print(f"\n  source prevalence {SOURCE_RATE:.3f} -> target prevalence {TARGET_RATE:.3f} "
          f"({TARGET_RATE / SOURCE_RATE:.2f}x shift)")
    print(f"  classify-and-count at the source-calibrated threshold would give "
          f"{sweep_observed[np.argmax(sweep_tpr - sweep_fpr)]:.4f}")
    print(f"  median sweep estimate {result['estimate']:.4f} from "
          f"{result['n_thresholds_used']} of {result['n_thresholds_offered']} thresholds")
    assert abs(result["estimate"] - TARGET_RATE) < 0.01, result["estimate"]
    assert result["n_thresholds_used"] < result["n_thresholds_offered"], (
        "the min_separation guard should have discarded the worst thresholds"
    )
    print("  median sweep recovers a 2.4x prevalence shift it never saw labels for    OK")

    # Raising the guard must discard more thresholds, and can empty the set entirely.
    strict = median_sweep(sweep_observed, sweep_tpr, sweep_fpr, min_separation=0.99)
    print(f"  with min_separation 0.99: {strict['n_thresholds_used']} thresholds survive, "
          f"estimate {strict['estimate']}")
    assert strict["n_thresholds_used"] == 0 and not np.isfinite(strict["estimate"])
    print("  an impossible guard empties the set and yields NaN, not a guess          OK")

    # Every registered scorer must run and return the right shape.
    print("\n" + "-" * 72)
    print("all registered scorers")
    print("-" * 72)
    for name in SCORERS:
        result = compute_score(name, date1, date2)
        assert result.shape == (height, width), f"{name} wrong shape {result.shape}"
        assert result.dtype == np.float32, f"{name} wrong dtype"
        assert np.isfinite(result).all(), f"{name} produced non-finite values"
        print(f"  {name:<20} shape {result.shape}  range "
              f"{result.min():.4g} .. {result.max():.4g}  OK")

    # Mismatched dates must raise.
    try:
        change_vector_magnitude(np.zeros((3, 8, 8)), np.zeros((3, 4, 4)))
    except ValueError:
        print("\n  mismatched date shapes correctly raised ValueError                      OK")
    else:
        raise AssertionError("shape mismatch should have raised")

    print("\n" + "=" * 72)
    print("all self-checks passed")
    print("=" * 72)
