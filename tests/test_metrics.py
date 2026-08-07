"""
test_metrics.py — pytest coverage for `remsense.metrics`.

What these tests protect
------------------------
The confusion matrix is the foundation every reported number in this project rests on, so the
tests concentrate on the properties that must never silently break:

- the four counts partition the image exactly;
- each metric matches hand arithmetic on a mask small enough to verify by eye;
- the algebraic identity `IoU == F1 / (2 - F1)` holds;
- degenerate cases return NaN rather than a fabricated 0.0;
- shape mismatch raises instead of broadcasting (the `(1,H,W)` vs `(H,W)` trap);
- pooling is additive, and pooled metrics genuinely differ from averaged per-image metrics.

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
from remsense.metrics import (
    ConfusionMatrix,
    accuracy_diagnostic_only,
    all_metrics,
    confusion_matrix,
    f1,
    false_positive_rate,
    iou,
    pool,
    precision,
    recall,
)


# The canonical toy: a 3x3 truth object, prediction offset by (1, 1).
# Hand-counted in notebook 04: TP=4, FP=5, FN=5, TN=22.
def _toy_pair() -> tuple[np.ndarray, np.ndarray]:
    truth = np.zeros((6, 6), dtype=bool)
    truth[1:4, 1:4] = True
    prediction = np.zeros((6, 6), dtype=bool)
    prediction[2:5, 2:5] = True
    return prediction, truth


def test_counts_match_hand_inspection() -> None:
    prediction, truth = _toy_pair()
    cm = confusion_matrix(prediction, truth)
    assert (cm.tp, cm.fp, cm.fn, cm.tn) == (4, 5, 5, 22)


def test_counts_partition_the_image() -> None:
    """TP + FP + FN + TN must equal the pixel count, for any input."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        truth = rng.random((17, 23)) < 0.2
        prediction = rng.random((17, 23)) < 0.3
        cm = confusion_matrix(prediction, truth)
        assert cm.total == truth.size


@pytest.mark.parametrize(
    "metric_function, expected",
    [
        (precision, 4 / 9),
        (recall, 4 / 9),
        (f1, 8 / 18),
        (iou, 4 / 14),
        (accuracy_diagnostic_only, 26 / 36),
        (false_positive_rate, 5 / 27),
    ],
)
def test_metrics_match_hand_arithmetic(metric_function, expected: float) -> None:
    prediction, truth = _toy_pair()
    cm = confusion_matrix(prediction, truth)
    assert metric_function(cm) == pytest.approx(expected, abs=1e-12)


def test_iou_equals_f1_identity() -> None:
    """IoU = F1 / (2 - F1) holds algebraically for every confusion matrix."""
    rng = np.random.default_rng(11)
    for _ in range(50):
        truth = rng.random((30, 30)) < 0.25
        prediction = rng.random((30, 30)) < 0.25
        cm = confusion_matrix(prediction, truth)
        f1_value, iou_value = f1(cm), iou(cm)
        if math.isnan(f1_value):
            continue
        assert iou_value == pytest.approx(f1_value / (2 - f1_value), abs=1e-12)


def test_iou_never_exceeds_f1() -> None:
    """IoU is the stricter metric, so reporting only F1 flatters a result."""
    rng = np.random.default_rng(12)
    for _ in range(50):
        truth = rng.random((25, 25)) < 0.3
        prediction = rng.random((25, 25)) < 0.3
        cm = confusion_matrix(prediction, truth)
        if math.isnan(f1(cm)):
            continue
        assert iou(cm) <= f1(cm) + 1e-12


def test_perfect_prediction_scores_one() -> None:
    _, truth = _toy_pair()
    cm = confusion_matrix(truth, truth)
    assert precision(cm) == 1.0
    assert recall(cm) == 1.0
    assert f1(cm) == 1.0
    assert iou(cm) == 1.0
    assert false_positive_rate(cm) == 0.0


def test_completely_wrong_prediction_scores_zero() -> None:
    """Predict exactly the complement of the truth: nothing can be right."""
    _, truth = _toy_pair()
    cm = confusion_matrix(~truth, truth)
    assert cm.tp == 0
    assert precision(cm) == 0.0
    assert recall(cm) == 0.0
    assert f1(cm) == 0.0
    assert iou(cm) == 0.0


# --------------------------------------------------------------------------------------
# The imbalance trap
# --------------------------------------------------------------------------------------

def test_do_nothing_detector_scores_high_accuracy_and_zero_iou() -> None:
    """The reason accuracy is banned from this project.

    At OSCD's measured 3.22% change rate, predicting "nothing changed" scores ~96.8% accuracy
    while finding nothing at all.
    """
    n_pixels, n_changed = 100_000, 3_220
    truth = np.zeros(n_pixels, dtype=bool)
    truth[:n_changed] = True
    prediction = np.zeros(n_pixels, dtype=bool)

    cm = confusion_matrix(prediction, truth)
    assert accuracy_diagnostic_only(cm) > 0.96
    assert recall(cm) == 0.0
    assert iou(cm) == 0.0
    assert f1(cm) == 0.0
    assert math.isnan(precision(cm)), "never fired, so precision is undefined"


def test_flag_everything_detector_has_perfect_recall_and_awful_precision() -> None:
    """The opposite failure: recall alone is equally gameable."""
    n_pixels, n_changed = 100_000, 3_220
    truth = np.zeros(n_pixels, dtype=bool)
    truth[:n_changed] = True
    prediction = np.ones(n_pixels, dtype=bool)

    cm = confusion_matrix(prediction, truth)
    assert recall(cm) == 1.0, "flagging everything catches everything"
    assert precision(cm) == pytest.approx(n_changed / n_pixels)
    assert precision(cm) < 0.05
    assert iou(cm) == pytest.approx(n_changed / n_pixels)
    assert false_positive_rate(cm) == 1.0


# --------------------------------------------------------------------------------------
# Degenerate cases must be NaN, not a fabricated number
# --------------------------------------------------------------------------------------

def test_no_predictions_makes_precision_nan() -> None:
    truth = np.array([[True, False]])
    prediction = np.array([[False, False]])
    cm = confusion_matrix(prediction, truth)
    assert math.isnan(precision(cm))
    assert recall(cm) == 0.0, "recall is defined: there was change to find, and none was found"


def test_no_truth_positives_makes_recall_nan() -> None:
    truth = np.array([[False, False]])
    prediction = np.array([[True, False]])
    cm = confusion_matrix(prediction, truth)
    assert math.isnan(recall(cm))
    assert precision(cm) == 0.0, "precision is defined: it fired once and was wrong"


def test_empty_union_makes_f1_and_iou_nan() -> None:
    """No prediction and no truth: the detector was right to stay silent, but there is no score."""
    empty = np.zeros((4, 4), dtype=bool)
    cm = confusion_matrix(empty, empty)
    assert math.isnan(f1(cm))
    assert math.isnan(iou(cm))
    assert math.isnan(precision(cm))
    assert math.isnan(recall(cm))
    assert accuracy_diagnostic_only(cm) == 1.0, "accuracy is 1.0 here, which is exactly its problem"


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------

def test_shape_mismatch_raises_not_broadcasts() -> None:
    """The (1,H,W) vs (H,W) trap: torchgeo returns OSCD masks with a leading time axis."""
    truth = np.zeros((4, 4), dtype=bool)
    prediction = np.zeros((1, 4, 4), dtype=bool)
    with pytest.raises(ValueError, match="shape"):
        confusion_matrix(prediction, truth)


def test_nan_prediction_raises() -> None:
    """A float prediction containing NaN is ambiguous and must not be silently coerced."""
    truth = np.zeros((2, 2), dtype=bool)
    prediction = np.array([[0.0, np.nan], [1.0, 0.0]])
    with pytest.raises(ValueError, match="NaN"):
        confusion_matrix(prediction, truth)


def test_integer_masks_are_accepted() -> None:
    """0/1 integer arrays are as valid as booleans."""
    truth = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    prediction = np.array([[1, 1], [0, 0]], dtype=np.int64)
    cm = confusion_matrix(prediction, truth)
    assert (cm.tp, cm.fp, cm.fn, cm.tn) == (1, 1, 1, 1)


# --------------------------------------------------------------------------------------
# Pooling
# --------------------------------------------------------------------------------------

def test_pooling_is_additive() -> None:
    prediction, truth = _toy_pair()
    cm = confusion_matrix(prediction, truth)
    pooled = pool([cm, cm, cm])
    assert pooled.tp == 3 * cm.tp
    assert pooled.fp == 3 * cm.fp
    assert pooled.fn == 3 * cm.fn
    assert pooled.tn == 3 * cm.tn


def test_pooling_identical_matrices_leaves_metrics_unchanged() -> None:
    prediction, truth = _toy_pair()
    cm = confusion_matrix(prediction, truth)
    pooled = pool([cm] * 5)
    assert f1(pooled) == pytest.approx(f1(cm))
    assert iou(pooled) == pytest.approx(iou(cm))


def test_pooled_metrics_differ_from_averaged_per_image_metrics() -> None:
    """The distinction this project is careful to state whenever it reports a mean.

    A large image with poor performance and a tiny image with perfect performance: pooling lets
    the large image dominate, whereas averaging gives them equal weight.
    """
    big_truth = np.zeros((100, 100), dtype=bool)
    big_truth[:10, :10] = True                    # 100 changed pixels
    big_prediction = np.zeros((100, 100), dtype=bool)
    big_prediction[:5, :10] = True                # catches half
    big_cm = confusion_matrix(big_prediction, big_truth)

    small_truth = np.ones((2, 2), dtype=bool)
    small_cm = confusion_matrix(small_truth, small_truth)   # perfect

    pooled_f1 = f1(pool([big_cm, small_cm]))
    averaged_f1 = (f1(big_cm) + f1(small_cm)) / 2

    assert not math.isclose(pooled_f1, averaged_f1, abs_tol=1e-6)
    assert averaged_f1 > pooled_f1, "averaging lets the tiny perfect image count as much as the big one"


def test_pool_rejects_empty_list() -> None:
    with pytest.raises(ValueError, match="empty"):
        pool([])


def test_confusion_matrix_is_immutable() -> None:
    cm = ConfusionMatrix(tp=1, fp=2, fn=3, tn=4)
    with pytest.raises(Exception):
        cm.tp = 99  # type: ignore[misc]


def test_derived_properties() -> None:
    cm = ConfusionMatrix(tp=4, fp=5, fn=5, tn=22)
    assert cm.total == 36
    assert cm.n_actual_positive == 9
    assert cm.n_predicted_positive == 9


def test_all_metrics_returns_every_field() -> None:
    prediction, truth = _toy_pair()
    result = all_metrics(prediction, truth)
    expected_keys = {
        "tp", "fp", "fn", "tn", "precision", "recall", "f1", "iou",
        "false_positive_rate", "accuracy_diagnostic_only",
        "n_actual_positive", "n_predicted_positive",
    }
    assert set(result) == expected_keys
    assert result["tp"] == 4.0


def test_pretty_renders_all_four_counts() -> None:
    cm = ConfusionMatrix(tp=4, fp=5, fn=5, tn=22)
    text = cm.pretty()
    for value in ("4", "5", "22"):
        assert value in text
    assert "truth: changed" in text


# --------------------------------------------------------------------------------------
# A deliberately failing case, to prove the suite discriminates
# --------------------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason=(
    "DELIBERATE: encodes the WRONG claim that precision returns 0.0 when a detector never "
    "fires. It returns NaN, precisely so an absent measurement cannot masquerade as a bad one. "
    "If this ever XPASSes, that safeguard has regressed and strict=True fails the suite."
))
def test_deliberately_wrong_precision_is_zero_when_nothing_predicted() -> None:
    truth = np.array([[True, False]])
    prediction = np.array([[False, False]])
    cm = confusion_matrix(prediction, truth)
    assert precision(cm) == 0.0, "precision is NaN here, so this deliberate assertion fails"


@pytest.mark.xfail(strict=True, reason=(
    "DELIBERATE: encodes the WRONG claim that accuracy is a safe metric on imbalanced data. "
    "A do-nothing detector scores >0.96, so asserting it scores poorly must fail."
))
def test_deliberately_wrong_accuracy_is_low_for_useless_detector() -> None:
    truth = np.zeros(100_000, dtype=bool)
    truth[:3_220] = True
    cm = confusion_matrix(np.zeros(100_000, dtype=bool), truth)
    assert accuracy_diagnostic_only(cm) < 0.5, "accuracy is 0.968, so this fails as intended"
