"""
metrics.py — the confusion matrix, and every detection metric derived from it, from scratch.

Why this module exists
----------------------
Four numbers describe any binary detection result completely. Every metric in this module is
some arithmetic on those four:

                          truth: changed      truth: unchanged
    predicted changed        TP                    FP
    predicted unchanged      FN                    TN

    TP  true positive  -- real change, correctly flagged
    FP  false positive -- flagged, but nothing changed        ("false alarm")
    FN  false negative -- real change, missed                 ("miss")
    TN  true negative  -- correctly left alone

They are built here by hand rather than imported, because the *reason* each metric behaves the
way it does is only visible from these four counts, and because one of them must be actively
avoided on this data.

Why accuracy is not implemented
-------------------------------
`accuracy = (TP + TN) / total` is deliberately absent. Notebook 00 measured OSCD's change rate
at **3.22%** of pixels. So a detector that predicts "nothing ever changed" achieves **96.8%
accuracy with 0% recall** -- it finds nothing at all and still scores near the top, because TN
dominates the sum. Any metric with TN in the numerator is misleading under this much imbalance.

`iou` and `f1` both exclude TN entirely, which is exactly why they are the reported metrics here.
`accuracy_diagnostic_only` exists solely so a notebook can *demonstrate* the trap; its name is
the warning.

The degenerate cases are the point, not an afterthought
-------------------------------------------------------
Precision is `TP / (TP + FP)`, undefined when a detector never fires. Recall is `TP / (TP + FN)`,
undefined when the truth contains no change. Both happen in practice: a high threshold produces
no detections, and some tiles genuinely contain no change. Returning 0.0 silently would report a
*measurement* where there was none, so these functions return `float("nan")` and say so.

Inputs : boolean (or 0/1) numpy arrays of identical shape -- prediction and ground truth.
Outputs: plain Python floats, or a `ConfusionMatrix` dataclass.

Usage
-----
    from remsense.metrics import confusion_matrix, all_metrics

    cm = confusion_matrix(prediction, truth)
    print(cm.tp, cm.fp, cm.fn, cm.tn)
    scores = all_metrics(prediction, truth)   # dict of precision, recall, f1, iou, ...

Author: autonomous research run
Date: 2026-07-28
"""

# Group 1: standard library
import logging
from dataclasses import dataclass

# Group 2: third-party
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfusionMatrix:
    """The four counts that describe a binary detection result completely.

    Frozen because a confusion matrix is a measurement, not a mutable accumulator. To combine
    results across images, add them with `+`, which is well defined: counts are additive, which
    is precisely why *pooled* metrics differ from *averaged per-image* metrics.
    """

    tp: int
    fp: int
    fn: int
    tn: int

    def __add__(self, other: "ConfusionMatrix") -> "ConfusionMatrix":
        """Pool two confusion matrices by summing their counts."""
        if not isinstance(other, ConfusionMatrix):
            return NotImplemented
        return ConfusionMatrix(
            tp=self.tp + other.tp,
            fp=self.fp + other.fp,
            fn=self.fn + other.fn,
            tn=self.tn + other.tn,
        )

    @property
    def total(self) -> int:
        """Total number of pixels counted."""
        return self.tp + self.fp + self.fn + self.tn

    @property
    def n_actual_positive(self) -> int:
        """Pixels the ground truth calls changed."""
        return self.tp + self.fn

    @property
    def n_predicted_positive(self) -> int:
        """Pixels the detector flagged."""
        return self.tp + self.fp

    def as_dict(self) -> dict[str, int]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn}

    def pretty(self) -> str:
        """Render as a labelled 2x2 table, which is how it should always be read."""
        return (
            f"                    truth: changed   truth: unchanged\n"
            f"  predicted changed  {self.tp:>14,}   {self.fp:>16,}\n"
            f"  predicted unchang. {self.fn:>14,}   {self.tn:>16,}\n"
            f"  (TP top-left, FP top-right, FN bottom-left, TN bottom-right)"
        )


def _validate(prediction: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coerce both inputs to boolean and check they are comparable.

    Shape mismatch raises rather than broadcasts. A `(1, H, W)` prediction against an `(H, W)`
    truth would broadcast silently to `(1, H, W)` and produce plausible, wrong counts -- and
    that exact shape pair occurs in this project, because torchgeo returns OSCD masks with a
    leading length-1 time axis (noted in notebook 00).
    """
    if prediction.shape != truth.shape:
        raise ValueError(
            f"prediction shape {prediction.shape} != truth shape {truth.shape}. "
            "Note torchgeo returns OSCD masks as (1, H, W); squeeze before comparing."
        )
    if np.isnan(prediction).any() if prediction.dtype.kind == "f" else False:
        raise ValueError(
            "prediction contains NaN. Decide explicitly whether NaN means 'not detected' or "
            "'excluded from evaluation' -- this module will not guess."
        )
    return prediction.astype(bool), truth.astype(bool)


def confusion_matrix(prediction: np.ndarray, truth: np.ndarray) -> ConfusionMatrix:
    """Count TP, FP, FN, TN by hand.

    Args:
        prediction: boolean or 0/1 array, True where change was detected.
        truth: boolean or 0/1 array of the same shape, True where change really occurred.

    Returns:
        A `ConfusionMatrix`.

    Raises:
        ValueError: on shape mismatch, or if `prediction` contains NaN.
    """
    predicted, actual = _validate(prediction, truth)

    # Written as four explicit counts rather than a library call, because the whole point of
    # this module is that these four numbers are visible and checkable.
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    tn = int(np.count_nonzero(~predicted & ~actual))

    matrix = ConfusionMatrix(tp=tp, fp=fp, fn=fn, tn=tn)
    # The four counts must partition the array exactly; anything else is a logic error here.
    assert matrix.total == predicted.size, "confusion matrix does not partition the input"
    return matrix


def precision(cm: ConfusionMatrix) -> float:
    """TP / (TP + FP) -- of the pixels flagged, what fraction really changed.

    "When it cries wolf, is there a wolf?" High precision means few false alarms.

    Returns NaN when the detector never fired (TP + FP == 0): with no predictions there is
    nothing to be right or wrong about, and reporting 0.0 would fabricate a measurement.
    """
    denominator = cm.tp + cm.fp
    if denominator == 0:
        return float("nan")
    return cm.tp / denominator


def recall(cm: ConfusionMatrix) -> float:
    """TP / (TP + FN) -- of the pixels that really changed, what fraction was caught.

    "How much of the problem did you find?" Also called sensitivity, or the true positive rate.

    Returns NaN when the truth contains no change (TP + FN == 0): there was nothing to find,
    so no score is meaningful.
    """
    denominator = cm.tp + cm.fn
    if denominator == 0:
        return float("nan")
    return cm.tp / denominator


def f1(cm: ConfusionMatrix) -> float:
    """Harmonic mean of precision and recall: 2PR / (P + R), equivalently 2TP / (2TP+FP+FN).

    Why the *harmonic* mean rather than the ordinary average: the harmonic mean is dragged down
    by the smaller of the two, so it can only be high when BOTH are high. An arithmetic mean
    would reward a useless extreme -- flag every pixel and recall is 1.0, giving an average of
    ~0.5 for a detector that has learned nothing.

    Computed from counts directly, so the P=0 and R=0 case gives 0.0 rather than dividing by
    zero. Returns NaN only when there is genuinely nothing to score.
    """
    denominator = 2 * cm.tp + cm.fp + cm.fn
    if denominator == 0:
        # No predictions AND no actual change: the detector was correct to stay silent, but
        # F1 has no meaningful value here.
        return float("nan")
    return 2 * cm.tp / denominator


def iou(cm: ConfusionMatrix) -> float:
    """TP / (TP + FP + FN) -- Intersection over Union, also called the Jaccard index.

    Of every pixel that EITHER the detector or the truth called changed, what fraction did they
    agree on. Geometrically: the overlap of the two regions divided by their combined area.

        predicted:  #####            intersection: ###   (TP)
        truth:        #####          union:      #######  (TP + FP + FN)
                                     IoU = 3/7

    **TN never appears.** That is the entire reason IoU is the standard segmentation metric on
    imbalanced data: a sea of correct negatives cannot inflate it. It is stricter than F1 --
    algebraically IoU = F1 / (2 - F1), so IoU <= F1 always, with equality only at 0 and 1.

    Returns NaN when the union is empty (no prediction and no truth).
    """
    denominator = cm.tp + cm.fp + cm.fn
    if denominator == 0:
        return float("nan")
    return cm.tp / denominator


def accuracy_diagnostic_only(cm: ConfusionMatrix) -> float:
    """(TP + TN) / total. **Do not report this as a result.**

    Provided only so notebooks can demonstrate why it is unusable here. With OSCD's 3.22%
    change rate, predicting "nothing changed" scores ~96.8% while finding nothing, because TN
    dominates the numerator. The deliberately awkward name is the warning.
    """
    if cm.total == 0:
        return float("nan")
    return (cm.tp + cm.tn) / cm.total


def false_positive_rate(cm: ConfusionMatrix) -> float:
    """FP / (FP + TN) -- of the pixels that did NOT change, what fraction was falsely flagged.

    Worth reporting alongside precision because it answers a different question. Under heavy
    imbalance a tiny FPR can still wreck precision: 1% of 300,000 unchanged pixels is 3,000
    false alarms, which can swamp a few thousand true positives.
    """
    denominator = cm.fp + cm.tn
    if denominator == 0:
        return float("nan")
    return cm.fp / denominator


def all_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Compute every metric from one prediction/truth pair, plus the raw counts.

    Returns a flat dict, suitable for dropping straight into a results table or JSON record.
    """
    cm = confusion_matrix(prediction, truth)
    return {
        "tp": float(cm.tp),
        "fp": float(cm.fp),
        "fn": float(cm.fn),
        "tn": float(cm.tn),
        "precision": precision(cm),
        "recall": recall(cm),
        "f1": f1(cm),
        "iou": iou(cm),
        "false_positive_rate": false_positive_rate(cm),
        "accuracy_diagnostic_only": accuracy_diagnostic_only(cm),
        "n_actual_positive": float(cm.n_actual_positive),
        "n_predicted_positive": float(cm.n_predicted_positive),
    }


def pool(matrices: list[ConfusionMatrix]) -> ConfusionMatrix:
    """Sum a list of confusion matrices into one.

    "Pooled" metrics are computed from these summed counts, so large images dominate. That is a
    different quantity from the mean of per-image metrics, where every image counts equally.
    Neither is wrong; reporting one while calling it the other is. See `docs/GLOSSARY.md`.
    """
    if not matrices:
        raise ValueError("cannot pool an empty list of confusion matrices")
    total = matrices[0]
    for matrix in matrices[1:]:
        total = total + matrix
    return total


if __name__ == "__main__":
    # Verification on tiny hand-made masks where the correct answer is obvious by eye.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 72)
    print("metrics.py self-check on a hand-made 4x4 mask")
    print("=" * 72)

    #  truth: a 2x2 block of change in the top-left
    #  pred : shifted one pixel right -- so it partially overlaps
    truth_mask = np.array([
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=bool)
    predicted_mask = np.array([
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=bool)

    print("\ntruth:");     print(truth_mask.astype(int))
    print("\nprediction:"); print(predicted_mask.astype(int))

    cm = confusion_matrix(predicted_mask, truth_mask)
    print(f"\n{cm.pretty()}")

    # By eye: overlap is column 1, rows 0-1 -> TP = 2.
    #         prediction also covers column 2, rows 0-1, where truth is 0 -> FP = 2.
    #         truth covers column 0, rows 0-1, missed -> FN = 2.
    #         everything else correct negative -> TN = 16 - 6 = 10.
    assert (cm.tp, cm.fp, cm.fn, cm.tn) == (2, 2, 2, 10), cm.as_dict()
    print("\n  counts match hand inspection: TP=2 FP=2 FN=2 TN=10  OK")

    assert precision(cm) == 0.5, precision(cm)      # 2 / (2+2)
    assert recall(cm) == 0.5, recall(cm)            # 2 / (2+2)
    assert f1(cm) == 0.5, f1(cm)                    # both 0.5 -> harmonic mean 0.5
    assert iou(cm) == 2 / 6, iou(cm)                # 2 / (2+2+2)
    print(f"  precision = {precision(cm):.4f}  (2/4, by hand)          OK")
    print(f"  recall    = {recall(cm):.4f}  (2/4, by hand)          OK")
    print(f"  f1        = {f1(cm):.4f}  (harmonic mean of equals) OK")
    print(f"  IoU       = {iou(cm):.4f}  (2/6, by hand)          OK")

    # The algebraic relationship between IoU and F1 must hold.
    f1_value, iou_value = f1(cm), iou(cm)
    assert abs(iou_value - f1_value / (2 - f1_value)) < 1e-12
    print(f"  IoU == F1/(2-F1) identity holds                        OK")

    # The imbalance trap, demonstrated at OSCD's real change rate.
    print("\n" + "-" * 72)
    print("the accuracy trap at OSCD's measured 3.22% change rate")
    print("-" * 72)
    n_total = 100_000
    n_changed = 3_220
    lazy_truth = np.zeros(n_total, dtype=bool)
    lazy_truth[:n_changed] = True
    lazy_prediction = np.zeros(n_total, dtype=bool)   # "nothing ever changes"

    lazy_cm = confusion_matrix(lazy_prediction, lazy_truth)
    print(f"  a detector that always predicts 'no change':")
    print(f"    accuracy (diagnostic only) = {accuracy_diagnostic_only(lazy_cm):.4f}  <- looks great")
    print(f"    recall                     = {recall(lazy_cm):.4f}  <- found nothing")
    print(f"    precision                  = {precision(lazy_cm)}  <- never fired, undefined")
    print(f"    f1                         = {f1(lazy_cm):.4f}")
    print(f"    IoU                        = {iou(lazy_cm):.4f}  <- correctly damning")
    assert accuracy_diagnostic_only(lazy_cm) > 0.96
    assert recall(lazy_cm) == 0.0
    assert np.isnan(precision(lazy_cm)), "precision must be NaN when nothing was predicted"
    assert iou(lazy_cm) == 0.0
    print("\n  accuracy > 0.96 while IoU == 0.0 -- the trap reproduced.        OK")

    # Degenerate cases must return NaN, not a fabricated 0.0.
    print("\n" + "-" * 72)
    print("degenerate cases")
    print("-" * 72)
    empty_truth = np.zeros((4, 4), dtype=bool)
    empty_prediction = np.zeros((4, 4), dtype=bool)
    empty_cm = confusion_matrix(empty_prediction, empty_truth)
    assert np.isnan(recall(empty_cm)), "no truth positives -> recall undefined"
    assert np.isnan(precision(empty_cm)), "no predictions -> precision undefined"
    assert np.isnan(iou(empty_cm)), "empty union -> IoU undefined"
    print("  no change in truth and none predicted -> precision/recall/IoU all NaN  OK")

    # A perfect prediction.
    perfect_cm = confusion_matrix(truth_mask, truth_mask)
    assert precision(perfect_cm) == 1.0 and recall(perfect_cm) == 1.0
    assert f1(perfect_cm) == 1.0 and iou(perfect_cm) == 1.0
    print("  perfect prediction -> precision/recall/F1/IoU all 1.0                  OK")

    # Pooling must be additive.
    pooled = pool([cm, cm, cm])
    assert pooled.tp == 3 * cm.tp and pooled.tn == 3 * cm.tn
    print("  pooling three identical matrices triples every count                   OK")

    # Shape mismatch must raise -- the (1,H,W) vs (H,W) trap.
    try:
        confusion_matrix(np.zeros((1, 4, 4), dtype=bool), truth_mask)
    except ValueError:
        print("  (1,H,W) vs (H,W) shape mismatch correctly raised ValueError            OK")
    else:
        raise AssertionError("shape mismatch should have raised")

    print("\n" + "=" * 72)
    print("all self-checks passed")
    print("=" * 72)
