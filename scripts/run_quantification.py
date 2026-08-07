"""E020: quantification -- estimate each test scene's change rate without its labels.

Why this experiment exists
--------------------------
E012 established that supplying a scene's TRUE change rate to `percentile_threshold` reaches
**98.2% of the achievable F1** on the 10 held-out pairs, and that a least-squares regression of
log rate on label-free scene features fails to supply it: predictions span 0.84%-2.56% against a
truth spanning 0.44%-9.92%, Spearman rho +0.5515 with dead magnitudes. The project logged this as
"calibrated label-free change-rate prediction" and left it open.

Review finding `RD-20260729-14` and the research collaborator both named the task: this is
**quantification** (equivalently prior-shift or label-shift estimation), and the failure mode is
its textbook one. Classify and Count is biased toward the prevalence its threshold was calibrated
at, and the bias is exactly the detector's imperfection. This experiment implements the two
classical corrections and asks whether they beat the regression.

The analytic point, which matters more than the horse race
----------------------------------------------------------
A detector with true-positive rate `tpr` and false-positive rate `fpr`, applied to a scene of true
prevalence `p`, flags a fraction `c = p*tpr + (1-p)*fpr`. That is affine in `p` with slope
`tpr - fpr`, and for any imperfect detector the slope is below 1. So the observed count does not
merely contain noise -- it is **systematically compressed toward the calibration rate by a known
factor**. E012's collapsed output range is that factor, and this experiment predicts its size in
advance rather than rediscovering it. Adjusted Count divides it back out.

Estimators compared, all label-free on the scene being estimated
----------------------------------------------------------------
  source_pooled_rate  the source split's own change rate, ignoring the target scene entirely.
                      This is E012's `fixed_train_percentile` written as a rate estimate, and it
                      is included so that ONE selection protocol can rank the baseline and the
                      quantifiers together rather than comparing differently-selected strategies.
  cc_at_youden        Classify and Count at the max-separation threshold      (biased baseline)
  acc_at_youden       Adjusted Count there -- the minimum-variance choice
  acc_at_deployed     Adjusted Count at E012's deployed 97.5 percentile cutoff
  median_sweep        Adjusted Count at every threshold, median of the survivors
  oracle_rate         the scene's true rate                                  (BOUND, not a result)

Run in two score units, because the first arm failed and the reason was structural
---------------------------------------------------------------------------------
  raw        `absdiff_corrected` in digital numbers
  robust_z   the same score standardised by each scene's own median and MAD -- label-free

The `raw` arm was written first and ran first. It failed badly, and the diagnosis was that a cutoff
of 3162 DN means something different in every city, so the class-conditional distributions the
estimator assumes are stable are not. `robust_z` tests that diagnosis. Because trying it was
prompted by a test-split failure, the choice between the two is re-made by leave-one-city-out on
train alone, where the test split gets no vote. See predictions P9-P12.

Three structural choices, all load-bearing
------------------------------------------
1. **Thresholds are fixed in absolute score units**, transferred from pooled train. A per-scene
   percentile threshold flags a constant fraction of every scene by construction, so its count
   carries zero information about that scene's prevalence -- Classify and Count is not merely
   biased there, it is degenerate. This is measured below rather than asserted.
2. **The threshold used to estimate the rate is not the threshold used to draw the map.** Rate
   estimation wants the threshold that maximises `tpr - fpr` (Youden's J), because that minimises
   the `1/(tpr - fpr)` error amplification. The map still gets its own cutoff, set from the
   estimated rate.
3. **Selection happens on train, for the transform and the strategy alike.** E012 learned this the
   hard way: its `otsu` strategy scored 0.26548 on test and was the WORST strategy on train, so an
   honest protocol never picks it. Any strategy that beats the train-selected one on test is
   recorded here as a HINDSIGHT number, in that word.

Sources, verified against primary text before implementing -- see EXPERIMENT_LOG E020 for what was
checked and what the collaborator's summary got wrong.

Usage
-----
    .venv/bin/python scripts/run_quantification.py

Writes `artifacts/16_quantification_record.json`. CPU only, no training, under two minutes.

Author: autonomous research run
Date: 2026-07-29
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from torchgeo.datasets import OSCD

from remsense.changedet import (
    adjusted_count,
    adjusted_count_variance,
    apply_threshold,
    compute_score,
    median_sweep,
    percentile_threshold,
)
from remsense.metrics import all_metrics

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
OSCD_ROOT = PROJECT_ROOT / "data" / "oscd"
IMAGES_ROOT = OSCD_ROOT / "Onera Satellite Change Detection dataset - Images"

SCORER = "absdiff_corrected"           # E005's best honest scorer, so E012 is the comparison
DEPLOYED_PERCENTILE = 97.5             # E012's `fixed_train_percentile`, tuned on train
GRID_PERCENTILES = np.linspace(50.0, 99.95, 80)
MIN_SEPARATION = 0.25                  # Forman's Median Sweep guard

ESTIMATOR_NAMES = (
    "source_pooled_rate",     # the non-adaptive transferred prior, i.e. E012's honest baseline
    "cc_at_youden",
    "acc_at_youden",
    "acc_at_deployed",
    "median_sweep",
    "oracle_rate",            # BOUND, not a result
)


def pooled_change_rate(pairs: list[dict]) -> float:
    """The pooled change rate of a labelled split -- the prior a non-adaptive strategy transfers.

    Expressing E012's `fixed_train_percentile` this way puts it in the same framework as the
    quantifiers: it is the trivial estimator that ignores the target scene entirely. That matters
    because it lets one selection protocol rank all of them, instead of comparing a strategy
    against a differently-selected strategy.
    """
    positive = sum(p["sorted"]["raw"]["positive"].size for p in pairs)
    total = positive + sum(p["sorted"]["raw"]["negative"].size for p in pairs)
    return positive / total

# E012's numbers, quoted so this script never recomputes them inconsistently.
E012 = {
    "source": "artifacts/12_a3_adaptive_record.json",
    "regression_spearman_rho": 0.5515,
    "regression_rate_span": [0.00843, 0.02560],
    "truth_rate_span": [0.00444, 0.09922],
    "f1_fixed_train_percentile": 0.23708,
    "f1_predicted_rate": 0.21384,
    "f1_oracle_rate": 0.30790,
    "f1_ceiling_oracle_bestf1": 0.31360,
}

# ----------------------------------------------------------------------------------------------
# PRE-REGISTERED PREDICTIONS -- written before the script was first executed, per D-19.
# Numbered so the record can score each one individually, including the ones that fail.
# ----------------------------------------------------------------------------------------------
PRE_REGISTERED = {
    "P1_slope_at_deployed": (
        "The slope tpr - fpr at the deployed 97.5 percentile cutoff is small, 0.15 to 0.25, "
        "because E012 measured recall 0.217 there. At the Youden-J threshold it is larger, "
        "0.25 to 0.45. Neither is close to 1, so amplification is 4x to 7x either way."
    ),
    "P2_sampling_error_is_negligible": (
        "The analytic standard error from Kuha and Skinner's variance is below 0.003 for every "
        "test scene, because each contributes of order 100k+ pixels and n sits in the "
        "denominator. CONSEQUENCE, and this is the falsifiable part: any rate error above about "
        "0.01 cannot be sampling noise, so it must be bias from tpr/fpr failing to transfer. "
        "This converts 'the estimator is too noisy at n=10 scenes' from a hypothesis into a "
        "claim that can be dismissed analytically."
    ),
    "P3_cc_span_explains_E012": (
        "Classify and Count's span across the 10 test scenes will be roughly slope x truth span "
        "= 0.20 x 0.0948 = 0.019, and E012's regression span was 0.0172. Prediction: the two "
        "agree within a factor of 2. If they do, the same compression explains BOTH failures, "
        "and E012's collapse was never specifically about least squares."
    ),
    "P4_acc_restores_the_span": (
        "Adjusted Count's span will be within a factor of 1.5 of the truth span 0.0948, because "
        "inverting the affine map is exact in expectation. Restoring the span is not the same as "
        "being accurate: the estimates may be correctly scaled and still individually wrong."
    ),
    "P5_slope_is_estimated_on_sand": (
        "Leave-one-city-out slope at the Youden threshold varies by more than 2x across the 14 "
        "train cities, because a changed pixel in Dubai is desert-to-concrete and in Paris is "
        "concrete-to-concrete. That is covariate shift inside the label-shift assumption, and it "
        "is the most likely reason this fails."
    ),
    "P6_some_estimates_leave_the_unit_interval": (
        "At least 1 of the 10 raw Adjusted Count estimates falls outside [0, 1] before clipping, "
        "most likely valencia at a true rate of 0.44%."
    ),
    "P7_rate_accuracy_beats_the_regression": (
        "Median Sweep's mean absolute error on rate beats the E012 regression's. Confidence "
        "65/35 -- the regression's magnitudes were dead, so this is a low bar."
    ),
    "P8_downstream_f1_is_the_hard_one": (
        "Fed back into percentile_threshold, Median Sweep lands between 0.214 (the regression) "
        "and 0.279 on mean test F1. Whether it beats the 0.23708 honest baseline is close to a "
        "coin flip, 50/50: thresholding cares about getting the ORDER of scene rates right, and "
        "the regression already had Spearman +0.55, so a correctly scaled but mis-ordered "
        "estimate buys nothing. NOTE: no outcome here rescues P2 -- if F1 does not improve, the "
        "reason must be named, not left as 'too noisy'."
    ),
    # P9 and P10 were added after the `raw` arm ran and before the `robust_z` arm existed. The
    # raw arm falsified P3, P4, P7 and P8 outright, and the reason looked structural rather than
    # incidental: `absdiff_corrected` is in DN, so a cutoff fixed in DN means something different
    # in every city. These two predictions test that diagnosis instead of restating it.
    "P9_scale_is_the_cause_not_the_estimator": (
        "ADDED AFTER THE RAW ARM RAN, BEFORE THE robust_z ARM RAN. If the raw arm failed because "
        "the score is not on a common scale across scenes, then standardising each scene by its "
        "own median and MAD -- label-free, and the same statistic E012's mad_kappa used -- should "
        "largely repair it. Specifically: Spearman rho between the observed positive rate and "
        "true prevalence rises above +0.40 (raw arm: -0.151), and Adjusted Count's rate MAE falls "
        "below 0.05 (raw arm: 0.216). If both fail, the label-shift assumption is violated for a "
        "deeper reason than scale and quantification is simply the wrong tool for this scorer."
    ),
    "P10_repairing_the_scale_still_will_not_beat_the_baseline": (
        "ADDED AT THE SAME TIME AS P9. Even if P9 holds, mean test F1 stays at or below the "
        "0.23708 honest baseline. Confidence 60/40. E012 already showed the shape of this: its "
        "regression reached Spearman +0.55 on rate and still scored only 0.21384, because "
        "thresholding needs the rate right per scene and a rank-correct estimate is not that."
    ),
    "P12_landmine_15_fires_again_and_the_win_does_not_survive": (
        "ADDED AFTER THE robust_z ARM RAN, AT THE SAME TIME AS P11. E012's honest protocol picked "
        "its strategy on train and got fixed_train_percentile (test F1 0.23708); otsu's 0.26548 "
        "was a hindsight number, because otsu was the WORST strategy on train. Median Sweep is now "
        "in exactly that position, so it must face the same gate. To compare like with like, the "
        "non-adaptive transferred prior is added as a quantifier of its own -- source_pooled_rate, "
        "the source split's own change rate, which is what fixed_train_percentile is when written "
        "as a rate estimate -- and every strategy is selected by leave-one-city-out on train. "
        "PREDICTION: source_pooled_rate beats median_sweep on leave-one-city-out train rate MAE, "
        "because train pools to 2.30% and the held-out train city is drawn from that same "
        "distribution, so the non-adaptive prior is nearly correct there by construction. "
        "Confidence 70/30. If it holds, the honest protocol still declines Median Sweep and its "
        "0.26659 is a hindsight number -- landmine 15 firing for the third time in this project, "
        "and the finding is about the protocol, not about the estimator."
    ),
    "P11_the_transform_choice_must_survive_train_only_selection": (
        "ADDED AFTER THE robust_z ARM RAN, BEFORE THE LEAVE-ONE-CITY-OUT BLOCK EXISTED. The "
        "robust_z arm beat the baseline, which means P10 was wrong AND that choosing robust_z is "
        "now a selection event on the test split -- exactly landmine 15's trap, and it does not "
        "stop being one because the outcome was pre-registered as a loss. So the choice has to be "
        "re-made using train only: calibrate on 13 train cities, quantify the 14th, repeat. "
        "PREDICTION: robust_z beats raw on leave-one-city-out train rate MAE by more than 3x, "
        "because the argument for it -- a cutoff in DN means something different in every city -- "
        "is a property of the scorer's units and has nothing to do with which cities are in test. "
        "If robust_z wins on train, the test result is a result. If it does not, the test result "
        "is a selection artefact and must be reported as one."
    ),
}


def city_of(entry: dict) -> str:
    return str(entry["images1"][0]).split("Images" + os.sep)[1].split(os.sep)[0]


def read_elapsed_days(city: str) -> float:
    path = IMAGES_ROOT / city / "dates.txt"
    values: dict[str, dt.date] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        key, _, raw = line.partition(":")
        values[key.strip()] = dt.datetime.strptime(raw.strip(), "%Y%m%d").date()
    return float(abs((values["date_2"] - values["date_1"]).days))


def robust_z(score: np.ndarray) -> np.ndarray:
    """Standardise a score by its own scene's median and MAD -- label-free, per scene.

    `absdiff_corrected` is in digital numbers, so a cutoff of 3162 DN means something different in
    Norcia than in Milano. Median and MAD are dominated by unchanged pixels (change is 3.22% of
    OSCD), so they measure the scene's nuisance scale without reading any label. This is the same
    statistic E012's `mad_kappa` strategy used, applied to a different purpose: making the score
    comparable ACROSS scenes rather than thresholding within one.
    """
    finite = score[np.isfinite(score)]
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    return (score - median) / max(mad, 1e-6)


SCORE_TRANSFORMS = {
    "raw": lambda score: score,
    "robust_z": robust_z,
}


def load_pairs(split: str) -> list[dict]:
    """Load a split and pre-sort each scene's scores, split by class where labels are allowed.

    Sorting up front turns every threshold query into a `searchsorted`, so an 80-threshold sweep
    over 24 scenes costs one sort per scene rather than 80 passes. Every transform is sorted
    separately because a threshold grid lives in the units of one specific transform.
    """
    dataset = OSCD(root=str(OSCD_ROOT), split=split, download=False)
    pairs = []
    for index in range(len(dataset)):
        sample = dataset[index]
        date1 = sample["image"][0].numpy().astype(np.float32)
        date2 = sample["image"][1].numpy().astype(np.float32)
        mask = sample["mask"][0].numpy().astype(bool)
        score = compute_score(SCORER, date1, date2)
        finite = np.isfinite(score)
        pair = {
            "city": city_of(dataset.files[index]),
            "split": split,
            "score": score,
            "mask": mask,
            "true_rate": float(mask.mean()),
            "n_finite": int(finite.sum()),
            "elapsed_days": read_elapsed_days(city_of(dataset.files[index])),
            "sorted": {},
        }
        for name, transform in SCORE_TRANSFORMS.items():
            transformed = transform(score)
            flat_score = transformed[finite].astype(np.float64)
            flat_mask = mask[finite]
            pair["sorted"][name] = {
                "all": np.sort(flat_score),
                "positive": np.sort(flat_score[flat_mask]),
                "negative": np.sort(flat_score[~flat_mask]),
            }
        pairs.append(pair)
    return pairs


def exceedance(sorted_values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Fraction of `sorted_values` strictly greater than each threshold.

    `side="right"` is what makes this strict, matching `apply_threshold`'s `score > cutoff`.
    Getting that side wrong would silently shift every rate by the mass sitting exactly on the
    threshold, which for quantised DN values is not negligible.
    """
    if sorted_values.size == 0:
        return np.full(thresholds.shape, np.nan)
    above = sorted_values.size - np.searchsorted(sorted_values, thresholds, side="right")
    return above / sorted_values.size


def pooled_rates(pairs: list[dict], transform: str, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pooled tpr(t) and fpr(t) over a labelled split, weighting scenes by their pixel counts.

    Pooled rather than mean-per-scene because these feed an estimator applied pixel-wise, and
    landmine 16's convention is that the aggregation must be stated: this is POOLED.
    """
    true_positive = np.zeros(thresholds.shape)
    false_positive = np.zeros(thresholds.shape)
    n_positive = n_negative = 0
    for pair in pairs:
        sorted_pair = pair["sorted"][transform]
        true_positive += exceedance(sorted_pair["positive"], thresholds) * sorted_pair["positive"].size
        false_positive += exceedance(sorted_pair["negative"], thresholds) * sorted_pair["negative"].size
        n_positive += sorted_pair["positive"].size
        n_negative += sorted_pair["negative"].size
    return true_positive / n_positive, false_positive / n_negative




def run_arm(transform: str, train_pairs: list[dict], test_pairs: list[dict]) -> dict:
    """Calibrate on the labelled train split, then quantify each test scene, in one score's units.

    Everything that touches a test label here is confined to the `label_shift_assumption_check`
    block and to scoring the estimates afterwards. Nothing a label touches feeds an estimate.
    """
    pooled_train_score = np.concatenate([p["sorted"][transform]["all"] for p in train_pairs])
    thresholds = np.percentile(pooled_train_score, GRID_PERCENTILES)
    deployed_cutoff = float(np.percentile(pooled_train_score, DEPLOYED_PERCENTILE))

    train_tpr, train_fpr = pooled_rates(train_pairs, transform, thresholds)
    separation = train_tpr - train_fpr
    youden_index = int(np.argmax(separation))
    youden_cutoff = float(thresholds[youden_index])
    youden_tpr = float(train_tpr[youden_index])
    youden_fpr = float(train_fpr[youden_index])
    youden_slope = float(separation[youden_index])

    deployed_tpr_array, deployed_fpr_array = pooled_rates(
        train_pairs, transform, np.array([deployed_cutoff])
    )
    deployed_tpr, deployed_fpr = float(deployed_tpr_array[0]), float(deployed_fpr_array[0])

    LOGGER.info("[%s] Youden-J at %.4f: tpr %.4f fpr %.4f slope %.4f (amplification %.2fx)",
                transform, youden_cutoff, youden_tpr, youden_fpr, youden_slope, 1.0 / youden_slope)

    # P5: how stable is the slope across source cities? A slope estimated on 14 cities and applied
    # to a 15th is only meaningful if the 14 agree.
    single_city_slopes = {}
    for pair in train_pairs:
        one_tpr, one_fpr = pooled_rates([pair], transform, np.array([youden_cutoff]))
        single_city_slopes[pair["city"]] = float(one_tpr[0] - one_fpr[0])

    # The assumption Adjusted Count runs on, checked directly. USES TEST LABELS -- diagnostic only,
    # never fed to an estimator. Label shift says P(score | class) is the same in every scene, so
    # tpr and fpr at a fixed cutoff should be constant across test cities. Measure whether they are.
    test_tpr_by_city, test_fpr_by_city = {}, {}
    for pair in test_pairs:
        one_tpr, one_fpr = pooled_rates([pair], transform, np.array([youden_cutoff]))
        test_tpr_by_city[pair["city"]] = float(one_tpr[0])
        test_fpr_by_city[pair["city"]] = float(one_fpr[0])

    source_pooled_rate = pooled_change_rate(train_pairs)
    per_city: dict[str, dict] = {}
    for pair in test_pairs:
        sorted_all = pair["sorted"][transform]["all"]
        observed = exceedance(sorted_all, thresholds)
        observed_deployed = float(exceedance(sorted_all, np.array([deployed_cutoff]))[0])
        sweep = median_sweep(observed, train_tpr, train_fpr, min_separation=MIN_SEPARATION)
        raw_youden = (float(observed[youden_index]) - youden_fpr) / youden_slope
        estimates = {
            "source_pooled_rate": source_pooled_rate,
            "cc_at_youden": float(observed[youden_index]),
            "acc_at_youden": adjusted_count(float(observed[youden_index]), youden_tpr, youden_fpr),
            "acc_at_deployed": adjusted_count(observed_deployed, deployed_tpr, deployed_fpr),
            "median_sweep": float(sweep["estimate"]),
            "oracle_rate": pair["true_rate"],
        }
        per_city[pair["city"]] = {
            "true_rate": pair["true_rate"],
            "n_finite_px": pair["n_finite"],
            "observed_rate_at_youden": float(observed[youden_index]),
            "observed_rate_at_deployed": observed_deployed,
            "raw_acc_at_youden_before_clipping": round(float(raw_youden), 5),
            "acc_left_unit_interval": bool(raw_youden < 0.0 or raw_youden > 1.0),
            "median_sweep_thresholds_used": int(sweep["n_thresholds_used"]),
            "analytic_standard_error": round(float(np.sqrt(adjusted_count_variance(
                estimates["acc_at_youden"], youden_tpr, youden_fpr, pair["n_finite"],
            ))), 6),
            "test_tpr_at_youden_DIAGNOSTIC": round(test_tpr_by_city[pair["city"]], 5),
            "test_fpr_at_youden_DIAGNOSTIC": round(test_fpr_by_city[pair["city"]], 5),
            "estimates": {k: round(v, 6) for k, v in estimates.items()},
        }

    truth = np.array([per_city[p["city"]]["true_rate"] for p in test_pairs])
    results: dict[str, dict] = {}
    for name in ESTIMATOR_NAMES:
        predicted = np.array([per_city[p["city"]]["estimates"][name] for p in test_pairs])
        f1_values, per_pair_f1 = [], {}
        for pair, rate in zip(test_pairs, predicted):
            # Feed the estimate back in as a prior, exactly as E012's oracle_rate strategy does.
            # The MAP is always drawn on the raw score: a monotone transform cannot change which
            # pixels a percentile selects, so F1 here depends on the estimated rate and nothing else.
            safe_rate = float(min(max(rate, 1e-6), 0.5))
            cutoff = percentile_threshold(pair["score"], 100.0 * (1.0 - safe_rate))
            metrics = all_metrics(apply_threshold(pair["score"], cutoff), pair["mask"])
            f1_values.append(metrics["f1"])
            per_pair_f1[pair["city"]] = round(metrics["f1"], 5)
        # A non-adaptive estimator is constant across scenes, so its rank correlation is undefined
        # rather than zero. Recording it as null keeps the artifact valid JSON -- `float("nan")`
        # serialises to the bare token NaN, which json.dumps emits and strict parsers reject.
        if float(predicted.max() - predicted.min()) == 0.0:
            rho, rho_p = None, None
        else:
            rho_value, rho_p_value = spearmanr(predicted, truth)
            rho, rho_p = round(float(rho_value), 4), round(float(rho_p_value), 5)
        results[name] = {
            "kind": "ORACLE" if name == "oracle_rate" else "label-free",
            "rate_mae": round(float(np.mean(np.abs(predicted - truth))), 6),
            "rate_span": [round(float(predicted.min()), 6), round(float(predicted.max()), 6)],
            "rate_span_width": round(float(predicted.max() - predicted.min()), 6),
            "spearman_rho_vs_truth": rho,
            "spearman_p": rho_p,
            "spearman_undefined_because_constant": rho is None,
            "f1_mean": round(float(np.mean(f1_values)), 5),
            "f1_std": round(float(np.std(f1_values)), 5),
            "pct_of_ceiling": round(
                100.0 * float(np.mean(f1_values)) / E012["f1_ceiling_oracle_bestf1"], 2
            ),
            "per_pair_f1": per_pair_f1,
        }
        LOGGER.info("[%s] %-16s rate MAE %.5f  span %.5f  rho %s  F1 %.5f",
                    transform, name, results[name]["rate_mae"], results[name]["rate_span_width"],
                    rho if rho is None else f"{rho:+.3f}", results[name]["f1_mean"])

    truth_span = float(truth.max() - truth.min())
    cc_span = results["cc_at_youden"]["rate_span_width"]
    predicted_cc_span = youden_slope * truth_span
    observed_rates = [per_city[p["city"]]["observed_rate_at_youden"] for p in test_pairs]
    count_rho, count_rho_p = spearmanr(observed_rates, truth)

    return {
        "transform": transform,
        "source_calibration": {
            "youden_cutoff": round(youden_cutoff, 4),
            "youden_percentile_of_train": round(float(GRID_PERCENTILES[youden_index]), 3),
            "youden_tpr": round(youden_tpr, 5),
            "youden_fpr": round(youden_fpr, 5),
            "youden_slope": round(youden_slope, 5),
            "youden_amplification": round(1.0 / youden_slope, 3),
            "deployed_cutoff": round(deployed_cutoff, 4),
            "deployed_tpr": round(deployed_tpr, 5),
            "deployed_fpr": round(deployed_fpr, 5),
            "deployed_slope": round(deployed_tpr - deployed_fpr, 5),
            "deployed_amplification": round(1.0 / (deployed_tpr - deployed_fpr), 3),
            "single_city_slope": {k: round(v, 5) for k, v in single_city_slopes.items()},
            "single_city_slope_ratio_max_over_min": round(
                max(single_city_slopes.values()) / min(single_city_slopes.values()), 3
            ),
        },
        "label_shift_assumption_check": {
            "what_it_assumes": (
                "P(score | class) identical in every scene, so tpr and fpr at a fixed cutoff are "
                "constants. Measured on the 10 test scenes at the Youden cutoff. USES TEST LABELS "
                "as a diagnostic; no estimate above was formed from them."
            ),
            "test_tpr_at_youden": {k: round(v, 5) for k, v in test_tpr_by_city.items()},
            "test_fpr_at_youden": {k: round(v, 5) for k, v in test_fpr_by_city.items()},
            "train_pooled_tpr": round(youden_tpr, 5),
            "train_pooled_fpr": round(youden_fpr, 5),
            "test_fpr_span": [
                round(min(test_fpr_by_city.values()), 5), round(max(test_fpr_by_city.values()), 5),
            ],
            "test_fpr_ratio_max_over_min": round(
                max(test_fpr_by_city.values()) / max(min(test_fpr_by_city.values()), 1e-9), 2
            ),
            "test_tpr_span": [
                round(min(test_tpr_by_city.values()), 5), round(max(test_tpr_by_city.values()), 5),
            ],
        },
        "analytic_account_of_the_count_span": {
            "truth_span_width": round(truth_span, 6),
            "slope_at_youden": round(youden_slope, 5),
            "predicted_cc_span_slope_times_truth_span": round(predicted_cc_span, 6),
            "measured_cc_span": round(cc_span, 6),
            "ratio_measured_over_predicted": round(cc_span / predicted_cc_span, 4),
            "E012_regression_span_width": round(
                E012["regression_rate_span"][1] - E012["regression_rate_span"][0], 6
            ),
            "count_vs_truth_spearman_rho": round(float(count_rho), 4),
            "count_vs_truth_spearman_p": round(float(count_rho_p), 5),
            "note": (
                "The predicted span uses the slope alone and no test measurement. If the measured "
                "span exceeds it, the affine count model itself is wrong, which means the label "
                "shift assumption is violated rather than merely noisy."
            ),
        },
        "n_estimates_outside_unit_interval": sum(
            1 for v in per_city.values() if v["acc_left_unit_interval"]
        ),
        "max_analytic_standard_error": round(
            max(v["analytic_standard_error"] for v in per_city.values()), 6
        ),
        "results": results,
        "per_city": per_city,
    }


def leave_one_city_out_on_train(transform: str, train_pairs: list[dict]) -> dict:
    """Re-make the transform choice using the train split only, per landmine 15.

    `robust_z` was tried because the `raw` arm failed on test, which makes preferring it a
    selection event on the test split however sound the reasoning was. This re-runs the same
    estimator with each train city held out as the target, so the comparison between transforms can
    be settled without the test split having a vote.

    Rate MAE is the selection metric rather than F1, because it measures the estimator directly and
    does not inherit the thresholding step's own variance.
    """
    absolute_errors: dict[str, list[float]] = {name: [] for name in ESTIMATOR_NAMES}
    f1_values: dict[str, list[float]] = {name: [] for name in ESTIMATOR_NAMES}
    for held_out in train_pairs:
        source = [p for p in train_pairs if p["city"] != held_out["city"]]
        pooled = np.concatenate([p["sorted"][transform]["all"] for p in source])
        thresholds = np.percentile(pooled, GRID_PERCENTILES)
        deployed_cutoff = float(np.percentile(pooled, DEPLOYED_PERCENTILE))
        tpr, fpr = pooled_rates(source, transform, thresholds)
        youden = int(np.argmax(tpr - fpr))
        deployed_tpr, deployed_fpr = pooled_rates(source, transform, np.array([deployed_cutoff]))

        sorted_all = held_out["sorted"][transform]["all"]
        observed = exceedance(sorted_all, thresholds)
        observed_deployed = float(exceedance(sorted_all, np.array([deployed_cutoff]))[0])
        sweep = median_sweep(observed, tpr, fpr, min_separation=MIN_SEPARATION)
        estimates = {
            "source_pooled_rate": pooled_change_rate(source),
            "cc_at_youden": float(observed[youden]),
            "acc_at_youden": adjusted_count(
                float(observed[youden]), float(tpr[youden]), float(fpr[youden])
            ),
            "acc_at_deployed": adjusted_count(
                observed_deployed, float(deployed_tpr[0]), float(deployed_fpr[0])
            ),
            "median_sweep": float(sweep["estimate"]),
            "oracle_rate": held_out["true_rate"],
        }
        for name, estimate in estimates.items():
            absolute_errors[name].append(abs(estimate - held_out["true_rate"]))
            safe_rate = float(min(max(estimate, 1e-6), 0.5))
            cutoff = percentile_threshold(held_out["score"], 100.0 * (1.0 - safe_rate))
            metrics = all_metrics(apply_threshold(held_out["score"], cutoff), held_out["mask"])
            f1_values[name].append(metrics["f1"])

    return {
        "protocol": "leave-one-city-out over the 14 train pairs; the test split has no vote",
        "selection_metric": "rate_mae",
        "rate_mae": {name: round(float(np.mean(v)), 6) for name, v in absolute_errors.items()},
        "f1_mean": {name: round(float(np.mean(v)), 5) for name, v in f1_values.items()},
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()

    LOGGER.info("loading OSCD, scorer %s", SCORER)
    train_pairs = load_pairs("train")
    test_pairs = load_pairs("test")
    LOGGER.info("train %d pairs, test %d pairs", len(train_pairs), len(test_pairs))

    # Settle the transform choice on train BEFORE reading any test result, so the ordering of this
    # function matches the ordering the protocol requires.
    train_selection = {
        name: leave_one_city_out_on_train(name, train_pairs) for name in SCORE_TRANSFORMS
    }
    for name, block in train_selection.items():
        LOGGER.info("[train LOCO %s] median_sweep rate MAE %.5f, F1 %.5f",
                    name, block["rate_mae"]["median_sweep"], block["f1_mean"]["median_sweep"])
    selected_transform = min(
        SCORE_TRANSFORMS, key=lambda name: train_selection[name]["rate_mae"]["median_sweep"]
    )
    LOGGER.info("transform selected on TRAIN only: %s", selected_transform)

    # And the strategy itself, by the same protocol. Oracles are excluded from selection because
    # they are bounds, not candidates.
    candidates = [name for name in ESTIMATOR_NAMES if name != "oracle_rate"]
    selected_strategy = min(
        candidates, key=lambda name: train_selection[selected_transform]["rate_mae"][name]
    )
    LOGGER.info("strategy selected on TRAIN only: %s (train LOCO rate MAE %.5f)",
                selected_strategy, train_selection[selected_transform]["rate_mae"][selected_strategy])

    arms = {name: run_arm(name, train_pairs, test_pairs) for name in SCORE_TRANSFORMS}

    # The degeneracy claim from the docstring, measured rather than asserted. Transform-independent,
    # because a percentile of a monotone transform selects the same pixels.
    percentile_observed = [
        float(np.mean(pair["score"] > percentile_threshold(pair["score"], DEPLOYED_PERCENTILE)))
        for pair in test_pairs
    ]

    # E012's regression MAE, recomputed from its own artifact rather than quoted, so the
    # like-for-like comparison cannot drift from the record it came from.
    e012_record = json.loads((ARTIFACTS / "12_a3_adaptive_record.json").read_text())
    e012_per_city = e012_record["rate_prediction_on_test"]["per_city"]
    regression_rate_mae = round(float(np.mean([
        abs(v["predicted"] - v["true"]) for v in e012_per_city.values()
    ])), 6)
    LOGGER.info("E012 regression rate MAE, recomputed from its artifact: %.5f", regression_rate_mae)

    record = {
        "script": "scripts/run_quantification.py",
        "experiment_id": "E020",
        "review_finding": "RD-20260729-14",
        "date_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "question": (
            "Does classical quantification (Adjusted Count, Median Sweep) supply the calibrated "
            "label-free change rate that E012's regression could not?"
        ),
        "pre_registered_predictions": PRE_REGISTERED,
        "methodology": {
            "scorer": SCORER,
            "source_split": "14 train pairs, labelled",
            "target_split": "10 test pairs; labels used only to score estimates and in the "
                            "explicitly marked label_shift_assumption_check",
            "score_transforms": list(SCORE_TRANSFORMS),
            "threshold_units": "absolute, in each transform's own units, from pooled train percentiles",
            "grid_percentiles": [float(GRID_PERCENTILES[0]), float(GRID_PERCENTILES[-1])],
            "grid_size": int(GRID_PERCENTILES.size),
            "rate_aggregation": "POOLED over pixels, not mean-per-scene",
            "min_separation": MIN_SEPARATION,
            "metric_type": "PIXEL-counting, whole-image",
            "data_provenance": "real",
            "oracle_strategies_are_bounds_not_results": True,
        },
        "percentile_threshold_is_degenerate_for_quantification": {
            "observed_positive_rate_per_test_scene": [round(v, 6) for v in percentile_observed],
            "span_width": float(f"{max(percentile_observed) - min(percentile_observed):.3g}"),
            "note": (
                "A per-scene percentile flags the same fraction of every scene by construction, so "
                "its count carries no information about prevalence. This is why quantification "
                "needs a cutoff fixed in score units, and it is measured here rather than assumed."
            ),
        },
        "honest_protocol": {
            "rule": (
                "Nothing may be chosen using the test split -- which applies to choosing a score "
                "transform and a strategy, not only to tuning one. Selection is leave-one-city-out "
                "on the 14 train pairs, by rate MAE. Anything better on test than the selected "
                "strategy is a HINDSIGHT number and is labelled as such."
            ),
            "transform_selected_on_train_only": selected_transform,
            "strategy_selected_on_train_only": selected_strategy,
            "its_test_f1": arms[selected_transform]["results"][selected_strategy]["f1_mean"],
            "best_on_test_hindsight": max(
                (name for name in ESTIMATOR_NAMES if name != "oracle_rate"),
                key=lambda name: arms[selected_transform]["results"][name]["f1_mean"],
            ),
            "best_on_test_hindsight_f1": max(
                arms[selected_transform]["results"][name]["f1_mean"]
                for name in ESTIMATOR_NAMES if name != "oracle_rate"
            ),
            "E012_honest_baseline_f1": E012["f1_fixed_train_percentile"],
            "E012_ceiling_f1": E012["f1_ceiling_oracle_bestf1"],
        },
        "train_leave_one_city_out_selection": train_selection,
        "arms": arms,
        "comparison_to_E012": dict(E012, regression_rate_mae=regression_rate_mae),
        "seconds": round(time.time() - started, 1),
    }

    output = ARTIFACTS / "16_quantification_record.json"
    output.write_text(json.dumps(record, indent=2))
    LOGGER.info("wrote %s in %.1f s", output, record["seconds"])


if __name__ == "__main__":
    main()
