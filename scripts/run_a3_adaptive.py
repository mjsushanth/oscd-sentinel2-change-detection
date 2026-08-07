"""Ablation A3: can adaptive per-scene thresholding recover the 24.2% threshold-transfer loss?

Why this experiment exists
--------------------------
E005 measured that the best classical scorer reaches F1 0.2371 with a percentile tuned on train, but
0.3136 with a per-pair oracle threshold -- so **24.2% of achievable F1 is lost purely to choosing a
cutoff blind**. That is the largest measured, unaddressed loss in the project.

E011 then showed why this matters far more than it first appeared. The learned detector beats the
classical scorer by 1.508x on F1 but only **1.048x on AUC**: almost all of its advantage is threshold
placement, not ranking ability. A classical detector at its oracle threshold already recovers 88% of
the learned model's F1. **Pre-registered prediction from E011: a good label-free adaptive threshold
closes a large fraction of the classical-to-learned gap.** This experiment tests that.

The honest constraint
---------------------
Every strategy here must be computable **without labels on the scene being thresholded**, or it is an
oracle and is reported as a bound rather than a result. Anything fitted is fitted on the 14 train
pairs only and applied unchanged to the 10 test pairs.

Strategies compared
-------------------
  fixed_train_percentile  the E005 honest baseline: one percentile tuned on train      (label-free)
  otsu                    per-pair between-class variance maximisation                 (label-free)
  mad_kappa               median + kappa * MAD, kappa tuned on train                   (label-free)
  predicted_rate          percentile from a change rate predicted by a model fitted    (label-free)
                          on train from label-free scene features
  oracle_rate             percentile set from the scene's TRUE change rate             (BOUND)
  oracle_bestf1           per-scene threshold sweep keeping the best F1                (CEILING)

Usage
-----
    .venv/bin/python scripts/run_a3_adaptive.py

Writes `artifacts/12_a3_adaptive_record.json`. CPU only, no training, about a minute.

Author: autonomous research run
Date: 2026-07-29
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, pearsonr, skew, spearmanr
from torchgeo.datasets import OSCD

from remsense.changedet import apply_threshold, compute_score, otsu_threshold, percentile_threshold
from remsense.metrics import all_metrics, confusion_matrix, f1

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
OSCD_ROOT = PROJECT_ROOT / "data" / "oscd"
IMAGES_ROOT = OSCD_ROOT / "Onera Satellite Change Detection dataset - Images"

SCORER = "absdiff_corrected"          # E005's best honest scorer
PERCENTILE_GRID = [90.0, 93.0, 95.0, 96.0, 96.78, 97.5, 98.0, 99.0, 99.5]
KAPPA_GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]

# Candidate label-free features for predicting a scene's change rate. Kept few and cheap on purpose:
# 14 training pairs cannot support a large feature set without overfitting.
FEATURE_NAMES = (
    "log_elapsed_days",      # from dates.txt; E010 found rho = +0.465 against change rate
    "abs_offset_mean",       # label-free radiometric shift magnitude
    "score_skew",            # heavier right tail should mean more change
    "score_kurtosis",
    "score_p99_over_p50",    # tail heaviness as a scale-free ratio
    "otsu_implied_rate",     # fraction of pixels Otsu would flag
)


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


def load_pairs(split: str) -> list[dict]:
    dataset = OSCD(root=str(OSCD_ROOT), split=split, download=False)
    pairs = []
    for i in range(len(dataset)):
        sample = dataset[i]
        date1 = sample["image"][0].numpy().astype(np.float32)
        date2 = sample["image"][1].numpy().astype(np.float32)
        mask = sample["mask"][0].numpy().astype(bool)
        city = city_of(dataset.files[i])
        score = compute_score(SCORER, date1, date2)
        pairs.append({
            "city": city,
            "split": split,
            "score": score,
            "mask": mask,
            "true_rate": float(mask.mean()),
            "elapsed_days": read_elapsed_days(city),
            "abs_offset_mean": float(np.abs(
                np.median(date2.reshape(date2.shape[0], -1), axis=1)
                - np.median(date1.reshape(date1.shape[0], -1), axis=1)
            ).mean()),
        })
    return pairs


def add_features(pair: dict) -> None:
    """Attach label-free features. Nothing here may read `mask`."""
    finite = pair["score"][np.isfinite(pair["score"])]
    p50, p99 = np.percentile(finite, [50.0, 99.0])
    otsu_cut = otsu_threshold(pair["score"])
    pair["features"] = {
        "log_elapsed_days": float(np.log(pair["elapsed_days"])),
        "abs_offset_mean": pair["abs_offset_mean"],
        "score_skew": float(skew(finite)),
        "score_kurtosis": float(kurtosis(finite)),
        "score_p99_over_p50": float(p99 / max(p50, 1e-6)),
        "otsu_implied_rate": float(np.mean(pair["score"] > otsu_cut)),
    }
    pair["otsu_threshold"] = float(otsu_cut)


def evaluate(pair: dict, cutoff: float) -> dict:
    return all_metrics(apply_threshold(pair["score"], cutoff), pair["mask"])


def fit_rate_model(train_pairs: list[dict], features: tuple[str, ...]) -> tuple[np.ndarray, float]:
    """Least-squares fit of log(true change rate) on the chosen label-free features.

    log-space because change rates span 0.29% to well over 10% and the residual structure is
    multiplicative; predicting a rate directly would let the large-rate scenes dominate the fit.
    """
    design = np.column_stack(
        [np.ones(len(train_pairs))] + [[p["features"][f] for p in train_pairs] for f in features]
    )
    target = np.log(np.array([p["true_rate"] for p in train_pairs]))
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    predictions = design @ coefficients
    residual_std = float(np.std(target - predictions))
    return coefficients, residual_std


def predict_rate(pair: dict, features: tuple[str, ...], coefficients: np.ndarray) -> float:
    row = np.concatenate([[1.0], [pair["features"][f] for f in features]])
    return float(np.exp(row @ coefficients))


def select_features(train_pairs: list[dict], max_features: int = 2) -> tuple[tuple[str, ...], dict]:
    """Choose a feature subset by leave-one-out CV on the TRAIN pairs only.

    Capped at 2 features because n = 14. The selection metric is leave-one-out mean absolute error on
    log rate, so a subset is only preferred if it generalises across held-out train pairs.
    """
    best: tuple[float, tuple[str, ...]] = (float("inf"), ())
    scores = {}
    for size in range(1, max_features + 1):
        for subset in itertools.combinations(FEATURE_NAMES, size):
            errors = []
            for held_out in range(len(train_pairs)):
                rest = [p for j, p in enumerate(train_pairs) if j != held_out]
                coefficients, _ = fit_rate_model(rest, subset)
                predicted = predict_rate(train_pairs[held_out], subset, coefficients)
                errors.append(abs(np.log(predicted) - np.log(train_pairs[held_out]["true_rate"])))
            mae = float(np.mean(errors))
            scores["+".join(subset)] = round(mae, 5)
            if mae < best[0]:
                best = (mae, subset)
    LOGGER.info("selected features %s (leave-one-out MAE on log rate %.4f)", best[1], best[0])
    return best[1], scores


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()

    LOGGER.info("scorer %s | loading OSCD and scoring 24 pairs", SCORER)
    train_pairs = load_pairs("train")
    test_pairs = load_pairs("test")
    for pair in train_pairs + test_pairs:
        add_features(pair)

    # --- strategies whose parameter is tuned on TRAIN only ---------------------------------------
    percentile_means = []
    for candidate in PERCENTILE_GRID:
        values = [f1(confusion_matrix(
            apply_threshold(p["score"], percentile_threshold(p["score"], candidate)), p["mask"]
        )) for p in train_pairs]
        percentile_means.append(float(np.nanmean(values)))
    tuned_percentile = PERCENTILE_GRID[int(np.argmax(percentile_means))]
    LOGGER.info("tuned fixed percentile on train: p%s", tuned_percentile)

    kappa_means = []
    for kappa in KAPPA_GRID:
        values = []
        for p in train_pairs:
            finite = p["score"][np.isfinite(p["score"])]
            median = float(np.median(finite))
            mad = float(np.median(np.abs(finite - median)))
            values.append(f1(confusion_matrix(
                apply_threshold(p["score"], median + kappa * mad), p["mask"]
            )))
        kappa_means.append(float(np.nanmean(values)))
    tuned_kappa = KAPPA_GRID[int(np.argmax(kappa_means))]
    LOGGER.info("tuned MAD kappa on train: %.1f", tuned_kappa)

    features, feature_scores = select_features(train_pairs)
    coefficients, residual_std = fit_rate_model(train_pairs, features)

    # --- apply every strategy to every pair -------------------------------------------------------
    def thresholds_for(pair: dict) -> dict[str, float]:
        finite = pair["score"][np.isfinite(pair["score"])]
        median = float(np.median(finite))
        mad = float(np.median(np.abs(finite - median)))
        predicted = float(np.clip(predict_rate(pair, features, coefficients), 1e-4, 0.5))
        cuts = {
            "fixed_train_percentile": percentile_threshold(pair["score"], tuned_percentile),
            "otsu": pair["otsu_threshold"],
            "mad_kappa": median + tuned_kappa * mad,
            "predicted_rate": percentile_threshold(pair["score"], 100.0 * (1.0 - predicted)),
            "oracle_rate": percentile_threshold(pair["score"], 100.0 * (1.0 - pair["true_rate"])),
        }
        pair["predicted_rate"] = predicted
        return cuts

    strategies = ["fixed_train_percentile", "otsu", "mad_kappa", "predicted_rate",
                  "oracle_rate", "oracle_bestf1"]
    for pair in train_pairs + test_pairs:
        cuts = thresholds_for(pair)
        pair["results"] = {name: evaluate(pair, cut) for name, cut in cuts.items()}
        # Oracle best-F1 sweep, identical procedure to E005 so the ceiling is comparable.
        finite = pair["score"][np.isfinite(pair["score"])]
        low, high = np.percentile(finite, [50.0, 99.95])
        best_value, best_cut = -1.0, float("nan")
        for cut in np.linspace(low, high, 60):
            value = f1(confusion_matrix(apply_threshold(pair["score"], cut), pair["mask"]))
            if np.isfinite(value) and value > best_value:
                best_value, best_cut = float(value), float(cut)
        pair["results"]["oracle_bestf1"] = evaluate(pair, best_cut)

    def summarise(pairs: list[dict], strategy: str, metric: str) -> tuple[float, float]:
        values = np.array([p["results"][strategy][metric] for p in pairs], dtype=float)
        return float(np.nanmean(values)), float(np.nanstd(values))

    ceiling = summarise(test_pairs, "oracle_bestf1", "f1")[0]
    honest_floor = summarise(test_pairs, "fixed_train_percentile", "f1")[0]

    print()
    print("=" * 94)
    print(f"ABLATION A3: adaptive per-scene thresholding, scorer {SCORER}")
    print("thresholds fitted on the 14 TRAIN pairs only; reported on the 10 held-out TEST pairs")
    print("=" * 94)
    print(f"{'strategy':<26}{'kind':<12}{'test F1':>16}{'test IoU':>16}"
          f"{'precision':>11}{'recall':>9}{'% of ceiling':>14}")
    print("-" * 94)
    table = {}
    for strategy in strategies:
        f1_mean, f1_std = summarise(test_pairs, strategy, "f1")
        iou_mean, _ = summarise(test_pairs, strategy, "iou")
        precision_mean, _ = summarise(test_pairs, strategy, "precision")
        recall_mean, _ = summarise(test_pairs, strategy, "recall")
        kind = "ORACLE" if strategy.startswith("oracle") else "label-free"
        table[strategy] = {
            "kind": kind,
            "f1": {"mean": round(f1_mean, 5), "std": round(f1_std, 5)},
            "iou": {"mean": round(iou_mean, 5)},
            "precision": {"mean": round(precision_mean, 5)},
            "recall": {"mean": round(recall_mean, 5)},
            "pct_of_ceiling": round(100.0 * f1_mean / ceiling, 2),
        }
        print(f"{strategy:<26}{kind:<12}{f1_mean:>8.4f}+-{f1_std:<6.4f}"
              f"{iou_mean:>16.4f}{precision_mean:>11.4f}{recall_mean:>9.4f}"
              f"{100.0 * f1_mean / ceiling:>13.1f}%")

    # --- did the change-rate prediction actually work? -------------------------------------------
    predicted = np.array([p["predicted_rate"] for p in test_pairs])
    actual = np.array([p["true_rate"] for p in test_pairs])
    rate_r, rate_p = pearsonr(np.log(predicted), np.log(actual))
    rate_rho, rate_rho_p = spearmanr(predicted, actual)

    # --- the protocol-consistent reading ----------------------------------------------------------
    # This project's rule is that anything chosen must be chosen without the test split. That
    # applies to choosing a STRATEGY, not only to tuning a strategy's parameter. So the honest
    # question is: which strategy wins on TRAIN, and what does that one then score on TEST?
    label_free = [s for s in strategies if not s.startswith("oracle")]
    train_f1 = {s: summarise(train_pairs, s, "f1")[0] for s in strategies}
    selected_on_train = max(label_free, key=lambda s: train_f1[s])
    best_labelfree = max(label_free, key=lambda s: table[s]["f1"]["mean"])
    best_f1 = table[best_labelfree]["f1"]["mean"]
    selected_test_f1 = table[selected_on_train]["f1"]["mean"]
    protocol_recovered = (selected_test_f1 - honest_floor) / max(ceiling - honest_floor, 1e-9)

    print()
    print("TRAIN-SIDE F1, AND THE PROTOCOL-CONSISTENT CHOICE")
    print("-" * 94)
    print(f"{'strategy':<26}{'train F1':>11}{'test F1':>11}   note")
    print("-" * 94)
    for strategy in strategies:
        note = ""
        if strategy == selected_on_train:
            note = "<- best on TRAIN, so this is what the protocol picks"
        elif strategy == best_labelfree:
            note = "<- best on TEST (visible only in hindsight)"
        print(f"{strategy:<26}{train_f1[strategy]:>11.4f}"
              f"{table[strategy]['f1']['mean']:>11.4f}   {note}")

    print()
    print(f"Strategy chosen honestly (best on train): {selected_on_train} -> test F1 "
          f"{selected_test_f1:.4f}, recovering {100 * protocol_recovered:.1f}% of the transfer loss.")

    print()
    print("DID THE CHANGE-RATE PREDICTOR WORK ON TEST?")
    print("-" * 94)
    print(f"features selected on train: {' + '.join(features)}")
    print(f"log-rate correlation on the 10 test pairs: Pearson r = {rate_r:+.3f} (p = {rate_p:.4f}), "
          f"Spearman rho = {rate_rho:+.3f} (p = {rate_rho_p:.4f})")
    print(f"{'city':<14}{'predicted rate':>16}{'true rate':>12}{'ratio':>9}")
    print("-" * 94)
    for p in sorted(test_pairs, key=lambda q: -q["true_rate"]):
        print(f"{p['city']:<14}{100 * p['predicted_rate']:>15.2f}%{100 * p['true_rate']:>11.2f}%"
              f"{p['predicted_rate'] / p['true_rate']:>9.2f}")

    # --- the comparison E011 asked for ------------------------------------------------------------
    learned = json.loads((ARTIFACTS / "10_learned_auc_record.json").read_text())
    learned_f1 = learned["comparison"]["learned_test_f1_mean"]

    print()
    print("THE E011 PREDICTION, TESTED")
    print("-" * 94)
    print(f"learned Siamese U-Net (13 band, seed 0)     F1 {learned_f1:.4f}")
    print(f"classical, fixed train percentile           F1 {honest_floor:.4f}"
          f"   gap to learned {learned_f1 / honest_floor:.3f}x")
    print(f"classical, protocol-chosen adaptive         F1 {selected_test_f1:.4f}"
          f"   gap to learned {learned_f1 / selected_test_f1:.3f}x   ({selected_on_train})")
    print(f"classical, best-on-test adaptive            F1 {best_f1:.4f}"
          f"   gap to learned {learned_f1 / best_f1:.3f}x   ({best_labelfree}, hindsight)")
    print(f"classical, oracle ceiling                   F1 {ceiling:.4f}"
          f"   gap to learned {learned_f1 / ceiling:.3f}x")
    recovered = (best_f1 - honest_floor) / max(ceiling - honest_floor, 1e-9)
    print()
    print(f"transfer loss recovered, best-on-test strategy : {100 * recovered:.1f}%  (hindsight)")
    print(f"transfer loss recovered, protocol-chosen       : {100 * protocol_recovered:.1f}%  (honest)")

    record = {
        "script": "scripts/run_a3_adaptive.py",
        "ablation_id": "A3",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": (
            "Can a label-free adaptive per-scene threshold recover the 24.2% of achievable F1 that "
            "E005 measured as lost to blind threshold choice?"
        ),
        "pre_registered_prediction_from_E011": (
            "A good label-free adaptive threshold closes a large fraction of the classical-to-learned "
            "gap, because the two arms differ by only 1.048x on AUC but 1.508x on F1."
        ),
        "methodology": {
            "scorer": SCORER,
            "tuned_on": "14 train pairs only",
            "reported_on": "10 held-out test pairs",
            "tuned_fixed_percentile": tuned_percentile,
            "tuned_mad_kappa": tuned_kappa,
            "rate_model": {
                "form": "least squares on log(change rate)",
                "features_selected": list(features),
                "feature_selection": "leave-one-out CV on train, max 2 features (n=14)",
                "leave_one_out_mae_by_subset": feature_scores,
                "coefficients": [round(float(c), 6) for c in coefficients],
                "train_residual_std_log": round(residual_std, 5),
            },
            "oracle_strategies_are_bounds_not_results": True,
            "metric_type": "PIXEL-counting, whole-image",
            "data_provenance": "real",
        },
        "test_results": table,
        "train_f1_by_strategy": {s: round(v, 5) for s, v in train_f1.items()},
        "ceiling_f1": round(ceiling, 5),
        "honest_floor_f1": round(honest_floor, 5),
        "best_label_free_strategy_on_test": best_labelfree,
        "fraction_of_transfer_loss_recovered_hindsight": round(float(recovered), 5),
        "protocol_consistent": {
            "note": (
                "This project's rule is that nothing may be chosen using the test split, and that "
                "applies to choosing a strategy as well as tuning one. Selecting on train is the "
                "honest procedure; the hindsight number above is reported for contrast only."
            ),
            "strategy_selected_on_train": selected_on_train,
            "its_test_f1": round(selected_test_f1, 5),
            "fraction_of_transfer_loss_recovered": round(float(protocol_recovered), 5),
            "train_test_rank_reversal": (
                "otsu is the WORST strategy on train and the BEST on test. Train pools to 2.30% "
                "change and test to 5.17%, so a transferred prior looks good in-distribution and "
                "under-fires out of it, while a per-scene adaptive rule does the reverse."
            ),
        },
        "rate_prediction_on_test": {
            "pearson_r_log": round(float(rate_r), 4), "pearson_p": round(float(rate_p), 5),
            "spearman_rho": round(float(rate_rho), 4), "spearman_p": round(float(rate_rho_p), 5),
            "per_city": {p["city"]: {"predicted": round(p["predicted_rate"], 5),
                                     "true": round(p["true_rate"], 5)} for p in test_pairs},
        },
        "comparison_to_learned": {
            "learned_f1": learned_f1,
            "learned_source": "artifacts/10_learned_auc_record.json (notebook 05, seed 0, 13 bands)",
            "gap_at_fixed_percentile": round(learned_f1 / honest_floor, 4),
            "gap_at_best_label_free": round(learned_f1 / best_f1, 4),
            "gap_at_oracle_ceiling": round(learned_f1 / ceiling, 4),
        },
        "per_pair": [
            {"city": p["city"], "split": p["split"],
             "true_rate": round(p["true_rate"], 5),
             "predicted_rate": round(p["predicted_rate"], 5),
             "f1_by_strategy": {s: round(p["results"][s]["f1"], 5) for s in strategies}}
            for p in train_pairs + test_pairs
        ],
        "seconds": round(time.time() - started, 1),
    }
    output = ARTIFACTS / "12_a3_adaptive_record.json"
    output.write_text(json.dumps(record, indent=1))
    print()
    print(f"wrote {output.relative_to(PROJECT_ROOT)}  ({record['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
