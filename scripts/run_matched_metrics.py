"""Matched threshold-free and oracle metrics for both arms: closes RD-20260729-03 and -08.

Why this script exists
----------------------
Two review findings share one missing computation.

`RD-20260729-03` — every threshold-free number in this project is **ROC-AUC**, but at OSCD's 3.22%
change prevalence ROC-AUC is dominated by how well a score ranks the negative majority. This
project's own doctrine says so: notebook 05 Step 6 argues average precision is preferred "because it
ignores true negatives, exactly as IoU does", and `metrics.accuracy_diagnostic_only` exists because
true-negative-inflated metrics mislead under skew. Average precision was nonetheless used only for
epoch selection and never computed on test, for either arm.

`RD-20260729-08` — "a classical detector at its oracle threshold recovers N% of the learned F1"
compares classical-at-oracle against learned-at-honest-threshold. No learned oracle ceiling has ever
been computed, so that sentence cannot say whether the learned *score* would support a higher ceiling
too. The matched form is the 2x2 of {classical, learned} x {honest threshold, oracle threshold}.

Both are answered by re-scoring what is already on disk. No training.

Scope, stated plainly
---------------------
The learned arm here is the **notebook 05 checkpoint: 13 bands, seed 0** — the only saved weights in
the project. Per `RD-20260729-05` and landmine 16, single-seed numbers are **narrative, not results**,
so everything below is labelled with that scope and must not be quoted as a property of "the
detector". The 4-seed arms cannot be re-scored because their weights were not kept; `experiment.py`
now records average precision natively so future runs will not have this gap.

Usage
-----
    .venv/bin/python scripts/run_matched_metrics.py

Writes `artifacts/13_matched_metrics_record.json`. Inference and scoring only, seconds on MPS.

Author: autonomous research run
Date: 2026-07-29
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from remsense.changedet import apply_threshold, compute_score, percentile_threshold
from remsense.experiment import (
    SiameseUNet,
    load_split,
    predict_tiles,
    select_device,
    stitch_to_images,
    tune_cpu_threads,
)
from remsense.io_stac import SENTINEL2_BAND_ORDER
from remsense.metrics import all_metrics, confusion_matrix, f1
from remsense.tiling import BandNormaliser, concatenate_tilesets, tile_pair

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"

CLASSICAL_SCORER = "absdiff_corrected"
ORACLE_SWEEP_STEPS = 60          # identical to E005, so the ceiling is comparable
F1_TOLERANCE = 1e-3


def oracle_best_f1(score: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """ORACLE: sweep thresholds on THIS pair and keep the best F1. An upper bound, not a result.

    Sweep range and step count copied from notebook 04 so the classical and learned ceilings are
    computed by the same procedure and can legitimately be compared.
    """
    finite = score[np.isfinite(score)]
    low, high = np.percentile(finite, [50.0, 99.95])
    best_value, best_cut = -1.0, float("nan")
    for cut in np.linspace(low, high, ORACLE_SWEEP_STEPS):
        value = f1(confusion_matrix(apply_threshold(score, cut), mask))
        if np.isfinite(value) and value > best_value:
            best_value, best_cut = float(value), float(cut)
    return best_value, best_cut


def threshold_free(score: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """ROC-AUC and average precision for one pair, both ignoring any threshold choice."""
    truth = mask.ravel()
    flat = score.ravel()
    finite = np.isfinite(flat)
    if not truth.any() or truth.all():
        return float("nan"), float("nan")
    return (float(roc_auc_score(truth[finite], flat[finite])),
            float(average_precision_score(truth[finite], flat[finite])))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()
    tune_cpu_threads()
    device = select_device()

    baselines = json.loads((ARTIFACTS / "04_baselines_record.json").read_text())
    learned_record = json.loads((ARTIFACTS / "05_learned_record.json").read_text())
    checkpoint = torch.load(
        ARTIFACTS / "05_siamese_unet_best.pt", map_location="cpu", weights_only=False
    )

    tile_size = int(checkpoint["tile_size"])
    stride = int(checkpoint["stride"])
    learned_threshold = float(checkpoint["chosen_threshold"])
    tuned_percentile = baselines["methodology"]["tuned_percentile_per_scorer"][CLASSICAL_SCORER]
    LOGGER.info("learned threshold %.3f (13 bands, seed 0) | classical percentile p%s",
                learned_threshold, tuned_percentile)

    test_records = load_split("test", correct_offset=False)

    # --- learned arm: stitch probabilities exactly as run_r5_auc.py does -------------------------
    band_indices = list(range(len(SENTINEL2_BAND_ORDER)))
    test_tiles = concatenate_tilesets([
        tile_pair(r["date1"][band_indices], r["date2"][band_indices], r["mask"],
                  tile_size=tile_size, stride=stride, pair_id=r["idx"], pair_name=r["city"])
        for r in test_records
    ])
    normaliser = BandNormaliser()
    normaliser.mean_ = np.asarray(checkpoint["normaliser_mean"], dtype=np.float32)
    normaliser.std_ = np.asarray(checkpoint["normaliser_std"], dtype=np.float32)
    test_x1, test_x2 = normaliser.transform(test_tiles)

    model = SiameseUNet(n_bands=13, base=24, dropout=0.15).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    probabilities = predict_tiles(
        model, torch.from_numpy(test_x1), torch.from_numpy(test_x2), device
    )
    learned_images = stitch_to_images(test_records, test_tiles, probabilities, tile_size, stride)

    # --- per-pair: both arms, both thresholds, both threshold-free metrics ----------------------
    recorded_f1 = {c: e["f1"] for c, e in learned_record["evaluation"]["per_pair"].items()}
    rows = []
    max_deviation = 0.0
    for record in test_records:
        city = record["city"]
        mask = record["mask"]

        learned_score = learned_images[city]
        classical_score = compute_score(CLASSICAL_SCORER, record["date1"], record["date2"])

        learned_honest = all_metrics(learned_score > learned_threshold, mask)
        classical_honest = all_metrics(
            apply_threshold(classical_score, percentile_threshold(classical_score, tuned_percentile)),
            mask,
        )
        learned_ceiling, _ = oracle_best_f1(learned_score, mask)
        classical_ceiling, _ = oracle_best_f1(classical_score, mask)

        learned_auc, learned_ap = threshold_free(learned_score, mask)
        classical_auc, classical_ap = threshold_free(classical_score, mask)

        deviation = abs(learned_honest["f1"] - recorded_f1[city])
        max_deviation = max(max_deviation, deviation)

        rows.append({
            "city": city,
            "change_rate": round(float(mask.mean()), 5),
            "learned_f1_honest": round(learned_honest["f1"], 5),
            "learned_f1_oracle": round(learned_ceiling, 5),
            "classical_f1_honest": round(classical_honest["f1"], 5),
            "classical_f1_oracle": round(classical_ceiling, 5),
            "learned_auc": round(learned_auc, 5),
            "learned_ap": round(learned_ap, 5),
            "classical_auc": round(classical_auc, 5),
            "classical_ap": round(classical_ap, 5),
            "f1_deviation_vs_record": round(deviation, 6),
        })

    # --- correctness gate: the learned honest F1 must reproduce nb05's stored values -------------
    print()
    print(f"CORRECTNESS GATE: max |learned F1 recomputed - recorded| = {max_deviation:.6f} "
          f"(tolerance {F1_TOLERANCE})")
    if max_deviation > F1_TOLERANCE:
        print("GATE FAILED -- inference path does not reproduce notebook 05. Nothing written.")
        LOGGER.error("refusing to write a record whose provenance cannot be established")
        return 1
    print("GATE PASSED -- the scoring path reproduces notebook 05, so the new metrics are sound.")

    def mean_of(key: str) -> float:
        return float(np.nanmean([r[key] for r in rows]))

    # Cross-check the classical numbers against the stored E005 record rather than trusting them.
    stored_classical_f1 = baselines["honest_test_results"][CLASSICAL_SCORER]["f1"]["mean"]
    stored_classical_auc = baselines["auc_by_scorer"][CLASSICAL_SCORER]["test_mean"]
    stored_classical_ceiling = baselines["threshold_transfer"][CLASSICAL_SCORER]["oracle_bestf1"]
    checks = {
        "classical_f1_honest": (mean_of("classical_f1_honest"), stored_classical_f1),
        "classical_auc": (mean_of("classical_auc"), stored_classical_auc),
        "classical_f1_oracle": (mean_of("classical_f1_oracle"), stored_classical_ceiling),
    }
    print()
    print("CROSS-CHECK against artifacts/04_baselines_record.json (E005)")
    print(f"{'quantity':<26}{'recomputed':>12}{'stored':>10}{'delta':>10}")
    print("-" * 58)
    for name, (got, want) in checks.items():
        print(f"{name:<26}{got:>12.5f}{want:>10.5f}{got - want:>+10.5f}")

    print()
    print("=" * 78)
    print("RD-20260729-08 -- THE MATCHED 2x2, which did not previously exist")
    print("learned arm = notebook 05 checkpoint, 13 bands, SEED 0 (narrative, not a result)")
    print("=" * 78)
    print(f"{'':<14}{'honest threshold':>20}{'oracle threshold':>20}{'gap to own ceiling':>21}")
    print("-" * 78)
    for arm in ("classical", "learned"):
        honest, oracle = mean_of(f"{arm}_f1_honest"), mean_of(f"{arm}_f1_oracle")
        print(f"{arm:<14}{honest:>20.4f}{oracle:>20.4f}{100 * (oracle - honest) / oracle:>20.1f}%")
    print("-" * 78)
    lh, lo = mean_of("learned_f1_honest"), mean_of("learned_f1_oracle")
    ch, co = mean_of("classical_f1_honest"), mean_of("classical_f1_oracle")
    print(f"{'ratio L/C':<14}{lh / ch:>20.4f}{lo / co:>20.4f}")

    print()
    print("=" * 78)
    print("RD-20260729-03 -- ROC-AUC vs AVERAGE PRECISION, the metric the doctrine requires")
    print("=" * 78)
    print(f"{'arm':<14}{'mean ROC-AUC':>15}{'mean AP':>12}")
    print("-" * 78)
    for arm in ("classical", "learned"):
        print(f"{arm:<14}{mean_of(f'{arm}_auc'):>15.5f}{mean_of(f'{arm}_ap'):>12.5f}")
    print("-" * 78)
    auc_ratio = mean_of("learned_auc") / mean_of("classical_auc")
    ap_ratio = mean_of("learned_ap") / mean_of("classical_ap")
    print(f"{'ratio L/C':<14}{auc_ratio:>15.4f}{ap_ratio:>12.4f}")
    print()
    print(f"AP is {'HARSHER' if ap_ratio < auc_ratio else 'MORE GENEROUS'} than ROC-AUC on this "
          f"comparison ({ap_ratio:.3f}x vs {auc_ratio:.3f}x).")

    per_city_ap_wins = sum(1 for r in rows if r["learned_ap"] > r["classical_ap"])
    per_city_auc_wins = sum(1 for r in rows if r["learned_auc"] > r["classical_auc"])
    print(f"per-city wins: AP {per_city_ap_wins}/10, ROC-AUC {per_city_auc_wins}/10")

    record = {
        "script": "scripts/run_matched_metrics.py",
        "addresses": ["RD-20260729-03", "RD-20260729-08"],
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": (
            "Two gaps: (03) every threshold-free number is ROC-AUC where the project's own doctrine "
            "requires average precision under 3.22% prevalence; (08) the learned arm has no oracle "
            "ceiling, so classical-at-oracle vs learned-at-honest is not a matched comparison."
        ),
        "scope_warning": (
            "The learned arm is the notebook 05 checkpoint: 13 bands, SEED 0, the only saved weights "
            "in the project. Per RD-20260729-05 and landmine 16 this is NARRATIVE, NOT A RESULT. The "
            "4-seed arms cannot be re-scored because their weights were not kept."
        ),
        "methodology": {
            "classical_scorer": CLASSICAL_SCORER,
            "classical_threshold": f"percentile p{tuned_percentile} tuned on 14 train pairs (E005)",
            "learned_threshold": learned_threshold,
            "learned_threshold_tuned_on": "3 validation cities from the train split, stitched images",
            "oracle_sweep_steps": ORACLE_SWEEP_STEPS,
            "oracle_sweep_range": "percentile [50, 99.95] of each pair's own score, as notebook 04",
            "oracle_is_a_bound_not_a_result": True,
            "metric_type": "PIXEL-counting, whole-image, stitched from overlapping tiles",
            "correctness_gate": "learned honest F1 reproduced against 05_learned_record.json",
            "max_f1_deviation": round(max_deviation, 6),
            "gate_passed": True,
            "data_provenance": "real",
        },
        "cross_check_vs_E005": {
            name: {"recomputed": round(got, 5), "stored": round(want, 5),
                   "delta": round(got - want, 6)}
            for name, (got, want) in checks.items()
        },
        "matched_2x2_f1": {
            "classical": {"honest": round(ch, 5), "oracle": round(co, 5)},
            "learned": {"honest": round(lh, 5), "oracle": round(lo, 5)},
            "ratio_learned_over_classical": {"honest": round(lh / ch, 5), "oracle": round(lo / co, 5)},
            "gap_to_own_ceiling_pct": {
                "classical": round(100 * (co - ch) / co, 2),
                "learned": round(100 * (lo - lh) / lo, 2),
            },
        },
        "threshold_free": {
            "classical": {"roc_auc": round(mean_of("classical_auc"), 5),
                          "average_precision": round(mean_of("classical_ap"), 5)},
            "learned": {"roc_auc": round(mean_of("learned_auc"), 5),
                        "average_precision": round(mean_of("learned_ap"), 5)},
            "ratio_learned_over_classical": {"roc_auc": round(auc_ratio, 5),
                                             "average_precision": round(ap_ratio, 5)},
            "per_city_learned_wins": {"roc_auc": per_city_auc_wins, "average_precision": per_city_ap_wins},
        },
        "per_city": rows,
        "seconds": round(time.time() - started, 1),
    }
    output = ARTIFACTS / "13_matched_metrics_record.json"
    output.write_text(json.dumps(record, indent=1))
    print()
    print(f"wrote {output.relative_to(PROJECT_ROOT)}  ({record['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
