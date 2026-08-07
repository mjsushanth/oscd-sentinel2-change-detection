"""The single outstanding run: 13-band headline arm, 4 seeds, through the maintained harness.

Why this run and not another
---------------------------
One measurement is missing and three live claims depend on it. After `RD-20260729-02` restored the
13-band configuration as the headline, that arm has:

- **no average precision** on test, for any seed -- the metric this project's own doctrine requires
  under 3.22% prevalence (`RD-20260729-03`);
- **no threshold-free metric at all** across seeds, so the score-versus-threshold decomposition is
  unmeasured for the arm that carries the headline. This is the open item that re-opened R5;
- **no oracle ceiling**, so the matched 2x2 of {classical, learned} x {honest, oracle} exists only for
  notebook 05's single seed (`RD-20260729-08`, E014).

It is also a **determinism check on a second arm, for free**. `run_ablations.py` recorded 13-band test
F1 of 0.39008 / 0.33856 / 0.40441 / 0.38081 from its own inline pipeline. If this harness reproduces
those, `RD-20260729-09` is confirmed on a second arm and landmine 10 stands corrected with confidence.
If it does not, that is a more important finding than anything else here, and it changes how every
multi-seed number in the project should be read.

Configuration is held IDENTICAL to E008
---------------------------------------
Every hyperparameter is `ExperimentConfig`'s default, which reproduces `run_ablations.py`. **The
threshold grid is deliberately left at `linspace(0.05, 0.95, 37)` even though `RD-20260729-04` shows
`13band_seed0` selected its exact maximum.** Widening it here would break the determinism check, which
is the more valuable measurement. Instead the boundary is flagged in the record, and the extended-grid
question is answered post-hoc from the saved probabilities by `scripts/run_threshold_sweep.py` --
no retraining, and no loss of comparability.

Checkpoints are saved this time (`RD-20260729-05`). A2's weights were discarded, which is why E011
could not be corrected on the 4-seed arms and had to generalise from one restart instead.

Pre-registered predictions, recorded BEFORE running
---------------------------------------------------
1. **Determinism.** The four F1 values will reproduce E008's to 5 decimal places, as the 10-band arm
   did. Confidence: high. If wrong, everything else here is secondary.
2. **Average precision.** The 13-band arm's AP ratio over classical (classical AP 0.28252, E014) will
   land **above** its ROC-AUC ratio, because E014 found AP more generous than ROC-AUC by roughly
   sixfold on the single-seed model. Confidence: moderate.
3. **The reviewer's prediction, tested.** The research-director predicted 13-band AP would sit
   *slightly below* 10-band AP -- i.e. A2 is partly a ranking effect. I have no 10-band AP to compare
   against (those weights are gone), so this run cannot settle it; recorded so the omission is not
   mistaken for an answer.
4. **Matched 2x2.** The learned arm will lose less F1 to threshold choice than the classical arm's
   24.4%, as the single-seed model did at 13.7%. Confidence: moderate.

Usage
-----
    .venv/bin/python scripts/run_headline_arm.py                 # 4 seeds, 3 workers
    .venv/bin/python scripts/run_headline_arm.py --seeds 0 --epochs 2 --workers 1   # smoke test

Writes `artifacts/14_headline_arm_record.json` and `artifacts/checkpoints/13band_seed*.pt`.

Author: autonomous research run
Date: 2026-07-29
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from remsense.experiment import (
    ChangeDetectionExperiment,
    ExperimentConfig,
    select_device,
    tune_cpu_threads,
)
from remsense.io_stac import SENTINEL2_BAND_ORDER

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
CHECKPOINT_DIR = ARTIFACTS / "checkpoints"

# E008's stored 13-band test F1, for the determinism check. Read from the record at runtime rather
# than trusted from this comment.
E008_RECORD = ARTIFACTS / "07_ablation_record.json"


def run_one_job(job: tuple[int, int]) -> dict:
    """Worker entry point. Spawned, so logging and threads are configured here."""
    seed, epochs = job
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    tune_cpu_threads(reserve=12)
    config = ExperimentConfig(
        seed=seed,
        bands=SENTINEL2_BAND_ORDER,          # all 13 -- the headline arm
        epochs=epochs,
        correct_offset=False,
        checkpoint_dir=CHECKPOINT_DIR,
    )
    return ChangeDetectionExperiment(config).run()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--epochs", type=int, default=24,
                        help="keep at 24; changing it breaks comparability with E008")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()
    tune_cpu_threads()
    device = select_device()
    LOGGER.info("13-band headline arm | device %s | seeds %s | epochs %d | workers %d",
                device, args.seeds, args.epochs, args.workers)

    jobs = [(seed, args.epochs) for seed in args.seeds]
    if args.workers <= 1:
        results = [run_one_job(job) for job in jobs]
    else:
        with mp.get_context("spawn").Pool(processes=args.workers) as pool_:
            results = pool_.map(run_one_job, jobs)
    results.sort(key=lambda r: r["seed"])

    # --- determinism check against E008, read from the record ------------------------------------
    e008 = json.loads(E008_RECORD.read_text())
    stored = {r["seed"]: r["test_summary"]["f1"]["mean"]
              for r in e008["runs"] if r["n_bands"] == 13}
    fresh = {r["seed"]: r["test_summary"]["f1"]["mean"] for r in results}
    shared = sorted(set(stored) & set(fresh))
    deviations = {s: abs(stored[s] - fresh[s]) for s in shared}
    reproduced = all(v < 5e-6 for v in deviations.values())

    print()
    print("=" * 84)
    print("DETERMINISM CHECK -- this harness against run_ablations.py's inline pipeline (RD-...-09)")
    print("=" * 84)
    print(f"{'seed':<6}{'E008 stored F1':>18}{'this run F1':>15}{'|deviation|':>14}")
    print("-" * 84)
    for seed in shared:
        print(f"{seed:<6}{stored[seed]:>18.5f}{fresh[seed]:>15.5f}{deviations[seed]:>14.6f}")
    print("-" * 84)
    print(f"reproduced to 5 dp on all {len(shared)} shared seeds: {reproduced}")
    if not reproduced:
        print("*** NOT REPRODUCED -- this is the most important finding in this run. ***")
        print("*** Every multi-seed number in the project must be re-read in that light. ***")

    # --- the metrics this run exists to supply ---------------------------------------------------
    def col(key_path: tuple[str, ...]) -> np.ndarray:
        out = []
        for r in results:
            node = r
            for k in key_path:
                node = node[k]
            out.append(node)
        return np.array(out, dtype=float)

    f1_mean = col(("test_summary", "f1", "mean"))
    auc_mean = col(("test_auc", "mean"))
    ap_mean = col(("test_average_precision", "mean"))
    pooled_f1 = col(("test_pooled", "f1"))

    baselines = json.loads((ARTIFACTS / "04_baselines_record.json").read_text())
    matched = json.loads((ARTIFACTS / "13_matched_metrics_record.json").read_text())
    classical_f1 = baselines["honest_test_results"]["absdiff_corrected"]["f1"]["mean"]
    classical_auc = baselines["auc_by_scorer"]["absdiff_corrected"]["test_mean"]
    classical_ap = matched["threshold_free"]["classical"]["average_precision"]
    classical_ceiling = baselines["threshold_transfer"]["absdiff_corrected"]["oracle_bestf1"]

    print()
    print("=" * 84)
    print("THE HEADLINE ARM, MEASURED IN EVERY METRIC (13 bands, 4 seeds)")
    print("=" * 84)
    print(f"{'seed':<6}{'F1':>10}{'pooled F1':>12}{'ROC-AUC':>10}{'AP':>10}"
          f"{'threshold':>11}{'at bound':>10}")
    print("-" * 84)
    for r in results:
        print(f"{r['seed']:<6}{r['test_summary']['f1']['mean']:>10.5f}"
              f"{r['test_pooled']['f1']:>12.5f}{r['test_auc']['mean']:>10.5f}"
              f"{r['test_average_precision']['mean']:>10.5f}"
              f"{r['chosen_threshold']:>11.3f}"
              f"{('YES' if r['threshold_at_grid_boundary'] else '-'):>10}")
    print("-" * 84)
    print(f"{'mean':<6}{f1_mean.mean():>10.5f}{pooled_f1.mean():>12.5f}"
          f"{auc_mean.mean():>10.5f}{ap_mean.mean():>10.5f}")
    print(f"{'std':<6}{f1_mean.std():>10.5f}{pooled_f1.std():>12.5f}"
          f"{auc_mean.std():>10.5f}{ap_mean.std():>10.5f}")

    print()
    print("RATIOS AGAINST THE CLASSICAL FLOOR -- the decomposition R5 has been waiting for")
    print("-" * 84)
    print(f"{'metric':<24}{'classical':>12}{'learned':>12}{'ratio':>10}")
    print("-" * 84)
    print(f"{'F1 (mean per-pair)':<24}{classical_f1:>12.5f}{f1_mean.mean():>12.5f}"
          f"{f1_mean.mean() / classical_f1:>10.4f}")
    print(f"{'ROC-AUC':<24}{classical_auc:>12.5f}{auc_mean.mean():>12.5f}"
          f"{auc_mean.mean() / classical_auc:>10.4f}")
    print(f"{'average precision':<24}{classical_ap:>12.5f}{ap_mean.mean():>12.5f}"
          f"{ap_mean.mean() / classical_ap:>10.4f}")
    print()
    print(f"Classical oracle ceiling {classical_ceiling:.4f} is "
          f"{100 * classical_ceiling / f1_mean.mean():.1f}% of the learned honest F1.")
    print(f"Boundary-selected thresholds: {sum(r['threshold_at_grid_boundary'] for r in results)} "
          f"of {len(results)} (RD-20260729-04).")

    record = {
        "script": "scripts/run_headline_arm.py",
        "addresses": ["READ_ACROSS R5 (re-opened)", "RD-20260729-03", "RD-20260729-04",
                      "RD-20260729-05", "RD-20260729-08", "RD-20260729-09"],
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm": "13 bands (SENTINEL2_BAND_ORDER), the headline configuration per RD-20260729-02",
        "pre_registered_predictions": {
            "determinism": "F1 reproduces E008 to 5 dp on all 4 seeds. Confidence: high.",
            "average_precision": (
                "AP ratio over classical will exceed the ROC-AUC ratio, as E014 found on the "
                "single-seed model. Confidence: moderate."
            ),
            "reviewer_prediction_not_testable_here": (
                "The research-director predicted 13-band AP slightly BELOW 10-band AP. No 10-band AP "
                "exists (those weights were discarded), so this run cannot settle it."
            ),
            "matched_2x2": (
                "The learned arm will lose less than the classical arm's 24.4% of achievable F1 to "
                "threshold choice. Confidence: moderate."
            ),
        },
        "methodology": {
            "identical_to_E008": True,
            "threshold_grid": "linspace(0.05, 0.95, 37) -- deliberately UNCHANGED to preserve the "
                              "determinism check; the extended-grid question is answered post-hoc",
            "epochs": args.epochs,
            "seeds": args.seeds,
            "workers": args.workers,
            "device": str(device),
            "checkpoints_saved": True,
            "metric_type": "PIXEL-counting, whole-image, stitched; pooled reported alongside mean",
            "data_provenance": "real",
        },
        "determinism_check": {
            "reference": "artifacts/07_ablation_record.json, 13-band runs (run_ablations.py)",
            "stored_f1": {str(s): stored[s] for s in shared},
            "this_run_f1": {str(s): fresh[s] for s in shared},
            "abs_deviation": {str(s): round(deviations[s], 8) for s in shared},
            "reproduced_to_5dp": bool(reproduced),
        },
        "summary": {
            "f1_mean": round(float(f1_mean.mean()), 5), "f1_std": round(float(f1_mean.std()), 5),
            "pooled_f1_mean": round(float(pooled_f1.mean()), 5),
            "roc_auc_mean": round(float(auc_mean.mean()), 5),
            "roc_auc_std": round(float(auc_mean.std()), 5),
            "average_precision_mean": round(float(ap_mean.mean()), 5),
            "average_precision_std": round(float(ap_mean.std()), 5),
        },
        "ratios_vs_classical": {
            "classical_source": "artifacts/04_baselines_record.json + 13_matched_metrics_record.json",
            "classical_f1": round(classical_f1, 5),
            "classical_roc_auc": round(classical_auc, 5),
            "classical_average_precision": round(classical_ap, 5),
            "f1_ratio": round(float(f1_mean.mean() / classical_f1), 5),
            "roc_auc_ratio": round(float(auc_mean.mean() / classical_auc), 5),
            "average_precision_ratio": round(float(ap_mean.mean() / classical_ap), 5),
            "classical_oracle_pct_of_learned_honest_f1": round(
                100 * classical_ceiling / float(f1_mean.mean()), 2),
        },
        "threshold_boundary": {
            "n_at_boundary": int(sum(r["threshold_at_grid_boundary"] for r in results)),
            "chosen": {str(r["seed"]): r["chosen_threshold"] for r in results},
        },
        "runs": results,
        "wall_clock_seconds": round(time.time() - started, 1),
    }
    output = ARTIFACTS / "14_headline_arm_record.json"
    output.write_text(json.dumps(record, indent=1))
    print()
    print(f"wrote {output.relative_to(PROJECT_ROOT)}  "
          f"({record['wall_clock_seconds']:.0f}s wall, {len(results)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
