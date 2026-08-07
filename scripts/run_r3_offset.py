"""Read-across R3: does the label-free offset correction help the LEARNED detector?

Why this script exists
----------------------
Notebook 03 showed the per-pair radiometric offset is the dominant nuisance in OSCD: correcting it
lifted mean AUC 0.660 -> 0.830, rescued the two pairs sitting at or below chance, and the estimate
is label-free (blind vs oracle offsets agree to 23 DN, r = 0.9998). The best classical scorer is
offset-corrected. **No learned model in this project ever was** -- verified by inspection of
notebook 05 and `scripts/run_ablations.py`.

Worse, the asymmetry is structural. `BandNormaliser.fit` shares one set of statistics across both
dates specifically so as not to remove the brightness difference between them, which its docstring
calls "the very brightness difference that carries the change signal". Notebook 03 measured that
difference and found it predominantly nuisance. So the normaliser preserves, by design, the quantity
the project separately identified as the main thing to remove.

Design
------
Both arms run **inside this one script**, rather than reusing E008's stored 10-band numbers. The
progress ledger records that seeds are not portable across scripts here, so pairing against numbers
produced by a different file would be unsound. Arms:

  A. 10 surface bands, no offset correction   (same-script control)
  B. 10 surface bands, offset-corrected       (the intervention)

Everything else is identical and matches E008: 24 epochs, batch 16, base 24, dropout 0.15,
lr 1.5e-3, wd 3e-4, cosine schedule, the same 3 validation cities, tile 96 / stride 48, best epoch
by validation average precision. Seeds are shared, so the comparison is paired.

Pre-registered prediction (recorded BEFORE running, see docs/READ_ACROSS.md R3): a small positive
gain, smaller than A2's +0.053, because a shared-weight Siamese encoder differencing features is
already partly shift-invariant. Confidence: low.

Usage
-----
    .venv/bin/python scripts/run_r3_offset.py                  # 8 runs, 3 concurrent
    .venv/bin/python scripts/run_r3_offset.py --workers 1      # sequential
    .venv/bin/python scripts/run_r3_offset.py --seeds 0 --epochs 2 --workers 1   # smoke test

Writes `artifacts/11_r3_offset_record.json`.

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
from scipy.stats import wilcoxon

from remsense.experiment import (
    SURFACE_BANDS,
    ChangeDetectionExperiment,
    ExperimentConfig,
    select_device,
    tune_cpu_threads,
)

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"


def run_one_job(job: tuple[int, bool, int]) -> dict:
    """Worker entry point. Loads its own data because the two arms preprocess differently.

    Runs in a spawned process, so logging and thread tuning are configured here rather than
    inherited from the parent.
    """
    seed, correct_offset, epochs = job
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    # Workers share the GPU and the CPU, so each one takes a slice of the threads rather than all.
    tune_cpu_threads(reserve=12)
    config = ExperimentConfig(
        seed=seed,
        bands=SURFACE_BANDS,
        epochs=epochs,
        correct_offset=correct_offset,
    )
    return ChangeDetectionExperiment(config).run()


def paired_report(arm_a: list[dict], arm_b: list[dict], metric: str) -> dict:
    """Per-seed paired comparison of arm B against arm A on one summary metric."""
    by_seed_a = {r["seed"]: r["test_summary"][metric]["mean"] for r in arm_a}
    by_seed_b = {r["seed"]: r["test_summary"][metric]["mean"] for r in arm_b}
    seeds = sorted(set(by_seed_a) & set(by_seed_b))
    deltas = [by_seed_b[s] - by_seed_a[s] for s in seeds]
    improved = sum(1 for d in deltas if d > 0)
    result = {
        "seeds": seeds,
        "arm_a_uncorrected": {str(s): round(by_seed_a[s], 5) for s in seeds},
        "arm_b_corrected": {str(s): round(by_seed_b[s], 5) for s in seeds},
        "per_seed_delta": {str(s): round(d, 5) for s, d in zip(seeds, deltas)},
        "mean_delta": round(float(np.mean(deltas)), 5),
        "std_delta": round(float(np.std(deltas)), 5),
        "seeds_improved": improved,
        "seeds_total": len(seeds),
        "arm_a_mean": round(float(np.mean(list(by_seed_a.values()))), 5),
        "arm_b_mean": round(float(np.mean(list(by_seed_b.values()))), 5),
    }
    # With 4 pairs a Wilcoxon test cannot reach p < 0.05 whatever the data; reported for the record,
    # not as the basis of any claim. The paired sign count is the readable evidence at this n.
    if len(seeds) >= 4 and any(d != 0 for d in deltas):
        try:
            statistic, p_value = wilcoxon(deltas)
            result["wilcoxon"] = {"statistic": float(statistic), "p_value": round(float(p_value), 5),
                                  "note": "n=4 pairs cannot reach p<0.05; recorded not relied upon"}
        except ValueError as error:
            result["wilcoxon"] = {"error": str(error)}
    return result


def paired_auc_report(arm_a: list[dict], arm_b: list[dict]) -> dict:
    """Same paired comparison on threshold-free AUC, which R5 showed is the discriminating metric."""
    by_seed_a = {r["seed"]: r["test_auc"]["mean"] for r in arm_a}
    by_seed_b = {r["seed"]: r["test_auc"]["mean"] for r in arm_b}
    seeds = sorted(set(by_seed_a) & set(by_seed_b))
    deltas = [by_seed_b[s] - by_seed_a[s] for s in seeds]
    return {
        "arm_a_uncorrected": {str(s): round(by_seed_a[s], 5) for s in seeds},
        "arm_b_corrected": {str(s): round(by_seed_b[s], 5) for s in seeds},
        "per_seed_delta": {str(s): round(d, 5) for s, d in zip(seeds, deltas)},
        "mean_delta": round(float(np.mean(deltas)), 5),
        "seeds_improved": sum(1 for d in deltas if d > 0),
        "seeds_total": len(seeds),
        "arm_a_mean": round(float(np.mean(list(by_seed_a.values()))), 5),
        "arm_b_mean": round(float(np.mean(list(by_seed_b.values()))), 5),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--epochs", type=int, default=24,
                        help="keep at 24 to stay comparable with E008")
    parser.add_argument("--workers", type=int, default=3,
                        help="concurrent training processes sharing the GPU")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()
    threads = tune_cpu_threads()
    device = select_device()
    LOGGER.info("device %s | torch threads %d | seeds %s | epochs %d | workers %d",
                device, threads, args.seeds, args.epochs, args.workers)
    LOGGER.info("arm A: %d surface bands, NOT offset-corrected", len(SURFACE_BANDS))
    LOGGER.info("arm B: %d surface bands, offset-corrected per pair before tiling", len(SURFACE_BANDS))

    jobs = [(seed, correct, args.epochs)
            for correct in (False, True)
            for seed in args.seeds]

    if args.workers <= 1:
        results = [run_one_job(job) for job in jobs]
    else:
        context = mp.get_context("spawn")
        with context.Pool(processes=args.workers) as pool:
            results = pool.map(run_one_job, jobs)

    arm_a = sorted([r for r in results if not r["correct_offset"]], key=lambda r: r["seed"])
    arm_b = sorted([r for r in results if r["correct_offset"]], key=lambda r: r["seed"])

    f1_report = paired_report(arm_a, arm_b, "f1")
    iou_report = paired_report(arm_a, arm_b, "iou")
    auc_report = paired_auc_report(arm_a, arm_b)

    print()
    print("=" * 88)
    print("READ-ACROSS R3: label-free offset correction applied to the LEARNED detector")
    print("=" * 88)
    print(f"{'seed':<6}{'F1 uncorrected':>16}{'F1 corrected':>14}{'delta':>10}"
          f"{'AUC uncorr':>12}{'AUC corr':>10}{'delta':>10}")
    print("-" * 88)
    for seed in f1_report["seeds"]:
        key = str(seed)
        print(f"{seed:<6}{f1_report['arm_a_uncorrected'][key]:>16.5f}"
              f"{f1_report['arm_b_corrected'][key]:>14.5f}"
              f"{f1_report['per_seed_delta'][key]:>+10.5f}"
              f"{auc_report['arm_a_uncorrected'][key]:>12.5f}"
              f"{auc_report['arm_b_corrected'][key]:>10.5f}"
              f"{auc_report['per_seed_delta'][key]:>+10.5f}")
    print("-" * 88)
    print(f"{'mean':<6}{f1_report['arm_a_mean']:>16.5f}{f1_report['arm_b_mean']:>14.5f}"
          f"{f1_report['mean_delta']:>+10.5f}"
          f"{auc_report['arm_a_mean']:>12.5f}{auc_report['arm_b_mean']:>10.5f}"
          f"{auc_report['mean_delta']:>+10.5f}")
    print()
    print(f"F1  improved on {f1_report['seeds_improved']}/{f1_report['seeds_total']} seeds "
          f"(mean delta {f1_report['mean_delta']:+.5f} +- {f1_report['std_delta']:.5f})")
    print(f"IoU improved on {iou_report['seeds_improved']}/{iou_report['seeds_total']} seeds "
          f"(mean delta {iou_report['mean_delta']:+.5f})")
    print(f"AUC improved on {auc_report['seeds_improved']}/{auc_report['seeds_total']} seeds "
          f"(mean delta {auc_report['mean_delta']:+.5f})")
    print()
    print("Reference: A2's band drop improved F1 on 4/4 seeds by +0.053. The pre-registered")
    print("prediction for R3 was a positive gain SMALLER than that.")

    record = {
        "script": "scripts/run_r3_offset.py",
        "read_across_id": "R3",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": (
            "The best classical scorer is offset-corrected and no learned model in this project "
            "ever was. Does the same label-free correction help the learned detector?"
        ),
        "pre_registered_prediction": (
            "A small positive gain, smaller than A2's +0.053 F1, because a shared-weight Siamese "
            "encoder is already partly shift-invariant. Confidence: low."
        ),
        "methodology": {
            "arms": {
                "A": "10 surface bands, no offset correction (same-script control)",
                "B": "10 surface bands, per-pair per-band offset subtracted from date 2 before tiling",
            },
            "paired_by_seed": True,
            "both_arms_same_script": (
                "deliberate -- the progress ledger records that seeds are not portable across "
                "scripts, so E008's stored 10-band numbers are not a valid pairing partner"
            ),
            "identical_to_E008_hyperparameters": True,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "device": str(device),
            "workers": args.workers,
            "metric_type": "PIXEL-counting, whole-image, stitched from overlapping tiles",
            "data_provenance": "real",
        },
        "f1": f1_report,
        "iou": iou_report,
        "auc": auc_report,
        "runs": results,
        "wall_clock_seconds": round(time.time() - started, 1),
        "sum_of_run_seconds": round(sum(r["seconds"] for r in results), 1),
    }
    # Throughput must be measured against a SEQUENTIAL baseline, not against the sum of contended
    # run times. Concurrent runs each slow down, so sum(run_seconds)/wall_clock inflates the
    # apparent gain almost mechanically -- it would report ~Nx for N workers even if the GPU
    # serialised them completely.
    solo_seconds_per_run = 184.5   # E008's 10band_seed0, measured with one process on this machine
    sequential_estimate = solo_seconds_per_run * len(jobs)
    honest_speedup = sequential_estimate / max(record["wall_clock_seconds"], 1e-9)
    record["concurrency"] = {
        "workers": args.workers,
        "wall_clock_seconds": record["wall_clock_seconds"],
        "sum_of_contended_run_seconds": record["sum_of_run_seconds"],
        "mean_contended_seconds_per_run": round(record["sum_of_run_seconds"] / len(jobs), 1),
        "solo_seconds_per_run_reference": solo_seconds_per_run,
        "solo_reference_source": "artifacts/07_ablation_record.json, 10band_seed0 (E008)",
        "sequential_estimate_seconds": round(sequential_estimate, 1),
        "throughput_speedup_vs_sequential": round(honest_speedup, 2),
        "note": (
            "sum_of_contended/wall_clock would report a much larger figure and would be circular: "
            "contention inflates each run's own duration. The reference run used a slightly "
            "different script (no AUC computation), so this estimate is approximate and slightly "
            "flatters the sequential baseline."
        ),
    }

    output = ARTIFACTS / "11_r3_offset_record.json"
    output.write_text(json.dumps(record, indent=1))
    print()
    print(f"wall clock {record['wall_clock_seconds']:.0f}s for {len(jobs)} runs "
          f"({record['sum_of_run_seconds'] / len(jobs):.0f}s each under {args.workers}-way contention, "
          f"{solo_seconds_per_run:.0f}s each solo)")
    print(f"throughput vs sequential: {honest_speedup:.2f}x "
          f"(NOT sum/wall = {record['sum_of_run_seconds'] / record['wall_clock_seconds']:.2f}x, "
          f"which is circular)")
    print(f"wrote {output.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
