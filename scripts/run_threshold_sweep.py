"""Post-hoc threshold analysis on the saved headline-arm checkpoints: closes RD-04 and RD-08.

Why this script exists
----------------------
`RD-20260729-04` found the threshold grid censored at 0.95, and `13band_seed0` selected exactly that
maximum -- so its reported F1 may be a censored value rather than an optimum. The obvious fix, widening
the grid, could not be applied inside `scripts/run_headline_arm.py` without breaking the determinism
check against E008, which was the more valuable measurement.

This script resolves that tension. It re-scores the **saved checkpoints** -- no retraining, identical
weights -- under:

1. the **original** grid `linspace(0.05, 0.95, 37)`, to reproduce the run and prove the path is faithful;
2. an **extended** grid to 0.999, answering whether the censored optimum mattered;
3. a **per-pair oracle** sweep, which supplies the learned ceiling for the 4-seed headline arm and so
   completes the matched 2x2 of {classical, learned} x {honest, oracle} that `RD-20260729-08` asked for
   and E014 could only build from a single seed.

Every threshold is still chosen on the **3 validation cities**, never on test -- the extended grid
widens the search, it does not relax the protocol. The oracle sweep is a labelled per-pair upper bound
and is reported as a bound, never as a result.

This is only possible because `ExperimentConfig.checkpoint_dir` now saves weights plus the normaliser
statistics (`RD-20260729-05`). A2's weights were discarded, which is why E011 could not be corrected on
its own arm.

Usage
-----
    .venv/bin/python scripts/run_threshold_sweep.py

Writes `artifacts/15_threshold_sweep_record.json`.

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
CHECKPOINT_DIR = ARTIFACTS / "checkpoints"

VALIDATION_CITIES = frozenset({"nantes", "rennes", "beihai"})
ORIGINAL_GRID = tuple(np.linspace(0.05, 0.95, 37).round(6).tolist())
# Extended upward only: RD-04's concern is censoring at the TOP, and pos_weight=40 inflates
# probabilities so the useful region is high. Denser near 1.0 where the boundary runs.
EXTENDED_GRID = tuple(sorted(set(
    np.linspace(0.05, 0.95, 37).round(6).tolist()
    + np.linspace(0.955, 0.999, 45).round(6).tolist()
)))
ORACLE_STEPS = 60


def stitched_probabilities(checkpoint: dict, records: list[dict], device) -> dict[str, np.ndarray]:
    """Run one saved checkpoint over a split and stitch tile predictions onto whole images."""
    tile_size, stride = int(checkpoint["tile_size"]), int(checkpoint["stride"])
    band_indices = [SENTINEL2_BAND_ORDER.index(b) for b in checkpoint["bands"]]
    tiles = concatenate_tilesets([
        tile_pair(r["date1"][band_indices], r["date2"][band_indices], r["mask"],
                  tile_size=tile_size, stride=stride, pair_id=r["idx"], pair_name=r["city"])
        for r in records
    ])
    normaliser = BandNormaliser()
    normaliser.mean_ = np.asarray(checkpoint["normaliser_mean"], dtype=np.float32)
    normaliser.std_ = np.asarray(checkpoint["normaliser_std"], dtype=np.float32)
    x1, x2 = normaliser.transform(tiles)
    model = SiameseUNet(len(checkpoint["bands"]), 24, 0.15).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    probabilities = predict_tiles(model, torch.from_numpy(x1), torch.from_numpy(x2), device)
    return stitch_to_images(records, tiles, probabilities, tile_size, stride)


def choose_on_validation(images: dict[str, np.ndarray], records: list[dict],
                         grid) -> tuple[float, float]:
    """Pick the threshold maximising mean per-city F1 on the VALIDATION cities only."""
    best_threshold, best_score = float(grid[0]), -1.0
    for threshold in grid:
        scores = [f1(confusion_matrix(images[r["city"]] > threshold, r["mask"])) for r in records]
        mean_score = float(np.nanmean(scores))
        if mean_score > best_score:
            best_score, best_threshold = mean_score, float(threshold)
    return best_threshold, best_score


def oracle_best_f1(score: np.ndarray, mask: np.ndarray) -> float:
    """ORACLE per-pair upper bound. Same sweep procedure as notebook 04 and E014."""
    finite = score[np.isfinite(score)]
    low, high = np.percentile(finite, [50.0, 99.95])
    best = -1.0
    for cut in np.linspace(low, high, ORACLE_STEPS):
        value = f1(confusion_matrix(score > cut, mask))
        if np.isfinite(value) and value > best:
            best = float(value)
    return best


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()
    tune_cpu_threads()
    device = select_device()

    checkpoints = sorted(CHECKPOINT_DIR.glob("13band_seed*.pt"))
    if not checkpoints:
        LOGGER.error("no 13-band checkpoints in %s -- run scripts/run_headline_arm.py first",
                     CHECKPOINT_DIR)
        return 1
    LOGGER.info("found %d checkpoints | original grid %d points, extended %d points",
                len(checkpoints), len(ORIGINAL_GRID), len(EXTENDED_GRID))

    train_records = load_split("train", correct_offset=False)
    test_records = load_split("test", correct_offset=False)
    validation_records = [r for r in train_records if r["city"] in VALIDATION_CITIES]

    headline = json.loads((ARTIFACTS / "14_headline_arm_record.json").read_text())
    stored_f1 = {r["seed"]: r["test_summary"]["f1"]["mean"] for r in headline["runs"]}
    stored_threshold = {r["seed"]: r["chosen_threshold"] for r in headline["runs"]}

    rows = []
    max_reproduction_error = 0.0
    for path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        seed = int(checkpoint["seed"])
        validation_images = stitched_probabilities(checkpoint, validation_records, device)
        test_images = stitched_probabilities(checkpoint, test_records, device)

        entry = {"seed": seed, "checkpoint": path.name}
        for label, grid in (("original", ORIGINAL_GRID), ("extended", EXTENDED_GRID)):
            threshold, validation_f1 = choose_on_validation(validation_images, validation_records, grid)
            test_f1 = float(np.nanmean([
                all_metrics(test_images[r["city"]] > threshold, r["mask"])["f1"]
                for r in test_records
            ]))
            entry[label] = {
                "chosen_threshold": round(threshold, 6),
                "validation_f1": round(validation_f1, 5),
                "test_f1": round(test_f1, 5),
                "at_grid_boundary": bool(threshold in (min(grid), max(grid))),
            }
        entry["oracle"] = {
            "test_f1": round(float(np.nanmean([
                oracle_best_f1(test_images[r["city"]], r["mask"]) for r in test_records
            ])), 5),
        }
        deviation = abs(entry["original"]["test_f1"] - stored_f1[seed])
        max_reproduction_error = max(max_reproduction_error, deviation)
        entry["reproduces_run_record"] = {
            "stored_test_f1": stored_f1[seed],
            "stored_threshold": stored_threshold[seed],
            "abs_deviation": round(deviation, 6),
        }
        rows.append(entry)
    rows.sort(key=lambda r: r["seed"])

    print()
    print(f"GATE: max |re-scored test F1 - run record| = {max_reproduction_error:.6f}")
    if max_reproduction_error > 1e-4:
        print("GATE FAILED -- the re-scoring path does not reproduce the run. Nothing written.")
        return 1
    print("GATE PASSED -- identical weights, identical pipeline, so the comparisons below are clean.")

    print()
    print("=" * 92)
    print("RD-20260729-04 -- did censoring the grid at 0.95 cost anything?")
    print("thresholds chosen on the 3 VALIDATION cities in both cases; only the search range differs")
    print("=" * 92)
    print(f"{'seed':<6}{'orig thr':>10}{'orig test F1':>14}{'ext thr':>10}"
          f"{'ext test F1':>13}{'delta F1':>11}{'moved?':>9}")
    print("-" * 92)
    for r in rows:
        moved = r["extended"]["chosen_threshold"] != r["original"]["chosen_threshold"]
        print(f"{r['seed']:<6}{r['original']['chosen_threshold']:>10.3f}"
              f"{r['original']['test_f1']:>14.5f}{r['extended']['chosen_threshold']:>10.3f}"
              f"{r['extended']['test_f1']:>13.5f}"
              f"{r['extended']['test_f1'] - r['original']['test_f1']:>+11.5f}"
              f"{('YES' if moved else '-'):>9}")
    orig_mean = float(np.mean([r["original"]["test_f1"] for r in rows]))
    ext_mean = float(np.mean([r["extended"]["test_f1"] for r in rows]))
    oracle_mean = float(np.mean([r["oracle"]["test_f1"] for r in rows]))
    print("-" * 92)
    print(f"{'mean':<6}{'':>10}{orig_mean:>14.5f}{'':>10}{ext_mean:>13.5f}"
          f"{ext_mean - orig_mean:>+11.5f}")
    n_moved = sum(1 for r in rows
                  if r["extended"]["chosen_threshold"] != r["original"]["chosen_threshold"])
    print(f"\nthresholds that moved when the grid was widened: {n_moved} of {len(rows)}")

    baselines = json.loads((ARTIFACTS / "04_baselines_record.json").read_text())
    classical_honest = baselines["honest_test_results"]["absdiff_corrected"]["f1"]["mean"]
    classical_oracle = baselines["threshold_transfer"]["absdiff_corrected"]["oracle_bestf1"]

    print()
    print("=" * 92)
    print("RD-20260729-08 -- the matched 2x2, now on the 4-SEED HEADLINE ARM")
    print("=" * 92)
    print(f"{'arm':<34}{'honest threshold':>18}{'oracle threshold':>18}{'lost to threshold':>20}")
    print("-" * 92)
    print(f"{'classical absdiff_corrected':<34}{classical_honest:>18.4f}{classical_oracle:>18.4f}"
          f"{100 * (classical_oracle - classical_honest) / classical_oracle:>19.1f}%")
    print(f"{'learned 13-band, 4 seeds':<34}{orig_mean:>18.4f}{oracle_mean:>18.4f}"
          f"{100 * (oracle_mean - orig_mean) / oracle_mean:>19.1f}%")
    print("-" * 92)
    print(f"{'ratio, learned / classical':<34}{orig_mean / classical_honest:>18.4f}"
          f"{oracle_mean / classical_oracle:>18.4f}")

    record = {
        "script": "scripts/run_threshold_sweep.py",
        "addresses": ["RD-20260729-04", "RD-20260729-08", "READ_ACROSS R5"],
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm": "13 bands, 4 seeds (the headline arm), re-scored from saved checkpoints",
        "methodology": {
            "no_retraining": True,
            "weights": [r["checkpoint"] for r in rows],
            "original_grid": f"linspace(0.05, 0.95, 37) -- {len(ORIGINAL_GRID)} points",
            "extended_grid": f"original plus linspace(0.955, 0.999, 45) -- {len(EXTENDED_GRID)} points",
            "threshold_chosen_on": "the 3 validation cities only, for BOTH grids -- protocol unchanged",
            "oracle_sweep": f"per-pair, {ORACLE_STEPS} steps over percentile [50, 99.95], as notebook 04",
            "oracle_is_a_bound_not_a_result": True,
            "gate": "re-scored test F1 reproduced against 14_headline_arm_record.json",
            "max_reproduction_error": round(max_reproduction_error, 6),
            "metric_type": "PIXEL-counting, whole-image, mean per pair",
            "data_provenance": "real",
        },
        "per_seed": rows,
        "summary": {
            "original_grid_test_f1_mean": round(orig_mean, 5),
            "extended_grid_test_f1_mean": round(ext_mean, 5),
            "delta": round(ext_mean - orig_mean, 5),
            "n_thresholds_moved": n_moved,
            "learned_oracle_test_f1_mean": round(oracle_mean, 5),
        },
        "matched_2x2_f1_4seed": {
            "classical": {"honest": round(classical_honest, 5), "oracle": round(classical_oracle, 5)},
            "learned": {"honest": round(orig_mean, 5), "oracle": round(oracle_mean, 5)},
            "ratio_learned_over_classical": {
                "honest": round(orig_mean / classical_honest, 5),
                "oracle": round(oracle_mean / classical_oracle, 5),
            },
            "pct_lost_to_threshold_choice": {
                "classical": round(100 * (classical_oracle - classical_honest) / classical_oracle, 2),
                "learned": round(100 * (oracle_mean - orig_mean) / oracle_mean, 2),
            },
        },
        "seconds": round(time.time() - started, 1),
    }
    output = ARTIFACTS / "15_threshold_sweep_record.json"
    output.write_text(json.dumps(record, indent=1))
    print()
    print(f"wrote {output.relative_to(PROJECT_ROOT)}  ({record['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
