"""Read-across R5: recover threshold-free AUC for the learned detector from saved weights.

Why this script exists
----------------------
Notebook 04's central methodological point is that AUC and F1 answer different questions: AUC
measures score quality, F1 measures score quality *plus* threshold suitability, and 24.2% of
achievable F1 is lost to thresholding alone. Every learned-versus-classical comparison in this
project is nonetheless F1-only, because the learned arm never recorded AUC. So the headline 1.82x
cannot be decomposed into "better score" versus "better threshold".

`artifacts/05_siamese_unet_best.pt` turns out to carry everything needed to fix that without
retraining: the state dict, the architecture string, the fitted normaliser statistics, the tile
geometry and the chosen threshold.

Correctness gate
----------------
The script does not merely compute AUC. It first re-derives the per-city **F1** at the recorded
threshold and checks it against `artifacts/05_learned_record.json`. If the F1 values reproduce, the
inference path is faithful to notebook 05 and the AUC computed alongside them is trustworthy. If
they do not, the AUC is meaningless and the script says so rather than writing a record.

Usage
-----
    .venv/bin/python scripts/run_r5_auc.py

Writes `artifacts/10_learned_auc_record.json`. Inference only, seconds on MPS.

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
from sklearn.metrics import roc_auc_score

from remsense.experiment import (
    SiameseUNet,
    load_split,
    predict_tiles,
    select_device,
    stitch_to_images,
    tune_cpu_threads,
)
from remsense.io_stac import SENTINEL2_BAND_ORDER
from remsense.metrics import all_metrics
from remsense.tiling import BandNormaliser, concatenate_tilesets, tile_pair

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"

# Reproducing recorded F1 to this tolerance counts as a faithful inference path. The recorded
# values are rounded to 4 decimals, so anything below 1e-3 is agreement at the stored precision.
F1_TOLERANCE = 1e-3


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()
    tune_cpu_threads()
    device = select_device()

    checkpoint = torch.load(
        ARTIFACTS / "05_siamese_unet_best.pt", map_location="cpu", weights_only=False
    )
    learned = json.loads((ARTIFACTS / "05_learned_record.json").read_text())
    baselines = json.loads((ARTIFACTS / "04_baselines_record.json").read_text())

    tile_size = int(checkpoint["tile_size"])
    stride = int(checkpoint["stride"])
    threshold = float(checkpoint["chosen_threshold"])
    LOGGER.info("checkpoint: %s | tile %d stride %d | threshold %.3f | best epoch %d",
                checkpoint["architecture"], tile_size, stride, threshold, checkpoint["best_epoch"])

    # Notebook 05 used all 13 bands and did NOT offset-correct.
    band_indices = list(range(len(SENTINEL2_BAND_ORDER)))
    test_records = load_split("test", correct_offset=False)
    test_tiles = concatenate_tilesets([
        tile_pair(r["date1"][band_indices], r["date2"][band_indices], r["mask"],
                  tile_size=tile_size, stride=stride, pair_id=r["idx"], pair_name=r["city"])
        for r in test_records
    ])

    # Reuse the SAVED normaliser statistics. Refitting on test data would be leakage, and refitting
    # on train would not reproduce the notebook exactly.
    normaliser = BandNormaliser()
    normaliser.mean_ = np.asarray(checkpoint["normaliser_mean"], dtype=np.float32)
    normaliser.std_ = np.asarray(checkpoint["normaliser_std"], dtype=np.float32)
    test_x1, test_x2 = normaliser.transform(test_tiles)

    model = SiameseUNet(n_bands=13, base=24, dropout=0.15).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)

    probabilities = predict_tiles(
        model, torch.from_numpy(test_x1), torch.from_numpy(test_x2), device
    )
    images = stitch_to_images(test_records, test_tiles, probabilities, tile_size, stride)

    recorded_f1 = {city: entry["f1"] for city, entry in learned["evaluation"]["per_pair"].items()}
    rows = []
    max_deviation = 0.0
    for record in test_records:
        city = record["city"]
        probability_map = images[city]
        metrics = all_metrics(probability_map > threshold, record["mask"])
        auc = float(roc_auc_score(record["mask"].ravel(), probability_map.ravel()))
        deviation = abs(metrics["f1"] - recorded_f1[city])
        max_deviation = max(max_deviation, deviation)
        rows.append({
            "city": city,
            "f1_recomputed": round(metrics["f1"], 5),
            "f1_recorded": recorded_f1[city],
            "f1_deviation": round(deviation, 6),
            "iou": round(metrics["iou"], 5),
            "auc": round(auc, 5),
        })

    print()
    print("=" * 84)
    print("READ-ACROSS R5: learned detector, threshold-free AUC recovered from saved weights")
    print("=" * 84)
    print(f"{'city':<14}{'F1 recomputed':>15}{'F1 recorded':>13}{'deviation':>11}{'IoU':>9}{'AUC':>9}")
    print("-" * 84)
    for row in sorted(rows, key=lambda r: -r["auc"]):
        print(f"{row['city']:<14}{row['f1_recomputed']:>15.5f}{row['f1_recorded']:>13.5f}"
              f"{row['f1_deviation']:>11.6f}{row['iou']:>9.5f}{row['auc']:>9.5f}")

    print()
    print(f"CORRECTNESS GATE: max |F1 recomputed - F1 recorded| = {max_deviation:.6f} "
          f"(tolerance {F1_TOLERANCE})")
    if max_deviation > F1_TOLERANCE:
        print("GATE FAILED -- the inference path does not reproduce notebook 05. AUC not written.")
        LOGGER.error("refusing to write a record whose provenance cannot be established")
        return 1
    print("GATE PASSED -- inference path reproduces notebook 05, so the AUC below is trustworthy.")

    learned_auc = np.array([r["auc"] for r in rows], dtype=float)
    classical_auc = baselines["auc_by_scorer"][baselines["best_honest_scorer"]]
    classical_f1 = baselines["honest_test_results"][baselines["best_honest_scorer"]]["f1"]["mean"]
    learned_f1 = float(np.mean([r["f1_recomputed"] for r in rows]))

    print()
    print("THE DECOMPOSITION -- is the learned advantage a better SCORE or a better THRESHOLD?")
    print("-" * 84)
    print(f"{'arm':<34}{'mean test AUC':>15}{'mean test F1':>14}")
    print("-" * 84)
    print(f"{'classical ' + baselines['best_honest_scorer']:<34}"
          f"{classical_auc['test_mean']:>15.4f}{classical_f1:>14.4f}")
    print(f"{'learned Siamese U-Net (13 band)':<34}"
          f"{float(np.mean(learned_auc)):>15.4f}{learned_f1:>14.4f}")
    print("-" * 84)
    auc_ratio = float(np.mean(learned_auc)) / classical_auc["test_mean"]
    f1_ratio = learned_f1 / classical_f1
    print(f"{'ratio, learned / classical':<34}{auc_ratio:>15.4f}{f1_ratio:>14.4f}")

    record = {
        "script": "scripts/run_r5_auc.py",
        "read_across_id": "R5",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": (
            "The learned arm recorded F1 only. How much of its advantage over the classical floor "
            "is a better score (AUC) versus a better threshold?"
        ),
        "provenance": {
            "weights": "artifacts/05_siamese_unet_best.pt (notebook 05, seed 0, 13 bands)",
            "normaliser": "statistics loaded from the checkpoint, NOT refitted",
            "threshold": threshold,
            "correctness_gate": "per-city F1 reproduced against artifacts/05_learned_record.json",
            "max_f1_deviation": round(max_deviation, 6),
            "gate_tolerance": F1_TOLERANCE,
            "gate_passed": True,
            "metric_type": "PIXEL-counting, whole-image, stitched from overlapping tiles",
        },
        "per_city": rows,
        "learned_auc": {
            "mean": round(float(np.mean(learned_auc)), 5),
            "std": round(float(np.std(learned_auc)), 5),
            "min": round(float(np.min(learned_auc)), 5),
            "max": round(float(np.max(learned_auc)), 5),
        },
        "comparison": {
            "classical_scorer": baselines["best_honest_scorer"],
            "classical_test_auc_mean": round(classical_auc["test_mean"], 5),
            "classical_test_f1_mean": round(classical_f1, 5),
            "learned_test_auc_mean": round(float(np.mean(learned_auc)), 5),
            "learned_test_f1_mean": round(learned_f1, 5),
            "auc_ratio_learned_over_classical": round(auc_ratio, 5),
            "f1_ratio_learned_over_classical": round(f1_ratio, 5),
        },
        "caveat": (
            "This is the single-seed notebook 05 model (13 bands), not the 4-seed 10-band arm that "
            "supplies the 1.82x headline. The comparison here is to notebook 05's own 1.51x."
        ),
        "seconds": round(time.time() - started, 1),
    }
    output = ARTIFACTS / "10_learned_auc_record.json"
    output.write_text(json.dumps(record, indent=1))
    print()
    print(f"wrote {output.relative_to(PROJECT_ROOT)}  ({record['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
