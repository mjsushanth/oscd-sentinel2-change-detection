"""Read-across R1: does the atmospheric-band drop help the CLASSICAL baselines too?

Why this script exists
----------------------
Ablation A2 (item 11) established that dropping the three atmospheric bands B01, B09 and B10
improved the learned Siamese U-Net on 4 of 4 seeds. That band subset was only ever applied to
the learned arm. The classical baselines in notebook 04 -- including `absdiff_corrected`, which
supplies the headline "classical floor" of F1 0.237 -- still consume all 13 bands.

The published comparison therefore gives the learned model a band-selection advantage that the
floor it is measured against never received. This script removes that asymmetry by re-running
the two strongest classical scorers on the same 10-surface-band subset, under the identical
honest protocol used in notebook 04: the percentile is tuned on the 14 train pairs only and
reported on the 10 held-out test pairs.

Methodology is copied from notebook 04 deliberately rather than imported, so that a change to
the notebook cannot silently alter this record.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
from torchgeo.datasets import OSCD

from remsense.changedet import (
    absolute_difference,
    change_vector_magnitude,
    apply_threshold,
    percentile_threshold,
)
from remsense.io_stac import SENTINEL2_BAND_ORDER
from remsense.metrics import confusion_matrix, f1, iou, precision, recall

LOGGER = logging.getLogger("readacross")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
OSCD_ROOT = PROJECT_ROOT / "data" / "oscd"

# Identical to notebook 04.
PERCENTILE_GRID = [90.0, 93.0, 95.0, 96.0, 96.78, 97.5, 98.0, 99.0, 99.5]

# Identical to ablation A2 arm B.
ATMOSPHERIC_BANDS = ("B01", "B09", "B10")
SURFACE_BANDS = tuple(b for b in SENTINEL2_BAND_ORDER if b not in ATMOSPHERIC_BANDS)
SURFACE_INDEX = [SENTINEL2_BAND_ORDER.index(b) for b in SURFACE_BANDS]

SCORER_FUNCTIONS = {
    "absdiff_corrected": lambda d1, d2: absolute_difference(d1, d2, correct_offset=True),
    "cva_corrected": lambda d1, d2: change_vector_magnitude(d1, d2, correct_offset=True),
}


def city_of(entry: dict) -> str:
    """Recover a pair's city from its own file paths (index order is unsorted -- notebook 00)."""
    return str(entry["images1"][0]).split("Images" + os.sep)[1].split(os.sep)[0]


def load_split(split: str) -> list[dict]:
    dataset = OSCD(root=str(OSCD_ROOT), split=split, download=False)
    records = []
    for i in range(len(dataset)):
        sample = dataset[i]
        records.append({
            "city": city_of(dataset.files[i]),
            "split": split,
            "date1": sample["image"][0].numpy().astype(np.float32),
            "date2": sample["image"][1].numpy().astype(np.float32),
            "mask": sample["mask"][0].numpy().astype(bool),
        })
    return records


def metrics_of(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    matrix = confusion_matrix(predicted, truth)
    return {
        "f1": float(f1(matrix)),
        "iou": float(iou(matrix)),
        "precision": float(precision(matrix)),
        "recall": float(recall(matrix)),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()

    LOGGER.info("dropping %s -> %d surface bands", ATMOSPHERIC_BANDS, len(SURFACE_BANDS))
    train_pairs = load_split("train")
    test_pairs = load_split("test")
    LOGGER.info("loaded %d train and %d test pairs", len(train_pairs), len(test_pairs))

    # Score every pair under both band sets.
    for record in train_pairs + test_pairs:
        record["scores"] = {}
        for arm, index in (("13band", None), ("10band", SURFACE_INDEX)):
            date1 = record["date1"] if index is None else record["date1"][index]
            date2 = record["date2"] if index is None else record["date2"][index]
            for name, function in SCORER_FUNCTIONS.items():
                record["scores"][f"{name}__{arm}"] = function(date1, date2)
        # Free the cubes as we go; 24 pairs of 13-band float32 imagery is the memory peak.
        record["date1"] = None
        record["date2"] = None

    keys = sorted(train_pairs[0]["scores"])

    # Tune the percentile on TRAIN only, exactly as notebook 04 does.
    tuned: dict[str, float] = {}
    for key in keys:
        means = []
        for candidate in PERCENTILE_GRID:
            values = []
            for record in train_pairs:
                score = record["scores"][key]
                cutoff = percentile_threshold(score, candidate)
                values.append(f1(confusion_matrix(apply_threshold(score, cutoff), record["mask"])))
            means.append(float(np.nanmean(values)))
        tuned[key] = PERCENTILE_GRID[int(np.argmax(means))]
        LOGGER.info("%-28s tuned percentile p%s", key, tuned[key])

    # Report on TEST.
    results: dict[str, dict] = {}
    per_city: dict[str, dict] = {}
    for key in keys:
        rows = []
        cities = {}
        for record in test_pairs:
            score = record["scores"][key]
            cutoff = percentile_threshold(score, tuned[key])
            row = metrics_of(apply_threshold(score, cutoff), record["mask"])
            rows.append(row)
            cities[record["city"]] = round(row["f1"], 5)
        results[key] = {
            metric: {
                "mean": round(float(np.nanmean([r[metric] for r in rows])), 4),
                "std": round(float(np.nanstd([r[metric] for r in rows])), 4),
            }
            for metric in ("f1", "iou", "precision", "recall")
        }
        per_city[key] = cities

    print()
    print("=" * 78)
    print("READ-ACROSS R1: classical baselines, 13 bands vs 10 surface bands")
    print("honest protocol -- percentile tuned on 14 train pairs, reported on 10 test pairs")
    print("=" * 78)
    print(f"{'scorer / band set':<30}{'test F1':>16}{'test IoU':>16}{'percentile':>12}")
    print("-" * 78)
    for key in keys:
        row = results[key]
        print(f"{key:<30}"
              f"{row['f1']['mean']:>8.4f}+-{row['f1']['std']:<6.4f}"
              f"{row['iou']['mean']:>8.4f}+-{row['iou']['std']:<6.4f}"
              f"{'p' + str(tuned[key]):>12}")

    print()
    print("PAIRED PER-CITY COMPARISON (10band minus 13band, test F1)")
    print("-" * 78)
    deltas: dict[str, dict] = {}
    for name in SCORER_FUNCTIONS:
        a, b = per_city[f"{name}__13band"], per_city[f"{name}__10band"]
        per_city_delta = {city: round(b[city] - a[city], 5) for city in a}
        wins = sum(1 for v in per_city_delta.values() if v > 0)
        deltas[name] = {
            "per_city_delta": per_city_delta,
            "cities_improved": wins,
            "cities_total": len(per_city_delta),
            "mean_delta_f1": round(float(np.mean(list(per_city_delta.values()))), 5),
        }
        print(f"{name}: improved on {wins}/{len(per_city_delta)} cities, "
              f"mean delta F1 {deltas[name]['mean_delta_f1']:+.5f}")
        for city, value in sorted(per_city_delta.items(), key=lambda kv: -kv[1]):
            print(f"    {city:<14}{value:+.5f}")

    record = {
        "script": "scripts/run_readacross.py",
        "read_across_id": "R1",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": (
            "Ablation A2 dropped B01/B09/B10 for the LEARNED model only. Does the same drop "
            "help the CLASSICAL baselines, which still use all 13 bands and supply the "
            "headline floor?"
        ),
        "methodology": {
            "protocol": "identical to notebook 04: percentile tuned on 14 train pairs, reported on 10 test pairs",
            "percentile_grid": PERCENTILE_GRID,
            "bands_dropped_in_10band_arm": list(ATMOSPHERIC_BANDS),
            "surface_bands": list(SURFACE_BANDS),
            "metric_type": "PIXEL-counting (not object-counting)",
            "data_provenance": "real",
        },
        "tuned_percentile": tuned,
        "test_results": results,
        "per_city_test_f1": per_city,
        "paired_deltas": deltas,
        "seconds": round(time.time() - started, 1),
    }
    output = ARTIFACTS / "08_readacross_record.json"
    output.write_text(json.dumps(record, indent=1))
    print()
    print(f"wrote {output.relative_to(PROJECT_ROOT)}  ({record['seconds']}s)")


if __name__ == "__main__":
    main()
