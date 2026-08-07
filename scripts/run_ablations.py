"""
run_ablations.py — ablations A1 (multi-seed) and A2 (band subset) from docs/EXPERIMENT_LOG.md.

FROZEN FOR PROVENANCE -- do not add features here (RD-20260729-16)
-----------------------------------------------------------------
This script produced the numbers in `artifacts/07_ablation_record.json` (E008), including the
project's headline arm. It implements training, threshold selection and stitching **inline**, and
`src/remsense/experiment.py` now implements the same pipeline as the maintained path.

Keep this file frozen so E008's provenance stays intact. **Any fix — the threshold grid, test average
precision, checkpoint saving — belongs in `remsense.experiment` and will NOT reach this script.** If a
change must apply to E008's arms, re-run them through `ChangeDetectionExperiment` rather than editing
here, and report both numbers.

The two implementations were checked against each other and agree **exactly**: 10-band test F1
`0.40844 / 0.44714 / 0.45542 / 0.41537` from this script matches `remsense.experiment` to five decimal
places on all four seeds (landmine 10, `RD-20260729-09`). That agreement is what makes freezing safe
rather than merely convenient.

Why this exists
---------------
Notebook 05 reported that a Siamese U-Net beats this project's classical baseline by **1.51x** in
mean per-pair F1. That number is now quoted in `README.md`, and it rests on **one training run** --
while a prototype of the same experiment reached 0.398 instead of 0.358, a gap of 0.04 F1, which is
roughly a third of the entire improvement over baseline. So the headline is stated more precisely
than the evidence supports.

This script runs the two cheapest checks that bear on it:

**A1 — multi-seed.** Train the identical architecture at several seeds and report the spread of the
final test F1. This answers: is "1.51x" a measurement, or was that run lucky?

**A2 — band subset.** Notebook 01 measured that B01, B09 and B10 are *atmospheric* bands carrying
~0.9% of B08's signal level and 6.5x less spatial contrast than the surface bands. So a model given
all 13 must learn to ignore three near-empty channels. Dropping them should be neutral or positive.
If it is clearly positive, the 13-band default was costing accuracy; if clearly negative, those
bands carry more than the signal-level statistic suggests.

Design decisions, so the comparison is fair
-------------------------------------------
- **Epoch count and every hyperparameter are identical to notebook 05** (24 epochs, batch 16,
  AdamW lr 1.5e-3 wd 3e-4, cosine schedule, pos_weight from the fit split, weighted BCE + Dice,
  flip/rot90 augmentation). A1's numbers are therefore directly comparable to notebook 05's.
- **Both arms share seeds**, so A2 is a paired comparison rather than two independent samples.
- Same city splits, same tiling, same val-tuned-threshold procedure, same whole-image stitching.
- The normaliser is refitted per arm, because the band set changes.

Usage
-----
    .venv/bin/python scripts/run_ablations.py --seeds 0 1 2 3
    .venv/bin/python scripts/run_ablations.py --seeds 0 --epochs 4      # smoke test

Writes `artifacts/07_ablation_record.json`.

Author: autonomous research run
Date: 2026-07-29
"""

# Group 1: standard library
import argparse
import json
import logging
import os
import time
import warnings
from pathlib import Path

# Group 2: third-party
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
from sklearn.metrics import average_precision_score  # noqa: E402
from torchgeo.datasets import OSCD  # noqa: E402

# Group 3: internal
from remsense.io_stac import SENTINEL2_BAND_ORDER  # noqa: E402
from remsense.metrics import all_metrics, confusion_matrix, f1  # noqa: E402
from remsense.tiling import (  # noqa: E402
    BandNormaliser,
    concatenate_tilesets,
    split_tiles_by_pair,
    tile_indices,
    tile_pair,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
OSCD_ROOT = PROJECT_ROOT / "data" / "oscd"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
TILE, STRIDE = 96, 48
VALIDATION_CITIES = {"nantes", "rennes", "beihai"}

# Notebook 01 measured these three as atmospheric rather than surface bands.
ATMOSPHERIC_BANDS = ("B01", "B09", "B10")
SURFACE_BANDS = tuple(b for b in SENTINEL2_BAND_ORDER if b not in ATMOSPHERIC_BANDS)

# The floor to beat, measured in notebook 04 on the same 10 test pairs.
BASELINE_F1 = 0.237
BASELINE_IOU = 0.143


def city_of(entry: dict) -> str:
    return str(entry["images1"][0]).split("Images" + os.sep)[1].split(os.sep)[0]


def load_split(split: str) -> list[dict]:
    dataset = OSCD(root=str(OSCD_ROOT), split=split, download=False)
    records = []
    for i in range(len(dataset)):
        sample = dataset[i]
        records.append({
            "idx": i,
            "city": city_of(dataset.files[i]),
            "date1": sample["image"][0].numpy().astype(np.float32),
            "date2": sample["image"][1].numpy().astype(np.float32),
            "mask": sample["mask"][0].numpy().astype(bool),
        })
    return records


def build_tiles(records: list[dict], band_indices: list[int]):
    return concatenate_tilesets([
        tile_pair(r["date1"][band_indices], r["date2"][band_indices], r["mask"],
                  tile_size=TILE, stride=STRIDE, pair_id=r["idx"], pair_name=r["city"])
        for r in records
    ])


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class SiameseUNet(nn.Module):
    """Identical to notebook 05's architecture, parameterised by input band count."""

    def __init__(self, n_bands: int, base: int = 24, dropout: float = 0.15) -> None:
        super().__init__()
        self.encode1 = ConvBlock(n_bands, base)
        self.encode2 = ConvBlock(base, base * 2, dropout)
        self.encode3 = ConvBlock(base * 2, base * 4, dropout)
        self.pool = nn.MaxPool2d(2)
        self.decode2 = ConvBlock(base * 4 + base * 2, base * 2, dropout)
        self.decode1 = ConvBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, 1, 1)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def encode(self, x: torch.Tensor):
        level1 = self.encode1(x)
        level2 = self.encode2(self.pool(level1))
        level3 = self.encode3(self.pool(level2))
        return level1, level2, level3

    def forward(self, date1: torch.Tensor, date2: torch.Tensor) -> torch.Tensor:
        a1, a2, a3 = self.encode(date1)
        b1, b2, b3 = self.encode(date2)
        y = self.decode2(torch.cat([self.upsample((a3 - b3).abs()), (a2 - b2).abs()], dim=1))
        y = self.decode1(torch.cat([self.upsample(y), (a1 - b1).abs()], dim=1))
        return self.head(y)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    intersection = 2.0 * (probability * target).sum(dim=(1, 2, 3)) + eps
    union = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return (1.0 - intersection / union).mean()


def augment(date1, date2, target, generator):
    if torch.rand(1, generator=generator).item() < 0.5:
        date1, date2, target = (torch.flip(t, [-1]) for t in (date1, date2, target))
    if torch.rand(1, generator=generator).item() < 0.5:
        date1, date2, target = (torch.flip(t, [-2]) for t in (date1, date2, target))
    turns = int(torch.randint(0, 4, (1,), generator=generator).item())
    if turns:
        date1, date2, target = (torch.rot90(t, turns, [-2, -1]) for t in (date1, date2, target))
    return date1, date2, target


def predict_tiles(model, x1, x2, batch_size: int = 48) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for i in range(0, len(x1), batch_size):
            logits = model(x1[i:i + batch_size].to(DEVICE), x2[i:i + batch_size].to(DEVICE))
            outputs.append(torch.sigmoid(logits).cpu())
    return torch.cat(outputs).numpy()[:, 0]


def stitch_to_images(records, tiles, probabilities) -> dict[str, np.ndarray]:
    stitched = {}
    for record in records:
        height, width = record["mask"].shape
        accumulator = np.zeros((height, width), dtype=np.float64)
        counts = np.zeros((height, width), dtype=np.float64)
        positions = np.where(tiles.pair_ids == record["idx"])[0]
        corners = tile_indices(height, width, TILE, STRIDE)
        assert len(positions) == len(corners)
        for tile_index, (row, column) in zip(positions, corners):
            accumulator[row:row + TILE, column:column + TILE] += probabilities[tile_index]
            counts[row:row + TILE, column:column + TILE] += 1.0
        assert (counts > 0).all()
        stitched[record["city"]] = accumulator / counts
    return stitched


def run_one(seed: int, band_names: tuple[str, ...], train_records, test_records,
            epochs: int, batch_size: int = 16) -> dict:
    """Train and evaluate one configuration. Returns a result dict."""
    band_indices = [SENTINEL2_BAND_ORDER.index(b) for b in band_names]
    label = f"{len(band_names)}band_seed{seed}"
    started = time.time()

    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)

    train_tiles_all = build_tiles(train_records, band_indices)
    test_tiles = build_tiles(test_records, band_indices)
    validation_ids = {r["idx"] for r in train_records if r["city"] in VALIDATION_CITIES}
    fit_tiles, validation_tiles = split_tiles_by_pair(train_tiles_all, validation_ids)
    fit_records = [r for r in train_records if r["idx"] not in validation_ids]
    validation_records = [r for r in train_records if r["idx"] in validation_ids]

    normaliser = BandNormaliser().fit(fit_tiles)
    fit_x1, fit_x2 = normaliser.transform(fit_tiles)
    validation_x1, validation_x2 = normaliser.transform(validation_tiles)
    test_x1, test_x2 = normaliser.transform(test_tiles)

    fit_X1, fit_X2 = torch.from_numpy(fit_x1), torch.from_numpy(fit_x2)
    fit_Y = torch.from_numpy(fit_tiles.mask[:, None].astype(np.float32))
    validation_X1 = torch.from_numpy(validation_x1)
    validation_X2 = torch.from_numpy(validation_x2)
    test_X1, test_X2 = torch.from_numpy(test_x1), torch.from_numpy(test_x2)

    model = SiameseUNet(n_bands=len(band_names), base=24, dropout=0.15).to(DEVICE)
    n_parameters = sum(p.numel() for p in model.parameters())

    positive_rate = float(fit_tiles.mask.mean())
    pos_weight = torch.tensor([(1.0 - positive_rate) / positive_rate], device=DEVICE)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    validation_flat = validation_tiles.mask.ravel()
    best = {"ap": -1.0, "epoch": -1, "state": None}
    n_fit = len(fit_X1)
    ap_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(n_fit, generator=generator)
        for i in range(0, n_fit, batch_size):
            idx = permutation[i:i + batch_size]
            x1, x2, y = augment(fit_X1[idx], fit_X2[idx], fit_Y[idx], generator)
            x1, x2, y = x1.to(DEVICE), x2.to(DEVICE), y.to(DEVICE)
            logits = model(x1, x2)
            loss = bce_loss(logits, y) + dice_loss(logits, y)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        scheduler.step()

        validation_probability = predict_tiles(model, validation_X1, validation_X2)
        ap = float(average_precision_score(validation_flat, validation_probability.ravel()))
        ap_history.append(ap)
        if ap > best["ap"]:
            best = {"ap": ap, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])

    # Threshold tuned on the validation cities only, on stitched full images.
    validation_probability = predict_tiles(model, validation_X1, validation_X2)
    validation_images = stitch_to_images(validation_records, validation_tiles,
                                        validation_probability)
    best_threshold, best_validation_f1 = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 37):
        scores = [f1(confusion_matrix(validation_images[r["city"]] > threshold, r["mask"]))
                  for r in validation_records]
        mean_score = float(np.nanmean(scores))
        if mean_score > best_validation_f1:
            best_validation_f1, best_threshold = mean_score, float(threshold)

    # Single evaluation on test.
    test_probability = predict_tiles(model, test_X1, test_X2)
    test_images = stitch_to_images(test_records, test_tiles, test_probability)
    per_city = {}
    for record in test_records:
        per_city[record["city"]] = all_metrics(
            test_images[record["city"]] > best_threshold, record["mask"]
        )

    summary = {}
    for metric in ("f1", "iou", "precision", "recall"):
        values = np.array([m[metric] for m in per_city.values()], dtype=float)
        summary[metric] = {"mean": float(np.nanmean(values)), "std": float(np.nanstd(values))}

    elapsed = time.time() - started
    LOGGER.info(
        "%s: test F1 %.4f +- %.4f | IoU %.4f | best epoch %d (AP %.4f) | %.0fs",
        label, summary["f1"]["mean"], summary["f1"]["std"], summary["iou"]["mean"],
        best["epoch"], best["ap"], elapsed,
    )

    return {
        "label": label,
        "seed": seed,
        "n_bands": len(band_names),
        "bands": list(band_names),
        "n_parameters": int(n_parameters),
        "epochs": epochs,
        "best_epoch": best["epoch"],
        "best_val_average_precision": round(best["ap"], 5),
        "val_ap_min": round(float(min(ap_history)), 5),
        "val_ap_max": round(float(max(ap_history)), 5),
        "chosen_threshold": round(best_threshold, 4),
        "test_summary": {m: {k: round(v, 5) for k, v in d.items()} for m, d in summary.items()},
        "test_per_city_f1": {c: round(m["f1"], 5) for c, m in per_city.items()},
        "seconds": round(elapsed, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--epochs", type=int, default=24,
                        help="keep at 24 to stay comparable with notebook 05")
    args = parser.parse_args()

    LOGGER.info("device %s | seeds %s | epochs %d", DEVICE, args.seeds, args.epochs)
    LOGGER.info("arm A: all %d bands", len(SENTINEL2_BAND_ORDER))
    LOGGER.info("arm B: %d surface bands (dropping %s)", len(SURFACE_BANDS), ATMOSPHERIC_BANDS)

    train_records = load_split("train")
    test_records = load_split("test")

    results = []
    for seed in args.seeds:
        for band_names in (SENTINEL2_BAND_ORDER, SURFACE_BANDS):
            results.append(run_one(seed, band_names, train_records, test_records, args.epochs))

    # A1: spread across seeds, for the 13-band arm (the configuration notebook 05 reported).
    all_band_f1 = [r["test_summary"]["f1"]["mean"] for r in results if r["n_bands"] == 13]
    surface_f1 = [r["test_summary"]["f1"]["mean"] for r in results if r["n_bands"] == 10]
    all_band_iou = [r["test_summary"]["iou"]["mean"] for r in results if r["n_bands"] == 13]
    surface_iou = [r["test_summary"]["iou"]["mean"] for r in results if r["n_bands"] == 10]

    # A2: paired differences, seed by seed -- the correct comparison since seeds are shared.
    paired = []
    for seed in args.seeds:
        a = next(r for r in results if r["seed"] == seed and r["n_bands"] == 13)
        b = next(r for r in results if r["seed"] == seed and r["n_bands"] == 10)
        paired.append({
            "seed": seed,
            "f1_13band": a["test_summary"]["f1"]["mean"],
            "f1_10band": b["test_summary"]["f1"]["mean"],
            "difference_10_minus_13": b["test_summary"]["f1"]["mean"] - a["test_summary"]["f1"]["mean"],
        })

    record = {
        "script": "scripts/run_ablations.py",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": DEVICE.type,
        "config": {
            "seeds": args.seeds, "epochs": args.epochs,
            "identical_to_notebook_05": args.epochs == 24,
            "atmospheric_bands_dropped_in_arm_B": list(ATMOSPHERIC_BANDS),
        },
        "runs": results,
        "A1_multi_seed": {
            "question": "Is notebook 05's 1.51x-over-baseline figure stable across seeds?",
            "n_seeds": len(all_band_f1),
            "notebook_05_reported_f1": 0.3576,
            "f1_values": [round(v, 5) for v in all_band_f1],
            "f1_mean": round(float(np.mean(all_band_f1)), 5),
            "f1_std": round(float(np.std(all_band_f1)), 5),
            "f1_min": round(float(np.min(all_band_f1)), 5),
            "f1_max": round(float(np.max(all_band_f1)), 5),
            "f1_range": round(float(np.max(all_band_f1) - np.min(all_band_f1)), 5),
            "iou_mean": round(float(np.mean(all_band_iou)), 5),
            "iou_std": round(float(np.std(all_band_iou)), 5),
            "baseline_f1": BASELINE_F1,
            "ratio_mean": round(float(np.mean(all_band_f1)) / BASELINE_F1, 4),
            "ratio_min": round(float(np.min(all_band_f1)) / BASELINE_F1, 4),
            "ratio_max": round(float(np.max(all_band_f1)) / BASELINE_F1, 4),
            "all_seeds_beat_baseline": bool(np.min(all_band_f1) > BASELINE_F1),
        },
        "A2_band_subset": {
            "question": (
                "Do the 3 atmospheric bands (B01, B09, B10) help, hurt, or make no difference? "
                "Notebook 01 measured them at ~0.9% of B08's signal level."
            ),
            "paired_by_seed": paired,
            "f1_13band_mean": round(float(np.mean(all_band_f1)), 5),
            "f1_10band_mean": round(float(np.mean(surface_f1)), 5),
            "mean_paired_difference": round(
                float(np.mean([p["difference_10_minus_13"] for p in paired])), 5
            ),
            "std_paired_difference": round(
                float(np.std([p["difference_10_minus_13"] for p in paired])), 5
            ),
            "iou_13band_mean": round(float(np.mean(all_band_iou)), 5),
            "iou_10band_mean": round(float(np.mean(surface_iou)), 5),
            "n_seeds_where_10band_better": int(
                sum(1 for p in paired if p["difference_10_minus_13"] > 0)
            ),
            "parameters_13band": next(r["n_parameters"] for r in results if r["n_bands"] == 13),
            "parameters_10band": next(r["n_parameters"] for r in results if r["n_bands"] == 10),
        },
    }

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    output = ARTIFACTS / "07_ablation_record.json"
    output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    LOGGER.info("wrote %s", output)

    print("\n" + "=" * 72)
    print("A1 -- MULTI-SEED STABILITY (13 bands, config identical to notebook 05)")
    print("=" * 72)
    a1 = record["A1_multi_seed"]
    print(f"  notebook 05 reported : {a1['notebook_05_reported_f1']:.4f}")
    print(f"  this run, {a1['n_seeds']} seeds   : {a1['f1_values']}")
    print(f"  mean +- std          : {a1['f1_mean']:.4f} +- {a1['f1_std']:.4f}")
    print(f"  min .. max           : {a1['f1_min']:.4f} .. {a1['f1_max']:.4f}  "
          f"(range {a1['f1_range']:.4f})")
    print(f"  baseline floor       : {BASELINE_F1:.4f}")
    print(f"  ratio, mean          : {a1['ratio_mean']:.3f}x")
    print(f"  ratio, worst seed    : {a1['ratio_min']:.3f}x")
    print(f"  ratio, best seed     : {a1['ratio_max']:.3f}x")
    print(f"  every seed beats the baseline: {a1['all_seeds_beat_baseline']}")

    print("\n" + "=" * 72)
    print("A2 -- 13 BANDS vs 10 SURFACE BANDS (paired by seed)")
    print("=" * 72)
    a2 = record["A2_band_subset"]
    print(f"  {'seed':>6}{'13-band F1':>13}{'10-band F1':>13}{'difference':>13}")
    for p in a2["paired_by_seed"]:
        print(f"  {p['seed']:>6}{p['f1_13band']:>13.4f}{p['f1_10band']:>13.4f}"
              f"{p['difference_10_minus_13']:>+13.4f}")
    print(f"  {'mean':>6}{a2['f1_13band_mean']:>13.4f}{a2['f1_10band_mean']:>13.4f}"
          f"{a2['mean_paired_difference']:>+13.4f}")
    print(f"\n  mean paired difference : {a2['mean_paired_difference']:+.4f} "
          f"+- {a2['std_paired_difference']:.4f}")
    print(f"  seeds where 10-band wins: {a2['n_seeds_where_10band_better']} of "
          f"{len(a2['paired_by_seed'])}")
    print(f"  parameters: {a2['parameters_13band']:,} (13 band) vs "
          f"{a2['parameters_10band']:,} (10 band)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
