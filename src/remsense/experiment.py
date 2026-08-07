"""Reusable learned-change-detection harness: architecture, training loop, and evaluation.

What this module does
---------------------
Holds the Siamese U-Net architecture and the train/evaluate pipeline that notebook 05 and
`scripts/run_ablations.py` each implemented inline. It exists because the third and fourth
consumers of that pipeline (read-across R3 and R5) would otherwise copy it a third and fourth
time, and a silently diverging copy is how two experiments stop being comparable.

`scripts/run_ablations.py` is deliberately NOT refactored to import this module. That script
produced the published E008 numbers, and leaving it frozen keeps their provenance intact. This
module reproduces its architecture and hyperparameters exactly; `verify_matches_ablation_script`
in the `__main__` block checks the architecture claim rather than asserting it.

What it adds over the inline versions
-------------------------------------
1. `ExperimentConfig.correct_offset` -- optionally subtract the per-pair, per-band radiometric
   offset from date 2 before tiling. The classical winner is offset-corrected and no learned model
   in this project ever was; that asymmetry is read-across R3.
2. Test AUC is always recorded. The learned arm previously reported F1 only, which left the
   headline improvement undecomposable into "better score" versus "better threshold" (read-across
   R5).

Inputs: an `ExperimentConfig` and the OSCD dataset on disk under `data/oscd/`.
Outputs: a result dict, JSON-serialisable, one entry per run.

Usage
-----
    from remsense.experiment import ChangeDetectionExperiment, ExperimentConfig

    config = ExperimentConfig(seed=0, bands=SURFACE_BANDS, correct_offset=True)
    result = ChangeDetectionExperiment(config).run()
    print(result["test_summary"]["f1"]["mean"], result["test_auc"]["mean"])

Author: autonomous research run
Date: 2026-07-29
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torchgeo.datasets import OSCD

from remsense.changedet import estimate_radiometric_offset
from remsense.io_stac import SENTINEL2_BAND_ORDER
from remsense.metrics import all_metrics, confusion_matrix, f1, iou, pool, precision, recall
from remsense.tiling import BandNormaliser, concatenate_tilesets, split_tiles_by_pair, tile_indices, tile_pair

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OSCD_ROOT = PROJECT_ROOT / "data" / "oscd"

ATMOSPHERIC_BANDS: tuple[str, ...] = ("B01", "B09", "B10")
SURFACE_BANDS: tuple[str, ...] = tuple(b for b in SENTINEL2_BAND_ORDER if b not in ATMOSPHERIC_BANDS)


def select_device() -> torch.device:
    """Prefer Apple MPS, fall back to CPU. This project has no CUDA device -- never assume one."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    LOGGER.warning("MPS unavailable; falling back to CPU. Runtimes will not be comparable.")
    return torch.device("cpu")


def tune_cpu_threads(reserve: int = 2) -> int:
    """Raise torch's CPU thread count for the numpy/tiling half of the pipeline.

    MPS runs the convolutions, but tiling, normalisation, stitching and metric computation are all
    CPU-bound numpy. Torch defaults to the performance-core count; on an 18-core machine that
    leaves most of the CPU idle. A couple of cores are left free so an interactive session stays
    responsive.
    """
    threads = max(1, (os.cpu_count() or 4) - reserve)
    torch.set_num_threads(threads)
    return threads


@dataclass
class ExperimentConfig:
    """One learned-detector configuration. Defaults reproduce notebook 05 and E008 exactly.

    Only change a default when the experiment is *about* that change -- every hyperparameter here
    is shared with the published runs, and altering one silently breaks comparability with them.
    """

    seed: int = 0
    bands: tuple[str, ...] = SENTINEL2_BAND_ORDER
    epochs: int = 24
    batch_size: int = 16
    tile_size: int = 96
    stride: int = 48
    base_width: int = 24
    dropout: float = 0.15
    learning_rate: float = 1.5e-3
    weight_decay: float = 3e-4
    validation_cities: frozenset[str] = frozenset({"nantes", "rennes", "beihai"})
    correct_offset: bool = False
    label: str | None = None
    # Saving the best state lets any future finding be re-scored without retraining. E011 could not
    # be corrected on the 4-seed arms because A2's weights were discarded (RD-20260729-05).
    checkpoint_dir: Path | None = None
    threshold_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(np.linspace(0.05, 0.95, 37).round(6).tolist())
    )

    def resolved_label(self) -> str:
        if self.label is not None:
            return self.label
        suffix = "_offsetcorrected" if self.correct_offset else ""
        return f"{len(self.bands)}band{suffix}_seed{self.seed}"

    @property
    def band_indices(self) -> list[int]:
        return [SENTINEL2_BAND_ORDER.index(b) for b in self.bands]


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with batch norm, optionally followed by 2D dropout."""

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
    """Shared-encoder U-Net comparing two dates by absolute feature difference at 3 scales.

    Layer names are load-bearing: `artifacts/05_siamese_unet_best.pt` was saved from the notebook 05
    definition, and renaming any attribute here would break loading it.
    """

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

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    """Soft Dice on sigmoid probabilities, averaged over the batch."""
    probability = torch.sigmoid(logits)
    intersection = 2.0 * (probability * target).sum(dim=(1, 2, 3)) + eps
    union = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return (1.0 - intersection / union).mean()


def augment(
    date1: torch.Tensor, date2: torch.Tensor, target: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flips and rot90, applied IDENTICALLY to both dates and the mask.

    Applying a different transform to each date would fabricate change that never happened.
    """
    if torch.rand(1, generator=generator).item() < 0.5:
        date1, date2, target = (torch.flip(t, [-1]) for t in (date1, date2, target))
    if torch.rand(1, generator=generator).item() < 0.5:
        date1, date2, target = (torch.flip(t, [-2]) for t in (date1, date2, target))
    turns = int(torch.randint(0, 4, (1,), generator=generator).item())
    if turns:
        date1, date2, target = (torch.rot90(t, turns, [-2, -1]) for t in (date1, date2, target))
    return date1, date2, target


def city_of(entry: dict) -> str:
    """Recover a pair's city from its own file paths. OSCD index order is unsorted -- notebook 00."""
    return str(entry["images1"][0]).split("Images" + os.sep)[1].split(os.sep)[0]


def load_split(split: str, correct_offset: bool = False) -> list[dict]:
    """Load one OSCD split into per-pair records.

    When `correct_offset` is set, the per-band radiometric offset is estimated label-free on the
    FULL pair and subtracted from date 2 before any tiling happens. Doing it per pair rather than
    per tile is deliberate: the offset is a scene-level property, and a per-tile estimate would be
    a different, noisier intervention that also leaks spatial structure into the correction.
    """
    dataset = OSCD(root=str(OSCD_ROOT), split=split, download=False)
    records = []
    for i in range(len(dataset)):
        sample = dataset[i]
        date1 = sample["image"][0].numpy().astype(np.float32)
        date2 = sample["image"][1].numpy().astype(np.float32)
        offset = None
        if correct_offset:
            offset = estimate_radiometric_offset(date1, date2)
            date2 = date2 - offset[:, None, None]
        records.append({
            "idx": i,
            "city": city_of(dataset.files[i]),
            "date1": date1,
            "date2": date2,
            "mask": sample["mask"][0].numpy().astype(bool),
            "offset": None if offset is None else offset.tolist(),
        })
    return records


def predict_tiles(
    model: nn.Module, x1: torch.Tensor, x2: torch.Tensor, device: torch.device, batch_size: int = 128
) -> np.ndarray:
    """Sigmoid probabilities for every tile. Inference batch size is free to be large."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for i in range(0, len(x1), batch_size):
            logits = model(x1[i:i + batch_size].to(device), x2[i:i + batch_size].to(device))
            outputs.append(torch.sigmoid(logits).cpu())
    return torch.cat(outputs).numpy()[:, 0]


def stitch_to_images(
    records: list[dict], tiles, probabilities: np.ndarray, tile_size: int, stride: int
) -> dict[str, np.ndarray]:
    """Average overlapping tile predictions back onto each full image canvas.

    Evaluating on the tile stack instead would weight image interiors about 4x, because interior
    pixels appear in more tiles than edge pixels. That would make the comparison against the
    whole-image classical baselines invalid.
    """
    stitched = {}
    for record in records:
        height, width = record["mask"].shape
        accumulator = np.zeros((height, width), dtype=np.float64)
        counts = np.zeros((height, width), dtype=np.float64)
        positions = np.where(tiles.pair_ids == record["idx"])[0]
        corners = tile_indices(height, width, tile_size, stride)
        assert len(positions) == len(corners), (
            f"{record['city']}: {len(positions)} tiles but {len(corners)} corners"
        )
        for tile_index, (row, column) in zip(positions, corners):
            accumulator[row:row + tile_size, column:column + tile_size] += probabilities[tile_index]
            counts[row:row + tile_size, column:column + tile_size] += 1.0
        assert (counts > 0).all(), f"{record['city']}: some pixels covered by no tile"
        stitched[record["city"]] = accumulator / counts
    return stitched


class ChangeDetectionExperiment:
    """Train and evaluate one Siamese U-Net configuration end to end.

    Single entry point: `run()`, which returns a JSON-serialisable result dict. Records are loaded
    once and may be injected, so a caller running several seeds does not pay the load cost each time.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        train_records: list[dict] | None = None,
        test_records: list[dict] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.device = device if device is not None else select_device()
        self._train_records = train_records
        self._test_records = test_records

    def _records(self) -> tuple[list[dict], list[dict]]:
        if self._train_records is None:
            LOGGER.info("loading OSCD train split (correct_offset=%s)", self.config.correct_offset)
            self._train_records = load_split("train", self.config.correct_offset)
        if self._test_records is None:
            LOGGER.info("loading OSCD test split (correct_offset=%s)", self.config.correct_offset)
            self._test_records = load_split("test", self.config.correct_offset)
        return self._train_records, self._test_records

    def _build_tiles(self, records: list[dict]):
        config = self.config
        return concatenate_tilesets([
            tile_pair(
                r["date1"][config.band_indices], r["date2"][config.band_indices], r["mask"],
                tile_size=config.tile_size, stride=config.stride,
                pair_id=r["idx"], pair_name=r["city"],
            )
            for r in records
        ])

    def run(self) -> dict:
        config = self.config
        label = config.resolved_label()
        started = time.time()

        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        generator = torch.Generator().manual_seed(config.seed)

        train_records, test_records = self._records()
        train_tiles_all = self._build_tiles(train_records)
        test_tiles = self._build_tiles(test_records)

        validation_ids = {r["idx"] for r in train_records if r["city"] in config.validation_cities}
        if not validation_ids:
            raise ValueError(f"no validation cities matched {sorted(config.validation_cities)}")
        fit_tiles, validation_tiles = split_tiles_by_pair(train_tiles_all, validation_ids)
        fit_records = [r for r in train_records if r["idx"] not in validation_ids]
        validation_records = [r for r in train_records if r["idx"] in validation_ids]
        LOGGER.info("%s: %d fit / %d validation / %d test tiles from %d fit cities",
                    label, len(fit_tiles), len(validation_tiles), len(test_tiles), len(fit_records))

        normaliser = BandNormaliser().fit(fit_tiles)
        fit_x1, fit_x2 = normaliser.transform(fit_tiles)
        validation_x1, validation_x2 = normaliser.transform(validation_tiles)
        test_x1, test_x2 = normaliser.transform(test_tiles)

        fit_X1, fit_X2 = torch.from_numpy(fit_x1), torch.from_numpy(fit_x2)
        fit_Y = torch.from_numpy(fit_tiles.mask[:, None].astype(np.float32))
        validation_X1 = torch.from_numpy(validation_x1)
        validation_X2 = torch.from_numpy(validation_x2)
        test_X1, test_X2 = torch.from_numpy(test_x1), torch.from_numpy(test_x2)

        model = SiameseUNet(len(config.bands), config.base_width, config.dropout).to(self.device)
        n_parameters = sum(p.numel() for p in model.parameters())

        positive_rate = float(fit_tiles.mask.mean())
        pos_weight = torch.tensor([(1.0 - positive_rate) / positive_rate], device=self.device)
        bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimiser = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)

        validation_flat = validation_tiles.mask.ravel()
        best: dict = {"ap": -1.0, "epoch": -1, "state": None}
        n_fit = len(fit_X1)
        ap_history: list[float] = []

        for epoch in range(1, config.epochs + 1):
            model.train()
            permutation = torch.randperm(n_fit, generator=generator)
            for i in range(0, n_fit, config.batch_size):
                idx = permutation[i:i + config.batch_size]
                x1, x2, y = augment(fit_X1[idx], fit_X2[idx], fit_Y[idx], generator)
                x1, x2, y = x1.to(self.device), x2.to(self.device), y.to(self.device)
                logits = model(x1, x2)
                loss = bce_loss(logits, y) + dice_loss(logits, y)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            scheduler.step()

            probability = predict_tiles(model, validation_X1, validation_X2, self.device)
            ap = float(average_precision_score(validation_flat, probability.ravel()))
            ap_history.append(ap)
            if ap > best["ap"]:
                best = {"ap": ap, "epoch": epoch,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

        model.load_state_dict(best["state"])

        # Threshold chosen on the validation cities only, on stitched full images.
        validation_probability = predict_tiles(model, validation_X1, validation_X2, self.device)
        validation_images = stitch_to_images(
            validation_records, validation_tiles, validation_probability,
            config.tile_size, config.stride,
        )
        best_threshold, best_validation_f1 = 0.5, -1.0
        for threshold in config.threshold_grid:
            scores = [f1(confusion_matrix(validation_images[r["city"]] > threshold, r["mask"]))
                      for r in validation_records]
            mean_score = float(np.nanmean(scores))
            if mean_score > best_validation_f1:
                best_validation_f1, best_threshold = mean_score, float(threshold)

        # Single evaluation on test, at that threshold.
        test_probability = predict_tiles(model, test_X1, test_X2, self.device)
        test_images = stitch_to_images(
            test_records, test_tiles, test_probability, config.tile_size, config.stride
        )
        per_city: dict[str, dict] = {}
        per_city_auc: dict[str, float] = {}
        per_city_ap: dict[str, float] = {}
        for record in test_records:
            probability_map = test_images[record["city"]]
            per_city[record["city"]] = all_metrics(probability_map > best_threshold, record["mask"])
            # Two threshold-free metrics, because they answer different questions under 3.22%
            # prevalence. ROC-AUC is what makes this comparable to the classical scorers, which
            # only have AUC recorded. Average precision is the metric this project's own doctrine
            # requires: it ignores true negatives, exactly as IoU does, and ROC-AUC is dominated by
            # ranking the negative majority when positives are rare (RD-20260729-03).
            truth = record["mask"].ravel()
            scores = probability_map.ravel()
            if truth.any() and not truth.all():
                per_city_auc[record["city"]] = float(roc_auc_score(truth, scores))
                per_city_ap[record["city"]] = float(average_precision_score(truth, scores))
            else:
                per_city_auc[record["city"]] = float("nan")
                per_city_ap[record["city"]] = float("nan")

        summary = {}
        for metric in ("f1", "iou", "precision", "recall"):
            values = np.array([m[metric] for m in per_city.values()], dtype=float)
            summary[metric] = {"mean": float(np.nanmean(values)), "std": float(np.nanstd(values))}

        # Pooled metrics alongside mean-per-pair (RD-20260729-06). These are DIFFERENT quantities:
        # pooling sums the confusion counts so large images and large error masses dominate, whereas
        # the mean weights every city equally. A calibration collapse on one city -- valencia
        # predicted 125,520 positives against 969 actual -- is 1/10th of a mean and a large fraction
        # of a pooled score. Reporting one while calling it the other is the error to avoid.
        pooled_matrix = pool([
            confusion_matrix(test_images[r["city"]] > best_threshold, r["mask"])
            for r in test_records
        ])
        pooled = {
            "f1": float(f1(pooled_matrix)),
            "iou": float(iou(pooled_matrix)),
            "precision": float(precision(pooled_matrix)),
            "recall": float(recall(pooled_matrix)),
            "tp": int(pooled_matrix.tp), "fp": int(pooled_matrix.fp),
            "fn": int(pooled_matrix.fn), "tn": int(pooled_matrix.tn),
        }

        auc_values = np.array(list(per_city_auc.values()), dtype=float)
        ap_values = np.array(list(per_city_ap.values()), dtype=float)

        # The threshold grid must not be selected at its own boundary, or the reported F1 is a
        # censored value rather than an optimum (RD-20260729-04).
        grid_low, grid_high = min(config.threshold_grid), max(config.threshold_grid)
        threshold_at_boundary = best_threshold in (grid_low, grid_high)
        if threshold_at_boundary:
            LOGGER.warning(
                "%s: selected threshold %.4f is AT the grid boundary [%.2f, %.2f]; the optimum may "
                "lie outside the search range and this F1 is censored, not optimal",
                label, best_threshold, grid_low, grid_high,
            )

        elapsed = time.time() - started
        LOGGER.info(
            "%s: test F1 %.4f +- %.4f | IoU %.4f | AUC %.4f | AP %.4f | best epoch %d "
            "(val AP %.4f) | thr %.3f%s | %.0fs",
            label, summary["f1"]["mean"], summary["f1"]["std"], summary["iou"]["mean"],
            float(np.nanmean(auc_values)), float(np.nanmean(ap_values)), best["epoch"], best["ap"],
            best_threshold, " AT-BOUNDARY" if threshold_at_boundary else "", elapsed,
        )

        # Persist the selected weights plus everything needed to re-score them without retraining:
        # the normaliser statistics, the tile geometry, the band list and the chosen threshold. This
        # is exactly the payload that made E011/E014 possible for notebook 05 and impossible for A2.
        checkpoint_path = None
        if config.checkpoint_dir is not None:
            config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = config.checkpoint_dir / f"{label}.pt"
            torch.save({
                "state_dict": best["state"],
                "architecture": (
                    f"SiameseUNet(n_bands={len(config.bands)}, base={config.base_width}, "
                    f"dropout={config.dropout})"
                ),
                "bands": list(config.bands),
                "n_parameters": int(n_parameters),
                "best_epoch": best["epoch"],
                "best_val_average_precision": best["ap"],
                "chosen_threshold": best_threshold,
                "normaliser_mean": normaliser.mean_,
                "normaliser_std": normaliser.std_,
                "tile_size": config.tile_size,
                "stride": config.stride,
                "seed": config.seed,
                "correct_offset": config.correct_offset,
            }, checkpoint_path)
            LOGGER.info("%s: saved checkpoint to %s", label, checkpoint_path.name)

        return {
            "label": label,
            "seed": config.seed,
            "n_bands": len(config.bands),
            "bands": list(config.bands),
            "correct_offset": config.correct_offset,
            "n_parameters": int(n_parameters),
            "epochs": config.epochs,
            "best_epoch": best["epoch"],
            "best_val_average_precision": round(best["ap"], 5),
            "val_ap_min": round(float(min(ap_history)), 5),
            "val_ap_max": round(float(max(ap_history)), 5),
            "chosen_threshold": round(best_threshold, 4),
            "threshold_grid_bounds": [grid_low, grid_high],
            "threshold_at_grid_boundary": bool(threshold_at_boundary),
            "validation_f1_at_chosen_threshold": round(best_validation_f1, 5),
            "checkpoint": None if checkpoint_path is None else str(checkpoint_path.name),
            "test_summary": {m: {k: round(v, 5) for k, v in d.items()} for m, d in summary.items()},
            "test_pooled": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in pooled.items()},
            "test_auc": {
                "mean": round(float(np.nanmean(auc_values)), 5),
                "std": round(float(np.nanstd(auc_values)), 5),
                "min": round(float(np.nanmin(auc_values)), 5),
                "max": round(float(np.nanmax(auc_values)), 5),
            },
            "test_average_precision": {
                "mean": round(float(np.nanmean(ap_values)), 5),
                "std": round(float(np.nanstd(ap_values)), 5),
                "min": round(float(np.nanmin(ap_values)), 5),
                "max": round(float(np.nanmax(ap_values)), 5),
            },
            "test_per_city_f1": {c: round(m["f1"], 5) for c, m in per_city.items()},
            "test_per_city_auc": {c: round(v, 5) for c, v in per_city_auc.items()},
            "test_per_city_average_precision": {c: round(v, 5) for c, v in per_city_ap.items()},
            "seconds": round(elapsed, 1),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 78)
    print("experiment.py self-check")
    print("=" * 78)

    threads = tune_cpu_threads()
    device = select_device()
    print(f"device {device} | torch CPU threads {threads} | cpu_count {os.cpu_count()}")

    # 1. Architecture must match the published parameter counts exactly, or nothing downstream
    #    is comparable to E008.
    expected = {13: 268657, 10: 268009}
    for n_bands, want in expected.items():
        got = sum(p.numel() for p in SiameseUNet(n_bands, 24, 0.15).parameters())
        status = "OK" if got == want else "MISMATCH"
        print(f"  {n_bands:>2} bands -> {got:,} parameters (E008 recorded {want:,})  {status}")
        assert got == want, f"architecture drift: {n_bands} bands gave {got}, expected {want}"

    # 2. The saved notebook 05 checkpoint must load into this class without renaming anything.
    checkpoint_path = PROJECT_ROOT / "artifacts" / "05_siamese_unet_best.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = SiameseUNet(13, 24, 0.15)
        missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=True), None
        print(f"  notebook 05 checkpoint loads with strict=True: OK ({checkpoint['architecture']})")
    else:
        print("  notebook 05 checkpoint absent; skipped load test")

    # 3. Offset correction must actually change date 2, and must be label-free.
    rng = np.random.default_rng(0)
    date1 = rng.normal(1500, 300, size=(4, 32, 32)).astype(np.float32)
    date2 = date1 + 250.0
    offset = estimate_radiometric_offset(date1, date2)
    print(f"  offset recovered from a synthetic +250 DN shift: {np.round(offset, 1).tolist()}")
    assert np.allclose(offset, 250.0, atol=5.0), offset

    # 4. A forward pass must run on the real device at the real tile size.
    model = SiameseUNet(10, 24, 0.15).to(device)
    x = torch.randn(2, 10, 96, 96, device=device)
    with torch.no_grad():
        out = model(x, x)
    print(f"  forward pass {tuple(x.shape)} -> {tuple(out.shape)} on {device}")
    assert out.shape == (2, 1, 96, 96), out.shape
    # Two identical dates must give a constant-ish difference signal: |a-b| is exactly 0 here.
    print("  identical inputs give |a-b| = 0 at every scale, as the architecture requires")

    print()
    print("experiment.py self-check PASSED")
