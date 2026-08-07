"""Tests for `remsense.experiment` -- the shared learned-detector harness.

Scope: everything that can be checked WITHOUT training. Training is exercised by the scripts and
recorded in the experiment log; what needs pinning here is the machinery that would silently corrupt
a result rather than raise -- the architecture's parameter count, the stitching arithmetic, and the
augmentation's coupling of both dates to the mask.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from remsense.experiment import (
    ATMOSPHERIC_BANDS,
    SURFACE_BANDS,
    ExperimentConfig,
    SiameseUNet,
    augment,
    dice_loss,
    stitch_to_images,
)
from remsense.io_stac import SENTINEL2_BAND_ORDER
from remsense.tiling import tile_indices, tile_pair


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------

def test_surface_bands_excludes_exactly_the_three_atmospheric_bands() -> None:
    assert set(SENTINEL2_BAND_ORDER) - set(SURFACE_BANDS) == set(ATMOSPHERIC_BANDS)
    assert len(SURFACE_BANDS) == 10


def test_band_indices_follow_the_canonical_order_not_sorted_order() -> None:
    """B8A sorts after B08 alphabetically but sits between B08 and B09 in the real band order."""
    config = ExperimentConfig(bands=("B08", "B8A", "B09"))
    assert config.band_indices == [
        SENTINEL2_BAND_ORDER.index("B08"),
        SENTINEL2_BAND_ORDER.index("B8A"),
        SENTINEL2_BAND_ORDER.index("B09"),
    ]
    assert config.band_indices == sorted(config.band_indices)


def test_resolved_label_distinguishes_the_offset_corrected_arm() -> None:
    plain = ExperimentConfig(seed=2, bands=SURFACE_BANDS, correct_offset=False)
    corrected = ExperimentConfig(seed=2, bands=SURFACE_BANDS, correct_offset=True)
    assert plain.resolved_label() == "10band_seed2"
    assert corrected.resolved_label() == "10band_offsetcorrected_seed2"
    assert plain.resolved_label() != corrected.resolved_label()


def test_explicit_label_overrides_the_derived_one() -> None:
    assert ExperimentConfig(label="custom").resolved_label() == "custom"


def test_default_config_reproduces_the_published_hyperparameters() -> None:
    """E008's numbers depend on these. A silent default change breaks comparability."""
    config = ExperimentConfig()
    assert config.epochs == 24
    assert config.batch_size == 16
    assert config.tile_size == 96
    assert config.stride == 48
    assert config.base_width == 24
    assert config.dropout == pytest.approx(0.15)
    assert config.learning_rate == pytest.approx(1.5e-3)
    assert config.weight_decay == pytest.approx(3e-4)
    assert config.validation_cities == frozenset({"nantes", "rennes", "beihai"})
    assert config.correct_offset is False


# --------------------------------------------------------------------------------------------
# Architecture
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_bands,expected", [(13, 268657), (10, 268009)])
def test_parameter_count_matches_the_recorded_ablation_numbers(n_bands: int, expected: int) -> None:
    model = SiameseUNet(n_bands=n_bands, base=24, dropout=0.15)
    assert sum(p.numel() for p in model.parameters()) == expected


def test_output_is_one_logit_channel_at_input_resolution() -> None:
    model = SiameseUNet(n_bands=4, base=8, dropout=0.0).eval()
    x1 = torch.randn(3, 4, 32, 32)
    x2 = torch.randn(3, 4, 32, 32)
    with torch.no_grad():
        out = model(x1, x2)
    assert out.shape == (3, 1, 32, 32)


def test_identical_dates_give_a_featureless_interior() -> None:
    """The encoder is shared and compared by |a - b|, so two identical dates carry no signal.

    Not a tautology: it would fail if the two dates were ever routed through different weights.

    Checked on the INTERIOR only, and that caveat is the point. Every |a-b| feed is exactly zero, so
    the decoder sees a uniform input -- but its convolutions use zero padding, so border pixels mix
    in padding that interior pixels never see and come out different. The interior being constant is
    the real invariant; expecting the whole map to be constant is wrong, and this test was written
    that way first and failed.
    """
    torch.manual_seed(0)
    model = SiameseUNet(n_bands=3, base=8, dropout=0.0).eval()
    x = torch.randn(2, 3, 48, 48)
    with torch.no_grad():
        out = model(x, x)
    interior = out[..., 8:-8, 8:-8]
    assert interior.numel() > 0
    assert torch.allclose(interior, interior.flatten()[0].expand_as(interior), atol=1e-5)


def test_swapping_the_two_dates_leaves_the_output_unchanged() -> None:
    """|a - b| is symmetric, so the detector cannot know which date came first."""
    torch.manual_seed(0)
    model = SiameseUNet(n_bands=3, base=8, dropout=0.0).eval()
    x1, x2 = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        forward, reverse = model(x1, x2), model(x2, x1)
    assert torch.allclose(forward, reverse, atol=1e-5)


# --------------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------------

def test_dice_loss_is_near_zero_for_a_confident_correct_prediction() -> None:
    target = torch.zeros(1, 1, 8, 8)
    target[..., :4, :] = 1.0
    logits = torch.where(target > 0, torch.tensor(12.0), torch.tensor(-12.0))
    assert float(dice_loss(logits, target)) < 0.05


def test_dice_loss_is_large_for_a_confident_inverted_prediction() -> None:
    target = torch.zeros(1, 1, 8, 8)
    target[..., :4, :] = 1.0
    logits = torch.where(target > 0, torch.tensor(-12.0), torch.tensor(12.0))
    assert float(dice_loss(logits, target)) > 0.9


# --------------------------------------------------------------------------------------------
# Augmentation -- the failure here fabricates change, silently
# --------------------------------------------------------------------------------------------

def test_augment_applies_the_same_geometry_to_both_dates_and_the_mask() -> None:
    """If the two dates were transformed differently, the model would be taught invented change."""
    generator = torch.Generator().manual_seed(7)
    base = torch.arange(4 * 1 * 8 * 8, dtype=torch.float32).reshape(4, 1, 8, 8)
    for _ in range(25):
        # date2 is a fixed function of date1, so the relationship must survive the transform.
        date1 = base.clone()
        date2 = base.clone() * 2.0 + 1.0
        target = (base % 3 == 0).float()
        out1, out2, out_target = augment(date1, date2, target, generator)
        assert torch.allclose(out2, out1 * 2.0 + 1.0)
        assert torch.allclose(out_target, (out1 % 3 == 0).float())


def test_augment_preserves_shape_and_the_set_of_values() -> None:
    generator = torch.Generator().manual_seed(1)
    date1 = torch.randn(2, 3, 8, 8)
    date2 = torch.randn(2, 3, 8, 8)
    target = torch.randint(0, 2, (2, 1, 8, 8)).float()
    out1, out2, out_target = augment(date1.clone(), date2.clone(), target.clone(), generator)
    assert out1.shape == date1.shape and out2.shape == date2.shape
    assert out_target.shape == target.shape
    # Sort the FLATTENED tensors: flips and rotations move values between rows, so a per-row
    # sort (torch's default axis) would not be invariant.
    assert torch.allclose(out1.flatten().sort().values, date1.flatten().sort().values)


# --------------------------------------------------------------------------------------------
# Stitching -- landmine 12: tile-stack metrics are not whole-image metrics
# --------------------------------------------------------------------------------------------

def _one_pair_tileset(height: int, width: int, tile_size: int, stride: int):
    date1 = np.zeros((2, height, width), dtype=np.float32)
    date2 = np.zeros((2, height, width), dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    tiles = tile_pair(date1, date2, mask, tile_size=tile_size, stride=stride,
                      pair_id=0, pair_name="synthetic")
    record = {"idx": 0, "city": "synthetic", "mask": mask}
    return [record], tiles


def test_stitching_a_constant_prediction_returns_that_constant_everywhere() -> None:
    """Overlap counts differ across the canvas, so a constant is the cleanest invariant to check."""
    records, tiles = _one_pair_tileset(40, 40, tile_size=16, stride=8)
    probabilities = np.full((len(tiles), 16, 16), 0.375, dtype=np.float64)
    stitched = stitch_to_images(records, tiles, probabilities, 16, 8)
    assert stitched["synthetic"].shape == (40, 40)
    assert np.allclose(stitched["synthetic"], 0.375)


def test_stitching_averages_overlapping_tiles_rather_than_overwriting() -> None:
    """Give each tile its own value; every pixel must land on the mean of the tiles covering it."""
    height, width, tile_size, stride = 32, 32, 16, 8
    records, tiles = _one_pair_tileset(height, width, tile_size, stride)
    corners = tile_indices(height, width, tile_size, stride)
    probabilities = np.zeros((len(tiles), tile_size, tile_size), dtype=np.float64)
    for i in range(len(tiles)):
        probabilities[i] = float(i)

    stitched = stitch_to_images(records, tiles, probabilities, tile_size, stride)["synthetic"]

    accumulator = np.zeros((height, width))
    counts = np.zeros((height, width))
    for i, (row, column) in enumerate(corners):
        accumulator[row:row + tile_size, column:column + tile_size] += float(i)
        counts[row:row + tile_size, column:column + tile_size] += 1.0
    assert np.allclose(stitched, accumulator / counts)
    # The point of the test: interior pixels really are covered more than once.
    assert counts.max() > counts.min() >= 1


def test_stitching_raises_when_the_tile_count_does_not_match_the_geometry() -> None:
    """A silent mismatch here would misalign every prediction; it must fail loudly instead."""
    records, tiles = _one_pair_tileset(32, 32, tile_size=16, stride=8)
    probabilities = np.zeros((len(tiles), 16, 16), dtype=np.float64)
    with pytest.raises(AssertionError):
        # Claiming a different stride than the tiles were cut with changes the corner list.
        stitch_to_images(records, tiles, probabilities, 16, 16)
