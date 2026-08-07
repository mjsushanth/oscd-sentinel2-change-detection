"""
tiling.py — cut variable-sized bitemporal pairs into fixed tiles, and normalise them.

Why this module exists
----------------------
Three constraints established earlier in this project make naive batching impossible, and this
module is the response to all three:

1. **OSCD pairs are all different sizes.** Notebook 00 measured **23 distinct sizes across 24
   pairs**. A `(batch, channels, H, W)` tensor needs one H and one W, so something must cut them
   to a common shape. This module tiles.

2. **Change is spatially clustered, so splits must respect geography.** Notebook 03 measured
   `P(neighbour changed | changed)` at 0.765-0.933 against base rates of 0.3-3.8% — an
   autocorrelation **lift of 24x to 270x**. A random tile split would put a tile's neighbours in
   the other half, and a model could effectively look up the answer next door. So
   `split_tiles_by_pair` splits at the level of whole **pairs**, never tiles.

3. **Raw values are enormous.** Notebook 01 measured DN up to **36,017**. Feeding those into a
   network with standard initialisation produces huge activations and usually immediate
   divergence. `BandNormaliser` standardises per band, and — critically — fits its statistics on
   the **training tiles only**, because fitting on everything would leak evaluation data into the
   preprocessing.

Inputs : `(n_bands, H, W)` arrays per date, plus an `(H, W)` boolean mask.
Outputs: fixed-size tile stacks, as numpy arrays ready to become torch tensors.

Usage
-----
    from remsense.tiling import tile_pair, split_tiles_by_pair, BandNormaliser

    tiles = tile_pair(date1, date2, mask, tile_size=96, stride=48)
    normaliser = BandNormaliser().fit(train_tiles)
    x = normaliser.transform(train_tiles)

Author: autonomous research run
Date: 2026-07-28
"""

# Group 1: standard library
import logging
from dataclasses import dataclass, field

# Group 2: third-party
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class TileSet:
    """Tiles cut from one or more bitemporal pairs, with provenance kept alongside.

    `pair_ids` records which pair each tile came from. That is not bookkeeping for its own sake:
    it is what makes a geographically honest split possible, and what lets per-pair metrics be
    reconstructed after evaluation.
    """

    date1: np.ndarray            # (n_tiles, n_bands, tile, tile)
    date2: np.ndarray            # (n_tiles, n_bands, tile, tile)
    mask: np.ndarray             # (n_tiles, tile, tile) bool
    pair_ids: np.ndarray         # (n_tiles,) int, index of the source pair
    pair_names: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.date1.shape[0])

    @property
    def n_bands(self) -> int:
        return int(self.date1.shape[1])

    @property
    def tile_size(self) -> int:
        return int(self.date1.shape[-1])

    @property
    def change_fraction(self) -> float:
        """Fraction of all tile pixels labelled changed."""
        return float(self.mask.mean())

    def tiles_containing_change(self) -> np.ndarray:
        """Boolean array, True for tiles with at least one changed pixel."""
        return self.mask.reshape(len(self), -1).any(axis=1)

    def select(self, indices: np.ndarray) -> "TileSet":
        """Return a new TileSet containing only the selected tiles."""
        return TileSet(
            date1=self.date1[indices],
            date2=self.date2[indices],
            mask=self.mask[indices],
            pair_ids=self.pair_ids[indices],
            pair_names=list(self.pair_names),
        )

    def summary(self) -> str:
        n_with_change = int(self.tiles_containing_change().sum())
        return (
            f"{len(self):,} tiles of {self.tile_size}x{self.tile_size}, "
            f"{self.n_bands} bands, from {len(set(self.pair_ids.tolist()))} pairs; "
            f"{n_with_change:,} tiles ({100 * n_with_change / max(len(self), 1):.1f}%) contain "
            f"change; {100 * self.change_fraction:.2f}% of pixels changed"
        )


def tile_indices(height: int, width: int, tile_size: int, stride: int) -> list[tuple[int, int]]:
    """Top-left corners of every tile, ensuring the right and bottom edges are covered.

    A plain `range(0, height - tile_size + 1, stride)` silently drops a strip along the right and
    bottom whenever the dimensions are not an exact multiple of the stride. For OSCD, whose sizes
    are arbitrary, that would discard real data from every single pair. So the last row and
    column are pinned to the edge, overlapping the previous tile as needed.
    """
    if tile_size > height or tile_size > width:
        return []

    rows = list(range(0, height - tile_size + 1, stride))
    if rows[-1] != height - tile_size:
        rows.append(height - tile_size)
    columns = list(range(0, width - tile_size + 1, stride))
    if columns[-1] != width - tile_size:
        columns.append(width - tile_size)

    return [(row, column) for row in rows for column in columns]


def tile_pair(
    date1: np.ndarray,
    date2: np.ndarray,
    mask: np.ndarray,
    tile_size: int = 96,
    stride: int = 48,
    pair_id: int = 0,
    pair_name: str = "",
) -> TileSet:
    """Cut one bitemporal pair into fixed tiles.

    Args:
        date1, date2: `(n_bands, H, W)` arrays for the two acquisitions.
        mask: `(H, W)` ground truth, True where change occurred.
        tile_size: side length of each square tile.
        stride: step between tile origins. `stride < tile_size` gives overlap, which increases
            the number of training examples but means tiles are NOT independent — they share
            pixels. That matters for interpreting any per-tile statistic.
        pair_id, pair_name: provenance, carried through so splits can respect pair boundaries.

    Raises:
        ValueError: on shape disagreement between the three inputs.
    """
    if date1.shape != date2.shape:
        raise ValueError(f"date shapes differ: {date1.shape} vs {date2.shape}")
    if mask.shape != date1.shape[1:]:
        raise ValueError(f"mask shape {mask.shape} does not match image {date1.shape[1:]}")

    _, height, width = date1.shape
    corners = tile_indices(height, width, tile_size, stride)
    if not corners:
        LOGGER.warning(
            "pair %s is %dx%d, smaller than tile_size %d -- no tiles produced",
            pair_name or pair_id, height, width, tile_size,
        )
        n_bands = date1.shape[0]
        empty_image = np.zeros((0, n_bands, tile_size, tile_size), dtype=np.float32)
        return TileSet(
            date1=empty_image,
            date2=empty_image.copy(),
            mask=np.zeros((0, tile_size, tile_size), dtype=bool),
            pair_ids=np.zeros((0,), dtype=int),
            pair_names=[pair_name],
        )

    tiles1 = np.empty((len(corners), date1.shape[0], tile_size, tile_size), dtype=np.float32)
    tiles2 = np.empty_like(tiles1)
    tile_masks = np.empty((len(corners), tile_size, tile_size), dtype=bool)

    for i, (row, column) in enumerate(corners):
        window = (slice(row, row + tile_size), slice(column, column + tile_size))
        tiles1[i] = date1[:, window[0], window[1]]
        tiles2[i] = date2[:, window[0], window[1]]
        tile_masks[i] = mask[window]

    return TileSet(
        date1=tiles1,
        date2=tiles2,
        mask=tile_masks,
        pair_ids=np.full(len(corners), pair_id, dtype=int),
        pair_names=[pair_name],
    )


def concatenate_tilesets(tilesets: list[TileSet]) -> TileSet:
    """Concatenate several TileSets, preserving pair provenance."""
    non_empty = [tileset for tileset in tilesets if len(tileset) > 0]
    if not non_empty:
        raise ValueError("no non-empty tilesets to concatenate")
    names: list[str] = []
    for tileset in tilesets:
        names.extend(tileset.pair_names)
    return TileSet(
        date1=np.concatenate([t.date1 for t in non_empty]),
        date2=np.concatenate([t.date2 for t in non_empty]),
        mask=np.concatenate([t.mask for t in non_empty]),
        pair_ids=np.concatenate([t.pair_ids for t in non_empty]),
        pair_names=names,
    )


def split_tiles_by_pair(
    tiles: TileSet, holdout_pair_ids: set[int]
) -> tuple[TileSet, TileSet]:
    """Split a TileSet into (kept, heldout) at the level of whole PAIRS, never tiles.

    This is the load-bearing function for evaluation honesty. Notebook 03 measured change-mask
    autocorrelation lift at 24x-270x, so a tile's neighbours carry nearly the same label and
    nearly the same pixels. Splitting tiles at random would let a model see a validation tile's
    immediate surroundings during training, and the reported score would be meaningless.

    Overlapping tiles make this worse, not better: with `stride < tile_size`, adjacent tiles
    literally share pixels, so a random tile split would put the *same pixels* on both sides.
    """
    holdout_selector = np.isin(tiles.pair_ids, list(holdout_pair_ids))
    kept = tiles.select(np.where(~holdout_selector)[0])
    heldout = tiles.select(np.where(holdout_selector)[0])
    return kept, heldout


class BandNormaliser:
    """Per-band standardisation: `(x - mean) / std`, fitted on training tiles only.

    Why per band rather than one global statistic: notebook 01 measured B10 at a mean reflectance
    of 0.0015 while surface bands sit near 0.1-0.3. A single global mean and standard deviation
    would leave the atmospheric bands as near-constant channels and squash the informative ones.

    CAVEAT added after experiment E009, which measured what that choice costs. Forcing every band
    to unit variance amplifies B10 by 88x relative to B04, because B10's raw spread is 8.7 DN of
    what is effectively sensor noise against B04's 765 DN of surface signal. For an atmospheric
    band, "near-constant" is the correct representation, so this rationale is right for surface
    bands and backwards for B01/B09/B10. The code is deliberately left as it is: the adopted fix
    is to drop those three bands before normalising (ablation A2, which improved F1 on 4 of 4
    seeds), not to special-case them here.

    Why fit on training data only: fitting on train+test would let test statistics influence the
    preprocessing, which is a subtle but real form of leakage. `fit` is therefore called on the
    training tiles, and `transform` is applied unchanged everywhere else.
    """

    def __init__(self, epsilon: float = 1e-6) -> None:
        self.epsilon = epsilon
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, tiles: TileSet) -> "BandNormaliser":
        """Compute per-band mean and std across BOTH dates of the training tiles.

        Both dates share one set of statistics deliberately. Normalising each date separately
        would remove the very brightness difference between them that carries the change signal
        -- it would be a per-date offset correction applied without asking, silently changing
        what the model can see.
        """
        if len(tiles) == 0:
            raise ValueError("cannot fit a normaliser on an empty TileSet")
        stacked = np.concatenate([tiles.date1, tiles.date2], axis=0)   # (2N, bands, t, t)
        self.mean_ = stacked.mean(axis=(0, 2, 3)).astype(np.float32)
        self.std_ = stacked.std(axis=(0, 2, 3)).astype(np.float32)
        LOGGER.info(
            "fitted normaliser on %d tiles: mean range %.1f..%.1f, std range %.1f..%.1f",
            len(tiles), self.mean_.min(), self.mean_.max(), self.std_.min(), self.std_.max(),
        )
        return self

    def transform(self, tiles: TileSet) -> tuple[np.ndarray, np.ndarray]:
        """Return `(date1, date2)` standardised, as float32 arrays."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("BandNormaliser must be fitted before transform")
        mean = self.mean_[None, :, None, None]
        std = self.std_[None, :, None, None] + self.epsilon
        return (
            ((tiles.date1 - mean) / std).astype(np.float32),
            ((tiles.date2 - mean) / std).astype(np.float32),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 72)
    print("tiling.py self-check")
    print("=" * 72)

    # Edge coverage: a size that is NOT a multiple of the stride.
    corners = tile_indices(height=100, width=70, tile_size=32, stride=32)
    rows = sorted({r for r, _ in corners})
    columns = sorted({c for _, c in corners})
    print(f"\n100x70 image, tile 32, stride 32")
    print(f"  row origins    : {rows}")
    print(f"  column origins : {columns}")
    assert rows[-1] == 100 - 32, "last row must be pinned to the bottom edge"
    assert columns[-1] == 70 - 32, "last column must be pinned to the right edge"
    print(f"  bottom edge covered (last row {rows[-1]} + 32 = {rows[-1] + 32} = 100)  OK")
    print(f"  right edge covered  (last col {columns[-1]} + 32 = {columns[-1] + 32} = 70)   OK")

    # Tiling a synthetic pair with a known change block.
    rng = np.random.default_rng(0)
    n_bands, height, width = 13, 100, 70
    date1 = rng.uniform(500, 3000, size=(n_bands, height, width)).astype(np.float32)
    date2 = date1.copy()
    date2[:, 40:60, 20:40] += 2000.0
    mask = np.zeros((height, width), dtype=bool)
    mask[40:60, 20:40] = True

    tiles = tile_pair(date1, date2, mask, tile_size=32, stride=16, pair_id=0, pair_name="synthetic")
    print(f"\n{tiles.summary()}")
    assert tiles.date1.shape[1:] == (n_bands, 32, 32)
    assert len(tiles) == len(tile_indices(height, width, 32, 16))
    assert tiles.mask.any(), "the change block should appear in at least one tile"
    print("  tiling produced the expected shapes and found the change block           OK")

    # No pixel may be lost: every changed pixel must appear in at least one tile.
    covered = np.zeros((height, width), dtype=bool)
    for (row, column) in tile_indices(height, width, 32, 16):
        covered[row:row + 32, column:column + 32] = True
    assert covered.all(), "tiling must cover every pixel of the image"
    print("  every pixel of the image is covered by at least one tile                 OK")

    # Splitting by pair must never split a pair across the boundary.
    second = tile_pair(date1, date2, mask, tile_size=32, stride=16, pair_id=1, pair_name="other")
    combined = concatenate_tilesets([tiles, second])
    kept, heldout = split_tiles_by_pair(combined, holdout_pair_ids={1})
    print(f"\n  combined : {len(combined)} tiles from pairs {sorted(set(combined.pair_ids.tolist()))}")
    print(f"  kept     : {len(kept)} tiles from pairs {sorted(set(kept.pair_ids.tolist()))}")
    print(f"  heldout  : {len(heldout)} tiles from pairs {sorted(set(heldout.pair_ids.tolist()))}")
    assert set(kept.pair_ids.tolist()) == {0}
    assert set(heldout.pair_ids.tolist()) == {1}
    assert len(kept) + len(heldout) == len(combined)
    print("  no pair appears on both sides of the split                               OK")

    # Normalisation: fitted statistics must standardise the training data.
    normaliser = BandNormaliser().fit(kept)
    x1, x2 = normaliser.transform(kept)
    combined_normalised = np.concatenate([x1, x2], axis=0)
    per_band_mean = combined_normalised.mean(axis=(0, 2, 3))
    per_band_std = combined_normalised.std(axis=(0, 2, 3))
    print(f"\n  after normalisation, per-band mean range "
          f"{per_band_mean.min():+.4f} .. {per_band_mean.max():+.4f}")
    print(f"  after normalisation, per-band std  range "
          f"{per_band_std.min():.4f} .. {per_band_std.max():.4f}")
    assert np.abs(per_band_mean).max() < 1e-3, "training tiles should be zero-mean per band"
    assert np.abs(per_band_std - 1.0).max() < 1e-2, "training tiles should be unit-std per band"
    print("  training tiles standardised to zero mean and unit std per band           OK")

    # Both dates must share statistics, so the difference between them survives.
    raw_gap = float(kept.date2.mean() - kept.date1.mean())
    normalised_gap = float(x2.mean() - x1.mean())
    print(f"\n  mean(date2) - mean(date1): raw {raw_gap:+.1f} DN -> normalised {normalised_gap:+.4f}")
    assert abs(normalised_gap) > 1e-3, (
        "the between-date difference must SURVIVE normalisation; normalising each date "
        "separately would erase the change signal"
    )
    print("  the between-date difference survives normalisation                       OK")

    # Fitting on an empty set must raise rather than produce NaN statistics.
    try:
        BandNormaliser().fit(tiles.select(np.array([], dtype=int)))
    except ValueError:
        print("\n  fitting on an empty TileSet correctly raised ValueError                  OK")
    else:
        raise AssertionError("empty fit should have raised")

    print("\n" + "=" * 72)
    print("all self-checks passed")
    print("=" * 72)
