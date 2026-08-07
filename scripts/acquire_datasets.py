"""
acquire_datasets.py — download the two primary datasets, with checksum verification.

Why this exists
---------------
Dataset acquisition is slow and must be restartable. Running it as a standalone script
(rather than inside a notebook) means a download can proceed in the background while other
work continues, and a re-run is a no-op once the data is present. The notebooks then only
*read* what is already on disk, which keeps their runtime short and their execution
deterministic.

Both datasets are fetched through `torchgeo`, which verifies MD5 checksums against values
pinned in the library source. That is stronger than a bare `curl`: a truncated or corrupted
archive is caught here rather than surfacing as a confusing error inside a notebook.

Datasets
--------
OSCD (Onera Satellite Change Detection) : 13-band Sentinel-2 bitemporal pairs. Needed for
    spectral-index work, because index math requires near-infrared and shortwave-infrared
    bands that an RGB-only dataset does not have.
LEVIR-CD : 637 high-resolution RGB building-change pairs at ~0.5 m. Needed for the learned
    experiment, because it is large enough to train on and has official splits.

Measured download sizes (observed via HTTP HEAD on 2026-07-28, not estimated):
    LEVIR-CD  train.zip  1,721,956,862 B  (1.72 GB)
    LEVIR-CD  val.zip      246,152,048 B  (246 MB)
    LEVIR-CD  test.zip     496,305,323 B  (496 MB)
    OSCD      Images.zip   512,716,711 B  (513 MB)
    OSCD      Train Labels    137,873 B
    OSCD      Test Labels      83,614 B

Usage
-----
    .venv/bin/python scripts/acquire_datasets.py            # both
    .venv/bin/python scripts/acquire_datasets.py oscd        # just OSCD
    .venv/bin/python scripts/acquire_datasets.py levircd     # just LEVIR-CD

Author: autonomous research run
Date: 2026-07-28
"""

# Group 1: standard library
import logging
import sys
import time
from pathlib import Path

# Group 2: third-party
from torchgeo.datasets import OSCD, LEVIRCD

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

OSCD_ROOT = DATA_DIR / "oscd"
LEVIRCD_ROOT = DATA_DIR / "levircd"


def directory_size_bytes(path: Path) -> int:
    """Sum the on-disk size of every file under `path`. Returns 0 if absent."""
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def acquire_oscd() -> None:
    """Download OSCD (all 13 Sentinel-2 bands) with MD5 verification.

    OSCD's loader downloads three archives: the imagery, the train labels, and the test
    labels. Ground truth exists for only a subset of the pairs, which is why the train and
    test label archives are tiny compared to the imagery.
    """
    OSCD_ROOT.mkdir(parents=True, exist_ok=True)
    LOGGER.info("OSCD: starting download into %s", OSCD_ROOT)
    started = time.monotonic()

    dataset = OSCD(root=str(OSCD_ROOT), split="train", download=True, checksum=True)

    elapsed = time.monotonic() - started
    LOGGER.info(
        "OSCD: done in %.1fs -- %d train pairs, %.1f MB on disk",
        elapsed,
        len(dataset),
        directory_size_bytes(OSCD_ROOT) / 1e6,
    )


def acquire_levircd() -> None:
    """Download LEVIR-CD with MD5 verification.

    Note a real constraint discovered by reading torchgeo 0.9.0's source: LEVIRCD._download
    iterates over every entry in `splits`, so all three archives (2.46 GB total) are fetched
    regardless of which `split` is requested. There is no selective-download option. The
    upside is that proper official train/val/test splits are then available locally.
    """
    LEVIRCD_ROOT.mkdir(parents=True, exist_ok=True)
    LOGGER.info("LEVIR-CD: starting download into %s (expect ~2.46 GB)", LEVIRCD_ROOT)
    started = time.monotonic()

    dataset = LEVIRCD(root=str(LEVIRCD_ROOT), split="train", download=True, checksum=True)

    elapsed = time.monotonic() - started
    LOGGER.info(
        "LEVIR-CD: done in %.1fs -- %d train pairs, %.1f MB on disk",
        elapsed,
        len(dataset),
        directory_size_bytes(LEVIRCD_ROOT) / 1e6,
    )


def main(argv: list[str]) -> int:
    """Acquire the requested datasets. Returns a process exit code."""
    requested = [arg.lower() for arg in argv[1:]] or ["oscd", "levircd"]
    unknown = [name for name in requested if name not in {"oscd", "levircd"}]
    if unknown:
        LOGGER.error("unknown dataset(s): %s (choose from oscd, levircd)", ", ".join(unknown))
        return 2

    failures: list[str] = []
    for name in requested:
        try:
            if name == "oscd":
                acquire_oscd()
            else:
                acquire_levircd()
        except Exception as exc:  # noqa: BLE001 - a failed acquisition is a logged finding
            LOGGER.exception("%s: acquisition FAILED: %s", name, exc)
            failures.append(name)

    LOGGER.info(
        "total data/ size now %.1f MB", directory_size_bytes(DATA_DIR) / 1e6
    )
    if failures:
        LOGGER.error("failed: %s", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
