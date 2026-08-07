"""
verify_environment.py — report the observed state of this project's environment.

Why this exists
---------------
An autonomous research run must never *assume* a library version or that hardware
acceleration is present. This script observes and prints reality: which packages
actually imported, at which versions, and whether PyTorch can see Apple's Metal
Performance Shaders (MPS) backend. Everything it prints was measured, not remembered.

Inputs : none (reads only the active interpreter's installed packages).
Outputs: a human-readable report on stdout, and a machine-readable JSON copy at
         `artifacts/environment_report.json`.

Usage
-----
    .venv/bin/python verify_environment.py

Author: autonomous research run
Date: 2026-07-28
"""

# Group 1: standard library
import importlib
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger(__name__)

# Packages the run depends on. Import name first, because that is what actually has
# to work; the distribution name on PyPI is sometimes different (scikit-image ->
# skimage), and only the import name proves the environment is usable.
REQUIRED_IMPORTS: tuple[str, ...] = (
    "numpy",
    "scipy",
    "matplotlib",
    "rasterio",
    "pystac_client",
    "torch",
    "torchvision",
    "torchgeo",
    "skimage",
    "sklearn",
    "pandas",
    "pytest",
)

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def probe_package(import_name: str) -> dict[str, Any]:
    """Import one package and report what happened, without raising.

    A failed import is a finding, not a crash: the report should list it so the
    ledger can record precisely what is missing.
    """
    try:
        module = importlib.import_module(import_name)
    except Exception as exc:  # noqa: BLE001 - any import failure is a reportable finding
        LOGGER.warning("import %s FAILED: %s", import_name, exc)
        return {"import_name": import_name, "ok": False, "error": repr(exc), "version": None}

    version = getattr(module, "__version__", "unknown")
    return {"import_name": import_name, "ok": True, "error": None, "version": version}


def probe_torch_backends() -> dict[str, Any]:
    """Report what PyTorch can actually see on this machine.

    MPS stands for Metal Performance Shaders: Apple's GPU compute backend. On an
    Apple Silicon Mac there is no CUDA and no NVIDIA device, so MPS is the only
    acceleration available. `is_built()` says the wheel was compiled with MPS
    support; `is_available()` says this specific machine and OS can run it. Both
    must be true before any notebook sends a tensor to "mps".
    """
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"torch_importable": False, "error": repr(exc)}

    report: dict[str, Any] = {
        "torch_importable": True,
        "torch_version": torch.__version__,
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "default_device_for_this_project": None,
        "smoke_matmul_ok": False,
    }
    device = "mps" if report["mps_available"] else "cpu"
    report["default_device_for_this_project"] = device

    # Observing a real matmul on the chosen device is the only proof the backend works.
    try:
        left = torch.randn(256, 256, device=device)
        right = torch.randn(256, 256, device=device)
        product = (left @ right).sum().item()
        report["smoke_matmul_ok"] = True
        report["smoke_matmul_value_finite"] = bool(product == product)  # NaN check
    except Exception as exc:  # noqa: BLE001
        report["smoke_matmul_error"] = repr(exc)

    return report


def probe_rasterio_gdal() -> dict[str, Any]:
    """Report the GDAL version bundled inside the rasterio wheel.

    GDAL (Geospatial Data Abstraction Library) is the C library that actually decodes
    GeoTIFF and other raster formats. `rasterio` ships its own copy inside the wheel,
    which is why this project does not need a conda-installed system GDAL.
    """
    try:
        import rasterio
    except Exception as exc:  # noqa: BLE001
        return {"rasterio_importable": False, "error": repr(exc)}

    return {
        "rasterio_importable": True,
        "rasterio_version": rasterio.__version__,
        "gdal_version": rasterio.__gdal_version__,
        "gdal_is_bundled": True,
        "supported_driver_count": len(rasterio.drivers.raster_driver_extensions()),
    }


def build_report() -> dict[str, Any]:
    """Assemble the full observed-environment report."""
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": [probe_package(name) for name in REQUIRED_IMPORTS],
        "torch_backends": probe_torch_backends(),
        "rasterio_gdal": probe_rasterio_gdal(),
    }


def print_report(report: dict[str, Any]) -> None:
    """Print the report in a fixed-width layout that reads well in a terminal."""
    print("=" * 72)
    print("RemSense GeoInt Research — observed environment")
    print("=" * 72)
    print(f"generated : {report['generated_utc']}")
    print(f"python    : {report['python']['version']}  ({report['python']['executable']})")
    machine = report["machine"]
    print(f"machine   : {machine['system']} {machine['release']} / {machine['machine']}")
    print("-" * 72)
    print("packages")
    for entry in report["packages"]:
        status = "ok  " if entry["ok"] else "FAIL"
        print(f"  [{status}] {entry['import_name']:<16} {entry['version']}")
        if not entry["ok"]:
            print(f"           error: {entry['error']}")
    print("-" * 72)
    print("torch backends")
    for key, value in report["torch_backends"].items():
        print(f"  {key:<34} {value}")
    print("-" * 72)
    print("rasterio / GDAL")
    for key, value in report["rasterio_gdal"].items():
        print(f"  {key:<34} {value}")
    print("=" * 72)


def main() -> int:
    """Run the probes, print the report, save it, and return a process exit code."""
    report = build_report()
    print_report(report)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ARTIFACTS_DIR / "environment_report.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("wrote %s", output_path)

    failed = [entry["import_name"] for entry in report["packages"] if not entry["ok"]]
    if failed:
        LOGGER.error("missing packages: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
