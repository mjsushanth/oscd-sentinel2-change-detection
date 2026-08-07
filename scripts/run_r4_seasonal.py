"""Read-across R4: is the |offset| -> AUC relationship confounded by the acquisition gap?

Why this script exists
----------------------
Notebook 03 established that the per-pair radiometric offset predicts detector quality
(Pearson r = -0.797 against naive AUC), and reproduced it in notebook 04 on a separately written
pipeline (-0.605 vs -0.592). Both write-ups flag the same untested alternative explanation: pairs
with a large offset may simply have a larger acquisition gap, and the gap could independently affect
how visible change is. If so, |offset| is a proxy rather than a cause.

Every OSCD city ships a `dates.txt`, so the confound is cheap to test and has simply never been run.
Two distinct quantities are separated here, because they are not the same hypothesis:

- **seasonal misalignment** -- the day-of-year difference folded to [0, 182]. Two images taken in
  the same month of different years are seasonally aligned however many years apart they are.
- **elapsed time** -- total days between acquisitions. More elapsed time means more opportunity for
  real change, which affects the change rate rather than the radiometry.

Usage
-----
    .venv/bin/python scripts/run_r4_seasonal.py

Writes `artifacts/09_seasonal_record.json`. No training, no GPU, a few seconds.

Author: autonomous research run
Date: 2026-07-29
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"
IMAGES_ROOT = PROJECT_ROOT / "data" / "oscd" / "Onera Satellite Change Detection dataset - Images"


def read_dates(city: str) -> tuple[dt.date, dt.date]:
    """Parse a city's `dates.txt` into two dates. Raises if the file is missing or malformed."""
    path = IMAGES_ROOT / city / "dates.txt"
    if not path.exists():
        raise FileNotFoundError(f"no dates.txt for {city!r} at {path}")
    values: dict[str, dt.date] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        key, _, raw = line.partition(":")
        values[key.strip()] = dt.datetime.strptime(raw.strip(), "%Y%m%d").date()
    if "date_1" not in values or "date_2" not in values:
        raise ValueError(f"{path} did not contain both date_1 and date_2: {values}")
    return values["date_1"], values["date_2"]


def seasonal_offset_days(date1: dt.date, date2: dt.date) -> float:
    """Day-of-year separation folded to [0, 182.5]: how seasonally misaligned the two dates are."""
    delta = abs(date1.timetuple().tm_yday - date2.timetuple().tm_yday)
    return float(min(delta, 365 - delta))


def report(name: str, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Pearson and Spearman with p-values, reported together so one outlier cannot carry a claim."""
    r, p = pearsonr(x, y)
    rho, ps = spearmanr(x, y)
    LOGGER.info("%-46s Pearson r=%+.3f (p=%.4f)  Spearman rho=%+.3f (p=%.4f)",
                name, r, p, rho, ps)
    return {"pearson_r": round(float(r), 4), "pearson_p": round(float(p), 5),
            "spearman_rho": round(float(rho), 4), "spearman_p": round(float(ps), 5),
            "n": int(len(x))}


def partial_correlation(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Correlation of x and y with the linear effect of z removed from both.

    This is the actual question the confound poses: does |offset| still predict AUC once the
    acquisition gap is accounted for? Implemented by regressing each variable on z and correlating
    the residuals, which is the textbook definition and avoids depending on a partial-correlation
    library.
    """
    def residual(v: np.ndarray) -> np.ndarray:
        design = np.column_stack([np.ones_like(z), z])
        coefficients, *_ = np.linalg.lstsq(design, v, rcond=None)
        return v - design @ coefficients

    r, p = pearsonr(residual(x), residual(y))
    return float(r), float(p)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started = time.time()

    eda = json.loads((ARTIFACTS / "03_eda_record.json").read_text())
    baselines = json.loads((ARTIFACTS / "04_baselines_record.json").read_text())

    # |offset| and AUC per pair come from the baselines record, which covers both splits.
    pairs = []
    for entry in baselines["per_pair_detail"]:
        city = entry["city"]
        date1, date2 = read_dates(city)
        pairs.append({
            "city": city,
            "split": entry["split"],
            "date_1": date1.isoformat(),
            "date_2": date2.isoformat(),
            "abs_offset_dn": entry["abs_offset_dn"],
            "auc": entry["auc"],
            "changed_pct": entry["changed_pct"],
            "f1_tuned": entry["f1_tuned"],
            "seasonal_days": seasonal_offset_days(date1, date2),
            "elapsed_days": float(abs((date2 - date1).days)),
        })

    pairs.sort(key=lambda p: -p["abs_offset_dn"])

    print()
    print("=" * 92)
    print("READ-ACROSS R4: acquisition dates against the offset -> AUC relationship")
    print("=" * 92)
    print(f"{'city':<14}{'split':<7}{'date 1':<12}{'date 2':<12}"
          f"{'|offset| DN':>12}{'seasonal d':>12}{'elapsed d':>11}{'AUC':>8}")
    print("-" * 92)
    for p in pairs:
        print(f"{p['city']:<14}{p['split']:<7}{p['date_1']:<12}{p['date_2']:<12}"
              f"{p['abs_offset_dn']:>12.1f}{p['seasonal_days']:>12.0f}"
              f"{p['elapsed_days']:>11.0f}{p['auc']:>8.3f}")

    offset = np.array([p["abs_offset_dn"] for p in pairs])
    seasonal = np.array([p["seasonal_days"] for p in pairs])
    elapsed = np.array([p["elapsed_days"] for p in pairs])
    auc = np.array([p["auc"] for p in pairs])
    changed = np.array([p["changed_pct"] for p in pairs])

    print()
    print("CORRELATIONS (n = %d pairs; the PAIR is the unit of observation -- notebook 03)" % len(pairs))
    print("-" * 92)
    correlations = {
        "abs_offset_vs_seasonal_days": report("|offset| vs seasonal misalignment", offset, seasonal),
        "abs_offset_vs_elapsed_days": report("|offset| vs elapsed days", offset, elapsed),
        "auc_vs_seasonal_days": report("AUC vs seasonal misalignment", auc, seasonal),
        "auc_vs_elapsed_days": report("AUC vs elapsed days", auc, elapsed),
        "auc_vs_abs_offset": report("AUC vs |offset|  (the relationship in question)", auc, offset),
        "changed_pct_vs_elapsed_days": report("change rate vs elapsed days", changed, elapsed),
    }

    print()
    print("PARTIAL CORRELATION -- does |offset| still predict AUC once the gap is removed?")
    print("-" * 92)
    partials = {}
    for label, control in (("seasonal_days", seasonal), ("elapsed_days", elapsed)):
        r, p = partial_correlation(offset, auc, control)
        partials[f"auc_vs_abs_offset_controlling_for_{label}"] = {
            "pearson_r": round(r, 4), "pearson_p": round(p, 5), "n": len(pairs),
        }
        raw = correlations["auc_vs_abs_offset"]["pearson_r"]
        print(f"  controlling for {label:<16} r = {r:+.3f} (p = {p:.4f})   "
              f"raw was {raw:+.3f}  -> {'attenuated' if abs(r) < abs(raw) else 'unchanged or stronger'}")

    record = {
        "script": "scripts/run_r4_seasonal.py",
        "read_across_id": "R4",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": (
            "Is the |offset| -> AUC relationship from notebook 03 confounded by the acquisition "
            "gap? Separates seasonal misalignment (day-of-year, folded) from elapsed time."
        ),
        "methodology": {
            "dates_source": "each city's dates.txt shipped with OSCD (VERIFIED, read from disk)",
            "auc_and_offset_source": "artifacts/04_baselines_record.json per_pair_detail",
            "auc_scorer": baselines["best_honest_scorer"],
            "unit_of_observation": "pair",
            "n_pairs": len(pairs),
            "partial_correlation": "residual method: regress both variables on the control, correlate residuals",
        },
        "per_pair": pairs,
        "correlations": correlations,
        "partial_correlations": partials,
        "seconds": round(time.time() - started, 1),
    }
    output = ARTIFACTS / "09_seasonal_record.json"
    output.write_text(json.dumps(record, indent=1))
    print()
    print(f"wrote {output.relative_to(PROJECT_ROOT)}  ({record['seconds']}s)")


if __name__ == "__main__":
    main()
