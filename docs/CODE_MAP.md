# CODE MAP — what every file is for, and why it exists

> **Purpose.** A weak agent's biggest problem is not syntax, it is *intent*: knowing which file to touch
> and what a function is supposed to guarantee. This file answers "what is this for?" for everything in
> the repository.
>
> **The governing rule of this codebase:** **notebooks are narrative, modules are machinery.** If logic
> would be pasted into a second notebook, it belongs in `src/remsense/` and gets a test.

---

## 1. The whole repository at a glance

```
RemSense GeoInt Research/
│
├── 00_START_HERE  →  docs/00_START_HERE.md          READ FIRST
│
├── notebooks/            the deliverable. narrative + experiments. all executed, outputs saved.
│   ├── 00_environment_smoke.ipynb        does the environment work? first raster, first MPS
│   ├── 00_data_landscape.ipynb           what is in the datasets, measured
│   ├── 01_imagery_foundations.ipynb      what a pixel IS. bands, GSD, radiometry, signatures
│   ├── 02_spectral_indices.ipynb         6 indices from scratch, validated against data
│   ├── 03_exploratory_analysis.ipynb     is there enough signal to detect change at all?
│   ├── 04_change_detection_baselines.ipynb   metrics by hand + classical baselines
│   ├── 05_first_learned_experiment.ipynb Siamese U-Net on MPS
│   └── 06_results_synthesis.ipynb        every result in one table (reads JSON, derives nothing)
│
├── src/remsense/         the machinery. importable, tested, no notebook dependencies.
│   ├── __init__.py       package docstring + the import contract
│   ├── io_stac.py        reading rasters, measuring remote sizes, Sentinel-2 band facts
│   ├── indices.py        NDVI/NDWI/MNDWI/NDBI/NBR/BSI on numpy arrays
│   ├── changedet.py      classical change scorers + thresholding (Otsu from scratch)
│   ├── metrics.py        confusion matrix and everything derived from it
│   └── tiling.py         cut variable-size pairs into fixed tiles; normalise; split safely
│
├── tests/                104 tests. 99 pass, 5 DELIBERATELY fail (see LANDMINES §9)
│   ├── test_indices.py       40 tests
│   ├── test_metrics.py       34 tests
│   └── test_changedet.py     30 tests
│
├── scripts/
│   ├── acquire_datasets.py   idempotent, checksum-verified dataset download
│   └── run_ablations.py      ablations A1 (multi-seed) + A2 (band subset)
│
├── docs/                 knowledge, in several deliberately overlapping shapes
├── artifacts/            every measurement as JSON + 32 figures + saved model weights
├── data/                 real imagery, never committed. provenance in data/README.md
│
├── verify_environment.py     observes and reports the REAL environment state
├── pyproject.toml            dependencies; Python pinned to 3.12
├── PROGRESS_LEDGER.md        append-only log of how this was built
└── SESSION_REPORT.md         executive summary
```

---

## 2. `src/remsense/` — module by module

### `io_stac.py` — "what is in this file, and how big is that download?"

The lowest layer. Everything else depends on it.

| function / constant | guarantees |
|---|---|
| `describe_raster(path)` | opens one raster, returns shape, dtype, **CRS**, resolution, nodata, bounds. Reports `crs=None` honestly rather than inventing one. |
| `read_band(path, i)` | one band as a 2-D array, **exactly as stored** — no scaling, no casting. Caller decides. |
| `read_oscd_native_bands(city_dir, date, rectified)` | all 13 bands of one city/date, keyed by band name in physical order. `rectified=False` gives georeferenced natives; `True` gives the stackable-but-CRS-less copies. |
| `read_oscd_dates(city_dir)` | parses `dates.txt` → the two acquisition dates |
| `measure_remote_size(url)` | HTTP HEAD → `Content-Length`, following redirects. Returns `None` rather than guessing. |
| `dn_to_reflectance(dn, ...)` | `(DN + offset) / quantification_value`. Casts to float32 first. **Deliberately does not mask DN==0.** |
| `SENTINEL2_BANDS` | the full ESA band table — wavelengths, bandwidths, resolutions. **VERIFIED** against ESA docs *and* against on-disk raster sizes. |
| `SENTINEL2_BAND_ORDER` | explicit tuple, because `B8A` sorts wrongly lexicographically |
| `directory_size_bytes`, `human_bytes` | provenance reporting |

**Why `SENTINEL2_BAND_ORDER` is a constant and not `sorted()`:** `sorted()` puts `B8A` after `B12`.
That would silently misalign every band index.

### `indices.py` — "turn 13 bands into one meaningful number"

| function | guarantees |
|---|---|
| `normalized_difference(high, low, valid_mask)` | **the numeric core.** `(a-b)/(a+b)`, float32, bounded [-1,1], `NaN` where undefined, **raises** on shape mismatch. |
| `ndvi`, `ndwi`, `mndwi`, `ndbi`, `nbr` | three-line wrappers naming the bands |
| `bsi(...)` | four bands; still a normalized difference, of two *sums* |
| `compute_all_indices(cube, band_order, mask)` | all six from a stacked cube. Locates bands **by name**, never by position. |
| `index_from_spectrum(name, spectrum, order)` | evaluate one index on a single 1-D spectrum, reusing the identical code path so the two cannot drift |
| `INDEX_SPECS` | per-index metadata: formula, bands, physics, **provenance (VERIFIED / UNVERIFIED)**, and `expected_high`/`expected_low` — which makes each index's claim *falsifiable* |

**The important design point:** all six indices route through one function, so the float32 cast, the
zero-division handling and the masking exist in exactly one place.

### `changedet.py` — "how much did this pixel change?"

Two separable stages, deliberately kept apart: **score**, then **threshold**.

| function | guarantees |
|---|---|
| `estimate_radiometric_offset(d1, d2)` | per-band median shift between dates. **Uses no labels** — validated against the ground-truth-informed estimate to 23 DN. |
| `absolute_difference(d1, d2, correct_offset)` | simplest baseline |
| `band_ratio(d1, d2)` | `\|log(d2/d1)\|`. Converts a *multiplicative* nuisance into a **constant**, not zero. |
| `change_vector_magnitude(d1, d2, correct_offset)` | Euclidean length of the change vector across all bands (CVA) |
| `otsu_threshold(score)` | Otsu **from scratch**. Cross-checked against skimage to 0.0000. Known to fail under imbalance — that failure is *asserted* in the tests. |
| `percentile_threshold(score, p)` | the transferable form of a cutoff |
| `apply_threshold(score, cutoff)` | `score > cutoff`; **NaN → False** (an undefined score is not evidence of change) |
| `SCORERS` / `compute_score(name, ...)` | registry so notebooks can iterate over baselines |

**Why every scorer takes an explicit `correct_offset` flag:** so an experiment can *measure* what the
correction is worth instead of assuming it.

### `metrics.py` — "is this detector any good?"

| function | guarantees |
|---|---|
| `ConfusionMatrix` | frozen dataclass of TP/FP/FN/TN. Addable with `+` for pooling. `.pretty()` renders the labelled 2x2. |
| `confusion_matrix(pred, truth)` | four explicit counts. **Raises** on shape mismatch (catches the `(1,H,W)` trap) and on NaN predictions. Asserts the counts partition the image. |
| `precision`, `recall`, `f1`, `iou` | each from the counts. **`NaN` for degenerate cases**, never a fabricated 0.0. |
| `false_positive_rate` | reported alongside precision because a tiny FPR still wrecks precision under imbalance |
| `accuracy_diagnostic_only` | **do not report this.** The name is the warning. |
| `all_metrics(pred, truth)` | flat dict, ready for JSON |
| `pool(matrices)` | sum counts. Pooled ≠ mean-of-per-image; the docstring says so. |

### `tiling.py` — "make variable-size pairs trainable without cheating"

| function / class | guarantees |
|---|---|
| `tile_indices(h, w, tile, stride)` | tile origins, with the **last row/column pinned to the edge** so no strip is silently dropped |
| `tile_pair(...)` | cuts one pair into fixed tiles, **carrying pair provenance** |
| `TileSet` | tiles + `pair_ids` + names. `.select()`, `.summary()`, `.change_fraction` |
| `concatenate_tilesets` | join, preserving provenance |
| `split_tiles_by_pair(tiles, holdout_ids)` | **the load-bearing function.** Splits at whole-pair level so autocorrelation cannot leak. |
| `BandNormaliser` | per-band standardisation. `.fit()` on **training tiles only**; both dates share one set of statistics so the between-date signal survives. See its docstring for the E009 caveat: this amplifies B10 **88x**, which is why A2 drops the atmospheric bands rather than special-casing them here. |

---

### `experiment.py` — "train and evaluate one learned configuration, comparably"

Added after the read-across pass, when R3 and R5 would otherwise have become the third and fourth
inline copy of notebook 05's pipeline. **`scripts/run_ablations.py` is deliberately left unrefactored**
so E008's provenance stays intact; this module reproduces its architecture and hyperparameters exactly.

| function / class | guarantees |
|---|---|
| `ExperimentConfig` | every default reproduces notebook 05 / E008. Changing one silently breaks comparability, so `tests/test_experiment.py` pins them all. |
| `SiameseUNet` | 268,657 params at 13 bands, 268,009 at 10 — **asserted** in the self-check, not assumed. Layer names are load-bearing: `artifacts/05_siamese_unet_best.pt` loads with `strict=True`. |
| `ConvBlock` | two 3x3 convs + batch norm, optional 2D dropout |
| `augment(...)` | flips and rot90 applied **identically to both dates and the mask** — a different transform per date would fabricate change |
| `dice_loss` | soft Dice on sigmoid probabilities, batch-averaged |
| `load_split(split, correct_offset)` | per-pair records; with `correct_offset` the label-free per-band offset is subtracted from date 2 **before tiling**, because the offset is a scene-level property |
| `predict_tiles(...)` | sigmoid probabilities per tile; inference batch size is free to be large |
| `stitch_to_images(...)` | averages overlapping tiles back onto the full canvas, **asserting** full coverage. Evaluating on the tile stack instead would weight interiors ~4x (landmine 12). |
| `ChangeDetectionExperiment.run()` | single entry point → JSON-serialisable result. **Always records test AUC**, which is what closed R5. |
| `select_device()` / `tune_cpu_threads()` | MPS with a CPU fallback that warns; raises torch's thread count for the numpy half |

**Measured**: concurrency across processes buys only **1.27x** here (E013) — one process already
largely saturates the GPU at this model size.

---

## 3. Notebooks — what each is *for*, and what it establishes

| notebook | question it answers | key thing it establishes |
|---|---|---|
| `00_environment_smoke` | does anything work? | MPS is real; and **three silent failure modes reproduced** (uint16 wrap, CHW/HWC, nodata contamination) |
| `00_data_landscape` | what is in the data? | 3.22% change rate; 23 distinct pair sizes; **train/test shift of 2.25x** |
| `01_imagery_foundations` | what is a pixel? | ESA band table **cross-validated against disk**; DN range violates spec; spectral signatures found **without using any index** |
| `02_spectral_indices` | do the indices work? | 6/6 validated **against data, not authority**; mixed-resolution cost measured |
| `03_exploratory_analysis` | is there signal at all? | **the most important notebook.** Nuisance = signal; label-free fix; autocorrelation 24-270x; effective n ≈ 1,192 |
| `04_change_detection_baselines` | how good is classical? | the honest floor **F1 0.237**; thresholding costs 24.2%; **one prediction falsified** |
| `05_first_learned_experiment` | does learning help? | 1.5-1.6x the floor; **overfits exactly as predicted** |
| `06_results_synthesis` | what did we learn? | master table + prediction scorecard. **Reads JSON, derives nothing.** |

**Every notebook has the same skeleton**, by design — if you write a new one, match it:
1. header: what it teaches, prerequisites, runtime, **data provenance (real vs synthetic)**
2. numbered steps, each: markdown *why* → real code → **"Unpacking this"** (toy example / decode / failure mode)
3. `Checkpoint N passed:` prints backed by real `assert`s
4. save a JSON record to `artifacts/`
5. closing **"What we learned"** and **"Open questions / next experiments"**

---

## 4. Where measurements live

**Never re-derive a number.** Every experiment wrote a machine-readable record:

| file | holds |
|---|---|
| `artifacts/00_smoke_record.json` | environment + the three reproduced failure modes |
| `artifacts/00_landscape_record.json` | dataset structure, per-pair stats, split shift |
| `artifacts/01_foundations_record.json` | band table source, DN measurements, border test, B10 |
| `artifacts/02_indices_record.json` | index provenance, validation verdicts, resolution cost |
| `artifacts/03_eda_record.json` | offsets, AUC by variant, correlations, spatial structure |
| `artifacts/04_baselines_record.json` | per-scorer metrics, threshold transfer, the negative result |
| `artifacts/05_learned_record.json` | architecture, training history, per-city results |
| `artifacts/06_synthesis_record.json` | master table, prediction scorecard, ranked ablations |
| `artifacts/07_ablation_record.json` | multi-seed + band-subset results |
| `artifacts/05_siamese_unet_best.pt` | model weights + normaliser stats + config |

---

## 5. `docs/` — the knowledge tiers, and why there are several

Deliberate duplication. The same knowledge in different shapes, because different readers arrive with
different needs — and because writing it twice catches errors.

| file | shape | for |
|---|---|---|
| `00_START_HERE.md` | orientation | a fresh session, 5 minutes |
| `FUNDAMENTALS_FOR_BEGINNERS.md` | **narrative tutorial** | someone who knows nothing, reading cold |
| `GLOSSARY.md` | **lookup table** | someone who hit one unfamiliar term |
| `LANDMINES.md` | **warnings** | anyone about to write code |
| `DECISIONS.md` | **decision record** | anyone about to change a design |
| `CODE_MAP.md` | **map** | anyone asking "which file?" |
| `EXPERIMENT_LOG.md` | **chronological record** | anyone asking "what was measured?" |
| `dataset_dossier.md` | reference | dataset choices, sizes, licences |
| `sar_vs_optical.md` | deep dive | radar vs optical (optical measured, SAR = reading list) |
| `benchmark_landscape.md` | deep dive | the five datasets, every citation fetched |
| `agent_architecture.md` | design | how an agent would use these primitives (**not built**) |
| `Knowledge_Docs/*.xlsx` | spreadsheet | colour-zoned knowledge tier, hand-tuned |

---

## 6. Dependency direction (nothing here is circular)

```
   io_stac.py  ──────────────┐         (lowest layer: files and band facts)
       │                     │
       ▼                     ▼
   indices.py           tiling.py      (both need band order / raster reading)
       │                     │
       └──────┐       ┌──────┘
              ▼       ▼
          changedet.py                 (scorers; uses no metrics)
              │
              ▼
           metrics.py                  (independent: pure numpy, no remsense imports)
              │
              ▼
          notebooks/                   (import everything, define nothing reusable)
```

`metrics.py` imports nothing from the package — it is pure numpy — so it can be trusted independently
of any I/O behaviour.

---

## 7. If you are adding code

1. **Is it reusable?** → `src/remsense/`, with a `__main__` self-check and tests. Otherwise inline it.
2. **Read `LANDMINES.md` first.** Cast to float32, NaN for undefined, raise on shape mismatch, resolve
   by name.
3. **Add a `__main__` block** that verifies your module's own claims on tiny hand-checkable inputs.
   Every existing module has one and all pass.
4. **Write assertions with expected numbers**, not eyeball checks. Two of this project's real bugs were
   caught by assertions written earlier for unrelated reasons.
5. **Run an experiment?** JSON to `artifacts/` **and** an entry in `docs/EXPERIMENT_LOG.md`.
6. **Label every claim** VERIFIED or UNVERIFIED.
