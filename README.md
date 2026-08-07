# oscd-sentinel2-change-detection

**Satellite change detection built from first principles, then evaluated strictly enough to
demolish four of its own claims.**

Classical baselines and a ~269k-parameter Siamese U-Net on OSCD Sentinel-2 bitemporal pairs, run
on Apple Silicon. Every threshold is chosen without touching the test split, every acronym is
expanded on first use, and every factual claim is labelled VERIFIED or UNVERIFIED. The result is
a **baseline-level reimplementation on a published benchmark, with the split and both metric
conventions stated so the comparison can actually be checked** — which is a smaller claim than
this project started out making, and a sounder one.

Written for a capable engineer who is a **complete newcomer to remote sensing**. Every "clever"
code cell is followed by an *Unpacking this* section that reduces it to a toy example you can
read by eye.

---

## What it answers

1. What is actually in a satellite raster, and what makes geospatial data harder than photos?
2. Which spectral index measures which physical surface, and *why* does that band ratio work?
3. How well do **classical** change-detection methods do, measured honestly?
4. Does a small **learned** model beat them at laptop scale — and what does that legitimately prove?
5. What would a grounded, citation-producing multi-agent system need from these primitives?

---

## Headline result

OSCD, 10 held-out cities, whole-image pixel metrics, every threshold chosen without the test split:

| detector | mean per-pair F1 | mean per-pair IoU | average precision | vs classical floor |
|---|---|---|---|---|
| classical `absdiff_corrected` | 0.237 ±0.150 | 0.143 ±0.097 | 0.283 | 1.00x |
| **Siamese U-Net, all 13 bands (4 seeds)** | **0.378 ±0.025** | **0.257** | **0.431 ±0.031** | **1.60x** (per-seed 1.43–1.71x) |

Average precision is *threshold-free* — it measures how well the detector ranks real change above
everything else, with no cutoff involved. Its ratio (1.53x) nearly matches the F1 ratio (1.60x),
which is how we know the gain is detection quality and not a lucky cutoff.

A small neural network finds about **1.6x as much real change** as the best arithmetic baseline.
Every restart beat the baseline, so the direction is solid. It is also **not a working system.**

The headline uses **all 13 bands** because that configuration was fixed before any model ran. A
10-band variant scores higher (F1 0.432, 1.82x) and is reported as **ablation A2**, *not* as the
headline: it was chosen on the test split, and this project's own rule forbids that
([LANDMINES §15](docs/LANDMINES.md)). Corrected in response to review finding `RD-20260729-02`.

### Read the caveats with the numbers, not after them

- **The spread is a large fraction of the effect.** Per-pair σ is ±0.150 on the baseline; the
  learned model's four restarts span 0.339–0.404 F1. The direction is solid, the exact figure is
  not — hence a range.
- **Both detectors are weak in absolute terms.** IoU 0.257 means predicted and true change regions
  agree on about a quarter of their combined area. "1.60x the baseline" does not mean "it works."
- **The gain is mostly recall, but not only recall.** Recall rises 2.14x and precision *also* rises
  1.13x. The model finds much more real change without becoming less trustworthy when it fires.
- **The gain is a better score, not a better-placed cutoff.** Threshold-free AP gives 1.525x;
  honestly-thresholded F1 gives 1.596x. Give **both** detectors a perfect per-scene cutoff and the
  learned model still wins 1.456x. Thresholding is worth roughly **10%** of the gap.
- **Against published work this is real but short of the field.** Daudt, Le Saux & Boulch (ICIP
  2018) report **F1 57.92** on OSCD using all 13 bands and **the same 14/10 city split**. This gets
  **37.85** as a mean over test cities, or **45.53** pooled over all pixels. Published work is
  ~1.3–1.5x better depending on which convention is fair — and the paper does not state which it
  used, so both of ours are quoted rather than the flattering one. Their best architecture is the
  same shared-encoder-absolute-difference design used here, arrived at independently.
- **Honest thresholding costs 24.2% of achievable F1, and none of it has been recovered.** Ablation
  A3 tried four label-free fixes and recovered **0%**. E020 then tried the established literature
  (this task is called **quantification**) and got a genuinely better rate estimator — 1.24x — that
  the same protocol still **declines**. Three refusals in, the diagnosis has changed: what blocks
  this is the validation split, not the estimator.

---

## Why this repository is worth reading

Not for the detector. For the **four narratives this project deflated with its own later work** —
each one had been written down as true, and each cost compute to overturn:

| # | The claim | What killed it |
|:--|:--|:--|
| 1 | Headline is 1.82x | The winning arm was selected on the **test split**, against the project's own §15. Restored to 1.60x. |
| 2 | "Nearly all the advantage is threshold placement" | Measured on one unlucky restart, in ROC-AUC, which understates ranking when positives are rare. Withdrawn. |
| 3 | \|offset\| predicts detectability | Failed the first out-of-sample test it was ever given: held-out **R² = −0.03**. |
| 4 | This is a competitive detector | Fetching the reference paper put mean-per-pair F1 (**37.85**) essentially on the patch baseline (**37.69**) that paper reports *beating*, against its best of 57.92. |

Plus genuine negative results: index-space detection fails, and for neither of the two mechanisms
proposed for it; label-free threshold adaptation recovers 0% of what honest thresholding costs; the
reviewer-proposed mechanism for the learned gain dissolves into a ceiling artefact.

**→ [docs/LANDMINES.md](docs/LANDMINES.md)** — 16 traps that give plausible **wrong** answers with
no error raised. The most useful thing here.

---

## Pipeline

```mermaid
flowchart TB
    subgraph ACQ["Acquired, never committed"]
        HF["HuggingFace mirrors"] --> OSCD["OSCD · 24 pairs<br/>13 bands · 10 m GSD"]
    end

    subgraph PREP["Preparation"]
        OSCD --> SPLIT["14 train cities / 10 test cities<br/>the published split"]
        SPLIT --> TILE["tiling.py<br/>overlapping tiles · 2.4% positives"]
    end

    subgraph DETECT["Detection"]
        TILE --> CLS["classical<br/>absdiff · CVA · PCA-kmeans<br/>index-space variants"]
        TILE --> NN["Siamese U-Net · 269k params<br/>shared encoder → abs-diff<br/>weighted BCE + soft Dice · MPS"]
    end

    subgraph EVAL["Honest evaluation"]
        CLS --> THR["threshold chosen on validation only<br/>never on test"]
        NN --> THR
        THR --> STITCH["stitch overlapping tiles<br/>whole-image pixel metrics"]
        STITCH --> M["F1 · IoU · average precision"]
    end

    M --> REC["artifacts/*_record.json<br/>every number, with its arm named"]
```

---

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python verify_environment.py
```

`uv pip install -e .` is what makes `from remsense.indices import ndvi` resolve identically in
notebooks, scripts, and pytest. There is **no `sys.path` manipulation anywhere in this repo** — if
an import fails, the editable install is missing, and that is the thing to fix.

Tests — **135: 130 pass + 5 deliberately-failing tripwires** (`xfail`), ~3 s, no GPU:

```bash
.venv/bin/python -m pytest tests/ -q
```

Fetch the data (idempotent; ~1.3 GB for OSCD, nothing is redistributed here):

```bash
.venv/bin/python scripts/acquire_datasets.py
```

Reproduce the read-across experiments, cheapest first:

```bash
.venv/bin/python scripts/run_r4_seasonal.py && .venv/bin/python scripts/run_r5_auc.py && .venv/bin/python scripts/run_readacross.py && .venv/bin/python scripts/run_a3_adaptive.py
```

Execute a notebook headlessly — this is how every notebook here was verified:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/00_environment_smoke.ipynb
```

**Hardware:** Apple Silicon, ~24 GB unified memory. **No CUDA.** Torch runs on the **MPS** (Metal
Performance Shaders) backend, and nothing here may assume otherwise. Memory-hungry steps are
subsampled, and the subsampling is always stated in the notebook that does it.

---

## Reading order

`built` means the notebook exists and executes top-to-bottom with outputs saved.

| # | Notebook | What it gives you |
|---|------|-------------------|
| 0 | [00_environment_smoke](notebooks/00_environment_smoke.ipynb) | Proves the environment works; first contact with a raster and with Apple MPS. |
| 1 | [00_data_landscape](notebooks/00_data_landscape.ipynb) | Which datasets exist, their **measured** sizes, and a dissection of the one we chose. |
| 2 | [01_imagery_foundations](notebooks/01_imagery_foundations.ipynb) | Bands, wavelengths, resolution, radiometry, nodata — from zero. |
| 3 | [02_spectral_indices](notebooks/02_spectral_indices.ipynb) | NDVI, NDBI, NDWI, MNDWI, NBR, BSI from scratch, validated against measured spectra. |
| 4 | [03_exploratory_analysis](notebooks/03_exploratory_analysis.ipynb) | Is there enough signal to detect change at all, and where is it hiding? |
| 5 | [04_change_detection_baselines](notebooks/04_change_detection_baselines.ipynb) | Classical baselines plus metrics built by hand. Honest floor: F1 0.237. |
| 6 | [05_first_learned_experiment](notebooks/05_first_learned_experiment.ipynb) | The Siamese U-Net on MPS. Beats the floor. |
| 7 | [06_results_synthesis](notebooks/06_results_synthesis.ipynb) | Every detector in one table, the prediction scorecard, ranked ablations. |

### Start here if you are arriving cold

| Doc | For | Time |
|:--|:--|:--|
| [00_START_HERE.md](docs/00_START_HERE.md) | orientation: what is real vs not, the 5 traps | **5 min** |
| [FUNDAMENTALS_FOR_BEGINNERS.md](docs/FUNDAMENTALS_FOR_BEGINNERS.md) | the whole domain from absolute zero | 20 min |
| [LANDMINES.md](docs/LANDMINES.md) | **16 traps that fail silently** | before coding |
| [DECISIONS.md](docs/DECISIONS.md) | 35 decisions, what was rejected, **what would reverse each** | before changing design |
| [CODE_MAP.md](docs/CODE_MAP.md) | what every file and function is for | when lost |
| [DOCUMENTATION_INDEX.md](docs/DOCUMENTATION_INDEX.md) | everything, routed by what you want to do | any time |

### Everything else

| Doc | For |
|:--|:--|
| [EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) | 20 experiments (E001–E020), chronological, with honest results and the prediction scorecard |
| [READ_ACROSS.md](docs/READ_ACROSS.md) | register of late findings pushed back through earlier work |
| [REVIEW_RESPONSES.md](docs/REVIEW_RESPONSES.md) | replies to review findings by ID, including "considered and declined, because X" |
| [REVIEW_QUEUE.md](reviews/REVIEW_QUEUE.md) | the external review that forced deflations 1, 2 and 4 — 16 findings |
| [GLOSSARY.md](docs/GLOSSARY.md) | every domain term, one line each |
| [TechNotes_NuisanceVsSignal.md](docs/TechNotes_NuisanceVsSignal.md) | working notes on the central problem, wrong turns included |
| [dataset_dossier.md](docs/dataset_dossier.md) | candidate datasets, measured sizes, licences, access notes |
| [benchmark_landscape.md](docs/benchmark_landscape.md) | OSCD, LEVIR-CD, LEVIR-CD+, S2Looking, WHU-CD — and what each is *not* evidence for |
| [sar_vs_optical.md](docs/sar_vs_optical.md) | radar vs optical, and how each fails. Optical half measured; SAR half is an explicit reading list |
| [agent_architecture.md](docs/agent_architecture.md) | how a grounded-citation agent would consume these primitives, and the designs these findings **forbid** |
| [data/README.md](data/README.md) | dataset provenance: source URL, licence, access date, measured size |

The same knowledge appears in deliberately different shapes — narrative notebook, lookup table,
executable module, colour-zoned spreadsheet (`Knowledge_Docs/`). Writing a thing twice catches
errors that writing it once does not.

---

## Layout

```
notebooks/            narrative: explains, plots, argues. Executed, outputs saved.
src/remsense/         machinery: indices, changedet, metrics, io_stac, tiling,
                      experiment (shared learned-detector harness)
scripts/              acquisition + every headless experiment run
tests/                pytest coverage for the machinery
artifacts/            figures, metrics JSON, one saved checkpoint
docs/                 deep dives, glossary, experiment log, decisions
reviews/              external review findings (reviewer-owned, append-only)
data/                 provenance README only — never any dataset content
```

**Notebooks are narrative, modules are machinery.** If logic would be pasted into a second
notebook, it belongs in `src/remsense/` and gets a test.

---

## Epistemic conventions

- **VERIFIED** — fetched, ran, or observed in this repo, with the output saved.
- **UNVERIFIED** — plausible and probably right, but not checked here. Treat with suspicion.
- A number is not a fact until it **names its arm.** Subset results are labelled as subset results;
  a number from 200 tiles on a laptop is not a leaderboard number, and every place that could be
  confused says so.

---

## Status

Engineering complete. The research question is narrower than it started and better posed for it.

Next, in order of value: a matched-metric comparison against the reference paper's exact
convention · leave-one-city-out selection so the threshold protocol stops refusing every adaptive
strategy · training on LEVIR-CD's 31,333 change instances, which is downloaded and unblocked but
which no experiment here uses (recorded honestly as [D-06](docs/DECISIONS.md), this project's
weakest resource decision).

---

## Licence

This repository's own source, notebooks, and documentation are released under the **MIT Licence** —
see [LICENSE](LICENSE).

### Datasets — **no dataset content is redistributed here**

`data/` is gitignored except for its provenance README. `scripts/acquire_datasets.py` refetches
everything from the original providers, under those providers' terms, and is idempotent.

| Dataset | Licence | Constraint |
|:--|:--|:--|
| **OSCD** — 24 Sentinel-2 pairs, 13 bands | Imagery: modified Copernicus Sentinel data, ESA. Labels: **CC BY-NC-SA** | **non-commercial**, share-alike. Quoted from the archive's own `README.txt` |
| **LEVIR-CD** — 637 RGB pairs, 0.5 m | **Academic use only; commercial use prohibited.** Also subject to Google Earth terms (imagery is Google Earth derived) | acquired and characterised; **no experiment trains on it** |

Both were fetched via `torchgeo` with `checksum=True`, so MD5s were verified against values pinned
in the library source — a truncated archive would have raised rather than silently producing bad
data.

**Stated plainly:** because OSCD labels are non-commercial and LEVIR-CD prohibits commercial use,
this project and anything derived from it are for **research and coursework use only.** Figures
under `artifacts/` that depict OSCD scenes are derived works and inherit those terms.

Cite the benchmark as: R. C. Daudt, B. Le Saux, A. Boulch, Y. Gousseau, *Urban Change Detection for
Multispectral Earth Observation Using Convolutional Neural Networks*, IGARSS 2018 — and the
architecture comparison as Daudt, Le Saux & Boulch, *Fully Convolutional Siamese Networks for Change
Detection*, ICIP 2018.

---

## Stack

Python 3.12 · PyTorch (MPS) · torchgeo · rasterio · scikit-image · scikit-learn · numpy · uv

The package is named `remsense`, retained from the project's working title.
