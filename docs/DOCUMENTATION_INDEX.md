# Documentation index — the complete resource directory

> Every document, notebook, module and artifact in this repository, routed by what you are trying to
> do. If you cannot find something here, it does not exist.

---

## Getting started — in this order

| # | resource | path | why |
|---|---|---|---|
| 1 | **START HERE** | [00_START_HERE.md](00_START_HERE.md) | orientation. the one thing to know, what is real vs not, the 5 traps. **5 min.** |
| 2 | **Fundamentals for beginners** | [FUNDAMENTALS_FOR_BEGINNERS.md](FUNDAMENTALS_FOR_BEGINNERS.md) | the whole domain from absolute zero, no jargon assumed. **20 min.** |
| 3 | **Landmines** | [LANDMINES.md](LANDMINES.md) | 16 traps that give plausible wrong answers with no error raised. **Read before writing code.** |
| 4 | Project README | [../README.md](../README.md) | goals, headline result, how to run |
| 5 | Visual overview | [../artifacts/diagram_project_overview.svg](../artifacts/diagram_project_overview.svg) | the whole project on one page |

---

## Core knowledge — the same material in four deliberately different shapes

| shape | resource | use when |
|---|---|---|
| **narrative tutorial** | [FUNDAMENTALS_FOR_BEGINNERS.md](FUNDAMENTALS_FOR_BEGINNERS.md) | reading cold, front to back |
| **lookup table** | [GLOSSARY.md](GLOSSARY.md) | you hit one unfamiliar term |
| **executable** | [../notebooks/](../notebooks/) | you want to see it run and poke at it |
| **spreadsheet** | [../Knowledge_Docs/RemSense_GeoInt_Research_v1.xlsx](../Knowledge_Docs/RemSense_GeoInt_Research_v1.xlsx) | colour-zoned, scannable, side-by-side comparison |

The duplication is intentional. Different readers arrive with different needs, and writing the same
thing twice catches errors that writing it once does not.

---

## Engineering documentation

| category | resource | description |
|---|---|---|
| **Code** | [CODE_MAP.md](CODE_MAP.md) | what every file and function is for; dependency direction; the notebook skeleton |
| | [../src/remsense/](../src/remsense/) | 6 modules, each with a `__main__` self-check (plus `__init__.py`) |
| | [../src/remsense/experiment.py](../src/remsense/experiment.py) | shared learned-detector harness: architecture, training, evaluation. Records AUC by default. |
| | [../verify_environment.py](../verify_environment.py) | observes and reports the real environment state |
| **Decisions** | [DECISIONS.md](DECISIONS.md) | 35 numbered decisions with reasoning, rejected alternatives, and **what would reverse each** |
| **Warnings** | [LANDMINES.md](LANDMINES.md) | the traps, with evidence and the fix |
| **Tests** | [../tests/](../tests/) | 121 tests: 116 pass + 5 **deliberately failing** tripwires |
| **Setup** | [../pyproject.toml](../pyproject.toml) | dependencies; Python pinned to 3.12 |
| **Visuals** | [../artifacts/diagram_pipeline.svg](../artifacts/diagram_pipeline.svg) | the analysis pipeline, end to end |

---

## Research documentation

| category | resource | description |
|---|---|---|
| **Results** | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | **the primary research record.** E000-E018 chronological, every number sourced |
| | [../notebooks/06_results_synthesis.ipynb](../notebooks/06_results_synthesis.ipynb) | master comparison table + prediction scorecard |
| | `SESSION_REPORT.md` | executive summary, verification status, open questions ranked. **Not published** — see the note below |
| **Data** | [dataset_dossier.md](dataset_dossier.md) | measured sizes, licences, what each dataset is *not* evidence for |
| | [../data/README.md](../data/README.md) | per-artifact provenance: URL, licence, access date, size, real vs synthetic |
| **Deep dives** | [sar_vs_optical.md](sar_vs_optical.md) | radar vs optical. **Optical half measured here; SAR half is an explicit reading list.** |
| | [benchmark_landscape.md](benchmark_landscape.md) | OSCD, LEVIR-CD, LEVIR-CD+, S2Looking, WHU-CD — every citation fetched |
| | [agent_architecture.md](agent_architecture.md) | grounded-citation LangGraph design + the designs these findings **forbid**. **Not built.** |
| | [READ_ACROSS.md](READ_ACROSS.md) | **register of late findings pushed back through earlier work.** R1-R5, all closed; carries the binding closing protocol |
| | [REVIEW_RESPONSES.md](REVIEW_RESPONSES.md) | replies to the research-director review, all 16 finding IDs |
| **Process** | `PROGRESS_LEDGER.md` | append-only build log, including every defect found and fixed. **Not published** — see the note below |

> **A note on unpublished files.** This project was built with autonomous coding agents.
> `PROGRESS_LEDGER.md`, `SESSION_REPORT.md` and `AUTONOMOUS_RUN_PROMPT.md` are the machinery that
> drove them — run prompts, per-iteration state, and end-of-run summaries — and are deliberately
> excluded from the public repository. Other documents still refer to them by name, because they
> were the working record at the time of writing. Everything they established that matters to a
> reader is in `EXPERIMENT_LOG.md`, `DECISIONS.md`, `LANDMINES.md` and `READ_ACROSS.md`.
>
> The review record *is* published — `reviews/REVIEW_QUEUE.md` and `REVIEW_RESPONSES.md` — because
> four of this project's headline claims were deflated by it, and those corrections would otherwise
> be unverifiable assertions.

---

## Notebooks, in reading order

| # | notebook | teaches | runtime |
|---|---|---|---|
| 0 | [00_environment_smoke.ipynb](../notebooks/00_environment_smoke.ipynb) | environment works; first raster; first MPS; 3 failure modes reproduced | 4 s |
| 1 | [00_data_landscape.ipynb](../notebooks/00_data_landscape.ipynb) | what OSCD and LEVIR-CD contain, measured | 4 s |
| 2 | [01_imagery_foundations.ipynb](../notebooks/01_imagery_foundations.ipynb) | what a satellite pixel *is*; bands, GSD, radiometry, signatures | 4 s |
| 3 | [02_spectral_indices.ipynb](../notebooks/02_spectral_indices.ipynb) | 6 indices from scratch, validated against data | 3 s |
| 4 | [03_exploratory_analysis.ipynb](../notebooks/03_exploratory_analysis.ipynb) | **most important.** Is there signal at all, and where is it hiding? | 5 s |
| 5 | [04_change_detection_baselines.ipynb](../notebooks/04_change_detection_baselines.ipynb) | metrics by hand; classical baselines; the honest floor | 14 s |
| 6 | [05_first_learned_experiment.ipynb](../notebooks/05_first_learned_experiment.ipynb) | Siamese U-Net on MPS | 3 m 20 s |
| 7 | [06_results_synthesis.ipynb](../notebooks/06_results_synthesis.ipynb) | everything in one table | 2 s |

---

## Measurements — never re-derive these

| record | holds |
|---|---|
| [00_smoke_record.json](../artifacts/00_smoke_record.json) | environment + reproduced failure modes |
| [00_landscape_record.json](../artifacts/00_landscape_record.json) | dataset structure, per-pair stats, train/test shift |
| [01_foundations_record.json](../artifacts/01_foundations_record.json) | band table source, DN range, border test, B10 |
| [02_indices_record.json](../artifacts/02_indices_record.json) | index provenance, validation verdicts, resolution cost |
| [03_eda_record.json](../artifacts/03_eda_record.json) | offsets, AUC by variant, correlations, spatial structure |
| [04_baselines_record.json](../artifacts/04_baselines_record.json) | per-scorer metrics, threshold transfer, the negative result |
| [05_learned_record.json](../artifacts/05_learned_record.json) | architecture, training history, per-city results |
| [06_synthesis_record.json](../artifacts/06_synthesis_record.json) | master table, prediction scorecard, ranked ablations |
| [07_ablation_record.json](../artifacts/07_ablation_record.json) | multi-seed stability + band-subset ablation |
| [08_readacross_record.json](../artifacts/08_readacross_record.json) | classical scorers on 10 vs 13 bands, paired per city (E009) |
| [09_seasonal_record.json](../artifacts/09_seasonal_record.json) | acquisition dates, seasonal vs elapsed gap, partial correlations (E010) |
| [10_learned_auc_record.json](../artifacts/10_learned_auc_record.json) | learned AUC recovered from saved weights; score-vs-threshold split (E011) |
| [11_r3_offset_record.json](../artifacts/11_r3_offset_record.json) | offset correction for the learned arm, 8 runs paired by seed (E013) |
| [12_a3_adaptive_record.json](../artifacts/12_a3_adaptive_record.json) | four thresholding strategies, train-vs-test reversal, rate predictor (E012) |
| [13_matched_metrics_record.json](../artifacts/13_matched_metrics_record.json) | average precision + matched 2x2, single seed (E014) |
| [14_headline_arm_record.json](../artifacts/14_headline_arm_record.json) | **the headline arm in every metric**, 4 seeds, + determinism check (E018) |
| [15_threshold_sweep_record.json](../artifacts/15_threshold_sweep_record.json) | extended threshold grid + learned oracle ceiling, 4 seeds (E018) |
| [16_quantification_record.json](../artifacts/16_quantification_record.json) | adjusted count + median sweep for label-free change-rate estimation, two score arms, 12 pre-registered predictions (E020) |
| [environment_report.json](../artifacts/environment_report.json) | observed package versions and MPS state |

---

## Scripts

| script | does |
|---|---|
| [acquire_datasets.py](../scripts/acquire_datasets.py) | idempotent, MD5-verified dataset download. Re-running with data present is a no-op. |
| [run_ablations.py](../scripts/run_ablations.py) | ablations A1 (multi-seed) and A2 (band subset), paired by seed |
| [run_readacross.py](../scripts/run_readacross.py) | read-across R1: classical scorers on 10 vs 13 bands, notebook 04's protocol (E009) |
| [run_r4_seasonal.py](../scripts/run_r4_seasonal.py) | read-across R4: the acquisition-gap confound (E010). No training. |
| [run_r5_auc.py](../scripts/run_r5_auc.py) | read-across R5: AUC from saved weights, behind an F1 correctness gate (E011) |
| [run_r3_offset.py](../scripts/run_r3_offset.py) | read-across R3: offset correction for the learned arm, paired, concurrent (E013) |
| [run_a3_adaptive.py](../scripts/run_a3_adaptive.py) | ablation A3: label-free adaptive thresholding (E012) |
| [run_matched_metrics.py](../scripts/run_matched_metrics.py) | average precision + matched 2x2 from saved weights (E014) |
| [run_headline_arm.py](../scripts/run_headline_arm.py) | **the headline arm**: 13 bands, 4 seeds, saves checkpoints (E018) |
| [run_threshold_sweep.py](../scripts/run_threshold_sweep.py) | post-hoc grid extension + oracle ceiling, no retraining (E018) |
| [run_quantification.py](../scripts/run_quantification.py) | quantification of each test scene's change rate, with train-only selection of both transform and strategy (E020) |
| [verify_environment.py](../verify_environment.py) | observes package versions and MPS availability; writes JSON |

---

## Answers to specific questions

| question | where |
|---|---|
| What is NDVI / DN / GSD / IoU / CVA? | [GLOSSARY.md](GLOSSARY.md) |
| Why is change detection hard? | [FUNDAMENTALS_FOR_BEGINNERS.md](FUNDAMENTALS_FOR_BEGINNERS.md) §4.2 |
| Why can't I use accuracy? | [LANDMINES.md](LANDMINES.md) §5 |
| Why is Python pinned to 3.12? | [DECISIONS.md](DECISIONS.md) D-01 |
| Why no `sys.path` anywhere? | [DECISIONS.md](DECISIONS.md) D-02 |
| Why did the tests fail? | They didn't — 5 are deliberate. [LANDMINES.md](LANDMINES.md) §9 |
| How good is this system, really? | [00_START_HERE.md](00_START_HERE.md) §9 |
| Which prediction was wrong? | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) E005, and the scorecard in E007 |
| Why is LEVIR-CD downloaded but unused? | [DECISIONS.md](DECISIONS.md) D-06 |
| Is an old number still trustworthy? | [READ_ACROSS.md](READ_ACROSS.md) — R1-R5, all closed |
| Is the learned model actually better? | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) E011 — 1.048x on AUC, 1.508x on F1 |
| How does this compare to published work? | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) E019 — published best F1 57.92 vs ours 37.85/45.53 |
| Can a scene's change rate be estimated without its labels? | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) E020 — yes, 1.24x better than A3's regression; the honest protocol still declines it |
| Why does adaptive thresholding keep failing? | [LANDMINES.md](LANDMINES.md) §15 — the validation split, not the estimator. Three refusals now |
| Was the 24.2% threshold loss recovered? | No. [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) E012, and [LANDMINES.md](LANDMINES.md) §15 |
| What should I do next? | the ranked ablations in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) E007 |
| Can I trust this number? | Check for VERIFIED / UNVERIFIED next to it. If unlabelled, treat as unverified. |

---

## Reading paths by role

**"I have 5 minutes."**
[00_START_HERE.md](00_START_HERE.md) §1, §2, §6.

**"I am new to remote sensing."**
[FUNDAMENTALS_FOR_BEGINNERS.md](FUNDAMENTALS_FOR_BEGINNERS.md) → [00_environment_smoke.ipynb](../notebooks/00_environment_smoke.ipynb) → [01_imagery_foundations.ipynb](../notebooks/01_imagery_foundations.ipynb).

**"I am about to write code."**
[LANDMINES.md](LANDMINES.md) → [CODE_MAP.md](CODE_MAP.md) → [DECISIONS.md](DECISIONS.md).

**"I want to know if the results are any good."**
[00_START_HERE.md](00_START_HERE.md) §9 → [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) E005-E008 → [06_results_synthesis.ipynb](../notebooks/06_results_synthesis.ipynb).

**"I am an AI agent continuing this work."**
[00_START_HERE.md](00_START_HERE.md) §8 → [LANDMINES.md](LANDMINES.md) → [DECISIONS.md](DECISIONS.md) → the ranked ablations in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) E007.

**"I want to extend the research."**
E007's ablation table (ranked). **A1 and A2 are done** — see E008 and [READ_ACROSS.md](READ_ACROSS.md). Start with **A3** (adaptive per-scene thresholding), the largest measured unaddressed loss at 24.2% of achievable F1.
