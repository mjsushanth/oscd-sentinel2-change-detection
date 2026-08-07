# START HERE — orientation for a fresh session (human or agent)

> Read this file first. It is ~5 minutes and it will stop you making the specific mistakes this
> project already made and fixed. If you read nothing else, read sections 1, 2 and 6.

---

## 1. The one thing to know

**This is a research record, not a product.** Nothing here is meant to be deployed. The deliverable
is *understanding*: 8 executed Jupyter notebooks, 6 Python modules, and a set of markdown documents
that together answer "how does satellite change detection actually work, and how well does it work
when you measure it honestly?"

**The project is COMPLETE, not in progress.** All 10 planned work items plus 2 ablations are
finished, verified, and written up. You are **extending a finished record**, not finishing a build.
There are no stubs, no `NotImplementedError`, no TODO placeholders in `src/remsense/`.

**The single most important number:** on 10 held-out cities, the best classical detector reaches
**F1 0.237** and the best learned model reaches **F1 0.432**. Both are *weak in absolute terms* — an
IoU of 0.30 means predicted and true change regions overlap on under a third of their union. If you
are tempted to describe this system as working well, don't.

---

## 2. What this project is about, in one diagram

```
   Two satellite pictures of the same city, years apart.
   Which pixels changed?

        2016                    2018                  answer we want
   +-------------+         +-------------+         +-------------+
   | . . . . . . |         | . . . . . . |         | . . . . . . |
   | . . . . . . |   -->   | . . # # . . |   ==>   | . . X X . . |
   | . . . . . . |         | . . # # . . |         | . . X X . . |
   | . . . . . . |         | . . . . . . |         | . . . . . . |
   +-------------+         +-------------+         +-------------+
     empty land              new building            "changed"

   That is the entire task. It is called BITEMPORAL CHANGE DETECTION.
   "Bitemporal" = two points in time. That is all it means.
```

The hard part is **not** the algorithm. The hard part is that the two pictures differ for a hundred
reasons that have nothing to do with the ground: different sun angle, different season, haze,
clouds, the satellite being in a slightly different place. This project's central finding is that
**those nuisance differences are as large as the real change signal**, and most of the work is
separating them.

---

## 3. Where to go next, by what you want

| I want to... | Go to |
|---|---|
| understand the domain from absolute zero, no jargon | `docs/FUNDAMENTALS_FOR_BEGINNERS.md` |
| find any document in this repo | `docs/DOCUMENTATION_INDEX.md` |
| know what every file and function is for | `docs/CODE_MAP.md` |
| know why the code is shaped this way | `docs/DECISIONS.md` |
| **avoid breaking something subtly** | `docs/LANDMINES.md` ← read before writing code |
| see the results and how they were obtained | `docs/EXPERIMENT_LOG.md` |
| look up a term or acronym | `docs/GLOSSARY.md` |
| know what was actually run and when | `PROGRESS_LEDGER.md` |
| get the executive summary | `SESSION_REPORT.md` |

---

## 4. What is real vs what is not

### Real, verified, executed
```
notebooks/*.ipynb          all 8 execute top-to-bottom, 0 errors, outputs saved in the file
src/remsense/*.py          6 modules, each with a __main__ self-check that passes
tests/                     104 tests: 99 pass + 5 DELIBERATE failures (see LANDMINES §9)
data/oscd/                 real Sentinel-2 imagery, 1.27 GB, MD5-verified
data/levircd/              real imagery, 4.94 GB, MD5-verified -- but NEVER USED (see below)
artifacts/*.json           machine-readable record of every measurement
artifacts/*.png            32 figures, all regenerable
```

### Real but incomplete / unused
- **LEVIR-CD is downloaded and verified but no experiment used it.** 637 pairs sitting idle. This is
  the single biggest unexploited asset here, and the highest-value next experiment.
- **`docs/sar_vs_optical.md` is half-verified by design.** Its optical half is measured in this
  repo; its SAR half is an explicit reading list. **No SAR data was ever acquired.**
- **`docs/agent_architecture.md` is a design, not code.** LangGraph is **not installed**. Nothing in
  that document has been executed.

### Not real — do not assume it exists
- There is **no trained production model**, no API, no deployment, no CI.
- There is **no comparison to published benchmark results anywhere.** No published figure was ever
  fetched, so none is quoted. If you need one, fetch it yourself and label it.
- There is **no cloud masking that works.** The attempt failed twice and was abandoned; see
  `LANDMINES.md` §6.

---

## 5. The epistemic convention — this matters more than usual here

Every factual claim in this repository is labelled:

- **VERIFIED** — fetched, ran, or observed *in this repo*, with the output saved.
- **UNVERIFIED** — plausible and probably right, but not checked here. Treat with suspicion.

This is not decoration. The project deliberately records things it could not confirm, including
**one prediction that was flatly falsified** and several tests that turned out to be broken. If you
add to this repo, keep the convention. **An admitted gap is more useful than a confident guess.**

Specifically: **never quote a benchmark number, URL, dataset size, or API signature you have not
personally verified.** The whole record's value depends on that being true throughout.

---

## 6. The five things that will bite you

Short version. Full detail with evidence in `docs/LANDMINES.md`.

1. **`oscd_train[0]` is `paris`, not `abudhabi`.** torchgeo builds its file list with an unsorted
   `glob`. Always resolve cities by name.
2. **torchgeo-loaded OSCD has no coordinates.** It reads the `_rect` folders, which have
   `crs=None`. You cannot report where a change happened from them.
3. **Never use `accuracy`.** At a 3.22% change rate, a do-nothing detector scores 96.8%. The
   function is deliberately named `accuracy_diagnostic_only`.
4. **Cast to float32 before arithmetic.** Inputs are `uint16`; `1200 - 1600` gives `65136`, silently.
5. **A threshold is a parameter fitted to a change rate.** Tuning it on train (2.30% changed) and
   applying to test (5.17%) loses 24.2% of achievable F1.

---

## 7. How to run anything

```bash
cd /path/to/oscd-sentinel2-change-detection

# one-time setup (Python 3.12 pinned; the system 3.14 lacks the wheels)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m ipykernel install --user --name remsense --display-name "Python (remsense)"

# confirm the environment is real rather than assumed
.venv/bin/python verify_environment.py

# run the tests
.venv/bin/python -m pytest tests/ -q          # expect: 99 passed, 5 xfailed

# every module verifies its own claims
.venv/bin/python -m remsense.indices          # and io_stac, metrics, changedet, tiling

# re-execute a notebook (this is how each was verified)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/03_exploratory_analysis.ipynb
```

**`uv pip install -e .` is load-bearing.** It is what makes `from remsense.indices import ndvi`
resolve in notebooks, scripts and pytest alike. **There is no `sys.path` manipulation anywhere in
this repo, by design.** If an import fails, that command is the fix — do not add a path hack.

**Hardware:** Apple Silicon, no CUDA. Torch runs on **MPS**. Nothing here may assume CUDA. Note that
MPS is **not deterministic**, so re-running training gives slightly different numbers (see
`LANDMINES.md` §10).

---

## 8. If you are an AI agent picking this up

Do these in order:

1. Read this file, then `docs/LANDMINES.md`. Together ~10 minutes, and they prevent the
   most likely category of error: producing a plausible wrong number without any error being raised.
2. Read `docs/DECISIONS.md` before changing any design. Most of the "obvious improvements" available
   to you were already considered and rejected for a measured reason.
3. **Do not re-derive numbers.** Every measurement lives in `artifacts/*_record.json`. Read it.
   `notebooks/06_results_synthesis.ipynb` reads those files and re-derives nothing, deliberately —
   follow that pattern so there is one source of truth.
4. If you run an experiment, write the result to `artifacts/` as JSON **and** append an entry to
   `docs/EXPERIMENT_LOG.md`. The log is append-only and chronological.
5. Label every claim VERIFIED or UNVERIFIED. If you are unsure, it is UNVERIFIED.
6. **Do not touch `Knowledge_Docs/RemSense_GeoInt_Research_v1.xlsx`** unless the human explicitly
   asks. It is a separate, hand-tuned knowledge tier.

---

## 9. The honest state of the science

Read this before you form any impression that the problem is solved.

- Both detectors are **weak**. IoU 0.14 (classical) and 0.26 (learned, headline arm).
- The learned model's advantage is **1.60x the classical floor** on the headline arm — the 13-band
  configuration fixed before any model ran. A 10-band variant reaches 1.82x but was chosen on the test
  split, so it is reported as ablation A2, not as the result (`RD-20260729-02`). Either way the
  seed-to-seed spread is a large fraction of the improvement, so the number is a range.
- The advantage **is** a genuinely better score, not just a better-placed cutoff: give both detectors a
  perfect per-scene threshold and the learned model still wins by 1.32x (E014). An earlier version of
  this file's summary said the opposite; it was measured on one unlucky restart in the wrong metric.
- One prediction derived from two independently verified facts turned out to be **wrong** (spectral
  indices made change detection worse, not better). **Now explained** (E015): the reasoning relied on
  *multiplicative* brightness invariance while the measured nuisance is *additive*, which normalised
  differences cannot cancel. The prediction was mis-specified rather than mysterious.
- The largest single addressable error source — thresholding, at 24.2% of achievable F1 — is
  **unfixed**. Ablation A3 tried and recovered 0% under an honest protocol (E012).
- The **|offset| pre-flight check does not work out of sample.** It was the project's proudest
  label-free result, but every published figure for it was measured in-sample; the first held-out test
  gives R² of -0.03 (E016). The offset *correction* is unaffected and still works.
- Everything is measured on **one dataset, 24 image pairs, 10 test cities**. No claim of generality
  is supported.

That is the accurate picture. The value of this repo is the *method* — measure the data before
modelling it, label what you have not checked, and let a prediction fail in public — more than any
number it produced.
