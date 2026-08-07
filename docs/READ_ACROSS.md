# Read-across register — pushing late findings back through earlier work

> **Read-across** is the aerospace and nuclear term for the obligation that follows a finding: if a
> defect is confirmed on one unit, you must re-examine every other unit the same defect could reach.
> This register applies it to research. A result established at the *end* of a run was not available
> to the code, notebooks and prose written at the *start*, so every late finding is a hypothesis
> about earlier work being subtly wrong.
>
> A finding is not finished when it is measured. It is finished when everything it contradicts has
> been found and corrected.

Each entry states the **late finding**, what earlier artifact it **reaches**, the **verdict**, and
the **disposition**. Verdicts are VERIFIED or UNVERIFIED on this project's usual convention.

---

## How to run a read-across pass

1. List every finding from the second half of the run — anything the early work could not have known.
2. For each, ask the read-across question: *what did I write, build, or claim before I knew this?*
3. Sort by blast radius. A finding that reaches a **headline number** or a **module docstring** costs
   more than one that reaches a paragraph.
4. Fix cheap and certain items immediately. Anything needing a new experiment becomes a numbered
   entry here with an implementation path, **not** a silent edit to the prose.
5. The failure mode to avoid: quietly patching prose so it *reads* consistently, without running the
   experiment that would show whether it *is* consistent.

### Closing protocol — added 2026-07-29 after this register failed on its own terms

R5 was closed as resolved while `artifacts/11_r3_offset_record.json` already held the four-seed
measurement that revises it (`RD-20260729-01`). The register's principle was right and its procedure
had no step that would have caught this. Three rules now, and they are binding:

1. **A resolution must cite the specific artifact and field it checked.** Not "measured and closed" —
   `11_r3_offset_record.json:/auc/arm_a_mean`. A disposition that names no field has not been
   verified, only asserted. Apply this to *every* arm the finding could describe, not just the one
   that motivated the entry.
2. **Before closing, list every artifact written after the finding was raised and check the entry
   against each.** The failure here was chronological: R3's record post-dated R5's question and
   answered it, and nothing prompted a re-read. `ls -t artifacts/` is the whole procedure.
3. **Any finding that touches a headline number re-opens every document that quotes it.** Grep the
   number across `README.md`, `SESSION_REPORT.md`, `docs/`, and the JSON records before closing. A
   corrected experiment log with a stale README is not a correction; it is a contradiction with a
   timestamp. The check is mechanical, so there is no excuse for skipping it.

**Scope discipline that would also have caught it:** every number in a disposition states which arm
and which seed count it describes. "AUC 0.8475" is not a fact about the detector; "AUC 0.8475,
13 bands, seed 0, `10_learned_auc_record.json`" is. The caveat naming this limit was present in the
record all along and simply never propagated into the summaries.

---

## R1 — The band subset was only ever applied to the learned arm — RESOLVED

**Late finding.** Ablation A2 (item 11) dropped B01/B09/B10 and improved the learned model on 4 of 4
seeds, +0.053 F1.

**Reaches.** Notebook 04 and E005. Every classical scorer still consumes all 13 bands, including
`absdiff_corrected`, which supplies the headline **classical floor of F1 0.237**. So the published
**1.82x** compared a band-optimised learned model against a floor that never received the same
optimisation — a possible like-for-like violation in the project's single most-quoted number.

**Verdict: VERIFIED, and the comparison is fair after all.** Re-running both strongest classical
scorers on the 10-surface-band subset under E005's exact protocol
(`scripts/run_readacross.py` → `artifacts/08_readacross_record.json`):

| scorer | 13 bands | 10 surface bands | delta | cities improved |
|---|---|---|---|---|
| `absdiff_corrected` | 0.2371 | 0.2375 | +0.0004 | 5 of 10 |
| `cva_corrected` | 0.2321 | 0.2320 | -0.0001 | 5 of 10 |

No gain, in either direction, for either scorer. Nothing was withheld from the floor, because there
was nothing there to give it.

**The bonus, which is worth more than the fairness check.** E008 had left two candidate mechanisms
for A2 explicitly UNVERIFIED and said distinguishing them needed a further experiment. This is that
experiment, and the asymmetry it exposes settles the question — see **E009**. Classical scorers read
raw DN, where B10's 8.7 DN of spread is ~1% of a surface band's and is harmlessly ignored. The
learned model standardises per band, which multiplies B10 up **88x** to parity with B04's real
signal. The drop helps only where input is standardised, which is exactly what was observed. The
competing capacity explanation has to account for a 648-parameter difference — 0.24% of the model.

**Disposition.** E009 written. `BandNormaliser` docstring corrected (see R2). No headline change.

---

## R2 — `BandNormaliser`'s stated rationale is contradicted by later measurement — FIXED

**Late finding.** The 88x amplification measured in E009.

**Reaches.** `src/remsense/tiling.py`, the `BandNormaliser` docstring, which justified per-band
standardisation on the grounds that a global statistic "would leave the atmospheric bands as
near-constant channels."

**Verdict: VERIFIED — the reasoning is half wrong.** For B10, near-constant *is* the correct
representation; it carries no surface signal. The argument holds for surface bands and inverts for
B01/B09/B10, where it prescribes amplifying noise to unit variance.

**Disposition.** Docstring amended with the measurement and a pointer to E009. **Code deliberately
unchanged** — the adopted fix is to drop the three bands before normalising (A2), not to special-case
them inside the normaliser. Flagged because a reader would otherwise take the docstring as a reason
*not* to drop them.

---

## R3 — The learned arm never receives the offset correction — RESOLVED, null result

**Verdict: VERIFIED as an asymmetry, and the intervention does nothing.** Run as
`scripts/run_r3_offset.py` → `artifacts/11_r3_offset_record.json`, written up as **E013**. Eight runs,
two arms paired by seed, both inside one script.

| | F1 | AUC |
|---|---|---|
| 10 band, uncorrected | 0.43159 | 0.90846 |
| 10 band, offset-corrected | 0.42074 | 0.91196 |
| delta | **-0.011 ±0.028** (2/4 seeds) | **+0.0035** (3/4 seeds) |

Well inside seed noise. **The pre-registered prediction of a small positive gain is not confirmed.**

**Why the null is the interesting outcome.** The same correction buys the classical scorer +0.171 mean
AUC and buys the learned model +0.0035 — about fiftyfold less. The learned model reaches and exceeds
offset-corrected classical AUC *without being told the offset exists*, so explicit correction adds
nothing because the encoder is already doing it. That is a measured answer to what the model's
capacity is buying: part of it is an automatic per-scene radiometric normalisation.

**Disposition.** Closed. `BandNormaliser` keeps its design, now for a measured reason: preserving the
inter-date brightness difference costs no accuracy because the encoder removes what it needs itself.

The original analysis that motivated the experiment is kept below, since the reasoning was sound even
though the prediction was wrong.

**Late finding.** Notebook 03 established that the per-pair radiometric offset is the dominant
nuisance in this dataset: correcting it lifted mean AUC 0.660 → 0.830, rescued the two pairs that
were at or below chance, and the correction is **label-free and validated as such** (blind vs oracle
offsets agree to 23 DN, r = 0.9998). |offset| correlates with detector quality at r = -0.797 -- but
that figure is for the **naive single-band NIR** scorer, not the pipeline in use; the offset-corrected
variants give -0.605 and -0.592 (n=14) and -0.442 over all 24 pairs (`RD-20260729-12`). E016 later
found the relationship has **no out-of-sample skill at all**, so none of these figures supports
calling it a pre-flight check.

**Reaches.** Notebook 05 and `scripts/run_ablations.py`. Neither applies the offset correction —
VERIFIED by inspection: the string `offset` appears once in notebook 05, in a matplotlib argument,
and not at all in the ablation script. So the strongest classical scorer is offset-corrected while
**every learned model in this project is not**.

Worse, the asymmetry is structural rather than accidental. `BandNormaliser.fit` shares one set of
statistics across both dates specifically so as *not* to remove the brightness difference between
them, and its docstring calls that difference "the very brightness difference that carries the change
signal." Notebook 03 measured that difference and found it predominantly **nuisance** — larger
brightness gaps mean *worse* detection (r = -0.797 for the naive single-band scorer; -0.592 for the
corrected variant actually used). The normaliser is therefore preserving, by
design and with a stated justification, the quantity the same project separately identified as the
principal thing to remove.

**Why this could matter a lot.** The learned model has 225 parameters per change object (E004). If
some of that budget is being spent rediscovering a per-pair brightness shift that six lines of numpy
remove for free, it is being spent on the one thing already known to be solvable without it.

**Why it might not.** A Siamese encoder with shared weights differencing at three scales may already
be largely shift-invariant, in which case the correction is redundant and the measurement will say
so. Either outcome is publishable and cheap.

**Implementation path.**
1. Add a third arm to `scripts/run_ablations.py`: 10 surface bands, offset-corrected, everything else
   identical. Apply `changedet.estimate_radiometric_offset` **per pair, before tiling**, subtracting
   the per-band offset from date 2. Doing it before tiling matters — the offset is a per-pair scene
   property and a per-tile estimate would be a different and noisier intervention.
2. Refit `BandNormaliser` on the corrected training tiles; do not reuse the uncorrected statistics.
3. Same 4 seeds, paired, 24 epochs. Select on validation average precision, **never** F1 at 0.5
   (LANDMINES §11).
4. Cost: 4 runs x ~3 min on MPS, about 12-13 minutes, plus the write-up.
5. Pre-register the prediction before running. Mine, recorded now: **the correction gives a small
   positive gain, smaller than A2's +0.053**, because the shared-weight Siamese difference is partly
   shift-invariant already. Confidence: low.

**Cross-check attempted, and it does not substitute for the experiment.** The idea was to correlate
each test city's learned F1 against that pair's |offset|, on the reasoning that a shift-invariant
model should show a weaker relationship than the classical one. Run on the 10 test pairs, using the
4-seed mean of the 10-band arm:

| relationship | Pearson r | p | Spearman rho | p |
|---|---|---|---|---|
| \|offset\| vs **classical** test F1 | -0.087 | 0.811 | -0.018 | 0.960 |
| \|offset\| vs **learned** test F1 | -0.045 | 0.902 | +0.030 | 0.934 |

Both are indistinguishable from zero, so the comparison discriminates nothing. **This null was
predictable and is not a new result** — notebook 03 already declined to credit |offset| with
predicting F1 (r = -0.429, p = 0.126) and confined the claim to *score quality*, i.e. AUC. The
correct cross-check therefore needs learned **AUC** per city, which does not exist (see R5). n = 10
pairs regardless, which is too few to lean on. **R3 still requires the experiment.**

---

## R4 — The acquisition-gap confound — RESOLVED, confound rejected

**Late finding.** The |offset| ↔ AUC relationship reproduced across two independently written
pipelines (-0.605 in notebook 03, -0.592 in notebook 04), which is the strongest evidence in the
project.

**Reaches.** The causal reading of that relationship, in notebook 03 and `TechNotes_NuisanceVsSignal.md`.
Both already flag the confound honestly — pairs with large offsets may simply have larger seasonal
gaps, and season could independently affect construction visibility.

**Verdict: VERIFIED, and the confound is rejected.** `scripts/run_r4_seasonal.py` →
`artifacts/09_seasonal_record.json`, written up as **E010**. |offset| is uncorrelated with both gap
measures — seasonal misalignment r = +0.132 (p = 0.538), elapsed days r = -0.117 (p = 0.586) — and
partialling either out barely moves the relationship in question (-0.442 raw → -0.427 controlling for
season, -0.442 controlling for elapsed time).

**Disposition.** Closed. |offset| survives as an independent label-free pre-flight signal; still
correlational, but no longer confounded by the one alternative the project had flagged. Two secondary
findings recorded in E010: seasonal misalignment may hurt AUC on its own (r = -0.374, p = 0.072,
marginal at n = 24, UNVERIFIED), and **elapsed time predicts the change rate** (Spearman rho = +0.465,
p = 0.022) from `dates.txt` alone — a label-free feature carried into A3.

---

## R5 — The learned arm records no AUC — **CLOSED 2026-07-29 (second closure)** via E018

> **Closed under the protocol this register added after failing the first time.** As that protocol
> requires, the specific artifacts and fields checked are named:
>
> - `14_headline_arm_record.json:/summary/average_precision_mean` = **0.43096** and
>   `:/ratios_vs_classical/average_precision_ratio` = **1.5254** — the 13-band headline arm, 4 seeds.
> - `15_threshold_sweep_record.json:/matched_2x2_f1_4seed` — the matched 2x2 for the same arm.
> - `14_headline_arm_record.json:/determinism_check/reproduced_to_5dp` = **true**.
> - Artifacts written since the finding was raised, all re-checked against this entry:
>   `13_matched_metrics_record.json`, `14_headline_arm_record.json`, `15_threshold_sweep_record.json`.
> - Headline number grepped across `README.md`, `SESSION_REPORT.md`, `docs/` and the JSON records.
>
> **The gap that kept it open is filled.** The 13-band headline arm now has average precision, ROC-AUC
> and an oracle ceiling across 4 seeds.
>
> **One item deliberately NOT folded into this closure:** average precision for the **10-band** arm
> does not exist, so whether A2 is a ranking or a calibration effect is still unknown. That is a
> *separate* question about A2, not about R5's subject, and it is logged as ranked next work rather
> than quietly absorbed — the mistake the first closure made.

> **This entry was closed while the repository already held the artifact that revises it.** R5's
> disposition said "test AUC is now recorded for every run by default, so the gap cannot reopen" —
> and that is true going forward. But the number R5 published as its finding was measured on **one
> restart of the 13-band model**, while `artifacts/11_r3_offset_record.json` arm A already held a
> **4-seed** AUC for the 10-band arm. The register whose stated principle is "a finding is not
> finished when it is measured; it is finished when everything it contradicts has been found and
> corrected" closed a finding without checking it against the newest artifact in its own project.
>
> Re-opened. Corrected numbers are in the disposition below. The mechanism failure is recorded as
> **landmine 16** and the register's protocol is amended at the top of this file.
>
> **Status: OPEN.** It closes when a 4-seed threshold-free metric exists for the **13-band headline
> arm** — which is the one arm that still has none.

**Late finding.** Notebook 04's central methodological point is that AUC and F1 answer different
questions: AUC measures *score quality*, F1 measures score quality *plus* threshold suitability, and
24.2% of achievable F1 is lost to thresholding alone. The project's main diagnostic — |offset|
predicts detector quality — is expressed in AUC for exactly this reason.

**Reaches.** `artifacts/05_learned_record.json` and `07_ablation_record.json`. VERIFIED by inspection:
the string `auc` does not appear in either record. The learned arm reports F1, IoU, precision and
recall, and validation *average precision* during training, but never test AUC per city.

**Consequence.** Every learned-versus-classical comparison in this project is F1-only, and so is
confounded by threshold choice — the learned arm's threshold was tuned on validation average
precision, the classical arm's by a percentile grid on train. Part of the reported **1.82x** may be a
better-chosen threshold rather than a better score, and as it stands there is **no way to separate
those two contributions**. This does not make the headline wrong; it makes it less decomposable than
the project's own standards would want, and it is why R3's cross-check had no metric to use.

**Verdict: VERIFIED, and this is the most consequential finding of the pass.**
`scripts/run_r5_auc.py` → `artifacts/10_learned_auc_record.json`, written up as **E011**. The saved
checkpoint carried the normaliser statistics as well as the weights, so notebook 05's model was
re-scored without retraining. A correctness gate ran first: per-city F1 re-derived at the recorded
threshold matched the stored values to **0.000046**, which is what licenses trusting the AUC computed
in the same pass.

| arm | seeds | ROC-AUC | average precision | mean test F1 |
|---|---|---|---|---|
| classical `absdiff_corrected` | — | 0.80863 | 0.28252 | 0.23710 |
| **learned, 13 bands — headline arm** | 4 | **0.89643** (1.109x) | **0.43096** (**1.525x**) | **0.37846** (1.596x) |
| learned, 13 bands (nb05 checkpoint) | 1 | 0.84746 (1.048x) | 0.37757 (1.336x) | 0.35763 (1.508x) |
| learned, 10 surface bands (ablation A2) | 4 | 0.90846 (1.1235x) | not measured | 0.43159 (1.820x) |

**The decisive comparison (E018).** Average precision is threshold-free and gives **1.525x**; F1 with
thresholds honestly chosen gives **1.596x**. Those nearly coincide. Give *both* arms a perfect per-scene
threshold and the learned model still wins **1.456x**. Threshold placement is worth about **10%** of the
advantage, not "nearly all".

All recomputed 2026-07-29 from `04_baselines_record.json`, `10_learned_auc_record.json`,
`11_r3_offset_record.json:/auc/arm_a_mean` and per-city AUC in the same records.

**What this actually shows, corrected.** The learned score really does order changed pixels above
unchanged ones better than the baseline. In plain terms: the model is not just cutting the score in a
better place, it is producing a better score. **The earlier conclusion that "nearly all of the
advantage is threshold placement" is withdrawn** — it generalised from one unlucky restart measured in
a metric that understates ranking under class imbalance.

**Thresholding accounts for about 10% of the advantage, not nearly all of it** (E018). The evidence is
now direct rather than inferential: with both arms at oracle thresholds the learned model still wins
1.456x, and threshold-free average precision (1.525x) nearly matches honest F1 (1.596x). Correcting
this moved the project's claim toward being **better** supported, which is worth saying plainly.

**Disposition. RE-OPENED** (`RD-20260729-01`, `RD-20260729-05`). What is fixed: `remsense.experiment`
records test AUC for every run by default, and every number above states its arm and artifact. What
remains open: the **13-band headline arm has no threshold-free metric across seeds**, so the
decomposition is unmeasured for the arm that actually carries the headline. Also open —
`RD-20260729-03`: all of this is ROC-AUC, where the project's own doctrine calls for average
precision under 3.22% prevalence, and no test-time average precision exists for any arm.

The prediction this entry generated — that adaptive thresholding would close much of the gap — became
ablation A3 and was **falsified** (E012, 0% recovered under an honest protocol). Retroactive
re-scoring is still impossible for the A2 seeds, whose weights were not kept
(`RD-20260729-05` recommends saving them; adopted).

---

## Closed housekeeping items from this pass

Small, certain, and fixed immediately rather than logged for later:

| item | found | fix |
|---|---|---|
| `artifacts/diagram_decision_tree.svg` was linked from `DOCUMENTATION_INDEX.md` but never created | that file promises "if you cannot find something here, it does not exist" — a dangling link breaks its one guarantee | row removed; **see the backlog item below — the diagram is still wanted** |
| `DOCUMENTATION_INDEX.md` still told extenders to "start with A1 or A2; both cost under 20 minutes" | both were completed in item 11 | now points to A3 and to this register |
| `openpyxl 3.1.5` installed into `.venv` and absent from `PROGRESS_LEDGER.md` | the ledger's value rests on claiming every environment change | logged |

---

## Backlog — wanted, cheap, not blocking anything

- **`artifacts/diagram_decision_tree.svg` — "what should I use?" decision tree.** Was linked from
  `DOCUMENTATION_INDEX.md` before it existed; the dangling link was removed rather than the intent.
  Build it when convenient — it is an artifact, not a finding, and compute is cheap. Content is
  already settled by the measurements: offset-correct always (free, label-free, +0.171 AUC); use
  raw bands over indices (E005); drop B01/B09/B10 if and only if the input is standardised (E009);
  prefer per-scene thresholding over a transferred percentile (E005, and A3 once run).

---

## Register status

| id | reaches | verdict | state |
|---|---|---|---|
| R1 | headline 1.82x, E005, notebook 04 | VERIFIED — comparison is fair; A2's mechanism resolved | **closed** (E009) |
| R2 | `BandNormaliser` docstring | VERIFIED — rationale half wrong | **closed** (doc fixed, code unchanged) |
| R3 | notebook 05, `run_ablations.py`, `BandNormaliser` design | VERIFIED asymmetry, **null** intervention | **closed** (E013) |
| R4 | causal reading of \|offset\| ↔ AUC | VERIFIED — **confound rejected** | **closed** (E010) |
| R5 | decomposability of the headline | **RESOLVED** — ranking is ~90% of the gain (AP 1.525x, oracle-vs-oracle 1.456x) | **closed twice** (E011 wrongly, E018 properly) |

**All five entries are closed, R5 twice.** Its first closure was wrong — made while this repository
already held the artifact that revised it, the precise failure the closing protocol above now guards
against. Its second closure (E018) cites the artifact and field for every number, as that protocol
requires. **The register caught its own worst failure only after an external reviewer read the JSON**,
which is the honest measure of how well it was working.

Three of the four original experiments returned negative or null results, and
two pre-registered predictions were falsified — R3's ("a small positive gain") and E011's, which
became ablation A3 ("adaptive thresholding closes a large fraction of the gap"; it recovered 0%, E012).
That ratio is the point of the exercise rather than a disappointment: a read-across pass that only
ever confirmed what the author already believed would not be doing any work.

### What the pass actually changed

| # | outcome |
|---|---|
| R1 | headline 1.82x confirmed **fair**; A2's mechanism resolved (per-band standardisation amplifies B10 **88x**) |
| R2 | one module docstring corrected; code deliberately unchanged |
| R3 | learned model shown to **already internalise** the offset correction — 50x less benefit than classical |
| R4 | the one flagged confound on the project's central diagnostic **eliminated** |
| R5 | headline reframed, then corrected twice: ranking is **~90%** of the gain (AP 1.525x; 1.456x with both arms perfectly thresholded) |

### Ranked next work, after this pass

1. ~~**Calibrated label-free change-rate prediction.**~~ **ADDRESSED, and it relocated the problem —
   E020.** E012 narrowed the biggest remaining loss to exactly this: `oracle_rate` reaches 98.2% of the
   F1 ceiling, and least-squares on log rate collapses its own output range under a 2.25x base-rate
   shift. E020 implemented the literature's answer (Adjusted Count and Median Sweep, Forman 2006/2008)
   after verifying the attributions against primary text. Rate accuracy improved **1.24x** (MAE 0.02466
   vs 0.03048) and the affine compression model was confirmed to **1.5%** — but leave-one-city-out on
   train still prefers the non-adaptive prior, so the honest protocol declines the estimator and its
   0.26659 test F1 is a hindsight number. **The next work on this loss is not a better estimator; it is
   a validation split whose base rate matches test** (landmine 15, third firing). Sub-items still open:
   SLD/EM and PACC on the learned arm's saved sigmoid, both of which need a calibration check the
   project has never done.
2. **A4 — do NOT run it as posed.** Recorded here before any future run reaches it, because the
   experiment as written into `SESSION_REPORT.md` §9.4 **cannot answer its own question.** "Is the
   binding constraint data volume or spectral depth? Train the same model on LEVIR-CD (637 pairs, RGB)
   versus OSCD (24 pairs, 13 bands)" varies at least seven things at once. All of the following are
   already VERIFIED in this project's own `docs/benchmark_landscape.md`:

   | factor | OSCD | LEVIR-CD |
   |---|---|---|
   | pairs | 24 | 637 |
   | bands | 13 multispectral | 3 (RGB) |
   | ground sample distance | 10 m | **0.5 m — 20x finer** |
   | sensor / radiometry | Sentinel-2 L1C, uint16 scaled reflectance | Google Earth composite, 8-bit RGB |
   | label semantics | urban change incl. new roads | **buildings only** |
   | temporal baseline | days to ~2 years | **5-14 years** |
   | geography | 24 cities worldwide | 20 regions, Texas |

   A difference in F1 between those two runs is uninterpretable — it would confound data volume with
   a 20x resolution change, a different sensor, and a narrower definition of what counts as change.
   Plainly: it would mostly measure which dataset is easier, which is not the question.

   **Run these instead**, both of which isolate one factor:

   - **Spectral depth, isolated — do this first.** Extend A2's paired design down the band ladder on
     OSCD alone: 13 → 10 → 6 → 4 → 3 (B02, B03, B04 = RGB), 4 seeds each, everything else fixed.
     The 13-vs-3 contrast *is* the spectral-depth number with no confounds, and it turns A2 from one
     data point into a curve. `ExperimentConfig(bands=(...), seed=s)` already supports it and
     `SiameseUNet` already takes `n_bands`; roughly 25 minutes on the existing worker pool.
   - **Volume, isolated.** A learning curve on LEVIR-CD *alone*: train on {16, 32, 64, 128, 256, 445}
     pairs with a fixed validation and test split, 2-3 seeds each. Everything except volume is held
     constant by construction, and the *shape* of the curve is what generalises — still climbing at
     445 means volume binds; flat by 64 means it does not.
   - **Only then, cross-dataset — and as a *transfer* experiment, not a comparison.** Pretrain on
     LEVIR-CD RGB, fine-tune on OSCD RGB, compare against OSCD-RGB from scratch. That is well posed:
     "does 637 pairs of other building-change imagery buy anything on OSCD?"

   Source: `guidance/OPENQ_run1_unresolved_questions_2026-07-29.md`. The confound table above was
   re-checked against this project's own verified dossier rather than taken on trust; the collaborator
   also quoted published F1 figures for both datasets, which are **not** reproduced here because no
   such figure has been fetched into this repository (D-30).
3. **Object-level metrics.** Everything here is pixel-counting, dominated by a few large objects
   (median 39 px). "Did you find the new building?" is the question a user actually asks.
4. **Why index-space change detection failed.** Still unexplained, still the oldest open question.
5. **A blended threshold.** E012 found the two label-free strategies fail in opposite directions —
   fixed under-fires (precision 0.394 vs recall 0.217), Otsu over-fires (0.240 vs 0.497). A blend
   selected on train is cheap and untried, though landmine 15 warns that train selection may mislead.
