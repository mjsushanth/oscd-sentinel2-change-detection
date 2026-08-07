> Reviewer artifact. Written by the research-director agent. Not part of the project's
> own documentation. The producing agent must not edit this file; replies belong in
> `docs/REVIEW_RESPONSES.md`, citing finding IDs.

# Review queue — RemSense GeoInt Research

**Depth:** COMPREHENSIVE (whole project arc)
**Date:** 2026-07-29 (UTC)
**Reviewer:** research-director
**Append-only.** Checkboxes are a convenience for the human reader. Do not tick them; record
disposition in `docs/REVIEW_RESPONSES.md` against each ID.

**Artifacts read.** All of `docs/` (14 files); `src/remsense/*.py` (metrics.py and changedet.py in
full, experiment.py in the regions that decide selection and thresholding, tiling/indices/io_stac by
grep); `README.md`; `PROGRESS_LEDGER.md` and `SESSION_REPORT.md` (read **last**, after forming an
independent judgement, to keep the review from collapsing into agreement with the self-assessment);
`AUTONOMOUS_RUN_PROMPT.md`; all 14 `artifacts/*_record.json` in full; `scripts/*.py` by targeted
grep on selection and threshold logic. Notebooks read as pre-extracted markdown (all narrative
cells, code cells as stubs), plus four code cells from `05_first_learned_experiment.ipynb`
extracted individually to check the training configuration against
`src/remsense/experiment.py`. **Not read:** raw `.ipynb` payloads, `tests/*.py` bodies (headings and
counts only), `Knowledge_Docs/*.xlsx`, `data/`. **Not run:** nothing was executed. This is not run
verification.

Every empirical statement below is labelled VERIFIED (read in a named artifact at a named location)
or UNVERIFIED (my inference). Arithmetic I performed on published record values is labelled
DERIVED and the inputs are named so it can be rechecked.

---

## Overall assessment

**Verdict: the methodology is unusually sound and the epistemic discipline is real, not
performed — and the project's single most-quoted number is nevertheless wrong in a way the project's
own artifacts already contain the correction for.**

Take the strength first, because it is load-bearing and it is what makes the criticism worth making.
The train/test hygiene here is better than most published change-detection work I have read. Splits
are at whole-pair level with an explicit measured justification (autocorrelation lift 24x–270x,
`artifacts/03_eda_record.json`); the normaliser is fitted on fit tiles only (D-28); the offset
correction is validated as label-free against its own oracle before being used (blind vs oracle
agree to 23 DN, r = 0.99982); oracle numbers are computed and labelled as ceilings rather than
quietly reported as results; accuracy is not merely avoided but named
`accuracy_diagnostic_only` so it cannot be misused. Two methodological errors that would have
inflated the headline — epoch selection on F1-at-0.5 under `pos_weight=40`, and tile-stack metrics
against whole-image baselines — were found and fixed *by the author*, and both are written up as
landmines. The falsified index-space prediction (E005) is reported rather than buried, and the
`READ_ACROSS.md` register is a genuinely good instrument: five late findings pushed back through
earlier work, three returning negative or null. I have reviewed work with far better numbers and
far worse epistemics.

Now the problem, and it is one problem with several faces.

The project's headline is the **10 surface-band, 4-seed Siamese U-Net at F1 0.432, "1.82x the
classical floor"** (VERIFIED: `README.md:30`, `SESSION_REPORT.md:51`, `SESSION_REPORT.md:340`,
`docs/EXPERIMENT_LOG.md:628`). Every qualification attached to that headline was computed on a
**different model** — notebook 05's single-seed 13-band run. The AUC decomposition (1.048x), the
"a perfectly thresholded classical detector recovers 88% of the learned F1" figure, and the
"precision essentially unchanged (0.95x), gain is entirely recall" characterisation all describe
`artifacts/05_learned_record.json` / `10_learned_auc_record.json`, not the headline arm. Recomputed
on the headline arm from numbers **already in the repository**, all three move materially and one
reverses direction (RD-20260729-01). The correcting data sits in
`artifacts/11_r3_offset_record.json`, whose arm A *is* the headline configuration and which records
per-city test AUC — a field R5 said did not exist. So the register that exists precisely to catch
this ("a finding is not finished when it is measured; it is finished when everything it contradicts
has been found and corrected", `docs/READ_ACROSS.md:9`) closed R5 as resolved while holding the
number that revises it.

The second face is worse, because the project wrote the rule it broke. `docs/LANDMINES.md:326`
states: "Choosing Otsu *because* it wins on test is choosing with the test split, which is the thing
the protocol forbids." That rule is applied with real rigour to A3's threshold strategies — E012
reports the hindsight number as contrast and claims only the honest 0%. It is not applied to A2's
band subset, which was chosen because it won on test F1 (4/4 seeds) and then promoted to the bolded
headline in three documents. On the project's own held-out selection metric — validation average
precision — the **13-band** arm is better in 3 of 4 seeds (DERIVED from
`artifacts/07_ablation_record.json`). There is no held-out evidence favouring the reported
configuration; all of it is test-split evidence. The honest headline is the pre-specified 13-band
arm at 1.60x, with A2 reported as an ablation.

Neither of these is a fatal flaw in the research. They are a propagation failure: the arc grew a
follow-up layer (E008–E013, R1–R5) faster than the summary documents could absorb it, and the
summaries now describe an earlier state of knowledge with later numbers pasted in. The fix is
cheap — one 13-minute training run plus a rewrite of three tables — and after it the project's
central claim will be *better* supported than it currently is, because the 10-band arm's AUC
advantage is real and consistent (9/10 pairs, sign test p = 0.021, DERIVED) where R5 concluded it
was 4.8% and mostly noise.

The most under-valued thing in the project is not any of that. It is
`artifacts/09_seasonal_record.json`, filed as a closed confound check. R4 set out to test whether
seasonal gap confounds the |offset| → AUC relationship, found it does not, and closed. But the same
record shows seasonal misalignment predicts AUC at r = -0.374 (p = 0.072) while being essentially
uncorrelated with |offset| (r = +0.132) — a **second nuisance axis of comparable strength,
orthogonal to the flagship diagnostic, that nothing in the pipeline corrects for.** It is recorded
as "secondary, UNVERIFIED" and dropped (RD-20260729-07). A two-predictor pre-flight check is free
and would strictly dominate the one the project is proud of.

One thing I want to say plainly rather than bury in a finding: the negative results here are the
best part of this record. Index-space detection falsified (E005), offset correction null for the
learned model (E013), adaptive thresholding recovering 0% under honest protocol (E012), the
train/test strategy rank reversal (landmine 15). Four falsified or null outcomes, all pre-registered
where it mattered, all reported. That is what makes the rest of the record credible enough to be
worth auditing this closely.

---

## Findings

Priority: **P0** invalidates or materially changes a conclusion currently written down as true ·
**P1** materially weakens a claim · **P2** worth doing, not blocking · **P3** polish.

### P0

- [ ] `RD-20260729-01` **P0** **Every qualification on the 1.82x headline was computed on a
  different model; three of them change materially when recomputed on the headline arm.**

  **Where.** `README.md:46-51` (the AUC/88% bullet), `SESSION_REPORT.md:63-65` (the
  precision/recall caveat), `docs/EXPERIMENT_LOG.md:765-791` (E011), `docs/READ_ACROSS.md:215-225`
  and `:282` (R5). All describe `artifacts/05_learned_record.json` (13 bands, seed 0, single run).
  The headline is `artifacts/07_ablation_record.json` → `A2_band_subset.f1_10band_mean = 0.43159`
  (10 bands, 4 seeds).

  **What is wrong.** Recomputing each on the headline arm, using
  `artifacts/11_r3_offset_record.json` (arm A = 10 surface bands, uncorrected, 4 seeds — the
  headline configuration, and it records `test_auc` and `test_per_city_auc`):

  | quantity | as published (nb05 13-band seed 0) | headline arm (10-band, 4 seeds) | source |
  |---|---|---|---|
  | mean test AUC | 0.84746 | **0.90846** | VERIFIED, `10_learned_auc_record.json` / `11_r3_offset_record.json:/auc/arm_a_mean` |
  | AUC ratio vs classical 0.80863 | 1.048x | **1.123x** | DERIVED |
  | per-city AUC pairs improved | 7 of 10 (sign test p = 0.34) | **9 of 10 (p = 0.021)** | DERIVED from `10_learned_auc_record.json:/per_city/*/auc` and `09_seasonal_record.json:/per_pair/*/auc` |
  | classical oracle F1 as % of learned F1 | 88% (0.3136 / 0.3576) | **72.7%** (0.3136 / 0.43159) | DERIVED, ceiling from `04_baselines_record.json:/threshold_transfer/absdiff_corrected/oracle_bestf1` |
  | precision ratio vs classical 0.3939 | 0.95x ("essentially unchanged") | **1.16x** (mean 0.45624) | DERIVED from `07_ablation_record.json` 10-band precision means |
  | recall ratio | 2.15x | 2.36x (mean 0.51234) | DERIVED |

  **Why it matters.** The published conclusion — "**Nearly all of the measured advantage is
  threshold placement, not ranking ability**" (`docs/EXPERIMENT_LOG.md:771-773`, repeated as the
  R5 disposition and as a README caveat) — is not supported for the configuration it is attached
  to. For the headline arm the ranking advantage is +0.0998 mean AUC, improves 9 of 10 pairs, and
  survives removal of the largest contributor (+0.0777 excluding `saclay_w`, DERIVED). Thresholding
  still contributes — 1.82x on F1 against 1.12x on AUC — but "nearly all" is wrong, and the
  correction moves the project's conclusion in the direction of its own claim being *stronger* than
  stated. Simultaneously, "precision essentially unchanged" is false for the headline arm
  (+16%), which removes the basis for "not a more discriminating detector"
  (`SESSION_REPORT.md:65`).

  **What resolves it.** No new compute. Recompute the five quantities above from
  `11_r3_offset_record.json` arm A and `07_ablation_record.json`, and rewrite the README bullet,
  E011, R5's disposition, and `SESSION_REPORT.md` §2 caveats 1–2 to state which arm each number
  describes. Note in R5 that the caveat was already present in
  `10_learned_auc_record.json:/caveat` and in `EXPERIMENT_LOG.md:798` — it just did not propagate
  into the summary tables, which is itself the read-across lesson worth recording.

- [ ] `RD-20260729-02` **P0** **The headline configuration was selected using the test split,
  against the project's own explicitly stated rule.**

  **Where.** `README.md:30`, `SESSION_REPORT.md:51` and `:340`, `docs/EXPERIMENT_LOG.md:622-628`
  ("Revised headline"). The rule: `docs/LANDMINES.md:303-333`, §15, and
  `artifacts/12_a3_adaptive_record.json:/protocol_consistent/note` — "This project's rule is that
  nothing may be chosen using the test split, and that applies to choosing a **strategy** as well
  as tuning one."

  **What is wrong.** A2 compared two band sets and the 10-band arm won on **test F1** 4/4 seeds
  (`07_ablation_record.json:/A2_band_subset`). That arm was then promoted to *the* reported result.
  On the project's held-out metric the comparison goes the other way: mean
  `best_val_average_precision` is **0.3802 for 13 bands vs 0.3678 for 10 bands**, with 13 bands
  ahead in seeds 0, 1 and 2 (DERIVED from `07_ablation_record.json:/runs/*/best_val_average_precision`
  — 13-band 0.40641/0.36659/0.40561/0.34234 vs 10-band 0.36636/0.34899/0.40136/0.35443). So the
  validation signal used to select every epoch in every run contradicts the configuration choice,
  and the only evidence favouring the reported configuration comes from the test split.

  **Why it matters.** It inflates the project's most-quoted number from 1.60x to 1.82x, and it
  does so through exactly the mechanism the project documented as landmine 15 and correctly refused
  in E012. The double standard is more damaging than the 0.22x, because the landmines file is
  presented as the project's methodological conscience.

  **The counter-argument, which is real and should be stated alongside.** A2 was
  *pre-registered*: prediction 10 in the scorecard ("dropping the near-empty atmospheric bands
  will be neutral-or-better", from nb01 signal measurements before any model existed,
  `SESSION_REPORT.md:118`). A confirmed pre-registered prediction is not post-hoc test mining.
  But the prediction was one-sided ("neutral-or-better") and the *magnitude* that moves the
  headline was measured on test, with no held-out signal agreeing.

  **What resolves it.** Either (a) restore the 13-band 4-seed arm as the headline (1.60x,
  range 1.43–1.71x) and report A2 as an ablation finding with its own table — my recommendation, and
  cheapest; or (b) select the band set without the test split, e.g. leave-one-city-out over the 14
  train pairs, or a second validation draw; or (c) keep 1.82x but label it explicitly as "best
  configuration found, selected with test-split knowledge" and quote 1.60x as the headline. Do not
  resolve it by adding a footnote to the existing bolded row.

### P1

- [ ] `RD-20260729-03` **P1** **The project's most consequential decomposition uses ROC-AUC where
  its own doctrine and the literature require average precision.**

  **Where.** `src/remsense/experiment.py:412` (`roc_auc_score` on stitched test probabilities),
  `scripts/run_r5_auc.py` → `10_learned_auc_record.json:/per_city/*/auc`, E011. The doctrine:
  notebook 05 Step 6 states AP "is preferred to AUC because it ignores true negatives, exactly as
  IoU does" — and the project bans accuracy for precisely that reason
  (`src/remsense/metrics.py:22-31`).

  **What is wrong.** At OSCD's 3.22% prevalence, ROC-AUC is dominated by the model's ability to
  rank the negative majority and is known to be optimistic and low-resolution under skew (Davis &
  Goadrich 2006; Saito & Rehmsmeier 2015 — see Literature). The project uses AP for epoch
  selection and then measures score quality — the number that carries R5's whole conclusion — with
  ROC-AUC. AP is never computed on test for any arm.

  **Why it matters.** RD-20260729-01's correction (AUC 1.048 → 1.123) is itself expressed in the
  weaker metric. The AP ratio could be larger or smaller and would be the defensible number.
  `04_baselines_record.json` has classical test AUC but no classical AP, so neither arm has the
  right metric.

  **What resolves it.** Add `average_precision_score` alongside `roc_auc_score` at
  `experiment.py:412` and compute per-pair AP for the classical scorers in the same pass as
  `run_readacross.py`. Then restate the decomposition in AP. Do this *before* the run in
  RD-20260729-17 so one run yields both.

- [ ] `RD-20260729-04` **P1** **The threshold grid is censored at 0.95 and one A2 arm selected
  exactly the boundary.**

  **Where.** `src/remsense/experiment.py:109-111` and `scripts/run_ablations.py:280` —
  `np.linspace(0.05, 0.95, 37)`. `07_ablation_record.json` chosen thresholds: 13-band
  **0.95**, 0.75, 0.775, **0.925**; 10-band 0.85, 0.8, 0.875, 0.8 (VERIFIED).

  **What is wrong.** `13band_seed0` selected the grid maximum, so its optimum may lie above the
  search range and its reported F1 is a censored value, not an optimum. Its operating point is
  consistent with that: precision 0.61241 against recall 0.31946, the most precision-skewed of the
  eight runs (VERIFIED). `13band_seed3` at 0.925 is one step from the boundary. No 10-band run is
  near it.

  **Why it matters.** The censoring is systematically on one side of A2's paired comparison, which
  is the comparison that sets the headline. It offers a mechanical alternative to E009's 88x
  standardisation story that E009 does not consider. It does not necessarily *overturn* A2 — the
  AUC evidence in RD-20260729-01 suggests a real ranking difference — but it means A2's F1 arm
  cannot adjudicate on its own.

  **What resolves it.** Extend the grid to 0.99 (or search in logit space), and assert that the
  selected threshold is interior. Better: parameterise the learned arm's threshold as a
  **percentile of its own score** rather than an absolute probability, so both arms use the same
  threshold family and R5's decomposition becomes clean by construction rather than by argument.

- [ ] `RD-20260729-05` **P1** **The notebook 05 checkpoint is an unrepresentative draw on ranking
  as well as on F1, and four downstream results inherit it.**

  **Where.** `artifacts/05_siamese_unet_best.pt` is the only saved weight file, so R5 (E011), A3's
  `comparison_to_learned`, README's 88%, and R3's abandoned cross-check all resolve to it.

  **What is wrong.** Its mean test AUC advantage over `absdiff_corrected` is +0.0389, and
  **`saclay_w` alone supplies ~80% of it**: per-city delta +0.2991 out of a total delta sum of
  0.3884, and excluding that one pair the mean advantage falls to **+0.0079 (ratio 1.009x)**
  (DERIVED from `10_learned_auc_record.json` and `09_seasonal_record.json`). Only 7 of 10 pairs
  improve (sign test p = 0.34). E008 already established this run was a pessimistic F1 draw
  (0.3576 vs 4-seed mean 0.3785); it is also a pessimistic *ranking* draw, and R5 generalised from
  it to "nearly all the advantage is thresholding."

  **Why it matters.** The single-seed AUC number is the load-bearing input to the project's most
  consequential stated finding, and it is one draw from a distribution the project has already
  measured as wide.

  **What resolves it.** Retire nb05's single-run numbers as *results* (keep the checkpoint and the
  narrative — it is the pedagogical spine). Recompute the decomposition on the 4-seed arms.
  Save checkpoints in `run_ablations.py`/`experiment.py` so post-hoc re-scoring is possible for
  every seed; E011's disposition notes the A2 weights were not kept, which is why this cannot
  currently be fixed retroactively.

- [ ] `RD-20260729-06` **P1** **`valencia` is a calibration collapse, not a hard pair, and it is
  reported inside a mean as though it were one.**

  **Where.** `05_learned_record.json:/evaluation/per_pair/valencia`: `n_predicted_positive`
  **125,520** against `n_actual_positive` **969**; FP 124,896; `false_positive_rate` **0.5755**;
  precision 0.0050; F1 0.0099 (VERIFIED). Learned AUC 0.5688 vs classical 0.7513 (VERIFIED,
  `10_learned_auc_record.json`, `09_seasonal_record.json`).

  **What is wrong.** The model flags 57.6% of the scene. That is a different failure mode from "a
  pair with weak signal" — it is the threshold landing on the wrong side of the score distribution
  entirely. It is also the **only** test pair where the learned model's ranking is worse than the
  classical baseline's, by 0.18 AUC. Nothing in the notebooks, records, or docs distinguishes it;
  it appears as one low bar in the per-pair chart. DERIVED: excluding valencia lifts nb05's mean F1
  from 0.3576 to 0.3963 — a 0.039 effect, comparable to the entire A2 gain (0.053) and to the seed
  range (0.066).

  **Why it matters.** A single pair moving the headline by as much as the project's headline
  ablation deserves a named diagnosis, and the diagnosis is available: this is the failure mode
  that a per-scene calibrated threshold (the A3 problem) exists to prevent. It is the best single
  motivating example for the project's own top open item, and it is currently invisible.

  **What resolves it.** Report `valencia` as a named failure case with the FPR and the
  predicted/actual positive counts. Report **pooled** metrics alongside mean-per-pair
  (`remsense.metrics.pool` exists and is documented at `metrics.py:283-295` but the comparison is
  never made) — valencia's 124,896 false positives are invisible in a per-pair mean and would
  dominate a pooled score. State which quantity each table reports.

- [ ] `RD-20260729-07` **P1** **R4 found a second nuisance axis of comparable strength, orthogonal
  to the flagship diagnostic, and filed it as a footnote.**

  **Where.** `09_seasonal_record.json:/correlations`: `auc_vs_seasonal_days` r = **-0.3742**
  (p = 0.0716) against `auc_vs_abs_offset` r = **-0.4424** (p = 0.0304), with
  `abs_offset_vs_seasonal_days` r = **+0.1322** (p = 0.5379), all n = 24 (VERIFIED). Filed as
  "secondary findings ... UNVERIFIED" at `docs/READ_ACROSS.md:183-186`.

  **What is wrong.** Nothing is wrong — the measurement is right and honestly caveated. The
  judgement is wrong. R4 was framed as a confound test, the confound was rejected, and the register
  closed. But a predictor nearly as strong as |offset| that is *uncorrelated with it* is not a
  confound; it is a second axis, and orthogonality means the two together should predict
  substantially better than either alone. Nothing in the pipeline corrects for or even flags
  seasonal misalignment; the offset correction cannot remove it (it is a per-band median shift,
  and phenological change is spatially structured and land-cover dependent — the exact limitation
  nb03 Step 6 flags as "a pair could have zero global offset and severe local ones").

  **Why it matters.** The project's proudest label-free result is the |offset| pre-flight check.
  A two-variable pre-flight check using `|offset|` and folded day-of-year — both free, both from
  `dates.txt` and image medians — would strictly dominate it, and the data to fit it is already in
  `09_seasonal_record.json:/per_pair`. This is the cheapest available improvement to the project's
  central contribution.

  **What resolves it.** Fit AUC ~ |offset| + seasonal_days on the 14 train pairs, report on the 10
  test pairs, and compare against |offset| alone. Zero new compute; the per-pair table is complete.
  Report R² or rank correlation on the held-out pairs, and be explicit that n = 14 fitting points
  supports two predictors and no more.

- [ ] `RD-20260729-08` **P1** **The learned arm has no oracle ceiling, so "classical at oracle
  recovers 88% of learned" is not a matched comparison.**

  **Where.** `04_baselines_record.json:/threshold_transfer/*/oracle_bestf1` exists for all six
  classical scorers. No equivalent exists for any learned run — `05_learned_record.json` and
  `07_ablation_record.json` report only the val-tuned threshold (VERIFIED). The comparison is made
  at `docs/EXPERIMENT_LOG.md:787-791` and `README.md:48-49`.

  **What is wrong.** It compares classical-at-oracle against learned-at-honest. That is a
  legitimate sentence but it is not the decomposition it is being used for: it cannot tell you
  whether the learned model's *score* supports a higher ceiling, only that the classical score
  supports 0.3136. The matched quantities are oracle-vs-oracle and honest-vs-honest.

  **What resolves it.** Sweep thresholds on the already-stitched learned probabilities to get
  per-pair `oracle_bestf1` for the learned arm. `run_r5_auc.py` already loads the checkpoint,
  stitches, and re-scores in 1.7 s (`10_learned_auc_record.json:/seconds`); this is a few lines and
  seconds of compute. Then report the 2x2: {classical, learned} x {honest, oracle}. That table is
  the honest form of R5's claim and it does not currently exist.

- [ ] `RD-20260729-09` **P1** **"MPS is not deterministic" should be retired as an explanation —
  your own artifacts show bit-level reproduction across two independent implementations.**

  **Where.** The claim: `docs/LANDMINES.md:225` (cause 2), `SESSION_REPORT.md:309`,
  `docs/EXPERIMENT_LOG.md:572`, and a code comment in notebook 05 cell 2. The contradicting
  evidence: `07_ablation_record.json` 10-band test F1 = 0.40844 / 0.44714 / 0.45542 / 0.41537 for
  seeds 0–3; `11_r3_offset_record.json:/f1/arm_a_uncorrected` = 0.40844 / 0.44714 / 0.45542 /
  0.41537 (VERIFIED — identical to five decimal places on all four seeds). These came from
  **different code paths**: `run_ablations.py` implements its own inline training loop (own
  `run_one` at line 209, own threshold sweep at line 280) and does not import
  `remsense.experiment`, whereas `run_r3_offset.py:58-88` uses `ChangeDetectionExperiment`
  (VERIFIED by import inspection).

  **Why it matters three ways.** (1) Cause 1 (RNG stream consumed by the symmetry probe) is
  sufficient and is the real explanation for 0.3576 vs 0.3901; cause 2 is an unfalsifiable hedge
  that weakens a landmine which is otherwise correct and useful. (2) It means
  `11_r3_offset_record.json:/methodology/both_arms_same_script` — "seeds are not portable across
  scripts here, so pairing against numbers from another program is unsound" — is contradicted by
  that same record's own arm A, and the ~12 minutes spent recomputing arm A was unnecessary.
  Future paired experiments **can** pair against stored arms, which roughly halves the cost of the
  next several. (3) It is a stronger reproducibility claim than the project currently makes: two
  independently written implementations of the same pipeline agree exactly. That is worth stating
  as a result.

  **What resolves it.** Amend landmine 10 to keep cause 1 and replace cause 2 with the measured
  cross-implementation agreement. State the caveat properly: determinism was observed on this
  machine, this torch build, this workload — not proven in general.

- [ ] `RD-20260729-10` **P1** **The two top-level summaries disagree on whether the headline is
  qualified.**

  **Where.** `README.md:46-53` carries the R5 qualification and the A3 null.
  `SESSION_REPORT.md:56-69` lists three caveats and carries **neither** — its §3 finding 4 states
  that score and threshold quality are separable but never applies it to the learned-vs-classical
  comparison, and §10's "Net effect on the project's conclusions" (`:340`) states the 1.82x
  unqualified. `SESSION_REPORT.md:11` presents itself as the end-of-run summary.

  **Why it matters.** A reader routed to `SESSION_REPORT.md` — which the README lists as "the
  end-of-run summary: what works, what does not, what is next" — gets the pre-R5 conclusion. The
  project's whole documentation strategy is deliberate redundancy across shapes
  (`README.md:92-94`); redundancy only catches errors if the copies are reconciled.

  **What resolves it.** Reconcile `SESSION_REPORT.md` §2, §3 and §10 with R5/E011 and with
  RD-20260729-01's corrected numbers. Consider adding a "last reconciled against" line to each
  summary document naming the highest experiment ID it reflects — cheap, and it makes staleness
  visible instead of silent.

### P2

- [ ] `RD-20260729-11` **P2** **A3's rate-model feature was discovered on a test-inclusive
  correlation, then fitted on train.**

  **Where.** `docs/READ_ACROSS.md:185-186`: "**elapsed time predicts the change rate** (Spearman
  rho = +0.465, p = 0.022) from `dates.txt` alone — a label-free feature **carried into A3**." That
  correlation is `09_seasonal_record.json:/correlations/changed_pct_vs_elapsed_days`, **n = 24**,
  which includes the 10 test pairs (VERIFIED). A3 then selects features by LOO-CV on the 14 train
  pairs and picks `log_elapsed_days` (`12_a3_adaptive_record.json:/methodology/rate_model`).

  **What is wrong.** The *fitting* is clean; the *hypothesis space* was narrowed using test data.
  Nothing is inflated today because A3's honest result is null (`fraction_of_transfer_loss_recovered
  = -2e-05`), which is why this is P2 and not P0. But the project's top open item is a better
  change-rate predictor, and if that predictor uses `log_elapsed_days` its success will be partly
  attributable to test-informed feature discovery — undetectably, once it works.

  **What resolves it.** Recompute `changed_pct_vs_elapsed_days` on the 14 train pairs only and
  report that as the motivating figure. If it survives at n = 14, the feature is clean. Record the
  distinction either way, because this is a leak that only bites on a future success.

- [ ] `RD-20260729-12` **P2** **r = -0.797 is quoted in contexts where the corrected-variant
  -0.592 / -0.605 is the relevant number.**

  **Where.** `docs/READ_ACROSS.md:112` uses "|offset| alone predicts detector quality at
  r = -0.797" to motivate applying the correction to the learned model, which consumes all bands
  after standardisation. -0.797 is for the **naive single-band NIR** score
  (`03_eda_record.json`); the offset-corrected variants measure -0.605 (nb03) and -0.592 (nb04),
  and on all 24 pairs -0.4424 (`09_seasonal_record.json`) (VERIFIED). The scorecard entry at
  `SESSION_REPORT.md:113` gets this right; the R3 prose does not.

  **Why it matters.** Correcting the offset reduces the offset→AUC dependence *by construction*, so
  the strongest correlation in the project belongs to the scorer nobody uses. Quoting it as the
  general strength of the diagnostic overstates the pre-flight check on the pipeline actually
  deployed.

  **What resolves it.** Standardise on the corrected-variant figure with the scorer named, and
  quote -0.797 only with "naive single-band" attached. One pass over
  `READ_ACROSS.md`, `TechNotes_NuisanceVsSignal.md` and the nb03 summary.

- [ ] `RD-20260729-13` **P2** **The headline row omits the seed spread the row above it provides.**

  **Where.** `README.md:29-30` and `SESSION_REPORT.md:50-51`: the 13-band row carries
  "±0.025 ... (range 1.43–1.71x)"; the bolded 10-band row carries a bare 0.432 / 1.82x.
  DERIVED from `07_ablation_record.json` 10-band F1 values: std **0.0201**, range 0.408–0.455,
  ratio range **1.72–1.92x**.

  **Why it matters.** D-17 makes "per-pair spread reported, never just a mean" a FORCED decision,
  and the project's own text argues a point estimate at this noise level "was never meaningful"
  (`SESSION_REPORT.md:300`). The one row where the convention lapses is the bolded one.

- [ ] `RD-20260729-14` **P2** **The project's top open item has a name, a literature, and a method
  that works from the model's own outputs.**

  **Where.** `SESSION_REPORT.md:351-366` and `docs/READ_ACROSS.md:286-289` define the item:
  "calibrated label-free change-rate prediction", after least-squares-on-log-rate collapsed its
  output range under a 2.25x base-rate shift (`12_a3_adaptive_record.json:/rate_prediction_on_test`
  — predictions span 0.84%–2.56% against truth 0.44%–9.92%, VERIFIED).

  **What this is.** Estimating an unlabelled sample's class prevalence is **quantification** /
  prior-shift correction, a named subfield with 25 years of methods. The canonical algorithm
  (Saerens–Latinne–Decaestecker EM) estimates the new prior *and* corrects posteriors jointly,
  iteratively, from the classifier's own output distribution — it needs no scene-metadata features
  at all, which is exactly why it does not suffer the range collapse that regression-on-covariates
  does. See Literature. This is offered as a gift, not a reproach: the project independently
  identified the right problem, established that solving it would reach 98.2% of the F1 ceiling
  (`12_a3_adaptive_record.json:/test_results/oracle_rate/pct_of_ceiling`), and built the honest
  harness to evaluate it. That is the hard part. The estimator is a solved problem.

  **What resolves it.** Read the two references. Implement SLD/EM on the learned arm's stitched
  probabilities per test scene, and adjusted-classify-and-count on the classical score. Compare
  against `oracle_rate` (0.3079) and `predicted_rate` (0.2138) under the existing honest protocol.
  Keep landmine 15's shifted-validation discipline.

- [ ] `RD-20260729-15` **P2** **D-30's no-published-figure policy leaves a belief permanently
  UNVERIFIED that one fetch would settle.**

  **Where.** D-30 (`docs/DECISIONS.md:210`); the consequence appears at least five times as
  "published deep-learning results on OSCD are *believed* substantially better ... UNVERIFIED"
  (`README.md:41`, `SESSION_REPORT.md:66-69`, `05_learned_record.json:/NOT_comparable_to_published`,
  nb04 and nb05 open questions).

  **What is wrong.** D-30 as written forbids quoting a figure that was never fetched — which is
  correct and is good practice. But it has hardened into never fetching one, so the project
  repeatedly asserts a comparative belief it declines to check. Under the project's own convention
  a fetched figure becomes VERIFIED, so fetching is *permitted* by D-30, not blocked by it.

  **Why it matters.** A reader cannot tell whether F1 0.43 on OSCD is close to or far from what the
  dataset's own authors achieved, which is the first question any external reader will ask. The
  answer also bears on the A4/LEVIR-CD decision: if published multi-city results sit far above
  0.43, data volume is implicated; if close, the ceiling is more likely the labels.

  **What resolves it.** Fetch the ICIP 2018 FC-Siam paper and record its OSCD table verbatim with
  the citation, alongside an explicit non-comparability statement (their training budget, their
  band handling, their metric definition — pooled vs mean-per-pair matters enormously here, see
  RD-20260729-06). See Literature for the exact reference and the caveat that I could not extract
  the table myself.

### P3

- [ ] `RD-20260729-16` **P3** **The pipeline that produced the headline numbers is a duplicate of
  the one the project now maintains.**

  **Where.** `scripts/run_ablations.py:209-320` implements training, threshold selection and
  stitching inline; `src/remsense/experiment.py` implements the same pipeline and its docstring
  says "Defaults reproduce notebook 05 and E008 exactly" (`experiment.py:90`). The headline
  (`07_ablation_record.json`) came from the duplicate.

  **Why it matters.** Low risk today — RD-20260729-09 shows the two agree exactly, which is the
  best possible outcome. But the project's stated rule is "if logic would be pasted into a second
  notebook, it belongs in `src/remsense/`" (`README.md:131-132`), and the headline-producing copy
  is the one outside the module. Any future fix to `experiment.py` (e.g. the threshold grid in
  RD-20260729-04, or test AP in RD-20260729-03) silently will not reach it.

  **What resolves it.** Either port `run_ablations.py` onto `ChangeDetectionExperiment` and re-run
  to confirm reproduction (~25 min, and the confirmation is itself worth having), or mark the
  script frozen-for-provenance with a header saying so and pointing to `experiment.py` as the
  maintained path.

---

## Sharp questions

Ordered by how much each would reorganise the project, not by cost. CHEAP = answerable from
existing artifacts; MEDIUM = one experiment; EXPENSIVE = a new direction.

1. **If validation average precision disagrees with test F1 about which configuration is better —
   and it does, 3/4 seeds one way and 4/4 the other — which of the two do you believe, and what
   does the answer say about every epoch you selected with it?** (CHEAP to state, MEDIUM to
   resolve.) This is the question I would open a committee meeting with. Both branches are
   uncomfortable. If val AP is trustworthy, A2 is not established and the headline is 1.60x. If val
   AP is not trustworthy, then epoch selection — the mechanism that picked epoch 3 of 24 in nb05
   and epoch 12 in the ablation — is selecting on noise, and the "best epoch" in all twelve runs is
   arbitrary. You cannot keep both A2 and the selection procedure without an argument for why the
   metric works within a configuration and inverts between them. My guess (UNVERIFIED) is that 3
   validation cities is simply too small a sample to resolve either, which would make the answer
   "neither, and that is the finding."

2. **What is the smallest number of test pairs that could change the sign of any claim in the
   README?** (CHEAP.) You have the per-city tables for every arm. `saclay_w` alone accounts for
   ~80% of nb05's AUC advantage; `valencia` alone accounts for 0.039 of its mean F1. A
   leave-one-pair-out sweep over the 10 test cities, reporting how each headline ratio moves, would
   take minutes and would replace "n=10, spread is large, no significance test claimed" — which is
   honest but inert — with a specific, quantified fragility statement. Right now the caveat tells
   the reader to be uncertain without telling them how uncertain.

3. **Is the learned model's advantage concentrated exactly where nuisance breaks the classical
   detector?** (CHEAP.) The pieces are all present and I think they assemble into a better claim
   than the one you are making. `saclay_w`: classical AUC 0.5778 (|offset| 471 DN, seasonal gap 166
   days — near the worst on both axes), learned 0.8952. `norcia`: classical 0.6926, 10-band learned
   0.8893. The two largest AUC gains are the two pairs where the classical scorer is worst, and
   E013 independently found the learned encoder already internalises the offset correction (50x less
   benefit than classical). That is a mechanism: *the encoder buys nuisance robustness where nuisance
   dominates, and little elsewhere.* Testable by regressing per-pair AUC gain on |offset| and
   seasonal gap across all 10 test pairs. If it holds it is a sharper, better-supported and more
   transferable claim than "1.82x".

4. **Why is the index-space failure still framed as being about indices?** (CHEAP to reframe,
   MEDIUM to test.) You have had three candidate explanations for the longest-standing open
   question since E005, and E009 has since measured that per-band standardisation amplifies a
   near-noise channel 88x. Explanation 1 (normalised differences amplify noise where both bands are
   small) is the *same failure mode* — small denominators amplifying noise — arrived at from a
   different direction. The `cva_indices` scorer computes normalised differences over water and
   shadow, where denominators are smallest. If those are the same phenomenon, the diagnostic is a
   single measurement: per-pixel index variance as a function of band magnitude, which
   `02_indices_record.json` may already partly contain. Your oldest open question and your newest
   mechanism may be one thing.

5. **What does an object-level metric do to the 1.82x?** (MEDIUM.) Your own ranked item, and I
   endorse it rather than re-raise it. But sharpen the prediction first: pixel metrics are dominated
   by large objects (median 39 px, max 5,899), the learned model wins mostly on recall, and 8.1% of
   objects are 1–2 px and of contested reality. My prediction, worth recording before you measure:
   the learned model's object-level advantage will be **larger** than its pixel advantage on objects
   above ~20 px and **smaller or reversed** below it, because a recall-heavy detector with a
   generous threshold finds big things and floods small ones with false positives. If that is wrong
   I have misunderstood the mechanism.

6. **Is `oracle_rate` reaching 98.2% of the ceiling a fact about change rates or about the pairs?**
   (CHEAP.) A3's key motivating number is that knowing a scene's true change rate gets 98.2% of the
   per-pair oracle-best F1, so "the whole problem reduces to change-rate prediction". But
   `oracle_rate` and `oracle_bestf1` are both per-pair optimisations on 10 pairs with change rates
   spanning 0.44%–9.92%. How much of that 98.2% is because the rate is the right parameter, and how
   much because *any* per-pair free parameter recovers most of the loss on a 10-pair sample? A
   permutation control — assign each pair a rate drawn from the others — would separate them and
   costs seconds.

7. **What would make you abandon the |offset| pre-flight check?** (CHEAP.) It is the project's
   proudest label-free result, and it has been weakening monotonically as the evidence base widened:
   -0.797 (naive, n=14) → -0.605/-0.592 (corrected, n=14) → -0.4424 (corrected, n=24). Each step is
   legitimate and each is smaller. What is the value at which you would stop calling it a
   pre-flight check? Writing that number down now, before the next measurement, is the same
   discipline as pre-registering a prediction — and D-19 calls pre-registration the best decision in
   the project.

8. **LEVIR-CD is the only experiment that could reframe the conclusion. What result would make you
   stop?** (EXPENSIVE.) D-06 already calls downloading and not using it "probably wrong". But R5's
   corrected form (RD-20260729-01) changes what A4 tests: if the headline arm's ranking advantage
   is real (1.12x AUC, 9/10 pairs), then A4 asks whether more data buys more *ranking*, and the
   answer is informative either way. Specify the stopping rule before starting: what LEVIR-CD F1,
   or what train-curve shape, would tell you the binding constraint is data volume rather than
   label quality or spectral depth? Without that, A4 is a 637-pair dataset and no hypothesis.

---

## Where complexity must increase / must be cut

### Cut

- **Retire notebook 05's single-run numbers as results.** Keep the notebook — it is the best
  pedagogical artifact in the project and the checkpoint is the only saved weights. But 0.3576,
  1.51x, 1.048x AUC, 0.95x precision and the 88% figure are all one draw from a distribution you
  have since measured, and they are currently the source of four mis-scoped claims
  (RD-20260729-01, -05). Replace with 4-seed arms everywhere a *result* is stated.
- **Collapse the six-scorer classical table to two arms.** `04_baselines_record.json`:
  `absdiff` 0.2276, `cva` 0.2261, `absdiff_corrected` 0.2371, `cva_corrected` 0.2321 — spread 0.011
  against per-pair std ~0.15. The notebook says plainly that "differences of a few hundredths
  between scorers are not results" and then names `best_honest_scorer = absdiff_corrected`, which is
  a selection on a difference it just declared unresolvable. The finding is *offset-corrected beats
  uncorrected, consistently, on both metrics and both splits* — that is a paired sign test across
  three scorer families and it is strong. Report it that way. Keep `cva_indices` (it carries the
  falsified prediction) and `ratio` (it carries the log-ratio pedagogy); drop the ranking.
- **Stop adding thresholding strategies.** A3 tried four and landmine 15 established that the
  binding constraint is the *selection protocol* under base-rate shift, not the strategy inventory.
  A fifth (the "blend" at `SESSION_REPORT.md:365`) will produce another entry in the same reversal
  table. The protocol fix — shifted validation, grouping train cities by change rate — is the
  experiment; the blend is a candidate to evaluate *within* it.
- **Stop recomputing control arms.** RD-20260729-09: stored arms are valid pairing partners on this
  setup. That is ~12 minutes recovered per paired experiment, which is most of the cost of the run
  in the Next experiment section below.
- **Trim the concurrency telemetry from research records.**
  `11_r3_offset_record.json:/concurrency` reasons carefully about why 3.90x would be a circular
  speedup figure and reports 1.27x instead. The reasoning is good and belongs in the ledger; a
  record whose job is "the numbers that support a finding" is diluted by engineering throughput
  accounting.

I looked for decorative mathematics and did not find it. The formalism throughout — the
confusion-matrix derivation, the IoU = F1/(2-F1) identity check, the CVA geometry, the log-ratio
nuisance-becomes-constant argument (which you corrected yourself from an initially wrong "cancels"
claim) — is pitched at the level of the idea and no heavier. `metrics.py` is the cleanest module and
its degenerate-case handling (NaN, never 0.0) is exactly right. Saying so and moving on.

### Increase

- **Statistics on the paired unit you actually have.** Every learned-vs-classical comparison
  reports mean ± std over 10 pairs and then declines to test anything. But the pairs are *paired*:
  the same 10 cities scored by both arms. That supports a sign test or Wilcoxon signed-rank on
  per-city deltas, and the answer is informative — the headline arm improves AUC on 9/10 (p = 0.021)
  while nb05's improves on 7/10 (p = 0.34) (DERIVED). "No significance test is claimed" is currently
  read as caution; it is actually leaving a usable result on the table, and it is the difference
  between RD-20260729-01's two rows.
- **Pooled metrics alongside mean-per-pair.** One number is hiding a distribution that matters:
  `valencia`'s 124,896 false positives are 1/10th of a per-pair mean and would be a large fraction
  of a pooled score. `metrics.pool()` exists, is documented, and is never used comparatively.
- **A second validation-city draw.** Your open question 8, and it is more load-bearing than its
  ranking suggests: 3 cities choose the epoch *and* the threshold in every learned run, and both
  feed the arm the headline rests on. Two draws would bound the sensitivity; leave-one-city-out over
  the 14 train pairs would settle it and would also give you a test-free way to adjudicate A2
  (RD-20260729-02).
- **A second nuisance axis in the model of scene difficulty.** RD-20260729-07. One scalar per pair
  is too coarse a model of a real effect you have already measured twice.
- **Per-arm operating-point reporting.** The 13-band arm's chosen thresholds range 0.75–0.95 and its
  precision/recall balance swings from (0.61, 0.32) to (0.28, 0.64) across seeds
  (`07_ablation_record.json`, VERIFIED). Reporting only mean F1 flattens a detector whose operating
  point is unstable across nominally identical runs — which is arguably a more important finding
  about small-sample training than the F1 mean itself.

---

## Next experiment

**One run, thirteen minutes, three open questions closed.**

Preparation (minutes, no compute): add `average_precision_score` on the stitched whole-image
probabilities next to `roc_auc_score` at `src/remsense/experiment.py:412`, recorded per city and as
a summary (RD-20260729-03). Extend `threshold_grid` past 0.95 and assert the selected threshold is
interior (RD-20260729-04).

The run: **13 surface+atmospheric bands, 4 seeds, through `ChangeDetectionExperiment`** — the same
harness `run_r3_offset.py` already uses, with `ExperimentConfig` defaults and
`bands=SENTINEL2_BAND_ORDER`. Approximately 4 x 190 s ≈ 13 minutes on MPS, or less with the existing
worker pool. Pair it against the stored 10-band arm A from `11_r3_offset_record.json`
(valid as a pairing partner per RD-20260729-09 — do not recompute it).

**Why this one.** It is the unique missing measurement that three separate live claims depend on:

1. **A2 becomes a ranking question instead of a thresholding question.** The 10-band arm's test AUC
   (0.90846) and AP would finally have a paired 13-band partner from the same code path and seeds.
   If 13-band AP/AUC is materially lower, A2 is a genuine information effect, the threshold-grid
   censoring in RD-20260729-04 is a side issue, and E009's 88x mechanism is supported by a
   threshold-immune metric. If they are equal, A2's F1 gain is calibration and the headline must
   revert to 1.60x on the merits rather than on protocol grounds. Either outcome resolves
   RD-20260729-02 and -04.
2. **The score/threshold decomposition gets done on the headline arm, in the right metric.** This
   is RD-20260729-01 and -03 together. Present the result as the 2x2 of {classical, learned} x
   {honest threshold, oracle threshold} in both F1 and AP, which requires also the cheap learned
   oracle sweep in RD-20260729-08.
3. **It is a determinism check for free.** If the harness reproduces `07_ablation_record.json`'s
   13-band F1 (0.39008 / 0.33856 / 0.40441 / 0.38081) as it reproduced the 10-band arm, then
   RD-20260729-09 is confirmed on a second arm and landmine 10 can be corrected with confidence. If
   it does *not* reproduce, that is a more important finding than anything else on this list and it
   changes how every multi-seed number in the project should be read.

**Pre-register before running** — D-19 is right that this is the project's best habit. My prediction,
recorded here so it can be wrong: 13-band AP will be **slightly below** 10-band AP, by less than the
F1 gap implies — i.e. A2 is *partly* a ranking effect and partly threshold placement, and the honest
headline lands between 1.60x and 1.82x. Confidence: low-moderate. My reasoning is that the 10-band
AUC advantage over classical (+0.0998) is much larger than nb05's 13-band advantage (+0.0389), which
suggests a real band effect, but nb05 is a single seed from a different RNG stream so that comparison
is not paired and could be entirely seed noise.

**Explicitly not the next experiment:** A4/LEVIR-CD. It is the right *second* experiment and it is
now more interesting than before (RD-20260729-01 changes what it tests), but running a new dataset
before the current headline is decomposed means the reframing lands on a number that is still
mis-scoped.

---

## Literature cross-reference

Every item below was located in search and, where stated, fetched. Where I could not extract a
number I say so rather than quote one. No citation here is offered as a novelty judgement —
"already known" is not a criticism in this review, and rediscovering these results along your own
path is why your record is trustworthy.

**1. The OSCD dataset paper — for D-30 and RD-20260729-15.**
Daudt, Le Saux, Boulch, Gousseau, "Urban Change Detection for Multispectral Earth Observation Using
Convolutional Neural Networks", IGARSS 2018. arXiv:1810.08468 — VERIFIED by fetching the arXiv
abstract page: title, all four authors, 2018, IGARSS (Valencia). The abstract contains **no
quantitative results**, so nothing can be quoted from it. The companion paper with the
Siamese/early-fusion architectures and the OSCD results table is Daudt et al., "Fully Convolutional
Siamese Networks for Change Detection", ICIP 2018, PDF at
`https://rcdaudt.github.io/files/2018icip-fully-convolutional.pdf`. **I could not extract its
results table** — the PDF did not parse into readable text in my fetch. So I am handing you the
verified reference and explicitly **not** a number. What it implies for you: this is the one fetch
that converts your five-times-repeated UNVERIFIED belief into a VERIFIED comparison. When you do
extract it, check the metric definition before comparing — the OSCD convention in that literature is
typically pooled over the test set, whereas your headline is mean-per-pair, and RD-20260729-06 shows
those differ substantially on your own data.

**2. ROC vs precision-recall under skew — for RD-20260729-03.**
Davis & Goadrich, "The relationship between Precision-Recall and ROC curves", ICML 2006, pp.
233–240, DOI 10.1145/1143844.1143874 — VERIFIED. Establishes that a curve dominates in ROC space
iff it dominates in PR space, but that **algorithms optimising area under ROC are not guaranteed to
optimise area under PR**, and that PR gives the more accurate picture on highly skewed data.
Saito & Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating
Binary Classifiers on Imbalanced Datasets", PLOS ONE 10(3):e0118432, 2015 — VERIFIED, open access.
What they imply for you: your notebook 05 already states the correct doctrine ("AP is preferred to
AUC because it ignores true negatives"), so this is not new advice — it is a citation for a position
you hold and then did not apply in R5. At 3.22% prevalence the ROC-AUC gap between two detectors can
be small while the AP gap is large, which is exactly the regime where R5's 1.048x conclusion could
be an artifact of metric choice rather than a fact about the detectors.

**3. Prevalence estimation under prior shift — for RD-20260729-14, your top open item.**
Saerens, Latinne, Decaestecker, "Adjusting the Outputs of a Classifier to New a Priori
Probabilities: A Simple Procedure", *Neural Computation* 14(1):21–41, 2002 — VERIFIED (MIT Press;
PubMed 11747533). An EM procedure that iteratively re-estimates the class prior of an unlabelled
sample *and* corrects the classifier's posteriors, using only the classifier's own output
distribution. Still regarded as a top contender for prior estimation; a critical reassessment
appears in ACM TOIS, DOI 10.1145/3433164.
González, Castaño, Chawla, Del Coz, "A Review on Quantification Learning", *ACM Computing Surveys*
50(5), Article 74, 2017 — VERIFIED. Survey of the field, including adjusted classify-and-count and
distribution-matching estimators.
What they imply for you: your A3 problem statement — "the whole problem reduces to calibrated
label-free change-rate prediction" — is the quantification problem, and your failure mode is the
textbook one. Least-squares on covariates regresses toward the training mean, which is precisely why
your predictions collapsed to 0.84%–2.56% against a 0.44%–9.92% truth. SLD does not use covariates
at all, so it has no training-mean to collapse toward; it reads the prior off the score
distribution of the scene in front of it. Your ranking was already moderately right (Spearman
rho = +0.552); these methods target the magnitude, which is exactly what failed. This should let you
skip inventing a rate regressor entirely.

**4. Classical unsupervised change detection — context for your baseline family.**
Celik, "Unsupervised Change Detection in Satellite Images Using Principal Component Analysis and
k-Means Clustering", *IEEE Geoscience and Remote Sensing Letters* 6(4):772–776, 2009 — VERIFIED
(Semantic Scholar; ADS 2009IGRSL...6..772C). Blockwise PCA on the difference image, then k=2
clustering in the eigenvector space.
What it implies for you: this is the standard label-free classical baseline that sits between your
CVA family and a learned model, and it is *adaptive per scene by construction* — k-means finds its
own decision boundary from the scene's own score distribution rather than importing a percentile
from another split. Given that your central measured loss is exactly that transfer
(24.2% of achievable F1) and that your per-scene Otsu variant beat the transferred percentile on
test (0.2655 vs 0.2371), PCA-kmeans is the obvious missing arm — it is the classical method
specifically designed around the failure you diagnosed. It is also cheap and needs no labels. I
would rank it above a fifth thresholding heuristic.

**No supporting literature found** for two things I looked for and want to flag as genuinely open
rather than merely uncited: (a) a published treatment of *seasonal-gap-as-nuisance* quantified
separately from radiometric offset on OSCD specifically — your RD-20260729-07 measurement may be
the cleanest available statement of it and is worth writing up as such; (b) any published
per-pair-variance analysis of OSCD baselines, which is what would let you say whether your
±0.150 per-pair F1 std is normal for this dataset or unusual. Both absences are useful information:
they mark where your measurements are contributions rather than reproductions.

---

## What I argued myself out of

Recorded because a review that deletes nothing did not run this stage.

**Deleted: "the learned model's AUC advantage is a single-pair artifact."** This was my strongest
finding for most of the review and it is wrong as a general claim. I established that nb05's
13-band model gets ~80% of its mean AUC advantage from `saclay_w` alone, dropping to +0.0079
(1.009x) without it, and I was ready to argue that the project's ranking advantage was not
established at all. Then I pulled `test_per_city_auc` from `11_r3_offset_record.json` arm A — the
headline configuration, 4 seeds — and it improves on **9 of 10** pairs with a mean of +0.0998 and
+0.0777 excluding `saclay_w`. The ranking advantage is real and robust for the arm that matters.
What survives is narrower and points the other way from where I started: the finding is not that
the project overclaimed its advantage, but that **R5 underclaimed it by measuring the wrong model**
(RD-20260729-01, -05). I have kept the `saclay_w` decomposition only as a statement about the nb05
checkpoint's unrepresentativeness, which is what it actually supports.

**Deleted: "A2's +0.053 F1 is a threshold-grid artifact."** The censoring at 0.95 is real and
specific (RD-20260729-04) and I initially wanted it as the explanation for A2, competing with
E009's 88x standardisation story. But the 10-band arm's AUC (0.90846) sits well above nb05's
13-band AUC (0.84746), which is threshold-free and cannot be a grid artifact. That comparison is
unpaired and confounded by seed, so it does not settle the matter — which is exactly why it is the
Next experiment rather than a finding. Downgraded from a claim about A2 to a code-level defect that
biases one arm of A2's F1 evidence and is one reason the AUC/AP test is needed.

**Softened: the test-selection finding.** I first wrote RD-20260729-02 as straightforward test-set
mining. Then I found prediction 10 in the scorecard — the band drop was pre-registered from nb01
signal measurements before any model existed. That is a materially different epistemic position
from post-hoc arm-shopping, and it is to the project's credit. What survives is that the prediction
was one-sided ("neutral-or-better"), that the magnitude which moves the headline was measured on
test, and that no held-out signal agrees. So the finding stands but with the counter-argument
attached, and my recommended fix (report 1.60x as headline, A2 as a confirmed prediction with its
own table) reflects both facts rather than only mine.

**Considered and dropped entirely: criticising the `pos_weight=40` + Dice loss combination as
unablated.** The two components were never separated, so strictly nobody knows which one is doing
the work — normally a fair complaint. But the project gives a specific mechanistic reason for each
(per-pixel calibration from weighted BCE, scale-invariant region overlap from Dice, with the
median-39-pixel measurement motivating the second), and at 4 seeds x 0.02 F1 noise a loss-component
ablation would need more seeds than the effect deserves relative to everything else on this list.
Raising it would have been finding-count padding.

**Considered and dropped: the co-registration assumption.** I went looking for an unexamined
assumption that pairs are pixel-aligned, since misregistration is the classic OSCD confound and
`changedet._check_pair` only checks shape. It is not unexamined: notebook 04 Step 1 quantifies the
cost of one-pixel drift on a 3x3 object (4 of 9 pixels correct), notebook 03 Step 8 tests whether
change labels concentrate at borders where registration is worst (they do not), and E001/E002 record
the `_rect` resampling caveat with a measured NDBI disagreement. That is more attention than the
issue usually gets. Nothing to add.

---

## Appendix — review log

Statuses: claims `supported` / `weak` / `unsupported` / `contradicted`; questions `open` /
`resolved`. Entries revised during the review are marked, and the revision is itself content.

| id | kind | location | content | status |
|---|---|---|---|---|
| C1 | CLAIM | `README.md:30`, `SESSION_REPORT.md:51,340`, `EXPERIMENT_LOG.md:628` | headline: 10-band 4-seed F1 0.432 = 1.82x classical floor | arithmetic **supported** (0.43159/0.237 = 1.821, matches `07_ablation_record.json`); as *the* headline **contradicted** by selection protocol → RD-20260729-02 |
| C2 | CLAIM | `EXPERIMENT_LOG.md:771-773`, `READ_ACROSS.md:282`, `README.md:46-51` | "nearly all of the measured advantage is threshold placement, not ranking ability" | **contradicted** for the headline arm: 10-band AUC 0.90846 vs classical 0.80863 = 1.123x, 9/10 pairs → RD-20260729-01. Initially logged `supported` after reading R5; revised on reading `11_r3_offset_record.json` |
| C3 | CLAIM | `README.md:48-49`, `EXPERIMENT_LOG.md:787-791` | classical at oracle threshold reaches 88% of learned F1 | **weak** — true only vs nb05's 0.3576; vs headline 0.43159 it is 72.7% → RD-20260729-01; and not a matched comparison → RD-20260729-08 |
| C4 | CLAIM | `SESSION_REPORT.md:63-65` | learned gain is "almost entirely recall", precision "essentially unchanged (0.95x)" | **contradicted** for headline arm: precision mean 0.45624 vs 0.3939 = 1.16x → RD-20260729-01 |
| C5 | CLAIM | `07_ablation_record.json:/A2_band_subset`, `SESSION_REPORT.md:312-330` | dropping B01/B09/B10 helps, 4/4 seeds, +0.053 F1 | **supported as measured on test**; **weak** as a configuration choice — mean val AP favours 13 bands (0.3802 vs 0.3678, 3/4 seeds) → RD-20260729-02 |
| C6 | CLAIM | `08_readacross_record.json`, E009 | the band drop does nothing for classical scorers (+0.0004 / -0.0001) | **supported** — and the asymmetry with the learned arm is a genuine finding |
| C7 | CLAIM | `09_seasonal_record.json:/partial_correlations`, E010 | seasonal/elapsed gap does not confound \|offset\| → AUC | **supported** (partials -0.427, -0.443 vs raw -0.442; \|offset\| vs seasonal r = +0.132) |
| C8 | CLAIM | `12_a3_adaptive_record.json:/protocol_consistent`, E012 | adaptive thresholding recovers 0% under honest protocol | **supported**, and correctly separated from the 37.1% hindsight figure. Model negative-result reporting |
| C9 | CLAIM | `11_r3_offset_record.json:/f1`, E013 | offset correction is null for the learned model (-0.011 F1, 2/4 seeds) | **supported**; pre-registered prediction of a small positive gain falsified and reported |
| C10 | CLAIM | `03_eda_record.json`, nb03 | \|offset\| predicts AUC at r = -0.797 | **supported** for naive single-band; **weak** as a general statement — corrected variant -0.605/-0.592, n=24 -0.4424 → RD-20260729-12 |
| C11 | CLAIM | `04_baselines_record.json:/mean_transfer_penalty_pct_of_ceiling` | threshold transfer costs 24.2% of achievable F1 | **supported**, consistent across all six scorers (19.5%–25.7%) |
| C12 | CLAIM | `07_ablation_record.json:/config/identical_to_notebook_05` | ablation config identical to notebook 05 | **weak** — same seed gives F1 0.39008 vs 0.3576, best epoch 12 vs 3, threshold 0.95 vs 0.825. Adequately explained by RNG-stream consumption (landmine 10 cause 1), but cause 2 (MPS nondeterminism) is **contradicted** → RD-20260729-09 |
| C13 | CLAIM | `05_learned_record.json:/data/split_level`, `tiling.split_tiles_by_pair` | splits are at whole-pair level, no tile leakage | **supported** — the leakage risk is measured (autocorrelation lift 24x–270x) and structurally prevented, not merely asserted |
| C14 | CLAIM | `changedet.py:77-95`, nb03 Step 4 | offset correction is label-free, validated against oracle | **supported** — 23 DN worst case, r = 0.99982, and the check is the reason the correction is legitimate |
| C15 | CLAIM | `04_baselines_record.json:/negative_result_indices` | index-space detection falsified; deficit is in AUC so it is informational not thresholding | **supported** (AUC 0.7043 vs 0.8086); three explanations correctly labelled UNVERIFIED |
| N1 | NOTE | `experiment.py:109-111`, `run_ablations.py:280` | threshold grid `linspace(0.05,0.95,37)`; `13band_seed0` selected exactly 0.95, `13band_seed3` 0.925; no 10-band run within 0.075 of the boundary | → RD-20260729-04 |
| N2 | NOTE | `experiment.py:412` | test-time threshold-free metric is `roc_auc_score` only; no `average_precision_score` anywhere on test, despite nb05 Step 6 arguing AP is the right metric under imbalance | → RD-20260729-03 |
| N3 | NOTE | `05_learned_record.json:/evaluation/per_pair/valencia` | 125,520 predicted positive vs 969 actual; FPR 0.5755; only test pair where learned AUC (0.5688) < classical (0.7513) | → RD-20260729-06 |
| N4 | NOTE | `run_ablations.py` vs `experiment.py` | two independent implementations of one pipeline; `run_ablations.py` does not import `remsense.experiment` yet reproduces its 10-band F1 to 5 dp on all 4 seeds | → RD-20260729-09, -16 |
| N5 | NOTE | `metrics.py:283-295` | `pool()` exists and documents the pooled-vs-mean distinction; the comparison is never reported | → RD-20260729-06 |
| N6 | NOTE | `metrics.py` throughout | cleanest module in the project: NaN-not-zero on degenerate cases, shape mismatch raises with the specific `(1,H,W)` torchgeo trap named, IoU = F1/(2-F1) identity asserted in the self-check | no action |
| Q1 | QUESTION | `07_ablation_record.json:/runs/*/best_val_average_precision` vs `test_summary` | val AP favours 13 bands 3/4 seeds; test F1 favours 10 bands 4/4. Which metric do you believe, and what does the answer do to epoch selection in all 12 runs? | **open** — sharp question 1; the most reorganising thing in this review |
| Q2 | QUESTION | `10_learned_auc_record.json` + `09_seasonal_record.json` per-pair AUC | are the learned model's largest gains exactly on the pairs where nuisance breaks the classical detector (`saclay_w` +0.299, `norcia` +0.197)? | **open** — sharp question 3; would yield a better claim than 1.82x |
| Q3 | QUESTION | `docs/DECISIONS.md:65` (D-06), `READ_ACROSS.md:290-293` | LEVIR-CD downloaded (2.46 GB, 76 min) and entirely unused — weakest resource decision, or the largest unexploited asset? | **open**, and the answer changed during my read: RD-20260729-01 makes A4 a test of *ranking* rather than of F1, which is a better-posed question than it was |
| Q4 | QUESTION | `12_a3_adaptive_record.json:/test_results/oracle_rate/pct_of_ceiling` | is `oracle_rate` reaching 98.2% a fact about change rates, or about any per-pair free parameter on n=10? | **open** — sharp question 6, resolvable by permutation control in seconds |
| Q5 | QUESTION | `04_baselines_record.json:/negative_result_indices` + E009 | is the index-space failure the same small-denominator/noise-amplification mechanism as B10's 88x standardisation gain? | **open** — sharp question 4; oldest open question, newest mechanism, possibly one thing |
| L1 | LIT | arXiv:1810.08468 (fetched, VERIFIED) | OSCD dataset paper, Daudt et al. IGARSS 2018; abstract carries no numbers | → RD-20260729-15 |
| L2 | LIT | `rcdaudt.github.io/files/2018icip-fully-convolutional.pdf` (located, **table not extracted**) | FC-EF / FC-Siam-conc / FC-Siam-diff, ICIP 2018 — the OSCD results table lives here; PDF did not parse for me, so **no number quoted** | → RD-20260729-15 |
| L3 | LIT | DOI 10.1145/1143844.1143874 (VERIFIED) | Davis & Goadrich ICML 2006: optimising ROC-AUC does not optimise PR-AUC; PR is the informative view under skew | → RD-20260729-03 |
| L4 | LIT | PLOS ONE 10(3):e0118432 (VERIFIED) | Saito & Rehmsmeier 2015: ROC is deceptive on imbalanced data | → RD-20260729-03 |
| L5 | LIT | *Neural Computation* 14(1):21–41, 2002 (VERIFIED) | Saerens–Latinne–Decaestecker EM prior adjustment — estimates the unlabelled sample's prior from the classifier's own posteriors, no covariates | → RD-20260729-14, directly targets A3's failure mode |
| L6 | LIT | *ACM Computing Surveys* 50(5) Art. 74, 2017 (VERIFIED) | González et al., quantification learning survey | → RD-20260729-14 |
| L7 | LIT | *IEEE GRSL* 6(4):772–776, 2009 (VERIFIED) | Celik PCA + k-means unsupervised change detection — per-scene adaptive by construction, the missing classical arm | → cut/increase ruling; ranks above a fifth thresholding heuristic |
| L8 | LIT | — | **no supporting literature found**: seasonal-gap-as-nuisance quantified separately from radiometric offset on OSCD; per-pair variance analysis of OSCD baselines | marks RD-20260729-07 as plausibly a contribution rather than a reproduction |

---

*End of 2026-07-29 review. Reply in `docs/REVIEW_RESPONSES.md` citing finding IDs. "Considered and
declined, because X" is a complete and useful response; silently skipping is not.*
