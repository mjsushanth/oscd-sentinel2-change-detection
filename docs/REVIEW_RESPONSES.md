# Review responses

Producer-side replies to `reviews/REVIEW_QUEUE.md` (research-director, 2026-07-29). Reviewer
artifacts are read-only from here; nothing in `reviews/` or `guidance/` was edited and no checkbox
was ticked.

**Convention.** Each entry states the disposition, what changed, and where. "Considered and declined,
because X" is a complete response. Every number quoted below was **recomputed from the cited artifact
before being written into any document** — the review labelled most of its figures DERIVED, and
re-deriving them was the precondition for acting on them.

**Recomputation summary: the review's arithmetic is sound.** All 14 DERIVED figures I checked
reproduced, most to the digit. One disagreement is recorded at `RD-20260729-03`. Details inline.

---

## Order of operations

`RD-20260729-01` and `RD-20260729-02` conflict, and the review does not flag it. RD-01 recomputes five
headline qualifications *onto the 10-band arm*; RD-02 rules that the 10-band arm must not be the
headline at all. Resolving RD-01 first would have re-scoped every qualification onto an arm that RD-02
then demotes.

So **RD-02 was resolved first** — it decides which arm is the reference — and RD-01 was then executed
against that decision. The 10-band numbers survive as the A2 ablation table, where they are still
load-bearing (they carry the project's best ranking evidence).

---

## P0

### `RD-20260729-02` — headline selected on the test split — **ACCEPTED, option (a)**

**Verified first.** 13-band 4-seed mean F1 **0.37846**, ratio **1.5962x**, per-seed **1.4279–1.7057x**
(`07_ablation_record.json`) — the review's "1.60x, range 1.43–1.71x" confirmed. Validation average
precision: 13-band mean **0.38024** against 10-band **0.36779**, 13-band ahead in **3 of 4** seeds.

**Action.** The 13-band 4-seed arm is restored as the headline at 1.60x in `README.md`,
`SESSION_REPORT.md` §2 and §10, and `docs/EXPERIMENT_LOG.md` E008. A2 is demoted to an ablation with
its own table in each. Not resolved by footnoting the existing bolded row.

**One correction to the review, and it matters.** RD-02 states the validation signal "contradicts the
configuration choice." **It does not.** Paired t-test on those same four seeds: **t = 1.130,
p = 0.341**, gap **+0.01245** against within-arm standard deviations of **0.0314** and **0.0235** — the
gap is smaller than the spread inside either arm. Validation is **silent**, not contrary.

This does not weaken option (a); it changes the argument for it. The reason to revert is not "held-out
evidence favours 13 bands" — that would be the same overclaim in the opposite direction, committed in
the documents that exist to prevent it. The reason is that **there is no legitimate held-out evidence
either way, so the arm fixed in advance stands.** Every document now says it that way, and E008 says
so explicitly.

**Counter-argument recorded alongside, as requested.** A2 was pre-registered — prediction 10 from
notebook 01 signal measurements, before any model existed. A confirmed pre-registered prediction is
not post-hoc arm-shopping, and A2's table says so. What remains true is that the prediction was
one-sided ("neutral-or-better") and the *magnitude* that moved the headline was measured on test.

### `RD-20260729-01` — qualifications computed on a different model — **ACCEPTED**

**Verified first.** Every DERIVED figure reproduced: arm A AUC **0.90846**; ratio **1.1235x** vs
classical **0.80863**; **9 of 10** cities improved, sign test **p = 0.0215**; mean AUC advantage
**+0.09983**, **+0.07768** excluding `saclay_w`; oracle ceiling **72.7%** of the 10-band F1 (87.7% of
nb05's); precision **0.45624** = **1.158x**; recall **0.51234** = **2.361x**.

**Action.** Rewritten in `README.md`, `SESSION_REPORT.md` §2 caveats 1–3, E011 (correction box), and
R5's disposition. Every number now names its arm, its seed count and its artifact.

**Scope limit found while doing this, which the review did not note.** Once RD-02 makes 13 bands the
headline, **no 4-seed threshold-free metric exists for the headline arm at all** — only nb05's single
seed. So the decomposition could not simply be re-scoped; for the headline arm it is *unmeasured*, and
the documents now say that rather than substituting the 10-band figure.

**The claim is withdrawn, not merely re-scoped.** "Nearly all of the measured advantage is threshold
placement" is gone. E014 then showed it fails on a second independent ground (see `RD-20260729-03`).
And the review is right that the correction makes the project's claim **stronger** — the documents say
that plainly rather than burying it.

**Also actioned:** the "precision essentially unchanged" characterisation is corrected — precision is
up **1.125x** on the headline arm and **1.158x** on the 10-band arm. It was never "unchanged".

---

## P1

### `RD-20260729-03` — ROC-AUC where doctrine requires average precision — **ACCEPTED, and it changed the conclusion**

**Action.** `average_precision_score` added alongside `roc_auc_score` in
`src/remsense/experiment.py`, recorded per city and as a summary
(`test_average_precision`, `test_per_city_average_precision`). Classical and learned average precision
computed on test for the first time in `scripts/run_matched_metrics.py` →
`artifacts/13_matched_metrics_record.json`. Written up as **E014**.

**Result — the metric choice was carrying the conclusion.** On the same single seed:

| arm | mean ROC-AUC | mean average precision |
|---|---|---|
| classical `absdiff_corrected` | 0.80741 | 0.28252 |
| learned (13 band, seed 0) | 0.84746 | 0.37757 |
| **ratio** | **1.050x** | **1.336x** |
| cities won | 7 of 10 | **9 of 10** |

The two metrics differ **sixfold** on the size of the ranking advantage. The review said the AP ratio
"could be larger or smaller"; it is substantially larger. So E011's conclusion was wrong on the arm
*and* on the metric, and either error alone would have overturned it.

> **Recorded disagreement.** My recomputed classical ROC-AUC is **0.80741** against E005's stored
> **0.80863**, a difference of **0.00121**. `run_matched_metrics.py` restricts both arrays to finite
> score values before scoring; notebook 04 evidently handled non-finite entries differently. Three
> orders of magnitude below any claim made from it, and it changes no conclusion. Per instruction I
> trust my own number for E014's claims and leave E005's stored figure for E005's. Noted in E014.

**Not done:** average precision for any 4-seed arm. Those weights were not kept. Deferred to the next
multi-seed run, which now records it natively.

### `RD-20260729-08` — no learned oracle ceiling, so 88% is unmatched — **ACCEPTED**

**Action.** Learned per-pair oracle sweep added in `scripts/run_matched_metrics.py`, using notebook
04's identical sweep range and step count so the two ceilings are comparable. The 2x2 now exists
(E014):

| arm | honest threshold | oracle threshold | lost to thresholding |
|---|---|---|---|
| classical | 0.2371 | 0.3136 | 24.4% |
| learned (13 band, seed 0) | 0.3576 | 0.4143 | 13.7% |
| **ratio L/C** | **1.508x** | **1.321x** | — |

**This is the finding that settles RD-01's question.** With thresholding removed as a variable for
*both* arms, the learned model is still **1.32x** better. Two gates ran first: learned honest F1
reproduced to **0.000046**; classical honest F1 and oracle ceiling reproduced E005 to **-0.00002** and
**-0.00000**.

Second result the review did not anticipate: the learned arm loses **13.7%** of achievable F1 to
threshold choice against the classical arm's **24.4%**. It is *less* threshold-sensitive — previously
unmeasured.

### `RD-20260729-07` — second nuisance axis filed as a footnote — **ACCEPTED, and the result is worse than the review expected**

**Action.** Fitted AUC ~ |offset| + seasonal_days on the 14 train pairs, reported on the 10 held-out
test pairs. Written up as **E016**.

| model | train R² | test R² | test rank rho |
|---|---|---|---|
| \|offset\| only | 0.3504 | **-0.0295** | +0.042 (p = 0.907) |
| seasonal only | 0.1440 | 0.0769 | +0.238 |
| both | 0.4377 | **0.0835** | **+0.297** |

The review's prediction holds directionally — two orthogonal axes beat one, R² -0.03 → +0.08, rho
+0.04 → +0.30. **But it is a small improvement to something that does not work.** Test R² of -0.0295
is worse than predicting the mean.

**The larger finding: every |offset| figure this project ever published was measured in-sample.**
-0.797, -0.605, -0.592 and -0.442 are all fitting correlations. The celebrated two-pipeline
reproduction (-0.605 vs -0.592) reproduced a *fitting* correlation twice, which confirms the
arithmetic and says nothing about generalisation. E016 is the first out-of-sample test, and within the
test split alone the correlation is r = -0.230 (p = 0.523).

So `|offset|` is no longer described as a working pre-flight check anywhere. This also answers the
review's **sharp question 7** — and records the threshold that should have been written down first:
held-out R² > 0.25 and rank rho > 0.5 to earn the name. The offset **correction** is untouched and
remains the project's best free win.

### `RD-20260729-09` — retire "MPS is not deterministic" — **ACCEPTED**

**Verified.** `run_ablations.py` 10-band F1 `[0.40844, 0.44714, 0.45542, 0.41537]` against
`experiment.py` arm A `[0.40844, 0.44714, 0.45542, 0.41537]` — identical to 5 decimal places on all
four seeds, from two independently written implementations. Confirmed by import inspection that
`run_ablations.py` does not import `remsense.experiment`.

**Action.** Landmine 10 amended: cause 1 (RNG stream consumed by the symmetry probe) kept as the real
explanation; cause 2 (MPS nondeterminism) replaced with the measured cross-implementation agreement,
caveated to this machine, this torch build, this workload. The `both_arms_same_script` justification in
`11_r3_offset_record.json` is annotated as over-cautious — future paired experiments may pair against
stored arms, which halves their cost.

### `RD-20260729-10` — the two summaries disagree — **ACCEPTED**

**Action.** `SESSION_REPORT.md` §2, §3 and §10 reconciled with E011/E014/RD-01 and the RD-02 headline
change. Adopted the review's suggestion: §2 now carries a **"last reconciled against"** line naming the
highest experiment ID it reflects, so staleness is visible instead of silent.

### `RD-20260729-04` — threshold grid censored at 0.95 — **PARTIALLY ACCEPTED**

**Verified.** 13-band chosen thresholds 0.95 / 0.75 / 0.775 / 0.925; 10-band 0.85 / 0.8 / 0.875 / 0.8.
`13band_seed0` selected the grid maximum exactly, and its operating point is the most precision-skewed
of the eight runs (0.61241 / 0.31946).

**Done now.** `experiment.py` records `threshold_grid_bounds` and `threshold_at_grid_boundary`, and
**logs a warning** when a selected threshold sits at the boundary, so a censored optimum can no longer
pass silently.

**Deferred:** extending the grid past 0.95, and re-parameterising the learned threshold as a percentile
of its own score. Both change the selection procedure and so require re-running the arms to stay
comparable — that is the multi-seed run below, not a reporting fix. The review's percentile suggestion
is the better design and is recorded as the preferred form.

### `RD-20260729-05` — nb05 checkpoint is an unrepresentative draw — **ACCEPTED in principle, partly deferred**

**Verified.** `saclay_w` supplies +0.2991 of a total delta sum of 0.3884 (~77%); excluding it the nb05
advantage falls to **+0.0079 (1.009x)**; only 7 of 10 pairs improve.

**Done.** nb05's single-run numbers are labelled **narrative, not results** in `SESSION_REPORT.md` §2,
E011, E014 and landmine 16. Where they still appear (E014's 2x2, unavoidably — they are the only saved
weights) the scope warning is inline and in the record's `scope_warning` field.

**Deferred:** saving per-seed checkpoints in `experiment.py`. Accepted as correct and not yet
implemented — it changes the artifact contract and belongs with the next multi-seed run.

### `RD-20260729-06` — `valencia` is a calibration collapse — **ACCEPTED, partly deferred**

**Verified.** 125,520 predicted positive against 969 actual; FPR 0.5755; precision 0.0050; the only
test pair where learned AUC (0.5688) falls below classical (0.7513). Confirmed independently in this
round: `valencia` is the single city where the 10-band 4-seed arm also loses to classical, at -0.061
AUC — the one exception to its 9-of-10.

**Deferred with reason.** Naming it as a failure case, and reporting pooled alongside mean-per-pair via
`metrics.pool()`, are both correct and neither is a number correction — they are new reporting on a
notebook I was instructed not to touch this round. Recorded as the top item in the reporting backlog.
The review is right that it is the best motivating example for the project's own top open item.

---

## P2 / P3

### `RD-20260729-11` — rate feature discovered on a test-inclusive correlation — **ACCEPTED, and it comes out clean**

**Recomputed on the 14 train pairs only:** Spearman rho **+0.4681, p = 0.0914**, against the published
n=24 figure of +0.465, p = 0.022. **The feature survives at n=14** — weaker significance, as expected
from the smaller sample, but the same effect size. So the hypothesis space was narrowed using
test-inclusive data and the feature happens to be legitimate anyway. Recorded here because, as the
review says, this is a leak that would only bite on a future success. Any future use of
`log_elapsed_days` should cite the n=14 figure.

### `RD-20260729-12` — r = -0.797 quoted out of scope — **ACCEPTED, superseded by E016**

The scoping problem is real: -0.797 is the naive single-band NIR scorer. E016 makes the point moot in a
stronger way — *every* figure in that family is in-sample and the diagnostic has no demonstrated
held-out skill, so the fix is not choosing between -0.797 and -0.592 but ceasing to describe any of
them as a working pre-flight check. Done in E016; `READ_ACROSS.md` R3's prose now carries the scoped
figure.

### `RD-20260729-13` — headline row omits the seed spread — **ACCEPTED**

**Verified:** 10-band std **0.02005**, range 0.4084–0.4554, ratio range **1.723–1.921x** — the review's
0.0201 / 1.72–1.92x confirmed. Both arms now carry a spread and a per-seed ratio range in every table
in `README.md` and `SESSION_REPORT.md`.

### `RD-20260729-14` — quantification / prior shift — **ACCEPTED as the direction, implementation deferred** → **now CLOSED, see Addendum 2**

This is the correct name for the project's top open item and I am grateful for it. E012's failure is
the textbook Classify-and-Count failure, and least-squares-on-covariates collapsing toward the training
mean is exactly why predictions spanned 0.84–2.56% against a 0.44–9.92% truth.

**Deferred, with reason.** This round's instruction was that corrections land before new work, and the
corrections consumed the round. Implementing SLD/EM and adjusted classify-and-count is real new
work, not a reporting fix, and doing it badly at the end of a correction round would be worse than
doing it next. The attributions have **not** yet been verified against primary sources — the
collaborator flagged them as unchecked and I have not fetched them, so no citation from that section
has been written into any project document. Recorded as the top Phase-6 item with that precondition
attached.

### `RD-20260729-15` — D-30 has hardened into never fetching — **ACCEPTED as diagnosis, deferred**

The reading is correct: D-30 forbids quoting an unfetched figure, and a fetched figure becomes VERIFIED,
so fetching is permitted rather than blocked. The belief has been asserted five times without being
checked. Deferred to a session that can fetch and record the ICIP 2018 table properly, with the
metric-definition caveat the review flags (pooled vs mean-per-pair, which `RD-20260729-06` shows differ
substantially here). **No number has been added from memory**, and none will be.

### `RD-20260729-16` — headline pipeline is the unmaintained duplicate — **ACCEPTED, minimal option**

Taken the second option: `run_ablations.py` is marked frozen-for-provenance, pointing at
`experiment.py` as the maintained path. `RD-20260729-09`'s exact-agreement result is what makes this
safe, and it is now recorded in the header so the next reader does not have to rediscover it. Porting
and re-running is the better long-term fix and is deferred.

---

## Sharp questions — brief replies

- **Q1 (val AP vs test F1).** Answered in E008 and at RD-02: **neither, and that is the finding.** t =
  1.130, p = 0.341 on 4 paired seeds; 3 validation cities cannot resolve a 0.012 gap. The review's own
  guess was right. This does *not* rescue epoch selection — it means epoch selection is operating at
  the edge of its resolution, which the review is right to call uncomfortable.
- **Q7 (what would retire the |offset| check).** Answered and acted on: E016, and the threshold is now
  written down.
- **Q2, Q3, Q4, Q5, Q6, Q8.** Not addressed this round. Q3 (is the learned advantage concentrated where
  nuisance breaks the classical detector) is the one I would take first — the review is right that it
  would be a better claim than 1.82x, and E013's finding that the encoder internalises the offset
  correction is independent support for the mechanism.

## The review's own framing, accepted as a finding

The review notes that neither P0 is a fatal flaw and that `src/`, the notebooks and the tests were not
faulted. **Every P0 and nearly every P1 was in the summary layer.** That is recorded as its own lesson
in landmine 16: on a long autonomous run the summary documents need *more* scrutiny than the machinery,
not less, because attention naturally goes to the code. Three of the five things corrected this round
were sentences, not measurements.

## Not from the review

`PROGRESS_LEDGER.md` entry for Item 7 was stamped `2026-07-28T00:08Z` between neighbours at
`2026-07-28T23:38Z` and `2026-07-29T00:22Z` — 24 hours early, breaking the chronological order that is
the ledger's only purpose. Corrected to `2026-07-29T00:08Z` with the correction noted in place rather
than silently applied.


---

# Addendum — deferred items subsequently completed (2026-07-29, later the same day)

Several items above were recorded as deferred. Three iterations of follow-up work closed most of them.
Recorded here so this file does not become the stale summary that landmine 16 warns about.

| ID | previous status | now |
|---|---|---|
| `RD-20260729-03` | AP added to the harness; no 4-seed arm measured | **CLOSED.** Headline arm AP = 0.43096, ratio **1.525x** (E018) |
| `RD-20260729-04` | boundary flagged; grid extension deferred | **CLOSED and DISMISSED.** Grid extended to 0.999 post-hoc on saved weights: **0 of 4 thresholds moved**, F1 delta 0.00000 (E018). Seed 0's 0.95 was a genuine optimum |
| `RD-20260729-05` | accepted, checkpoint saving not implemented | **IMPLEMENTED.** `ExperimentConfig.checkpoint_dir`; all 4 headline seeds saved with normaliser stats. This is what made RD-04's dismissal possible |
| `RD-20260729-06` | pooled metrics deferred | **PARTLY CLOSED.** Pooled F1 now recorded on every run: **0.45530** against mean-per-pair 0.37846 (E018). `valencia` as a named failure case remains open — it needs notebook edits |
| `RD-20260729-08` | matched 2x2 on one seed only | **CLOSED on the 4-seed arm.** Classical loses 24.4% to threshold choice, learned 17.1%; ratio at oracle-vs-oracle **1.456x** (E018) |
| `RD-20260729-09` | confirmed on one arm | **CONFIRMED on both arms.** 13-band F1 reproduces to **0.000000** on all 4 seeds (E018) |
| `RD-20260729-15` | deferred to a session that can fetch | **CLOSED.** The PDF that would not parse for the reviewer parses locally with `pdftotext -layout`. Published best OSCD F1 **57.92**, same 14/10 split. Full table in E019 and `benchmark_landscape.md` |
| Sharp Q3 | not addressed | **ANSWERED: no.** The proposed mechanism fails; the apparent correlation is a ceiling artefact (E017) |
| Sharp Q6 | not addressed | **ANSWERED: about the rates.** Permutation control, p < 0.0005 (E017) |

**Still open, with reasons unchanged:** ~~`RD-20260729-14`~~ (**now CLOSED — see Addendum 2.** The
precondition, verifying the attributions against primary sources, was met first and changed the
implementation), `RD-20260729-16` (the port; the script stays frozen and that is the accepted minimal
fix), and `RD-20260729-06`'s notebook-side reporting.

**One of the review's own suggestions turned out to be wrong, and one of mine did.** The reviewer's
sharp question 3 proposed a mechanism that the ceiling-normalised measurement does not support. E015's
proposed remedy for the index failure — offset-correct the bands first — makes the deficit **worse**
(E017). Both are recorded as falsified rather than quietly dropped.

---

# Addendum 2 — `RD-20260729-14` closed (2026-07-29)

The precondition recorded above was "attributions not yet verified against primary sources". That was
done first, and it changed the implementation, so it is worth stating what moved rather than just
ticking the box.

**Verified.** SLD (Saerens, Latinne, Decaestecker, *Neural Computation* 14(1):21–41, 2002,
doi:10.1162/089976602753284446). BBSE (Lipton, Wang, Smola, ICML 2018, **PMLR 80:3122–3130**). The
Adjusted Count formula, against Eq. (10) of Kloos et al., arXiv:2308.08387v2, which states it as
`(c_CC - (1 - p_-)) / (p_+ - (1 - p_-))` — identical to `(c - fpr) / (tpr - fpr)`. Forman 2008 is
verified bibliographically (*DMKD* 17(2):164–206, doi:10.1007/s10618-008-0097-y); its PDF is paywalled
and was not fetched, so its own wording stays UNVERIFIED and the formulas are cited to Kloos et al.

**Three things the collaborator's summary had wrong**, each of which changed the code:

1. **Median Sweep is Forman 2006** (KDD '06, pp. 157–166, doi:10.1145/1150402.1150423), not 2008.
2. **Median Sweep is not "ACC at every threshold".** It discards every threshold whose `tpr - fpr`
   does not exceed **1/4** before taking the median. Implemented as `min_separation`.
3. **Adjusted Count has a closed-form variance** (Kuha and Skinner 1997,
   doi:10.1002/9781118490013.ch28 — who proposed the correction *before* Forman). This mattered most:
   with `n` in the denominator and 10^5–10^6 pixels per scene, the analytic standard error is at most
   **0.00264**, which analytically excludes "too noisy at n = 10 scenes" as an explanation for
   anything observed. Errors of 0.2 are ~100x that, hence bias.

**What the finding asked for, and what happened.** Implemented in `remsense.changedet`
(`adjusted_count`, `adjusted_count_variance`, `median_sweep`), 9 tests, self-checks against a synthetic
label shift. Run as E020, `artifacts/16_quantification_record.json`, 12 pre-registered predictions.

**The finding's own prediction was right about the estimator and wrong about the conclusion.** It
predicted that SLD-family methods "do not suffer the range collapse that regression-on-covariates
does", and that is correct: Median Sweep's rate MAE is **0.02466** against the regression's **0.03048**,
its span **0.0619** against 0.0172, and the affine compression model is confirmed to **1.5%**. But the
finding also said "the estimator is a solved problem" and implied that solving it would deliver the
98.2%-of-ceiling prize. It does not. Under this project's own select-on-train protocol,
`source_pooled_rate` beats Median Sweep on leave-one-city-out train rate MAE (**0.00937** vs
**0.02172**), so the protocol declines the adaptive estimator and its test F1 of **0.26659** is a
hindsight number — by exactly the standard that disqualified E012's otsu at 0.26548. The honest
label-free number remains **0.22887**.

**So the finding relocated the problem rather than closing it, and that is its real value.** The
binding constraint is the validation split, not the estimator (landmine 15, third firing). The
finding's own closing line — "keep landmine 15's shifted-validation discipline" — turns out to have
been the load-bearing part of it.

**Two further measurements the finding did not ask for and which qualify its framing.** A per-scene
percentile threshold is *degenerate* for quantification, not merely suboptimal: it flags a constant
fraction by construction, measured span **2.7e-05**. And the label-shift assumption these methods run
on holds for **unchanged** pixels once the score is scale-normalised (fpr spread 1.54x across test
cities) but **fails for changed** pixels (tpr spread 4.81x) — so this is covariate shift inside the
positive class, and BBSE should be expected to fail here for a stated reason rather than tried
hopefully.

**Still open after this:** SLD/EM and PACC on the learned arm's saved sigmoid, both of which need a
posterior-calibration check this project has never performed. `RD-20260729-16` (frozen script remains
the accepted minimal fix) and `RD-20260729-06`'s notebook-side reporting are unchanged.
