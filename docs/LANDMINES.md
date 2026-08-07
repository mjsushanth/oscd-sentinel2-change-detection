# LANDMINES — traps that produce plausible wrong answers with no error raised

> **Read this before writing any code in this repository.**
>
> Every item below was hit *in this project*, diagnosed, and fixed. None of them raises an exception.
> Every one of them produces output that looks entirely reasonable and is wrong. That is what makes
> them worth a dedicated document: a crash tells you it is broken, and these do not.
>
> Format per item: **the trap** → **what it looks like** → **the evidence** → **what to do instead**.

---

## 1. `oscd_train[0]` is `paris`, not `abudhabi`

**The trap.** torchgeo builds its OSCD file list with `glob.glob(...)`, which returns entries in
**filesystem order, not sorted order**. So the index-to-city mapping is arbitrary and machine-dependent.

**What it looks like.** You write "we examine abudhabi" and then load `oscd_train[0]`. You get a valid
image, valid statistics, a valid plot. Everything works. You are describing a different city.

**The evidence.** An earlier draft of `notebooks/00_data_landscape.ipynb` did exactly this. It was
caught only because the loaded tensor was 408x390 while abudhabi's rasters are 785x799. Verified
mapping on this machine: `[0] paris, [1] mumbai, [2] aguasclaras, [3] abudhabi, ...`

**Do instead.** Resolve by name. `oscd_city_index()` in the notebooks builds the mapping from each
entry's own file paths:

```python
def oscd_city_index(dataset):
    return {
        str(e["images1"][0]).split("Images" + os.sep)[1].split(os.sep)[0]: i
        for i, e in enumerate(dataset.files)
    }
sample = oscd_train[oscd_city_index(oscd_train)["abudhabi"]]   # correct
```

**Generalisation:** never assume dataset index order means anything. This is not specific to torchgeo.

---

## 2. torchgeo-loaded OSCD has no coordinates at all

**The trap.** OSCD ships two copies of each scene: `imgs_N/` (native resolutions, georeferenced) and
`imgs_N_rect/` (all bands resampled to a common 10 m grid, convenient). **torchgeo reads the `_rect`
folders**, and those files have **`crs=None`, `res=(1.0, 1.0)`, and bounds in pixel indices**.

**What it looks like.** You detect change, call `src.bounds`, and get four numbers. They look like
coordinates. They are pixel indices. You confidently report a change at "54.5, 24.3" that is actually
at column 54, row 24.

**The evidence.** VERIFIED in `notebooks/01_imagery_foundations.ipynb`: native B04 reports
`crs=EPSG:4326, bounds=(54.54025, 24.29141, 54.61407, 24.36649)`; the rectified copy reports
`crs=None, bounds=(0.0, 799.0, 785.0, 0.0)`. Confirmed in torchgeo's source: `OSCD._load_files` globs
`imgs_{ind}_rect/*.tif`.

**Do instead.** For anything geospatial — reporting a location, computing area in m², overlaying on a
map — read `imgs_N/` directly via `remsense.io_stac.read_oscd_native_bands(..., rectified=False)`. For
model training the `_rect` copies are fine, because a model only needs aligned grids.

**Check before you trust:** `describe_raster(path)["has_crs"]`. If it is `False`, you cannot make a
geospatial claim.

---

## 3. `uint16` arithmetic wraps around silently

**The trap.** Satellite bands are stored as `uint16` (unsigned 16-bit integers). Subtracting a larger
value from a smaller one cannot go negative — it wraps to a huge positive number.

**What it looks like.** `1200 - 1600` returns **`65136`**. Your vegetation index comes out strongly
positive over water. No warning, no exception.

**The evidence.** Reproduced deliberately in `notebooks/00_environment_smoke.ipynb`:
`uint16(1200) - uint16(1600) == 65136 == 2**16 - 400`. Pinned by a test in `tests/test_indices.py`.

**Do instead.** Cast to `float32` **before** any arithmetic. Every function in `remsense.indices` and
`remsense.changedet` does this on entry. If you write new numeric code here, do the same on line one.

---

## 4. `0/0` must be NaN, never 0.0

**The trap.** A normalized difference `(a-b)/(a+b)` is undefined when both bands are zero. Returning
`0.0` seems harmless.

**What it looks like.** It is *not* harmless, because `0.0` is a **legitimate index value** — it means
"the two bands are equal." So an invalid pixel becomes indistinguishable from a real measurement, and
every downstream mean, histogram and threshold silently absorbs it.

**The evidence.** `notebooks/02_spectral_indices.ipynb` demonstrates the distinction on a 3x3 toy:
cell `[1,1]` is a real `0.0` (bands equal), cell `[2,2]` is `NaN` (both bands zero). If both returned
`0.0` they could not be told apart.

**Do instead.** Return `NaN` and let it propagate visibly. NaN has three useful properties here:
`np.mean` over it returns NaN (the corruption is *loud*), `np.nanmean` excludes it by name, and NaN
compares `False` against any threshold so invalid pixels are never falsely flagged.

---

## 5. Never report `accuracy`

**The trap.** Accuracy is the metric everyone understands, so it is the one you reach for.

**What it looks like.** At OSCD's measured **3.22%** change rate, a detector that predicts "nothing
ever changed" scores **96.8% accuracy** — while having **0% recall and 0.0 IoU**. It found nothing.

**The evidence.** VERIFIED in `notebooks/04_change_detection_baselines.ipynb` and pinned by
`tests/test_metrics.py::test_do_nothing_detector_scores_high_accuracy_and_zero_iou`.

**Do instead.** Report **precision, recall, F1 and IoU** — F1 and IoU both exclude true negatives,
which is precisely why they are immune. The function in this codebase is deliberately named
`accuracy_diagnostic_only` so that quoting it looks wrong in a diff.

**Also report precision and recall separately, not just F1.** They fail in opposite directions and the
distinction is operationally significant: high precision with low recall means "what I found is
probably real but I missed a lot," which is a completely different situation from the reverse.

---

## 6. A test that cannot fire is not evidence of absence

**The trap.** I wrote a cloud-detection heuristic: flag pixels that are **bright** (high mean
reflectance) **and flat** (low standard deviation across the 13 bands), because cloud has no absorption
features.

**What it looks like.** It reported **0.000% cloud in all 24 cities**. Which reads as "there is no
cloud in this dataset" and actually means "this threshold is unreachable by construction."

**Why.** The flatness was computed across **all 13 bands** — including B10 at ~0.0015 reflectance while
surface bands sit at 0.1-0.3. That gap makes the standard deviation large for **every** pixel, so the
"flat" condition could never be satisfied by anything.

**And then it got worse.** Restricting flatness to the 10 surface bands made it fire — and its top hits
were **dubai (11.9%), abudhabi (7.1%), lasvegas (0.9%)**: arid cities, where the *ground* is bright and
spectrally flat. It was finding **sand**.

**Do instead.** Two lessons, both general:
1. **Assert that your test fires somewhere** before believing a negative result. There is a literal
   `assert n_detected > 0` in that notebook now.
2. **Interpret a ranking against itself.** The result was left in the notebook with the desert
   confound stated, and the ranking is **not carried forward anywhere.** Cloud masking in this repo is
   *unsolved and abandoned*, not solved.

---

## 7. A threshold is a parameter fitted to a change rate

**The trap.** You tune a detection threshold on your training data and apply it to new data. Normal
practice, and here it silently costs about a quarter of your achievable performance.

**What it looks like.** F1 drops on the test set and you conclude the method generalises poorly. The
method is fine; the *threshold* did not transfer.

**The evidence.** The train split averages **2.30%** changed pixels; the test split averages **5.17%**
(a 2.25x shift, because OSCD splits by city and cities build at different rates). A threshold tuned to
flag the top 2.5% of pixels therefore flags **roughly half** the pixels it should on test. Signature:
**precision 0.394 against recall 0.217** — textbook under-firing. Measured cost: **24.2% of achievable
F1**, computed against a per-pair oracle ceiling.

**Do instead.** Tune a **percentile**, not an absolute cutoff (score units differ wildly between
methods). Report the honest transferred number **and** the oracle ceiling, so the gap is visible.

**Making the threshold adaptive per scene was ablation A3, and it did not work** — see E012. Under an
honest selection protocol it recovered **0%** of the loss, for the reason in landmine 15. The loss is
real and still unrecovered; knowing a scene's true change rate would reach 98.2% of the ceiling, so
the open problem is specifically **calibrated label-free change-rate prediction**.

**E020 then did the literature's version of this properly and it still did not work, for a different
reason than expected.** Adjusted Count and Median Sweep (Forman 2006/2008) improve *rate* accuracy
1.24x over A3's regression and reach test F1 0.26659 — but under the same select-on-train protocol the
non-adaptive prior wins on train (rate MAE 0.00937 vs 0.02172), so the protocol declines the adaptive
estimator again and 0.26659 is a hindsight number. **The binding constraint is not the estimator, it
is the validation split** (landmine 15). Two further specifics worth carrying: a **per-scene
percentile cannot support any of these methods** — it flags a constant fraction by construction, so
its count carries no prevalence information (measured span 2.7e-05) — and the class-conditional
transfer that all of them assume holds for unchanged pixels once the score is scale-normalised (fpr
spread 1.54x) but **fails for changed pixels** (tpr spread 4.81x).

---

## 8. Never split pixels or tiles randomly

**The trap.** You have 2,652 tiles. Shuffling them into train/validation looks like standard practice.

**What it looks like.** Excellent validation scores that mean nothing.

**Why.** Change is spatially clumped. We measured `P(neighbour changed | changed)` at **0.765 to
0.933** against base rates of 0.3-3.8% — an autocorrelation **lift of 24x to 270x**. So a validation
tile's immediate neighbours are in the training set, carrying nearly the same label *and* nearly the
same pixel values. The model does not have to generalise; it can look up the answer next door.

**Worse with overlap.** At stride 48 on 96-pixel tiles, adjacent tiles **literally share pixels**. A
random tile split puts *the same pixels* on both sides.

**Do instead.** Split by whole **pair / city**. `remsense.tiling.split_tiles_by_pair()` exists solely
to make this hard to get wrong, and there is an assertion in `notebooks/05` that no city appears in two
splits.

---

## 9. The 5 failing tests are supposed to fail

**The trap.** You run `pytest`, see `5 xfailed`, assume something is broken, and "fix" it.

**What they are.** Five tests deliberately assert **wrong** behaviour, marked
`@pytest.mark.xfail(strict=True)`:

| test | asserts the WRONG claim that... |
|---|---|
| `test_deliberately_wrong_zero_over_zero_returns_zero` | `0/0` returns `0.0` (it returns NaN — landmine 4) |
| `test_deliberately_wrong_uint16_wraps` | uint16 wraps in our code (it does not — landmine 3) |
| `test_deliberately_wrong_precision_is_zero_when_nothing_predicted` | precision is 0.0 when nothing fired (it is NaN) |
| `test_deliberately_wrong_accuracy_is_low_for_useless_detector` | accuracy is low for a useless detector (it is 0.968 — landmine 5) |
| `test_deliberately_wrong_log_ratio_cancels_multiplicative_nuisance` | a multiplicative nuisance cancels to 0 in a log ratio (it becomes a constant) |

**Why they exist.** `strict=True` means if one ever **passes**, the suite **fails**. So each is a
tripwire: if someone regresses the code to the dangerous behaviour, CI screams. They also prove the
suite can tell right from wrong rather than passing vacuously.

**Do instead.** Leave them. To see them fail red on purpose:
`pytest tests/ --runxfail -k deliberately` → 5 failed, with real assertion output.

---

## 10. "Seed 0" is not a portable label

**The trap.** You set `torch.manual_seed(0)`, so results should reproduce.

**What it looks like.** `notebooks/05` and `scripts/run_ablations.py` use the same nominal seed 0 and
the same hyperparameters, and get **F1 0.3576 vs 0.3901**. Same seed, different answer.

**Why: the RNG stream is consumed differently.** `notebooks/05` runs a Siamese-symmetry probe
(`model(probe1, probe2)`) *before* training, which draws from the seeded generator. Identical seeds
therefore do **not** imply identical weight initialisation or batch order across two programs. This
cause is sufficient on its own and fully explains 0.3576 vs 0.3901.

> **Amended 2026-07-29 for `RD-20260729-09`.** This entry used to give a second cause — "MPS kernels
> are not guaranteed deterministic" — and that was an unfalsifiable hedge which this project's own
> artifacts contradict. `run_ablations.py` and `remsense.experiment` are **two independently written
> implementations** of the same pipeline (the former does not import the latter), and they produce
> 10-band test F1 of `0.40844 / 0.44714 / 0.45542 / 0.41537` — **identical to five decimal places on
> all four seeds** (`07_ablation_record.json` vs `11_r3_offset_record.json:/f1/arm_a_uncorrected`).
>
> **Stated with its proper caveat:** determinism was *observed* on this machine, this torch build and
> this workload. It is not proven in general, and MPS makes no such guarantee. But it is a stronger
> reproducibility claim than the project was making, so it is worth stating: two independent
> implementations agreed exactly.
>
> **Practical consequence.** `11_r3_offset_record.json:/methodology/both_arms_same_script` argues that
> "seeds are not portable across scripts here, so pairing against numbers from another program is
> unsound." On this evidence that was over-cautious, and the ~12 minutes spent recomputing arm A were
> unnecessary. **Future paired experiments may pair against a stored arm**, which roughly halves their
> cost — but re-verify the agreement on any new arm before relying on it.

**Do instead.** Reproduce the **distribution**, not the value. Report multi-seed mean and spread. And
be aware the seed-to-seed range here (0.066 F1) is roughly **half** the model's entire improvement over
baseline — so any single-run figure is close to meaningless. Landmine 16 makes that a rule.

---

## 11. Shape mismatches that broadcast instead of erroring

**The trap.** torchgeo returns OSCD masks as `(1, H, W)` — a leading length-1 time axis. Your
prediction is `(H, W)`. numpy will happily broadcast those.

**What it looks like.** Plausible confusion-matrix counts that are wrong.

**The evidence.** This actually happened while building `notebooks/05` — and was caught immediately
because `remsense.metrics.confusion_matrix` **raises** on shape mismatch rather than broadcasting. The
error message even names this specific case.

**Do instead.** Keep that guard. It is not defensive clutter — it is the only reason that bug took
seconds rather than hours. Squeeze explicitly: `mask.numpy()[:, 0]`.

---

## 12. Tile-stack metrics are not comparable to whole-image metrics

**The trap.** Your model predicts on tiles. You compute metrics over the stack of tiles. Reasonable —
and it silently changes what you are measuring.

**Why.** At stride 48 on 96-pixel tiles, an **interior pixel appears in about 4 tiles** while a corner
pixel appears in 1. Metrics over the stack therefore weight interior pixels ~4x. That number is not
comparable to a baseline computed on whole images.

**The evidence.** `notebooks/05` initially did this. Had it shipped, the headline classical-vs-learned
comparison would have been **invalid** — different quantities being compared.

**Do instead.** Stitch predictions back onto each pair's full canvas, averaging where tiles overlap,
then compute metrics on the whole image. There is an assertion that every pixel is covered at least
once. Bonus: the averaging is a mild ensemble and slightly *improves* results.

---

## 13. Otsu thresholding fails under class imbalance

**The trap.** Otsu's method automatically picks a threshold, so it looks like the principled choice
over a hand-picked number.

**Why it fails here.** Otsu assumes the histogram is **bimodal** — two overlapping humps. At a 3.22%
change rate, the "changed" hump is a barely visible bump on the shoulder of a huge "unchanged" peak.
Otsu puts its cut **inside the dominant mode**.

**The evidence.** Demonstrated in `remsense.changedet`'s self-check: with a 1% minority, Otsu's cut
lands at **10.21 — inside a mode centred on 10** — while the 99th percentile gives 19.41. Pinned by
`tests/test_changedet.py::test_otsu_fails_under_heavy_class_imbalance`, which **asserts the failure**
so that an accidental "fix" would be noticed.

**A subtlety worth knowing.** Otsu nonetheless *beat* the tuned threshold on our test split — not
because it is better, but because it adapts per-scene and therefore does not carry the stale change
rate from the train split (landmine 7). The lesson is not "use Otsu."

---

## 14. Publishing a number you did not measure

**The trap.** You want context, so you write "published methods reach F1 ~0.5 on OSCD."

**Why not.** **No published benchmark figure was ever fetched into this repository.** Any such number
would be fabricated from memory, and fabricated citations are the single worst failure mode of an
unattended research run.

**The convention, and its update.** For most of this project's life, published OSCD results were
*believed* substantially better and that belief was labelled **UNVERIFIED** with no figure quoted. As
of E019 the figure has been **fetched and is VERIFIED**: F1 57.92 (Daudt et al., ICIP 2018, 13 bands,
same 14/10 split). The rule never changed -- do not quote what you have not fetched -- but the rule had
hardened into never fetching, and a belief asserted five times across five documents went unchecked for
want of one download. **"UNVERIFIED" is for claims that are costly to check, not a licence to leave
cheap ones open.** If you catch yourself repeating an UNVERIFIED comparative belief, price the check.

**Do instead.** If you need the comparison, fetch two or three real numbers with citations and label
them VERIFIED. Until then, this project's numbers are comparable **only to each other**.

---

## 15. Under a base-rate shift, picking a strategy on train picks the wrong one

**The trap.** You have several candidate methods. You compare them on train, pick the winner, and
report it on test. This is the correct protocol — never choose using the test split — and here it
selects the **worst** of the candidates.

**What it looks like.** Your adaptive method loses to the simple baseline in development, so you drop
it. It would have won by 12% relative on test.

**The evidence (E012).** Four label-free thresholding strategies, train F1 against test F1:

| strategy | train F1 | test F1 |
|---|---|---|
| `fixed_train_percentile` | **0.2545** (best on train) | 0.2371 |
| `otsu` | **0.1713** (worst on train) | **0.2655** (best on test) |
| `mad_kappa` | 0.2499 | 0.2593 |
| `predicted_rate` | 0.2503 | 0.2138 |

The ordering is close to inverted. Cause: train pools to 2.30% changed and test to 5.17% (landmine 7).
A strategy carrying a base-rate prior is rewarded in-distribution and punished out of it; a per-scene
adaptive strategy pays a small in-distribution cost to be robust.

**Why this is not solved by "just pick Otsu".** Choosing Otsu *because* it wins on test is choosing
with the test split, which is the thing the protocol forbids. E012 reports both readings and claims
only the honest one (0% recovered). The hindsight number is contrast, not a result.

**Do instead.** When train and test differ in base rate, a single train/test comparison cannot select
a strategy. Select under a shift that mimics the real one — hold out **train cities grouped by change
rate** so the validation split is deliberately shifted relative to the fitting split. And report the
train-versus-test ranking table, because a reversal is diagnostic information, not noise to hide.

**Third firing, E020, and it is the one that settles what this landmine costs.** Adjusted Count and
Median Sweep from the quantification literature were implemented specifically to beat E012's
regression, and on rate accuracy they do (MAE 0.02466 vs 0.03048) with test F1 0.26659, 85.0% of the
ceiling. Leave-one-city-out on train nonetheless prefers the **non-adaptive** prior — rate MAE
**0.00937** against Median Sweep's **0.02172** — for the same structural reason: a held-out *train*
city is drawn from the 2.30% distribution the prior already carries, so adaptivity there can only add
variance. So the protocol declined it, exactly as it declined otsu.

**The lesson is not "the estimators were not good enough".** Three separate attempts have now been
refused by this gate, and the third was a textbook method with 25 years of literature behind it, an
analytic variance bound, and a 1.24x measured improvement. **The gate itself is the binding
constraint.** Any further work on this loss should fix the validation split *first* — a split whose
base rate matches test — because until it does, a better adaptive strategy cannot be selected even
when it is genuinely better. Cost so far: three findings that had to be reported as hindsight numbers.

---

## 16. A number is not a fact until it names its arm — and summaries go stale silently

**The trap.** You measure something carefully, on one configuration, and record it with an honest
caveat naming that configuration. Then you quote the number in a summary document, and the caveat does
not come with it. Nothing is fabricated at any step and the conclusion still ends up wrong.

**What it looks like.** Every document agrees, so nothing looks broken. The experiment log carries the
caveat; the README carries the number. A reader gets a claim about "the detector" that was only ever
true of one restart of a configuration that is no longer the headline.

**The evidence (`RD-20260729-01`).** E011 measured AUC 0.8475 on notebook 05's checkpoint — 13 bands,
**one seed** — and concluded "nearly all of the measured advantage is threshold placement." Its own
closing paragraph said the number was single-seed and not the headline arm, and
`10_learned_auc_record.json:/caveat` said so too. That caveat reached no summary table. Meanwhile
`11_r3_offset_record.json` arm A already held a **4-seed** AUC of 0.90846, which improves on 9 of 10
test cities (p = 0.0215) and points the opposite way. Three documents carried the withdrawn claim for
as long as it took an outside reviewer to read the JSON.

**Why the usual defence failed.** Deliberate documentation redundancy — the same knowledge in
narrative, table, notebook and spreadsheet form — only catches errors *if the copies get reconciled*.
Unreconciled, redundancy multiplies an error instead of catching it. The `READ_ACROSS.md` register
existed precisely to prevent this and closed the finding anyway (see its closing protocol).

**Do instead.**

- **Every reported number states its arm and its seed count**, in the sentence or the table cell.
  "F1 0.378" is not a fact; "F1 0.378, 13 bands, 4 seeds, `07_ablation_record.json`" is.
- **Single-seed numbers are narrative, not results.** Notebook 05 is the pedagogical spine and should
  stay; its 0.3576 / 1.51x / 0.8475 must not appear as a *result* anywhere. A1 measured the seed range
  at 0.066 F1, so one draw cannot support a conclusion.
- **When a headline number changes, grep it.** Across `README.md`, `SESSION_REPORT.md`, `docs/`, and
  the JSON records. Mechanical, seconds, and it is the step that was missing.
- **Stamp each summary with the highest experiment ID it reflects** — `SESSION_REPORT.md` §2 now
  carries a "last reconciled against" line. It makes staleness visible instead of silent.

**The wider lesson, worth stating separately.** In this review round, **every P0 and nearly every P1
was in the summary layer.** `src/`, the notebooks and the tests were not faulted at all. The care went
where the code was and the errors accumulated where the prose was — so on a long autonomous run, the
summary documents need *more* scrutiny than the machinery, not less. That is the opposite of where
attention naturally goes.

---

## Quick checklist before you commit anything here

- [ ] Cast to `float32` before arithmetic on band data
- [ ] Undefined results are `NaN`, not `0.0`
- [ ] Cities/scenes resolved **by name**, never by index
- [ ] Any geospatial claim checked against `has_crs`
- [ ] No `accuracy` in any reported result
- [ ] Splits are by whole pair/city
- [ ] Metrics computed on whole images, not tile stacks
- [ ] Precision and recall reported separately, not just F1
- [ ] Multi-seed if you are quoting a model number
- [ ] Every claim labelled VERIFIED or UNVERIFIED
- [ ] Result written to `artifacts/*.json` **and** `docs/EXPERIMENT_LOG.md`
