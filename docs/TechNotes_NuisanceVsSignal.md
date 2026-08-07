# TechNotes — the nuisance-versus-signal problem, and how we got around it

*Working notes. Written the way we actually worked through it, in order, including the wrong turns.
Rough math kept in. If you want the polished version, read `notebooks/03_exploratory_analysis.ipynb`;
if you want to know how we got there, read this.*

---

### The thing we kept running into

We started with the obvious idea: subtract one image from the other, threshold the difference, done.
And it sort of worked — on some pairs. On others it produced garbage, and we could not initially see
why one city behaved and another did not.

So we stopped writing detectors and went to measure the data instead.

**The measurement that changed the project.** Take only the pixels the ground truth says are
**unchanged**. Nothing happened on those pixels. So whatever difference remains between the two dates
on those pixels is, by definition, **not change**. It is noise floor.

```
   |T2 - T1|  =  real change  +  nuisance
                 (want)          (sun angle, season, haze, cloud, atmosphere)
```

Ran it per city on band B08 (near-infrared), median over unchanged pixels only:

```
   pair          T1 med   T2 med   offset   |d|unch  |d|chg   ratio
   paris            947     1177     +230      216     728     3.37
   mumbai          1616     1657      +41      167     361     2.16
   abudhabi        3105     3280     +175      311     601     1.93
   nantes          1696     1487     -209      216     517     2.39
   bercy            896     1505     +609      569     701     1.23
   pisa            2682     2028     -654      628     628     1.00   <-- !!
   saclay_e        1748     2354     +606      595     497     0.84   <-- !!!
   cupertino       1737     1717      -20      148     602     4.07
```

That `ratio` column is median |difference| on changed pixels divided by the same on unchanged pixels.
Read it as a feasibility test:

- **4.0** — changed pixels differ 4x more than unchanged ones. Easy.
- **2.0** — real but modest margin. Workable.
- **1.0** — changed and unchanged are **identical in this metric**. Impossible, not just hard.
- **0.8** — changed pixels differ **less** than unchanged ones. Worse than useless.

**pisa sits at exactly 1.00 and saclay_e at 0.84.** There is no threshold you can place on that
histogram. The data does not contain the signal in that representation.

And look at the offset column for those two: **-654 and +606**, the two largest magnitudes in the set.
That was the moment it became obvious this was one phenomenon, not a collection of unlucky cities.

---

### Quantifying it properly — we needed a threshold-free number

The ratio-of-medians was a good smell test but it is not a real metric. We wanted "how well does this
score rank changed above unchanged", independent of where you cut. That is AUC.

Then the interpretation got interesting:

```
   pair          AUC_raw
   cupertino       0.825
   paris           0.787
   beirut          0.734
   ...
   pisa            0.508   <- coin flip
   saclay_e        0.462   <- BELOW 0.5
```

**saclay_e at 0.462 is the important one.** Below 0.5 does not mean "very bad." It means the score is
**actively misleading** — an unchanged pixel is *more* likely to show a big difference than a changed
one. Invert its decisions and it would do better.

How does that even happen? If the whole scene got brighter by ~600 DN, every pixel has a large
|T2-T1|. Now suppose the changed pixels happen to be surfaces whose brightness moved *less* than the
scene-wide shift — bare ground becoming a roof of similar reflectance, say. Then the unchanged
vegetation swung by more than the changed construction did, and the ranking flips.

That is not a data error. That is what a nuisance variable dominating a signal looks like.

**Mean AUC across all 14 pairs: 0.660.** Which sounds like "it kind of works" and is really "it works
on the easy half."

---

### Fix 1 — subtract the offset. But we nearly cheated.

Obvious move: measure the shift, remove it.

```python
offset = median(T2) - median(T1)
score  = abs((T2 - offset) - T1)
```

We wrote the first version using **only the ground-truth-unchanged pixels** to compute the offset,
because that is the "correct" estimate. It worked nicely — mean AUC 0.660 → 0.714.

Then we caught ourselves. **That estimate needs the answer key.** On real unlabelled imagery you do
not have one. Any improvement measured that way is leakage: it would evaporate in deployment and we
would have published a number that could not be reproduced in practice.

So we asked whether the label-free version — median over **all** pixels, ignoring labels — was as
good. And there was a reason to think it might be: change is only **3.22%** of pixels, and a median is
robust to a 3% minority.

Checked it rather than assumed it:

```
   pair          oracle    blind    diff
   paris           +230     +230     0.0
   mumbai           +41      +38    -3.0
   pisa            -654     -652    +2.0
   saclay_e        +606     +601    -5.0
   ...
   max |blind - oracle| = 23.0 DN
   correlation          = 0.999822
```

**23 DN of disagreement, out of a 36,000 range, correlation 0.9998.** The blind estimate is
essentially the oracle estimate. So the correction is legitimate, and the improvement is real rather
than an artefact of peeking.

This is now `remsense.changedet.estimate_radiometric_offset()`, and its docstring records the
validation because otherwise someone will look at it in six months and reasonably assume it cheats.

---

### Fix 2 — stop throwing away 12 of 13 bands

Second obvious move. We were differencing **one** band. A new building changes reflectance across the
whole spectrum.

Standard way to combine them is Change Vector Analysis, which has an intimidating name and is
Pythagoras:

```
   magnitude = sqrt( sum over bands of (band_at_T2 - band_at_T1)^2 )
```

Stacked up, measured separately and together:

| detector | mean AUC | gain | pairs at/below chance |
|---|---|---|---|
| 1 band, raw | 0.6596 | — | **2 of 14** |
| 1 band, offset-corrected | 0.7133 | +0.054 | — |
| 13-band CVA, raw | 0.7652 | +0.106 | — |
| **13-band CVA, offset-corrected** | **0.8303** | **+0.171** | **0 of 14** |

The number we actually care about is the last column. **Mean AUC is a soft measure — a mean can
improve while the worst cases stay broken.** Both hopeless pairs got rescued: pisa 0.508 → 0.679,
saclay_e 0.462 → 0.634. Still the worst two, but no longer worse-than-random.

And both fixes are **free**: no labels, no extra data, about six lines of numpy.

---

### The bit we did not expect — the offset *predicts* failure

Staring at the two tables it was hard to miss: the pairs with big |offset| were the pairs with bad
AUC. So we correlated them.

```
   |offset| vs naive AUC:   Pearson r = -0.7976   (p = 0.000632)
                            Spearman rho = -0.7407 (p = 0.002445)
   |offset| vs corrected:   Pearson r = -0.6046   (p = 0.022)
```

Both Pearson and Spearman agree, so it is not one outlier drawing a straight line through nothing.

**Why this is more useful than it first looks.** `|median(T2) - median(T1)|` costs nothing, needs **no
labels**, and can be computed on a brand-new unlabelled pair. So it is a genuine **pre-flight check**:
compute it, and you know in advance whether a differencing detector is going to embarrass you on that
scene. We do not have many honest confidence signals that require no ground truth.

It also *diagnoses* rather than merely describing. It says the failure is nuisance variation, not some
inadequacy of subtraction — which is what makes the fix principled instead of a guess.

**Careful about the sample size though.** n = 14 **pairs**, not 14 × 400,000 pixels. The pair is the
unit of observation because that is the level at which the offset varies. We nearly computed this over
pixels, which would have inflated significance enormously and been flatly wrong — pixels inside one
image are heavily autocorrelated (we measured lift of 24-270x later, which confirms it). A p-value on
14 points is suggestive, not decisive.

And it is correlation. A plausible confound we did **not** test: pairs with big offsets may simply
have larger seasonal gaps, and season could independently affect how visible construction is. Each
city ships a `dates.txt`, so that is a cheap experiment somebody should run.

---

### It reproduced later, which is the part that makes us believe it

Notebook 04 was written separately, with its own pipeline, and measured the same relationship on the
offset-corrected variant: **r = -0.592**. Notebook 03 had measured **-0.605** for the same variant.

Two independently written code paths landing within 0.013 of each other is worth more than either
number alone.

But note what did **not** reproduce: |offset| vs **F1** came out at r = -0.429, **p = 0.126 — not
significant**. Instead F1 tracked the pair's **change rate** (r = +0.580, p = 0.030).

Which makes sense once you see it. |offset| predicts **score quality** — that is what it was derived
from. F1 depends on the score *and* the threshold, and the threshold's suitability depends on how much
change the scene actually contains, a completely different variable. So notebook 03 predicted score
quality and was right about score quality, and we explicitly declined to credit it with predicting F1.

The sharpest illustration is `paris`: **AUC 0.939, F1 0.087**. Excellent ranking, cutoff catastrophically
wrong for a city where only 0.29% of pixels changed.

---

### What we would do next on this thread

1. **Test the seasonal-gap confound.** `dates.txt` per city, correlate |offset| against day-of-year
   difference. Cheap, and it is the most obvious alternative explanation.
2. **Spatially varying offset.** Our correction is one scalar per band per pair. Real illumination
   differences vary *across* a scene — partial cloud, terrain shadow. A pair could have zero global
   offset and severe local ones. A tile-wise estimate would test whether that matters.
3. **Do brightness-invariant indices beat offset-corrected raw bands?** Indices cancel brightness *by
   construction*, so in principle they should need no correction at all.

**Update on point 3, and it is the interesting one: we tested it and we were wrong.** Index-space
change detection came **last** of six scorers, with an AUC deficit of 0.104. Because the deficit shows
up in AUC — threshold-free — it is a real information deficit, not a thresholding artefact. Best guess
(untested) is that normalized differences throw away *absolute magnitude*, and for new concrete the
magnitude **is** the signal. Brightness invariance is a virtue when brightness is nuisance and a
liability when brightness is signal.

That one still bothers us. It was derived from two separately verified facts and it was still wrong.

---

### Addendum, 2026-07-29 — this thread's central claim did not survive an out-of-sample test

Everything above is a **fitting** correlation. Every figure in this document -- -0.7976 for the naive
scorer, -0.605 for the corrected variant, and the -0.592 reproduction in notebook 04 -- was measured on
the same pairs the relationship was read off. That is in-sample, and in-sample correlations flatter.

The reproduction across two independently written pipelines, which this document calls "the strongest
evidence in this whole thread", reproduced a fitting correlation twice. It confirms the arithmetic was
right both times. It says nothing about whether the relationship generalises, and we treated it as if
it did.

**E016 fitted |offset| on the 14 train pairs and predicted the 10 held-out test pairs. Held-out R2 was
-0.0295** -- worse than predicting the mean -- with rank correlation +0.042 (p = 0.907). Adding the
orthogonal seasonal-misalignment axis helps (R2 +0.0835, rho +0.297) but not nearly enough.

So the pre-flight check, as a *check*, does not work. What survives is the **correction**: subtracting
the offset still lifts mean AUC 0.660 -> 0.830, is still label-free, and E013 showed the learned encoder
internalises it. Measuring the noise floor was still the right move. Predicting which scenes would be
hard from that measurement is the part that failed, and the failure was invisible for as long as nobody
fitted on one split and tested on another.

### Practical takeaways, for whoever picks this up

- **Measure the noise floor before you build the detector.** One afternoon of measuring the offset
  explained more than any amount of algorithm tuning would have.
- **Check whether your clever estimate needs the answer key.** Ours did, first time round. The
  blind-vs-oracle comparison took ten minutes and is the only reason the +0.171 is trustworthy.
- **Look at the worst case, not the mean.** "Mean AUC 0.660" hides two pairs where the method is
  worse than a coin flip.
- **Get the unit of observation right.** n=14 pairs, not n=5,000,000 pixels. Pixels inside an image
  are not independent observations and treating them as such would have manufactured significance.
- **Reproduce in separately written code.** -0.605 and -0.592 from two pipelines is the strongest
  evidence in this whole thread.
