# DECISIONS — why the code and the research are shaped this way

> **Purpose.** Every non-obvious choice in this repository, with the reason, what was rejected, and
> **what evidence would change it**. Written so that an incoming agent does not "improve" something
> that was already considered and rejected for a measured reason.
>
> Format: **D-nn — decision** · *status* · the reasoning · what was rejected · what would reverse it.
>
> Decisions marked **FORCED** were not choices at all — a measurement removed the alternatives.
> Decisions marked **JUDGEMENT** are genuine calls that could reasonably have gone the other way;
> those are the ones worth revisiting.

---

## Part A — Environment and packaging

### D-01 — Python pinned to 3.12, not the system 3.14 · FORCED
The machine's default is Python 3.14.6. torch/torchgeo wheels for 3.14 were not assumed to exist, and a failed geospatial install is an hour lost. `uv venv --python 3.12` downloads its own
interpreter, so this costs nothing.
**Rejected:** system Python (wheel risk); conda/mamba (the user's usual default, but `uv` is faster and
the brief explicitly permitted it).
**Would reverse if:** torch, torchgeo and rasterio all publish 3.14 wheels.

### D-02 — `uv pip install -e .` (editable install), never `sys.path` · FORCED by policy
A notebook's working directory is `notebooks/`, so `import remsense` cannot resolve without help. The
editable install registers the package with the venv so the same import works in notebooks, scripts and
pytest identically.
**Rejected:** `sys.path.append(...)` and `Path(__file__).parent.parent` chains — both encode a file's
physical position, break in Docker/Lambda/another clone, and duplicate across every notebook.
**Would reverse if:** never. This is a hard project rule. **There is no `sys.path` manipulation
anywhere in this repo.**

### D-03 — `rasterio` rather than raw GDAL bindings · FORCED
`rasterio`'s wheels bundle their own GDAL (VERIFIED: 3.12.1, 59 raster drivers), so no system GDAL is
needed. Raw `gdal` bindings are notoriously painful outside conda.
**Rejected:** `gdal` Python bindings; `xarray`/`rioxarray` (extra abstraction not needed at this scale).

### D-04 — `torchgeo` for dataset loading rather than hand-rolled readers · JUDGEMENT
It verifies MD5 checksums on download and already knows OSCD's awkward layout.
**Cost of this decision, discovered later:** torchgeo reads the **non-georeferenced** `_rect` folders
(see `LANDMINES.md` §2), and its index order is unsorted (§1). Both were worked around rather than
avoided.
**Would reverse if:** the project needed georeferenced output as a primary deliverable — then reading
`imgs_N/` directly with `rasterio` throughout would be cleaner than mixing both.

---

## Part B — Data selection

### D-05 — Two primary datasets: OSCD and LEVIR-CD · JUDGEMENT
They are **complementary rather than redundant**, which was the explicit intent:

| | OSCD | LEVIR-CD |
|---|---|---|
| bands | **13** (multispectral) | 3 (RGB) |
| pairs | 24 | **637** |
| GSD | 10 m | 0.5 m |
| supports | spectral index work | model training |

Only OSCD can support anything spectral; only LEVIR-CD has the volume to train on.
**Rejected:** OSCD100 (its own docstring says "not for benchmarking"); LEVIR-CD+ (adds volume, not
capability); S2Looking (5,000 pairs, and off-nadir robustness is a *different research question*);
WHU-CD (no torchgeo loader — would require a hand-rolled loader against an unverified URL).

### D-06 — Downloading all of LEVIR-CD (2.46 GB / 76 min) then never using it · **JUDGEMENT, and probably wrong**
Recorded honestly because it was the run's weakest resource decision. It was acquired as a primary
dataset, then no experiment used it: OSCD's 13 bands were required for the spectral notebooks, and
there was not time for a second training pipeline.
**Mitigating:** it leaves the highest-value follow-up (ablation A4) fully unblocked — it is downloaded,
verified, and split-counted.
**Would reverse if:** doing it again, either acquire it *when* the training experiment is scheduled, or
acquire only `val.zip` (246 MB) for a feasibility check first.

### D-07 — Measure size by HTTP HEAD before downloading anything · FORCED by policy
A 10 GB budget disappears fast. Every archive's `Content-Length` was measured first, and the branch
taken (full / subset / windowed) recorded.
**Consequence:** discovered LEVIR-CD is 2.46 GB *before* committing, and that `LEVIRCD._download()`
cannot fetch a single split.

---

## Part C — Numerical design

### D-08 — All index math casts to `float32` on entry · FORCED
`uint16` subtraction wraps: `1200 - 1600 → 65136`, silently (`LANDMINES.md` §3).
**Rejected:** `float64` (2x memory for no benefit at this precision); casting at the call site (too
easy to forget).

### D-09 — Undefined results return `NaN`, never `0.0` · FORCED
`0.0` is a **legitimate** index value meaning "the bands are equal," so returning it for `0/0` makes
invalid data indistinguishable from valid (`LANDMINES.md` §4).
**Rejected:** returning 0.0; returning a sentinel like -999 (silently poisons min/max); masked arrays
(a heavier abstraction than one NaN needs).

### D-10 — Shape mismatches **raise** rather than broadcast · FORCED
Two bands of different shapes in this domain almost always means two resolutions got mixed by accident,
and numpy would broadcast that into a plausible, wrong image. `(1,H,W)` vs `(H,W)` also occurs
constantly because torchgeo adds a time axis to masks.
**Evidence it was right:** this guard caught a real bug during notebook 05 in seconds
(`LANDMINES.md` §11).

### D-11 — `accuracy` exists only as `accuracy_diagnostic_only` · FORCED
At 3.22% change, a do-nothing detector scores 96.8%. The awkward name is the warning; it makes the
mistake visible in a diff.
**Rejected:** omitting it entirely — the notebooks need it to *demonstrate* the trap.

### D-12 — Otsu implemented from scratch rather than imported · JUDGEMENT
The point is teaching *why* it fails under imbalance, which requires the between-class-variance sweep
to be visible. Then cross-checked against `skimage.filters.threshold_otsu` — agreement to **0.0000**.
**Would reverse if:** this were production code, where importing a maintained implementation is right.

---

## Part D — Experimental methodology

### D-13 — Notebook 03 (EDA) never loads the test split · FORCED by methodology
With a 2.25x change-density shift between splits and only 10 test pairs, exploring them and then
choosing a threshold would be tuning on test with no way to recover the honest number.
**Cost:** statistical power. Every conclusion in that notebook is caveated with n=14.

### D-14 — Thresholds tuned on train, reported on test, with an oracle ceiling alongside · FORCED
The honest number is the transferred one. But reporting *only* it cannot distinguish "the method is
weak" from "the threshold did not transfer" — so the per-pair oracle ceiling is reported as an explicit
**upper bound, never as a result**. The gap between them (24.2%) turned out to be a headline finding.

### D-15 — Percentile thresholds rather than absolute cutoffs · FORCED
Score units differ wildly between scorers (DN sums, log ratios, Euclidean distances). A percentile is
the only quantity that transfers between them.

### D-16 — AUC reported alongside F1/IoU · FORCED by a finding
AUC judges the *score* (threshold-free); F1/IoU judge score **and** threshold. `paris` scores **AUC
0.939 with F1 0.087** — reporting only F1 would have misdiagnosed a good detector with a bad cutoff.

### D-17 — Per-pair spread reported, never just a mean · FORCED
With ~1,192 change objects across 14 pairs, per-pair metrics are noisy. Measured: the baseline's
per-pair F1 std is **±0.150 on a mean of 0.237** — 63% of the mean. Quoting a bare mean would imply
precision that does not exist.

### D-18 — All metrics are pixel-counting, and this is stated everywhere · JUDGEMENT
Pixel metrics are dominated by the few large objects (median object 39 px, max 5,899 px). Object-level
metrics would answer a different and arguably more useful question ("did you find the building?").
**Not done** because it was out of scope for the time available. Recorded as ablation A5.
**Would reverse if:** the audience is operational rather than methodological.

### D-19 — Predictions written down *before* testing · JUDGEMENT, and the best call in the project
10 predictions were pre-registered. Nine held; **one was flatly falsified** (index-space change
detection came last of six, not first). A prediction recorded in advance can be wrong; one written
afterwards cannot. Had `cva_indices` been quietly omitted from the comparison, plausible-but-wrong
reasoning would have survived into the conclusions.

### D-20 — The synthesis notebook re-derives nothing · FORCED by design
`notebooks/06` reads `artifacts/*.json` only. Single source of truth, so the summary cannot silently
disagree with the experiment that produced it.

---

## Part E — Model design

### D-21 — Siamese architecture with shared weights · FORCED by the problem shape
Two images must be *compared*. Weight sharing makes identical ground produce identical features, so
`|A − B|` is zero for unchanged pixels **by construction** rather than by training. Verified
numerically: `|f(A,B) − f(B,A)| ≈ 1e-7`, `f(A,A)` constant. It also halves the parameters, which
matters at 225 parameters per change object.
**Rejected:** stacking 26 channels into a plain U-Net — it would have to *learn* that channels 0 and 13
are the same measurement at different times.

### D-22 — Deliberately small model (269k parameters, base width 24) · FORCED
The effective sample size is **~1,192 change objects**, not 309,000 pixels. More capacity would
memorise faster. Even at this size it overfits: validation AP peaked at **epoch 3 of 24**.
**Would reverse if:** trained on LEVIR-CD's 31,333 change instances (~26x more signal).

### D-23 — Weighted BCE (`pos_weight ≈ 40`) **plus** soft Dice, not either alone · FORCED
At 2.4% positives, plain BCE gives little gradient pressure to find anything. `pos_weight = (1-p)/p`
equalises the class contributions. Dice adds a *region-overlap* objective that is scale-invariant, so a
39-pixel object counts as much as a large one.
**Known side effect:** `pos_weight=40` inflates predicted probabilities, so **0.5 is not a meaningful
threshold** for this model — the tuned value was 0.825.

### D-24 — Best epoch selected on **average precision**, not F1-at-0.5 · FORCED by a mistake
The first version selected on F1 at threshold 0.5, which given D-23 selects on *calibration noise*. In
the prototype this mattered enormously: val F1 was 0.253 at 0.5 versus 0.458 at the tuned threshold.
AP is threshold-free and ignores true negatives (appropriate under imbalance, like IoU).

### D-25 — Splits by whole pair/city, never by tile · FORCED
Autocorrelation lift is **24x-270x**. With overlapping tiles, a random tile split puts *the same
pixels* on both sides (`LANDMINES.md` §8).

### D-26 — Predictions stitched back to whole images before scoring · FORCED
At stride 48 on 96-px tiles, interior pixels appear in ~4 tiles and corners in 1. Tile-stack metrics
weight interiors ~4x and are **not comparable** to the whole-image baselines. Without this the headline
comparison would have been invalid.

### D-27 — Both dates share one set of normalisation statistics · FORCED
Normalising each date separately would remove the very brightness difference between them that carries
the change signal. Asserted in `tiling.py`'s self-check: the between-date difference must *survive*
normalisation.

### D-28 — Normaliser fitted on the fit split only · FORCED
Fitting on train+test lets test statistics influence preprocessing — subtle but real leakage.

---

## Part F — Epistemic policy

### D-29 — Every claim labelled VERIFIED or UNVERIFIED · FORCED by the brief
Not decoration. It is what makes the record trustworthy, and it forced several uncomfortable
admissions: the SAR document is half reading-list; the agent design was never run; four of six index
attributions were never fetched.

### D-30 — **No published benchmark figure is quoted anywhere** · FORCED by the brief
None was fetched, so none appears. Published results on OSCD are *believed* better; that belief is
labelled UNVERIFIED with **no number attached** (`LANDMINES.md` §14).
**Would reverse if:** someone fetches 2-3 real numbers with citations and labels them.

### D-31 — Index formula attributions stated as UNVERIFIED where unfetched · JUDGEMENT
NDVI and NBR were fetched and verified. NDWI/MNDWI/NDBI/BSI use standard formulas whose papers could
**not** be fetched (the sentinel-hub index is keyed by opaque numeric IDs with no extractable name
mapping). I stopped rather than pad the file with plausible citations.
**Compensating decision:** validate all six **empirically** against measured cluster spectra instead.
For "does this formula separate what it claims," data beats citation anyway.

### D-32 — Failed and abandoned work is kept, not deleted · JUDGEMENT
The cloud heuristic that never fired, then found sand, is still in notebook 01 with its confound
stated. The falsified index prediction is still in notebook 04. An experiment log containing only
successes is a sales document.

---

## Part G — Open judgement calls (deliberately left for the human)

These are **not** oversights. Each could reasonably go either way and the choice has consequences.

### D-33 — Which BSI variant to standardise on · **UNRESOLVED**
The BSI formula genuinely differs between publications. The variant used is recorded explicitly in
`INDEX_SPECS`, but if this project's BSI is ever compared to an external number, the variants must
match first.

### D-34 — Whether to mask the border strip · **UNRESOLVED**
DN==0 pixels are **82.85% border-concentrated** cropping artefacts, so masking a thin border would be
defensible. But OSCD declares `nodata=None`, so masking **imposes an interpretation** on the data. Left
untouched and flagged. If masked later, every affected metric must be recomputed.

### D-35 — Spending the final compute budget on rigour rather than breadth · JUDGEMENT
The last ~25 minutes of GPU time went to **checking existing claims** (multi-seed stability, band
ablation) rather than adding capability (a SAM experiment, a LangGraph skeleton). That reflects the
epistemics instruction — and it immediately paid off by revising a number already published in the
README. But it is a real trade-off, and a reader wanting breadth would have chosen differently.

---

## How to add to this file

One entry per decision, numbered sequentially. Include **what would reverse it** — a decision without
a falsification condition is a preference, not a decision. If you reverse an existing one, do not
delete it: mark it superseded and say which measurement changed your mind.
