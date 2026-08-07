# Experiment log

Chronological record of every experiment run in this repository, with honest results.

Conventions:
- **VERIFIED** = ran here, output observed and saved. **UNVERIFIED** = not checked here.
- Every number states the data it came from. A metric with no stated subset size is a bug.
- Subset results are never compared to published leaderboard numbers without saying why the
  comparison is invalid.
- **Published OSCD figures are now FETCHED and VERIFIED** (E019, 2026-07-29): Daudt et al., ICIP 2018,
  best F1 **57.92** on 13 bands with the same 14/10 split. Entries E000-E018 were written while this
  was still an UNVERIFIED belief and correctly quoted no number; that convention was right and the
  behaviour it encouraged -- never checking -- was not.

All experiments below were run on 2026-07-28 on an Apple Silicon Mac (Darwin 25.5.0, arm64),
Python 3.12.13, torch 2.13.0 with MPS, in a `uv`-managed virtualenv.

---

## E000 — Environment and failure-mode smoke test

**Notebook:** `notebooks/00_environment_smoke.ipynb`
**Data:** synthetic, 3-band 6x8 array built in code.
**Status:** VERIFIED — executes top-to-bottom, 8/8 assertions passed, 4.2 s runtime.

| Observation | Result |
|---|---|
| GeoTIFF write/read round trip | exact, pixel-identical |
| `uint16` subtraction underflow | reproduced: `1200 - 1600` returned `65136` instead of `-400` |
| Nodata contamination of a mean | 4 invalid pixels out of 48 shifted the NIR mean 8.3% low |
| MPS vs CPU, 512x512 float32 matmul | max abs difference well under the 1e-3 tolerance |
| CUDA availability | False, as expected on Apple Silicon |

**Establishes:** index math must cast to float32 and take an explicit validity mask, because both
failure modes produce plausible wrong numbers with no error raised. MPS is usable as the default
device.

**Does not establish:** anything about real data, dataset sizes, or model quality.

---

## E001 — Dataset survey, acquisition, and dissection

**Notebook:** `notebooks/00_data_landscape.ipynb` · **Dossier:** `docs/dataset_dossier.md`
**Status:** VERIFIED. 0 errors, 7/7 checkpoints, 3 figures.

### Sizes measured by HTTP HEAD before downloading anything

| Archive | Bytes |
|---|---|
| OSCD Images + Train Labels + Test Labels | 512,938,198 (~513 MB) |
| LEVIR-CD train.zip + val.zip + test.zip | 2,464,414,233 (~2.46 GB) |

Both acquired in full and MD5-verified. On disk: OSCD **1,269.6 MB**, LEVIR-CD **4,936.9 MB**
(~6.2 GB total, within the ~10 GB budget). LEVIR-CD took **4,553.9 s (76 min)**, throttled.

### Three prior assumptions corrected by measurement

1. **OSCD is NOT gated behind IEEE DataPort** as accessed via torchgeo 0.9.0 — it downloads from a
   public HuggingFace mirror with pinned MD5s, no registration. Verified by completing the download
   unauthenticated.
2. **All 24 OSCD pairs are labelled**, not 14 (14 train + 10 test).
3. **torchgeo's `LEVIRCD._download()` cannot fetch one split** — it iterates all of `splits`, so
   `split='val'` still pulls 2.46 GB. Found by reading the installed source.

### Key measurements

- OSCD: **14 train + 10 test pairs**, 13 bands, sample shape `(2, 13, H, W)`.
- **23 distinct pair sizes across 24 pairs** — batching requires crop/pad/tile.
- Values are **raw uint16 scaled reflectance, unnormalised**; global range **0 .. 36,017**.
- **Class imbalance: 3.22% of pixels changed** (1 in 31.1), over 9,595,514 labelled pixels.
- **Train/test distribution shift: train pools to 2.30% changed, test to 5.17% — 2.25x.** Five of
  ten test pairs contain more change than *any* of the 14 train pairs. Cause: OSCD splits by city.
- LEVIR-CD official splits, counted from disk: **train 445, val 64, test 128 = 637**, matching the
  official page exactly.

### Defect found and fixed in this notebook

`oscd_train[0]` is **paris**, not the alphabetically-first abudhabi — torchgeo builds its file list
with an unsorted `glob`. An earlier draft narrated `train[0]` as abudhabi while separately opening
abudhabi's files, conflating two cities. Caught because the tensor was 408x390 while abudhabi's
rasters are 785x799. Cities are now resolved by name.

---

## E002 — Imagery foundations: band specs, radiometry, spectral signatures

**Notebook:** `notebooks/01_imagery_foundations.ipynb`
**Status:** VERIFIED. 0 errors, 12/12 checkpoints, 2 figures, ~3.8 s.

### Sources fetched (all HTTP 200, 2026-07-28)

- `https://sentiwiki.copernicus.eu/web/s2-mission` — full 13-band table (centre wavelengths for
  S2A and S2B, bandwidths, resolutions), swath 290 km, revisit 10 d / 5 d constellation.
- `https://sentiwiki.copernicus.eu/web/s2-products` — L1C formula
  `TOA = (DN + RADIO_ADD_OFFSET) / QUANTIFICATION_VALUE`, DN range [1, 2^15-1], DN=0 reserved
  NO_DATA, offset introduced in Processing Baseline 04.00 (2022-01-25).
- `https://docs.sentinel-hub.com/api/latest/data/sentinel-2-l1c/` — `DN = 10000 * REFLECTANCE`.
- **Dead link recorded:** `sentinels.copernicus.eu/.../resolution-and-swath` returns **404**. It is
  the URL commonly cited for this table; nothing here cites it.

### Independent cross-validation (the strongest result in this notebook)

ESA's documented 10/20/60 m band groupings match the OSCD on-disk raster sizes **band for band**,
and the width ratios match the GSD ratios (**1.00 : 2.00 : 5.99**) to within 5%. Two sources with
no opportunity to copy from each other. This upgrades the band table from *cited* to **VERIFIED**.

### Measurements

| Finding | Value |
|---|---|
| OSCD DN range over 249,483,364 values | **0 .. 36,017** vs documented [1, 32767] |
| DN == 0 (ESA reserved NO_DATA) | 7,000 band-values (0.0028%) |
| DN > 32,767 (above spec ceiling) | 5 values |
| DN=0 pixels within 2 px of a border | **82.85%**, in a strip that is 1.21% of the area = **68.6x enrichment** |
| Pairs containing any DN=0 | 20 of 48 city-dates (concentrated in milano, nantes) |
| B10 (cirrus) mean reflectance vs B08 | 0.00154 vs 0.17892 — **0.9% of NIR's signal level** |
| Surface vs atmospheric band spatial contrast | **6.52x** |
| B11 distinct DN values, native -> rectified | 4,799 -> 5,327 |

**Consequence:** `DN / 10000` on OSCD is a reflectance-*like* quantity, not absolute ESA L1C TOA
reflectance. Fine for ratios and models; not for publishing an absolute reflectance.

**Resampling narrowed with evidence:** the distinct-value count *rises*, which nearest-neighbour
duplication cannot cause → **interpolation VERIFIED**. Rectified B11 reaches DN 276 where the
native minimum is 562; bounded kernels (bilinear, area) cannot undershoot, negative-lobe kernels
(cubic, Lanczos) can → **overshooting kernel SUPPORTED, not proven**. Exact kernel UNVERIFIED. An
innocent alternative (rect derived from the original full-res product) is not excluded.

### Spectral signatures, recovered non-circularly

Unsupervised k-means (k=5) on 13-band hongkong reflectance recovered **water, mixed, built-up, and
two vegetation clusters**, spatially coherent. Plotted against true ESA wavelengths, the diagnostic
band gaps that *are* NDVI, NDWI and NDBI are visible **before any index is defined**. The clustering
was done first specifically so notebook 02's indices could be validated against structure that was
demonstrably already in the data — selecting pixels by index and then claiming they justify the
index would prove nothing.

### Two tests that were broken, and one that measured the wrong thing

1. **The nodata border test was statistically vacuous** in its first version: it stopped at the
   first city containing any zero — beihai, which has exactly **one** — and concluded the hypothesis
   failed from n=1. Fixed by pooling over all 48 city-dates.
2. **The cloud-flatness test could never fire.** Flatness was computed across all 13 bands, but B10
   sits near 0.0015 while surface bands sit at 0.1-0.3, so the spread is large for *every* pixel. It
   reported 0.000% for all 24 cities — which reads as "no cloud" and means "unreachable threshold."
   Fixed by restricting flatness to the 10 surface bands, with an assertion that the test fires.
3. **The repaired test then measured the wrong thing.** Its top hits are **dubai (11.9%), abudhabi
   (7.1%), lasvegas (0.9%)** — arid cities, where the *ground* is bright and spectrally flat. The
   fractions are VERIFIED; reading them as cloud is **UNVERIFIED and doubtful**. The ranking is not
   carried forward.

---

## E003 — Spectral indices implemented and empirically validated

**Notebook:** `notebooks/02_spectral_indices.ipynb` · **Module:** `src/remsense/indices.py`
**Status:** VERIFIED. 0 errors, 10/10 checkpoints, 2 figures, ~3.2 s.

### Formula provenance — the honest position

- **VERIFIED by fetching:** NDVI `(B08-B04)/(B08+B04)` (indexdatabase.de rsindex_id=58, attributing
  to Rouse et al. 1973; Sentinel Hub `id_58.js`). NBR `(B08-B12)/(B08+B12)` (Sentinel Hub
  `id_53.js`).
- **UNVERIFIED attribution:** NDWI, MNDWI, NDBI, BSI. Formulas are the standard ones but the
  originating papers were not fetched. I attempted to and stopped: the sentinel-hub index listing is
  keyed by opaque numeric IDs with no extractable name mapping. Recorded as a bounded failure rather
  than padded with plausible citations.
- **BSI's formula genuinely varies between publications.** The exact variant used is written into
  `INDEX_SPECS` so a reader can see what was computed rather than trusting the acronym.

### Both defining properties of a normalized difference, verified numerically

- **Bounded in [-1, 1]** over 100,000 random non-negative band pairs.
- **Brightness invariant** to <1e-6 across scale factors 0.1x to 1000x.

### Empirical validation against E002's clusters — 6 pass, 0 fail

Margins (lowest expected-high surface minus highest expected-low surface):

| index | margin |
|---|---|
| MNDWI | +0.609 |
| NDWI | +0.416 |
| NDVI | +0.352 |
| NDBI | +0.275 |
| BSI | +0.265 |
| NBR | +0.161 |

**Two of those passes should not be over-read:**
- **NBR passed for the wrong reason.** On an unburned urban scene it behaves like a weaker NDVI. It
  is designed to be *differenced across a fire*, and OSCD is urban change. Reported as
  **implemented but not validated for its actual purpose.**
- **BSI and NDBI are not independently validated** — near-identical margins because E002's
  clustering produced one merged `built-up / bare` class, so both were tested against the same
  target.

**MNDWI's design rationale held:** water-to-built-up separation **NDWI +0.416 vs MNDWI +0.665 =
1.60x better**. Caveat: compares cluster *means*, which understate within-class spread, so
indicative rather than a benchmark.

### The mixed-resolution cost, measured

NDBI computed two ways on hongkong — Option A upsampling B11 to 10 m (as OSCD's `_rect` files do)
versus Option B downsampling B08 to 20 m — compared on a common 20 m grid (347x270):

| statistic | abs NDBI difference | % of NDBI's 1.0394 span |
|---|---|---|
| mean | 0.00919 | 0.88% |
| median | 0.00493 | 0.47% |
| p90 | 0.02206 | 2.1% |
| p99 | 0.06285 | 6.0% |
| **worst pixel** | **0.25861** | **24.9%** |

And the error is **3.5x larger on the 10% highest-gradient pixels** (0.02567) than on flatter ones
(0.00736) — the signature of interpolation error, concentrated exactly at building edges where
change detection operates. A mean of 0.88% is easy to dismiss; a worst case of 24.9% at precisely
the pixels of interest is not.

---

## E004 — Exploratory analysis: is there enough signal at all?

**Notebook:** `notebooks/03_exploratory_analysis.ipynb`
**Data:** OSCD **train split only** (14 pairs). The test split was deliberately never loaded.
**Status:** VERIFIED. 0 errors, 8/8 checkpoints, 3 figures, ~5.4 s.

**Methodological note:** with a 2.25x change-density shift between splits and only 10 test pairs,
exploring them and then choosing a threshold would be tuning on test data with no way to recover the
honest number. Cost: statistical power (n=14). Every conclusion is caveated for it.

### The nuisance is as large as the signal

Radiometric offset between dates over **ground-truth-unchanged** pixels (B08): **-654 to +609 DN**.
Ratio of median `|T2-T1|` on changed vs unchanged pixels reaches **1.00 (pisa)** and **0.84
(saclay_e)** — no signal, and *inverted* signal.

### Separability quantified as AUC (threshold-free)

| detector | mean AUC | gain | pairs at/below chance |
|---|---|---|---|
| 1 band, raw difference | 0.6596 | — | **2 of 14** |
| 1 band, offset-corrected | 0.7133 | +0.054 | — |
| 13-band CVA, raw | 0.7652 | +0.106 | — |
| **13-band CVA, offset-corrected** | **0.8303** | **+0.171** | **0 of 14** |

Both worst-case pairs (pisa, saclay_e) are rescued. saclay_e's raw AUC of **0.462** is *below*
chance — the score is actively anti-correlated, which is what happens when a nuisance variable
dominates.

### Label leakage explicitly ruled out

The obvious offset estimate uses ground truth (median over unchanged pixels only). The **label-free**
estimate (median over *all* pixels) matches it to **23 DN worst case, correlation 0.99982** —
because change is only 3.22% of pixels and medians ignore a minority that small. This check is what
licenses the +0.171 as real rather than an artefact of leakage.

### The offset predicts failure, from a label-free measurement

Across 14 pairs (**the pair is the unit of observation, not the pixel** — pixels are heavily
autocorrelated):

| relationship | Pearson r | p |
|---|---|---|
| \|offset\| vs naive AUC | **-0.7976** | 0.000632 |
| \|offset\| vs naive AUC (Spearman) | **-0.7407** | 0.002445 |
| \|offset\| vs best-variant AUC | -0.6046 | 0.022 |

**Caveats stated:** n=14, so p-values are suggestive not decisive; correlation not causation
(seasonal gap is an untested confound); train split of one dataset only; the offset is one scalar
per band per pair and cannot capture spatial variation.

### Spatial structure — the finding that constrained everything after it

`P(neighbour changed | changed)` = **0.765 .. 0.933** against base rates of 0.3-3.8% — an
autocorrelation **lift of 24x to 270x**. Two consequences:

1. **A random pixel split would be catastrophically leaky.** A test pixel's neighbours are in the
   training set with nearly the same label and nearly the same spectra. OSCD's city-level split is
   honest; E001's distribution-shift finding is the price of that honesty.
2. **The effective sample size is the object count, not the pixel count.** Only **1,192 distinct
   connected change objects** hold ~309,000 changed pixels — three orders of magnitude fewer
   independent observations than the pixel count implies.

Object sizes: median **39 px**, max **5,899 px**, and objects of 1-2 px number **97 of 1,192
(8.1%)**. *(An earlier draft claimed "a large fraction are 1-2 pixels" from the log-scale
histogram's visual impression; the measurement says 8.1%, and the draft was corrected.)*

**Border/change overlap tested:** border change rate 2.059% vs interior 2.309%, ratio **0.892** —
change is *less* common at borders, the reassuring outcome. Test explicitly labelled WEAK (small,
noisy strip).

---

## E005 — Classical baselines and metrics built by hand

**Notebook:** `notebooks/04_change_detection_baselines.ipynb`
**Modules:** `src/remsense/metrics.py`, `src/remsense/changedet.py`
**Status:** VERIFIED. 0 errors, 10/10 checkpoints, 2 figures, ~14 s.

### Metrics verified against hand arithmetic

A 6x6 toy with a 3x3 truth object and a prediction offset by (1,1): counts **TP=4, FP=5, FN=5,
TN=22** match the hand-drawn overlay exactly, and precision 4/9, recall 4/9, F1 8/18, IoU 4/14 all
match to 1e-12. The identity **IoU == F1/(2-F1)** holds to 1e-12.

That toy also makes a real point: **a 3x3 object detected one pixel off scores only 4 of 9 pixels
correct.** E004 measured the median OSCD change object at 39 pixels (~6x6), so boundary error is
most of the error.

**Accuracy trap reproduced at OSCD's real rate:** a do-nothing detector on 3.22% change scores
**accuracy 0.9678, recall 0.0000, precision NaN, F1 0.0, IoU 0.0.** Hence
`metrics.accuracy_diagnostic_only` — the name is the warning.

### The honest headline

Threshold tuned on the 14 train pairs (per-scorer percentile), applied unchanged to 10 unseen test
cities. All metrics are **whole-image pixel-counting**.

| detector | test AUC | F1 | IoU | precision | recall |
|---|---|---|---|---|---|
| cva_indices | 0.704 | 0.171 ±0.142 | 0.100 ±0.092 | 0.222 | 0.175 |
| ratio | 0.680 | 0.180 ±0.135 | 0.105 ±0.086 | 0.317 | 0.155 |
| cva | 0.734 | 0.226 ±0.151 | 0.136 ±0.098 | 0.386 | 0.204 |
| absdiff | 0.730 | 0.228 ±0.150 | 0.137 ±0.098 | 0.388 | 0.206 |
| cva_corrected | 0.803 | 0.232 ±0.151 | 0.140 ±0.098 | 0.387 | 0.210 |
| **absdiff_corrected** | **0.809** | **0.237 ±0.150** | **0.143 ±0.097** | 0.394 | 0.217 |

**These are weak detectors, and the notebook says so.** Every standard deviation is a large fraction
of its mean (precision's is 81% of its mean), so **differences of a few hundredths between adjacent
rows are not results.**

### Threshold transfer costs 24.2% of achievable F1

| detector | honest F1 | oracle ceiling | lost | lost % |
|---|---|---|---|---|
| cva_corrected | 0.232 | 0.312 | 0.080 | 25.7% |
| ratio | 0.180 | 0.242 | 0.062 | 25.7% |
| cva | 0.226 | 0.304 | 0.078 | 25.6% |
| absdiff | 0.228 | 0.302 | 0.074 | 24.6% |
| absdiff_corrected | 0.237 | 0.314 | 0.076 | 24.4% |
| cva_indices | 0.171 | 0.212 | 0.041 | 19.5% |

So ~1/4 of the headroom is thresholding and ~3/4 is the scorer genuinely being weak. Neither alone
explains the result.

### Score quality and threshold quality dissociate

`paris` scores **AUC 0.939 with F1 0.087**, because only 0.29% of it changed while the threshold
flags 2.5%. Judging that detector by F1 alone would diagnose entirely the wrong failure.

### NEGATIVE RESULT — prediction falsified

I predicted, in the notebook and before running it, that `cva_indices` would be the **most** robust
scorer: E003 verified indices are brightness-invariant, and E004 showed brightness is the dominant
nuisance. **It came last on both AUC and F1**, with an **AUC deficit of 0.104** against
`absdiff_corrected`. Because the deficit is in **AUC — threshold-free** — it is a genuine
information deficit, not a thresholding artefact, and no cutoff choice can repair it.

Three candidate explanations, **all UNVERIFIED**: normalized differences amplify noise where both
bands are small (dark surfaces); indices discard absolute magnitude, which may *be* the signal for
new concrete; five correlated indices span less than 13 bands. The second inverts the usual advice —
brightness invariance is a virtue when brightness is nuisance and a liability when brightness is
signal.

> **Superseded by E015, 2026-07-29.** Two of these are now settled analytically rather than
> empirically, and the third was understated.
>
> - The prediction rested on the **wrong invariance**. Normalised differences are invariant to
>   *multiplicative* brightness change; the nuisance E004 measured is *additive* (-654 to +609 DN).
>   Indices never cancelled it and cannot — the failure was mis-specified, not mysterious.
> - "Five **correlated** indices" understates it. **NDBI is an exact function of NDWI and MNDWI**, so
>   the 5-channel cube carries exactly **4** degrees of freedom, verified to 2.2e-16. Not correlated —
>   algebraically redundant.
>
> The full derivation and verification is E015. This entry's *measurement* stands unchanged; only its
> list of candidate causes is superseded.

### Otsu beats the tuned threshold on test, for a diagnosed reason

On train Otsu is clearly worse, as predicted from its bimodality assumption failing at 3.22%
imbalance. On test it wins — because the tuned percentile encodes **train's 2.30% change rate**
while test's is **5.17%**, so a p97.5 cutoff flags roughly half the pixels it should. Confirmed by
the precision/recall split: test shows **precision 0.394 vs recall 0.217**, the classic under-firing
signature. The lesson is not "use Otsu" but that **a threshold is a parameter fitted to a change
rate.**

### E004's forecast reproduced independently

|offset| vs AUC: **r = -0.592, p = 0.026** here, against **-0.605** measured in E004's separately
written code for the same offset-corrected variant. |offset| vs F1 is **not significant
(r = -0.429, p = 0.126)**; the pair's **change rate** predicts F1 instead (**r = +0.580, p = 0.030**).
So E004 predicted score quality and was right about score quality; it is not credited with
predicting F1.

### Module self-checks

- **Otsu implemented from scratch agrees with `skimage.filters.threshold_otsu` to 0.0000** (both
  15.9370) on a clean bimodal histogram.
- **Otsu's failure mode demonstrated numerically:** under 1% imbalance the cut lands at **10.21 —
  inside the dominant mode centred at 10** — while the 99th percentile gives 19.41.
- **Two of my own assertions caught two of my own wrong claims.** I had written that a multiplicative
  illumination change "cancels" in a log ratio — it does not, it becomes the **constant** `log k`
  (0.2231 for a 1.25x scaling), and on a uniform-brightness toy plain differencing actually had
  *better* contrast, so my "ratioing is more robust" framing was unsupported. Rebuilt on a scene
  with a dark half and a bright half: **differencing nuisance 600 vs 3000 (5x larger on the bright
  half); log-ratio 0.2231 vs 0.2231 (constant)**. And I expected Otsu to cut at the midpoint of two
  well-separated modes; it returns 15.94, as does scikit-image, because between-class variance is
  **flat** across the gap (w0*w1 = 0.2500 at every cut from 14 to 26) so `argmax` returns the first
  bin of a plateau.

---

## E006 — Learned change detector on MPS

**Notebook:** `notebooks/05_first_learned_experiment.ipynb` · **Module:** `src/remsense/tiling.py`
**Status:** VERIFIED. 0 errors, 10/10 checkpoints, 3 figures, **3m20s** runtime.

### Setup

- **Architecture:** Siamese U-Net — shared encoder over both dates, `|A-B|` compared at 3 scales,
  base width 24, dropout 0.15 → **268,657 parameters**. Date-order symmetry VERIFIED numerically
  (`|f(A,B)-f(B,A)| ≈ 1e-7`, `f(A,A)` constant) rather than assumed.
- **Data:** 2,167 tiles (96x96, stride 48) from 11 fit cities; 485 validation tiles from 3 held-out
  **train** cities (nantes, rennes, beihai). Test never touched until one final evaluation.
- **Split level:** whole pairs, never tiles — required by E004's 24x-270x autocorrelation. With
  stride 48 on 96-px tiles, adjacent tiles literally *share pixels*, so a random tile split would
  put the same pixels on both sides.
- **Training:** AdamW lr 1.5e-3, cosine schedule, 24 epochs, batch 16, weighted BCE
  (**pos_weight 40.4**) + soft Dice, flip/rot90 augmentation applied identically to both dates.
  **185.6 s total, 7.7 s/epoch on MPS.**

### Result vs this project's own classical floor (same 10 pairs, same metrics)

| metric | baseline (E005) | learned | ratio |
|---|---|---|---|
| mean per-pair F1 | 0.237 ±0.150 | **0.358 ±0.226** | **1.51x** |
| mean per-pair IoU | 0.143 ±0.097 | **0.241 ±0.172** | **1.69x** |
| precision | 0.394 ±0.321 | 0.374 ±0.229 | 0.95x |
| recall | 0.217 ±0.128 | 0.466 ±0.252 | **2.15x** |

**Where the gain comes from matters:** precision is essentially unchanged while recall more than
doubles. The model is not more discriminating per detection; it finds much more of the change at a
comparable false-alarm rate.

**The spread is larger than the effect.** Per-pair F1 std is 0.226 while the improvement is 0.121.
With 10 test pairs the distributions overlap substantially. Direction is consistent; **magnitude is
not established, and no significance test is claimed.**

### The instability is the most informative result

Training loss fell **1.837 → 1.252 (32%)** while validation average precision did **not** improve:
it peaked at **epoch 3 of 24** and then oscillated between **0.155 and 0.350** (std 0.045). The
selected model is from almost the start of training.

This is E004's effective-sample-size warning arriving exactly as forecast: **225 parameters per
independent change object** (268,657 / ~1,192).

**Direct evidence of run-to-run variability:** the prototype of this experiment (same architecture
and seed, 30 epochs instead of 24, slightly different dropout placement) reached mean per-pair test
F1 **0.398**; the notebook run reached **0.358**. Two runs of nominally the same experiment differ
by **0.04 F1 — a third of the entire improvement over baseline.** MPS kernels are also not
guaranteed deterministic. **The 1.51x should be read as "clearly above 1.0, imprecisely known."**

### Two methodological mistakes made and fixed — both would have inflated the result

1. **Selected the best epoch by F1 at threshold 0.5.** `pos_weight=40` inflates probabilities by
   design, so 0.5 is arbitrary — the val-tuned threshold came out at **0.825**. In the first
   prototype this mattered a lot: val F1 at 0.5 was 0.253 while val F1 at the tuned threshold was
   0.458. Fixed by selecting on **average precision** (threshold-free, ignores true negatives).
2. **Evaluated over the tile stack rather than whole images.** With stride 48 on 96-px tiles an
   interior pixel appears in ~4 tiles and a corner in 1, so tile-stack metrics over-weight interiors
   and are **not comparable to E005's whole-image baselines** — the headline comparison would have
   been invalid. Fixed by stitching overlapping predictions onto each pair's canvas, with an
   assertion that every pixel is covered.

**A third bug caught by a guard rail:** `metrics.confusion_matrix` raised on `(N,96,96)` vs
`(N,1,96,96)` — the exact `(1,H,W)` trap the shape check was written for in E005. It refused to
broadcast and surfaced the bug instead of silently producing wrong counts.

---

## E007 — Synthesis

**Notebook:** `notebooks/06_results_synthesis.ipynb`
**Status:** VERIFIED. 0 errors, 5/5 checkpoints, 1 figure. Reads `artifacts/*.json` only and
re-derives nothing.

### Prediction scorecard: 8 held (one with caveats, one inverted), 1 falsified

The falsified one is the most valuable entry: index-space change detection was predicted to be the
most nuisance-robust approach, from two independently verified premises, and came last of six. Had
E005 omitted `cva_indices`, the plausible-but-wrong reasoning would have survived into the project's
conclusions.

### Six failures catalogued, four unfixed

Unfixed: **threshold transfer** (24.2% of achievable F1 — the largest addressable loss), **why
index-space detection failed** (not even explained), **the cloud heuristic** (abandoned), and
**training stability** (mitigated, not solved).

### Ablations ranked

| id | ablation | cost | priority |
|---|---|---|---|
| A1 | multi-seed rerun of the learned experiment | ~15 min | **HIGHEST** — bears on a number already in the README |
| A2 | 13 bands vs 10 surface bands | ~3 min | HIGH — cheap, probes the unexplained negative result |
| A3 | adaptive per-scene threshold from label-free statistics | ~1 h | HIGH — biggest addressable error source |
| A4 | train on LEVIR-CD (637 pairs vs 24, but RGB only) | ~1-2 h | MEDIUM-HIGH — would separate data volume from spectral depth |
| A5 | object-level metrics | ~30 min | MEDIUM |
| A6 | morphological post-processing | ~20 min | MEDIUM |
| A7 | cross-validate the validation-city choice | ~15 min | MEDIUM |
| A8 | resolution-choice effect on final metrics | ~30 min | LOW — superseded by A3 |

---

## Summary of what this project established

**Result:** on OSCD, an offset-corrected classical baseline reaches mean per-pair **F1 0.237 /
IoU 0.143** on 10 unseen cities; a 269k-parameter Siamese U-Net reaches **F1 0.358 / IoU 0.241**
(**1.51x / 1.69x**), with the gain almost entirely in recall and a margin too imprecisely known to
quote as a constant.

**The four findings that mattered were all about the data, not the model:**

1. The nuisance is as large as the signal (-654..+609 DN), and correcting it needs no labels.
2. Thresholding costs 24.2% of achievable F1.
3. The effective sample size is ~1,192 objects, not ~309,000 pixels — which forecast the learned
   model's overfitting precisely.
4. Score quality and threshold quality are separable; conflating them misdiagnoses failure.

**What is NOT established:** any comparison to published work (no figure fetched or quoted);
anything object-level (all metrics are pixel-counting); any claim of generality (one dataset, 24
pairs, 10 test cities); and the *size* of the learned model's advantage.

---

## E008 — Ablations A1 (multi-seed) and A2 (band subset)

**Script:** `scripts/run_ablations.py` · **Record:** `artifacts/07_ablation_record.json`
**Status:** VERIFIED. 8 training runs, 1,487 s total (~25 min) on MPS.

**Configuration identical to E006** in every hyperparameter (24 epochs, batch 16, AdamW lr 1.5e-3
wd 3e-4, cosine schedule, pos_weight from the fit split, weighted BCE + Dice, flip/rot90
augmentation, same city splits, same val-tuned threshold on stitched whole images). Seeds are
**shared between the two arms**, so A2 is a paired comparison rather than two independent samples.

### A1 — Is E006's 1.51x figure stable across seeds?

13 bands, 4 seeds:

| seed | test F1 | best epoch |
|---|---|---|
| 0 | 0.3901 | 12 |
| 1 | 0.3386 | 4 |
| 2 | 0.4044 | 4 |
| 3 | 0.3808 | 6 |

| statistic | value |
|---|---|
| mean ± std | **0.3785 ± 0.0245** |
| min .. max | 0.3386 .. 0.4044 (**range 0.0659**) |
| E006 reported | 0.3576 |
| ratio vs baseline (mean) | **1.597x** |
| ratio, worst seed | **1.429x** |
| ratio, best seed | **1.706x** |
| every seed beats the baseline | **True (4/4)** |

**Verdict: the direction is robust, the point estimate was not.**

- **All four seeds beat the classical floor**, so "the learned model beats the baseline" is a solid
  claim.
- But the **seed-to-seed range is 0.0659 F1**, which is roughly **half** the mean improvement over
  baseline (0.3785 − 0.237 = 0.1415). A single-run point estimate was never going to be meaningful
  at that noise level.
- **E006's reported 0.3576 sits below the multi-seed mean of 0.3785** — that run was a *pessimistic*
  draw, not an optimistic one. So the honest correction moves the headline **up**, from 1.51x to
  **1.60x (range 1.43x–1.71x)**. Reporting a range rather than a point is the substantive change.

**An important reproducibility finding.** Seed 0 in this script gives **0.3901**, while E006 with
the same nominal seed 0 and the same hyperparameters gave **0.3576**. Two causes, both real:
1. **The RNG stream is consumed differently.** E006's notebook performs a Siamese-symmetry probe
   (`model(probe1, probe2)`) *before* training, which draws from the seeded generator. Identical
   seeds therefore do not imply identical weight initialisation or identical batch order across the
   two programs.
2. **MPS kernels are not guaranteed deterministic** (already noted in E006).

So **"seed 0" is not a portable label** across scripts in this project. Anyone reproducing these
numbers should expect the *distribution*, not the value.

### A2 — Do the three atmospheric bands (B01, B09, B10) help or hurt?

Motivation from E002: those three carry **~0.9% of B08's signal level** and the surface bands hold
**6.5x** their spatial contrast, so a 13-band model must learn to ignore three near-empty channels.

Paired by seed, 13 bands versus the 10 surface bands:

| seed | 13-band F1 | 10-band F1 | difference |
|---|---|---|---|
| 0 | 0.3901 | 0.4084 | **+0.0184** |
| 1 | 0.3386 | 0.4471 | **+0.1086** |
| 2 | 0.4044 | 0.4554 | **+0.0510** |
| 3 | 0.3808 | 0.4154 | **+0.0346** |
| **mean** | **0.3785** | **0.4316** | **+0.0531 ± 0.0340** |

| metric | 13 bands | 10 bands | vs classical baseline |
|---|---|---|---|
| mean per-pair F1 | 0.3785 | **0.4316** | **1.82x** (baseline 0.237) |
| mean per-pair IoU | 0.2566 | **0.3015** | **2.11x** (baseline 0.143) |
| parameters | 268,657 | 268,009 | — |

**Verdict: dropping the atmospheric bands helps, consistently.**

- **4 of 4 seeds improve**, which in a paired design is stronger evidence than the effect size
  alone. The mean gain (+0.053) is only about 2x the seed noise (±0.025 std), so a single unpaired
  comparison would have been inconclusive — the pairing is what makes this readable.
- The improvement is **essentially free**: 648 fewer parameters (0.24%) and three fewer input
  channels to read.
- **E002 predicted this from measured signal levels alone**, before any model existed. That is the
  clearest instance in this project of a data measurement correctly forecasting a modelling outcome.

**What this does NOT establish.** It does not explain *why* three near-empty channels actively hurt
rather than merely being ignored. Two candidate mechanisms, both **UNVERIFIED**: they consume
encoder capacity that a small model cannot spare (225 parameters per change object — E004), or their
near-zero variance interacts badly with per-band standardisation, amplifying sensor noise into
channels the network then has to suppress. Distinguishing those would need a further experiment.

> **Resolved in E009.** That experiment was run. The standardisation mechanism is supported and
> quantified (B10 is amplified **88x** relative to B04); the capacity mechanism is implausible as
> the dominant cause, since it must account for only a 648-parameter (0.24%) difference.

**Nor does it resolve the index-space failure** from E005. A2 removes *atmospheric* bands from a
raw-band model; the index question is about whether normalized ratios discard magnitude information.
Related, but not the same experiment.

### Revised headline

> **Amended 2026-07-29 for `RD-20260729-02`.** This entry originally bolded the 10-band arm as *the*
> headline. That was a selection made on the test split, which landmine 15 forbids. The 13-band arm —
> the configuration fixed before any model ran — is the headline; A2 stands as a confirmed
> pre-registered prediction with its own table, which is what it always was.

| detector | mean per-pair F1 | mean per-pair IoU | vs baseline |
|---|---|---|---|
| classical `absdiff_corrected` (E005) | 0.237 ±0.150 | 0.143 ±0.097 | 1.00x |
| **Siamese U-Net, 13 bands, 4 seeds — headline** | **0.3785 ±0.0245** *(seed spread)* | **0.2566** | **1.60x** (per-seed 1.43–1.71x) |
| Siamese U-Net, 10 surface bands, 4 seeds — *ablation A2* | 0.4316 ±0.0201 | 0.3015 | 1.82x (per-seed 1.72–1.92x) |

On the project's own held-out selection metric the two arms are indistinguishable: mean validation
average precision 0.38024 (13-band) against 0.36779 (10-band), 13-band ahead in 3 of 4 seeds, paired
t = 1.130, p = 0.341, a gap of 0.01245 against within-arm standard deviations of 0.0314 and 0.0235
(DERIVED from `artifacts/07_ablation_record.json:/runs/*/best_val_average_precision`, recomputed).

**State that carefully.** Validation does **not** show 13 bands is better. It shows nothing either
way. The argument for the 13-band headline is therefore not "validation prefers it" but "nothing
held-out prefers either, so the arm chosen in advance stands." Writing it the other way would be the
same error as the one being corrected, pointing the opposite direction.

All still on 10 held-out OSCD cities, whole-image pixel metrics, thresholds tuned without the test
split. And all still weak in absolute terms — an IoU of 0.30 means the predicted and true change
regions overlap on less than a third of their union.

## E009 — Read-across R1: does the atmospheric-band drop help the *classical* baselines?

**Why this experiment exists.** E008/A2 dropped B01, B09 and B10 for the **learned** model only, and
closed with two candidate mechanisms, both labelled UNVERIFIED: (a) the three channels consume
encoder capacity a small model cannot spare, or (b) their near-zero variance interacts badly with
per-band standardisation. That entry said distinguishing them "would need a further experiment."
This is that experiment, and it also settles a fairness worry: the headline **1.82x** compares a
band-optimised learned model against a classical floor that never received the same optimisation.

Protocol identical to E005 — percentile tuned on the 14 train pairs, reported on the 10 held-out
test pairs. `scripts/run_readacross.py`, record in `artifacts/08_readacross_record.json`.

| scorer | 13 bands | 10 surface bands | delta | cities improved |
|---|---|---|---|---|
| `absdiff_corrected` | 0.2371 ±0.1498 | 0.2375 ±0.1493 | **+0.0004** | 5 of 10 |
| `cva_corrected` | 0.2321 ±0.1515 | 0.2320 ±0.1514 | **-0.0001** | 5 of 10 |

Both scorers chose p97.5 under both band sets. Largest single-city movement was brasilia at
+0.0051 F1; the paired split is 5/5 in both directions.

**Verdict: the drop does nothing for the classical baselines.** Not a small gain — no gain. Compare
the learned arm's 4-of-4-seed, +0.053 F1 improvement on the same band change.

**Mechanism, now quantified.** Per-band statistics over all 28 OSCD train images (VERIFIED, this
entry):

| band | mean DN | std DN | standardisation gain vs B04 |
|---|---|---|---|
| B04 (red, reference) | 1299.0 | 765.5 | 1.00x |
| B01 (coastal aerosol) | 1571.1 | 275.0 | 2.78x |
| B09 (water vapour) | 641.4 | 322.2 | 2.38x |
| **B10 (cirrus)** | **14.4** | **8.7** | **88.12x** |

Mean std is **772.9 DN** across the ten surface bands against **201.9 DN** across the three
atmospheric ones, a 3.83x gap — and B10 alone sits at 8.7 DN, which is essentially sensor noise.

That explains both results at once:

- **Classical scorers consume raw DN.** B10 contributes about 1% of a typical band's variation to a
  summed absolute difference, so it is harmlessly ignored whether or not it is present. Removing it
  changes nothing — as measured.
- **The learned model standardises per band, which forces every channel to unit variance.** B10's
  8.7 DN of noise is therefore multiplied up to the same scale as B04's 765 DN of real surface
  signal. Three of thirteen input channels become amplified noise the encoder has to suppress.

**This favours mechanism (b) and largely rules out mechanism (a).** The capacity argument has to
account for a 648-parameter difference — **0.24%** of 268,657. Standardisation gain of up to 88x is
a far larger effect, and it predicts precisely the asymmetry observed: the drop helps only where
input is standardised. Mechanism (a) is not formally excluded, and a decisive test would train a
13-band model on globally rather than per-band standardised input.

**What this does NOT change.** The 10-band arm's 1.82x is now known to be **fair** rather than
assumed fair: the classical floor gains nothing from the band selection the learned model benefited
from, so no like-for-like advantage was withheld from it.

> **Amended for `RD-20260729-02`.** "Fair" here means *like-for-like on band selection*, which is
> what this experiment tested. It does **not** make 1.82x a legitimate headline: that arm was chosen
> on the test split, and it is now reported as ablation A2 rather than as the project's result. The
> two issues are independent and both had to be checked.

**What it does change.** `BandNormaliser`'s docstring justified per-band standardisation partly on
the grounds that a single global statistic "would leave the atmospheric bands as near-constant
channels." For B10, near-constant is the *correct* representation — it carries no surface signal.
The rationale is sound for surface bands and backwards for atmospheric ones. Docstring corrected;
the code is unchanged, because dropping the bands (A2) is the better fix and is already adopted.

## E010 — Read-across R4: the acquisition-gap confound, tested and rejected

**Why this experiment exists.** Notebook 03's central diagnostic is that the per-pair radiometric
offset predicts detector quality, reproduced across two independently written pipelines (-0.605 and
-0.592). Both that notebook and `TechNotes_NuisanceVsSignal.md` flag the same untested alternative:
pairs with a large offset may simply have a larger acquisition gap, and the gap could independently
affect how visible change is. Every city ships a `dates.txt`, so this has always been cheap. It had
simply never been run.

Two quantities are separated, because they are different hypotheses. **Seasonal misalignment** is the
day-of-year difference folded to [0, 182] — two images from the same month of different years are
seasonally aligned however many years apart. **Elapsed time** is total days between acquisitions.

`scripts/run_r4_seasonal.py` → `artifacts/09_seasonal_record.json`. n = 24 pairs, the pair being the
unit of observation. Dates read from disk, not asserted.

| relationship | Pearson r | p | Spearman rho | p |
|---|---|---|---|---|
| \|offset\| vs seasonal misalignment | +0.132 | 0.538 | +0.064 | 0.766 |
| \|offset\| vs elapsed days | -0.117 | 0.586 | -0.147 | 0.492 |
| AUC vs seasonal misalignment | -0.374 | 0.072 | -0.293 | 0.165 |
| AUC vs elapsed days | +0.026 | 0.903 | +0.028 | 0.897 |
| **AUC vs \|offset\|** | **-0.442** | **0.030** | -0.379 | 0.068 |
| change rate vs elapsed days | +0.297 | 0.158 | **+0.465** | **0.022** |

Partial correlations, removing the linear effect of each control from both variables:

| |r| of AUC vs \|offset\| | value |
|---|---|
| raw | -0.442 (p = 0.030) |
| controlling for seasonal misalignment | -0.427 (p = 0.037) |
| controlling for elapsed days | -0.442 (p = 0.030) |

**Verdict: the confound is rejected.** |offset| is uncorrelated with both gap measures (|r| < 0.14,
p > 0.5), and controlling for either leaves the offset-to-AUC relationship essentially untouched
(-0.442 → -0.427 and -0.442). The offset is not a proxy for the acquisition gap. It survives as an
independent, label-free pre-flight signal — still correlational, but no longer confounded by the one
alternative the project had flagged.

**Two secondary findings.**

- **Seasonal misalignment may hurt AUC on its own**: r = -0.374, p = 0.072. Marginal at n = 24 and
  **UNVERIFIED**, but the sign is the expected one and it is a different mechanism from the offset.
- **Elapsed time predicts the change rate**, Spearman rho = +0.465, p = 0.022, while Pearson is
  +0.297, p = 0.158 — so the relationship is monotonic but not linear. More time means more change,
  which is unsurprising, but the useful part is that **it is label-free metadata**. A3 needs a
  label-free estimate of a scene's change rate to set an adaptive threshold, and `dates.txt` supplies
  a weak one for nothing. Carried into A3 as a candidate feature.

**What this does NOT establish.** Correlation, still, and n = 24. A tighter test would use each
city's latitude and season to model expected illumination geometry rather than treating day-of-year
as a proxy for it.

## E011 — Read-across R5: how much of the learned advantage is score, and how much is threshold?

**Why this experiment exists.** E005 established that AUC and F1 answer different questions and that
24.2% of achievable F1 is lost to threshold transfer alone. Yet every learned-versus-classical
comparison in this project is F1-only, because the learned arm never recorded AUC — so the headline
improvement could not be decomposed into a better *score* or a better *threshold*.

No retraining was needed. `artifacts/05_siamese_unet_best.pt` carries the state dict, architecture,
**fitted normaliser statistics**, tile geometry and chosen threshold, so notebook 05's model can be
re-scored directly. `scripts/run_r5_auc.py` → `artifacts/10_learned_auc_record.json`.

**Correctness gate, passed before any new number was accepted.** The script first re-derives per-city
F1 at the recorded threshold 0.825 and compares against `05_learned_record.json`. Maximum deviation
across 10 cities: **0.000046**, against a tolerance of 0.001. The inference path is therefore faithful
to notebook 05, which is what licenses trusting the AUC computed in the same pass. Had the gate
failed, the script refuses to write a record.

| arm | mean test AUC | mean test F1 |
|---|---|---|
| classical `absdiff_corrected` | 0.8086 | 0.2371 |
| learned Siamese U-Net, 13 bands, seed 0 | **0.8475** | **0.3576** |
| **ratio, learned / classical** | **1.048** | **1.508** |

> ## CORRECTION, 2026-07-29 — `RD-20260729-01` and `RD-20260729-05`
>
> **The generalisation below is withdrawn.** What this entry measured is correct; what it concluded
> from it is not. Every number in it describes **one restart of the 13-band model** (notebook 05,
> seed 0), and E008 had already established that this restart was an unlucky draw — F1 0.3576 against
> a 4-seed mean of 0.37846. A single draw from a distribution the project measured as wide cannot
> carry a conclusion about the detector.
>
> Recomputed on the 4-seed arms, from artifacts already in the repository:
>
> | quantity | as published here (13-band, 1 seed) | 10-band, 4 seeds | source |
> |---|---|---|---|
> | mean test AUC | 0.84746 | **0.90846** | `11_r3_offset_record.json:/auc/arm_a_mean` |
> | AUC ratio vs classical 0.80863 | 1.048x | **1.1235x** | recomputed |
> | test cities with better AUC than classical | 7 of 10 (sign test p = 0.34) | **9 of 10 (p = 0.0215)** | recomputed per city |
> | mean AUC advantage | +0.0389 | **+0.09983** (+0.07768 excluding `saclay_w`) | recomputed |
> | classical oracle F1 as % of learned F1 | 87.7% | **72.7%** | recomputed |
> | precision ratio vs classical 0.3939 | 0.95x | **1.158x** | `07_ablation_record.json` |
>
> So **ranking is a real contributor, not a rounding error**: on the 4-seed 10-band arm the learned
> score orders changed pixels above unchanged ones better than the baseline on 9 of 10 cities, and
> the advantage survives deleting its single largest contributor. Thresholding still matters —
> 1.82x on F1 against 1.12x on AUC leaves a gap — but **"nearly all" was wrong, and the correction
> makes the project's central claim stronger than it was stated.**
>
> For the **13-band headline arm** no 4-seed threshold-free metric exists, so the decomposition is
> genuinely **unmeasured** there. That is the one missing measurement, and it is the next experiment.
>
> The caveat naming this scope limit was already present — in this entry's own closing paragraph and
> in `10_learned_auc_record.json:/caveat`. It simply never propagated into the summary tables. That
> propagation failure is the read-across lesson, recorded as landmine 16.

**What this entry measured, and what it does support.** The learned model's score is 4.8% better than
a six-line numpy baseline on this one restart, while its F1 is 50.8% better. **For this restart**,
most of the measured advantage is threshold placement rather than ranking ability. The mechanism
below is sound and survives the correction.

**The mechanism is a procedural asymmetry, and it was hiding in plain sight.** The two arms choose
thresholds by different methods:

- classical — a percentile tuned on the 14 train pairs, which encodes the **train** change rate of
  2.30%. The test split runs at 5.17%, so the threshold under-fires by construction (E005 measured
  precision 0.394 against recall 0.217).
- learned — a probability cut swept on 3 held-out validation cities, on **stitched whole images**,
  i.e. on the same footing as the evaluation.

The learned arm was given the better threshold-selection procedure. That is not cheating — both are
honest, neither touches test — but it means the comparison conflates architecture with calibration.

**The number that makes this actionable, with its scope corrected.** E005 computed the classical
oracle ceiling: `absdiff_corrected` at a per-pair optimal threshold reaches F1 **0.3136**. Against
this restart's 0.3576 that is 87.7% — but against the 4-seed 10-band arm's 0.43159 it is **72.7%**,
and against the 13-band headline arm's 0.37846 it is **82.9%** (recomputed, `RD-20260729-01`). So how
much a perfectly thresholded baseline recovers depends entirely on which arm you compare it to, and
the original "about 88%" was the most favourable of the three.

**It is also not a matched comparison** (`RD-20260729-08`): it puts classical-at-oracle against
learned-at-honest-threshold. No learned oracle ceiling has ever been computed, so this cannot say
whether the learned *score* would support a higher ceiling too. The matched form is the 2x2 of
{classical, learned} x {honest, oracle}, and it does not yet exist.

**Pre-registered prediction for A3**, recorded here before running it: adaptive per-scene thresholding
will close a large fraction of the classical-to-learned gap, and the residual learned advantage will
shrink towards the 1.05x that the AUC comparison implies. If A3 instead leaves the gap near 1.5x, this
decomposition is wrong and I want that on the record.

**Caveats.** This is the single-seed 13-band notebook 05 model, whose own headline was 1.51x, not the
4-seed 10-band arm behind the 1.82x. AUC weights all thresholds equally including useless ones, so it
is not a complete summary either. And one seed is one seed — A1 measured a 0.066 F1 seed range.

## E012 — Ablation A3: adaptive per-scene thresholding recovers nothing under an honest protocol

**Why this experiment exists.** E005 measured that 24.2% of achievable F1 is lost purely to choosing
a threshold blind — the largest measured, unaddressed loss in the project, and the top-ranked next
action in `SESSION_REPORT.md` §11. E011 raised the stakes: the learned detector beats the classical
scorer 1.508x on F1 but only 1.048x on AUC, so almost all of its advantage is threshold placement.
(Those two figures are one restart of the 13-band model and the "almost all" reading was later
withdrawn — see the correction box on E011, `RD-20260729-01`. A3's own result below is unaffected:
it compares thresholding strategies against each other on the classical scorer, and does not depend
on the learned arm at all.)
**E011 pre-registered the prediction that a good label-free adaptive threshold would close a large
fraction of the classical-to-learned gap.**

`scripts/run_a3_adaptive.py` → `artifacts/12_a3_adaptive_record.json`. Scorer `absdiff_corrected`,
every parameter fitted on the 14 train pairs, reported on the 10 held-out test pairs.

| strategy | kind | test F1 | precision | recall | % of ceiling |
|---|---|---|---|---|---|
| `fixed_train_percentile` (E005 baseline) | label-free | 0.2371 ±0.1498 | 0.394 | 0.217 | 75.6% |
| `otsu` | label-free | **0.2655** ±0.2346 | 0.240 | 0.497 | 84.7% |
| `mad_kappa` (kappa=8.0 tuned on train) | label-free | 0.2593 ±0.2045 | 0.384 | 0.234 | 82.7% |
| `predicted_rate` | label-free | 0.2138 ±0.1476 | 0.426 | 0.165 | 68.2% |
| `oracle_rate` | ORACLE | 0.3079 ±0.2139 | 0.308 | 0.308 | 98.2% |
| `oracle_bestf1` | ORACLE | 0.3136 ±0.2099 | 0.303 | 0.375 | 100.0% |

### The rank reversal, which is the actual finding

| strategy | train F1 | test F1 |
|---|---|---|
| `fixed_train_percentile` | **0.2545** | 0.2371 |
| `otsu` | **0.1713** | **0.2655** |
| `mad_kappa` | 0.2499 | 0.2593 |
| `predicted_rate` | 0.2503 | 0.2138 |

**Otsu is the worst strategy on train and the best on test.** The cause is the change-rate shift
E001 measured: train pools to 2.30% changed, test to 5.17%. A transferred percentile prior looks
strong in-distribution and under-fires out of it; a per-scene adaptive rule does the reverse.

**Verdict: A3 recovers 0% of the transfer loss, and the pre-registered E011 prediction is
FALSIFIED.** This project's rule is that nothing may be chosen using the test split, and that applies
to choosing a *strategy* as much as to tuning one. Selecting on train picks
`fixed_train_percentile` — which is the existing baseline — for a test F1 of 0.2371 and a recovery of
**-0.0%**. The headline-friendly "Otsu recovers 37.1%" is visible only in hindsight and is not a
result this project is entitled to claim.

| comparison | F1 | gap to learned |
|---|---|---|
| learned Siamese U-Net (13 band, seed 0) | 0.3576 | — |
| classical, protocol-chosen threshold | 0.2371 | 1.508x |
| classical, best-on-test threshold (hindsight) | 0.2655 | 1.347x |
| classical, oracle ceiling | 0.3136 | 1.140x |

### Why the change-rate predictor failed

Leave-one-out CV on train selected a single feature, `log_elapsed_days` (MAE 0.5189 on log rate),
ahead of every richer subset — including `otsu_implied_rate`, which was available. On test the
*ranking* is moderately right (Spearman rho = +0.552, p = 0.098) but the *magnitudes* collapse:
predictions span 0.84%-2.56% while truth spans 0.44%-9.92%.

| city | predicted | true | ratio |
|---|---|---|---|
| chongqing | 0.84% | 7.21% | 0.12 |
| dubai | 2.36% | 9.92% | 0.24 |
| valencia | 1.17% | 0.44% | 2.63 |

Classic regression to the training mean under distribution shift: fitted where change averages
2.30%, applied where it averages 5.17%. Percentile thresholding needs a calibrated magnitude, and
rank information alone does not supply one. So the failure is **calibration, not ranking** — which
also means the rank signal could legitimately be used for something that only needs an ordering,
such as flagging which scenes to trust.

### What this leaves

`oracle_rate` reaches **98.2%** of the best-F1 ceiling. So knowing a scene's true change rate is
very nearly sufficient, and the entire remaining problem reduces to **predicting the change rate
label-free and in calibration**. That is now the sharpest open problem in the project, and it is
narrower than "improve thresholding".

Two candidate directions, both UNVERIFIED: predict the rate from the score distribution's shape with
a model whose output range is not shrunk by least squares (quantile regression, or fitting on rank
and mapping through the train rate distribution); or abandon per-scene rate estimation and calibrate
on the *score* scale instead, where E010 showed |offset| already predicts score quality.

**Also worth recording:** the two label-free strategies fail in opposite directions — the fixed
percentile under-fires (precision 0.394 vs recall 0.217), Otsu over-fires (0.240 vs 0.497). A blend
selected on train is cheap and untried.

## E013 — Read-across R3: the offset correction does nothing for the learned detector

**Why this experiment exists.** Notebook 03 established the per-pair radiometric offset as the
dominant nuisance in OSCD, and correcting it lifted classical mean AUC **0.660 -> 0.830** for six
lines of numpy, label-free. The best classical scorer is offset-corrected. **No learned model in this
project ever was** — VERIFIED by inspection: the string `offset` appears once in notebook 05, inside a
matplotlib argument, and not at all in `scripts/run_ablations.py`.

The asymmetry was also structural, not accidental. `BandNormaliser.fit` shares one set of statistics
across both dates specifically so as *not* to remove the brightness difference between them, and its
docstring called that difference "the very brightness difference that carries the change signal" —
whereas notebook 03 measured it and found it predominantly nuisance.

**Design.** Both arms run inside `scripts/run_r3_offset.py` rather than pairing against E008's stored
numbers, because the ledger records that seeds are not portable across scripts here. Arm A: 10 surface
bands, uncorrected. Arm B: identical, with the per-band offset estimated label-free on the full pair
and subtracted from date 2 **before tiling** — a scene-level property deserves a scene-level estimate.
All other hyperparameters match E008. Record: `artifacts/11_r3_offset_record.json`.

| seed | F1 uncorrected | F1 corrected | delta | AUC uncorr | AUC corr | delta |
|---|---|---|---|---|---|---|
| 0 | 0.40844 | 0.41300 | +0.00456 | 0.89959 | 0.91618 | +0.01659 |
| 1 | 0.44714 | 0.40286 | -0.04428 | 0.91360 | 0.89326 | -0.02034 |
| 2 | 0.45542 | 0.42493 | -0.03049 | 0.91911 | 0.91915 | +0.00004 |
| 3 | 0.41537 | 0.44218 | +0.02681 | 0.90152 | 0.91923 | +0.01771 |
| **mean** | **0.43159** | **0.42074** | **-0.01085 ±0.02810** | **0.90846** | **0.91196** | **+0.00350** |

**Verdict: null. The correction changes nothing measurable.** F1 improved on 2 of 4 seeds, AUC on 3 of
4, and the mean F1 delta (-0.011) is well inside the seed noise — A1 measured a 0.066 F1 seed range on
this configuration, and the paired standard deviation here is 0.028. Contrast A2's band drop, which
moved 4 of 4 seeds by +0.053 in the same paired design. **The pre-registered prediction of "a small
positive gain" is not confirmed**; the honest reading is no effect.

**But the null is informative, because of what it is a null against.** The identical correction is
worth **+0.171 mean AUC** to the classical scorer and **+0.0035** here — roughly a fiftyfold
difference. Read alongside E011, a coherent account emerges:

| detector | mean test AUC |
|---|---|
| classical `absdiff`, uncorrected | 0.7303 |
| classical `absdiff_corrected` | 0.8086 |
| learned, 13 band, **no correction** (E011) | 0.8475 |
| learned, 10 band, no correction | 0.9085 |
| learned, 10 band, **explicitly corrected** | 0.9120 |

**The learned model has already internalised the offset correction.** It reaches and passes
offset-corrected classical performance without ever being told the offset exists, and telling it
explicitly adds nothing because the work is already done. That is a concrete, measured answer to
"what is the model's capacity buying?" — at least part of it is buying an automatic per-scene
radiometric normalisation.

**Consequence for `BandNormaliser`.** Its docstring rationale was already corrected in E009 on
different grounds. E013 adds that the design's *effect* is benign here: preserving the inter-date
brightness difference does not cost accuracy, because the encoder removes what it needs to itself.
The code stays as it is, now for a measured reason rather than an assumed one.

**What this does NOT establish.** Four seeds. The AUC direction (3 of 4, +0.0035) is too small to
call, and a larger seed budget could resolve a genuine small positive effect. It also does not show
the encoder is *fully* shift-invariant — only that explicit correction adds nothing on top of it.

### Methodology note: concurrency on MPS bought almost nothing

Eight runs were executed as 4 concurrent processes sharing the GPU. Measured honestly against a
sequential baseline:

| quantity | value |
|---|---|
| wall clock, 8 runs, 4 workers | **1,159 s** |
| mean per run under 4-way contention | 565 s |
| solo reference per run (E008, `10band_seed0`) | 184.5 s |
| sequential estimate, 8 x solo | 1,476 s |
| **throughput speedup vs sequential** | **1.27x** |

Each run slowed by **3.06x** to gain 4x parallelism, netting 1.27x. **A single process already
largely saturates the GPU for this model size**, so process-level concurrency is close to pointless
here. The lever that would actually help is a larger batch size, which is refused for these arms
because it would break comparability with E008.

The script originally reported "3.90x", computed as sum-of-run-seconds over wall clock. **That metric
is circular** — contention inflates each run's own duration, so it approaches Nx for N workers even
if the GPU serialised everything perfectly. Corrected in the script and in the record.

## E014 — The matched 2x2 and average precision: "nearly all thresholding" fails twice over

**Why this experiment exists.** Review findings `RD-20260729-03` and `RD-20260729-08` identified one
missing computation between them. Every threshold-free number in the project was ROC-AUC, although
this project's own doctrine (notebook 05 Step 6) argues average precision is the right metric under
class imbalance because it ignores true negatives — the same reason `accuracy` is banned here. And the
much-quoted "classical at oracle recovers N% of learned F1" compared classical-at-oracle against
learned-at-honest-threshold, which is not a matched comparison.

`scripts/run_matched_metrics.py` → `artifacts/13_matched_metrics_record.json`. No training: the saved
notebook 05 checkpoint is re-scored and the classical scorer recomputed, both behind gates.

**Scope, and it is a real limit.** The learned arm is notebook 05's checkpoint — **13 bands, seed 0**,
the only saved weights in the project. Per landmine 16 that makes everything below **narrative, not a
result**. The 4-seed arms cannot be re-scored because their weights were not kept.

**Two gates passed before any number was accepted.** Learned honest F1 reproduced notebook 05's
stored per-city values to **0.000046**. Classical figures cross-checked against E005: honest F1
-0.00002, oracle ceiling -0.00000, ROC-AUC **-0.00121**.

> **Recorded disagreement.** My classical ROC-AUC is 0.80741 against E005's stored 0.80863, a
> difference of 0.00121. This script restricts both arrays to finite score values before scoring;
> notebook 04 evidently handled non-finite entries slightly differently. The gap is three orders of
> magnitude below any claim made from it and changes no conclusion, but it is recorded rather than
> reconciled away. **Trust the stored E005 figure for E005's claims and this one for E014's.**

### The matched 2x2 (RD-20260729-08) — it did not previously exist

| arm | honest threshold | oracle threshold | lost to thresholding |
|---|---|---|---|
| classical `absdiff_corrected` | 0.2371 | 0.3136 | **24.4%** |
| learned (13 band, seed 0) | 0.3576 | 0.4143 | **13.7%** |
| **ratio, learned / classical** | **1.508x** | **1.321x** | — |

**This settles the question the earlier decomposition got wrong.** Give *both* arms a per-pair oracle
threshold — perfect calibration for each, so thresholding is removed as a variable entirely — and the
learned model is still **1.32x** better. In plain terms: the neural network is not mainly winning
because its cutoff was chosen more cleverly. Take the cutoff advantage away completely and most of
the gap remains.

A second reading falls out of the same table: the learned arm loses **13.7%** of its achievable F1 to
threshold choice while the classical arm loses **24.4%**. The learned model is not just better, it is
*less threshold-sensitive* — a property nothing in the project had measured.

### Average precision (RD-20260729-03) — the metric choice was carrying the conclusion

| arm | mean ROC-AUC | mean average precision |
|---|---|---|
| classical `absdiff_corrected` | 0.80741 | 0.28252 |
| learned (13 band, seed 0) | 0.84746 | 0.37757 |
| **ratio, learned / classical** | **1.050x** | **1.336x** |
| test cities where learned wins | 7 of 10 | **9 of 10** |

**The two metrics disagree by a factor of six on the size of the ranking advantage** — 5% against
34%. Average precision is the more informative one here, and it is the one this project's own
notebook argued for: at 3.22% prevalence, ROC-AUC is dominated by how well a score ranks the vast
negative majority, which is easy and uninformative. What a user cares about is the quality of the
positives the detector actually flags, and that is what average precision measures.

**So E011's conclusion fails on two independent grounds, and both were avoidable.** It was computed
on the wrong arm — one unlucky restart instead of four seeds (`RD-20260729-01`) — *and* in the wrong
metric (`RD-20260729-03`). Either error alone would have overturned it. Corrected on the same single
seed, in the right metric, the ranking advantage is 1.336x and wins 9 of 10 cities. Corrected on the
4-seed 10-band arm in ROC-AUC it is 1.1235x and wins 9 of 10. Every honest version of this comparison
shows a **real ranking advantage**, and the version the project published was the only one that did
not.

**What remains genuinely unmeasured.** Average precision for the **13-band headline arm across
seeds**, and the matched 2x2 for any 4-seed arm. `remsense.experiment` now computes average precision
natively and warns when a selected threshold sits at the grid boundary (`RD-20260729-04`), so the next
multi-seed run closes both. That run is the outstanding item on R5.

## E015 — The falsified index prediction, explained analytically: wrong invariance, and one channel is redundant

**Why this entry exists.** E005's falsified prediction — that index-space change detection would be
the *most* nuisance-robust scorer, when it came last of six — has been the project's oldest open
question. It had three UNVERIFIED candidate causes. Two are now settled with algebra and a
verification, no new training. Source: `guidance/OPENQ_run1_unresolved_questions_2026-07-29.md`,
independently re-derived and re-measured here before being written down.

### The identity everything follows from

Every two-band normalised difference is a squashed log band ratio:

```
ND(h, l) = (h - l) / (h + l) = tanh( 0.5 * ln(h / l) )
```

**VERIFIED** to 3.3e-16 on 200,000 random band pairs.

### (a) The prediction relied on the wrong kind of brightness — this is the main answer

The reasoning chain was: E003 proved indices are brightness-invariant; E004 proved brightness is the
dominant nuisance; therefore indices should be most robust. Every link is true and the conclusion is
still wrong, because **the two links mean different things by "brightness".**

Scale both bands by a factor `k` — a *multiplicative* change, such as an illumination gain:

```
ln(k*h / k*l) = ln(h / l)          the index is unchanged, exactly
```

Add a constant `c` to both bands — an *additive* change, which is what a sensor or atmospheric offset
does:

```
ND(h + c, l + c) = (h - l) / (h + l + 2c)
```

The numerator survives; the denominator does not. The index is **shrunk toward zero by a factor
`(h+l)/(h+l+2c)` that differs for every pixel**, most severely on dark pixels. There is no constant
you can subtract afterwards to undo it, because the damage is pixel-dependent.

**And the nuisance this project measured is additive.** `changedet.estimate_radiometric_offset`
returns `median(date2) - median(date1)` per band — an additive DN shift, measured at **-654 to +609
DN** (E004). The best classical scorer works by *subtracting* it. So the dominant nuisance in OSCD is
precisely the one kind of brightness change normalised differences are **not** invariant to.

**The index arm was also structurally denied the fix.** `cva_indices` is the only scorer in the
project with no `correct_offset` variant, and there is no clean way to add one: the offset lives in DN
space, and by the time you are in index space the pixel-dependent compression has already happened.
So E005 compared *offset-corrected raw bands* (AUC 0.809) against *uncorrected indices* (AUC 0.704).
The offset correction is worth **+0.171 mean AUC** elsewhere in this project (E004, E013) — the same
order as the entire **0.104** deficit being explained.

**Verdict: the falsified prediction was substantially a protocol artefact, not a fact about index
spaces.** In plain terms: the indices were never given the fix the winning scorer got, and they were
being asked to cancel a nuisance they are mathematically incapable of cancelling. The prediction was
not unlucky; it was mis-specified. **UNVERIFIED** how much of the 0.104 this accounts for — the clean
test is to build the index cube from offset-corrected bands and re-run, which is minutes of compute
and is now the top-ranked follow-up.

### (b) NDBI is not correlated with NDWI and MNDWI — it is an exact function of them

Take `artanh` of the identity: `artanh(ND(h,l)) = 0.5*(ln h - ln l)`. In `artanh` coordinates every
two-band index is a **linear** functional of the log-band vector. Over
`(ln B02, ln B03, ln B04, ln B08, ln B11)`, dropping the factor 0.5:

| index | B02 | B03 | B04 | B08 | B11 |
|---|---|---|---|---|---|
| NDVI  | 0 | 0 | -1 | +1 | 0 |
| NDWI  | 0 | +1 | 0 | -1 | 0 |
| MNDWI | 0 | +1 | 0 | 0 | -1 |
| NDBI  | 0 | 0 | 0 | -1 | +1 |

`NDWI - MNDWI = (0, 0, 0, -1, +1) = NDBI`. So `artanh(NDBI) = artanh(NDWI) - artanh(MNDWI)`
identically, which in index space is the tanh subtraction formula:

```
NDBI = (NDWI - MNDWI) / (1 - NDWI * MNDWI)
```

**VERIFIED three ways.** Max absolute error **4.5e-15** on 200,000 random band triples; **2.2e-16**
over 159,120 real pixels of OSCD `paris` computed in float64; and **8.9e-08** through the project's
own `remsense.indices.normalized_difference`, which casts to float32 — that residual is the float32
cast, not the algebra.

Rank of the `artanh`-transformed, mean-centred index cube on real OSCD pixels, in float64:

| channels | singular values | independent directions |
|---|---|---|
| NDVI, NDWI, MNDWI, NDBI | 100.6, 76.2, 17.8, **2.6e-13** | **3** |
| the same + BSI | 101.2, 80.6, 23.7, 6.0, **2.7e-13** | **4** |

The smallest singular value is **2.6e-15 relative to the largest** — machine zero. BSI adds a real
fourth direction because it is not a two-band normalised difference, so it is not linear in log bands.

**Consequences.** `cva_indices` computes a Euclidean norm over **5 channels carrying 4 degrees of
freedom**, against `cva`'s 13 bands, and the five indices touch only **{B02, B03, B04, B08, B11} — 5
of the 13 available bands**. One channel is pure redundancy: it contributes nothing but adds its own
noise to the norm, and it double-counts the NDWI/MNDWI directions.

**A methodological note worth keeping.** E005 called these "five *correlated* indices". That was too
weak, and the weaker word hid the finding: correlation is a property of a dataset, redundancy is a
property of the definitions, and only the second is checkable by algebra alone. This was verifiable
from day one with no data at all.

### What changed in the code

`INDEX_SUBSET` in `scripts/run_a3_adaptive.py` is unaffected (it does not use indices), but the
project's documented 5-index cube is now recorded as a 4-degree-of-freedom object, and
`remsense.indices.INDEX_SPECS` carries the redundancy note so nobody rebuilds the same cube.
**Notebook 04 is deliberately not re-executed** — E005's measurement stands as the historical record,
and the correction is carried here and in the docstring rather than by rewriting a published result.

## E016 — The |offset| pre-flight check, tested out-of-sample for the first time: it does not hold up

**Why this experiment exists.** `RD-20260729-07` observed that E010 found a *second* nuisance axis —
seasonal misalignment predicts AUC at r = -0.374 while being uncorrelated with |offset| (r = +0.132) —
and filed it as a secondary note. Two predictors that are individually informative and mutually
orthogonal should together beat either alone, and the review called a two-variable pre-flight check
"the cheapest available improvement to the project's central contribution". The per-pair table in
`artifacts/09_seasonal_record.json` is complete, so this needed no new compute.

Fit on the 14 train pairs by least squares, report on the 10 held-out test pairs.

| model | train R² | **test R²** | test MAE | test rank rho |
|---|---|---|---|---|
| \|offset\| only | 0.3504 | **-0.0295** | 0.0864 | +0.042 (p = 0.907) |
| seasonal misalignment only | 0.1440 | 0.0769 | 0.0791 | +0.238 (p = 0.508) |
| **both** | 0.4377 | **0.0835** | 0.0808 | **+0.297** (p = 0.405) |

### The finding is not the one the review expected, and it is more important

The second axis does help, in the predicted direction: held-out R² moves from **-0.03 to +0.08** and
rank correlation from **+0.04 to +0.30**. But that is a small improvement to something that turns out
not to work.

**A test R² of -0.0295 is worse than predicting the mean.** On held-out pairs, |offset| alone has
essentially no predictive power: rank correlation +0.042 with p = 0.907. In plain terms, if you handed
this check a new city and asked it to tell you whether differencing would work there, it would be no
more useful than a coin flip.

**And here is why nobody noticed: every figure the project has ever published for this relationship
was measured in-sample.**

| figure | scorer | sample | kind |
|---|---|---|---|
| -0.797 | naive single-band NIR | n = 14 | in-sample |
| -0.605 | offset-corrected (nb03) | n = 14 | in-sample |
| -0.592 | offset-corrected (nb04, independent code) | n = 14 | in-sample |
| -0.442 | offset-corrected (E010) | n = 24 | in-sample |
| **-0.230 (p = 0.523)** | offset-corrected | **n = 10 test pairs** | in-sample, and already weak |

The two-pipeline reproduction that E010 called "the strongest evidence in this whole thread" — -0.605
against -0.592 — reproduced a **fitting** correlation twice. That confirms the arithmetic was right
both times; it says nothing about generalisation, and the project treated it as if it did. **This is
the first out-of-sample evaluation the diagnostic has ever received.**

### What this does and does not overturn

**Does not:** the offset *correction* is untouched and remains the project's best free win — it lifts
mean AUC 0.660 → 0.830, is validated as label-free, and E013 showed the learned encoder internalises
it. Correcting the offset works. This entry is only about **predicting scene difficulty from |offset|
beforehand**, which is a different claim.

**Does:** |offset| should no longer be described as a working pre-flight check. It is a
**within-sample correlate of detector quality with no demonstrated out-of-sample skill.** Every
document calling it a "pre-flight check" or a "genuine confidence signal" now overstates it.

**Answering the review's sharp question 7 — "what would make you abandon the |offset| pre-flight
check?"** This measurement would, and it arrived before the threshold was written down, which is the
wrong order. Recorded now for the replacement claim: **a scene-difficulty predictor earns the name
"pre-flight check" only if it achieves held-out R² > 0.25 and held-out rank rho > 0.5 on the 10 test
pairs.** The two-predictor model reaches 0.08 and 0.30 and does not qualify.

**Caveats, and they cut both ways.** Fitting on 14 points and testing on 10 is very small; a test R²
computed on 10 observations is itself high-variance, so this is not proof of *no* relationship. But
the burden of proof runs the other way: the project asserted a usable diagnostic on in-sample
evidence, and the first out-of-sample check does not support it. Two predictors on 14 fitting points
is also the most the data supports — a third would be fitting noise.

## E017 — Three sharp questions answered from existing data: one confound caught, one control passed, one remedy falsified

**Why this entry exists.** The research-director's review posed eight sharp questions and marked
several CHEAP — answerable from artifacts already on disk. Three were, and the answers are more
interesting than the questions. No training in any of the three.

---

### (a) Sharp question 3 — is the learned gain concentrated where nuisance breaks the classical detector? **NO**

The review proposed a mechanism it thought would be "a sharper, better-supported and more transferable
claim than 1.82x": the encoder buys nuisance robustness where nuisance dominates, and little elsewhere.
Evidence offered: the two largest AUC gains, `saclay_w` (+0.299) and `norcia` (+0.197), are the two
pairs where the classical scorer is worst.

Tested on the 10-band 4-seed arm A, per-city AUC gain against each candidate predictor:

| gain vs | Pearson r | p | Spearman rho | p |
|---|---|---|---|---|
| classical AUC (weakness) | **-0.659** | **0.038** | -0.418 | 0.229 |
| \|offset\| | +0.080 | 0.827 | -0.139 | 0.701 |
| seasonal misalignment | +0.288 | 0.420 | -0.085 | 0.815 |

At first reading the mechanism looks confirmed — gain tracks classical weakness at p = 0.038 — and
**neither nuisance axis predicts anything at all**, which already contradicts the stated mechanism:
if the encoder were buying nuisance robustness, |offset| should predict where it pays off.

**But the surviving correlation is a ceiling artefact.** The maximum possible AUC gain is
`1 - classical AUC`, so a pair with classical AUC 0.909 has only 0.091 of headroom while `saclay_w`
has 0.422. A negative correlation is partly forced by arithmetic. Dividing the gain by the available
headroom removes it:

| relationship | r | p |
|---|---|---|
| raw gain vs classical AUC | -0.659 | 0.038 |
| **gain / headroom** vs classical AUC | **+0.171** | **0.637** |

**Verdict: the mechanism is not supported, and what replaces it is simpler.** The learned model
captures a roughly **constant fraction of whatever AUC headroom remains** — 0.44 to 0.87 across the
nine cities where it wins, and the fraction is uncorrelated with how weak the classical detector is.
Plainly: it is not seeking out the baseline's failures, it is uniformly better by about the same
proportion of what is left to gain.

That is a better description than either "1.82x" or the review's mechanism, and it makes a falsifiable
prediction for any new scene: expect roughly 60% of the classical detector's remaining headroom.

`valencia` is the sole exception at **-0.245 of headroom** — it goes backwards. See RD-20260729-06.

> **Caution kept in.** n = 10, and `gain ≈ 0.62 x (1 - classical AUC)` is nearly deterministic, which
> is why excluding `valencia` gives r = -0.974 on the raw quantity. That near-perfect fit is the
> signature of the constant-fraction relationship, **not** evidence for targeting weakness. Reporting
> the raw r without the headroom normalisation would have been a textbook ceiling-effect error.

---

### (b) Sharp question 6 — is `oracle_rate` reaching 98.2% of the ceiling about change rates, or about any per-pair free parameter? **About the rates. The claim survives.**

A3's motivating number is that setting each scene's percentile from its **true** change rate reaches
98.2% of the per-pair oracle-best F1, which is what licenses "the whole problem reduces to change-rate
prediction". The review asked whether *any* per-pair free parameter would do as well on 10 pairs.

Permutation control: give each pair a change rate drawn from a **different** pair, so the threshold
stays per-pair and free but is no longer that pair's own truth. 2,000 permutations, none fixed.

| threshold source | mean F1 | % of ceiling |
|---|---|---|
| the pair's own true rate | **0.30790** | **98.18%** |
| a *permuted* rate from another pair | 0.21398 ±0.02776 | 68.23% |
| single percentile transferred from train | 0.23708 | 75.56% |

`p(permuted >= own) = 0.0000` over 2,000 draws.

**Verdict: the 98.2% is a fact about the rate being correct, not about per-pair freedom.** And note
the sharper detail: a *wrong* per-pair rate (0.214) is **worse than one fixed percentile for
everything** (0.237). Per-scene adaptivity is not intrinsically valuable here — it is only valuable if
the estimate is right, which is exactly why calibration and not adaptivity is the open problem. A3's
framing stands, now with a control behind it.

---

### (c) E015's clean test — does offset-correcting the bands before building indices close the deficit? **NO. It widens it.**

E015 established analytically that normalised differences are invariant to *multiplicative* brightness
change but not to the *additive* offset this project measured, and that `cva_indices` was the only
scorer with no offset-corrected variant. The obvious remedy — subtract the per-band offset in DN space,
*then* compute the indices — was recorded as the top follow-up. Both the collaborator's guidance
("I would bet most of the gap is here") and E015 expected it to close much of the 0.104 deficit.

Mean test AUC over the 10 held-out pairs:

| scorer | mean AUC | deficit vs winner |
|---|---|---|
| `cva_indices` as published | 0.7016 | +0.1058 |
| indices built from **offset-corrected** bands | **0.6774** | **+0.1300** |
| the same, with the redundant NDBI channel dropped | 0.6800 | +0.1274 |
| `absdiff_corrected` (the winner) | 0.8074 | — |

**The correction makes the index scorer worse, on 6 of 10 pairs and in the mean.** `lasvegas` falls
0.8980 → 0.7445 and `brasilia` 0.8248 → 0.7238. The deficit does not close by "most"; it widens by
23%.

**So E015's analysis is half right and its remedy is wrong.** The algebra stands — indices provably
cannot cancel an additive offset, and that part is verified to 3.3e-16. What is now falsified is the
inference that the missing offset correction *therefore accounts for* the deficit. It does not.

**Why, UNVERIFIED but the obvious candidate.** The offset correction is designed for a *difference*
scorer, where the nuisance enters exactly where the correction is applied and subtracting it is
algebraically right. A normalised difference divides by `(h + l)`. Subtracting a constant from one
date's bands leaves them no longer physically meaningful reflectances, shrinks the denominator, and can
drive it toward zero — so the correction trades a nuisance the index partly tolerates for a numerical
instability it does not. Testing that would mean measuring index variance against denominator
magnitude, which is sharp question 4 and remains open.

**Dropping the redundant NDBI channel: +0.0026 AUC.** Positive, negligible, and in the predicted
direction — removing an exactly-redundant channel removes its noise contribution and nothing else
(E015). It is the cleanest confirmation available that the redundancy is real, and also a
demonstration that the redundancy was never the cause of the deficit.

**What this leaves.** The index-space failure is **still unexplained**. Two of its three candidate
causes are now eliminated rather than confirmed: it is not the missing offset correction (this entry),
and it is not the channel redundancy (+0.0026). The surviving candidate is the original second one —
normalised differences discard absolute magnitude, and for new concrete the magnitude may *be* the
signal — plus sharp question 4's noise-amplification-on-dark-pixels mechanism, which E009's 88x
standardisation finding suggests may be the same phenomenon. That is now the single best-motivated
open question in the project.

## E018 — The headline arm, fully measured: R5 closed, determinism confirmed, RD-04 dismissed

**Why this run.** After `RD-20260729-02` restored the 13-band configuration as the headline, that arm
had no average precision, no threshold-free metric across seeds, and no oracle ceiling — so the
score-versus-threshold decomposition was unmeasured for the arm carrying the project's headline. That
gap is what re-opened R5. One run closes it. `scripts/run_headline_arm.py` →
`artifacts/14_headline_arm_record.json`, plus `scripts/run_threshold_sweep.py` →
`artifacts/15_threshold_sweep_record.json` re-scoring the saved checkpoints.

Configuration held **identical to E008** — including the threshold grid, deliberately, so the run
doubles as a determinism check. Checkpoints saved this time (`RD-20260729-05`).

### 1. Determinism: confirmed exactly, on a second arm

| seed | E008 stored F1 (`run_ablations.py`) | this harness (`remsense.experiment`) | deviation |
|---|---|---|---|
| 0 | 0.39008 | 0.39008 | **0.000000** |
| 1 | 0.33856 | 0.33856 | **0.000000** |
| 2 | 0.40441 | 0.40441 | **0.000000** |
| 3 | 0.38081 | 0.38081 | **0.000000** |

Two independently written implementations, now agreeing exactly on **both** arms — 8 runs in total.
`RD-20260729-09` is confirmed and landmine 10's corrected wording stands. Practical consequence:
stored arms are valid pairing partners, so future paired experiments need only run the new arm.
The caveat remains what it was — observed on this machine, this torch build, this workload.

### 2. The headline arm in every metric (13 bands, 4 seeds)

| seed | F1 | pooled F1 | ROC-AUC | average precision | threshold |
|---|---|---|---|---|---|
| 0 | 0.39008 | 0.52723 | 0.92210 | 0.48117 | 0.950 |
| 1 | 0.33856 | 0.34092 | 0.87822 | 0.40175 | 0.750 |
| 2 | 0.40441 | 0.45831 | 0.89703 | 0.40914 | 0.775 |
| 3 | 0.38081 | 0.49476 | 0.88836 | 0.43180 | 0.925 |
| **mean** | **0.37846** ±0.02453 | **0.45530** ±0.07040 | **0.89643** ±0.01625 | **0.43096** ±0.03103 |

### 3. The decomposition R5 was waiting for — and it settles the question

| metric | classical | learned | ratio |
|---|---|---|---|
| F1, honest thresholds | 0.23710 | 0.37846 | **1.596x** |
| F1, **both arms at oracle thresholds** | 0.31360 | 0.45650 | **1.456x** |
| **average precision** (threshold-free) | 0.28252 | 0.43096 | **1.525x** |
| ROC-AUC (threshold-free) | 0.80863 | 0.89643 | 1.109x |

**Read the middle two rows together, because they agree and that is the point.** Average precision is
threshold-free and gives **1.525x**; F1 with thresholds honestly chosen gives **1.596x**. Those are
almost the same number. Give *both* arms a perfect per-scene threshold — removing calibration entirely —
and the learned model still wins by **1.456x**.

**So the advantage is a ranking advantage, essentially in full.** Threshold placement accounts for
1.596 / 1.456 ≈ **10%** of it. The withdrawn claim said "nearly all". It was wrong by roughly an order
of magnitude, and the arm it was measured on was not the headline arm.

**ROC-AUC is the outlier at 1.109x, and that is now explained rather than puzzling.** At 3.22%
prevalence it is dominated by ranking the easy negative majority, exactly as `RD-20260729-03` argued
from Davis & Goadrich and as E014 first measured. Every threshold-free comparison in this project
before E014 used it, which is why the ranking advantage looked small.

**Pre-registered predictions, scored.** (1) Determinism — **HELD**, exactly. (2) AP ratio would exceed
the ROC-AUC ratio — **HELD**, 1.525x against 1.109x. (4) The learned arm would lose less than 24.4% of
achievable F1 to threshold choice — **HELD**, 17.1%. (3) was recorded as untestable here and remains so:
no 10-band average precision exists, because those weights were discarded.

### 4. Pooled versus mean-per-pair, reported side by side for the first time (RD-20260729-06)

Pooled F1 is **0.45530**, mean-per-pair F1 is **0.37846** — a gap of **+0.077**, comparable to the
entire A2 band effect. Pooling sums the confusion counts, so cities with a lot of change dominate;
the mean weights every city equally and is dragged down by small-change scenes such as `valencia`.
Neither is wrong and they answer different questions: pooled says "of all the change in the test set,
how much did we find", mean-per-pair says "how well does this do on a typical city". **The project has
only ever reported the second.** Both are now recorded per run.

### 5. RD-20260729-04 — the censored grid cost nothing

`13band_seed0` selected exactly the grid maximum 0.95, so its F1 might have been a censored value.
Re-scoring the saved weights against a grid extended to **0.999** (82 points, threshold still chosen on
the 3 validation cities only):

| seed | original grid | extended grid | moved? |
|---|---|---|---|
| 0 | 0.950 → F1 0.39008 | 0.950 → F1 0.39008 | no |
| 1 | 0.750 → F1 0.33856 | 0.750 → F1 0.33856 | no |
| 2 | 0.775 → F1 0.40441 | 0.775 → F1 0.40441 | no |
| 3 | 0.925 → F1 0.38081 | 0.925 → F1 0.38081 | no |

**0 of 4 thresholds moved. Mean F1 delta 0.00000.** Seed 0's boundary selection was a genuine optimum
on validation, not an artefact of where the search stopped. The finding was a reasonable inference from
the visible evidence and the measurement dismisses it — which is the cheapest possible outcome, and it
was only checkable because the checkpoints were saved.

The gate on this: re-scored test F1 reproduced the run record to **0.000000** on all four seeds, so the
re-scoring path is the same pipeline with the same weights.

### What remains open

Average precision for the **10-band** arm, which would settle whether A2 is a ranking effect or a
calibration effect — the research-director's own prediction was that 13-band AP would sit slightly
*below* 10-band AP. Those weights are gone, so it needs a re-run: 4 seeds, ~11 minutes, and it is now
the cheapest remaining question in the project. Checkpoints will be saved.

## E019 — The published OSCD comparison, finally VERIFIED: the project sits at the patch-based baseline

**Why this entry exists.** `RD-20260729-15` observed that D-30's no-unfetched-figures policy had
hardened into *never fetching one*, so this project asserted five separate times that "published
deep-learning results on OSCD are believed substantially better — UNVERIFIED" while declining to check.
D-30 forbids quoting a figure that was never fetched; a fetched figure becomes VERIFIED, so fetching
was always permitted. The research-director located the reference but reported that **the PDF did not
parse** in its fetch, so it handed over a citation and explicitly no number.

**It parses locally.** Downloaded and extracted with `pdftotext -layout`.

**Source, VERIFIED.** Rodrigo Caye Daudt, Bertrand Le Saux, Alexandre Boulch, "Fully Convolutional
Siamese Networks for Change Detection", ICIP 2018. Affiliations DTIS/ONERA Université Paris-Saclay and
LTCI/Télécom ParisTech. Fetched 2026-07-29 from
`https://rcdaudt.github.io/files/2018icip-fully-convolutional.pdf`.

### Their Table 1, OSCD rows, transcribed verbatim (values are percentages)

| data | network | Prec. | Recall | Global | F1 |
|---|---|---|---|---|---|
| OSCD-3 ch. | Siam. [3] | 21.57 | 79.40 | 76.76 | 33.85 |
| OSCD-3 ch. | EF [3] | 21.56 | 82.14 | 83.63 | 34.15 |
| OSCD-3 ch. | FC-EF | 44.72 | 53.92 | 94.23 | **48.89** |
| OSCD-3 ch. | FC-Siam-conc | 42.89 | 47.77 | 94.07 | 45.20 |
| OSCD-3 ch. | FC-Siam-diff | 49.81 | 47.94 | 94.86 | 48.86 |
| OSCD-13 ch. | Siam. [3] | 24.16 | 85.63 | 85.37 | 37.69 |
| OSCD-13 ch. | EF [3] | 28.35 | 84.69 | 88.15 | 42.48 |
| OSCD-13 ch. | FC-EF | 64.42 | 50.97 | 96.05 | 56.91 |
| OSCD-13 ch. | FC-Siam-conc | 42.39 | 65.15 | 93.68 | 51.36 |
| OSCD-13 ch. | **FC-Siam-diff** | 57.84 | 57.99 | 95.68 | **57.92** |

`[3]` is the OSCD dataset paper's own patch-based baselines. "Global" is global accuracy — a metric
this project bans as `accuracy_diagnostic_only`, and at 3.22% prevalence its 96.05% is exactly the
inflation landmine 5 warns about.

### The split is identical to ours, which is what makes this comparable at all

Quoted: *"we split the data in train and test groups as recommended by the dataset's creators: fourteen
images were used for training and ten images were used for testing."* **Same 14/10 city split.** Both
band configurations are reported, so the 13-channel row is the like-for-like one.

### Where this project actually sits

| detector | F1 (%) | note |
|---|---|---|
| this project, classical `absdiff_corrected` | 23.71 | mean per pair |
| published patch-based `Siam. [3]`, 13 ch | 37.69 | pooled or averaged UNVERIFIED |
| **this project, learned 13-band 4 seeds — mean per pair** | **37.85** | E018 |
| published patch-based `EF [3]`, 13 ch | 42.48 | |
| **this project, learned 13-band 4 seeds — pooled** | **45.53** | E018 |
| published `FC-Siam-conc`, 13 ch | 51.36 | |
| published `FC-EF`, 13 ch | 56.91 | |
| published `FC-Siam-diff`, 13 ch | **57.92** | best |

**The belief was right, and now it has a number.** The best published F1 on this dataset and split is
**57.92**, against this project's 37.85 mean-per-pair or 45.53 pooled. Published work is roughly
**1.3x to 1.5x better** than the model here, depending on which of our own two metrics is the right
comparison. Plainly: this project's detector is real and works, and it is well short of the field.

**A striking coincidence worth recording.** Their best architecture, FC-Siam-diff, is described as
concatenating *"the absolute value of their difference"* from the two shared-weight encoding streams.
**That is this project's `SiameseUNet`**, arrived at independently — the same comparison operator, on
the same dataset, and it is also the best of their three. Theirs has 4 pooling levels against our 3
and is correspondingly larger; ours is 269k parameters. Independent convergence on the published best
architecture is a better outcome than the F1 gap suggests.

**And our mean-per-pair F1 (37.85) is almost exactly the patch-based `Siam. [3]` baseline (37.69)** —
the method the paper says its own architectures "far outperform". That is a useful, deflating
calibration: a fully convolutional Siamese network trained on a laptop for 24 epochs lands where the
2018 patch-based precursor did, not where the 2018 fully convolutional models did.

### What is still NOT comparable, stated explicitly

- **Pooled versus mean-per-pair is UNVERIFIED.** The paper says the table gives "precision, recall and
  F1 rate from the point of view of the 'change' class" and does not state whether the confusion counts
  are pooled over the ten test images or averaged per image. A single "Global" accuracy column is
  *consistent with* pooling but does not establish it. This matters: our own two conventions differ by
  **+0.077 F1** (E018), which is larger than the entire A2 band effect. **Both of ours are reported
  above rather than picking the flattering one.**
- **Training budget unstated.** They used an Nvidia GTX1070; epochs, learning rate and schedule are not
  in the extracted text. Our arms are 24 epochs on MPS, chosen to fit a laptop session.
- **Architecture differs** in depth as described above, and their skip-connection variants were tuned.
- We report a **4-seed spread** (±0.025); the paper reports single numbers with no spread, so its
  values cannot be placed inside or outside our interval.

### Consequence for D-30 and the project's own text

D-30 stands as written and is vindicated — no figure was ever invented. What was wrong was the
*behaviour* it encouraged. **Five statements across `README.md`, `SESSION_REPORT.md`,
`05_learned_record.json` and two notebooks asserted a comparative belief that one fetch settled.** Those
have been updated to cite E019. The general rule to carry forward: a belief that is cheap to check and
repeatedly asserted should be checked, and "UNVERIFIED" is a label for things that are *costly* to
verify, not a licence to leave easy ones unverified indefinitely.

---

## E020 — Quantification: the task was named correctly, the estimator works, and the honest protocol still declines it

**Artifact:** `artifacts/16_quantification_record.json` · **Script:** `scripts/run_quantification.py`
**Closes:** `RD-20260729-14` · **Cost:** 3.3 s, CPU only, no training

### Why this exists

E012 measured that handing `percentile_threshold` a scene's **true** change rate reaches **98.18% of
the achievable F1**, and that a least-squares regression of log rate on label-free scene features
cannot supply it: predictions spanned 0.84%–2.56% against a truth spanning 0.44%–9.92%. The project
logged this as "calibrated label-free change-rate prediction" and left it open as its top item.

`RD-20260729-14` and the research collaborator independently named the task: estimating an
unlabelled sample's class prevalence from a scorer fitted elsewhere is **quantification**, a
25-year-old subfield, and E012's failure is its textbook one. Both attributions were flagged as
unverified against primary text, so that came first.

### Part 0 — the attributions, checked before anything was built

| claim | status | what was checked |
|---|---|---|
| SLD / EM prior correction — Saerens, Latinne, Decaestecker, *Neural Computation* 14(1):21–41, 2002, doi:10.1162/089976602753284446 | **VERIFIED** | MIT Press record, PubMed 11747533, and the DOI as cited in Kloos et al.'s reference list |
| BBSE — Lipton, Wang, Smola, "Detecting and Correcting for Label Shift with Black Box Predictors", ICML 2018, **PMLR 80:3122–3130** | **VERIFIED** | PMLR proceedings page. Inverts the source confusion matrix; requires label shift and an invertible matrix; works with biased, inaccurate or uncalibrated predictors |
| Adjusted Count formula `p = (c - fpr) / (tpr - fpr)` | **VERIFIED** | Kloos, Karch, Meertens, Scholtus, de Rooij, "Continuous Sweep for Binary Quantification Learning", arXiv:2308.08387v2, Eq. (10): `(c_CC - (1 - p_-)) / (p_+ - (1 - p_-))` with `p_+` = tpr and `p_-` = tnr, which is the same expression |
| Forman 2008, *Data Mining and Knowledge Discovery* **17(2):164–206**, doi:10.1007/s10618-008-0097-y | **VERIFIED** bibliographically; elaborates Classify-and-Count, Adjusted Count, T50, MAX | Springer record and Kloos et al. ref [20]. The primary PDF is paywalled and was **not** fetched, so its own wording is UNVERIFIED — the formulas above are verified against Kloos et al.'s formal restatement, not against Forman's text |

**Three corrections to the collaborator's summary**, all of which changed the implementation:

1. **Median Sweep is Forman 2006, not 2008** — "Quantifying Trends Accurately despite Classifier
   Error and Class Imbalance", KDD '06, pp. 157–166, doi:10.1145/1150402.1150423, cited as ref [13]
   by Kloos et al. specifically for the median-of-adjusted-counts construction. The 2008 journal
   paper elaborates the family; it is not where the method appears.
2. **Median Sweep has a guard the summary omitted.** It does *not* use every threshold. It discards
   every threshold whose `tpr - fpr` fails to exceed **1/4** *before* taking the median, because
   those carry the worst `1/(tpr - fpr)` amplification. Kloos et al. note the value is heuristic.
   Implemented as `min_separation`, defaulting to 0.25, with the surviving count always reported.
3. **Adjusted Count's variance has a closed form**, from Kuha and Skinner (1997),
   doi:10.1002/9781118490013.ch28 — who also proposed the correction itself *before* Forman, in
   survey methodology:

   ```
   V = [p*tpr*(1-tpr) + (1-p)*fpr*(1-fpr)] / [n * (tpr - fpr)^2]
   ```

   This turned out to matter more than the estimators, for the reason in Part 2.

A fourth, smaller correction: the summary listed SLD under Classify-Count-Correct. Kloos et al.
class it under **Distribution Matching**. SLD is not implemented here — see "what remains open".

### Part 1 — the analytic account of E012's collapse, before any measurement

A detector flagging at a fixed threshold turns true prevalence `p` into an observed fraction

```
c = p*tpr + (1-p)*fpr
```

which is affine in `p` with **slope `tpr - fpr`**. Below 1 for any imperfect detector, so counting
positives *systematically compresses* prevalence variation by a known factor. This is arithmetic and
is now pinned by `tests/test_changedet.py::test_count_compression_equals_the_slope`.

Two consequences were written down before running anything, and both survived:

**A percentile threshold is degenerate for this purpose.** It flags the same fraction of every scene
by construction, so its count carries *no* information about prevalence. Measured across the 10 test
scenes at the 97.5th percentile: observed-rate span **2.7e-05**. So quantification requires a cutoff
fixed in **score units**, and E012's per-scene percentile could never have supported it.

**The threshold that estimates the rate need not be the threshold that draws the map.** Estimation
wants max `tpr - fpr` (Youden's J) to minimise amplification; the map gets its own cutoff from the
estimate. Both are reported separately throughout.

### Part 2 — the raw arm failed, and the failure was structural

Calibrated on the 14 train pairs, applied to the 10 test pairs, `absdiff_corrected` in DN:

| estimator | rate MAE | rate span | Spearman rho | test F1 |
|---|---|---|---|---|
| `source_pooled_rate` (the non-adaptive prior) | 0.03157 | 0 | undefined | 0.22887 |
| `cc_at_youden` | 0.25103 | 0.57265 | −0.151 | 0.23112 |
| `acc_at_youden` | 0.21609 | 0.74035 | −0.190 | 0.15599 |
| `acc_at_deployed` | 0.08232 | 0.33383 | +0.031 | 0.19847 |
| `median_sweep` | 0.22493 | 0.78369 | −0.178 | 0.18775 |
| `oracle_rate` *(BOUND)* | 0 | 0.09477 | +1.000 | 0.30790 |

Estimates of 20–25% change against truths of 0.4–9.9%. Norcia, at a true rate of **1.32%**, flagged
**60.5%** of its pixels at the Youden cutoff; Milano, at 0.80%, flagged **3.2%**.

**The variance formula is what makes this diagnosable rather than merely bad.** Every test scene
contributes 10^5–10^6 pixels and `n` is in the denominator, so the analytic standard error is at most
**0.00264** — pre-registered as P2, confirmed. Errors of 0.2 are **~100x** that. So this cannot be
sampling noise at n = 10 scenes, and "too noisy" is analytically excluded. It is **bias**: the
class-conditional score distributions do not transfer.

The affine model's own prediction says the same thing independently. Slope 0.53441 × truth span
0.094776 predicts a Classify-and-Count span of **0.0506**; the measured span was **0.5727**, wrong by
**11.3x**. A model cannot be 11x wrong about its own output range and still be the right model.

The reason is that the score is in **digital numbers**: a cutoff of 3162 DN means something different
in every city. That is a property of the scorer's units, arguable without reference to any test
label, so it was tested rather than assumed.

### Part 3 — standardising the score repairs the estimator

`robust_z` divides each scene's score by its own median and MAD — label-free, dominated by unchanged
pixels since change is 3.22% of OSCD, and the same statistic E012's `mad_kappa` used for a different
purpose. Same 14/10 split, same estimators:

| estimator | rate MAE | rate span | Spearman rho | test F1 | % of ceiling |
|---|---|---|---|---|---|
| `source_pooled_rate` | 0.03157 | 0 | undefined | 0.22887 | 72.98 |
| `cc_at_youden` | 0.13792 | 0.05328 | +0.297 | 0.23249 | 74.14 |
| `acc_at_youden` | **0.02572** | 0.07404 | +0.297 | 0.24825 | 79.16 |
| `acc_at_deployed` | 0.02714 | 0.10840 | **+0.485** | 0.20679 | 65.94 |
| **`median_sweep`** | **0.02466** | 0.06191 | +0.321 | **0.26659** | **85.01** |
| `oracle_rate` *(BOUND)* | 0 | 0.09477 | +1.000 | 0.30790 | 98.18 |

Rate accuracy is genuinely repaired: Median Sweep's MAE **0.02466** against the E012 regression's
**0.03048** (recomputed from `12_a3_adaptive_record.json`, not quoted), a **1.24x** improvement, and
the span is **0.0619** against the regression's 0.0172 — magnitudes alive rather than dead.

**And the affine model becomes exactly right.** Predicted Classify-and-Count span 0.55356 × 0.094776
= **0.05246**; measured **0.05328**. Agreement to **1.5%**, with the prediction using the slope alone
and no test measurement. The compression model is correct; it was the *units* that were wrong.

### Part 4 — but the honest protocol declines it, and that is the finding

E012 already walked into this: its `otsu` strategy scored 0.26548 on test and was the **worst**
strategy on train (0.17125), so its honest protocol never selected it. Median Sweep is now in exactly
that position, so it faced the same gate — leave-one-city-out over the 14 train pairs, by rate MAE,
selecting the transform *and* the strategy, with the test split given no vote.

| leave-one-city-out on train | `raw` rate MAE | `robust_z` rate MAE |
|---|---|---|
| `source_pooled_rate` | 0.00937 | **0.00937** |
| `acc_at_youden` | 0.12737 | 0.02735 |
| `median_sweep` | 0.14155 | 0.02172 |

**The transform choice is legitimate** (P11, confirmed): `robust_z` beats `raw` on train by
**6.5x** on Median Sweep's MAE, so preferring it needs no test-split evidence, and the test numbers
above are results rather than selection artefacts.

**The strategy choice goes the other way** (P12, confirmed): `source_pooled_rate` wins on train at
**0.00937** versus Median Sweep's 0.02172, so the honest protocol selects the **non-adaptive prior**,
whose test F1 is **0.22887**. Median Sweep's **0.26659** is a **HINDSIGHT** number.

The mechanism is landmine 15, firing for the third time. Train pools to 2.30% change and a held-out
*train* city is drawn from that same distribution, so a transferred prior is nearly correct there by
construction and an adaptive estimator can only add variance. Test pools to 5.17%, and the ranking
reverses. **Selection on an in-distribution split systematically prefers the non-adaptive strategy,
and no amount of improving the adaptive one changes that.** Fixing the estimator was never the
binding constraint; the validation split is.

### Part 5 — why accuracy caps out, localised to one class

The label-shift assumption says `P(score | class)` is identical in every scene, so `tpr` and `fpr` at
a fixed cutoff are constants. Measured directly on the 10 test scenes at the Youden cutoff — this
block uses test labels and is marked in the artifact as a diagnostic that feeds no estimate:

| | `raw` | `robust_z` | train pooled (`robust_z`) |
|---|---|---|---|
| `fpr` across test cities | 0.028 – 0.602 (**21.3x**) | 0.124 – 0.191 (**1.54x**) | 0.16481 |
| `tpr` across test cities | 0.545 – 0.853 (1.56x) | 0.175 – 0.843 (**4.81x**) | 0.71837 |

**Standardising fixes the unchanged class almost completely and leaves the changed class broken.**
Unchanged pixels are radiometric noise, and once scaled by the scene's own MAD their distribution
transfers — 1.54x spread around a pooled 0.165. Changed pixels do not: `tpr` still swings 4.81x.
Physically that is expected, and it is the collaborator's predicted failure mode measured and
localised: what a *changed* pixel looks like is desert-to-concrete in Dubai and concrete-to-concrete
in Saclay. Dubai's true rate 9.92% is estimated at 2.37% and Las Vegas's 7.67% at 2.68% — the two
scenes whose change is least like the training cities' change.

So this is **covariate shift inside the positive class, not prior shift**, and the assumption every
estimator in this family runs on is violated for half the problem. The slope is also unstable at
source: single-city `tpr - fpr` ranges 0.204 to 0.780, a **3.6x** spread (P5, confirmed) — the
`1/(tpr - fpr)` factor is estimated on sand.

### Prediction scorecard — 12 pre-registered, and the failures are the informative ones

| | prediction | outcome |
|---|---|---|
| P1 | deployed slope 0.15–0.25, Youden 0.25–0.45, amplification 4–7x | **FAILED**, all three parts. Measured 0.272 / 0.534, amplification **1.87x**. Extrapolated from E012's per-scene-percentile recall of 0.217; a pooled absolute cutoff separates better than that implied |
| P2 | analytic standard error < 0.003 for every scene, so error above ~0.01 is bias not noise | **CONFIRMED**, max 0.00264 |
| P3 | Classify-and-Count's span ≈ slope × truth span, within 2x of E012's regression span | **FAILED** both ways. 11.3x off in `raw`; and in `robust_z` the predicted 0.0525 is **3.1x** E012's 0.0172, so quantification's compression does *not* fully explain E012 — least squares added its own regression-to-the-mean on top. Two stacked compressions, and this removes one |
| P4 | Adjusted Count's span within 1.5x of the truth span | **split**: `raw` 7.8x off, `robust_z` 0.78x — confirmed only once the units were right |
| P5 | single-city slope varies more than 2x | **CONFIRMED**, 3.83x / 3.63x |
| P6 | at least 1 of 10 raw estimates leaves [0, 1] | **CONFIRMED**: 3 in `raw`, 1 in `robust_z`. The named guess (valencia) was wrong — milano, chongqing, brasilia |
| P7 | Median Sweep's rate MAE beats the regression's | **CONFIRMED** in `robust_z` (0.0247 vs 0.0305), failed in `raw` |
| P8 | Median Sweep's test F1 in 0.214–0.279; beating 0.23708 a coin flip | **CONFIRMED** in `robust_z` (0.26659) |
| P9 | standardising lifts count-vs-truth rho above +0.40 and Adjusted Count MAE below 0.05 | **half**: MAE 0.0257 confirmed, rho only **+0.297** |
| P10 | repairing the scale still will not beat the 0.23708 baseline | **FALSIFIED**: 0.26659. Wrong in the project's favour, which is what made the P11/P12 selection check necessary rather than optional |
| P11 | `robust_z` beats `raw` on train leave-one-city-out MAE by > 3x | **CONFIRMED**, 6.5x |
| P12 | `source_pooled_rate` beats Median Sweep on train, so the honest protocol declines it | **CONFIRMED**, 0.00937 vs 0.02172 |

P10 deserves a note. It predicted failure and got a win. That is the strongest available evidence
that the `robust_z` arm was not reverse-engineered from a test result — but it does not make choosing
that arm unselected, which is why P11 and P12 were added and run before the win was reported
anywhere. **A pre-registered prediction being wrong in your favour is not a licence to skip the
protocol.**

### What this settles, and what it does not

**Settles.** The project's top open item has a name, a literature, and a working estimator. The
mechanism behind E012's dead output range is now arithmetic rather than mystery, and the compression
model is confirmed to 1.5%. Rate MAE is improved 1.24x over the regression. Adjusted Count and Median
Sweep are implemented in `remsense.changedet` with 9 tests and self-checks, verified against a
synthetic label shift they saw no labels for.

**Does not settle, and this is the honest bottom line.** The 98.18%-of-ceiling prize is **not**
claimed. Under this project's own selection rule the label-free F1 remains **0.22887**, against
0.23708 for E012's tuned baseline and 0.31360 at the ceiling. The best test F1 seen, 0.26659, is a
hindsight number by the same standard that disqualified E012's otsu — and it would be a fresh
overclaim to report it as a recovered gain. **What actually blocks progress is the validation split,
not the estimator.** Landmine 15 has now cost the project three findings, and no better quantifier
will change that; a validation split matched to the test base rate would.

**What remains open.** (1) SLD/EM and PACC on the learned arm's sigmoid, which the saved
checkpoints (RD-05) now make possible — both need a calibrated posterior, which this project has
never checked. (2) BBSE, whose consistency guarantees hold for uncalibrated predictors but still
require label shift, which Part 5 shows is violated for the positive class — so it should be expected
to fail here for a stated reason, and running it would test that. (3) The prerequisite for all of
them, and the item with the highest value in the project: a validation split whose base rate matches
test, which `RD-20260729-14`'s own closing note and the collaborator's Q2 both flagged as coming
first. It was not addressed here.
