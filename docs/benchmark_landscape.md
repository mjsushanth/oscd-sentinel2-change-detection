# The change-detection benchmark landscape

**What this document is.** The datasets a change-detection project would consider, what each one
actually contains, and — the part that matters most — **what each one is and is not evidence for**.

**Citation policy, enforced throughout.** Every citation below was **fetched** and its HTTP status
observed on **2026-07-28**. Where a paper's metadata came from a secondary source (because the
publisher blocks automated clients), that is stated. Where a figure could not be verified, it is
marked **UNVERIFIED** rather than filled in. **No benchmark leaderboard number appears anywhere in
this document**, because none was fetched — and quoting a remembered accuracy figure is exactly the
failure mode this project is built to avoid.

---

## 1. Summary table

| dataset | pairs | size | GSD | bands | change type | acquired here? |
|---|---|---|---|---|---|---|
| **OSCD** | **24** (14 train + 10 test) | variable, **23 distinct sizes** | 10 m (rectified) | **13** | urban | **yes** — primary |
| **LEVIR-CD** | **637** (445/64/128) | 1024x1024 | 0.5 m | 3 (RGB) | building | **yes** — verified, unused |
| LEVIR-CD+ | 985 | ~1024x1024 | 0.5 m | 3 (RGB) | building | no |
| **S2Looking** | 5,000 | UNVERIFIED | UNVERIFIED | UNVERIFIED | building, off-nadir | no |
| **WHU-CD** | UNVERIFIED | UNVERIFIED | 0.075 m (source aerial) | UNVERIFIED | building | no |

Bolded pair counts and split sizes were **counted from disk in this repository**. Everything else is
from the sources cited per-dataset below.

---

## 2. OSCD — Onera Satellite Change Detection

**Used as this project's primary dataset.** Everything in this section is VERIFIED here.

### Citation
Taken verbatim from the BibTeX in the dataset's **own bundled `README.txt`** (read from the
downloaded archive, not from memory):

> Caye Daudt, R., Le Saux, B., Boulch, A., and Gousseau, Y. "Urban Change Detection for
> Multispectral Earth Observation Using Convolutional Neural Networks." *IEEE International
> Geoscience and Remote Sensing Symposium (IGARSS'2018)*, Valencia, Spain, July 2018.

- Project page: `https://rcdaudt.github.io/oscd/` — **VERIFIED**, HTTP 200.
- DOI: `https://doi.org/10.1109/IGARSS.2018.8518015` — **VERIFIED** as a valid DOI; resolves to
  `ieeexplore.ieee.org/document/8518015/`. IEEE returns HTTP 202 to automated clients (a bot
  challenge, not a broken link), so the article body was not read.

### Licence — VERIFIED, and split in two
Read from the bundled `README.txt`, which matters because **the project web page states no licence**:
- **Imagery:** "modified Copernicus data from 2015-2018. Original Copernicus Sentinel Data available
  from the European Space Agency."
- **Change labels:** "released under Creative-Commons BY-NC-SA. For commercial purposes, please
  contact the authors."

So: **non-commercial, share-alike, attribution required.** Fine for a personal study record; not for
a commercial product.

### What it contains — measured
- **24 pairs: 14 train + 10 test.** Confirmed by `len()` on both splits and by listing label
  directories. **All 24 are labelled** — the project page states ground truth covers "all 14
  training and 10 test image pairs."
- Train cities: abudhabi, aguasclaras, beihai, beirut, bercy, bordeaux, cupertino, hongkong, mumbai,
  nantes, paris, pisa, rennes, saclay_e.
- Test cities: brasilia, chongqing, dubai, lasvegas, milano, montpellier, norcia, rio, saclay_w,
  valencia.
- **13 Sentinel-2 bands**, at native 10/20/60 m; the shipped `_rect` folders resample all bands to
  10 m.
- **Class imbalance: 3.22%** of pixels changed, over 9,595,514 labelled pixels.
- **1,192 distinct connected change objects**, median 39 px, max 5,899 px.

### Three things about OSCD you will not find on its project page
All three were found by opening the files in this repository:

1. **The `_rect` convenience copies have no georeferencing.** `crs=None`, `res=(1.0, 1.0)`, bounds in
   pixel indices. And **torchgeo 0.9.0 reads exactly those folders** (verified in
   `OSCD._load_files`), so a torchgeo-loaded OSCD sample **cannot report where a change occurred**
   or measure its area in m². The native `imgs_N/` folders retain `EPSG:4326`.
2. **The DN values violate the documented Sentinel-2 L1C contract.** ESA specifies DN in
   `[1, 2^15-1]` with 0 reserved as NO_DATA. Measured over 249,483,364 values, OSCD's real range is
   **0 .. 36,017**. So `DN/10000` here is reflectance-*like*, not absolute L1C TOA reflectance. Cause
   is the authors' own documented resampling: interpolation overshoots at sharp edges.
3. **The official train and test splits have different change densities.** Train pools to **2.30%**
   changed, test to **5.17%** — a **2.25x** shift, with 5 of 10 test pairs more changed than *any*
   train pair. Cause: OSCD splits by city, and cities differ in build rate. This is the *right*
   methodological choice (it forces geographic generalisation) but it means **a threshold tuned on
   train systematically under-fires on test** — measured in notebook 04.

### What OSCD is good and bad evidence for
- **Good for:** anything needing **spectral depth**. It is the only dataset here with all 13 bands,
  so index work, band ablations, and atmospheric-band questions are only answerable on it.
- **Bad for:** training anything large. **24 pairs and ~1,192 change objects** is a very small
  sample. Notebook 05 measured 225 parameters per change object for a 269k-parameter model, and the
  resulting instability (validation AP peaking at epoch 3 of 24) is exactly what that ratio predicts.
- **Also bad for:** anything geospatial via the standard loader, per point 1 above.

### Access — corrects a prior assumption
The run brief flagged OSCD as possibly gated behind IEEE DataPort. As accessed through **torchgeo
0.9.0 it is not gated**: it downloads from a public HuggingFace mirror
(`hf.co/datasets/hkristen/oscd`, commit `4958d786c1389ede1511d91a6ecf1a75c4074933`) with pinned MD5
checksums and no registration. **VERIFIED** by completing the download unauthenticated.

---

## 3. LEVIR-CD

**Acquired and verified in this repository, but not yet used for any experiment.**

### Citation
From the BibTeX published in the authors' own GitHub repository (fetched successfully; the MDPI
article page returns HTTP 403 to automated clients, so the paper body was not read):

> Chen, Hao and Shi, Zhenwei. "A Spatial-Temporal Attention-Based Method and a New Dataset for
> Remote Sensing Image Change Detection." *Remote Sensing*, vol. 12, no. 10, article 1662, 2020.
> DOI: 10.3390/rs12101662. ISSN 2072-4292.

- Official dataset page: `https://justchenhao.github.io/LEVIR/` — **VERIFIED**, fetched.
- Code repository: `https://github.com/justchenhao/STANet` — **VERIFIED**, HTTP 200.
- DOI `https://doi.org/10.3390/rs12101662` — **VERIFIED** as valid; redirects to
  `mdpi.com/2072-4292/12/10/1662`.

### Licence — VERIFIED, and restrictive
Quoted from the official dataset page:

> "All images and annotations in LEVIR-CD can only be used for academic purposes, but are prohibited
> for any commercial use."

Use must also respect **Google Earth's terms of use**, since the imagery derives from Google Earth.

### What it contains
From the official page (**VERIFIED** by fetching):
- **637** bitemporal image patch pairs, **1024 x 1024** pixels, **0.5 m/pixel**.
- Time gaps of **5 to 14 years**; imagery spans **2002 to 2018**.
- **20 regions** in Texas: Austin, Lakeway, Bee Cave, Buda, Kyle, Manor, Pflugerville, Dripping
  Springs, and others.
- **31,333** individual annotated change-building instances.
- 3 bands (RGB); masks are single-channel PNG, 0 = no change, 255 = change.

**Official split sizes — VERIFIED by counting files on disk in this repository:**
**train 445, val 64, test 128 = 637**, matching the official total exactly.

**Observed sample structure** (VERIFIED by loading `LEVIRCD(split="val")[0]`):
`image (2, 3, 1024, 1024) float32, values 0..255`; `mask (1, 1024, 1024) int64, {0,1}`.

### A torchgeo constraint worth knowing
`LEVIRCD._download()` iterates over **every** entry in `splits`, so requesting one split still
downloads all three archives (**2.46 GB**). Found by reading the installed source. Download took
**4,553.9 s (76 min)** here, throttled by the mirror; **4,936.9 MB** on disk after extraction. All
three splits extract into a single flat `A/`, `B/`, `label/` tree, with the split encoded in the
**filename prefix**.

### What LEVIR-CD is good and bad evidence for
- **Good for:** training. **637 pairs at a fixed 1024x1024** means no tiling is needed and pairs
  stack into batches directly — a sharp contrast with OSCD's 23 distinct sizes. 31,333 change
  instances is roughly **26x** OSCD's 1,192 objects, which is the right order of magnitude to
  address the overfitting notebook 05 ran into.
- **Bad for:** anything spectral. **RGB only.** No NIR, no SWIR, so no NDVI, no NDBI, no index work
  at all. Everything in notebook 02 is impossible on it.
- **Also bad for:** claims about satellite sensors generally — 0.5 m Google Earth imagery is a very
  different regime from 10 m Sentinel-2, both in what is resolvable and in radiometric quality.

**This is the single most valuable unused asset in the repository.** It is downloaded, verified, and
directly addresses the binding constraint identified in notebook 05. Training the same Siamese U-Net
on LEVIR-CD would separate **data volume** from **spectral depth** as the limiting factor — logged as
ablation A4 in `docs/EXPERIMENT_LOG.md`.

---

## 4. LEVIR-CD+

**Not acquired. Size never measured.**

Per its torchgeo 0.9.0 docstring: extends LEVIR-CD to **985 pairs**, same 0.5 m and ~1024x1024,
Texas, **2002-2020**, and "designed to be easier due to its urban locations and near-nadir angles."
Repository: `https://github.com/S2Looking/Dataset` — **VERIFIED**, HTTP 200.

**A citation trap worth flagging.** torchgeo cites `arxiv.org/abs/2107.09244` for LEVIR-CD+, but that
arXiv entry is in fact the **S2Looking** paper — **VERIFIED** by fetching it (title: "S2Looking: A
Satellite Side-Looking Dataset for Building Change Detection"). LEVIR-CD+ was released alongside
S2Looking by the same group, which explains the shared citation, but they are **not the same
dataset**. Do not cite that arXiv ID as if it described LEVIR-CD+ itself.

**Rejected for this project because** it adds volume, not capability, over LEVIR-CD — and LEVIR-CD's
637 pairs are already more than enough to test the volume hypothesis.

---

## 5. S2Looking

**Not acquired.**

### Citation — VERIFIED by fetching `https://arxiv.org/abs/2107.09244` (HTTP 200)
> Shen, Li; Lu, Yao; Chen, Hao; Wei, Hao; Xie, Donghai; Yue, Jiabao; Chen, Rui; Lv, Shouye;
> Jiang, Bitao. "S2Looking: A Satellite Side-Looking Dataset for Building Change Detection," 2021.

### What it contains (from the fetched abstract)
- **5,000** bitemporal image pairs.
- **Over 65,920** annotated change instances.
- Distinguishing feature: **large off-nadir viewing angles** ("larger observation ranges" via
  satellite scroll imaging), plus "large illumination variances" and rural complexity. The authors
  argue this makes it harder than LEVIR-CD+.
- Pixel dimensions, GSD, and band count: **UNVERIFIED** — not stated in the fetched abstract and not
  otherwise checked.

### Why it is interesting, and why it was rejected here
The off-nadir angle is a genuinely different problem. A building imaged from two different viewing
angles shifts position and changes its shadow *without changing on the ground* — so S2Looking tests
**viewing-geometry robustness**, which is a distinct research question from "does change detection
work at all."

Note the connection to `docs/sar_vs_optical.md` §4.2: viewing-geometry sensitivity is SAR's chronic
problem, and S2Looking shows optical is not immune once you stop assuming near-nadir acquisition.

Rejected for a first pass: 5,000 pairs is a large download, and the project's core questions were
answerable on OSCD. Recorded as a stretch goal.

---

## 6. WHU-CD (WHU Building Change Detection Dataset)

**Not acquired. No torchgeo loader exists.**

### Citation — VERIFIED by fetching `https://gpcv.whu.edu.cn/data/building_dataset.html` (HTTP 200)
The page gives two recommended citations; the English-language one is:

> Ji, Shunping; Wei, Shiqing; Lu, Meng. "Fully Convolutional Networks for Multi-Source Building
> Extraction from An Open Aerial and Satellite Imagery Dataset." *IEEE Transactions on Geoscience and
> Remote Sensing*, 2018. DOI: 10.1109/TGRS.2018.2858817

(The page also cites a Chinese-language monograph by Shunping Ji, 2018.)

### What it contains (from the fetched page)
- Location: **Christchurch, New Zealand.**
- Source aerial imagery at **0.075 m ground resolution** — far finer than anything else here.
- Two epochs: imagery from **April 2012** compared against **2016**.
- The change is **earthquake damage and reconstruction**, following a **6.3-magnitude earthquake in
  February 2011**.
- **12,796 buildings in 20.5 km²** in the 2012 dataset versus **16,077 buildings** over the same area
  in 2016.
- Described as "100% overlapped datasets, named 'after_change' and 'before_change'."
- **UNVERIFIED:** tile count, pixel dimensions, and any train/test split — not stated on the page.
- **Licence: UNVERIFIED.** No explicit licence or usage terms appear on the page. Anyone intending to
  use it should resolve that before doing so.

### Why it is scientifically distinctive
Every other dataset here labels **urban growth** — new buildings appearing. WHU-CD labels
**post-disaster reconstruction**, where buildings both disappear and appear. A detector trained only
on growth may well be systematically worse at demolition, and this is the only dataset here that
could test that. **UNVERIFIED hypothesis**, but a well-posed one.

### Why it was not pursued
No loader in torchgeo 0.9.0 — `dir(torchgeo.datasets)` returned only `CDL, COWCDetection, LEVIRCD,
LEVIRCDBase, LEVIRCDPlus, NLCD, OSCD, OSCD100` for change-detection-related names. Acquiring it would
mean hand-rolling a loader against an unverified download path, and the run's guidance advises
against that while torchgeo covers the need. Recorded as a gap rather than guessed at.

---

## 7. What the landscape as a whole is missing

Patterns visible only once the datasets are laid side by side:

1. **It is overwhelmingly optical.** Four of five here are optical; none is SAR. Partly because SAR
   ground truth is harder to label — a SAR amplitude image is not interpretable by eye
   (`docs/sar_vs_optical.md` §4.4). So the benchmark landscape is quietly biased toward the sensor
   family that has the illumination-nuisance problem this project measured at -654..+609 DN.
2. **It is overwhelmingly about buildings.** LEVIR-CD, LEVIR-CD+, S2Looking and WHU-CD are all
   building change; OSCD is "urban change" broadly. Deforestation, flooding, glacier retreat,
   agricultural change and coastal erosion are all change detection and none is represented here.
   A method that works on buildings has not been shown to work on change.
3. **There is a resolution gap.** 0.075 m (WHU-CD source), 0.5 m (LEVIR family), 10 m (OSCD). Nothing
   in between, and nothing coarser. Since notebook 01 measured that a 60 m pixel averages 3,600 m²
   into one number, the regime genuinely matters and is sparsely sampled.
4. **Spectral depth and volume are inversely related.** OSCD has 13 bands and 24 pairs; LEVIR-CD has
   3 bands and 637 pairs. **No dataset here offers both.** That is not a coincidence — multispectral
   satellite data with dense human labels is expensive — but it means any study must choose which
   variable to hold fixed, and this project's central unresolved question (is the constraint volume
   or spectral depth?) is a direct consequence.
5. **Nobody publishes the nuisance statistics.** None of these project pages states the
   radiometric offset between its dates, the co-registration residual, or the cloud fraction per
   pair. Notebook 03 measured all three families of problem on OSCD and found the offset alone
   predicts detector performance at **r = -0.797**. That such a predictive, trivially computable
   statistic is not standard dataset metadata seems like a genuine gap — though whether the
   literature reports it elsewhere is **UNVERIFIED**, since no benchmark papers were read here.

---

## 8. Verification status of every claim in this document

**VERIFIED — fetched 2026-07-28, HTTP 200 unless noted:**
- `https://rcdaudt.github.io/oscd/`
- `https://doi.org/10.1109/IGARSS.2018.8518015` (HTTP 202 — IEEE bot challenge; DOI valid)
- `https://doi.org/10.3390/rs12101662` (HTTP 403 — MDPI bot protection; DOI valid, redirect confirms)
- `https://justchenhao.github.io/LEVIR/`
- `https://github.com/justchenhao/STANet`
- `https://arxiv.org/abs/2107.09244`
- `https://github.com/S2Looking/Dataset`
- `https://gpcv.whu.edu.cn/data/building_dataset.html`
- `https://hf.co/datasets/hkristen/oscd`
- `https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD`

**VERIFIED — measured in this repository:** OSCD pair counts, cities, class imbalance, object counts,
DN range, split shift, `_rect` CRS absence; LEVIR-CD split counts and sample structure; both
datasets' on-disk sizes and download durations.

**VERIFIED — read from a downloaded archive:** OSCD's licence and citation, from its bundled
`README.txt`.

**UNVERIFIED:** LEVIR-CD+ download size; S2Looking's pixel dimensions, GSD and band count; WHU-CD's
tile count, pixel dimensions, splits and **licence**; the claim that the literature does not report
nuisance statistics (§7.5); the hypothesis that growth-trained detectors underperform on demolition
(§6).

**Deliberately absent:** any leaderboard or accuracy figure for any of these benchmarks. None was
fetched, so none is quoted. This project's own numbers
(`docs/EXPERIMENT_LOG.md`) are comparable **only** to each other.

---

## Published OSCD results — FETCHED AND VERIFIED, 2026-07-29 (E019)

This section existed as a gap for the whole project: five documents asserted that published results
were "believed substantially better, UNVERIFIED". One fetch settled it.

**Source.** Daudt, Le Saux, Boulch, "Fully Convolutional Siamese Networks for Change Detection",
ICIP 2018. Fetched from `https://rcdaudt.github.io/files/2018icip-fully-convolutional.pdf` and
extracted with `pdftotext -layout`. Their Table 1, OSCD rows, verbatim (percentages):

| data | network | Prec. | Recall | Global | F1 |
|---|---|---|---|---|---|
| OSCD-3 ch. | Siam. [3] | 21.57 | 79.40 | 76.76 | 33.85 |
| OSCD-3 ch. | EF [3] | 21.56 | 82.14 | 83.63 | 34.15 |
| OSCD-3 ch. | FC-EF | 44.72 | 53.92 | 94.23 | 48.89 |
| OSCD-3 ch. | FC-Siam-conc | 42.89 | 47.77 | 94.07 | 45.20 |
| OSCD-3 ch. | FC-Siam-diff | 49.81 | 47.94 | 94.86 | 48.86 |
| OSCD-13 ch. | Siam. [3] | 24.16 | 85.63 | 85.37 | 37.69 |
| OSCD-13 ch. | EF [3] | 28.35 | 84.69 | 88.15 | 42.48 |
| OSCD-13 ch. | FC-EF | 64.42 | 50.97 | 96.05 | 56.91 |
| OSCD-13 ch. | FC-Siam-conc | 42.39 | 65.15 | 93.68 | 51.36 |
| OSCD-13 ch. | FC-Siam-diff | 57.84 | 57.99 | 95.68 | **57.92** |

**Comparable:** the split is identical to ours -- quoted, *"fourteen images were used for training and
ten images were used for testing"*, as recommended by the dataset creators. Both band configurations
are reported, so the 13-channel rows are like-for-like with this project's headline arm.

**NOT comparable, and it matters:** the paper does **not state whether F1 is pooled over the ten test
images or averaged per image**. This project's own two conventions differ by +0.077 F1 (E018), which is
larger than its entire band-subset effect. Training budget, epoch count and schedule are also not in
the extracted text. Do not quote a single ratio against these numbers without saying which convention
you assumed.

**Where this project sits:** learned 13-band 4-seed F1 **37.85** mean-per-pair / **45.53** pooled,
against 57.92 published best. Full discussion, including the independent architecture convergence, in
`EXPERIMENT_LOG.md` E019.
