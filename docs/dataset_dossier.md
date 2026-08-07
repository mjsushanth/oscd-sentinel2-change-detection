# Dataset dossier

Candidate datasets for this project, their **measured** sizes, licences, and the reasoning
behind the two chosen as primaries.

Every size in this document was obtained by an HTTP `HEAD` request or by `du` on disk, on the
date stated. Nothing here is estimated from memory. Every URL was fetched and its HTTP status
observed. Claims are labelled **VERIFIED** (fetched / ran / measured here) or **UNVERIFIED**.

Measurement date: **2026-07-28**.

---

## 1. Decision summary

| Dataset | Role | Why |
|---|---|---|
| **OSCD** (Onera Satellite Change Detection) | **Primary — spectral work** | The only candidate with all 13 Sentinel-2 bands. Spectral indices need near-infrared and shortwave-infrared, which RGB-only datasets simply do not contain. Small enough (513 MB download) to take in full. |
| **LEVIR-CD** | **Primary — learned experiment** | 637 pairs at 1024x1024 and 0.5 m is enough data to actually train on, with official train/val/test splits. RGB-only, so it cannot support index work. |
| LEVIR-CD+ | rejected for now | A 985-pair extension of LEVIR-CD. Adds volume, not a new capability, and costs another multi-GB download. Revisit only for cross-dataset generalization (queue item 11). |
| OSCD100 | rejected | A 100-patch 256x256 tutorial subset of OSCD. Its own torchgeo docstring says "Intended for tutorials and demonstrations, not benchmarking." We have the full OSCD, so this adds nothing. |
| S2Looking | rejected for now | 5,000 pairs with off-nadir viewing angles — genuinely harder and interesting, but far larger and a different problem (viewing-geometry robustness) than this project's core. Logged as a stretch goal. |
| WHU-CD | not pursued | **UNVERIFIED**: no torchgeo 0.9.0 loader was found for it in the installed source. Acquiring it would mean hand-rolling a loader, which the run's guidance explicitly advises against while `torchgeo` covers the need. |

**Two primaries, both acquired, complementary rather than redundant**: OSCD supplies spectral
depth (13 bands, few pairs); LEVIR-CD supplies spatial detail and volume (3 bands, many pairs).
That split is deliberate — it means the spectral-index notebooks and the learned-model notebook
each run on data actually suited to them.

**Budget used:** measured downloads 513 MB (OSCD) + 2,464 MB (LEVIR-CD) = **~2.98 GB of the
~10 GB run budget.** On-disk after extraction is larger; see §5.

---

## 2. OSCD — Onera Satellite Change Detection

**Status: ACQUIRED and MD5-verified. VERIFIED.**

### Identity and citation

- Project page: <https://rcdaudt.github.io/oscd/> — **VERIFIED**, HTTP 200 on 2026-07-28.
- Paper DOI: <https://doi.org/10.1109/IGARSS.2018.8518015> — **VERIFIED**, resolves to
  `https://ieeexplore.ieee.org/document/8518015/`. (IEEE returns HTTP 202 to automated
  clients, a bot challenge rather than a broken link; the redirect target confirms the DOI.)
- Citation, taken verbatim from the BibTeX in the dataset's own bundled `README.txt`
  (**VERIFIED** — read from the downloaded archive, not from memory):

  > Caye Daudt, R., Le Saux, B., Boulch, A., and Gousseau, Y. "Urban Change Detection for
  > Multispectral Earth Observation Using Convolutional Neural Networks." *IEEE International
  > Geoscience and Remote Sensing Symposium (IGARSS'2018)*, Valencia, Spain, July 2018.

- Author contacts are listed in the bundled README (ONERA and Telecom ParisTech addresses).

### Licence — **VERIFIED**, and it is split in two

Read directly from the bundled `README.txt`. This matters because the project web page does
**not** state a licence, so the archive is the authoritative source:

- **Sentinel imagery:** "modified Copernicus data from 2015-2018. Original Copernicus Sentinel
  Data available from the European Space Agency."
- **Change labels:** "released under Creative-Commons BY-NC-SA. For commercial purposes, please
  contact the authors."

So: **non-commercial, share-alike, attribution required** for the labels. Fine for a personal
study/research record; not usable in a commercial product.

### Measured download sizes — **VERIFIED** via HTTP HEAD

| Archive | Bytes | Human |
|---|---|---|
| `Onera Satellite Change Detection dataset - Images.zip` | 512,716,711 | 512.7 MB |
| `... - Train Labels.zip` | 137,873 | 0.1 MB |
| `... - Test Labels.zip` | 83,614 | 0.1 MB |
| **total download** | **512,938,198** | **~513 MB** |

Under the 1 GB threshold, so taken in full with no subsetting. The labels being ~4,000x smaller
than the imagery is itself informative: a change mask is one bit per pixel of information, while
the imagery is 13 bands of 16-bit values per pixel.

Source URLs (from `torchgeo` 0.9.0 source, pinned to commit
`4958d786c1389ede1511d91a6ecf1a75c4074933`), mirrored on HuggingFace:
`https://hf.co/datasets/hkristen/oscd/resolve/<commit>/<archive>` — **VERIFIED**, HTTP 200.

> **This corrects a prior assumption.** The run brief flagged OSCD as possibly "gated behind
> IEEE DataPort." As accessed through `torchgeo` 0.9.0 it is **not gated**: it downloads from a
> public HuggingFace mirror with pinned MD5 checksums, no registration required. **VERIFIED** by
> completing the download unauthenticated.

### Contents — **VERIFIED** by loading

- **24 image pairs total: 14 train + 10 test.** Confirmed two ways — by `len()` on the torchgeo
  dataset for each split, and by listing the label directories.
- The project page states ground truth "is provided for all 14 training and 10 test image pairs."
  So **all 24 pairs are labelled**, which corrects the run brief's note of "ground truth on 14."
- **Train cities (14):** abudhabi, aguasclaras, beihai, beirut, bercy, bordeaux, cupertino,
  hongkong, mumbai, nantes, paris, pisa, rennes, saclay_e
- **Test cities (10):** brasilia, chongqing, dubai, lasvegas, milano, montpellier, norcia, rio,
  saclay_w, valencia
- **13 bands**, in torchgeo's `all_bands` order: B01, B02, B03, B04, B05, B06, B07, B08, B8A,
  B09, B10, B11, B12. RGB is `('B04', 'B03', 'B02')`.
- Sensor: Sentinel-2, Copernicus programme. Acquisition dates are given per city in a
  `dates.txt`, e.g. abudhabi is `date_1: 20160120`, `date_2: 20180328` — a 2.2-year gap.

### Observed tensor shapes — **VERIFIED**

```
OSCD train[0]:  image (2, 13, 408, 390) float32, values 0.0 .. 35823.0
                mask  (1, 408, 390)     int64,   values 0 .. 1
OSCD test[0]:   image (2, 13, 458, 476) float32, values 0.0 .. 28000.0
                mask  (1, 458, 476)     int64,   values 0 .. 1
```

Three consequences worth stating plainly, because each one shapes later notebooks:

1. **Image sizes vary per pair** (408x390 vs 458x476). Any batching must crop, pad, or tile —
   you cannot naively stack these into one tensor.
2. **Values are raw scaled reflectance, not normalised.** Maxima near 28,000-36,000 are
   16-bit-range integers cast to float32. Feeding these to a network unnormalised would be a
   serious mistake.
3. The `(2, 13, H, W)` layout is `(time, bands, height, width)` — time is a real axis here,
   which is what makes this a *bitemporal* dataset rather than two unrelated images.

### The mixed-resolution problem, measured — **VERIFIED**

Sentinel-2 does not image every band at the same ground sample distance. On disk, the *native*
bands for `abudhabi` really are three different sizes:

| Native size | Bands | Implied GSD |
|---|---|---|
| 785 x 799 | B02, B03, B04, B08 | 10 m |
| 393 x 399 | B05, B06, B07, B8A, B11, B12 | 20 m |
| 131 x 133 | B01, B09, B10 | 60 m |

The size ratios are almost exactly 1 : 2 : 6, matching the 10 / 20 / 60 m GSDs. Native CRS is
`EPSG:4326`, so `res` is reported in degrees (~9.4e-05 deg ≈ 10 m at that latitude).

The dataset ships a convenience copy: `imgs_1_rect/` and `imgs_2_rect/` hold every band
**resampled to 10 m** and cropped to a common grid — all 13 bands at 785 x 799. The bundled
README confirms this: "folders imgs_1_rect and imgs_2_rect contain the same images as imgs_1 and
imgs_2 resampled at 10m resolution and cropped accordingly for ease of use."

> **Caveat found by measurement, not documented on the project page.** The `_rect` rasters have
> **no CRS and no geotransform** — `rasterio` reports `crs=None`, `res=(1.0, 1.0)`, and warns
> `NotGeoreferencedWarning`. The convenience copy is pixel-aligned but **no longer
> georeferenced.** **VERIFIED** by opening them.
>
> This matters because **`torchgeo` 0.9.0 reads the `_rect` folders** (confirmed in
> `OSCD._load_files`, which globs `imgs_{ind}_rect/*.tif`). So a torchgeo-loaded OSCD sample has
> clean stacked bands and *no* geospatial metadata. Any analysis needing real coordinates must
> go back to `imgs_1/` and `imgs_2/` directly. Each city also has a `.geojson` footprint.

### Processing provenance stated by the authors — **VERIFIED** (read from README)

- Resampling/cropping used the **Medusa toolbox** (`https://github.com/aboulch/medusa_tb`).
- Co-registration between dates used the **GeFolki toolbox**
  (`https://github.com/aplyer/gefolki`).
- "In case of discrepancies in image size, the older images with resolution of 10m per pixel is
  used."
- Labels ship in two forms: `cm/cm.png` (0 = no change, 255 = change) and `<CITY>-cm.tif`
  (0 / 1). torchgeo reads the PNG and clamps to 0/1.
- An official evaluation server is referenced: DASE, `http://dase.ticinumaerospace.com/`.
  **UNVERIFIED** — not fetched; it is plain HTTP and irrelevant to local work.

*(Both toolbox GitHub URLs above are quoted from the README and were **not** fetched — treat as
**UNVERIFIED** until checked.)*

---

## 3. LEVIR-CD

**Status: ACQUIRED, MD5-verified, fully extracted. VERIFIED.**

**Acquisition completed 2026-07-28 19:28** — 4,553.9 s (76 minutes) wall time, throttled by the
HuggingFace mirror throughout. **4,936.9 MB on disk** after extraction (from 2,464 MB of archives,
~2.0x expansion).

**Official split sizes — VERIFIED by counting files on disk:**

| split | pairs |
|---|---|
| train | **445** |
| val | **64** |
| test | **128** |
| **total** | **637** |

That total matches the 637 stated on the official dataset page exactly, which is a clean
independent confirmation of both the page and the download's integrity. These counts were the
outstanding UNVERIFIED item in §6; it is now closed.

**Observed sample structure (VERIFIED by loading `LEVIRCD(split="val")[0]`):**

```
image  (2, 3, 1024, 1024)  float32, values 0 .. 255
mask   (1, 1024, 1024)     int64,   values {0, 1}
```

Three contrasts with OSCD that shape how each dataset is useful:

| | OSCD | LEVIR-CD |
|---|---|---|
| bands | 13 (multispectral) | 3 (RGB only) |
| value range | 16-bit scaled reflectance, up to 36,017 | 0-255, 8-bit display range |
| pair size | **varies** (23 distinct sizes in 24 pairs) | **fixed** 1024x1024 |
| batching | needs crop/pad/tile | stacks directly |
| GSD | 10 m (rectified) | 0.5 m |
| pairs | 24 | 637 |

So LEVIR-CD pairs stack into batches with no preprocessing, which together with 637 pairs at
0.5 m is exactly what a learned model needs — and its RGB-only nature is exactly why it cannot
support the spectral-index work that OSCD carries. The two datasets are complementary rather than
redundant, as intended when they were chosen.

### Identity and citation

- Official dataset page: <https://justchenhao.github.io/LEVIR/> — **VERIFIED**, fetched.
- Code repository: <https://github.com/justchenhao/STANet> — **VERIFIED**, HTTP 200.
- Paper DOI: <https://doi.org/10.3390/rs12101662> — **VERIFIED** as a valid DOI: it redirects to
  `https://www.mdpi.com/2072-4292/12/10/1662`. MDPI returns HTTP 403 to automated clients
  (bot protection), so the article body was not read; the citation below comes from the BibTeX
  published in the authors' own GitHub repository, which was fetched successfully.
- Citation (**VERIFIED** from the STANet repository's BibTeX):

  > Chen, Hao and Shi, Zhenwei. "A Spatial-Temporal Attention-Based Method and a New Dataset for
  > Remote Sensing Image Change Detection." *Remote Sensing*, vol. 12, no. 10, article 1662,
  > 2020. DOI: 10.3390/rs12101662. ISSN 2072-4292.

### Licence — **VERIFIED**, and it is restrictive

Quoted from the official dataset page:

> "All images and annotations in LEVIR-CD can only be used for academic purposes, but are
> prohibited for any commercial use."

Use must additionally respect **Google Earth's terms of use**, since the imagery derives from
Google Earth. **Academic use only.** Suitable for this study record; not for anything commercial.

### Stated contents — **VERIFIED** from the official page

- **637** bitemporal image patch pairs.
- **1024 x 1024 pixels** each.
- **0.5 m/pixel** (50 cm) ground sample distance — very high resolution.
- Time gaps of **5 to 14 years** per pair; imagery spans **2002 to 2018**.
- **20 different regions** in Texas: Austin, Lakeway, Bee Cave, Buda, Kyle, Manor,
  Pflugerville, Dripping Springs, and others.
- **31,333** individual annotated change-building instances.
- 3 bands (RGB). Masks are single-channel PNG, 0 = no change, 255 = change.
- Official train/val/test split sizes are **not stated** on that page — **UNVERIFIED**. They
  will be counted directly from disk once the download finishes, which is the reliable way.

### Measured download sizes — **VERIFIED** via HTTP HEAD

| Archive | Bytes | Human |
|---|---|---|
| `train.zip` | 1,721,956,862 | 1,722.0 MB |
| `val.zip` | 246,152,048 | 246.2 MB |
| `test.zip` | 496,305,323 | 496.3 MB |
| **total download** | **2,464,414,233** | **~2.46 GB** |

This lands in the 1-5 GB band. Under the run's data policy that means "download in full if it's
a primary dataset," which LEVIR-CD is.

**A constraint found by reading torchgeo 0.9.0's source rather than assuming:**
`LEVIRCD._download()` iterates over *every* entry in `splits`, so requesting `split='val'` still
downloads all three archives. There is no selective-download option. Two consequences:

- The full 2.46 GB is unavoidable via this loader. (A manual `curl` of `val.zip` alone would
  have cost 246 MB, but then the official split discipline would have to be rebuilt by hand.)
- The upside is that proper official train/val/test splits are available locally, which is what
  notebook 05 needs to avoid training and evaluating on the same pairs.

Also worth knowing: all three archives extract into a **single flat** `A/`, `B/`, `label/`
structure, and `_load_files` distinguishes splits by **filename prefix**
(`glob(root/A/{split}*.png)`). So the split lives in the filenames, not in the directory tree.

Source URLs (from `torchgeo` 0.9.0, pinned to commit
`6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6`):
`https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/<commit>/{train,val,test}.zip`
— **VERIFIED**, HTTP 200, MD5s pinned in the library.

---

## 4. Datasets considered and rejected

### LEVIR-CD+ — **UNVERIFIED** size, not acquired

- Repository: <https://github.com/S2Looking/Dataset> — **VERIFIED**, HTTP 200.
- torchgeo download URL exists (`LEVIR-CD+.zip`, MD5 `1adf156f628aa32fb2e8fe6cada16c04`), but
  its size was **not** measured because the dataset was rejected. **UNVERIFIED size.**
- Per its torchgeo docstring: extends LEVIR-CD to **985 pairs**, same 0.5 m and ~1024x1024,
  Texas, 2002-**2020**, "designed to be easier due to its urban locations and near-nadir angles."
- **Note a citation subtlety:** torchgeo cites `arxiv.org/abs/2107.09244` for LEVIR-CD+, but
  that arXiv entry is in fact the **S2Looking** paper (**VERIFIED** by fetching it — title
  "S2Looking: A Satellite Side-Looking Dataset for Building Change Detection"). LEVIR-CD+ was
  released alongside S2Looking by that group, which explains the shared citation, but they are
  not the same dataset. Do not cite that arXiv ID as if it described LEVIR-CD+ itself.

### S2Looking — **VERIFIED** metadata, not acquired

- Paper: <https://arxiv.org/abs/2107.09244> — **VERIFIED**, HTTP 200, fetched.
- Shen, Li; Lu, Yao; Chen, Hao; Wei, Hao; Xie, Donghai; Yue, Jiabao; Chen, Rui; Lv, Shouye;
  Jiang, Bitao. "S2Looking: A Satellite Side-Looking Dataset for Building Change Detection," 2021.
- **5,000** bitemporal pairs, **over 65,920** annotated change instances. Its distinguishing
  feature is large off-nadir viewing angles and illumination variance, which the authors argue
  makes it harder than LEVIR-CD+.
- Rejected as out of scope for a first pass: viewing-geometry robustness is a different research
  question from "does change detection work at all," and the volume does not fit the budget
  alongside two other datasets. Good candidate for queue item 11.

### WHU-CD — **UNVERIFIED**, not pursued

No loader for it was found in the installed `torchgeo` 0.9.0 (`dir(torchgeo.datasets)` returned
`CDL, COWCDetection, LEVIRCD, LEVIRCDBase, LEVIRCDPlus, NLCD, OSCD, OSCD100` for
change-detection-related names). Acquiring it would require hand-rolling a loader against an
unverified download URL. Recorded as a gap rather than guessed at.

---

## 5. On-disk footprint — **VERIFIED** by `du`

| Path | Download | On disk after extraction | Expansion |
|---|---|---|---|
| `data/oscd/` | 513 MB | **1,269.6 MB** | ~2.5x |
| `data/levircd/` | 2,464 MB | **4,936.9 MB** | ~2.0x |
| **total** | **2,977 MB** | **~6,207 MB** | — |

Total against the run's ~10 GB budget: **~6.2 GB on disk from ~3.0 GB of downloads.** Both
datasets fit comfortably; no subsetting was needed for either.

The 2.5x expansion for OSCD is expected: the archive is ZIP-compressed, and the extracted form
keeps both the native-resolution bands *and* the resampled `_rect` duplicates, so a large part
of the on-disk cost is the convenience copy.

Full provenance rows are maintained in `data/README.md`.

---

## 6. What is still unverified

Recorded honestly rather than filled in with plausible numbers:

1. ~~**LEVIR-CD official split sizes.**~~ **CLOSED** — counted from disk: train 445, val 64,
   test 128, total 637, matching the official page's stated 637.
2. ~~**LEVIR-CD on-disk size after extraction.**~~ **CLOSED** — 4,936.9 MB, measured by `du`.
3. **LEVIR-CD+ download size.** Never measured — dataset rejected.
4. **WHU-CD** availability, size, licence, and mirror. Entirely unchecked.
5. **The `_rect` resampling method** (nearest neighbour? bilinear? cubic?) is not stated in the
   README beyond "resampled at 10m." This affects whether the upsampled 20 m and 60 m bands
   carry real 10 m detail — they do not — and therefore how much to trust index values computed
   from mixed-resolution bands. Worth an explicit experiment.
6. **Sentinel-2 per-band centre wavelengths and bandwidths.** Quoted nowhere in this document
   yet, precisely because they have not been checked against ESA documentation. Notebook 01 must
   fetch them rather than assert them.
7. **The DASE evaluation server** (`http://dase.ticinumaerospace.com/`) was not fetched.
8. **Medusa and GeFolki toolbox URLs** are quoted from the OSCD README but were not fetched.
