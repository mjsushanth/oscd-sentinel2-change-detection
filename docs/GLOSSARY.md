# Glossary

Every domain term used anywhere in this repository, expanded and defined in one or two
sentences. Maintained continuously — when a notebook introduces a term, it lands here too.

Ordering is alphabetical within sections so it works as a lookup table, not a reading order.
If you are reading top-to-bottom for the first time, start with **Core imaging concepts**.

---

## Core imaging concepts

**Band** — one layer of a raster holding measurements from a single range of wavelengths.
A phone photo has 3 bands (red, green, blue). A Sentinel-2 scene has 13, including several
your eye cannot see.

**Bitemporal** — "two times." A bitemporal pair is the *same patch of ground* imaged on two
different dates, which is the minimum you need to detect change.

**COG (Cloud-Optimized GeoTIFF)** — a GeoTIFF laid out internally so an HTTP client can fetch
just the bytes for one small window, using HTTP range requests, instead of downloading the
whole file. This is what makes it practical to read a 1 GB scene to inspect a 512x512 corner.

**CRS (Coordinate Reference System)** — the definition that turns pixel positions into
positions on Earth. Two rasters can cover the same ground and still be unstackable if their
CRSs differ, so CRS is always something to check before doing arithmetic between images.

**Dtype (data type)** — how each pixel value is stored: `uint16` (integers 0-65535, common for
raw satellite radiometry), `uint8` (0-255, common for RGB previews and masks), `float32`
(what index math produces). Mixing them silently is a top source of wrong results.

**GeoTIFF** — a TIFF image file with embedded geospatial metadata (CRS, pixel size, position),
so the pixels know where on Earth they are. The standard container for raster imagery.

**GSD (Ground Sample Distance)** — how much ground one pixel covers, e.g. 10 m GSD means one
pixel spans 10 m x 10 m. Smaller GSD means finer detail. It is the honest term for what people
loosely call "resolution."

**Nodata** — a reserved pixel value meaning "no measurement here" (outside the scene footprint,
sensor gap, masked cloud). Nodata is **not** zero-valued data: averaging it in, or dividing by
it, quietly corrupts every statistic downstream. Handling it explicitly is mandatory.

**Optical imagery** — imagery formed from sunlight reflected off the surface, in visible and
infrared wavelengths. Cannot see through clouds and does not work at night.

**Radiometric value / reflectance** — the number stored in a pixel, representing how much
energy the sensor measured. Usually stored as scaled integers that must be divided by a
documented factor to become physical reflectance in the range 0.0-1.0.

**Georeferencing** — the metadata (CRS plus transform) that ties pixels to real-world positions.
A raster **without** it is just an image: you cannot report a latitude/longitude, measure area in
m², or overlay it on a map. OSCD's `imgs_N_rect/` convenience copies have lost theirs
(`crs=None`) — VERIFIED — and torchgeo reads those, so torchgeo-loaded OSCD samples are not
georeferenced.

**Raster** — a grid of pixels, i.e. an image plus geospatial metadata. Shape is conventionally
`(bands, height, width)` in rasterio, which is *not* the `(height, width, channels)` order that
most computer-vision code expects. Getting this backwards is a classic first bug.

**Resampling** — recomputing pixel values onto a different grid, e.g. turning a 20 m band into a
10 m one. Upsampling **invents no information**: the output has more pixels but still carries only
the coarser measurement, so an index built from mixed-resolution bands really has the resolution
of its coarsest input while advertising the finest input's pixel count.

**Scaled reflectance** — reflectance is physically a fraction (0.0-1.0) of light reflected. To
store it compactly and losslessly, providers multiply by a large factor and save 16-bit integers.
OSCD bands are `uint16` on disk with observed values up to ~36,000 (VERIFIED). They are **not**
normalised, so they must be rescaled before being fed to a neural network.

**SAR (Synthetic Aperture Radar)** — an *active* sensor: it emits its own microwave pulses and
measures what bounces back. Because it supplies its own illumination and microwaves pass
through cloud, SAR works at night and through weather, unlike optical. Sentinel-1 is SAR.

**STAC (SpatioTemporal Asset Catalog)** — a JSON specification for describing and searching
geospatial datasets. A STAC API lets you query "scenes over this bounding box, in this date
range, with under 10% cloud" and get back links to COGs, without downloading a catalogue.

**Swath / scene / tile** — a scene is one delivered image product; a tile is a fixed grid cell
the provider cuts scenes into (Sentinel-2 uses 110 km MGRS tiles); a swath is the ground strip
the sensor sweeps as the satellite passes.

---

## Radiometry — how a stored integer becomes a physical quantity

*(Source for this section: ESA Copernicus SentiWiki, `https://sentiwiki.copernicus.eu/web/s2-mission`
and `.../s2-products`, both fetched 2026-07-28, HTTP 200. VERIFIED.)*

**Active vs passive sensing** — a **passive** sensor only measures energy that was already there
(Sentinel-2 measures reflected sunlight), so it needs daylight and cannot see through cloud. An
**active** sensor supplies its own energy (Sentinel-1 emits microwave pulses and measures the
echo), so it works at night and through weather.

**Atmospheric window** — a wavelength range where the atmosphere is relatively transparent.
Sentinel-2's bands sit inside windows; the gaps between them (notably 945 to 1374 nm) are ranges
where water vapour absorbs too strongly for ground signal to survive.

**Cirrus band (B10)** — the 1373.5 nm band. Water vapour absorbs almost everything at this
wavelength before it can reach the ground and return, so B10 sees high cirrus cloud and almost no
surface. **Measured in hongkong: 0.9% of B08's signal level and 0.4% of its spatial contrast**
(VERIFIED) — effectively a flat near-zero plane over land.

**DN (digital number)** — the raw integer stored in the file. Unitless; a count, not a physical
measurement, until scaled.

**QUANTIFICATION_VALUE** — the scale factor converting DN to reflectance, conventionally
**10,000**, so DN 2,817 means reflectance 0.2817.

**RADIO_ADD_OFFSET** — a per-band offset introduced in Sentinel-2 **Processing Baseline 04.00
(2022-01-25)** so slightly negative reflectances over dark surfaces can be stored without
truncation. Full formula: `TOA = (DN + RADIO_ADD_OFFSET) / QUANTIFICATION_VALUE`. **Taken as 0 for
OSCD**, whose imagery is 2015-2018 and so predates the baseline — an inference from verified dates,
not a value read from OSCD metadata (OSCD ships no product XML).

**Radiance vs reflectance** — radiance is the raw energy arriving at the sensor; **reflectance** is
the *fraction* of incoming light the surface returned, so it is a ratio in roughly 0-1 and is
comparable between images taken under different illumination. That comparability is exactly what
change detection depends on.

**Red edge (B05, B06, B07)** — the steep ramp in vegetation reflectance between red (absorbed by
chlorophyll) and NIR (strongly reflected). Its precise shape tracks chlorophyll content and plant
stress, which is why three narrow bands are devoted to it.

**Spectral signature** — a pixel's reflectance plotted against wavelength. Different surface types
have characteristically different shapes, which is the entire physical basis of spectral indices.
**Recovered in this repo without using any index** (unsupervised k-means on hongkong, VERIFIED):
water, sparse and dense vegetation, and built-up signatures all emerged, and the diagnostic band
gaps between them are what NDVI/NDWI/NDBI measure.

**TOA (top of atmosphere)** — reflectance as measured above the atmosphere, so still including
atmospheric scattering. OSCD ships Sentinel-2 **L1C**, which is TOA. Correcting the atmosphere out
gives surface (bottom-of-atmosphere) reflectance.

**Mixed pixel** — one pixel covering several different surfaces, whose spectra are averaged
irreversibly. **Demonstrated:** a bright object straddling coarse-pixel boundaries had its peak cut
from 900 to 300 while total energy was conserved, losing both contrast and position (VERIFIED).

---

## Sensors and missions

**Landsat** — a NASA/USGS optical mission running since 1972, at 30 m GSD for most bands. Its
value is the length of the archive: it is the only way to see a 50-year change record.

**Sentinel-1** — an ESA (European Space Agency) **SAR** mission. Sees through cloud and at
night. Two-satellite constellation, roughly 10 m GSD in its common modes. *(UNVERIFIED: exact
mode resolutions not yet checked against ESA documentation in this repo.)*

**Sentinel-2** — an ESA **optical** mission, 13 bands at mixed 10 / 20 / 60 m GSD. **VERIFIED**
against ESA SentiWiki (fetched 2026-07-28) *and* independently against the raster dimensions in the
OSCD archive, which agree band for band:

| GSD | Bands | Role |
|---|---|---|
| 10 m | B02 (492.7 nm, blue), B03 (559.8, green), B04 (664.6, red), B08 (832.8, NIR wide) | the surface workhorses |
| 20 m | B05 (704.1), B06 (740.5), B07 (782.8) red edge; B8A (864.7, NIR narrow); B11 (1613.7, SWIR1), B12 (2202.4, SWIR2) | vegetation state, moisture, material |
| 60 m | B01 (442.7, coastal aerosol), B09 (945.1, water vapour), B10 (1373.5, cirrus) | atmospheric characterisation, **not** surface bands |

Wavelengths quoted are Sentinel-2A centres; Sentinel-2B differs slightly (separately calibrated
instrument). Orbital swath 290 km; revisit 10 days per satellite, 5 days for the constellation.

---

## Spectral indices

An **index** is arithmetic on two or more bands that isolates one physical property. The common
form is a *normalized difference*, `(A - B) / (A + B)`, which lands in `[-1, 1]` and largely
cancels out brightness differences caused by illumination and slope.

**Normalized difference** — the form `(a - b) / (a + b)`. Two properties, both VERIFIED
numerically in notebook 02: it is **bounded in [-1, 1]** for non-negative inputs (checked over
100,000 random band pairs), and it is **brightness invariant** — multiplying both bands by any
factor from 0.001x to 10,000x leaves the result unchanged, because the factor cancels. That
invariance is why change detection uses indices rather than raw bands: two dates differ in
illumination for reasons unrelated to the ground.

**NaN propagation** — when `a + b == 0` the index is genuinely undefined and this repo returns
`NaN`, never `0`. Critical because `0` is a *legitimate* index value meaning "the two bands are
equal," so returning `0` for an undefined pixel would make invalid data indistinguishable from a
real measurement. `NaN` is visible instead: `np.mean` over it returns `NaN`, `np.nanmean` excludes
it by name, and it compares False against any threshold so invalid pixels are never falsely
flagged (VERIFIED in notebook 02 and in `tests/test_indices.py`).

**Impervious surface** — ground that water cannot soak into: roads, roofs, car parks, concrete.
What NDBI is really detecting, and the quantity urban-growth monitoring cares about.

**Index provenance in this repo** — NDVI and NBR formulas were **fetched and VERIFIED**
(indexdatabase.de id=58 attributing NDVI to Rouse et al. 1973; Sentinel Hub `id_58.js` and
`id_53.js`). NDWI, MNDWI, NDBI and BSI use standard formulas whose originating papers were **not
fetched here**, so their attributions are **UNVERIFIED**. **BSI's formula varies between
publications** — the exact variant used is recorded in `remsense.indices.INDEX_SPECS`. Because
attribution is partly unchecked, notebook 02 validates all six *empirically* against measured
spectra instead: **6 pass, 0 fail** on hongkong cluster centres.

**BSI (Bare Soil Index)** — highlights exposed soil, using a combination of blue, red,
near-infrared and shortwave-infrared bands. *(Definition varies between papers — the exact
formula used here is stated and cited in notebook 02.)*

**MNDWI (Modified Normalized Difference Water Index)** — `(green - SWIR) / (green + SWIR)`.
A water index that, unlike NDWI, suppresses built-up surfaces that otherwise get misread as
water. "Modified" refers to swapping NIR for SWIR.

**NBR (Normalized Burn Ratio)** — `(NIR - SWIR2) / (NIR + SWIR2)`. Fire kills vegetation
(dropping NIR) and dries the surface (raising SWIR), so NBR falls sharply where a burn happened.

**NDBI (Normalized Difference Built-up Index)** — `(SWIR - NIR) / (SWIR + NIR)`. Concrete and
roofing reflect shortwave-infrared more than near-infrared; vegetation does the opposite. So
NDBI is roughly the sign-flip of NDVI, and it rises over new construction.

**NDVI (Normalized Difference Vegetation Index)** — `(NIR - red) / (NIR + red)`. Healthy plants
absorb red light for photosynthesis and reflect near-infrared strongly, so a large NIR-minus-red
gap means dense green vegetation. The oldest and most-used index in the field.

**NDWI (Normalized Difference Water Index)** — `(green - NIR) / (green + NIR)`. Water absorbs
near-infrared almost completely, so open water shows a strong positive value.

**NIR (Near-Infrared)** — wavelengths just past visible red, roughly 700-1400 nm. Invisible to
the eye but the single most informative range for vegetation.

**SWIR (Shortwave Infrared)** — roughly 1400-3000 nm. Sensitive to moisture content, which is
why it dominates burn, soil, and built-up indices.

---

## Change detection

**Change detection** — deciding, per pixel, whether the ground changed between two dates. The
output is a **change mask**: a binary image where 1 means changed and 0 means unchanged.

**Change mask / ground truth** — the labelled answer for a bitemporal pair, drawn by human
annotators. What metrics are computed against.

**CVA (Change Vector Analysis)** — treat each pixel's bands as a vector; the change magnitude is
the length of the difference vector between the two dates. Generalizes simple differencing to
use all bands at once.

**Class imbalance** — in change detection, "changed" pixels are usually a small percentage of
the image. A model that predicts "no change" everywhere can therefore score high accuracy while
being useless, which is exactly why accuracy is not reported here. **Measured on OSCD: 3.22% of
pixels are changed**, i.e. 1 in 31.1 (VERIFIED, all 9,595,514 labelled pixels).

**Distribution shift** — when two subsets of data that are used as if interchangeable in fact
have different statistics. **Measured on OSCD's official splits: train pools to 2.30% changed
pixels, test to 5.17% — the test split carries 2.25x the change density, and 5 of its 10 pairs
contain more change than any of the 14 train pairs** (VERIFIED). Cause: OSCD splits by city, and
cities differ in build rate. A threshold tuned on train will therefore under-fire on test.

**Percentile stretch** — a display-only transform: clip an image at (say) its 2nd and 98th
percentiles and rescale to 0-1, so a few very bright pixels do not make everything else look
black. It is per-image and non-linear, so it must never leak into the analysis path — doing so
would make two dates incomparable, which is fatal for change detection specifically.

**Pooled vs per-pair statistic** — a *pooled* rate is computed over every pixel in a split at
once, so large images dominate it; a *per-pair* statistic gives each image one vote regardless
of size. They can disagree, so this repo states which one it is reporting.

**Image differencing** — the simplest baseline: subtract date 1 from date 2 and threshold the
absolute difference.

**Otsu thresholding** — an automatic way to pick the threshold, by choosing the cut that best
separates the pixel-value histogram into two groups. The alternative to hand-picking a number.

**Siamese network** — a neural network that runs the *same* weights over both dates and compares
the resulting features. "Siamese" because it is two identical twins sharing one brain.

---

## Evaluation metrics

**Confusion matrix** — the 2x2 count of (predicted, actual) combinations: true positive, false
positive, false negative, true negative. Every metric below is derived from these four numbers.

**F1 score** — the harmonic mean of precision and recall, `2PR / (P + R)`. Used because it is
only high when *both* are high, so it cannot be gamed by sacrificing one.

**FN (False Negative)** — real change the model missed.

**FP (False Positive)** — the model flagged change where there was none.

**IoU (Intersection over Union)** — `TP / (TP + FP + FN)`. Of all pixels that either you or the
truth called "changed," what fraction did you both agree on. Stricter than F1 and the standard
metric for segmentation.

**Precision** — `TP / (TP + FP)`. Of the pixels you flagged as changed, what fraction really were.
"When it cries wolf, is there a wolf?"

**Recall** — `TP / (TP + FN)`. Of the pixels that really changed, what fraction did you catch.
"How much of the wolf problem did you find?"

**TP (True Positive)** — real change the model correctly flagged.

---

## Quantification — estimating *how much* changed without labels

*(Introduced by E020. All four terms are VERIFIED against the sources named in that entry.)*

**Quantification** — estimating the **class prevalence** of an unlabelled sample, given a scorer
fitted on a labelled sample whose prevalence differs. Note the contrast with classification: you are
not asked which pixels changed, only *what fraction* did. Named as a task by Forman in the data-mining
literature; the statistics and domain-adaptation literatures reached it independently, where it is
called **prior-probability shift** or **label-shift estimation**. This project needs it because E012
measured that knowing a scene's true change rate reaches 98.2% of the achievable F1.

**Label shift** (equivalently prior shift) — the assumption these methods run on: `P(y)` differs
between the two samples while `P(x | y)` does not. In this project's terms, what a changed pixel
*looks like* is assumed the same in Chongqing as in Paris; how *many* there are is not. E020 measured
that this holds for **unchanged** pixels once the score is scale-normalised and **fails for changed**
pixels, which is the reason its estimates cap out.

**CC / ACC (Classify and Count, Adjusted Classify and Count)** — CC is the naive estimator: threshold
and count the positives. It is biased, because a detector applied to prevalence `p` flags
`c = p*tpr + (1-p)*fpr`, which is affine in `p` with slope `tpr - fpr` — below 1 for any imperfect
detector, so counting **compresses** prevalence variation by that factor. ACC inverts the map:
`p_hat = (c - fpr) / (tpr - fpr)`. Exact in expectation; it also multiplies every error by
`1/(tpr - fpr)`, which is the whole tradeoff. Implemented as `remsense.changedet.adjusted_count`.

**Median Sweep** — compute ACC at every candidate threshold and take the **median** of the survivors,
so no single threshold choice can dominate. Forman's guard is part of the method: thresholds whose
`tpr - fpr` does not exceed **1/4** are discarded first, because those carry the worst amplification.
Implemented as `remsense.changedet.median_sweep`.

**Youden's J** — `tpr - fpr`, maximised over thresholds. Relevant here because it is the *minimum
variance* place to estimate a rate, and it need not be the threshold you deploy: **the cutoff used to
estimate the change rate and the cutoff used to draw the map are separate choices.**

---

## Benchmarks

*(All entries here are UNVERIFIED until confirmed against the primary source in
`docs/dataset_dossier.md`. Sizes and counts are recorded there only after being measured.)*

**LEVIR-CD** — a building change-detection benchmark of bitemporal high-resolution RGB pairs.

**OSCD (Onera Satellite Change Detection)** — bitemporal Sentinel-2 pairs, multispectral, with
urban-change ground truth. May be gated behind IEEE DataPort.

**S2Looking** — a building change-detection benchmark with side-looking (off-nadir) imagery,
which makes it harder than nadir-only datasets.

**WHU-CD** — a building change-detection dataset from Wuhan University.

---

## Tooling and infrastructure

**GDAL (Geospatial Data Abstraction Library)** — the C library that decodes essentially every
raster format. Notoriously painful to install standalone; `rasterio`'s wheels bundle their own
copy, which is why this project uses rasterio and avoids the raw `gdal` Python bindings.

**LangGraph** — a framework for building multi-step, stateful agent workflows as an explicit
graph of nodes rather than one loop of prompts.

**MPS (Metal Performance Shaders)** — Apple's GPU compute backend. On Apple Silicon there is no
CUDA, so `torch.device("mps")` is the only acceleration available.

**rasterio** — the Python library used here for reading and writing rasters. Wraps GDAL with a
numpy-shaped API.

**SAM (Segment Anything Model)** — a Meta foundation model that produces segmentation masks for
arbitrary objects from prompts, without task-specific training.

**torchgeo** — a PyTorch library of geospatial datasets, samplers, and models. Preferred here
over hand-rolled dataset code for benchmarks like LEVIR-CD and OSCD.
- **Average precision (AP)** — the area under the precision-recall curve: one number summarising how
  good a score is at ranking real change above non-change, across every possible cutoff. Preferred over
  ROC-AUC when the positive class is rare (change is 3.22% of pixels here) because AP ignores true
  negatives, exactly as IoU does. Compare **ROC-AUC**, which is inflated by the easy job of ranking the
  vast negative majority. Measured for both detectors in E014.
- **Degrees of freedom (of a feature cube)** — the number of genuinely independent directions its
  channels span, which can be fewer than the channel count. The project's 5-index cube has only **4**:
  NDBI is an exact algebraic function of NDWI and MNDWI, so one channel adds noise and no information
  (E015).
- **Oracle threshold** — a cutoff chosen using the answer key for the very scene being scored. Not a
  result and never reportable as one: it is an **upper bound** showing what perfect calibration would
  buy. Used throughout to separate "the score is bad" from "the cutoff was badly placed".
- **Prior shift** — when the proportion of positives differs between the data a model was fitted on and
  the data it is applied to, while the underlying classes look the same. OSCD has it badly: train is
  2.30% changed, test 5.17%. Estimating that new proportion from unlabelled data is the field called
  **quantification**, and it is the project's top open problem (E012, `RD-20260729-14`).
- **In-sample vs out-of-sample** — a correlation measured on the same data used to fit a relationship is
  *in-sample* and always flatters it; *out-of-sample* means fitted on one split and evaluated on another,
  untouched one. The distinction retired the |offset| pre-flight check: it looked strong in-sample four
  separate times and has no held-out skill (E016).
