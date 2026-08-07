# Fundamentals — the whole domain from absolute zero

> **Who this is for.** Someone (human or model) who is competent at programming.
> about satellites, remote sensing, or geospatial data. No prior term is assumed. Every acronym is
> spelled out on first use. If a sentence needs a word you have not been given yet, that is a bug in
> this document.
>
> **How to read it.** Straight through, in order. It builds. ~20 minutes.
>
> This file deliberately overlaps with `GLOSSARY.md` (lookup-shaped) and the notebooks
> (experiment-shaped). Same knowledge, third shape — narrative, so it can be read cold.

---

## Part 1 — What a satellite picture actually is

### 1.1 It is sunlight that bounced

A satellite camera does not "see" the ground. It measures **light that left the sun, hit the ground,
bounced, and travelled back up to the sensor.**

```
        *  the Sun
         \
          \   sunlight comes down
           \
            v
   ~~~~~~~~~~~~~~~~~~~~~~~~   the atmosphere (scatters and absorbs some of it)
            |
   =========v==============   the ground
            |
            v   some fraction bounces back up
       [ satellite ]  measures how much came back
```

Two consequences follow immediately, and they are not small:

- **No sunlight, no picture.** This kind of satellite is blind at night.
- **Clouds are opaque.** On a cloudy day you get an excellent photograph of the cloud.

A sensor like this is called **passive** — it measures energy that was already there. The opposite is
an **active** sensor, which supplies its own energy. Radar is active: it shouts and listens for the
echo, so it works at night and through cloud. (Radar has its own problems; see
`docs/sar_vs_optical.md`.)

### 1.2 The number in a pixel is a *fraction*, dressed up as an integer

What we ultimately want per pixel is **reflectance**: the fraction of incoming light the surface sent
back. Fresh snow reflects most of it (high reflectance); asphalt reflects little (low). Because it is
a fraction, it naturally lives between 0.0 and 1.0.

But storing decimals is wasteful, so providers multiply by 10,000 and store a whole number:

```
   true reflectance  0.2817
   x 10,000
   stored value      2817        <-- this is what is actually in the file
```

That stored integer has a name: a **DN**, short for **digital number**. It is just a count. It means
nothing until you divide it back down.

**This is the single most common beginner mistake in this field:** treating a DN as if it were a
physical measurement. A DN of 2817 is not "2817 of anything." It is 0.2817 reflectance in disguise.

### 1.3 A raster is a picture plus a note saying where on Earth it is

An ordinary photo is a grid of numbers. A **raster** is a grid of numbers **plus metadata** saying:

- **where** it is on Earth (a **CRS** — Coordinate Reference System — the rule turning pixel
  positions into positions on the planet),
- **how big** each pixel is on the ground,
- **which value means "no measurement here"** (the **nodata** value),
- **how many layers** it has.

Strip that metadata away and you have an image, not a raster. It can still be *looked at*; it can no
longer be *located*. (This exact distinction bites in this project — see `LANDMINES.md` §2.)

The standard file format is a **GeoTIFF**: a TIFF image with the geospatial metadata embedded in it.

---

## Part 2 — Bands: the part that makes this science rather than photography

### 2.1 Your eye has three channels; this satellite has thirteen

A phone photo has 3 layers: red, green, blue. Mix them and you get every colour you can perceive.

A Sentinel-2 satellite image has **13 layers**. Each layer is called a **band**, and each band records
a *different range of wavelengths* — a different slice of the light spectrum.

Only three of those 13 are colours you can see. **The other ten record light your eye cannot detect
at all**, and they are the interesting ones.

```
wavelength in nanometres (nm). 1 nm = one billionth of a metre.

  400        700               1400                    2200  2400
   |----------|-----------------|-----------------------|------|
   | VISIBLE  |  NEAR-INFRARED  |  SHORTWAVE INFRARED   |
   | (eye)    |     (NIR)       |        (SWIR)         |
   |          |                 |                       |
   B1 B2 B3 B4  B5 B6 B7 B8 B8A B9      B10      B11   B12
      |  |  |            |
    blue |  red         NIR
       green

   Your eye sees only the strip from about 400 to 700 nm.
   Everything to the right of that is invisible to you and visible to the satellite.
```

### 2.2 What each band is actually for

| bands | name | what it is used for |
|---|---|---|
| B02, B03, B04 | blue, green, red | the ordinary picture — what a camera sees |
| B08, B8A | **near-infrared (NIR)** | **plants.** Living leaves reflect NIR very strongly. The single most informative range in the whole spectrum. |
| B05, B06, B07 | red edge | the steep ramp between red and NIR; its exact shape reveals plant stress |
| B11, B12 | **shortwave infrared (SWIR)** | **moisture and material.** Water absorbs SWIR; dry soil, concrete and burn scars reflect it. |
| B01, B09, B10 | coastal aerosol, water vapour, cirrus | **not surface bands at all** — they measure the *atmosphere* so the others can be corrected |

That last row matters. Three of the 13 bands barely look at the ground. In this project we measured
B10 at **0.9% of B08's signal level** — effectively a flat near-zero plane — and later found that
**deleting those three bands made the model better** (`EXPERIMENT_LOG.md` E008).

### 2.3 Why plants are the key to everything

This is the one piece of physics worth genuinely internalising, because half the field follows from it.

A green leaf does two opposite things:

1. **It absorbs red light**, because chlorophyll uses red light for photosynthesis. So red
   reflectance over vegetation is **low**.
2. **It reflects near-infrared strongly**, because NIR is not useful for photosynthesis and the
   internal structure of leaf cells scatters it back out. So NIR reflectance is **high**.

Draw it and the shape is unmistakable:

```
 reflectance
     ^
 0.4 |                    ____----   VEGETATION: collapses in red,
     |                   /            then LEAPS in NIR
 0.3 |      ______      /
     |     /      \____/
 0.2 |    /                 ______
     |   /   BUILT-UP: flatter, and RISES into SWIR (dry mineral)
 0.1 |  /
     | /______ WATER: absorbs NIR and SWIR almost completely -> near zero
 0.0 |/
     +-------------------------------------------------> wavelength
      blue  green  red     NIR        SWIR1      SWIR2
```

**Three different surfaces, three unmistakably different shapes.** That plot is called a **spectral
signature**, and the fact that surfaces have distinguishable signatures is the entire basis of
optical remote sensing.

*(In this project we recovered exactly those three shapes from real data using unsupervised
clustering, without telling the algorithm what to look for — `notebooks/01_imagery_foundations.ipynb`.)*

---

## Part 3 — Spectral indices: turning 13 numbers into 1

### 3.1 The idea

If you want to know "is there vegetation here?", you do not need all 13 bands. You need the *gap*
between NIR and red — because that gap is what vegetation uniquely has.

So compute:

```
              NIR - red
   NDVI  =  -------------
              NIR + red
```

That is **NDVI**: **Normalized Difference Vegetation Index**. It is the oldest and most-used index in
remote sensing, and it is one subtraction and one division.

### 3.2 Why that specific *shape* of formula

Almost every classic index has the same form, `(a - b) / (a + b)`, called a **normalized difference**.
Two properties explain the ubiquity:

**Property 1 — the answer is always between −1 and +1.** For non-negative inputs the top can never
exceed the bottom. So NDVI values are comparable between images, sensors and dates with no further
calibration.

**Property 2 — overall brightness cancels out.** Multiply both bands by the same number *k*:

```
   (k·a − k·b)     k·(a − b)     a − b
   -----------  =  ---------  =  -----     the k disappears entirely
   (k·a + k·b)     k·(a + b)     a + b
```

Property 2 is the one that matters for change detection. Two pictures of the same city on different
days differ in overall brightness because the sun was at a different angle. A raw subtraction sees all
of that as change. An index is **immune** to it.

### 3.3 The family, and how to derive each one yourself

You do not need to memorise these. Look at the spectral-signature plot in §2.3, pick the two bands
where your target and its background disagree most, and put the bigger one on top:

| index | formula | detects | the reasoning |
|---|---|---|---|
| **NDVI** | (NIR − red)/(NIR + red) | vegetation | leaves absorb red, reflect NIR |
| **NDWI** | (green − NIR)/(green + NIR) | water | water absorbs NIR almost totally, so NIR ≈ 0 |
| **MNDWI** | (green − SWIR)/(green + SWIR) | water, better | concrete is *also* dark in NIR, so NDWI confuses the two; SWIR fixes it because dry concrete is bright in SWIR |
| **NDBI** | (SWIR − NIR)/(SWIR + NIR) | buildings | dry mineral surfaces reflect SWIR more than NIR — the exact inverse of vegetation |
| **NBR** | (NIR − SWIR2)/(NIR + SWIR2) | burned area | fire destroys leaves (NIR drops) and dries the ground (SWIR rises) |
| **BSI** | ((SWIR+red) − (NIR+blue))/((SWIR+red) + (NIR+blue)) | bare soil | soil is bright in SWIR and red, dim in NIR and blue |

`MNDWI` is the instructive one: it exists purely because someone noticed `NDWI` was misclassifying
concrete as water, and fixed it by swapping one band. That is what most of this field looks like.

### 3.4 The trap nobody warns you about

**Not all bands are the same size.**

Sentinel-2 records different bands at different levels of detail:

- 10 metres per pixel: B02, B03, B04, B08
- 20 metres per pixel: B05, B06, B07, B8A, B11, B12
- 60 metres per pixel: B01, B09, B10

So a 10 m band and a 20 m band covering the same city are **different-sized grids**. And NDBI needs
B11 (20 m) with B08 (10 m).

**You cannot divide two grids of different sizes.** Something must be resampled first, and that
choice is not free — it is a choice about which lie to tell:

- **Upsample the 20 m band to 10 m.** Output has 10 m dimensions but the SWIR content is still 20 m
  information smeared across four pixels. *It advertises 10 m and carries 20 m.*
- **Downsample the 10 m band to 20 m.** Honest about its resolution, but you threw away real detail.

We measured the cost of that choice: on average **0.88%** of NDBI's range, but **24.9% at the worst
pixel**, and **3.5x worse at edges** — which is exactly where buildings are.

---

## Part 4 — Change detection

### 4.1 The task

Two pictures of the same ground at two times, plus a human-drawn answer key saying which pixels
changed. The answer key is a **change mask**: a black-and-white image where white = changed.

A pair of images of the same place at two times is a **bitemporal pair**. "Bitemporal" just means
"two times."

### 4.2 The obvious approach, and why it disappoints

Subtract one from the other. Where the difference is big, call it change.

```
   score = | picture_2 − picture_1 |
   changed if score > some threshold
```

Reasonable, and it half-works. The problem:

```
   |T2 − T1|  =  real change   +   nuisance
                 (what we want)   (sun angle, season, haze, cloud)
```

Subtraction cannot separate those two terms; it reports the **sum**. We measured the nuisance term on
real data at **−654 to +609 DN** — and on two of fourteen city pairs the nuisance was *as large as
the signal*, so the detector performed **no better than a coin flip**. On one pair it did *worse* than
chance, meaning its answers were anti-correlated with the truth.

That is the central difficulty of the whole field, and it is a data problem, not an algorithm problem.

### 4.3 Two fixes that cost nothing

**Fix 1 — subtract the brightness shift.** If the whole scene got brighter, measure by how much and
remove it:

```
   offset = median(picture_2) − median(picture_1)
   score  = | (picture_2 − offset) − picture_1 |
```

The clever part: this needs **no answer key**. You might think you need to know which pixels are
unchanged to measure the shift — but since only ~3% of pixels change, the median over *all* pixels is
essentially the median over the unchanged ones. We verified that: the two estimates agree to within
23 DN out of a 36,000 range.

**Fix 2 — use all 13 bands, not one.** Treat each pixel's 13 values as a point in 13-dimensional
space and ask how far the point moved. That is just Pythagoras with more terms:

```
   distance = sqrt( (Δband1)² + (Δband2)² + ... + (Δband13)² )
```

This has an intimidating name — **CVA**, **Change Vector Analysis** — and is one line of code.

Measured effect of the two fixes together: detector quality rose from **0.660 to 0.830** on a 0-1
scale, and both hopeless pairs became usable.

---

## Part 5 — How to tell whether a detector is any good

### 5.1 Four numbers describe any result completely

Compare your prediction against the answer key, pixel by pixel. Four possible outcomes:

```
                       truth: changed     truth: unchanged
   you said changed        TP                  FP
   you said unchanged      FN                  TN

   TP  true positive   - real change, you caught it          (good)
   FP  false positive  - you cried wolf                      (bad)
   FN  false negative  - real change, you missed it          (bad)
   TN  true negative   - correctly left alone                (good)
```

That 2x2 table is the **confusion matrix**. Every metric below is arithmetic on those four counts.

### 5.2 The metrics, in plain words

- **Precision** = `TP / (TP + FP)` — *"of the things I flagged, how many were real?"* Punishes false
  alarms.
- **Recall** = `TP / (TP + FN)` — *"of the real things, how many did I find?"* Punishes misses.
- **F1** = the harmonic mean of the two. Used because it is only high when **both** are high, so you
  cannot game it by sacrificing one.
- **IoU** (**Intersection over Union**) = `TP / (TP + FP + FN)` — *"of every pixel either of us called
  changed, what fraction did we agree on?"* Stricter than F1.

### 5.3 The metric you must never use, and exactly why

**Accuracy** = `(TP + TN) / everything`. It seems like the natural choice. It is a disaster here.

Only **3.22%** of pixels in our data actually changed. So consider the laziest possible program:

```python
def predict(image):
    return "nothing changed"        # always
```

It has learned nothing. It cannot detect anything. Its **accuracy is 96.8%**.

```
   1000 pixels, 32 of which really changed.
   Predict "no change" everywhere:

   accuracy  = 968/1000 = 96.8%   <-- looks superb
   recall    =   0/32   =  0.0%   <-- found literally nothing
   IoU       =   0/32   =  0.0%   <-- correctly damning
```

Accuracy fails because `TN` is in the numerator and TN dominates. **F1 and IoU both exclude TN
entirely**, which is exactly why they are the right metrics for rare events.

In this codebase the function is deliberately named `accuracy_diagnostic_only` so that quoting it
looks wrong.

### 5.4 Ranking versus deciding — two separable things

A detector has two independent parts, and confusing them makes failures undiagnosable:

```
   images -> [ SCORER ] -> score per pixel -> [ THRESHOLD ] -> changed / unchanged
                  |                                 |
          is the RANKING good?            is the CUT in the right place?
          measured by AUC                 measured by F1 / IoU
```

**AUC** (**Area Under the ROC Curve** — ignore the name, it is a 1940s radar term) has one clean
meaning: *pick one changed pixel and one unchanged pixel at random; AUC is the probability the changed
one scores higher.* 0.5 = coin flip.

Why keep them separate? Because we found a city (`paris`) with **AUC 0.939 and F1 0.087**. The ranking
was excellent; the threshold was catastrophically misplaced for a city where only 0.29% of pixels
changed. Looking only at F1 would have blamed the wrong component entirely.

---

## Part 6 — What a machine learning model adds

### 6.1 The Siamese idea

Change detection has an unusual input: **two images that must be compared.** You could stack them into
26 channels and hope a network figures out that channel 0 and channel 13 are the same measurement at
different times. Nothing in the architecture tells it so.

A **Siamese network** builds that in. Named after conjoined twins: two identical branches sharing
**one** set of weights.

```
   picture 1                   picture 2
       |                           |
   [ ENCODER ] <== SAME WEIGHTS ==> [ ENCODER ]
       |                           |
   features A                  features B
       |                           |
       +------------+--------------+
                    |
                | A − B |      <- compare in FEATURE space, not pixel space
                    |
              [ DECODER ]
                    |
          probability of change, per pixel
```

Two things fall out of sharing weights:

1. **Identical ground gives identical features**, so `|A − B|` is zero for unchanged pixels *by
   construction* rather than by training.
2. **Half the parameters** — which matters enormously when you have little data.

And the comparison happens in **feature space**. That is the real advance over subtraction: the
encoder can learn features that are *already* immune to sun angle before any subtracting happens.

### 6.2 The counting trap that decides everything

Our training data has ~309,000 changed pixels. That sounds like plenty.

It is not, and here is why. We measured that if a pixel changed, its neighbour changed too with
probability **0.77 to 0.93** — versus a base rate of 0.3-3.8%. Change comes in **clumps**, because
buildings are contiguous objects.

So those 309,000 pixels are not 309,000 independent facts. They are about **1,192 buildings**, each
sampled at many adjacent pixels. The **effective sample size is the object count**, three orders of
magnitude smaller.

Consequence, and it came true exactly as predicted: our model has **225 parameters per change
object**. Vastly more capacity than signal. During training the loss fell steadily while performance
on held-out cities *peaked at epoch 3 of 24* and then wandered. It was memorising, not learning.

**And a second consequence for how you split data:** you must never split *pixels* or *tiles*
randomly. A test pixel's neighbours would land in the training set carrying nearly the same label and
nearly the same values — the model could look up the answer next door. Splits must be by whole
**city**.

### 6.3 What we got

| detector | F1 | IoU |
|---|---|---|
| best classical | 0.237 | 0.143 |
| Siamese U-Net, all 13 bands | 0.379 | 0.257 |
| Siamese U-Net, 10 surface bands | **0.432** | **0.302** |

Read those honestly: the learned model is **1.8x better than the classical floor**, and still **weak
in absolute terms**. IoU 0.30 means the predicted and true regions overlap on under a third of their
union. Also worth noting: the gain is almost entirely in **recall** — it finds much more change at a
similar false-alarm rate, rather than being more discerning.

---

## Part 7 — The five ideas worth carrying away

1. **Measure the data before modelling it.** Every important decision in this project was forced by a
   measurement, not chosen. Normalise because DN reaches 36,017. Tile because pair sizes vary. Split
   by city because autocorrelation lift is 24-270x. None of those were preferences.

2. **The nuisance is often as large as the signal.** In change detection the sun moved, the season
   turned, and the air was hazier. Any method that measures "difference" measures all of that too.

3. **Never use a metric with true negatives in it on rare events.** 96.8% accuracy while finding
   nothing at all.

4. **Separate the score from the threshold.** AUC judges ranking; F1 judges ranking *and* cut point.
   A good score with a bad cut looks identical to a bad score if you only measure F1.

5. **Count independent observations, not rows.** 309,000 pixels were really ~1,192 objects. That one
   correction predicted the model's overfitting before the model existed.

---

## Where to go next

- **Want to see these ideas as running code?** `notebooks/00_environment_smoke.ipynb`, then in order.
- **Want the terminology as a lookup table?** `docs/GLOSSARY.md`.
- **About to write code here?** `docs/LANDMINES.md` first — it lists the traps that produce *plausible
  wrong answers with no error raised*, which are the only kind that really hurt.
- **Wondering why something is built the way it is?** `docs/DECISIONS.md`.
