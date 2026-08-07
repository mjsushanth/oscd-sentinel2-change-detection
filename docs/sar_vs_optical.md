# SAR versus optical for change detection, and how each one fails

**What this document is.** A deep dive on the two sensor families used for change detection, why
you would choose one over the other, and the specific ways each breaks. Written for a reader who
has been through this repository's notebooks and therefore knows what optical change detection
looks like in practice — but has never touched radar.

**Epistemic status, stated up front and honestly.** This project worked **exclusively with optical
data** (Sentinel-2, via OSCD). Every claim about optical behaviour below that carries a number is
**VERIFIED** — measured in this repository, with the notebook named. Every claim about **SAR
behaviour is UNVERIFIED**: the sensor specifications were fetched from ESA documentation, but no SAR
imagery was acquired, loaded, or analysed here. Where I explain a SAR failure mode, I am relaying
standard domain knowledge that this repository has **not** tested. Those passages are marked.

That asymmetry is the honest position and it is worth keeping in view: the optical half of this
document is a research record, and the SAR half is a literature summary awaiting verification.

---

## 1. The physical difference, and why everything follows from it

**Optical (Sentinel-2) is a passive sensor.** It measures sunlight that reflected off the ground.
It supplies no illumination of its own.

**SAR (Sentinel-1) is an active sensor.** It emits microwave pulses and measures the echo.

```
   PASSIVE OPTICAL                          ACTIVE SAR
   (Sentinel-2)                             (Sentinel-1)

        * Sun                                  [satellite]
         \                                       |  \
          \  sunlight                            |   \  emitted pulse
           \                                     |    \
            v                                    v     v
   ~~~~~~~~~~~~~~~~~~ cloud: OPAQUE      ~~~~~~~~~~~~~~~~~~ cloud: TRANSPARENT
            |                                          |
   =========v========== ground             ===========v======== ground
            |                                          ^
            v  reflected                               |  backscattered echo
       [satellite]                               [satellite]

   needs: daylight, clear sky              needs: nothing external
   measures: surface REFLECTANCE           measures: surface ROUGHNESS,
             (colour, chemistry)                     GEOMETRY, moisture
```

Three consequences, and they are the whole reason anyone maintains both:

| | optical | SAR |
|---|---|---|
| works at night | **no** — no sunlight, no image | **yes** |
| works through cloud | **no** — cloud is opaque at these wavelengths | **yes** — microwaves pass through |
| what it measures | reflectance: colour, vegetation health, material chemistry | backscatter: surface roughness, geometry, dielectric properties (mostly moisture) |
| interpretable by eye | yes — a false-colour composite looks like a photograph | **no** — needs training to read |

**VERIFIED specifications**, fetched from ESA Copernicus SentiWiki 2026-07-28 (HTTP 200):

- **Sentinel-1** (`https://sentiwiki.copernicus.eu/web/s1-mission`): centre frequency
  **5.405 GHz**, wavelength **~5.55 cm** (C-band). Orbit **693 km**, inclination **98.18°**.
  Repeat cycle **12 days** for a single satellite; the two-satellite constellation originally gave
  a **6-day** cycle, with revisit "less than 1 day at the Arctic" and "in 3 days at the equator."
  Modes: **SM** 80 km swath at ~5x5 m; **IW** 250 km at 5x20 m; **EW** 400 km at 20x40 m;
  **WV** 20x20 km vignettes at 5x5 m every 100 km. Polarisations: **HH+HV, VV+VH, VV, HH** (Wave
  mode single-pol only).
- **Sentinel-2** (`https://sentiwiki.copernicus.eu/web/s2-mission`): 13 bands at 10/20/60 m,
  swath **290 km**, revisit **10 days** per satellite / **5 days** for the constellation. Full band
  table in `docs/GLOSSARY.md`, cross-validated against on-disk raster sizes in notebook 01.

Note the resolution comparison is not as simple as it looks. Sentinel-1 IW is "5 m by 20 m" —
**anisotropic**, because range and azimuth resolution come from different physics. Sentinel-2's
10 m is square. So "which is higher resolution" has no single answer, and any comparison has to say
in which direction.

---

## 2. Why this project's central problem is an optical-only problem

This is the one place where this repository can say something earned rather than relayed.

Notebook 03 measured the **radiometric offset** between the two dates of each OSCD pair, over pixels
the ground truth calls **unchanged**. Result (**VERIFIED**): **-654 to +609 DN** on band B08. On two
of fourteen training pairs the change signal was indistinguishable from that nuisance — `pisa` at a
signal-to-nuisance ratio of **1.00**, and `saclay_e` at **0.84**, meaning changed pixels differed
*less* between dates than unchanged ones did. Naive single-band differencing scored **AUC 0.462** on
saclay_e: worse than a coin flip, actively anti-correlated.

**Where does that offset come from?** Sun elevation differs between acquisitions years apart.
Season changes vegetation and shadow length. Atmospheric haze varies day to day. None of it is
change on the ground, and all of it lands in the measurement.

**A passive sensor cannot avoid this**, because the illumination is not under its control. This is
not a flaw in Sentinel-2 or in differencing — it is structural to measuring reflected sunlight at
two arbitrary moments.

**SAR does not have this particular problem.** It supplies its own illumination at a fixed
frequency, power, and polarisation, so the "sun angle" term simply does not exist. Two Sentinel-1
acquisitions from the same relative orbit illuminate the ground identically.

**UNVERIFIED — this repository has not tested it.** The claim that SAR change detection therefore
avoids the offset problem follows from the physics and from standard domain practice, but no SAR
pair was analysed here. The honest framing: *this project measured a large nuisance term that is
specific to passive sensing, and there is good reason to expect an active sensor not to share it.*
Turning that into a verified claim would mean acquiring a Sentinel-1 pair over an OSCD city and
running the same measurement — which is a well-defined and worthwhile follow-up.

---

## 3. How optical change detection fails — VERIFIED, measured here

Every item in this section was measured in this repository. Notebook references given.

### 3.1 Illumination and atmosphere dominate the difference signal
**Measured (nb03):** offset -654..+609 DN over unchanged pixels; 2 of 14 pairs at or below chance
for naive differencing; mean AUC **0.660**.
**Mitigation that works (nb03, nb04):** a **label-free** per-band median offset correction. The
all-pixel median matches the ground-truth-informed one to **23 DN, correlation 0.99982**, because
change is only 3.22% of pixels. Combined with using all 13 bands, mean AUC rises **0.660 → 0.830**
and **no pair remains at or below chance**.

### 3.2 Cloud produces enormous false change
**Partially measured (nb01).** Cloud is bright and spectrally flat across the visible-to-SWIR range,
because it is scattering droplets rather than a surface. A cloud present on one date and absent on
the other is a large difference in every band over a contiguous area, which any difference-based
detector will flag.

**And the honest part:** my attempt to screen for it **failed twice**. Version one computed
"flatness" across all 13 bands, including B10 at ~0.0015 reflectance while surface bands sit at
0.1-0.3 — so the spread was large for *every* pixel and the test reported **0.000% cloud
everywhere**, which reads as "no cloud" and means "unreachable threshold." Version two, restricted
to the 10 surface bands, fires — but its top hits are **dubai (11.9%), abudhabi (7.1%), lasvegas
(0.9%)**, all arid cities where the *ground* is bright and flat. It is finding **sand**. The
measured fractions are VERIFIED; interpreting them as cloud is **UNVERIFIED and doubtful**, and the
ranking is not carried forward anywhere in this project.

Doing it properly needs the cirrus band (B10) used as designed, or an established cloud-mask
algorithm. Neither was done here.

### 3.3 Co-registration error puts false change on every building edge
**Measured indirectly (nb01, nb02).** OSCD's authors ran a dedicated co-registration step (GeFolki,
per the bundled README), so gross misalignment is handled. But residual error concentrates at
edges, and two independent measurements here point at the same place:
- **DN=0 pixels are 82.85% within 2 px of a border**, in a strip covering 1.21% of the area — a
  **68.6x enrichment** (nb01).
- The **resolution-resampling disagreement is 3.5x larger on high-gradient pixels** than flat ones
  (nb02: 0.02567 vs 0.00736 mean absolute NDBI difference).

So the least trustworthy pixels are exactly the boundary pixels — and notebook 04 showed that a 3x3
object detected one pixel off scores only **4 of 9** pixels correct, with the median OSCD change
object being 39 pixels (~6x6). Boundary error is most of the error.

### 3.4 Mixed resolution forces a lie
**Measured (nb01, nb02).** Sentinel-2 images at 10/20/60 m. Four of six indices in
`remsense.indices` mix resolutions and **cannot be computed** until something is resampled. Either
upsample (output claims 10 m, carries 20 m) or downsample (honest, but throws away detail you paid
for). Measured cost of the choice on NDBI: mean **0.88%** of the index span, **24.9% worst-case**,
concentrated at edges.

### 3.5 Seasonal vegetation change is real change that nobody wants
**Not measured here — UNVERIFIED.** A field that is bare in one image and green in the next has
genuinely changed, and NDVI will say so loudly. For urban-growth monitoring it is a false positive.
This is a *labelling* problem rather than a sensor problem: it depends entirely on what the user
means by "change." OSCD's ground truth is urban change specifically, so seasonal vegetation
difference is unlabelled — and notebook 04's false positives may well include a lot of it. Checking
that would mean cross-referencing predicted false positives against an NDVI difference map, which
is a cheap and interesting experiment not run here.

---

## 4. How SAR change detection fails — UNVERIFIED, relayed not tested

**Everything in this section is standard domain knowledge that this repository has NOT verified.**
No SAR data was acquired or analysed. I include it because a reader comparing the two families needs
to know that SAR trades one set of problems for another rather than solving change detection — but
each item should be treated as a hypothesis to check, not a finding.

### 4.1 Speckle
A SAR image of a uniform field is not uniform — it has a strong grainy texture. This is **speckle**,
and it is not sensor noise in the usual sense. It arises because each resolution cell contains many
scatterers whose returned waves interfere coherently, adding constructively or destructively
depending on sub-wavelength geometry. The result is multiplicative, not additive.

Consequence for change detection: a pixel-by-pixel difference between two SAR images is dominated by
speckle. Standard practice is **ratioing in the log domain rather than differencing**, and spatial
or multi-look averaging first.

Interesting connection to this repository: notebook 04 implements exactly that log-ratio operator
(`remsense.changedet.band_ratio`) and **verified** why it helps against multiplicative effects — a
scene-wide scaling becomes a *constant* `log k` rather than a brightness-proportional term
(measured: differencing nuisance 600 vs 3000 across a dark/bright split, log-ratio 0.2231 in both).
So the tool SAR practice reaches for is already here and its key property is verified; only its
application to actual speckle is untested.

### 4.2 Geometric distortion: layover, shadow, foreshortening
SAR is a **side-looking** ranging instrument, not a camera. It measures distance along the radar
line of sight, so terrain relief distorts the image in ways that have no optical analogue:
- **Layover** — a tall building's top is *closer* to the sensor than its base, so it appears
  displaced toward the sensor, sometimes overlapping ground in front of it.
- **Radar shadow** — ground behind a tall object receives no illumination at all, and returns
  nothing.
- **Foreshortening** — slopes facing the sensor are compressed.

Consequence: in dense urban areas — precisely where building change matters — the geometry is
severe. And crucially, **layover and shadow depend on viewing geometry**, so two acquisitions from
different orbit tracks are not comparable. SAR change detection normally requires the same relative
orbit, which reduces how many usable pairs exist.

### 4.3 Sensitivity to moisture confounds material change
Radar backscatter depends strongly on the dielectric constant, which is dominated by water content.
So a field before and after rain can differ more than a field before and after a building appears.
Optical has an analogous problem (wet soil is darker) but far weaker.

### 4.4 It is not interpretable by eye
A Sentinel-2 false-colour composite looks like a photograph and an annotator can label it. A SAR
amplitude image looks like grey static to the untrained eye. This has a practical consequence that
matters for this project specifically: **ground-truth labelling is harder and rarer for SAR**, which
is part of why the benchmark landscape (`docs/benchmark_landscape.md`) is so heavily optical.

---

## 5. Choosing between them

| requirement | choose | why |
|---|---|---|
| monitoring during monsoon / persistent cloud | **SAR** | optical returns pictures of cloud |
| night-time or polar-winter monitoring | **SAR** | no sunlight to reflect |
| vegetation health, crop state, burn severity | **optical** | needs spectral bands; SAR has no NIR/SWIR equivalent |
| distinguishing surface *materials* | **optical** | 13 bands of chemistry vs one frequency of geometry |
| flood extent under cloud | **SAR** | the classic case: floods come with storms, storms come with cloud |
| ground deformation (mm-scale) | **SAR** (interferometry) | optical cannot do this at all |
| a human must verify each detection | **optical** | interpretable by eye |
| minimising illumination nuisance | **SAR** *(expected)* | this project measured -654..+609 DN of it in optical (VERIFIED); SAR avoiding it is UNVERIFIED here |

**The practical answer is usually both.** SAR for guaranteed temporal coverage, optical for
interpretation and material discrimination. Which is exactly why Sentinel-1 and Sentinel-2 were
designed as complementary missions on compatible orbits, and why a serious geospatial-intelligence
system would fuse them rather than choose.

---

## 6. What would make this document verified rather than half-relayed

Concrete, ordered, and none of it done:

1. **Acquire one Sentinel-1 IW pair over an OSCD city** — `paris` or `hongkong`, same relative
   orbit, dates bracketing the OSCD acquisition dates (available per city in `dates.txt`).
2. **Run the identical measurement from notebook 03** — the radiometric-offset-equivalent for
   backscatter, over the OSCD ground-truth-unchanged pixels. This would directly test §2's central
   claim: does an active sensor avoid the nuisance term that dominates optical differencing?
3. **Compare log-ratio against differencing on that SAR pair**, using
   `remsense.changedet.band_ratio` as-is. The operator is already implemented and its
   multiplicative-nuisance property is already verified; only speckle is untested.
4. **Quantify speckle** — the coefficient of variation over a visibly uniform region — and measure
   how much multi-look averaging reduces it.
5. **Fuse.** Concatenate SAR backscatter with Sentinel-2 bands as extra channels into the notebook
   05 Siamese U-Net and see whether the 1.51x-over-baseline figure moves. This is the experiment
   that would actually matter, and it is well-defined: the model, the tiling, the metrics and the
   baseline are all already in place.

Until at least steps 1-2 are done, §4 of this document should be read as a reading list rather than
as results.

---

## Sources

**VERIFIED — fetched 2026-07-28, HTTP 200:**
- ESA Copernicus SentiWiki, Sentinel-1 mission: `https://sentiwiki.copernicus.eu/web/s1-mission`
- ESA Copernicus SentiWiki, Sentinel-2 mission: `https://sentiwiki.copernicus.eu/web/s2-mission`
- ESA Copernicus SentiWiki, Sentinel-2 products: `https://sentiwiki.copernicus.eu/web/s2-products`

**VERIFIED — measured in this repository:** notebooks 01, 02, 03, 04 and the records in
`artifacts/*.json`. Specific numbers cited inline with their notebook.

**UNVERIFIED:** every SAR *behavioural* claim in §4, and the seasonal-vegetation discussion in §3.5.
These are standard domain knowledge relayed without testing. No SAR imagery was acquired or analysed
in this project. The GeFolki co-registration toolbox referenced by OSCD's README
(`https://github.com/aplyer/gefolki`) was **not** fetched.
