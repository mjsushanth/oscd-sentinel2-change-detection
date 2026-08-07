# How a grounded-citation agent would consume the `remsense` primitives

**What this document is.** A design for a multi-agent system that answers geospatial-intelligence
questions ("did anything get built near this coordinate between 2016 and 2018?") by calling the
functions this project already built, and that **cites its evidence** rather than asserting.

**Status, stated up front.** This is a **design, not an implementation.** LangGraph is **not
installed** in this project's virtualenv (`verify_environment.py` lists what is), and no code in this
document has been executed. The LangGraph API shown *is* verified — fetched from the official
documentation on 2026-07-29 — but the `remsense`-specific glue code is illustrative.

What makes this design worth writing now rather than later: notebooks 00-05 produced a set of
**concrete constraints on what such an agent may truthfully say.** Those constraints are the valuable
part, and most of them are counterintuitive enough that they would be violated by any agent designed
without them.

---

## 1. Why "grounded citation" is the hard requirement

A geospatial-intelligence answer is only useful if it can be checked. Compare:

```
  UNGROUNDED (useless, and dangerous):
    "Yes, significant construction occurred in the northern part of the area."

  GROUNDED (checkable):
    "Detected 3 change regions totalling 4,700 m^2.
     Largest: 2,100 m^2 centred at 54.5871 E, 24.3402 N.
     Source: OSCD abudhabi, imgs_1 (2016-01-20) vs imgs_2 (2018-03-28), EPSG:4326.
     Method: absdiff_corrected, threshold at the 97.5th percentile.
     Expected reliability: F1 0.237 +- 0.150 on 10 held-out cities (notebook 04).
     Caveat: this threshold was tuned on cities with a 2.30% change rate; if this
             scene's rate differs, expect systematic under- or over-firing."
```

The second answer is longer and much less confident, and that is the point. Every number traces to a
file, a date, a method and a measured reliability. **The uncertainty is part of the answer, not an
apology appended to it.**

This project's own epistemic discipline — VERIFIED / UNVERIFIED labels, provenance recorded for every
figure, refusing to quote a published number that was not fetched — is the same discipline, applied
by hand. The agent design below is an attempt to make it mechanical.

---

## 2. The tool surface `remsense` already exposes

These functions exist and are tested (`tests/` — 104 tests, 99 passed, 5 deliberate xfails).
**VERIFIED: the signatures below were read from the modules in this repository.**

| tool | backed by | returns |
|---|---|---|
| `describe_scene` | `io_stac.describe_raster` | shape, dtype, **CRS**, resolution, nodata, bounds |
| `list_available_pairs` | filesystem + `io_stac.read_oscd_dates` | city names and both acquisition dates |
| `measure_download_size` | `io_stac.measure_remote_size` | `Content-Length` in bytes, or `None` |
| `compute_index` | `indices.compute_all_indices` | NDVI / NDWI / MNDWI / NDBI / NBR / BSI arrays |
| `detect_change` | `changedet.compute_score` + `apply_threshold` | binary change mask |
| `estimate_date_offset` | `changedet.estimate_radiometric_offset` | per-band radiometric offset, **label-free** |
| `score_against_truth` | `metrics.all_metrics` | TP/FP/FN/TN, precision, recall, F1, IoU |
| `tile_scene` | `tiling.tile_pair` | fixed tiles with pair provenance retained |

Two of these are unusually valuable as agent tools and deserve calling out:

**`estimate_date_offset` is a self-diagnosis tool.** Notebook 03 measured that `|offset|` predicts how
well differencing will work — **Pearson r = -0.797, p = 0.0006** across 14 pairs — and that the
label-free estimate matches the ground-truth-informed one to **23 DN (correlation 0.99982)**. So an
agent can call it on *unlabelled* imagery and know in advance whether to trust its own answer. That
is a rare thing: a cheap, honest confidence signal that requires no ground truth.

**`score_against_truth` deliberately has no `accuracy` output.** The function is
`accuracy_diagnostic_only`, named to be unquotable. At OSCD's 3.22% change rate a do-nothing detector
scores **96.8% accuracy with 0.0 IoU** (VERIFIED, notebook 04). An agent that reported accuracy would
be confidently, catastrophically wrong, so the tool surface makes that hard to do by accident.

---

## 3. Graph topology

```
                              [ user question ]
                                     |
                                     v
                        +------------------------+
                        |   PLANNER              |
                        |   what is being asked? |
                        |   which pair? which    |
                        |   method?              |
                        +------------------------+
                                     |
                                     v
                        +------------------------+
                        |   PRE-FLIGHT           |  <-- the step most designs omit
                        |   estimate_date_offset |
                        |   describe_scene       |
                        |   -> is this pair even |
                        |      analysable?       |
                        +------------------------+
                              /            \
                   offset large             offset small
                        |                        |
                        v                        v
          +---------------------+     +------------------------+
          | DEGRADE             |     |   ANALYSE              |
          | say so, lower the   |     |   compute_index        |
          | confidence, or      |     |   detect_change        |
          | refuse             |     |   (georeferenced!)     |
          +---------------------+     +------------------------+
                        \                       /
                         \                     /
                          v                   v
                        +------------------------+
                        |   GROUND               |
                        |   attach coordinates,  |
                        |   areas, dates, source |
                        |   file, method, and    |
                        |   measured reliability |
                        +------------------------+
                                     |
                                     v
                        +------------------------+
                        |   CRITIC               |
                        |   every claim cited?   |
                        |   caveats attached?    |
                        |   no accuracy quoted?  |
                        +------------------------+
                              |            |
                        fails |            | passes
                              v            v
                        (back to      [ answer + citations ]
                         GROUND)
```

The **PRE-FLIGHT** node is the one this project's findings argue for most strongly, and the one a
naive design would skip. Notebook 03 measured **2 of 14 pairs where naive differencing is at or
below chance** — `saclay_e` at **AUC 0.462**, which is *anti*-correlated. An agent that ran its
detector on such a pair and reported the result confidently would be worse than useless. Because
`estimate_date_offset` is label-free and predictive, the agent can decline *before* wasting the
computation, and say why.

The **CRITIC** node is a structural, not stylistic, choice: a separate pass whose only job is to
check that each claim carries its provenance. Self-critique in the same pass that produces the answer
tends to rationalise it — a pattern visible repeatedly in this project's own ledger, where the
defects that mattered were found by *re-reading executed output*, not while writing it.

---

## 4. Tool definitions, in verified LangGraph API

**API provenance: VERIFIED.** The LangGraph and LangChain API below was fetched from the official
documentation (`docs.langchain.com/oss/python/langgraph/workflows-agents` and `.../quickstart`) on
2026-07-29 via Context7. **The `remsense` glue code is illustrative and has not been executed** —
LangGraph is not installed here.

```python
# VERIFIED import paths, per current LangGraph/LangChain documentation.
from typing import Literal

from langchain.tools import tool
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

# This project's own primitives -- absolute imports, no sys.path manipulation.
from remsense.changedet import apply_threshold, compute_score, estimate_radiometric_offset
from remsense.io_stac import describe_raster, read_oscd_dates, read_oscd_native_bands
from remsense.metrics import all_metrics


@tool
def assess_pair_quality(city: str) -> dict:
    """Judge whether a bitemporal pair is analysable BEFORE running detection.

    Returns the label-free radiometric offset between the two dates. Notebook 03 measured that
    |offset| predicts detector performance at r = -0.797 (p = 0.0006, n = 14 pairs), so a large
    offset is advance warning that differencing will be unreliable on this pair.

    Args:
        city: OSCD city name, e.g. "abudhabi".
    """
    bands_before = read_oscd_native_bands(_city_dir(city), date_index=1, rectified=True)
    bands_after = read_oscd_native_bands(_city_dir(city), date_index=2, rectified=True)
    offset = estimate_radiometric_offset(_stack(bands_before), _stack(bands_after))

    magnitude = float(abs(offset).max())
    # Thresholds read off notebook 03's measured distribution (-654 .. +609 DN), not invented.
    if magnitude > 500:
        verdict = "unreliable -- offset comparable to the change signal on this dataset"
    elif magnitude > 250:
        verdict = "degraded -- expect reduced separability"
    else:
        verdict = "acceptable"

    return {
        "city": city,
        "dates": read_oscd_dates(_city_dir(city)),
        "max_abs_offset_dn": magnitude,
        "verdict": verdict,
        "evidence": (
            "notebook 03 measured |offset| vs AUC at Pearson r = -0.797 (p = 0.0006) over 14 "
            "OSCD training pairs; 2 of those pairs were at or below chance"
        ),
    }


@tool
def detect_change_georeferenced(city: str, method: str = "absdiff_corrected",
                                percentile: float = 97.5) -> dict:
    """Detect change and return results with REAL coordinates.

    Reads the NATIVE imgs_N/ folders, not the rectified ones. This is not a stylistic
    preference: notebook 01 verified that OSCD's `_rect` copies have crs=None and
    res=(1.0, 1.0), and that torchgeo 0.9.0 reads those folders. A torchgeo-loaded OSCD
    sample therefore CANNOT report where a change occurred or its area in m^2. Any tool
    that must answer "where" has to bypass the standard loader.

    Args:
        city: OSCD city name.
        method: one of remsense.changedet.SCORERS.
        percentile: score percentile above which a pixel is called changed.
    """
    native = read_oscd_native_bands(_city_dir(city), date_index=1, rectified=False)
    reference = describe_raster(native["B04"]["path"])
    if not reference["has_crs"]:
        # Refuse rather than silently returning pixel indices dressed up as coordinates.
        return {"error": "no CRS available; cannot produce georeferenced output", "city": city}

    score = compute_score(method, _stack_rect(city, 1), _stack_rect(city, 2))
    mask = apply_threshold(score, _percentile(score, percentile))

    return {
        "city": city,
        "n_changed_pixels": int(mask.sum()),
        "crs": reference["crs"],
        "bounds": reference["bounds"],
        "regions": _connected_components_with_coordinates(mask, reference),
        "provenance": {
            "source": f"OSCD {city}, native imgs_1 and imgs_2",
            "dates": read_oscd_dates(_city_dir(city)),
            "method": method,
            "threshold_percentile": percentile,
        },
        "measured_reliability": {
            "note": (
                "F1 0.237 +- 0.150, IoU 0.143 +- 0.097 for absdiff_corrected on 10 held-out "
                "OSCD cities (notebook 04). Per-pair std is a large fraction of the mean."
            ),
            "known_failure_mode": (
                "The threshold encodes a change rate. Tuned on cities averaging 2.30% changed "
                "pixels; applied to a 5.17% split it under-fires (precision 0.394 vs recall "
                "0.217). Notebook 04 measured threshold transfer costing 24.2% of achievable F1."
            ),
        },
    }
```

The graph itself follows the documented pattern directly:

```python
TOOLS = [assess_pair_quality, detect_change_georeferenced]
llm_with_tools = llm.bind_tools(TOOLS)


def llm_call(state: MessagesState):
    """The LLM decides which tool to call, or that it has enough to answer."""
    return {"messages": [llm_with_tools.invoke(
        [SystemMessage(content=GROUNDING_CONTRACT)] + state["messages"]
    )]}


def should_continue(state: MessagesState) -> Literal["tools", END]:
    return "tools" if state["messages"][-1].tool_calls else END


builder = StateGraph(MessagesState)
builder.add_node("llm_call", llm_call)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge(START, "llm_call")
builder.add_conditional_edges("llm_call", should_continue, ["tools", END])
builder.add_edge("tools", "llm_call")
agent = builder.compile()
```

---

## 5. The grounding contract

The system prompt is where this project's findings become enforceable rules. Every clause below
traces to a specific measurement.

```
GROUNDING_CONTRACT = """
You answer geospatial change-detection questions using only the provided tools.

MANDATORY:
1. Every quantitative claim cites the tool call that produced it. No number without a source.
2. Always call assess_pair_quality BEFORE detect_change_georeferenced. If its verdict is
   "unreliable", say so in the answer and lower your confidence explicitly. Do not run a
   detector and report the result as though the pair were sound.
3. Report areas in m^2 only when the tool returned a CRS. If it returned an error about a
   missing CRS, report pixel counts and state that no georeferenced area is available.
4. Never report accuracy. The tools do not expose it, for a measured reason: at a 3.22%
   change rate a do-nothing detector scores 96.8% accuracy with 0.0 IoU.
5. Always attach the measured reliability and the known failure mode from the tool output.
   A detection without its expected F1 is not an answer.
6. Never compare these results to published benchmark numbers. None were fetched into this
   system, so any such comparison would be fabricated.
7. When precision and recall differ substantially, say which. High precision with low recall
   means "what I found is probably real, but I missed a lot" -- a materially different
   statement from the reverse, and the user needs to know which one applies.
"""
```

Clause 7 exists because notebook 04 found the pattern empirically: the transferred threshold
produced **precision 0.394 against recall 0.217** on the test split. An answer reporting "F1 0.237"
hides that entirely, and the two error modes have different operational consequences — a missed
building versus a false alarm are not interchangeable to anyone acting on the answer.

---

## 6. What this project's findings forbid the agent from doing

The most useful output of the whole exercise. Each row is a mistake a reasonable designer would make,
and a measurement showing why it is a mistake.

| tempting design | why it is wrong | evidence |
|---|---|---|
| Load OSCD via torchgeo and report coordinates | torchgeo reads `imgs_N_rect/`, which have **`crs=None`**. Coordinates would be pixel indices dressed up as positions. | nb01, VERIFIED |
| Report `accuracy` because users understand it | A do-nothing detector scores **96.8%** at OSCD's 3.22% change rate | nb04, VERIFIED |
| Use a fixed threshold everywhere | A threshold encodes a **change rate**; transfer costs **24.2%** of achievable F1 | nb04, VERIFIED |
| Trust the detector on any pair | **2 of 14** pairs are at or below chance for naive differencing; one **anti**-correlated (AUC 0.462) | nb03, VERIFIED |
| Prefer spectral indices for robustness | They are brightness-invariant, so this seems obviously right — but index-space detection came **last of six**, with an **AUC deficit of 0.104** | nb04, VERIFIED (prediction falsified) |
| Report a single F1 for the scene | Per-pair std is a large fraction of the mean (**±0.150** on a mean of 0.237) | nb04, VERIFIED |
| Average metrics over tiles | Overlapping tiles over-weight interior pixels ~4x and are not comparable to whole-image numbers | nb05, VERIFIED |
| Cite a published OSCD score for context | **No published figure was ever fetched here.** Quoting one would be fabrication | this repo, by policy |
| Mask nodata silently | OSCD declares `nodata=None` while DN=0 *is* ESA's reserved NO_DATA, **82.85%** of it border-concentrated. Masking imposes an interpretation | nb01, VERIFIED |
| Trust a cloud filter | This project's own cloud heuristic failed **twice** — first unreachable, then finding desert sand | nb01, VERIFIED |

The fifth row is the one I would most want a designer to see. It is not an obvious error. It follows
from two *separately verified* facts — indices cancel brightness exactly (nb02), and brightness is
the dominant nuisance (nb03) — and it is still wrong. Only testing revealed it. An agent whose tool
selection preferred index-based methods on that reasoning would be systematically worse and would
have a compelling-sounding justification for being so.

---

## 7. Honest assessment of this design

**What is solid:**
- The tool surface exists, is tested, and returns provenance.
- The LangGraph API shown is fetched and current, not recalled.
- The forbidden-designs table is entirely backed by measurements in this repository.
- `assess_pair_quality` is a genuinely useful pattern: a label-free, empirically validated
  self-confidence signal. Most agent designs have no equivalent.

**What is unproven — and this is most of it:**
- **Nothing here has been run.** LangGraph is not installed. No code in §4 has executed.
- **Whether an LLM will actually honour the grounding contract is UNVERIFIED.** Prompt-level rules
  are not guarantees, and clause 2 in particular (always pre-flight) is the kind of instruction
  models skip when the question seems easy. Enforcing it structurally — making
  `detect_change_georeferenced` *reject* calls that were not preceded by `assess_pair_quality` — would
  be more robust than asking politely, and is the first thing I would change.
- **The CRITIC node may not work.** Having a model check its own citations is plausible but untested,
  and could easily become a rubber stamp. A deterministic validator (does every number in the answer
  appear in some tool output?) would be weaker in scope but actually reliable.
- **The offset thresholds (250 / 500 DN) are eyeballed** from notebook 03's measured range. They are
  not calibrated against a target error rate, and calling one pair "unreliable" and another
  "degraded" on that basis is a judgement, not a measurement.
- **The whole design is OSCD-shaped.** Every threshold, reliability figure and caveat comes from 24
  pairs of one dataset. On LEVIR-CD — 637 pairs, RGB only, 0.5 m — most of the numbers in the
  grounding contract would be wrong, and the agent has no mechanism for knowing that.

**The single most valuable next step** is not to build this. It is ablation **A1** from
`docs/EXPERIMENT_LOG.md`: check whether the learned model's 1.51x improvement is stable across seeds.
The grounding contract quotes reliability figures as though they were established, and one of them
rests on a single run that a prototype disagreed with by **0.04 F1 — a third of the effect**. An
agent citing an unstable number with full provenance is still citing an unstable number, and the
provenance makes it *more* persuasive, not less. Get the measurements right before making them
quotable.

---

## Sources

**VERIFIED — fetched 2026-07-29 via Context7 from official LangGraph documentation:**
- `docs.langchain.com/oss/python/langgraph/workflows-agents` — `@tool` decorator, `StateGraph`,
  `add_conditional_edges`, `ToolNode`, `MessagesState`, `bind_tools`, the agent-loop pattern.
- `docs.langchain.com/oss/python/langgraph/quickstart` — `START`/`END`, `should_continue` routing,
  `compile()`, invocation.

**VERIFIED — read from this repository:** all `remsense` function signatures; all measurements cited
by notebook number; test counts.

**UNVERIFIED:** that any of the code in §4 runs (LangGraph is not installed and none was executed);
that an LLM will honour the grounding contract; that the CRITIC node adds value; the specific
250/500 DN offset thresholds; and that any of the design transfers beyond OSCD.
