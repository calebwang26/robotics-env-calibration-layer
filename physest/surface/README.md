# Support surface: what the object is sitting on

Tracker item B24. Two functions:

```python
from physest.surface import identify_surface, friction_with_surface

s = identify_surface(["mug_on_desk.jpg"])        # one Claude vision call, cached
s.top_materials()      # ('wood', 'laminate', 'mdf')     the material table's own names
s.top_classes()        # ('hard',)                       the table's five kinds of surface
s.unknown              # 0.08                            confidence it cannot be told
s.what_it_is, s.evidence                                 # the model's words & visible cues

friction_with_surface("ceramic", s)              # ParamEstimate: mean ± std, source, note
friction_with_surface("ceramic", s, state="static")
```

## Why

Friction belongs to a pair of surfaces. The material table (`physest/materials/`) can answer "ceramic against oak", but until now nothing looked at what was under the object, so every lookup was made with the counter-surface unknown. Scored against measured friction (RESULTS.md, "B16"), that is exactly the case where the table is no better than its blanket default; when it knows the counter-surface, or at least its kind, it beat the default (0.107 against 0.159 mean absolute error, 13 cases). So recognising the surface is the cheapest way to make friction estimates better.

## The files

| File | What it is |
|---|---|
| `types.py` | `SurfaceEstimate` & `SurfaceCandidate`: the record passed from the first function to the second |
| `identify.py` | `identify_surface`: builds the request, calls the API through `physest.search.llm`, checks the reply |
| `friction.py` | `friction_with_surface`: mixes friction-table lookups by the surface confidences |

Nothing in `physest/materials/`, `physest/search/` or `estimates/` is changed; only their public functions are called.

## `identify_surface`

One request to a Claude vision model (default `claude-haiku-5-5`, the cheapest model the project already uses), sent through `physest.search.llm.call_claude`, so it is cached on disk & every real request is written to the cost ledger. A call costs about $0.0004.

Three ways to say which surface is meant:

- nothing: "whatever the main object is resting or sliding on";
- `object_hint="the blue mug"`: for photos with several objects;
- `mark=(x, y)`: fractions of the first photo's width & height. A red circle is drawn there & the model is asked about the surface under it. Use this when the caller already knows where the contact is (a scan does).

**The answer is tied to the table's vocabulary twice over.** The request carries a JSON schema whose `material` field is an `enum` of the table's entry names (`vocabulary()`), so the API itself refuses any other word. `parse_surface` then checks the reply again in code, because a cached or hand-written reply never went through that check:

1. A material name is looked up in the table (aliases count) & stored under the table's own name. A name the table lacks is dropped; its confidence goes to nothing else.
2. Every confidence is clamped into 0 to 1.
3. A surface class is at least as likely as its named materials together.
4. If the classes plus the model's own "unknown" add up to more than 1, all are scaled down together.
5. `unknown` = 1 − the sum of the class confidences.
6. `surface_visible: false` means all of it is unknown.
7. The top 5 materials are kept; the confidence of any cut stays with their class.

So afterwards: each candidate ≤ its class, & classes + unknown = 1.

**"Unknown" is an answer, not an error.** A photo cropped tight around the object shows no surface. `SurfaceError` is kept for replies that cannot be read (cut off, refused, wrong shape).

A class can carry more confidence than its materials: "clearly some hard, smooth top, maybe wood". That matters because the friction table mostly needs the kind of surface, not the exact entry.

## `friction_with_surface`: the rule

Written down on 2026-12-20 before anything was scored, & not to be tuned on the measured friction values afterwards. The full text is the docstring of `friction.py`; in short:

- **R1 Fallback.** If `known` (1 − unknown) is below 0.5, return exactly the table's surface-unknown answer.
- **R2 Mixture.** Otherwise mix table lookups with weights that add up to 1: each named candidate with its confidence (`friction_lookup(object, against=candidate)`); each class's leftover confidence shared equally between every table entry of that class; the unknown share as `friction_lookup(object, against=None)`.
- **R3 Mean & std.** mean = Σ wᵢ·meanᵢ; variance = Σ wᵢ·(stdᵢ² + meanᵢ²) − mean². The std therefore covers each lookup's own std & the disagreement between the candidate surfaces.
- **R4 Object not in the table.** Each candidate surface is looked up on its own instead (a known surface under an unknown object is still information about the pair); the unknown share is the table's wide default. **The search pipeline does not use this rule unless asked** (`surface_alone=True`, since C17): it falls back to the wide default instead. On the 18 pairs it applies to, the evidence is mixed: a smaller mean error (0.173 against 0.196), nearly all of it from the 6 felt-pad points, but closer 8 times & farther 7, with a larger bias (+0.105 against +0.089).
- **Wet surfaces** (B37). If the surface's description says it is wet, or the caller passes `condition="wet"`, the same lookups are made for wet friction.
- **R5** No constant was fitted to a measurement. 0.5 is a round number chosen in advance.

`surface_friction(...)` returns the same estimate together with every lookup that went into it.

## How it is checked (registered before the run)

Written before any test image was sent to the model. The scripts live in `eval/surface/` (second pull request); results go to RESULTS.md, "B24".

**Recognition.** Three sets of photos whose surface material is known from the dataset, not from us:

| Set | What the model is asked | Images | Truth |
|---|---|---|---|
| IDPP real friction clips | default question, no hint, no mark | the last frame of one clip per (object, surface, camera): the lowest take number | the surface's entry in `eval/answer_keys/friction_mapping.csv` (table-cloth has none & is not scored) |
| NeRF2Physics friction points | `mark` at the labelled pixel | the 6 labelled frames | the same mapping file (its "table" has a class but no material) |
| MINC-2500 test split | `mark` at the centre of the patch | the first 15 test rows of each of 13 classes that can be a support surface (brick, carpet, ceramic, fabric, glass, leather, metal, paper, plastic, polished stone, stone, tile, wood) | the dataset's human label, mapped to the table in `eval/surface/minc_mapping.csv` |

Scored at three levels: exact table entry, the entry's category in `materials.csv` (wood, metal, fabric, ...), & surface class; top-1 & top-3 each. No answer counts as wrong. The baseline always answers the most common truth of that set (& the three most common for top-3), which is generous to the baseline because it is read off the test set. A confusion table by category is printed for each set.

**Friction.** On the 28 IDPP pairs & 6 NeRF2Physics points (SMDRA has no colour photos), three answers each, all kinetic:

1. surface unknown: `friction_lookup(object)`, or the table's default when the object's material is not in the table. This is what the pipeline does today.
2. surface recognised: `friction_with_surface(object, identify_surface(photo))`. An IDPP pair with no released clip borrows the photo of the same surface under another object.
3. surface given: the same function with the true surface at confidence 1 (the ceiling). Where the truth has no table entry this equals 1.

Mean absolute error & the share of measured values inside 1 & 2 std for each. These measured values were already used twice to judge the table (B9, B16), so this is a test of the recognition step (2 against 3), not a fresh test of the table.

The prompt, the rules above & the constants are frozen from this commit. The run is made once.

## What the check found

Full tables in RESULTS.md, "B24". In short (one run, 2026-12-20, 236 photos, about $0.12):

- The kind of surface was right on all 35 answer-key photos that have a truth & on 89% of 195 MINC-2500 patches (always answering "hard" scores 62%). The exact table entry was right 67% of the time on MINC (top three: 85%).
- Friction on 34 measured pairs, mean absolute error: 0.166 surface unknown, 0.144 recognised, 0.151 true surface given. Recognised is as good as given; given is only a little better than unknown, & pair by pair it is close to a wash (recognised closer 14 times, farther 11).
- The fallback rule (R1) never fired on real photos: the model never put most of its confidence on "unknown" for an answer-key photo.

## Limits known before scoring

- The model sees a photo, not the surface: real wood, wood-pattern laminate & veneered board look alike, & the prompt tells it to split its confidence between them.
- The table's vocabulary has gaps (no generic "metal" or "plastic", no vinyl flooring, no felt, no sand or grass). The model must pick the closest entry or say unknown.
- "Leftover class confidence shared equally between members" treats cast iron & laminate as equally likely hard surfaces. It only changes the answer when the object has an exact-pair row against some member.
- Mixing Gaussians & reporting one mean ± std hides a two-peaked answer (0.2 on glass or 0.6 on a towel); the shared estimate format has no way to say that.
- Dust & finish are not judged. Wetness is not asked about either: only a surface the model itself calls wet in `what_it_is` ("wet tiled floor") is looked up as wet. Asking outright means changing the prompt & paying to check it.
