"""Photo(s) -> what the object is sitting on, as a SurfaceEstimate (item B24).

Why this exists: the friction table only beats its own blanket default when
it is told the counter-surface (RESULTS.md, "B16"). Nothing in the pipeline
looked at the table or floor under the object, so friction was always looked
up with the counter-surface unknown. This step looks.

How it works, in order:

  1. The photo(s) go to a Claude vision model through `physest.search.llm`
     (the project's one door to the API: on-disk cache + cost ledger).
  2. The request carries a JSON schema (structured output) whose material
     field is an `enum` of the material table's own entry names, so the
     model cannot answer with a material the table does not have.
  3. `parse_surface` checks the reply again in code anyway (a cached or
     hand-written reply never went through the API's schema check): names
     are looked up in the table & dropped if absent, confidences are clamped
     to 0..1 & rescaled so they never add up to more than 1, & whatever is
     left over is "unknown".

"Unknown" is a normal answer, not an error: a photo cropped tight around the
object shows no surface at all. Errors (SurfaceError) are kept for replies
that cannot be read: cut off, refused, or not the agreed shape.

Usage:
    from physest.surface import identify_surface
    s = identify_surface(["mug_on_desk.jpg"])
    s.top_materials()     # ('laminate', 'wood', 'mdf')
    s.top_classes()       # ('hard',)
    s.unknown             # 0.1
"""

import base64
import io
import json
import math

from physest import materials
from physest.search.cache import Cache
from physest.search.llm import call_claude, final_text
from physest.surface.types import SurfaceCandidate, SurfaceEstimate

# The cheapest vision model the project already uses (physest/search/describe.py)
# & has a price for in physest/search/ledger.py.
DEFAULT_MODEL = "claude-haiku-5-5"

# Room for the model's private reasoning plus a short JSON answer.
MAX_TOKENS = 4000

MAX_CANDIDATES = 5       # material guesses kept, best first
MAX_FIELD_CHARS = 300    # cap on the free-text fields
MAX_IMAGES = 4           # photos sent in one request

# Photos are shrunk so the longer side is at most this many pixels before
# sending. The API downsizes larger images itself, so nothing is lost, & it
# keeps every upload far below the API's size limit
# (https://platform.claude.com/docs/en/build-with-claude/vision).
MAX_SIDE_PX = 1568
JPEG_QUALITY = 90

STEP = "surface"   # the cache folder & ledger label for this step's calls

PROMPT = """\
You are looking at photo(s) of an everyday scene to work out what an object \
is RESTING ON, so that the sliding friction between the object & that \
surface can be looked up in a table.

{target}

Report the material of the TOP FACE of that surface: the layer the object \
actually touches. A wooden table under a cotton tablecloth is fabric. A steel \
cabinet with a coat of paint is painted metal. A chipboard desk with a \
plastic wood-pattern skin is laminate.

Answer with:
- surface_visible: false if no supporting surface can be seen at all (for \
example the object fills the frame, or is cut out on a blank background). \
Then leave the lists empty.
- what_it_is: a few words for the surface, e.g. "office desk top", "bathroom \
floor", "towel laid on a table". Empty if not visible.
- evidence: the visible cues you went by (grain, weave, pile, gloss, \
reflections, seams, edges, wear), in one or two sentences. Say what you could \
NOT tell apart.
- materials: up to {max_candidates} candidate materials, most likely first, each with \
a confidence from 0 to 1. You may ONLY use names from the list of allowed \
material names below; pick the closest entries & never invent one. Prefer a \
general entry ("wood", "fabric", "stone") over a specific one ("walnut", \
"velvet", "granite") unless the photo really shows which it is, & split your \
confidence across look-alikes (real wood, wood-pattern laminate & veneered \
board often cannot be told apart in a photo). If nothing on the list fits, \
leave this list empty.
- surface_classes: how the surface behaves under a sliding object, each with \
a confidence from 0 to 1:
    hard           rigid & fairly smooth: wood, metal, glass, stone, tile, rigid plastic, laminate
    fibrous        fibres or pile that bend & catch: cloth, towel, carpet, paper, cardboard, leather
    rubbery        soft & grippy: rubber or silicone mats
    foam           spongy, crushes under load: foam pads, sponge
    rough_mineral  hard but gritty: concrete, brick, unglazed masonry
  You can often tell the class when you cannot tell the material.
- unknown_confidence: from 0 to 1, how likely it is that none of your answers \
is right or that the surface simply cannot be judged from these photos.

The confidences of surface_classes plus unknown_confidence should add up to \
about 1, & the materials inside a class should not add up to more than that \
class. Be honest rather than decisive: a wrong confident answer is worse than \
"unknown".

Allowed material names: {vocabulary}
"""

TARGET_DEFAULT = ("The surface of interest is whatever the main object in the photo(s) is "
                  "resting or sliding on: a table top, floor, shelf, mat or cloth.")
TARGET_OBJECT = ("The surface of interest is whatever this object is resting or sliding on "
                 "(a table top, floor, shelf, mat or cloth): {object_hint}.")
TARGET_MARK = ("The surface of interest is marked in the FIRST photo: it is the surface at "
               "the centre of the thin red circle with a red dot in the middle. Name the "
               "material of that surface, as something another object could rest or slide on. "
               "Ignore the red marking itself; it was drawn on the photo afterwards.")


class SurfaceError(RuntimeError):
    """The model's reply could not be used as a surface estimate."""


# ---- the vocabulary --------------------------------------------------------------
def vocabulary(table=None):
    """The material names the model may answer with: the table's own entries.

    Sorted, so the prompt (& with it the cache key) is the same on every run.
    """
    table = table or materials.default_table()
    return tuple(sorted(table.materials))


def build_schema(table=None):
    """The JSON schema of the reply. The enums are what tie it to the table."""
    conf = {"type": "number", "description": "0 to 1"}
    return {
        "type": "object",
        "properties": {
            "surface_visible": {"type": "boolean"},
            "what_it_is": {"type": "string"},
            "evidence": {"type": "string"},
            "materials": {"type": "array", "items": {
                "type": "object",
                "properties": {"material": {"type": "string", "enum": list(vocabulary(table))},
                               "confidence": conf},
                "required": ["material", "confidence"], "additionalProperties": False}},
            "surface_classes": {"type": "array", "items": {
                "type": "object",
                "properties": {"surface_class": {"type": "string",
                                                 "enum": list(materials.SURFACE_CLASSES)},
                               "confidence": conf},
                "required": ["surface_class", "confidence"], "additionalProperties": False}},
            "unknown_confidence": conf,
        },
        "required": ["surface_visible", "what_it_is", "evidence", "materials",
                     "surface_classes", "unknown_confidence"],
        "additionalProperties": False,
    }


# ---- building the request --------------------------------------------------------
def _image_block(path, mark=None):
    """One photo as the content block the API expects.

    The photo is opened with Pillow, shrunk if large, optionally marked, &
    re-encoded as JPEG. Re-encoding the same file gives the same bytes, so the
    on-disk cache still recognises a repeat.

    mark  (x, y) as fractions of the width & height, 0..1 from the top-left:
          a red circle is drawn there to point the model at one surface.
    """
    from PIL import Image, ImageDraw  # imported here: only this function needs Pillow

    with Image.open(path) as im:
        im.load()
        if im.mode in ("RGBA", "LA", "P"):
            # Cut-out photos have a transparent background; put them on white.
            rgba = im.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.split()[3])
            im = flat
        else:
            im = im.convert("RGB")
    scale = MAX_SIDE_PX / max(im.size)
    if scale < 1:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))))
    if mark is not None:
        x, y = mark[0] * im.width, mark[1] * im.height
        r = max(12, round(0.04 * max(im.size)))   # circle radius
        w = max(2, r // 8)                        # line width
        draw = ImageDraw.Draw(im)
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(255, 0, 0), width=w)
        draw.ellipse((x - w, y - w, x + w, y + w), fill=(255, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return {"type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg",
                       "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")}}


def _check_mark(mark):
    if mark is None:
        return None
    try:
        x, y = (float(v) for v in mark)
    except (TypeError, ValueError):
        raise ValueError(f"mark must be (x, y) fractions of the image, got {mark!r}") from None
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError(f"mark must lie inside the image (0..1 each), got {mark!r}")
    return x, y


def build_request(image_paths, object_hint=None, mark=None, model=DEFAULT_MODEL, table=None):
    """The keyword arguments for messages.create: photos first, then the ask.

    object_hint  optional few words naming the object whose support is wanted
                 ("the blue mug"), for photos with several objects.
    mark         optional (x, y) fractions in the FIRST photo pointing at the
                 surface itself; used instead of "what the object rests on".
    """
    paths = [image_paths] if isinstance(image_paths, str) else list(image_paths)
    if not paths:
        raise ValueError("no image_paths: nothing to look at")
    if len(paths) > MAX_IMAGES:
        raise ValueError(f"{len(paths)} photos given; at most {MAX_IMAGES} are sent per request")
    mark = _check_mark(mark)
    if mark is not None:
        target = TARGET_MARK
    elif object_hint and str(object_hint).strip():
        hint = " ".join(str(object_hint).split())[:MAX_FIELD_CHARS]
        target = TARGET_OBJECT.format(object_hint=hint)
    else:
        target = TARGET_DEFAULT
    content = [_image_block(p, mark if i == 0 else None) for i, p in enumerate(paths)]
    content.append({"type": "text", "text": PROMPT.format(
        target=target, max_candidates=MAX_CANDIDATES, vocabulary=", ".join(vocabulary(table)))})
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"format": {"type": "json_schema", "schema": build_schema(table)}},
    }


# ---- checking the reply ----------------------------------------------------------
def _confidence(value, where):
    """A confidence as a float clamped into 0..1. Not a number -> SurfaceError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
        raise SurfaceError(f"{where}: confidence is not a number: {value!r}")
    return min(1.0, max(0.0, float(value)))


def _text(value, where):
    if not isinstance(value, str):
        raise SurfaceError(f"{where}: expected text, got {type(value).__name__}")
    return " ".join(value.split())[:MAX_FIELD_CHARS]


def _items(data, key, field):
    """[(name, confidence), ...] from one of the reply's two lists."""
    value = data[key]
    if not isinstance(value, list):
        raise SurfaceError(f"{key}: expected a list, got {type(value).__name__}")
    out = []
    for n, item in enumerate(value):
        if not isinstance(item, dict) or field not in item or "confidence" not in item:
            raise SurfaceError(f"{key}[{n}]: expected {{{field}, confidence}}, got {item!r}")
        if not isinstance(item[field], str):
            raise SurfaceError(f"{key}[{n}]: {field} is not text: {item[field]!r}")
        out.append((item[field], _confidence(item["confidence"], f"{key}[{n}]")))
    return out


def parse_surface(data, table=None, model="") -> SurfaceEstimate:
    """Validate the model's JSON (already a dict) into a SurfaceEstimate.

    The rules, in order:
      1. A material name is looked up in the table (aliases count) & stored
         under the table's own name. A name the table does not have is
         DROPPED: its confidence is not given to anything else, so it ends up
         in `unknown`. Repeats of one material are added together.
      2. Every confidence is clamped into 0..1.
      3. A class is at least as likely as its named materials together:
         class confidence = max(what the model said, sum of its materials).
      4. If the classes plus the model's own "unknown" add up to more than 1,
         everything is scaled down by the same factor.
      5. unknown = 1 - sum of the class confidences (so a reply that adds up
         to less than 1 leaves the rest unknown).
      6. surface_visible == false means all of it is unknown, whatever else
         the reply says.
      7. Only the top MAX_CANDIDATES materials are kept; the confidence of
         any that are cut stays with their class.
    """
    table = table or materials.default_table()
    if not isinstance(data, dict):
        raise SurfaceError(f"expected a JSON object, got {type(data).__name__}")
    required = build_schema(table)["required"]
    missing = [k for k in required if k not in data]
    if missing:
        raise SurfaceError(f"reply is missing fields: {missing}")
    if not isinstance(data["surface_visible"], bool):
        raise SurfaceError(f"surface_visible is not true/false: {data['surface_visible']!r}")
    what, evidence = _text(data["what_it_is"], "what_it_is"), _text(data["evidence"], "evidence")
    named = _items(data, "materials", "material")
    classed = _items(data, "surface_classes", "surface_class")
    stated_unknown = _confidence(data["unknown_confidence"], "unknown_confidence")
    if not data["surface_visible"]:
        return SurfaceEstimate(what_it_is=what, evidence=evidence, model=model)

    by_material = {}                      # rule 1
    for name, conf in named:
        entry = table.lookup(name)
        if entry is not None and conf > 0:
            by_material[entry.name] = by_material.get(entry.name, 0.0) + conf
    by_class = {}
    for name, conf in classed:
        if name in materials.SURFACE_CLASSES and conf > 0:
            by_class[name] = max(by_class.get(name, 0.0), conf)
    in_class = {}                         # rule 3
    for name, conf in by_material.items():
        cls = table.class_of(name)
        in_class[cls] = in_class.get(cls, 0.0) + conf
    for cls, conf in in_class.items():
        by_class[cls] = max(by_class.get(cls, 0.0), conf)

    total = sum(by_class.values()) + stated_unknown   # rule 4
    scale = 1.0 / total if total > 1 else 1.0
    by_material = {k: v * scale for k, v in by_material.items()}
    by_class = {k: v * scale for k, v in by_class.items()}
    unknown = min(1.0, max(0.0, 1.0 - sum(by_class.values())))   # rule 5

    # Sort by confidence, then by name so ties come out the same every time.
    ranked = sorted(by_material.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_CANDIDATES]
    return SurfaceEstimate(
        candidates=tuple(SurfaceCandidate(n, table.class_of(n), c) for n, c in ranked),
        classes=tuple(sorted(by_class.items(), key=lambda kv: (-kv[1], kv[0]))),
        unknown=unknown, what_it_is=what, evidence=evidence, model=model)


# ---- the public entry point ------------------------------------------------------
def identify_surface(image_paths, object_hint=None, mark=None, model=DEFAULT_MODEL,
                     cache=None, client=None, table=None) -> SurfaceEstimate:
    """Look at the photo(s) & say what the object is sitting on.

    image_paths  one path or a list of up to MAX_IMAGES photo files
    object_hint  optional words naming the object ("the blue mug")
    mark         optional (x, y) fractions in the first photo, pointing at the
                 surface itself (see build_request)
    cache        a physest.search.cache.Cache; the same photos, prompt & model
                 cost nothing the second time
    client       an API client; tests pass a fake so no key or network is needed

    Returns a SurfaceEstimate. A photo that shows no surface gives one whose
    `unknown` is 1; that is an answer, not an error. Raises SurfaceError when
    the reply was cut off, refused or malformed.
    """
    cache = cache if cache is not None else Cache()
    request = build_request(image_paths, object_hint, mark, model, table)
    record, _hit = call_claude(STEP, request, cache, client)
    response = record["response"]
    # Only a reply that ended normally is guaranteed to match the schema.
    if response.get("stop_reason") != "end_turn":
        raise SurfaceError(f"model stopped with '{response.get('stop_reason')}'; "
                           "no usable surface estimate")
    try:
        data = json.loads(final_text(response))
    except json.JSONDecodeError as e:
        raise SurfaceError(f"reply is not JSON: {e}") from e
    return parse_surface(data, table, model=model)
