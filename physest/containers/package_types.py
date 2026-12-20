"""Name the KIND of package from a description of its parts.

The packaging allowance (allowance.py) is looked up by kind of package: a
glass jar weighs far more for what it holds than a plastic bag does. This
file turns a description into one of a short, fixed list of kinds:

    glass_jar  glass_bottle  plastic_bottle  food_can  drink_can
    beverage_carton  plastic_pot  tray_pack  carton_box  flexible_plastic
    paper_bag  other

("plastic_pot" covers every rigid plastic tub, pot, cup, jar or box;
"food_can" every metal can or tin that is not a drink can; "other" is what
none of the lists recognise.)

It accepts either Open Food Facts' packaging tags (shape "en:jar", material
"en:clear-glass") or plain words from a product page ("clear glass jar with
a metal lug cap"): both are reduced to lowercase words & matched against the
same keyword lists.

A package usually has several parts (jar + lid + label; box + inner bag). The
kind is decided by the MAIN part, chosen by a fixed order of shapes: the
rigid vessel first (jar, bottle, can, carton brick, pot), then tray, then
box, then anything flexible. Closures & labels never decide. The order uses
no weights, because when the allowance is needed the weights are exactly what
is not known.

The lists were written from the shape & material tags seen in the FIT half
of the Open Food Facts slice & are frozen: the held-out half is classified
with them as they are.
"""

import re

PACKAGE_TYPES = ("glass_jar", "glass_bottle", "plastic_bottle", "food_can", "drink_can",
                 "beverage_carton", "plastic_pot", "tray_pack", "carton_box",
                 "flexible_plastic", "paper_bag", "other")

# Shapes in order of priority. Each entry: (shape group, words that name it).
# Multi-word names are matched as phrases. A few non-English tags that are
# common in the data are included.
_SHAPES = (
    ("jar", ("jar", "glas")),
    ("bottle", ("bottle", "flask", "vial", "jug")),
    ("can", ("can", "tin")),
    ("brick", ("brick", "tetra pak", "treta pak", "tetra brik", "gable top", "beverage carton")),
    ("pot", ("pot", "tumbler", "tub", "cup", "bowl")),
    ("tube", ("tube",)),
    ("tray", ("tray", "punnet", "blister")),
    ("box", ("box", "carton", "egg carton", "rasia", "case")),
    ("flexible", ("bag", "packet", "pouch", "sachet", "envelope", "wrapper", "wrap", "film",
                  "sheet", "sleeve", "net", "pussi", "sache", "stick", "pillow")),
)
# Parts that close, seal or decorate the package: skipped when choosing the
# main part even though some contain a shape word ("bottle cap").
_CLOSURES = ("cap", "lid", "seal", "label", "cork", "capsule", "closure", "fastener", "tie",
             "backing", "kansi", "schraubverschluss", "spoon", "straw")

_MATERIALS = (
    # Laminates first: "plastic aluminium" is a pouch film, not a metal.
    ("composite", ("tetra", "composite", "laminate", "plastic aluminium", "paper and plastic",
                   "paper and cardboard plastic aluminium", "c pap")),
    ("glass", ("glass", "glas")),
    ("metal", ("metal", "steel", "steelplate", "aluminium", "aluminum", "tinplate", "tin",
               "foil")),
    ("paper", ("paper", "cardboard", "paperboard", "pb", "kartonki", "carton")),
    ("plastic", ("plastic", "polypropylene", "polyethylene", "polystyrene", "pp", "pet", "hdpe",
                 "ldpe", "pe", "ps", "pvc", "opp", "rpet", "plastico", "kalvo",
                 "klarsichtfolie")),
)


def _words(text):
    """'en:pp-5-polypropylene' -> 'pp 5 polypropylene' (language prefix dropped)."""
    text = re.sub(r"^[a-z]{2}:", "", (text or "").lower())
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _has(text, names):
    return any(re.search(rf"\b{re.escape(n)}\b", text) for n in names)


def _group(text, table):
    for group, names in table:
        if _has(text, names):
            return group
    return ""


def classify_part(shape, material=""):
    """(shape group, material group, is_closure) for one part.

    Either argument may be free text; a material named inside the shape text
    ("clear glass jar") is found too.
    """
    shape_text, material_text = _words(shape), _words(material)
    both = (shape_text + " " + material_text).strip()
    closure = _has(shape_text, _CLOSURES)
    return _group(shape_text, _SHAPES), _group(both, _MATERIALS), closure


def package_type(parts, net_unit=""):
    """The kind of package, one of PACKAGE_TYPES.

    parts     list of (shape, material) text pairs, one per packaging part
    net_unit  "ml" if the contents are sold by volume (a drink), else "g" or
              "". Only used to tell a drink can from a food can when the
              shape just says "can".
    """
    best = None
    for shape, material in parts:
        group, mat, closure = classify_part(shape, material)
        if closure or not group:
            continue
        rank = [g for g, _ in _SHAPES].index(group)
        if best is None or rank < best[0]:
            best = (rank, group, mat, _words(shape))
    if best is None:
        return "other"
    _, group, mat, shape_text = best
    if group == "jar":
        # "de:Glas" is a jar named by its material.
        if mat == "plastic":
            return "plastic_pot"   # a rigid plastic jar is a tub with a screw lid
        return "glass_jar" if mat in ("glass", "") else "other"
    if group == "bottle":
        return {"glass": "glass_bottle", "plastic": "plastic_bottle"}.get(mat, "other")
    if group == "can":
        if "drink" in shape_text or "beverage" in shape_text:
            return "drink_can"
        if "food" in shape_text:
            return "food_can"
        return "drink_can" if net_unit == "ml" else "food_can"
    if group == "brick":
        return "beverage_carton"
    if group == "pot":
        if mat == "glass":
            return "glass_jar"
        return "plastic_pot" if mat in ("plastic", "") else "other"
    if group == "tray":
        return "tray_pack"
    if group == "box":
        if mat == "plastic":
            return "plastic_pot"   # a rigid plastic box: a tub
        if mat == "metal":
            return "food_can"      # a tin
        return "carton_box"
    if group == "flexible":
        return "paper_bag" if mat == "paper" else "flexible_plastic"
    return "other"


def package_type_from_text(text, net_unit=""):
    """The kind of package from one free-text description, e.g. "Clear glass
    jar, metal lug cap" or "paperboard box with a plastic pillow pouch".

    The text is cut at commas, semicolons, "with" & "and" into parts, & each
    part is read as both shape & material.
    """
    pieces = [p for p in re.split(r",|;|\bwith\b|\band\b|&|\+", text or "") if p.strip()]
    return package_type([(p, "") for p in pieces], net_unit)
