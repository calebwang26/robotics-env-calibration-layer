"""Three small sets of really weighed objects that nothing in this repo had used before B36.

Why: B33 to B35 were checked only on the objects that suggested them. These objects are new to the project, so the
old & the new weight guess can be compared on them fairly (docs/b36_rules.md, physest/estimator/b36.py).

  arc     40 shop products of the Amazon Robotics Challenge 2017. Mass: weighed by the JSK lab, University of Tokyo
          ("Measured on 2017/06/24"). Photo: JSK's top.jpg. Size: Amazon's item file. BSD-3-Clause repository.
  asos    50 supermarket products (Australian Supermarket Object Set, arXiv 2509.09720, Table 2: mass & size).
          The paper does not say how mass was obtained; cans weigh more than their printed contents, so it is not
          copied from the label. Picture: a render of the photographed 3D model, from the project page.
          Dataset licence CC BY 4.0.
  met     tableware & small household things of the Metropolitan Museum of Art, weighed by the museum (its
          catalogue gives the weight next to the size). Photo & data CC0 (public-domain objects only).

Everything is fetched to data/b36 (git-ignored) & nothing downloaded is committed.

    uv run python -m physest.datasets.weighed_fresh --fetch-tables    the labels (streams the Met's 341 MB CSV)
    uv run python -m physest.datasets.weighed_fresh --fetch-photos    the photos
    uv run python -m physest.datasets.weighed_fresh                   what is on disk
"""
import argparse
import csv
import html
import io
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request

DEFAULT_DIR = os.path.join("data", "b36")
SETS = ("arc", "asos", "met")
HEADERS = {"User-Agent": "python-urllib"}
JSK = "https://raw.githubusercontent.com/start-jsk/jsk_apc/master/jsk_arc2017_common/"
ASOS_PAGE = "https://lachlanchumbley.github.io/ColesObjectSet/images/models/"
MET_CSV = "https://github.com/metmuseum/openaccess/raw/master/MetObjects.csv"
MET_API = "https://collectionapi.metmuseum.org/public/collection/v1/objects/"

ASOS_PAPER = "https://arxiv.org/html/2509.09720v1"       # read at fetch time: the paper's licence is not an open one
# The paper's names that differ from the picture names on the project page.
ASOS_NAMES = {"Aluminium foil": "Aluminum Foil", "Tuna": "Tuna Can", "Glowsticks": "Glow Sticks",
              "Disinfectant bleach": "Disinfectant Bleach Cleaner"}

# What a Met object must be called: things that hold, serve or light, plus small tools of the house.
MET_NAMES = frozenset("""bowl|vase|tankard|cream pot|plate|teapot|ewer|porringer|beaker|dish|sugar bowl|bottle|
candlestick|bell|cup|cann|caster|spoon|salt|jar|salver|box|jug|ladle|mug|comb|handbell|coffeepot|coffee pot|goblet|
waste bowl|sauceboat|candelabrum|pitcher|tumbler|flask|tray|lamp|moon flask|flagon|strainer|tea caddy|pilgrim bottle|
teakettle|nutmeg grater|tongs|basin|casket|mortar|hand bell|cow bell|cattle bell|tureen|oil lamp|snuffbox|mirror|
wine cooler|toast rack|punch bowl|chafing dish|urn|padlock|bowl with lid|perfume sprinkler|vase with cover|
cup with cover|box with cover|basket|two-handled bowl|chocolate pot|milk pot|inkstand|pap boat|fruit dish|platter|
jug with cover|mug with cover|pilgrim flask|saucer|pen box|inkwell|inkwell with cover|charger|butter dish|
cigarette case|compote|fork|serving fork|hot water pot|paper knife|match case|mustard pot|patch box|saucepan|pan|
sugar box|table spoon|tea urn|bread basket|bowl with cover|covered bowl|deed box|monteith|tumbler cup|
sideboard dish|kohl flask|incense burner|chalice|aquamanile|knife|candlesnuffer|whistle|scissors|
water pipe base|spoon holder|kettle|hammer|key|lock""".replace("\n", "").split("|"))
TROY_OZ, DWT, OZ, LB = 31.1035, 1.55517, 28.3495, 453.592


# ---- reading a Met size & weight -----------------------------------------------------------
_NUM = r"(\d+(?:\.\d+)?)"
_GRAMS = re.compile(r"(\d[\d,]*(?:\.\d+)?)" + r"\s*(kg|g)\b", re.I)
_TRIPLE = re.compile(rf"(?<![x×\d.])(?<![x×] ){_NUM}\s*[x×]\s*{_NUM}\s*[x×]\s*{_NUM}\s*(cm|mm)\b", re.I)
_LABEL = re.compile(rf"(?<![A-Za-z])(H|W|D|L|Diam|Height|Width|Depth|Length|Diameter)\b\.?:?[^();,]*?\(\s*{_NUM}\s*(cm|mm)\s*\)", re.I)
_PARTS = re.compile(r"\b(each|pair|set of|fragments?|without|with (?:cover|lid|stand|base|sheath)|cover|lid|stand|"
                    r"pieces?|[a-f]\)|\.\d+[a-z]\b|irregular|approx|estimated|framed|mounted)", re.I)
_PART_LINE = re.compile(r"\b(base|foot|lip|rim|mouth|neck|handle|body|spout|blade|tines|finial)\b", re.I)
_FRACTION = r"(\d+(?:\.\d+)?)(?:\s+(\d+)/(\d+))?"


def _number(m, i):
    whole = float(m.group(i))
    return whole + (float(m.group(i + 1)) / float(m.group(i + 2)) if m.group(i + 1) else 0.0)


def imperial_grams(text):
    """Every reading, in g, of the pounds, ounces & pennyweights in text (an ounce may be troy or not)."""
    lb = re.search(_FRACTION + r"\s*lbs?\b", text)
    oz = re.search(_FRACTION + r"\s*oz\b", text)
    dwt = re.search(_FRACTION + r"\s*dwt\b", text)
    if not (lb or oz or dwt):
        return []
    pounds = _number(lb, 1) * LB if lb else 0.0
    ounces, penny = (_number(oz, 1) if oz else 0.0), (_number(dwt, 1) * DWT if dwt else 0.0)
    return [pounds + ounces * o + penny for o in ((TROY_OZ,) if dwt else (TROY_OZ, OZ))]


def parse_met(text):
    """(dims in m, mass in kg) from the catalogue's text, or None unless it is unambiguous:
    one weight in the whole text, one full size (three sides, or a height & one diameter), no wording about parts,
    & the metric weight agrees with the pounds & ounces printed next to it (5%, or 2 g)."""
    if _PARTS.search(text):
        return None
    weights = _GRAMS.findall(text)
    if len(weights) != 1:
        return None
    grams = float(weights[0][0].replace(",", "")) * (1000 if weights[0][1].lower() == "kg" else 1)
    printed = imperial_grams(text)
    if grams <= 0 or not any(abs(p - grams) <= max(0.05 * grams, 2.0) for p in printed):
        return None
    text = "\n".join(s for s in re.split(r"[\r\n;]+", text) if not _PART_LINE.search(s))    # "Base: Diam. ..." is no size
    triples = _TRIPLE.findall(text)
    if len(triples) == 1:
        a, b, c, unit = triples[0]
        dims = [float(a), float(b), float(c)]
    elif triples:
        return None
    else:
        found = {}
        for label, value, unit in _LABEL.findall(text):
            key = {"height": "h", "width": "w", "depth": "d", "length": "l", "diam": "diam",
                   "diameter": "diam"}.get(label.lower(), label.lower())
            if key in found:
                return None                    # two heights: which one is the whole object?
            found[key] = float(value) * (0.1 if unit.lower() == "mm" else 1.0)
        unit = "cm"
        sides = [found[k] for k in ("h", "w", "d", "l") if k in found]
        if len(sides) == 3 and "diam" not in found:
            dims = sides
        elif set(found) == {"h", "diam"}:
            dims = [found["h"], found["diam"], found["diam"]]
        else:
            return None
    scale = 0.001 if unit.lower() == "mm" else 0.01
    return [d * scale for d in dims], grams / 1000


def clean_name(name):
    return re.sub(r"<.*?>", "", name).strip().lower()


def met_candidate(row):
    """A CSV row -> a label dict, or None. Public domain, an allowed name, an unambiguous size & weight, sides
    1 mm to 1.5 m, 5 g to 20 kg, & a mean density no solid object exceeds (silver-gold vessels are far below)."""
    name = clean_name(row["Object Name"])
    if row["Is Public Domain"] != "True" or name not in MET_NAMES:
        return None
    parsed = parse_met(row["Dimensions"])
    if parsed is None:
        return None
    dims, kg = parsed
    if not (0.005 <= kg <= 20 and all(0.001 <= d <= 1.5 for d in dims) and 5 < kg / math.prod(dims) < 12000):
        return None
    return dict(set="met", id=row["Object ID"], name=name, material=row["Medium"], mass=kg, dims=dims)


# ---- fetching -----------------------------------------------------------------------------
def _get(url, tries=3):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(1 + attempt)


def _save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


def jsk_weights(text):
    """{name: kg} from JSK's object_weights.yaml ("name: grams" lines)."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*([a-z0-9_]+):\s*([\d.]+)\s*(?:#.*)?$", line)
        if m and float(m[2]) > 0:
            out[m[1]] = float(m[2]) / 1000
    return out


def asos_rows(page):
    """[(picture name, kg, dims in m)] from Table 2 of the paper's web page. Each row holds two objects side by side,
    & a size of two numbers is height & diameter."""
    start = page.index('id="S5.T2"')
    out = []
    for row in re.findall(r"<tr.*?</tr>", page[start:page.index("</table>", start)], re.S):
        cells = [html.unescape(re.sub(r"<annotation.*?</annotation>|<[^>]+>", "", c, flags=re.S)).strip()
                 for c in re.findall(r"<t[hd].*?</t[hd]>", row, re.S)]
        for name, grams, size in zip(cells, cells[1:], cells[2:]):
            if re.fullmatch(r"\d+", grams) and re.fullmatch(r"\d+(×\d+){1,2}", size):
                mm = [float(x) for x in size.split("×")]
                picture = ASOS_NAMES.get(name) or " ".join(w[0].upper() + w[1:] for w in name.split())
                out.append((picture, float(grams) / 1000, [x / 1000 for x in (mm if len(mm) == 3 else mm + mm[1:])]))
    return out


def fetch_tables(root=DEFAULT_DIR):
    """Labels of all three sets -> <root>/labels.json."""
    weights = jsk_weights(_get(JSK + "config/object_weights.yaml").decode())
    out = []
    for name, kg in sorted(weights.items()):
        try:
            info = json.loads(_get(JSK + f"data/objects/{name}/info.json", tries=1), strict=False)
        except (OSError, ValueError):
            continue                           # weighed, but no size or photo in the repository
        out.append(dict(set="arc", id=name, name=name.replace("_", " "), material="", mass=kg,
                        dims=info["dimensions"], amazon_kg=info["weight"]))
    for name, kg, dims in asos_rows(_get(ASOS_PAPER).decode()):
        out.append(dict(set="asos", id=name.lower().replace(" ", "_"), name=name, material="", mass=kg, dims=dims))
    csv.field_size_limit(10 ** 9)
    with urllib.request.urlopen(urllib.request.Request(MET_CSV, headers=HEADERS), timeout=600) as r:
        rows = csv.DictReader(io.TextIOWrapper(r, encoding="utf-8-sig", errors="replace"))
        out += [c for c in map(met_candidate, rows) if c]
    _save(os.path.join(root, "labels.json"), json.dumps(out, indent=0, ensure_ascii=False).encode())
    return out


def photo_path(item, root=DEFAULT_DIR):
    return os.path.join(root, item["set"], item["id"] + (".png" if item["set"] == "asos" else ".jpg"))


def fetch_photo(item, root=DEFAULT_DIR):
    """The object's photo on disk -> True, or False if its source has none."""
    path = photo_path(item, root)
    if os.path.exists(path):
        return True
    if item["set"] == "arc":
        url = JSK + f"data/objects/{item['id']}/top.jpg"
    elif item["set"] == "asos":
        url = ASOS_PAGE + urllib.parse.quote(item["name"] + ".png")
    else:
        info = json.loads(_get(MET_API + item["id"]))
        url = info.get("primaryImageSmall") if info.get("isPublicDomain") else ""
    if not url:
        return False
    _save(path, _get(urllib.parse.quote(url, safe=":/%")))
    return True


def load(root=DEFAULT_DIR):
    """Every labelled object whose photo is on disk: dicts with set, id, name, material, mass (kg), dims (m), photo."""
    with open(os.path.join(root, "labels.json"), encoding="utf-8") as f:
        items = json.load(f)
    return [dict(i, photo=photo_path(i, root)) for i in items if os.path.exists(photo_path(i, root))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch-tables", action="store_true")
    ap.add_argument("--fetch-photos", action="store_true")
    a = ap.parse_args()
    if a.fetch_tables:
        labels = fetch_tables()
        print({s: sum(i["set"] == s for i in labels) for s in SETS}, "labelled")
    if a.fetch_photos:
        with open(os.path.join(DEFAULT_DIR, "labels.json"), encoding="utf-8") as f:
            labels = json.load(f)
        states = []
        for item in labels:                    # one at a time: the Met's server answers 403 for a while when hurried
            waiting = item["set"] == "met" and not os.path.exists(photo_path(item))
            try:
                states.append("ok" if fetch_photo(item) else "no photo")
            except (OSError, ValueError) as e:
                states.append(f"failed: {type(e).__name__}")
                if "403" in str(e):
                    time.sleep(90)
            if waiting:
                time.sleep(1)
        print({s: states.count(s) for s in sorted(set(states))})
    items = load()
    for s in SETS:
        m = sorted(i["mass"] for i in items if i["set"] == s)
        if m:
            print(f"{s}: {len(m)} objects with a photo, {m[0]:.3f} to {m[-1]:.2f} kg, median {m[len(m) // 2]:.3f} kg")


if __name__ == "__main__":
    main()
