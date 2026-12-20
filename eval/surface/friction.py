"""Does recognising the surface help friction? Three answers per measured pair.

For every measured friction value that comes with a photo (IDPP's 28
object-on-surface pairs & NeRF2Physics' 6 points), the SAME function,
`physest.surface.surface_friction`, is asked three times:

  unknown     with a SurfaceEstimate that says "cannot tell": the table's
              surface-unknown answer for the object's material, or its wide
              default when the object's material is not a table entry. This
              is what the pipeline does today.
  recognised  with what `identify_surface` said about the photo.
  given       with the true surface at confidence 1: the ceiling for any
              recognition step. Where the true surface has no table entry
              (IDPP's table-cloth, NeRF2Physics' table) this is "unknown".

Read this as a test of the recognition step (recognised against given), NOT
as a fresh test of the friction table: these measured values were already
used twice to judge the table (RESULTS.md, B9 part 1 & B16).

"unknown" here is stricter than the B16 scoreboard's "counter-surface
unknown" group. There, a case whose object was unmapped was answered by
looking up the true SURFACE's material; that uses the surface's identity, so
here it belongs to "given", & "unknown" gets the default.

SMDRA is left out: it has no colour photos to recognise anything in.
"""

import os
from dataclasses import dataclass

from eval.answer_keys import scoring
from eval.answer_keys.mapping import load_mapping, resolve
from eval.surface import fetch
from eval.surface import recognition as rec
from physest import materials
from physest.datasets import idpp, nerf2physics
from physest.surface import (UNKNOWN_SURFACE, SurfaceCandidate, SurfaceEstimate,
                             surface_friction)

STATE = "kinetic"   # both datasets measured kinetic friction (eval/answer_keys/friction.py)
WAYS = ("unknown", "recognised", "given")


@dataclass(frozen=True)
class Pair:
    """One measured friction value & the photo its surface is recognised from."""

    dataset: str
    object: str               # the dataset's word for the sliding thing
    surface: str              # the dataset's word for what it slides on
    truth: float              # measured friction
    object_material: str | None    # table entry, or None (friction_mapping.csv)
    surface_material: str | None
    photo_id: str | None      # id of the recognition Item to use; None = no photo
    borrowed: bool = False    # True = the photo shows this surface under another object

    @property
    def label(self):
        return f"{self.object} on {self.surface}"


def given_surface(material, table=None):
    """The true surface as a SurfaceEstimate with all confidence on it."""
    if material is None:
        return UNKNOWN_SURFACE
    table = table or materials.default_table()
    cls = table.class_of(material)
    return SurfaceEstimate(candidates=(SurfaceCandidate(material, cls, 1.0),),
                           classes=((cls, 1.0),), unknown=0.0, what_it_is="given as truth")


def photo_for(obj, surface, clips):
    """(clip id, borrowed?) for an IDPP pair, from the fetched clip ids.

    The pair's own clip if it has one (first by camera, then take); otherwise
    a clip of the same surface under another object (first by name).
    """
    parsed = sorted((idpp.parse_clip_id(c), c) for c in clips)
    own = [c for (o, s, _cam, _take), c in parsed if (o, s) == (obj, surface)]
    if own:
        return own[0], False
    other = [c for (_o, s, _cam, _take), c in parsed if s == surface]
    return (other[0], True) if other else (None, False)


def load_pairs(data_root="data", mapping=None):
    """Every measured pair, with its mapped materials & its photo."""
    mapping = mapping or load_mapping()

    def mat(dataset, role, name):
        return resolve(mapping, dataset, role, name).material

    clips = [f[:-4] for f in sorted(os.listdir(fetch.IDPP_FRAMES)) if f.endswith(".jpg")]
    out = []
    measured = idpp.pairs(idpp.load(os.path.join(data_root, "idpp_friction")))
    for (obj, surface), mu in sorted(measured.items()):
        photo, borrowed = photo_for(obj, surface, clips)
        out.append(Pair("idpp", obj, surface, mu, mat("idpp", "object", obj),
                        mat("idpp", "surface", surface), photo, borrowed))
    for r in nerf2physics.load_friction(os.path.join(data_root, "nerf2physics_friction")):
        out.append(Pair("nerf2physics", "felt pad", r.label, r.values["friction"],
                        mat("nerf2physics", "object", "felt pad"),
                        mat("nerf2physics", "surface", r.label), r.object_id))
    return out


def score_pair(pair, recognised, table=None):
    """{way: (scoring.Case, SurfaceFriction)} for one pair.

    recognised  the SurfaceEstimate for the pair's photo (None = no photo or
                no usable reply, which is treated as "cannot tell").
    """
    surfaces = {"unknown": UNKNOWN_SURFACE,
                "recognised": recognised if recognised is not None else UNKNOWN_SURFACE,
                "given": given_surface(pair.surface_material, table)}
    out = {}
    for way, s in surfaces.items():
        r = surface_friction(pair.object_material, s, state=STATE, table=table)
        out[way] = (scoring.Case(pair.label, pair.truth, r.estimate.mean, r.estimate.std,
                                 {"dataset": pair.dataset}), r)
    return out


# ---- markdown ----------------------------------------------------------------------
def _row(name, cases):
    s = scoring.summarise(cases)
    if not s["n"]:
        return f"| {name} | 0 | - | - | - | - |"
    return (f"| {name} | {s['n']} | {s['mae']:.3f} | {s['bias']:+.3f} | "
            f"{s['n_within_1']}/{s['n']} ({s['within_1']:.0%}) | "
            f"{s['n_within_2']}/{s['n']} ({s['within_2']:.0%}) |")


def summary_table(scored, keep=lambda pair: True):
    """Mean abs error & coverage for the three ways, over the pairs `keep` accepts."""
    lines = ["| way of answering | n | mean abs error | bias | inside 1 std | inside 2 std |",
             "|---|---|---|---|---|---|"]
    for way in WAYS:
        lines.append(_row(way, [s[way][0] for pair, s in scored if keep(pair)]))
    return "\n".join(lines)


def closer_table(scored, keep=lambda pair: True):
    """Pair by pair: how often is one way's best guess closer to the measured
    value than another's? (Added after the scored run, as a plainer view of
    the same answers; it changes no number above it.)"""
    lines = ["| comparison | closer | farther | same (within 0.005) |", "|---|---|---|---|"]
    for a, b in (("recognised", "unknown"), ("given", "unknown"), ("recognised", "given")):
        closer = farther = same = 0
        for pair, s in scored:
            if not keep(pair):
                continue
            d = s[a][0].abs_error - s[b][0].abs_error
            if abs(d) < 0.005:
                same += 1
            elif d < 0:
                closer += 1
            else:
                farther += 1
        lines.append(f"| {a} vs {b} | {closer} | {farther} | {same} |")
    return "\n".join(lines)


def case_table(scored, estimates):
    """Every pair: measured value, the three answers, & what was recognised."""
    lines = ["| dataset | object on surface | object → table | true surface → table | measured | "
             "unknown | recognised | given | recognised as (top 3) | fell back |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for pair, s in scored:
        est = estimates.get((pair.dataset, pair.photo_id))
        top = ", ".join(f"{c.material} {c.confidence:.2f}" for c in est.candidates[:3]) \
            if est is not None and est.candidates else "nothing named"
        if pair.photo_id is None:
            top = "no photo"
        elif pair.borrowed:
            top += " (photo of another object on it)"
        fmt = lambda way: f"{s[way][0].mean:.3f} ± {s[way][0].std:.3f}"
        lines.append(
            f"| {pair.dataset} | {pair.label} | {pair.object_material or '-'} | "
            f"{pair.surface_material or '-'} | {pair.truth:.3f} | {fmt('unknown')} | "
            f"{fmt('recognised')} | {fmt('given')} | {top} | "
            f"{'yes' if s['recognised'][1].fell_back else ''} |")
    return "\n".join(lines)
