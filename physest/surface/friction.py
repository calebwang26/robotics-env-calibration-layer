"""SurfaceEstimate + object material -> one friction estimate (item B24).

The friction table answers "material A against counter-surface B". The
surface step does not hand over one B: it hands over several guesses with
confidences. This file turns those into one "mean +- std".

THE RULE (written down on 2026-12-20, before anything was scored, & not to
be tuned on the measured friction values afterwards):

  R1 Fallback. If the surface estimate's `known` confidence (1 - unknown) is
     below MIN_KNOWN = 0.5, return exactly what the table says with the
     counter-surface unknown (today's default path). A coin-flip guess about
     the surface should not move the answer.

  R2 Mixture. Otherwise the answer is a weighted mix of table lookups, the
     weights adding up to 1:
       * each named candidate material, with its confidence:
             friction_lookup(object, against=candidate)
       * each surface class's LEFTOVER confidence (class confidence minus its
         named candidates), shared equally between every table entry of that
         class: we know the kind of surface but not which, so every member
         is asked & none is preferred
       * the `unknown` confidence:
             friction_lookup(object, against=None)

  R3 Mean & std of the mix (the law of total variance):
         mean = sum(w_i * mean_i)
         var  = sum(w_i * (std_i^2 + mean_i^2)) - mean^2
     so the std covers both each lookup's own std & the disagreement between
     the candidate surfaces. If two candidates give 0.2 & 0.6 the mix is wide
     even when each lookup alone is tight.

  R4 Object not in the table. When the object's material is not given or is
     not a table entry, there is nothing to look up "against" a surface. The
     question is then turned round: each candidate SURFACE is looked up on
     its own (counter-surface unknown), mixed the same way, & the `unknown`
     share uses the table's wide default. A known surface under an unknown
     object is still information about the pair.

  Wet surfaces (B37, 2026-12-21). When the estimate's own words say the
  surface is wet ("wet kitchen floor"), or the caller passes
  condition="wet", every lookup above asks for wet friction instead of dry:
  sourced wet rows where the table has them, else its dry default with a
  widened std & a note that says so.

  R5 Nothing else. No constant here was fitted to a measurement; MIN_KNOWN is
     a round number chosen in advance.

The friction table itself (`physest/materials/`) is not changed: only its
public `friction_lookup` & `default_friction` are called.
"""

import math
from dataclasses import dataclass

from estimates import ParamEstimate
from physest import materials
from physest.surface.types import SurfaceEstimate

# R1: below this much confidence that the surface is known, fall back.
MIN_KNOWN = 0.5

# A component lighter than this does not get its sources listed in the
# reference (it still counts in the mean & std).
MIN_REFERENCE_WEIGHT = 0.05


@dataclass(frozen=True)
class Component:
    """One table lookup inside the mix."""

    weight: float
    surface: str | None       # the counter-surface asked about; None = unknown
    why: str                  # "candidate", "class hard", "unknown"
    estimate: ParamEstimate


@dataclass(frozen=True)
class SurfaceFriction:
    """The mixed estimate plus how it was built, for reports & debugging."""

    estimate: ParamEstimate
    components: tuple[Component, ...]
    fell_back: bool           # True = R1 applied (or nothing was known)
    asked_about: str          # "object" or "surface" (R4)


def condition_of(surface_estimate):
    """"wet" when the description of the surface says so, else "dry".

    `identify_surface` does not ask about wetness, so this only catches a
    surface the model named as wet unprompted. `evidence` is not read: it is
    running text about what could & could not be seen.
    """
    return "wet" if materials.says_wet(surface_estimate.what_it_is) else "dry"


def _lookup(table, object_name, surface, state, condition):
    """One table answer for the pair, by the rule that applies (R2 or R4)."""
    if object_name is not None:
        return materials.friction_lookup(object_name, against=surface, state=state,
                                         condition=condition, table=table).estimate
    if surface is not None:
        return materials.friction_lookup(surface, state=state, condition=condition,
                                         table=table).estimate
    return materials.default_friction(table=table, state=state, condition=condition,
                                      why="object material & support surface both unknown")


def components(object_material, surface_estimate, state="kinetic", table=None, condition=None):
    """The weighted lookups of rule R2 (R4 when the object is not in the table).

    Returns (components, asked_about). The weights add up to 1.
    """
    table = table or materials.default_table()
    condition = condition or condition_of(surface_estimate)
    entry = table.lookup(object_material) if object_material else None
    object_name = entry.name if entry else None
    out = []
    named = {}                       # class -> confidence held by named candidates
    for c in surface_estimate.candidates:
        if c.confidence > 0:
            out.append(Component(c.confidence, c.material, "candidate",
                                 _lookup(table, object_name, c.material, state, condition)))
            named[c.surface_class] = named.get(c.surface_class, 0.0) + c.confidence
    for cls, conf in surface_estimate.classes:
        left = conf - named.get(cls, 0.0)
        members = sorted(n for n, m in table.materials.items() if m.surface_class == cls)
        if left <= 1e-9 or not members:
            continue
        for name in members:
            out.append(Component(left / len(members), name, f"class {cls}",
                                 _lookup(table, object_name, name, state, condition)))
    rest = 1.0 - sum(c.weight for c in out)
    if rest > 1e-9:
        out.append(Component(rest, None, "unknown",
                             _lookup(table, object_name, None, state, condition)))
    return tuple(out), ("object" if object_name else "surface")


def mix(parts):
    """(mean, std) of a weighted mix of Gaussians: rule R3."""
    total = sum(p.weight for p in parts)
    mean = sum(p.weight * p.estimate.mean for p in parts) / total
    second = sum(p.weight * (p.estimate.std ** 2 + p.estimate.mean ** 2) for p in parts) / total
    return mean, math.sqrt(max(0.0, second - mean ** 2))


def _surface_text(s: SurfaceEstimate):
    cands = ", ".join(f"{c.material} {c.confidence:.2f}" for c in s.candidates) or "none named"
    classes = ", ".join(f"{n} {c:.2f}" for n, c in s.classes) or "none"
    return f"candidates [{cands}]; classes [{classes}]; unknown {s.unknown:.2f}"


def surface_friction(object_material, surface_estimate, state="kinetic", table=None,
                     condition=None):
    """The mixed friction estimate with its working. See the module docstring."""
    table = table or materials.default_table()
    if not isinstance(surface_estimate, SurfaceEstimate):
        raise TypeError("surface_estimate must be a SurfaceEstimate "
                        f"(got {type(surface_estimate).__name__})")
    condition = condition or condition_of(surface_estimate)
    parts, asked = components(object_material, surface_estimate, state, table, condition)
    if surface_estimate.known < MIN_KNOWN:        # R1
        entry = table.lookup(object_material) if object_material else None
        plain = _lookup(table, entry.name if entry else None, None, state, condition)
        note = (f"support surface not recognised well enough (known {surface_estimate.known:.2f} "
                f"< {MIN_KNOWN}), so this is the table's surface-unknown answer. {plain.note or ''}")
        est = ParamEstimate(mean=plain.mean, std=plain.std, units=plain.units,
                            source=plain.source, reference=plain.reference, note=note.strip())
        return SurfaceFriction(est, (Component(1.0, None, "unknown", plain),), True, asked)

    mean, std = mix(parts)
    # The source label of the mix is the one holding the most weight.
    by_source = {}
    for p in parts:
        by_source[p.estimate.source] = by_source.get(p.estimate.source, 0.0) + p.weight
    source = max(sorted(by_source), key=by_source.get)
    # References: the URLs behind the heavier components, heaviest first, once each.
    urls = []
    for p in sorted(parts, key=lambda p: -p.weight):
        if p.weight >= MIN_REFERENCE_WEIGHT and p.estimate.reference:
            urls += [u for u in p.estimate.reference.split("; ") if u not in urls]
    heavy = sorted((p for p in parts if p.why != "unknown"), key=lambda p: -p.weight)[:3]
    listed = "; ".join(f"{p.surface} (weight {p.weight:.2f}): {p.estimate.mean:.3f} ± "
                       f"{p.estimate.std:.3f}" for p in heavy)
    subject = (f"{table.lookup(object_material).name} against the recognised support surface"
               if asked == "object" else
               "the recognised support surface itself (object material not in the table)")
    note = (f"confidence-weighted mix of {len(parts)} friction-table lookups ({state}, {condition}) for "
            f"{subject}; surface: {_surface_text(surface_estimate)}; heaviest lookups: "
            f"{listed}; std covers each lookup's own std & the spread between them")
    dry_share = sum(p.weight for p in parts if p.estimate.source == "default")
    if condition != "dry" and dry_share > 0:
        note += (f"; {condition.upper()} CONTACT: {dry_share:.0%} of the weight is on lookups with "
                 f"no {condition} data, which use the dry default with a widened std")
    est = ParamEstimate(mean=mean, std=std, units=materials.FRICTION_UNITS, source=source,
                        reference="; ".join(urls) or None, note=note)
    return SurfaceFriction(est, parts, False, asked)


def friction_with_surface(object_material, surface_estimate, state="kinetic",
                          table=None, condition=None) -> ParamEstimate:
    """Friction of an object on the surface the photo shows, as a ParamEstimate.

    object_material   the material of the object's underside ("abs", "cardboard");
                      None or a name the table lacks switches to rule R4
    surface_estimate  what `identify_surface` returned
    state             "kinetic" (default: a pushed object is sliding), "static"
                      or "combined", as in `physest.materials.friction_estimate`
    condition         "dry", "wet" or "lubricated"; None (default) reads it
                      from the surface's description (`condition_of`)

    Use `surface_friction` instead to also get the individual lookups.
    """
    return surface_friction(object_material, surface_estimate, state, table, condition).estimate


def static_with_surface(object_material, surface_estimate, condition=None):
    """The same for static friction, or None when the table publishes no
    static row for the object's material in that condition: a number that is
    only a converted kinetic one is not handed on as static."""
    condition = condition or condition_of(surface_estimate)
    if not materials.default_table().pairs_for(object_material, "static", condition):
        return None
    est = friction_with_surface(object_material, surface_estimate, "static", condition=condition)
    return est if est.source == "material_table" else None
