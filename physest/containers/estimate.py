"""Hand a solved container to the rest of the project.

`model.solve` returns its own small Value records. Everything else in the
project passes physics around as `ParamEstimate`s inside an `ObjectEstimate`
(estimates/format.py): mean, std, units, source, reference, note. This file
does that conversion & nothing else.

Parameter names written, all already reserved in the shared format:
    mass, mass_empty, capacity, fill_fraction, com_z
"""

from estimates.format import ObjectEstimate, ParamEstimate
from physest.containers import model

# Which of the model's quantities go into the shared record.
SHARED = ("mass", "mass_empty", "capacity", "fill_fraction", "com_z")
# The packaging allowance & the contents table are lookup tables by kind of
# thing, which is what the shared format's "material_table" source means.
TABLE_SOURCE = "material_table"


def to_params(solution, source, reference=None):
    """{name: ParamEstimate} for every shared quantity the solution has.

    source     where the GIVEN numbers came from, one of the shared format's
               sources: "exact_match" for the product's own page, "near_match",
               "measured", ...
    reference  URL(s) for those given numbers, or None

    A value that was given keeps `source`. A value that rests on a table
    lookup (the packaging allowance, a contents density) is marked as a table
    value, & its note carries the model's one-line account of how it was
    worked out.
    """
    params = {}
    for name in SHARED:
        v = solution.get(name)
        if v is None:
            continue
        from_table = any(root in v.parts and v.parts[root] != 0
                         for root in ("allowance", "density"))
        if name == "mass_empty" and "allowance" in v.parts:
            from_table = True
        refs = [reference] if reference else []
        if from_table and solution.contents is not None and "density" in v.parts:
            refs.extend(solution.contents.source_urls)
        params[name] = ParamEstimate(
            mean=v.mean, std=v.std, units=model.UNITS[name],
            source=TABLE_SOURCE if from_table else source,
            reference="; ".join(refs) or None, note=v.how)
    return params


def to_object_estimate(object_id, solution, source, label="", dimensions_m=None,
                       reference=None):
    """A complete ObjectEstimate holding the container's shared quantities."""
    return ObjectEstimate(id=object_id, label=label, dimensions_m=dimensions_m,
                          params=to_params(solution, source, reference))
