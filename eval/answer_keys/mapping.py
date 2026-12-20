"""The hand-written link between dataset names & material-table entries.

The friction answer keys name things in their own words ("gray-towel",
"pencil-box"). The material table answers by material ("fabric", "steel").
`friction_mapping.csv` is the bridge, written by hand, one row per name:

    dataset, role, name, material, reason

  role      "object" (the thing that slides) or "surface" (what it slides on)
  material  a material-table entry, or EMPTY when the name can't be mapped
            honestly (the source doesn't say what it is made of, or the table
            has no such entry). An empty cell is a decision, not a gap.
  reason    one line saying why, so each choice can be argued with.

Rules the loader enforces, so the mapping can't quietly go wrong:

  * every row has a reason;
  * a material, when given, must exist in the material table (by name or
    alias) & is stored under the table's own name for it;
  * no (dataset, role, name) appears twice;
  * looking up a name that has NO row is an error. A dataset name that
    nobody has made a decision about must not be scored or silently skipped.
"""

import csv
import os
from dataclasses import dataclass

from physest import materials

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "friction_mapping.csv")
COLUMNS = ("dataset", "role", "name", "material", "reason")
ROLES = ("object", "surface")


class MappingError(ValueError):
    """The mapping file is malformed, or a name has no row. The message says which."""


@dataclass(frozen=True)
class MappingRow:
    dataset: str
    role: str
    name: str
    material: str | None  # the table's own name for the material; None = unmapped
    reason: str

    @property
    def mapped(self):
        return self.material is not None


def load_mapping(path=DEFAULT_PATH, table=None):
    """Read & check the mapping file. Returns {(dataset, role, name): MappingRow}.

    table  a MaterialTable to check material names against (the real one by
           default; tests pass their own).
    """
    table = table or materials.default_table()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise MappingError(f"{path}: columns must be {COLUMNS}, got {reader.fieldnames}")
        rows = list(reader)
    out = {}
    for line, r in enumerate(rows, start=2):  # line 1 is the header
        where = f"{path} line {line}"
        dataset, role, name = r["dataset"].strip(), r["role"].strip(), r["name"].strip()
        material, reason = (r["material"] or "").strip(), (r["reason"] or "").strip()
        if not dataset or not name:
            raise MappingError(f"{where}: dataset & name are required")
        if role not in ROLES:
            raise MappingError(f"{where}: role must be one of {ROLES}, got '{role}'")
        if not reason:
            raise MappingError(f"{where}: '{name}' has no reason; every row needs one")
        canonical = None
        if material:
            entry = table.lookup(material)
            if entry is None:
                raise MappingError(f"{where}: '{material}' is not in the material table")
            canonical = entry.name
        key = (dataset, role, name)
        if key in out:
            raise MappingError(f"{where}: {key} appears twice")
        out[key] = MappingRow(dataset, role, name, canonical, reason)
    return out


def resolve(mapping, dataset, role, name):
    """The MappingRow for a dataset's name. A name with no row is an error."""
    try:
        return mapping[(dataset, role, name)]
    except KeyError:
        raise MappingError(
            f"no mapping row for dataset '{dataset}', {role} '{name}'. Add one to "
            f"friction_mapping.csv; leave its material empty if it can't be mapped.") from None
