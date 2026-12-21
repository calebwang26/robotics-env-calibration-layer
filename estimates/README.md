# Shared estimate format

One file format for "what we believe about an object's physics". Part B writes it, Part A reads it as the starting point for calibration & writes the corrected version back, & Part C builds scenes from it.

Every parameter is a **best guess ± uncertainty with a source**, never a bare number. The uncertainty tells later steps how much to trust the value & how widely to randomize it during training.

## A worked example

One JSON file describes one object:

```json
{
  "version": 2,
  "id": "mug_01",
  "label": "blue ceramic coffee mug",
  "dimensions_m": [0.12, 0.08, 0.095],
  "params": {
    "mass": {
      "mean": 0.34,
      "std": 0.02,
      "units": "kg",
      "source": "exact_match",
      "reference": "https://example.com/products/blue-mug",
      "note": null
    },
    "friction": {
      "mean": 0.45,
      "std": 0.15,
      "units": "dimensionless",
      "source": "material_table",
      "reference": "https://example.com/friction-table",
      "note": "kinetic friction of ceramic against any surface; one source, so the spread is widened"
    },
    "com_x": {"mean": 0.0, "std": 0.01, "units": "m", "source": "default", "reference": null, "note": null},
    "com_y": {"mean": 0.0, "std": 0.01, "units": "m", "source": "default", "reference": null, "note": null}
  }
}
```

Reading it: the mass came from the exact product's listing, so it is tight (±0.02 kg). Friction came from a material table, so it is loose; its `reference` says where to check the number & its `note` says, in words, how it was arrived at. Nothing is known about the center of mass, so it is a default centered on zero with a wide spread.

## Fields

| Field | Meaning |
|---|---|
| `version` | Format version. Files are written as `2`. Version `1` files are still read (see below); any other version is refused. |
| `id` | Short unique name for the object. Required. |
| `label` | Free-text description for humans. Optional, defaults to empty. |
| `dimensions_m` | Measured bounding box `[x, y, z]` in meters, or `null` if unknown. |
| `params` | Parameter name → estimate. Any subset may be present. |

Each estimate in `params`:

| Field | Meaning |
|---|---|
| `mean` | Best guess. |
| `std` | One standard deviation, same units as `mean`. Must be ≥ 0; `0` means known exactly. |
| `units` | Required. Shared parameters have fixed units, listed in `KNOWN_UNITS` in `format.py`: `mass` in `kg`, `friction` `dimensionless`, `com_x`, `com_y` & `com_z` in `m`, the six inertia terms (`inertia_xx` to `inertia_yz`) in `kg*m^2`, & so on. Other parameters may use any non-empty string. |
| `source` | Where the number came from; one of the values below. |
| `reference` | Optional text saying **where to check it**: a URL, or a few URLs joined with `; `. |
| `note` | Optional free text for humans saying **how the value was arrived at** or what to be careful about. Code should not parse it. New in version 2. |

Allowed `source` values:

| Value | Meaning |
|---|---|
| `exact_match` | Specs of the exact product, found by search |
| `near_match` | Specs of a similar product, found by search |
| `learned_estimator` | Predicted by the trained estimator |
| `material_table` | Looked up in a material table |
| `similar_material` | Derived from sourced values of similar materials, not measured for this one. New in version 2. |
| `calibration` | Calibrated by pushing (Part A) |
| `measured` | Measured by hand, e.g. on a kitchen scale |
| `default` | Fallback value with no evidence behind it |

## Versions

| Version | What changed |
|---|---|
| 1 | The original format. |
| 2 | Each estimate gained the optional `note`, & `similar_material` became an allowed `source`. |

Saving always writes version 2. Loading accepts version 1 & version 2: a version 1 file is read as if every `note` were `null`, so files written before the change keep working, & saving one again upgrades it. A version 1 file that contains a `note` is refused, because that field did not exist then.

Why `note` exists: before version 2, layers squeezed remarks such as "kinetic, grade C, derived from plywood" into `reference`, which then stopped being a plain pointer to the source.

## Using it from code

```python
from estimates import load, save
from estimates.theta import to_theta, from_theta

est = load("mug_01.json")            # raises EstimateError if the file is malformed
theta_nom, theta_std = to_theta(est) # arrays in envs.push_box.PARAM_NAMES order

# ... Part A calibrates & gets theta_cal, std_cal ...
save(from_theta(est, theta_cal, std_cal), "mug_01.calibrated.json")
```

`from_theta` keeps the object's id, label, dimensions & any other parameters, replaces the four theta parameters & tags them `calibration`. The replaced parameters get no `note`.

## What gets rejected

Loading or constructing an estimate raises `EstimateError`, naming the field, for: a negative, missing or non-finite `std`; a non-finite `mean`; missing or empty `units`; wrong units for one of the four shared parameters; an unknown `source`; a `reference` or `note` that is not text; a missing or unsupported `version`; a missing `id`; unknown fields (so typos fail instead of being dropped); & dimensions that aren't three positive numbers.

## Deliberate limits

- Each parameter is an independent Gaussian. Correlations between parameters are not stored.
- One file holds one object. A scene is a list of these files (or of these dicts).
- `friction` is a single sliding (kinetic) coefficient between the object & the table it sits on.
- `friction_static` (optional, `dimensionless`) is the coefficient to START sliding. The search chain writes it only when a source publishes one. Nothing reads it yet: MuJoCo takes one sliding coefficient per contact, & that is `friction`. Calibration replaces `friction` & leaves `friction_static` as it was looked up, so compare their `source` before using both.
- Values are not clipped to the ranges the editor was trained on.
