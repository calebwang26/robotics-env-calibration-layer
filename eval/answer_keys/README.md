# Scoring Part B against measured answer keys

Tracker item B9. An "answer key" is a number somebody measured on a real object (see `docs/answer_keys.md`). This folder compares what Part B's estimators say with those numbers. Results are in `RESULTS.md`, under "Part B".

| File | What it is |
|---|---|
| `scoring.py` | The arithmetic: error, relative error, how often the truth is inside ±1 & ±2 std, breakdowns by tag. No data, no network. |
| `friction_mapping.csv` | Hand-written: which material-table entry each dataset name stands for, with a one-line reason. An empty material means "cannot be mapped honestly". |
| `mapping.py` | Loads & checks that file. A dataset name with no row is an error, so nothing is skipped silently. |
| `friction.py` | Part 1: the material table's friction against IDPP, NeRF2Physics & SMDRA. No API. |

## Running

```
uv run python -m eval.answer_keys.friction                    # Part 1 report (markdown)
uv run python -m eval.answer_keys.friction --subject surface  # ask about the surface first
```

Part 1 needs three label files under `data/` (git-ignored). Each loader fetches its own:

```
uv run python -m physest.datasets.idpp --fetch
uv run python -m physest.datasets.nerf2physics --fetch
git clone --depth 1 https://github.com/donghunnoh/Surface-Material-Dataset-for-Robotics-Applications data/smdra
```

## How a friction case is scored

1. The dataset gives "object X on surface Y: measured coefficient".
2. `friction_mapping.csv` turns X & Y into material-table entries, or leaves them empty.
3. The table is asked about the object's material, against the surface's material if that is mapped, in the friction state the dataset measured (kinetic for IDPP & NeRF2Physics; "combined" for SMDRA, whose state is unknown). If the object is unmapped the surface's material is asked about instead. If neither is mapped the case is counted as unmapped & not scored.
4. The baseline ignores the material: it is the table's wide default for the same state.

## Sources

The friction answer keys are not copied into the repo; their sources & licences are in `docs/answer_keys.md`.
