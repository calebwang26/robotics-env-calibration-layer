# Scoring Part B against measured answer keys

Tracker item B9. An "answer key" is a number somebody measured on a real object (see `docs/answer_keys.md`). This folder compares what Part B's estimators say with those numbers. Results are in `RESULTS.md`, under "Part B".

| File | What it is |
|---|---|
| `scoring.py` | The arithmetic: error, relative error, how often the truth is inside ±1 & ±2 std, breakdowns by tag. No data, no network. |
| `friction_mapping.csv` | Hand-written: which material-table entry each dataset name stands for, with a one-line reason. An empty material means "cannot be mapped honestly". |
| `mapping.py` | Loads & checks that file. A dataset name with no row is an error, so nothing is skipped silently. |
| `friction.py` | Part 1: the material table's friction against IDPP, NeRF2Physics & SMDRA. No API. |
| `ycb_table2.csv` | Mass & size of the 77 YCB objects (attribution below). |
| `ycb_products.csv` | Hand-written: which YCB objects are branded retail products, with a reason for every one of the 77, chosen before anything was run. |
| `ycb_mass.py` | Part 2: the search pipeline on those objects' photos, against the measured mass. Paid API calls. |

## Running

```
uv run python -m eval.answer_keys.friction                    # Part 1 report (markdown)
uv run python -m eval.answer_keys.friction --subject surface  # ask about the surface first

uv run python -m eval.answer_keys.ycb_mass --list             # the object list & exclusions
uv run python -m eval.answer_keys.ycb_mass --fetch-photos     # about 450 MB of transfer, 134 MB kept
uv run --env-file .env python -m eval.answer_keys.ycb_mass --run   # costs money; cached after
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

## Attribution

`ycb_table2.csv` holds the mass & dimension columns of Table 2 in: B. Calli, A. Walsman, A. Singh, S. Srinivasa, P. Abbeel & A. M. Dollar, "Benchmarking in Manipulation Research: The Yale-CMU-Berkeley Object and Model Set", IEEE Robotics & Automation Magazine, 22(3), 2015. The YCB data set is published under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), as stated on its website, http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/. The file was rebuilt from the paper's PDF by `physest/datasets/ycb.py`; the `note` column & the split of set-of-pieces rows are ours. Spelling is the paper's ("Winelass").

The friction answer keys are not copied into the repo; their sources & licences are in `docs/answer_keys.md`.
