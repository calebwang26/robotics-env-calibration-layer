# eval/emma: counts over the EMMa metadata (tracker item B21)

- `stats.py`: reads `EMMa_v1.1.fdd` (whole, or the pieces of a partial download) & tallies what B21 asks for: listed versus model-filled mass, sizes, material labels, mass bands, effective density, & how many labelled examples each of our materials gets. Run: `uv run python -m eval.emma.stats data/emma/EMMa_v1.1.fdd data/emma/splits_v1.1.fdd --out data/emma_work/stats.json`.
- `material_map.csv`: the hand-written link from EMMa's 182 taxonomy nodes to our material table, one row & one reason per node. `kind` is `exact` (the node is that material), `family` (more specific than anything we have, counted under our generic entry) or `none` (no honest mapping; an empty cell is a decision, not a gap).

The data itself is not in this repository & must not be (terms in `docs/emma.md`). Output goes under the git-ignored `data/`. Results are in `RESULTS.md` under "B21".
