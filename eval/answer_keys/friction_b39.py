"""Tracker item B39, step 1: can a friction guess from names get clearly better?

    uv run python -m eval.answer_keys.friction_b39

Offline, no API. It reads measured friction from four DEVELOPMENT sources &
compares guesses that only know what the two things are made of. Results &
their limits are in RESULTS.md, "B39". The held-out sources are not read here.

  yale      Matheus & Dollar, IROS 2010, Tables II & III: 65 household
            objects on 3 to 6 surfaces, static (data/b39/dev.csv)
  factbook  The Physics Factbook, student tilt tests, static (same file)
  idpp      28 pairs, kinetic: used many times before (B9, B16, B24, B37)
  nerf      NeRF2Physics, 6 points against felt, kinetic

Everything is compared in ln(friction), as kinetic: a static value is
multiplied by the material table's own kinetic / static ratio.

friction_b39_names.csv is the hand-written link from a source's own words to
(1) an entry of the material table, empty if none fits, & (2) one of eleven
coarse groups. It was written from the names, but after the values had been
seen, because the two were on the same page.
"""

import argparse
import collections
import csv
import math
import os

import numpy as np

from physest import materials
from physest.datasets import idpp, nerf2physics

NAMES = os.path.join(os.path.dirname(__file__), "friction_b39_names.csv")
SOURCES = ("yale", "factbook", "idpp", "nerf2physics")
# Fixed before the first scoring, as log-spreads; never tuned on a score.
SD_SOURCE, SD_GROUP, SD_OBJECT, SD_REST = 0.25, 0.35, 0.25, 0.20

Row = collections.namedtuple("Row", "source object surface state y mo ms go gs")


# ---- the measurements -----------------------------------------------------------
def load_rows(data_root="data"):
    """Every development measurement; y = ln(friction), as kinetic."""
    k = materials.default_table().spread.kinetic_over_static
    with open(NAMES, newline="", encoding="utf-8") as f:
        names = {(r["source"], r["role"], r["name"]): r for r in csv.DictReader(f)}
    raw = []
    with open(os.path.join(data_root, "b39", "dev.csv"), newline="", encoding="utf-8") as f:
        raw += [(r["source"], r["object"], r["surface"], r["state"], float(r["friction"]))
                for r in csv.DictReader(f)]
    pairs = idpp.pairs(idpp.load(os.path.join(data_root, "idpp_friction")))
    raw += [("idpp", o, s, "kinetic", v) for (o, s), v in pairs.items()]
    raw += [("nerf2physics", "felt pad", r.label, "kinetic", r.values["friction"])
            for r in nerf2physics.load_friction(os.path.join(data_root, "nerf2physics_friction"))]
    rows = []
    for src, o, s, state, v in raw:
        a, b = names[(src, "object", o)], names[(src, "surface", s)]
        rows.append(Row(src, o, s, state, math.log(v * (k if state == "static" else 1.0)),
                        a["material"] or None, b["material"] or None, a["group"], b["group"]))
    return rows


# ---- guesses. Each takes (training rows, rows to answer) & returns ln(guess) ------
def table_guess(rows):
    """Today's table, kinetic, surface known. A side it has no entry for is
    left out, as in C30; with neither, the wide default. Its median (C11)."""
    out = []
    for r in rows:
        first, other = (r.mo, r.ms) if r.mo else (r.ms, None)
        e = (materials.friction_lookup(first, against=other).estimate if first
             else materials.default_friction(state="kinetic"))
        out.append(math.log(e.mean / math.sqrt(1 + (e.std / e.mean) ** 2)))
    return np.array(out)


def by_source(rows, values):
    """The mean per source, so that a source with 215 rows does not count 215 times."""
    got = collections.defaultdict(list)
    for r, v in zip(rows, values):
        got[r.source].append(v)
    return {s: float(np.mean(v)) for s, v in got.items()}


def m_table(train, test):
    return table_guess(test)


def m_unbiased(train, test):
    y = np.array([r.y for r in train])
    return table_guess(test) + np.mean(list(by_source(train, y - table_guess(train)).values()))


def m_constant(train, test):
    return np.full(len(test), np.mean(list(by_source(train, [r.y for r in train]).values())))


def m_shrunk(train, test):
    """The table pulled towards a constant: ln y = a + b ln(table), every source weighing the same."""
    n = collections.Counter(r.source for r in train)
    w = np.sqrt([1 / n[r.source] for r in train])
    X = np.c_[np.ones(len(train)), table_guess(train)]
    a, b = np.linalg.lstsq(X * w[:, None], np.array([r.y for r in train]) * w, rcond=None)[0]
    return a + b * table_guess(test)


def m_groups(train, test):
    """A small regression: ln y = m + source + group(object) + group(surface) + object.

    One number per group, the same whichever side it is on. All but m are
    shrunk to 0 with the fixed spreads above. A new source gets no source effect.
    """
    groups = sorted({g for r in train for g in (r.go, r.gs)})
    srcs = sorted({r.source for r in train})
    objs = sorted({(r.source, r.object) for r in train})
    gi, si, oi = ({v: i for i, v in enumerate(x)} for x in (groups, srcs, objs))
    n, G, S = len(train), len(groups), len(srcs)
    X = np.zeros((n, 1 + G + S + len(objs)))
    X[:, 0] = 1
    for i, r in enumerate(train):
        X[i, 1 + gi[r.go]] += 1
        X[i, 1 + gi[r.gs]] += 1
        X[i, 1 + G + si[r.source]] = 1
        X[i, 1 + G + S + oi[(r.source, r.object)]] = 1
    prior = np.r_[1e-9, np.full(G, SD_GROUP ** -2), np.full(S, SD_SOURCE ** -2),
                  np.full(len(objs), SD_OBJECT ** -2)]
    beta = np.linalg.solve(X.T @ X / SD_REST ** 2 + np.diag(prior),
                           X.T @ np.array([r.y for r in train]) / SD_REST ** 2)
    eff = {g: beta[1 + i] for g, i in gi.items()}
    return np.array([beta[0] + eff.get(r.go, 0.0) + eff.get(r.gs, 0.0) for r in test])


def m_groups_table(train, test):
    """Halfway (in ln) between the regression & the bias-corrected table."""
    return (m_groups(train, test) + m_unbiased(train, test)) / 2


METHODS = {"today's table": m_table, "table, bias removed": m_unbiased,
           "one constant": m_constant, "table shrunk to a constant": m_shrunk,
           "groups regression": m_groups, "regression & table, averaged": m_groups_table}


# ---- scoring ----------------------------------------------------------------------
def leave_one_source_out(rows):
    out = {m: np.zeros(len(rows)) for m in METHODS}
    for s in SOURCES:
        test = [i for i, r in enumerate(rows) if r.source == s]
        train = [r for r in rows if r.source != s]
        for name, f in METHODS.items():
            out[name][test] = f(train, [rows[i] for i in test])
    return out


def object_draws(rows, n_boot=4000, seed=0):
    """Bootstrap weights: objects drawn anew inside each source (guesses are not refitted)."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(rows)))
    for s in SOURCES:
        idx = collections.defaultdict(list)
        for i, r in enumerate(rows):
            if r.source == s:
                # nerf & factbook reuse few objects: there the pair is the unit
                idx[r.object if s in ("yale", "idpp") else (r.object, r.surface)].append(i)
        units = list(idx.values())
        c = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=n_boot)
        for u, members in enumerate(units):
            W[:, members] = c[:, [u]]
    return W


def source_mean(rows, v, w=None):
    """Mean of v, each source counting the same. w: optional bootstrap weights (draws x rows)."""
    w = np.ones((1, len(rows))) if w is None else w
    src = np.array([r.source for r in rows])
    parts = [(w[:, src == s] @ v[src == s]) / w[:, src == s].sum(1) for s in SOURCES if (src == s).any()]
    return np.mean(parts, axis=0)


def ci(x):
    return "[{:+.2f}, {:+.2f}]".format(*np.quantile(x, [0.025, 0.975]))


def slope(guess, truth):
    """Slope of ln(guess) on ln(truth): 1 follows the truth, 0 ignores it."""
    t = truth - truth.mean()
    return float(t @ guess / (t @ t))


def report(rows):
    y = np.array([r.y for r in rows])
    src = np.array([r.source for r in rows])
    pred, W = leave_one_source_out(rows), object_draws(rows)
    base = np.abs(pred["one constant"] - y)
    tab = np.abs(pred["today's table"] - y)
    print("Leave one source out: mean abs ln error\n")
    print("| guess | " + " | ".join(f"{s} ({(src == s).sum()})" for s in SOURCES)
          + " | mean of the four | minus today's table | minus one constant |")
    print("|---" * (len(SOURCES) + 4) + "|")
    for name, p in pred.items():
        e = np.abs(p - y)
        print(f"| {name} | " + " | ".join(f"{e[src == s].mean():.2f}" for s in SOURCES)
              + f" | {source_mean(rows, e)[0]:.3f} | {source_mean(rows, e - tab)[0]:+.3f} "
              f"{ci(source_mean(rows, e - tab, W))} | {source_mean(rows, e - base)[0]:+.3f} "
              f"{ci(source_mean(rows, e - base, W))} |")
    print("\nBias (mean ln guess/truth) & slope of ln guess on ln truth inside each source\n")
    print("| guess | " + " | ".join(SOURCES) + " |")
    print("|---" * (len(SOURCES) + 1) + "|")
    for name, p in pred.items():
        print(f"| {name} | " + " | ".join(
            f"{(p - y)[src == s].mean():+.2f}, {slope(p[src == s], y[src == s]):.2f}" for s in SOURCES) + " |")


def household(rows):
    """Added AFTER the table above was seen, so it is a lead & not a result: the two
    sources that measured whole household objects, each answered from the other."""
    y, t = np.array([r.y for r in rows]), table_guess(rows)
    rng = np.random.default_rng(0)
    print("\nPost hoc: the two household-object sources, each answered from the other\n")
    print("| from | on | guess | mean abs ln error | minus today's table |")
    print("|---|---|---|---|---|")
    for a, b in (("yale", "idpp"), ("idpp", "yale")):
        train = [r for r in rows if r.source == a]
        i = [k for k, r in enumerate(rows) if r.source == b]
        test = [rows[k] for k in i]
        level = np.median([r.y for r in train])
        for name, p in (("today's table", t[i]),
                        (f"one constant, {math.exp(level):.2f}", np.full(len(i), level)),
                        ("groups regression", m_groups(train, test))):
            e = np.abs(p - y[i])
            d = collections.defaultdict(list)
            for r, v in zip(test, e - np.abs(t[i] - y[i])):
                d[r.object].append(v)
            units = list(d.values())
            draws = [np.mean(np.concatenate([units[j] for j in rng.integers(0, len(units), len(units))]))
                     for _ in range(4000)]
            print(f"| {a} | {b} | {name} | {e.mean():.2f} | {np.concatenate(units).mean():+.2f} {ci(draws)} |")


def why(rows):
    """Where today's table goes wrong on the largest source, by what the object is made of."""
    y, t = np.array([r.y for r in rows]), table_guess(rows)
    print("\nToday's table on yale, by the object's group (as kinetic)\n")
    print("| group | rows | measured, median | table, median | mean abs ln error |\n|---|---|---|---|---|")
    for g in sorted({r.go for r in rows if r.source == "yale"}):
        i = [k for k, r in enumerate(rows) if r.source == "yale" and r.go == g]
        print(f"| {g} | {len(i)} | {math.exp(np.median(y[i])):.2f} | {math.exp(np.median(t[i])):.2f} "
              f"| {np.abs(t[i] - y[i]).mean():.2f} |")


def floor(rows):
    """How much of the spread do names explain, inside the one large source?"""
    yale = [r for r in rows if r.source == "yale"]
    main = [r for r in yale if r.surface in ("veneer", "granite", "linoleum")]
    y = np.array([r.y for r in main])
    print(f"\nYale, {len(main)} pairs on 3 surfaces. Mean abs ln error of the best guess that knows ...\n")
    print("| it knows | left-one-object-out | spread left (std of ln) |")
    print("|---|---|---|")

    def loo(key):
        e = []
        for r in main:
            peers = [q.y for q in main if q.object != r.object and key(q) == key(r)]
            peers = peers or [q.y for q in main if q.object != r.object and q.surface == r.surface]
            e.append(r.y - np.median(peers))
        e = np.array(e)
        return np.abs(e).mean(), e.std()

    def boot(key, n=1000):
        rng, objs, out = np.random.default_rng(0), sorted({r.object for r in main}), []
        err = collections.defaultdict(list)
        for r in main:
            peers = [q.y for q in main if q.object != r.object and key(q) == key(r)]
            peers = peers or [q.y for q in main if q.object != r.object and q.surface == r.surface]
            err[r.object].append(abs(r.y - np.median(peers)))
        for _ in range(n):
            d = rng.choice(len(objs), len(objs))
            out.append(np.mean([v for i in d for v in err[objs[i]]]))
        return np.quantile(out, [0.025, 0.975])

    for label, key in (("nothing", lambda r: 0), ("the surface", lambda r: r.surface),
                       ("the object's group", lambda r: r.go),
                       ("both", lambda r: (r.go, r.surface))):
        m, sd = loo(key)
        lo, hi = boot(key)
        print(f"| {label} | {m:.2f} [{lo:.2f}, {hi:.2f}] | {sd:.2f} |")
    # the object itself, measured on the other two surfaces
    e = []
    for r in main:
        others = [q for q in main if q.object == r.object and q.surface != r.surface]
        level = np.mean([q.y - np.median([z.y for z in main if z.surface == q.surface]) for q in others])
        e.append(r.y - level - np.median([z.y for z in main if z.surface == r.surface]))
    print(f"| this object's friction on the other two surfaces | {np.mean(np.abs(e)):.2f} | {np.std(e):.2f} |")
    print("\nBy object group, both known: " + "; ".join(
        f"{g} {np.mean([abs(r.y - np.median([q.y for q in main if q.object != r.object and q.go == g and q.surface == r.surface])) for r in main if r.go == g]):.2f} "
        f"({len({r.object for r in main if r.go == g})})"
        for g in sorted({r.go for r in main}) if len({r.object for r in main if r.go == g}) > 1))

    # the same two groups in two sources
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        cells[tuple(sorted((r.go, r.gs)))][r.source].append(r.y)
    print("\nThe same two groups in different sources: median friction (as kinetic), number of rows\n")
    gaps, share = [], []
    for pair, by in sorted(cells.items()):
        if len(by) > 1:
            print(f"- {pair[0]} & {pair[1]}: " + ", ".join(
                f"{s} {math.exp(np.median(v)):.2f} ({len(v)})" for s, v in by.items()))
            v = [np.median(x) for x in by.values()]
            gaps += [abs(a - b) for i, a in enumerate(v) for b in v[i + 1:]]
            n = [len(x) for x in by.values()]
            share += [1 / a + 1 / b for i, a in enumerate(n) for b in n[i + 1:]]
    print(f"\nMean abs ln gap between two sources: {np.mean(gaps):.2f} over {len(gaps)} gaps")
    sp = materials.default_table().spread
    print("The table's own rows for one exact pair differ by (68th percentile of |ln|): "
          f"{sp.value('kinetic', 'pair')[0]:.2f} kinetic, {sp.value('static', 'pair')[0]:.2f} static")
    # how far apart two labs are, once the spread between objects is taken out
    sd = loo(lambda r: (r.go, r.surface))[1]
    left = np.mean([g ** 2 for g in gaps]) - sd ** 2 * np.mean(share)
    lab = math.sqrt(max(left, 0) / 2)
    print(f"Spread between objects {sd:.2f}, between labs about {lab:.2f} (rough): a names-only guess for a new "
          f"lab ends near {loo(lambda r: (r.go, r.surface))[0] / sd * math.hypot(sd, lab):.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data")
    rows = load_rows(ap.parse_args(argv).data)
    report(rows)
    household(rows)
    why(rows)
    floor(rows)


if __name__ == "__main__":
    main()
