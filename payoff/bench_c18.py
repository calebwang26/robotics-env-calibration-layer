"""Does the better robot calibration (payoff/robot_id.py) make planned pushes land closer?
(tracker item C18, rules: docs/c18_rules.md; confirmed on more realities in C19, rules:
docs/c19_rules.md; C20's search against C19's, rules: docs/c20_rules.md).

Benchmark v2's episodes (payoff/bench_v2.py: objects, kit, camera, planner, scores) in fresh
realities, with several robot calibrations of the same reality side by side. Each finished fit &
episode is appended to a file, so a stopped run picks up where it was.

    uv run python -m payoff.bench_c18 --dev     # the realities it was developed on
    uv run python -m payoff.bench_c18           # the held-out run
    uv run python -m payoff.bench_c18 --report  # tables of whatever is finished
    uv run python -m payoff.bench_c18 --confirm --processes 64   # C19, all on one machine
    uv run python -m payoff.bench_c18 --search --processes 64    # C20, all on one machine
"""

import argparse
import json
import math
import multiprocessing
import os
import platform
import time
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from payoff import bench_v2 as b2
from payoff import metrics, robot_cal, robot_id
from payoff import real_objects as ro
from payoff.mismatch import SAME, Reality
from payoff.scan_world import ScanSim

DATA = "data"


@dataclass(frozen=True)
class Method:
    """One robot calibration. pushes: "random" (C6's, as Benchmark v2) or "adaptive"."""
    recipe: robot_id.Recipe
    pushes: str = "random"


OLD, CAMERA_ONLY = "old", "new search, camera only"
C20 = "new, C20's search"
CAMERA_ONLY_REALITIES = 5  # that fit is slow (8 minutes), so only for a design's first few
METHODS = {
    "new": Method(robot_id.Recipe(), "adaptive"),  # the chosen one; its robot passes the guard
    "new, random pushes": Method(robot_id.Recipe()),
    CAMERA_ONLY: Method(robot_id.Recipe(hand=False, free=False)),
    C20: Method(robot_id.C20, "adaptive"),
}
Row = b2.Row
TRUTH_ROWS = tuple(Row(f"truth, {name}", "truth", key) for name, key in (
    ("uncorrected", "nothing"), ("old fit", OLD), ("new fit", "new"), ("true robot", "true"),
    ("all known", "everything"), ("new fit, C6's surface", "new, C6's surface"),
    ("new fit, random pushes", "new, random pushes"), (CAMERA_ONLY, CAMERA_ONLY)))
PUSH_ROWS = tuple(Row(f"Part B + 5, {name}", "part_b", key, 5, "CMA-ES") for name, key in (
    ("uncorrected", "nothing"), ("old fit", OLD), ("new fit", "new"), ("true robot", "true")))
SAME_ROWS = (*(r for r in TRUTH_ROWS + PUSH_ROWS if r.robot in ("nothing", OLD, "new")),
             Row("truth, new fit, no guard", "truth", "new, no guard"))
KINDS = ("truth", "Part B + 5")
CONFIRM_ROWS = (*(r for r in TRUTH_ROWS + PUSH_ROWS if r.robot in ("nothing", OLD, "new", "new, C6's surface", "true")),
                Row("Part B + 5, new fit, C6's surface", "part_b", "new, C6's surface", 5, "CMA-ES"))
# C20: both searches with the surface put back, which is the default for new work.
SEARCH_ROWS = tuple(Row(f"{kind}, {name}", start, key, *more) for kind, start, more in (
    ("truth", "truth", ()), ("Part B + 5", "part_b", (5, "CMA-ES"))) for name, key in (
    ("uncorrected", "nothing"), ("C19's default", "new, C6's surface"), ("new default", f"{C20}, C6's surface"),
    ("true robot", "true")))
COMPARISONS = tuple((f"{s}, {a}", f"{s}, {b}") for s in ("truth", "Part B + 5") for a, b in (
    ("old fit", "new fit"), ("uncorrected", "new fit"), ("uncorrected", "new fit, no guard"), ("uncorrected", "old fit"), ("new fit", "true robot")))
LADDER = (("truth, old fit", "truth, new search, camera only"),
          ("truth, new search, camera only", "truth, new fit, random pushes"),
          ("truth, new fit, random pushes", "truth, new fit"),
          ("truth, new fit, C6's surface", "truth, new fit"),
          ("truth, new fit", "truth, all known"))


def record_new_kit(kit, sims, reality, seed, pushes):
    """The kit's films with the encoders' reading, & the free moves."""
    film = robot_id.with_hand(b2.record)
    if pushes == "random":
        recorded = b2.film_kit(kit, sims, reality, seed, film)
    else:
        recorded = []
        for j, (o, sim, mu) in enumerate(zip(kit, sims, b2.kit_frictions(kit, seed))):
            known = robot_cal.KnownObject(tuple(o["size"]), o["mass_kg"], float(mu), tuple(o["com"][:2]))
            real = sim.model_with(b2.scan_numbers(o, float(mu)), reality)
            start = b2.rest_state(real)
            sim.start = sim.seen(start)
            recorded.append((known, robot_id.adaptive_pushes(sim, real, start, known, robot_cal.KIT_PUSHES,
                                                             10 * seed + j, film)))
    anything = sims[0].model_with(b2.scan_numbers(kit[0], 0.4), reality)  # no object is touched
    return recorded, robot_id.free_moves(sims[0], anything, sims[0].start, seed)


def fit_new(job):
    """(reality's name, method's name, kit) -> its fit as a dict."""
    name, method, kit = job
    started, seed, reality = time.perf_counter(), b2.fit_seed(name), b2.reality_of(name)
    sims = [ScanSim(o) for o in kit]
    try:
        recorded, free = record_new_kit(kit, sims, reality, seed, METHODS[method].pushes)
        calibrator = robot_id.RobotIdentifier(sims, recorded, free, METHODS[method].recipe, seed=seed)
        fitted = calibrator.fit()
    finally:
        for s in sims:
            s.close()
    return {"key": [name, method], "true": asdict(reality), "fitted": asdict(fitted), "score": calibrator.best_score,
            "guarded": asdict(calibrator.guarded()), "free_gap": calibrator.free_gap,
            "kit_ratio": calibrator.kit_ratio,
            "runs": calibrator.runs, "seconds": time.perf_counter() - started}


def fit_old(job):
    name, _, kit = job
    r = b2.fit_robot((name, b2.reality_of(name), kit, b2.FIT))
    return {"key": [name, OLD], **{k: r[k] for k in ("true", "fitted", "seconds")}, "score": r["loss"],
            "runs": r["worlds"] * robot_cal.KIT_PUSHES * len(kit)}


def fit(job):
    return fit_old(job) if job[1] == OLD else fit_new(job)


def episodes(job):
    """b2.run_job plus the key that says it is done."""
    return {"key": [job[0]["scan"], job[1]], "episodes": b2.run_job(job)}


def read(path):
    """The finished lines of a results file; a line cut off by a crash is skipped."""
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def run(function, jobs, path, processes):
    """function(job) for each {key: job} not yet in the file; appends as they finish. Returns all."""
    done = {tuple(r["key"]) for r in read(path)}
    todo = [job for key, job in jobs.items() if key not in done]
    if todo:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        started = time.perf_counter()
        with multiprocessing.get_context("spawn").Pool(min(processes, len(todo))) as pool, \
                open(path, "a", encoding="utf-8") as f:
            f.write("\n")  # ends a line a crash may have cut off
            for i, r in enumerate(pool.imap_unordered(function, todo)):
                f.write(json.dumps(r) + "\n")
                f.flush()
                if (i + 1) % 10 == 0 or i + 1 == len(todo):
                    print(f"  {i + 1} of {len(todo)}, {time.perf_counter() - started:.0f} s", flush=True)
    return [r for r in read(path) if tuple(r["key"]) in jobs]


# --- the design ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Design:
    folder: str        # under data/
    random: tuple      # random realities, by number
    same: tuple        # "no mismatch" draws, each with its own robot fits
    draw: int          # first episode number (Benchmark v2: 0 to 9, 100, 101, 200 to 204, 900)
    near: tuple = ()   # nearly right robots (payoff.bench_v2.near_reality), by number
    confirm: bool = False  # C19: today's & the new fit only, CONFIRM_ROWS everywhere
    search: bool = False   # C20: C19's & C20's search only, SEARCH_ROWS everywhere

    def names(self):
        return [f"{kind} {k}" for kind in ("random", "same", "near") for k in getattr(self, kind)]


DEV = Design(os.path.join("c18", "dev"), tuple(range(100, 110)), (100, 101), 300)
HELD_OUT = Design(os.path.join("c18", "held_out"), tuple(range(200, 210)), (200, 201, 202, 203), 400)
CONFIRM = Design("c19", tuple(range(300, 340)), (), 102, tuple(range(10)), True)
SEARCH = Design("c20", tuple(range(400, 440)), (), 205, tuple(range(10, 30)), search=True)


def fit_jobs(design, kit):
    # Today's fit first: it takes longest (4 minutes, the new one 2.6).
    if design.confirm:
        return {(n, m): (n, m, kit) for m in (OLD, "new") for n in design.names()}
    if design.search:
        return {(n, m): (n, m, kit) for m in (C20, "new") for n in design.names()}
    return {(n, m): (n, m, kit) for m in (OLD, *METHODS) for i, n in enumerate(design.names()) if m != C20
            if m in (OLD, "new") or (n.startswith("random") and (m != CAMERA_ONLY or i < CAMERA_ONLY_REALITIES))}


def fits_by_reality(done):
    """{reality's name: {method: Reality}}, the new fits guarded, & as one more each without the
    guard & with C6's surface."""
    out = {}
    for r in done:
        robots = out.setdefault(r["key"][0], {})
        method = r["key"][1]
        robots[method] = Reality(**r["fitted"])
        if method in ("new", C20):
            robots[f"{method}, no guard"], robots[method] = robots[method], Reality(**r["guarded"])
            robots[f"{method}, C6's surface"] = robot_id.without_surface(robots[method])
    return out


def episode_jobs(design, objects, robots):
    jobs = {}
    for o in objects:
        for i, name in enumerate(design.names()):
            rows = [r for r in TRUTH_ROWS + PUSH_ROWS if r.robot != CAMERA_ONLY or CAMERA_ONLY in robots[name]]
            rows = SEARCH_ROWS if design.search else CONFIRM_ROWS if design.confirm else rows if name.startswith("random") else SAME_ROWS
            jobs[(o["scan"], name)] = (o, name, robots[name], b2.seeds_of(o, design.draw + i, 1), rows)
    return jobs


# --- report --------------------------------------------------------------------------------
def table(results, row, mode="open"):
    """[objects, realities] of landing errors, m."""
    return ro.errors(results, row, mode)


def interval(values, axis):
    """95% bootstrap over rows (axis 0: objects) or columns (axis 1: realities), cm."""
    low, high = metrics.bootstrap_ci(values if axis == 0 else values.T, np.mean)
    return f"[{100 * low:.1f}, {100 * high:.1f}]"


def row_table(results, rows):
    lines = ["| planned with | open-loop mean, cm (objects) (realities) | median | lost | closed-loop mean | median | lost |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        cells = []
        for mode in ("open", "closed"):
            e = table(results, r.name, mode)
            cells += [f"{100 * e.mean():.1f} {interval(e, 0)} {interval(e, 1)}", f"{100 * np.median(e):.1f}",
                      f"{int(ro.errors(results, r.name, mode + '_lost').sum())} of {e.size}"]
        lines.append(f"| {r.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparison_table(results, comparisons):
    lines = ["| first | second | open-loop: first minus second, cm (objects) (realities) | realities closer | closed-loop |",
             "|---|---|---|---|---|"]
    for a, b in comparisons:
        cells = []
        for mode in ("open", "closed"):
            d = table(results, a, mode) - table(results, b, mode)
            cells.append(f"{100 * d.mean():.1f} {interval(d, 0)} {interval(d, 1)}")
            if mode == "open":
                cells.append(f"{int((d.mean(axis=0) > 0).sum())} of {d.shape[1]}")
        lines.append(f"| {a} | {b} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def settings_table(done):
    """Median & worst error of each fitted setting over the realities, as a factor - 1."""
    lines = ["| fit | " + " | ".join(robot_id.SETTINGS) + " | minutes |", "|---|" + "---|" * 7]
    for kind in ("random", "same", "near"):
        for method in (OLD, *METHODS):
            mine = [r for r in done if r["key"][1] == method and r["key"][0].startswith(kind)]
            if not mine:
                continue
            cells = []
            for s in robot_id.SETTINGS:
                e = [np.exp(abs(np.log(max(r["fitted"][s], 1e-9) / r["true"][s]))) - 1 for r in mine if r["true"][s] > 0]
                cells.append(f"{np.median(e):.0%}, {max(e):.0%}" if e and max(e) < 1e3 else "-")
            lines.append(f"| {kind}: {method} | " + " | ".join(cells)
                         + f" | {np.mean([r['seconds'] for r in mine]) / 60:.1f} |")
    return "\n".join(lines)


def reality_table(results, rows):
    names = list(dict.fromkeys(e["reality"] for e in results))
    lines = ["| reality | " + " | ".join(r.name for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for i, n in enumerate(names):
        lines.append(f"| {n} | " + " | ".join(f"{100 * table(results, r.name)[:, i].mean():.1f}" for r in rows) + " |")
    return "\n".join(lines)


def report(done, fits):
    print("### Settings: error, median & worst (no guard)\n\n" + settings_table(fits))
    found = sorted((e for r in done for e in r["episodes"]), key=lambda e: (e["object"], e["reality"]))
    slow = {e["reality"] for e in found if "truth, " + CAMERA_ONLY in e["rows"]}
    for title, mine, comparisons in (
            ("random", [e for e in found if e["reality"].startswith("random")], COMPARISONS + LADDER),
            ("random, those with the camera-only fit", [e for e in found if e["reality"] in slow], LADDER),
            ("same", [e for e in found if e["reality"].startswith("same")], COMPARISONS)):
        mine = b2.view(mine, "slides")
        if not mine:
            continue
        rows = [r for r in (*TRUTH_ROWS, *PUSH_ROWS, SAME_ROWS[-1]) if all(r.name in e["rows"] for e in mine)]
        have = {r.name for r in rows}
        print(f"\n### {title}: {len(mine)} episodes\n\n{row_table(mine, rows)}\n\n"
              + comparison_table(mine, [c for c in comparisons if set(c) <= have])
              + "\n\nMean open-loop error per reality, cm\n\n" + reality_table(mine, rows))


# --- C19's report & decision (docs/c19_rules.md) ----------------------------------------------
NO_SURFACE = "new fit, C6's surface"
N_BOOT = 10000
HARM = 0.01  # m: worse than uncorrected by more than this, on nearly right robots, counts


def both(values, level):
    """Bootstrap interval of the mean, objects (rows) & realities (columns) drawn anew together."""
    rng, (n, k) = np.random.default_rng(0), values.shape
    rows = rng.multinomial(n, np.full(n, 1 / n), N_BOOT) / n
    columns = rng.multinomial(k, np.full(k, 1 / k), N_BOOT) / k
    tail = 50 * (1 - level)
    low, high = np.percentile(((rows @ values) * columns).sum(axis=1), [tail, 100 - tail])
    return float(low), float(high)


def verdict(differences):
    """What the two kinds of numbers say together about first minus second: "closer" (the second
    lands closer), "farther" or "not shown". differences: {kind: [objects, realities]}. Shown if
    the 95% intervals of both kinds lie on that side, or one kind's 97.5% interval does & the
    other's 95% interval does not lie on the opposite side."""
    at95, at97 = ([both(d, level) for d in differences.values()] for level in (0.95, 0.975))
    side = lambda interval: (interval[0] > 0) - (interval[1] < 0)  # noqa: E731
    s95, s97 = [side(i) for i in at95], [side(i) for i in at97]
    for sign, word in ((1, "closer"), (-1, "farther")):
        if all(s == sign for s in s95) or (sign in s97 and -sign not in s95):
            return word
    return "not shown"


def decide(random, near):
    """The default by the rules. random & near: {(first, second): verdict}, robots named as in the
    rows. Returns (the default, candidates that harm nearly right robots)."""
    fit = [c for c in ("new fit", NO_SURFACE)
           if random["old fit", c] == "closer" and near["old fit", c] != "farther"]
    if len(fit) == 2:
        fit = ["new fit"] if random["new fit", NO_SURFACE] == "farther" else [NO_SURFACE]
    return fit[0] if fit else "old fit", [c for c in ("old fit", "new fit", NO_SURFACE)
                                          if near["uncorrected", c] == "harm"]


def harm(differences):
    """On nearly right robots, uncorrected minus a fit: "harm" if for either kind the fit lands
    more than HARM farther & its 95% interval lies below 0; "no harm" if for both kinds the
    interval stays above -HARM; else "not settled"."""
    found = [(d.mean(), both(d, 0.95)) for d in differences.values()]
    if any(mean < -HARM and high < 0 for mean, (_, high) in found):
        return "harm"
    return "no harm" if all(low > -HARM for _, (low, _) in found) else "not settled"


CONFIRM_PAIRS = (("old fit", "new fit"), ("old fit", NO_SURFACE), ("new fit", NO_SURFACE),
                 ("uncorrected", "old fit"), ("uncorrected", "new fit"), ("uncorrected", NO_SURFACE),
                 ("new fit", "true robot"), (NO_SURFACE, "true robot"))


def confirm_report(done, fits, design=CONFIRM):
    """Every table, then the decision, which needs all jobs."""
    print("### Settings: error, median & worst (no guard)\n\n" + settings_table(fits))
    kept = sum(r["guarded"] != r["fitted"] for r in fits if r["key"][1] == "new" and r["key"][0].startswith("near"))
    print(f"\nThe guard kept C6's robot in {kept} of {len(design.near)} nearly right realities.")
    verdicts = landing_report(done, CONFIRM_ROWS, CONFIRM_PAIRS)
    if len(done) < 17 * len(design.names()) or len(verdicts) < 2:
        return print(f"\nNo decision: {len(done)} of {17 * len(design.names())} episode jobs are done.")
    default, harmful = decide(verdicts["random"], verdicts["near"])
    print(f"\n**Default by the rules: {default}.** Harms nearly right robots: {', '.join(harmful) or 'none shown'}.")


def landing_report(done, rows, pairs):
    """Prints the landing tables of random & near realities. Returns {group: {pair: verdict}}."""
    episodes_ = sorted((e for r in done for e in r["episodes"]), key=lambda e: (e["object"], e["reality"]))
    verdicts, cm = {}, lambda i: f"[{100 * i[0]:.1f}, {100 * i[1]:.1f}]"  # noqa: E731
    for group in ("random", "near"):
        mine = b2.view([e for e in episodes_ if e["reality"].startswith(group)], "slides")
        if not mine:
            continue
        print(f"\n### {group}: {len(mine)} episodes\n\n{row_table(mine, rows)}\n\n"
              "| first minus second, cm | numbers | mode | mean | both, 95% (decides) | both, 97.5% | objects | realities "
              "| median | realities closer |\n|---|---|---|---|---|---|---|---|---|---|")
        for a, b in pairs:
            opened = {}
            for mode in ("open", "closed"):
                for kind in KINDS:
                    d = table(mine, f"{kind}, {a}", mode) - table(mine, f"{kind}, {b}", mode)
                    if mode == "open":
                        opened[kind] = d
                    print(f"| {a} - {b} | {kind} | {mode} | {100 * d.mean():.1f} | {cm(both(d, 0.95))} | {cm(both(d, 0.975))} | "
                          f"{interval(d, 0)} | {interval(d, 1)} | {100 * np.median(d):.1f} | "
                          f"{int((d.mean(axis=0) > 0).sum())} of {d.shape[1]} |")
            verdicts.setdefault(group, {})[a, b] = (harm if group == "near" and a == "uncorrected" else verdict)(opened)
        print("\nMean open-loop error per reality, cm\n\n" + reality_table(mine, rows))
    print("\n### Verdicts, open-loop\n")
    for group, found in verdicts.items():
        for (a, b), v in found.items():
            print(f"- {group}: {a} -> {b}: {v}")
    return verdicts


# --- C20's report & decision (docs/c20_rules.md) ----------------------------------------------
SEARCH_PAIRS = (("C19's default", "new default"), ("uncorrected", "C19's default"),
                ("uncorrected", "new default"), ("new default", "true robot"))
FAR_OFF = math.log(1.1)  # a scale error of more than 10%


def scale_errors(fits, group):
    """[realities, 2]: |ln(fitted / true pusher mass)| under C19's & C20's search, for the
    realities that have both fits. Also their names."""
    found = {tuple(r["key"]): abs(math.log(r["fitted"]["pusher_mass"] / r["true"]["pusher_mass"])) for r in fits}
    names = [n for n, m in found if m == C20 and (n, "new") in found and n.startswith(group)]
    return np.array([[found[n, "new"], found[n, C20]] for n in names]).reshape(-1, 2), names


def decide_search(errors, landing):
    """errors: `scale_errors` over the random realities; landing: the verdicts of C19's default ->
    new default, one per group. Returns the rules' outcome."""
    gain, far = errors[:, 0] - errors[:, 1], (errors > FAR_OFF).sum(axis=0)
    if "farther" in landing or gain.mean() < 0 or far[1] > far[0]:
        return "C19's search stays"
    if metrics.bootstrap_ci(gain, np.mean)[0] > 0:
        return "C20's search, its smaller scale error confirmed"
    return "C20's search, as a correction only: a smaller scale error is not shown"


def search_report(done, fits, design=SEARCH):
    print("### Settings: error, median & worst (no guard)\n\n" + settings_table(fits))
    scores = {tuple(r["key"]): r["score"] for r in fits}
    for group in ("random", "near"):
        errors, names = scale_errors(fits, group)
        if not names:
            continue
        gain = errors[:, 0] - errors[:, 1]
        low, high = metrics.bootstrap_ci(gain, np.mean)
        far = (errors > FAR_OFF).sum(axis=0)
        print(f"\n### Scale error, {group}: |ln(fitted / true pusher mass)|, {len(names)} realities\n\n"
              "| search | mean | median | worst | more than 10% off |\n|---|---|---|---|---|")
        for i, method in enumerate(("C19's", "C20's")):
            e = errors[:, i]
            print(f"| {method} | {e.mean():.3f} | {np.median(e):.3f} | {e.max():.3f} | {far[i]} of {len(e)} |")
        print(f"\nC19's minus C20's: {gain.mean():.3f} [{low:.3f}, {high:.3f}], smaller with C20's in "
              f"{int((gain > 0).sum())} of {len(gain)}\n\n| reality | C19's error, score | C20's error, score |\n|---|---|---|")
        for n, (a, b) in zip(names, errors):
            print(f"| {n} | {a:.3f}, {scores[n, 'new']:.0f} | {b:.3f}, {scores[n, C20]:.0f} |")
    verdicts = landing_report(done, SEARCH_ROWS, SEARCH_PAIRS)
    errors, _ = scale_errors(fits, "random")
    if len(done) < 17 * len(design.names()) or len(errors) < len(design.random) or len(verdicts) < 2:
        return print(f"\nNo decision: {len(done)} of {17 * len(design.names())} episode jobs are done.")
    print(f"\n**By the rules: {decide_search(errors, [v[SEARCH_PAIRS[0]] for v in verdicts.values()])}.**")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--dev", action="store_true")
    which.add_argument("--confirm", action="store_true", help="C19's run")
    which.add_argument("--search", action="store_true", help="C20's run")
    ap.add_argument("--report", action="store_true", help="no new runs")
    ap.add_argument("--fits-only", action="store_true")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args(argv)
    # Each process computes on one thread; the workers inherit this before they load anything.
    os.environ.update({n: "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                        "VECLIB_MAXIMUM_THREADS")})
    design = DEV if a.dev else CONFIRM if a.confirm else SEARCH if a.search else HELD_OUT
    tables = search_report if design.search else confirm_report if design.confirm else report
    paths = [os.path.join(DATA, design.folder, f) for f in ("fits.jsonl", "episodes.jsonl")]
    if a.report:
        return tables(read(paths[1]), read(paths[0]))
    print(f"{platform.platform()}, {os.cpu_count()} cores, {a.processes} processes, mujoco "
          f"{mujoco.__version__}, numpy {np.__version__}", flush=True)
    fits = run(fit, fit_jobs(design, b2.load_kit()), paths[0], a.processes)
    if a.fits_only:
        return print(settings_table(fits))
    objects = [o for o in b2.load_objects() if o["class"] == "slides"]
    done = run(episodes, episode_jobs(design, objects, fits_by_reality(fits)), paths[1], a.processes)
    tables(done, fits)


if __name__ == "__main__":
    main()
