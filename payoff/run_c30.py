"""C30, step 2: the whole experiment of docs/c30_rules.md as one unattended command.

    uv run --group slide python -m payoff.run_c30 prepare      # once, where data/b8 & data/idpp_friction are
    uv run --group slide python -m payoff.run_c30 auto --max-hours 14 --cores 64 --dollars-per-hour 2.55

    auto      tests on this machine -> speed check -> pilot -> gates -> (only if all pass) full run -> report
    dev       unscored, first: can the starting policy reach 80%? On made-up boxes, in data/c30_dev/
    prepare   writes data/c30/boxes.json: sizes, listed weights, Part B's guesses, borrowed frictions. No push

Everything is in data/c30/ (not in git), one file per finished job. **If the machine is lost:** put a copy of that
folder on another one & give the same command, with that machine's cores & price. How this is kept safe:

    - a file is written under another name & then renamed, & counts as done only if it loads whole. A damaged
      or missing one is made again, with the same random numbers
    - spent.json has a line per machine: hours & price. All of them count towards --max-hours & the $35. A machine
      seen for the first time costs NEW_MACHINE_HOURS more, for its setup & for what the last copy missed
    - spent.json, gates.json & speed.json are kept twice, since they can't be made again

status.txt says what is happening; `auto` ends it with `done report`, `STOPPED by gate N: ...` or `FAILED: ...`.
Gate 0 is the starting policies' 80%, gate 8 the cost & --max-hours. gates.json holds each gate's value & limit.

How it is built: a `Plan` holds all sizes; start_jobs, record_jobs, train_jobs & score_jobs turn it into `Job`s, in
that order; `Runner.do` hands them to one process each. The shape is C29's runner; the learner is payoff/shove_train.py.
"""

import argparse
import heapq
import json
import math
import multiprocessing
import os
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
from xml.etree import ElementTree

import numpy as np
import torch

from payoff import shove_train as st
from payoff.bench_c18 import both
from payoff.bench_c30 import COM_LIMIT, COM_STD, DEFAULT, DENSITY, FLAT, FRICTION_LOG_STD, NARROW, PILOT as PILOT_BOXES
from payoff.bench_c30 import boxes, friction_pairs, test_pushes
from payoff.metrics import SUCCESS_RADIUS

ENGINES = ("drake", "mujoco")
# The gates' limits, from the rules. No option changes them.
LIMITS = {"ceiling": 60, "weight": 10, "room": 15, "last fifth": 3, "reads": 10, "fit": 0.15, "good fits": 7 / 8,
          "wanted half-width": 7, "half-width": 9, "dollars": 35.0, "control": 5}
MARGIN = 1.2                  # on every estimate
NEW_MACHINE_HOURS = 0.4
MAX_BOXES = 122               # in the full run: 64 & up to 58 spare ones
TABLE_BOXES, TABLE_SEEDS = (64, 96, 122), (3, 5, 6)   # the sizes gates.json shows with their precision & price
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = tuple(os.path.join(HERE, "tests", f) for f in ("test_bench_c30.py", "test_shove_train.py", "test_run_c30.py"))
TWICE = ("spent.json", "gates.json", "speed.json")
CONTROL = {"size": [0.2, 0.14, 0.07], "true": dict(DEFAULT), "guess": DEFAULT["mass"], "log_std": 1.10,
           "friction_guess": DEFAULT["friction"], "friction_log_std": FRICTION_LOG_STD}


@dataclass(frozen=True)
class Plan:
    """All sizes. `stage` also picks the boxes & the random streams, so pilot & full run share nothing."""
    stage: str = "pilot"
    pushes: int = 0               # per episode; set below, by the rule in the rules' "Changed"
    boxes: int = PILOT_BOXES
    seeds: int = 3
    start_practice: int = 1_000_000   # pushes
    short: int = 1_000_000        # arms 1, 5 & 6: the same, see "Changed" in the rules
    long: int = 1_000_000         # arms 2, 2b, 3 & 4
    targets: int = 100            # per policy & engine
    extra: int = 2                # pushes after the planned ones, report only
    start_targets: int = 500
    start_limit: float = 0.80     # here & not in LIMITS, as the job processes need it too
    checks: int = 10              # points per learning curve
    check_episodes: int = 100
    last_episodes: int = 500      # at each of the last four, which gate 4 compares
    bank: int = st.BANK


PILOT = Plan(pushes=2, extra=1)
FULL = replace(PILOT, stage="full", boxes=64, last_episodes=100)   # no gate reads its curves
STREAM = {"pilot": 1, "full": 2, "settle": 3, "dev": 4}

# `dev`: unscored, on made-up boxes. Can the starting policy reach its 80%, & do arms 4 & 5 stop learning in time?
DEV = replace(PILOT, stage="dev", boxes=4, start_limit=0.0, last_episodes=500)
# Ways to help a weak starting policy: (practice as a multiple of the plan's, changed learner settings).
OPTIONS = {"": (1, {}), "3x practice": (3, {}), "4x episodes a round": (1, {"episodes": 2048}), "wider tries": (1, {"std": (0.5, 0.5, 0.6)}),
           "entropy bonus": (1, {"entropy": 0.003}), "half the learning rate": (1, {"rate": 5e-4})}

NAMES = {"0": "0 start", "1": "1 uncalibrated", "2": "2 randomized", "2b": "2b randomized, knows the size", "3": "3 search only",
         "4": "4 randomized + test pushes", "5": "5 calibrated", "6": "6 ceiling", "6w": "6 with weight 1.5x off"}
ARMS = ("1", "2", "2b", "3", "4", "5", "6")
LONG = ("2", "2b", "3", "4")


# --- the boxes ------------------------------------------------------------------------------------------------
def make_boxes(found, pairs):
    """Listed weights & guesses of the experiment's boxes, plus what is drawn: a measured friction pair, spread
    evenly within the pilot & within the full run, & the center of mass."""
    out = []
    for part, stream in ((found[:PILOT_BOXES], STREAM["pilot"]), (found[PILOT_BOXES:], STREAM["full"])):
        rng = np.random.default_rng([3010, stream])
        order = np.concatenate([rng.permutation(len(pairs)) for _ in range(len(part) // len(pairs) + 1)])
        for o, i in zip(part, order):
            com = np.clip(COM_STD * rng.standard_normal(2), -COM_LIMIT, COM_LIMIT) * o["size"][:2]
            out.append({"id": o["id"], "size": list(o["size"]), "guess": o["guess"], "log_std": o["log_std"], "pair": pairs[i]["pair"],
                        "friction_guess": pairs[i]["guess"], "friction_log_std": pairs[i]["log_std"],
                        "true": {"friction": pairs[i]["true"], "mass": o["mass"], "com_x": float(com[0]), "com_y": float(com[1])}})
    return out


def the_box(folder, plan, k):
    """Box k of a plan; -1 is the negative control, whose true numbers are the default."""
    if plan.stage == "dev":
        return dev_boxes(plan.boxes)[k]
    return CONTROL if k < 0 else folder.read("boxes.json")[k + (0 if plan.stage == "pilot" else PILOT_BOXES)]


def dev_boxes(n):
    """Made-up boxes for `dev`: a shop box's size, weight & friction from the same ranges, none of them real."""
    rng, out = np.random.default_rng([3015]), []
    for size in st.start_sizes(rng)[:n]:
        com = COM_STD * rng.standard_normal(2) * size[:2]
        out.append({"size": list(size), "true": {"friction": float(np.exp(rng.uniform(*np.log((0.12, 0.5))))),
                                                 "mass": float(np.exp(rng.uniform(*np.log((0.1, 1.5))))), "com_x": float(com[0]), "com_y": float(com[1])}})
    return out


def targets(plan, box):
    return st.targets(plan.targets, np.random.default_rng([3011, STREAM[plan.stage], box + 1]))


def train_seed(plan, seed, retry=False):
    return STREAM[plan.stage] * 1000 + seed + (500 if retry else 0)


def other_box(box):
    return box ^ 1


# --- files ----------------------------------------------------------------------------------------------------
class Folder:
    """data/c30, or a test's own folder."""

    def __init__(self, root):
        self.root, self.whole = str(root), {}

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def write(self, name, value):
        for path in [self.path(name)] + ([self.path(name + ".copy")] if name in TWICE else []):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            part = f"{path}.{os.getpid()}.part"
            with open(part, "wb") as f:
                if name.endswith(".pt"):
                    torch.save(value, f)
                else:
                    f.write(json.dumps(value, indent=1).encode())
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, path)

    def load(self, path):
        if ".pt" in os.path.basename(path):
            return torch.load(path, weights_only=True)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def read(self, name):
        try:
            return self.load(self.path(name))
        except Exception:
            if name in TWICE and os.path.exists(self.path(name + ".copy")):
                return self.load(self.path(name + ".copy"))
            raise

    def has(self, name):
        """Is it there & whole? A file cut short does not load: JSON lacks its last bracket, .pt its index."""
        try:
            now = os.stat(self.path(name))
        except OSError:
            now = None
        if now is None and name not in TWICE:
            return False
        key = now and (now.st_mtime_ns, now.st_size)
        if key is None or self.whole.get(name) != key:
            try:
                self.read(name)
            except Exception:
                return False
            self.whole[name] = key
        return True

    def damaged(self, name):
        """There in some form, but neither copy can be read."""
        return any(os.path.exists(self.path(n)) for n in (name, name + ".copy")) and not self.has(name)


# --- jobs -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Job:
    """One process's work & the file that proves it is done. what: start, record, train or score."""
    what: str
    seed: int = 0
    arm: str = ""
    box: int = 0
    engine: str = ""
    retry: bool = False
    swapped: bool = False         # arm 4 reads another box's test pushes (gate 5)
    option: str = ""              # dev only: a key of OPTIONS

    def file(self, plan):
        if self.what == "start":
            return f"{plan.stage}/start/s{self.seed}{'_retry' if self.retry else ''}{'_' * bool(self.option)}{self.option.replace(' ', '-')}.pt"
        if self.what == "record":
            return f"{plan.stage}/record/{self.engine}_b{self.box}.json"
        name = f"arm{self.arm}" + (f"_{plan.long // 1000}k" if self.arm in LONG else "") + f"_s{self.seed}_b{self.box}"
        return f"{plan.stage}/train/{name}.pt" if self.what == "train" else \
            f"{plan.stage}/score/{name}_{self.engine}{'_swapped' if self.swapped else ''}.json"


def start_jobs(plan):
    return [Job("start", s) for s in range(plan.seeds)]


def record_jobs(plan):
    """Drake's test pushes are what arms 4 & 5 get. MuJoCo's only test the fit (gate 6)."""
    return [Job("record", box=b, engine=e) for b in range(plan.boxes) for e in (ENGINES if plan.stage == "pilot" else ENGINES[:1])]


def train_jobs(plan):
    jobs = [Job("train", s, a, b) for s in range(plan.seeds) for b in range(plan.boxes) for a in ARMS]
    if plan.stage == "pilot":
        jobs += [Job("train", s, "6w", b) for s in range(plan.seeds) for b in range(plan.boxes)]
        jobs += [Job("train", s, a, -1) for s in range(plan.seeds) for a in ("1", "3")]
    return jobs


def score_jobs(plan):
    jobs = [Job("score", j.seed, j.arm, j.box, e) for j in train_jobs(plan) for e in ENGINES if j.box >= 0 or e == "mujoco"]
    jobs += [Job("score", s, "0", b, e) for s in range(plan.seeds) for b in range(plan.boxes) for e in ENGINES]
    if plan.stage == "pilot":
        jobs += [Job("score", s, "4", b, "drake", swapped=True) for s in range(plan.seeds) for b in range(plan.boxes)]
    return jobs


def practice(plan, arm):
    return plan.long if arm in LONG else plan.short


def spec(folder, plan, job):
    """The worlds an arm practises in: the only thing arms differ in, besides arm 4's films & the amount."""
    box = the_box(folder, plan, job.box)
    size, true, wide = box["size"], box["true"], ["bell", DEFAULT["friction"], FRICTION_LOG_STD]
    around = [0.0, 0.0, COM_STD]
    if job.arm == "1":
        return st.exact(DEFAULT, size)
    if job.arm in ("2", "4"):
        return {"mass": ["even", *FLAT], "friction": wide, "com": around}
    if job.arm == "2b":
        return {"mass": ["bell", math.prod(size) * DENSITY[0], DENSITY[1]], "friction": wide, "com": around}
    if job.arm == "3":
        return {"mass": ["bell", box["guess"], box["log_std"]], "friction": ["bell", box["friction_guess"], box["friction_log_std"]], "com": around}
    if job.arm == "5":
        f = folder.read(Job("record", box=job.box, engine="drake").file(plan))["fit"]
        return {"mass": ["bell", f["mass"], NARROW], "friction": ["bell", f["friction"], NARROW], "com": [f["com_x"] / size[0], f["com_y"] / size[1], 0.02]}
    if job.arm == "6":
        return st.exact(true, size)
    if job.arm == "6w":   # half the boxes too heavy, half too light
        return st.exact({**true, "mass": true["mass"] * 1.5 ** (1 if job.box % 2 else -1)}, size)
    raise ValueError(job.arm)


def starting(folder, plan, seed):
    """The accepted starting policy of a seed."""
    for retry in (False, True):
        name = Job("start", seed, retry=retry).file(plan)
        if folder.has(name) and folder.read(name)["success"] >= plan.start_limit:
            return folder.read(name)
    raise RuntimeError(f"no accepted starting policy for seed {seed}")


def run_job(root, plan, job):
    """In a worker process. Returns None, or what went wrong."""
    folder, name = Folder(root), job.file(plan)
    if folder.has(name):
        return None
    torch.set_num_threads(1)
    try:
        crash_for_a_test(folder, name)
        folder.write(name, {"start": do_start, "record": do_record, "train": do_train, "score": do_score}[job.what](folder, plan, job))
    except Exception:
        return traceback.format_exc()
    return None


def crash_for_a_test(folder, name):
    """C30_TEST_CRASH="part of a file name:times" makes that job fail that many times (tests only)."""
    part, _, times = os.environ.get("C30_TEST_CRASH", "").rpartition(":")
    if part and part in name:
        k = 0
        while folder.has(f"crashes/{k}.json"):
            k += 1
        if k < int(times):
            folder.write(f"crashes/{k}.json", [name])
            raise RuntimeError("crashed on purpose, for a test")


def do_start(folder, plan, job):
    """Many made-up box sizes, one world. Tested on 500 fresh targets, on sizes it has not practised with."""
    default, seed = st.exact(DEFAULT, (1.0, 1.0)), train_seed(plan, job.seed, job.retry)
    more, changed = OPTIONS[job.option]
    made = st.train(None, default, more * plan.start_practice, seed, plan.pushes, checks=plan.checks, check_episodes=plan.check_episodes,
                    settings=replace(st.SETTINGS, **changed))
    sizes = st.start_sizes(np.random.default_rng([3012, seed]))
    each = math.ceil(plan.start_targets / len(sizes))
    hit = [st.score(made["weights"], "mujoco", s, DEFAULT, st.targets(each, np.random.default_rng([3013, seed, i])), seed, plan.pushes)[:, 0]
           < SUCCESS_RADIUS for i, s in enumerate(sizes)]
    return {**made, "success": float(np.mean(hit))}


def do_record(folder, plan, job):
    """The five test pushes in one engine, & the numbers fitted to them. Nothing true is returned."""
    box = the_box(folder, plan, job.box)
    real, model, _ = st.reality(job.engine, box["size"], box["true"])
    seen = st.film(real, model, 1, np.random.default_rng([3014, STREAM[plan.stage], job.box, ENGINES.index(job.engine)]))[0]
    sim = st.BoxSim(box["size"])
    out = {"inputs": st.film_inputs(sim, seen[None])[0].tolist(), "fit": st.fit(sim, replace(test_pushes(sim), seen=seen), job.box)}
    sim.close(), real.close()
    return out


def do_train(folder, plan, job):
    return st.train(the_box(folder, plan, job.box)["size"], spec(folder, plan, job), practice(plan, job.arm), train_seed(plan, job.seed), plan.pushes,
                    starting(folder, plan, job.seed), job.arm == "4", plan.checks, plan.check_episodes, plan.last_episodes, plan.bank)


def do_score(folder, plan, job):
    box, films = the_box(folder, plan, job.box), None
    made = starting(folder, plan, job.seed) if job.arm == "0" else folder.read(Job("train", job.seed, job.arm, job.box).file(plan))
    if job.arm == "4":
        source = other_box(job.box) if job.swapped else job.box
        films = np.array(folder.read(Job("record", box=source, engine="drake").file(plan))["inputs"], np.float32)
    return st.score(made["weights"], job.engine, box["size"], box["true"], targets(plan, job.box),
                    STREAM[plan.stage] * 1000 + job.box + 1, plan.pushes, plan.extra, films).tolist()


# --- running jobs -----------------------------------------------------------------------------------------------
class Stopped(Exception):
    """A gate or the budget said no. An ending by the rules, not a crash."""


class Failed(Exception):
    pass


def this_machine():
    return platform.node()


class Runner:
    def __init__(self, root, cores, dollars_per_hour, max_hours, pilot=PILOT, full=FULL, tests=TESTS):
        self.folder, self.cores, self.price, self.max_hours, self.tests = Folder(root), cores, dollars_per_hour, max_hours, tests
        self.pilot_plan, self.full_plan = pilot, full
        os.makedirs(root, exist_ok=True)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"  # the job processes inherit it: one thread each
        self.ledger, self.began = [], None

    # --- hours & dollars ---
    def open_ledger(self):
        """Continue the list of machines. If it is damaged or gone while results exist, nobody knows what was spent: stop."""
        if self.folder.has("spent.json"):
            self.ledger = self.folder.read("spent.json")
        elif self.folder.damaged("spent.json") or os.path.exists(self.folder.path("pilot")):
            raise Failed("spent.json is lost or damaged, so the hours already paid are unknown. Write it by hand: "
                         '[{"machine": "earlier", "dollars per hour": 2.55, "hours": 1.5}]')
        last = self.ledger[-1] if self.ledger else None
        if not last or last["machine"] != this_machine() or last["dollars per hour"] != self.price:
            new = not any(m["machine"] == this_machine() for m in self.ledger)
            self.ledger.append({"machine": this_machine(), "dollars per hour": self.price, "hours": NEW_MACHINE_HOURS if new else 0.0})
        self.before, self.began = self.ledger[-1]["hours"], time.time()
        self.keep_ledger()

    def keep_ledger(self):
        if self.began is not None:
            self.ledger[-1]["hours"] = self.before + (time.time() - self.began) / 3600
            self.folder.write("spent.json", self.ledger)

    def spent(self):
        """(hours, dollars) on all machines so far."""
        self.ledger[-1]["hours"] = self.before + (time.time() - self.began) / 3600
        return sum(m["hours"] for m in self.ledger), sum(m["hours"] * m["dollars per hour"] for m in self.ledger)

    def fits(self, more):
        hours, dollars = self.spent()
        return hours + more <= self.max_hours and dollars + more * self.price <= LIMITS["dollars"]

    def money(self, more=0.0):
        hours, dollars = self.spent()
        return f"{hours:.2f} h & ${dollars:.2f} spent" + (f", {more:.1f} h & ${more * self.price:.2f} to come" if more else "") + \
            f"; limits {self.max_hours:g} h & ${LIMITS['dollars']:g}"

    def make_room(self, hours, what):
        if not self.fits(hours):
            raise Stopped(f"STOPPED by gate 8: {what} does not fit: {self.money(hours)}")

    def status(self, line):
        with open(self.folder.path("status.txt"), "a", encoding="utf-8") as f:
            f.write(line.replace("\n", " ") + "\n")
        print(line, flush=True)

    # --- jobs ---
    def left(self, plan, jobs):
        return [j for j in jobs if not self.folder.has(j.file(plan))]

    def do(self, plan, jobs, label):
        """All jobs that aren't done yet, the longest first. A job that crashes is tried once more."""
        todo = sorted(self.left(plan, jobs), key=lambda j: -seconds(plan, j, self.rates()))
        self.status(f"{plan.stage} {label}: {len(todo)} of {len(jobs)} jobs to do; {self.money()}")
        for attempt in (1, 2):
            crashed = self.attempt(plan, todo)
            if not crashed:
                break
            with open(self.folder.path("failures.txt"), "a", encoding="utf-8") as f:
                f.writelines(f"--- {job.file(plan)}, try {attempt}\n{why}\n" for job, why in crashed)
            if attempt == 2:
                raise Failed(f"{len(crashed)} jobs crashed twice, first {crashed[0][0].file(plan)}; see failures.txt")
            todo = [job for job, _ in crashed]
        missing = self.left(plan, jobs)
        if missing:
            raise Failed(f"{len(missing)} results are missing, first {missing[0].file(plan)}")

    def pool(self):
        # "spawn": a forked copy of a process that has used torch can hang.
        return ProcessPoolExecutor(self.cores, mp_context=multiprocessing.get_context("spawn"))

    def attempt(self, plan, jobs):
        """Runs the jobs; returns the crashed ones as (job, reason). Out of time or money: kills what runs & stops."""
        if not jobs:
            return []
        crashed, pool = [], self.pool()
        futures = {pool.submit(run_job, self.folder.root, plan, j): j for j in jobs}
        waiting = set(futures)
        while waiting:
            done, waiting = wait(waiting, timeout=20, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    why = future.result()
                except BrokenProcessPool:  # a process was killed, most likely for lack of memory; nobody knows whose
                    why = "the process pool broke"
                if why:
                    crashed.append((futures[future], why))
            self.keep_ledger()
            if waiting and not self.fits(0.0):
                running = list(pool._processes.values())
                pool.shutdown(wait=False, cancel_futures=True)
                for p in running:
                    p.terminate()
                raise Stopped(f"STOPPED by gate 8: out of time or money: {self.money()}")
        pool.shutdown()
        return [(j, why) for j, why in crashed if not self.folder.has(j.file(plan))]

    # --- before anything: tests & speeds, once per machine ---
    def on_this_machine(self, name):
        """A machine's own record, or None if it is another machine's."""
        found = self.folder.read(name) if self.folder.has(name) else {}
        return found if found.get("machine") == this_machine() and found.get("cores") == self.cores else None

    def test(self):
        """C30's own tests on this machine. A skipped test counts as failed: it has shown nothing."""
        if not self.tests or self.on_this_machine("tests.json"):
            return
        out = self.folder.path("tests.xml")
        if os.path.exists(out):
            os.remove(out)
        ran = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={out}", *self.tests],
                             cwd=HERE, capture_output=True, text=True)
        with open(self.folder.path("tests.txt"), "w", encoding="utf-8") as f:
            f.write(ran.stdout + ran.stderr)
        if not os.path.exists(out):
            raise Failed("the tests did not start; see tests.txt")
        suites = list(ElementTree.parse(out).getroot().iter("testsuite"))
        n = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
        self.status("tests: " + ", ".join(f"{v} {k}" for k, v in n.items()))
        if ran.returncode or not n["tests"] or n["failures"] or n["errors"] or n["skipped"]:
            raise Failed(f"the tests must all run & pass on this machine first ({n}); see tests.txt")
        self.folder.write("tests.json", {"machine": this_machine(), "cores": self.cores, **n})

    def speed(self):
        if not self.on_this_machine("speed.json"):
            with self.pool() as pool:   # all cores at once, as in the run
                found = list(pool.map(speeds, [self.pilot_plan.pushes] * self.cores))
            self.folder.write("speed.json", {"machine": this_machine(), "cores": self.cores,
                                             "ms": {k: float(np.mean([f[k] for f in found])) for k in found[0]}})
        self.status(f"speed on {self.cores} cores, ms: " + ", ".join(f"{k} {v:.2f}" for k, v in self.rates().items()))

    def rates(self):
        return self.folder.read("speed.json")["ms"]

    def estimate(self, plan):
        """Hours from now for what a plan still lacks, with MARGIN."""
        steps = (start_jobs(plan), record_jobs(plan), train_jobs(plan), score_jobs(plan))
        return MARGIN * sum(finish_hours([seconds(plan, j, self.rates()) for j in self.left(plan, step)], self.cores) for step in steps)

    # --- unscored: is the learner good enough? ---
    def dev(self, plan=None):
        """Starting policies as planned & with each option, 3 seeds each; then arms 4 & 5 as planned on 4 made-up
        boxes. Seeds & boxes are nobody else's. It decides nothing by itself & touches no box of the experiment."""
        plan = plan or DEV
        self.speed()
        self.do(plan, start_jobs(plan), "starting policies as planned")
        self.report_dev(plan)
        rest = [Job("start", s, option=o) for o in OPTIONS if o for s in range(plan.seeds)]
        self.do(plan, record_jobs(plan), "test pushes & fits")
        self.do(plan, rest + [Job("train", s, a, b) for a in "45" for s in range(plan.seeds) for b in range(plan.boxes)], "options & arms 4 & 5")
        self.report_dev(plan)

    def report_dev(self, plan):
        curve = lambda jobs: np.array([[c for _, c in self.folder.read(j.file(plan))["curve"]] for j in jobs])  # noqa: E731
        text = ["| starting policy | pushes | % on 500 fresh targets, by seed | mean curve, % | minutes |", "|---|---|---|---|---|"]
        for o, (more, _) in OPTIONS.items():
            jobs = [Job("start", s, option=o) for s in range(plan.seeds)]
            if not self.left(plan, jobs):
                found = [self.folder.read(j.file(plan)) for j in jobs]
                text.append(f"| {o or 'as planned'} | {more * plan.start_practice:,} | {', '.join(f'{100 * f['success']:.0f}' for f in found)} | "
                            f"{' '.join(f'{100 * c:.0f}' for c in curve(jobs).mean(0))} | {np.mean([f['seconds'] for f in found]) / 60:.0f} |")
        for a in "45":
            jobs = [Job("train", s, a, b) for s in range(plan.seeds) for b in range(plan.boxes)]
            if not self.left(plan, jobs):
                c = curve(jobs)
                text.append(f"| then arm {a}, {plan.boxes} made-up boxes | {practice(plan, a):,} | in practice: last two checks minus the two before "
                            f"{100 * (c[:, -2:].mean() - c[:, -4:-2].mean()):+.1f} points | {' '.join(f'{100 * x:.0f}' for x in c.mean(0))} | |")
        with open(self.folder.path("dev.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(text) + "\n")
        for line in text:
            self.status(line)

    # --- stages ---
    def stage(self, plan):
        hours = self.estimate(plan)
        self.status(f"{plan.stage}, {plan.boxes} boxes, {plan.pushes} pushes: {self.money(hours)}")
        self.make_room(hours, f"the {plan.stage}")
        self.do(plan, start_jobs(plan), "starting policies")
        weak = [s for s in range(plan.seeds) if self.folder.read(Job("start", s).file(plan))["success"] < plan.start_limit]
        if weak:
            again = [Job("start", s, retry=True) for s in weak]
            self.do(plan, again, "starting policies, second try")
            got = {j.seed: round(100 * self.folder.read(j.file(plan))["success"]) for j in again}
            if min(got.values()) < 100 * plan.start_limit:
                raise Stopped(f"STOPPED by gate 0: starting policies of the {plan.stage}, second try, % by seed: {got}, limit >= {100 * plan.start_limit:.0f}")
        self.do(plan, record_jobs(plan), "test pushes & fits")
        self.do(plan, train_jobs(plan), "trainings")
        self.do(plan, score_jobs(plan), "scores")

    def pilot(self):
        self.make_room(self.estimate(self.pilot_plan) + self.estimate(self.full_plan), "pilot & full run together")
        self.stage(self.pilot_plan)
        self.status("pilot done")

    def gates(self):
        plan = self.pilot_plan
        found = compute_gates(self.folder, plan)
        others = all(g["pass"] for n, g in found.items() if n != "4")
        if others and not found["4"]["pass"] and found["4"]["only long arms"]:
            longer = replace(plan, long=2 * plan.long)
            if self.fits(self.estimate(longer) + self.estimate(replace(self.full_plan, long=longer.long))):
                self.status(f"gate 4: arms {', '.join(LONG)} were still learning; all four get {longer.long:,} pushes, once")
                plan = longer
                self.do(plan, train_jobs(plan), "doubled practice")
                self.do(plan, score_jobs(plan), "scores after doubled practice")
                found = compute_gates(self.folder, plan)
        # From here on only the spreads of the differences & the price count, never which arm is ahead.
        gaps = {name: difference(self.folder, plan, a, b, "drake") for name, a, b in (("A", "3", "2"), ("B", "5", "4"))}
        full, sizes = self.size(gaps, replace(self.full_plan, long=plan.long))
        width = lambda p: max(half_width(g, p) for g in gaps.values())  # noqa: E731
        hours = self.estimate(full)
        found["7"] = {"what": f"the wider predicted half-width of the two comparisons with {full.boxes} boxes, points", "value": round(width(full), 1),
                      "seeds": full.seeds, "limit": f"<= {LIMITS['half-width']}", "pass": bool(width(full) <= LIMITS["half-width"])}
        found["8"] = {"what": "pilot & full run together", "value": self.money(hours), "limit": f"<= ${LIMITS['dollars']:g}", "pass": bool(self.fits(hours))}
        self.folder.write("gates.json", {"sizes": sizes, "gates": found, "all pass": all(g["pass"] for g in found.values()), "full plan": asdict(full), "pilot plan": asdict(plan)})
        for s in sizes:
            self.status("size: {boxes} boxes, {seeds} seeds: A ±{A}, B ±{B} points, ${dollars}, {hours} h, {fits}".format(
                **{**s, "fits": "fits" if s["fits"] else "does not fit"}))
        for n, g in found.items():
            self.status(f"gate {n} {'passed' if g['pass'] else 'FAILED'}: {g['what']}: {g['value']} (limit {g['limit']})")
        for n, g in found.items():
            if not g["pass"]:
                raise Stopped(f"STOPPED by gate {n}: {g['what']}: {g['value']}, limit {g['limit']}")

    def size(self, gaps, plan):
        """(the full run's plan, the table of sizes). The cheapest size of the table that predicts at most ±7 points for
        A & B & fits the money; if there is none, the first rule: 64 boxes & 3 seeds, 8 boxes more until ±9."""
        width = lambda p: max(half_width(g, p) for g in gaps.values())  # noqa: E731
        table, good = [], []
        for boxes_, seeds in ((b, s) for b in TABLE_BOXES for s in TABLE_SEEDS):
            p = replace(plan, boxes=boxes_, seeds=seeds)
            hours = self.estimate(p)
            table.append({"boxes": boxes_, "seeds": seeds, **{n: round(half_width(g, p), 1) for n, g in gaps.items()},
                          "hours": round(hours, 1), "dollars": round(hours * self.price, 2), "fits": self.fits(hours)})
            if self.fits(hours) and width(p) <= LIMITS["wanted half-width"]:
                good.append((hours, p))
        if good:
            return min(good, key=lambda x: x[0])[1], table
        while width(plan) > LIMITS["half-width"] and plan.boxes + 8 <= MAX_BOXES and self.fits(self.estimate(replace(plan, boxes=plan.boxes + 8))):
            plan = replace(plan, boxes=plan.boxes + 8)
        return plan, table

    def passed(self):
        if self.folder.damaged("gates.json"):
            raise Failed("both copies of gates.json are damaged; take them from an earlier copy of the folder")
        return self.folder.has("gates.json") and self.folder.read("gates.json")["all pass"]

    def full(self):
        """Refuses unless the gates' own file says that all of them passed."""
        if not self.passed():
            raise Failed("the full run needs a gates.json in which every gate passed")
        self.stage(Plan(**self.folder.read("gates.json")["full plan"]))
        self.status("full done")

    def report(self):
        text = write_report(self.folder, Plan(**self.folder.read("gates.json")["full plan"]))
        with open(self.folder.path("report.md"), "w", encoding="utf-8") as f:
            f.write(text)
        print(text)

    def auto(self):
        if not self.folder.has("boxes.json"):
            raise Failed("boxes.json is missing or damaged: run `prepare` where data/b8 is, & copy it here")
        self.test()
        self.speed()
        if not self.passed():
            self.pilot()
            self.gates()
        self.full()
        self.report()


# --- what a job costs ---------------------------------------------------------------------------------------------
def speeds(pushes):
    """ms per practice push, learning included, by kind of arm; per Drake shove; & seconds for one fit. One process."""
    size, one = (0.2, 0.14, 0.07), st.exact(DEFAULT, (0.2, 0.14))
    many = {"mass": ["even", *FLAT], "friction": ["bell", DEFAULT["friction"], FRICTION_LOG_STD], "com": [0.0, 0.0, COM_STD]}
    out, n = {}, 6 * st.SETTINGS.episodes * pushes
    for name, spec_, films in (("one", one, False), ("many", many, False), ("films", many, True)):
        made = st.train(size, spec_, n, 0, pushes, None, films, checks=1, check_episodes=1, bank_size=64)
        out[name] = 1e3 * made["seconds"] / n
    drake, _, _ = st.reality("drake", size, DEFAULT)
    push, clock = test_pushes(st.BoxSim(size)), time.perf_counter()
    for _ in range(4):
        drake.push(None, np.tile(drake.start, (5, 1)), push.pusher_xy, push.force_xy)
    out["drake"] = 1e3 * (time.perf_counter() - clock) / 20
    sim = st.BoxSim(size)
    seen = st.film(sim, sim.model_with(DEFAULT), 1, np.random.default_rng(0))[0]
    clock = time.perf_counter()
    st.fit(sim, replace(push, seen=seen), 0)
    out["fit"] = 1e3 * (time.perf_counter() - clock)
    return out


def seconds(plan, job, ms):
    """One process's seconds for a job, from the measured speeds."""
    if job.what == "record":
        return (ms["fit"] + 5 * ms[job.engine if job.engine == "drake" else "one"]) / 1e3 + 3
    if job.what == "score":
        return plan.targets * (plan.pushes + plan.extra) * ms["drake" if job.engine == "drake" else "one"] / 1e3 + 3
    if job.what == "start":
        return (OPTIONS[job.option][0] * plan.start_practice + (plan.checks * plan.check_episodes + plan.start_targets) * plan.pushes) * ms["many"] / 1e3 + 5
    kind = "films" if job.arm == "4" else "many" if job.arm in (*LONG, "5") else "one"
    checks = plan.pushes * ((plan.checks - 4) * plan.check_episodes + 4 * plan.last_episodes)
    return (practice(plan, job.arm) + checks + (5 * plan.bank if job.arm == "4" else 0)) * ms[kind] / 1e3 + 5


def finish_hours(jobs, processes):
    """When the last job ends if each free process takes the longest job left."""
    busy = [0.0] * processes
    for t in sorted(jobs, reverse=True):
        heapq.heapreplace(busy, busy[0] + t)
    return max(busy) / 3600


# --- numbers from the files ---------------------------------------------------------------------------------------
def distances(folder, plan, arm, engine, swapped=False, rows=None):
    """m, [boxes, seeds, targets, 1 + extra]. The control box is never in it."""
    return np.array([[folder.read(Job("score", s, arm, b, engine, swapped=swapped).file(plan)) for s in range(plan.seeds)]
                     for b in (range(plan.boxes) if rows is None else rows)])


def successes(folder, plan, arm, engine, swapped=False, rows=None, tries=0):
    return (distances(folder, plan, arm, engine, swapped, rows)[..., tries] < SUCCESS_RADIUS).mean(-1)


def difference(folder, plan, first, second, engine):
    return successes(folder, plan, first, engine) - successes(folder, plan, second, engine)


def half_width(gap, plan):
    """Predicted half-width of the 95% interval of the mean of `gap` [boxes, seeds], in points, with the plan's boxes & seeds."""
    sp, ss = (gap.mean(axis).std(ddof=1) if gap.shape[axis - 1] > 1 else 0.0 for axis in (1, 0))
    return float(100 * 1.96 * math.sqrt(sp ** 2 / plan.boxes + ss ** 2 / plan.seeds))


def points(x):
    return round(100 * float(x), 1)


def compute_gates(folder, plan):
    """Gates 1 to 6 & the control, each {what, value, limit, pass}. A missing number (nan) fails."""
    out = {}

    def gate(n, what, value, limit, ok, **more):
        out[n] = {"what": what, "value": value, "limit": limit, "pass": bool(ok), **more}
    mean = lambda a, b=None: points((difference(folder, plan, a, b, "drake") if b else successes(folder, plan, a, "drake")).mean())  # noqa: E731
    v = mean("6")
    gate("1", "ceiling: arm 6's success in Drake, %", v, f">= {LIMITS['ceiling']}", v >= LIMITS["ceiling"])
    v = mean("6", "6w")
    gate("2", "weight matters: points arm 6 loses with weight 1.5x off", v, f">= {LIMITS['weight']}", v >= LIMITS["weight"])
    v = mean("6", "2")
    gate("3", "room: arm 6 minus arm 2 in Drake, points", v, f">= {LIMITS['room']}", v >= LIMITS["room"])
    gains = {}
    for arm in ARMS:
        curve = np.array([[c for _, c in folder.read(Job("train", s, arm, b).file(plan))["curve"]] for s in range(plan.seeds) for b in range(plan.boxes)]).mean(0)
        gains[arm] = points(curve[-2:].mean() - curve[-4:-2].mean())
    steep = [a for a, g in gains.items() if not g <= LIMITS["last fifth"]]
    gate("4", "flat curves: points gained, last two checks against the two before, by arm", gains, f"<= {LIMITS['last fifth']} each", not steep,
         **{"only long arms": bool(steep) and set(steep) <= set(LONG)})
    v = points((successes(folder, plan, "4", "drake") - successes(folder, plan, "4", "drake", swapped=True)).mean())
    gate("5", "arm 4 uses the test pushes: points lost with another box's", v, f">= {LIMITS['reads']}", v >= LIMITS["reads"])
    good = 0
    for b in range(plan.boxes):
        f, true = folder.read(Job("record", box=b, engine="mujoco").file(plan))["fit"], the_box(folder, plan, b)["true"]
        good += max(abs(f["mass"] / true["mass"] - 1), abs(f["mass"] * f["friction"] / true["mass"] / true["friction"] - 1)) <= LIMITS["fit"]
    need = math.ceil(LIMITS["good fits"] * plan.boxes)
    gate("6", "the fit works: boxes with weight & weight x friction within 15%, MuJoCo", int(good), f">= {need} of {plan.boxes}", good >= need)
    v = points((successes(folder, plan, "3", "mujoco", rows=[-1]) - successes(folder, plan, "1", "mujoco", rows=[-1])).mean())
    gate("control", "made-up box whose numbers are the default: arm 3 minus arm 1, points", v, f"<= {LIMITS['control']}", v <= LIMITS["control"])
    return out


# --- the report ---------------------------------------------------------------------------------------------------
def compare(gap):
    """(mean, low, high) in points, 95%, boxes & seeds drawn anew together."""
    low, high = both(gap, 0.95)
    return tuple(100 * float(x) for x in (gap.mean(), low, high))


BEATS, WORSE, SAME, NOT_SHOWN = "is better", "is worse", "no difference that matters", "not shown"


def verdict(mean, low, high):
    """The table under "Two comparisons" in the rules, points."""
    if low > 0 and mean >= 5:
        return BEATS
    if high < 0 and mean <= -5:
        return WORSE
    return SAME if low >= -10 and high <= 10 else NOT_SHOWN


def advice(a, a_beats_2b, b, arm5_works):
    """The rules' table "What each outcome says about buying an arm": (from A, from B)."""
    if a == BEATS:
        first = ("The claim without test pushes holds, in search's best case. Go on towards an arm, with a test that uses no test pushes."
                 if a_beats_2b else "A weight guess helps, but a size & a typical density would have done. An arm would not show what search is worth.")
    elif a == NOT_SHOWN:
        first = "No decision from this comparison."
    else:
        first = "Search alone adds nothing over randomizing. The claim must rest on test pushes; don't buy an arm for the claim without them."
    if b == WORSE or not arm5_works:
        second = "Don't buy an arm. Improve the method first."
    elif b == BEATS:
        second = "Go on towards an arm with test pushes."
    elif b == SAME:
        second = 'Go on towards an arm with test pushes, but the claim is only "as good as randomization that sees the test pushes".'
    else:
        second = "No decision from this comparison."
    return first, second


def show(numbers):
    return "{:+.1f} points [{:+.1f}, {:+.1f}]".format(*numbers)


REPORTED = {("4", "2"): "what test pushes add to randomizing", ("5", "3"): "what test pushes add to searching", ("5", "1"): "",
            ("5", "0"): "", ("3", "1"): "", ("3", "6"): "", ("6", "2"): ""}


def settle(gap, plan):
    """How large a run would give an interval of +-5 points, by the spreads just seen."""
    for k in range(1, 41):
        bigger = replace(plan, stage="settle", boxes=plan.boxes * k, seeds=plan.seeds * max(1, round(k / 2)))
        if half_width(gap, bigger) <= 5:
            return f"To settle it (±5 points): about {bigger.boxes} boxes & {bigger.seeds} seeds."
    return "Even 40 times as many boxes would not give ±5 points."


def write_report(folder, plan):
    text = [f"# C30: results ({plan.boxes} boxes, {plan.seeds} seeds, {plan.targets} targets per policy, {plan.pushes} push{'es' * (plan.pushes > 1)})", ""]
    says = {}
    for engine in ENGINES:
        gap = {(a, b): compare(difference(folder, plan, a, b, engine)) for a, b in
               (("3", "2"), ("3", "2b"), ("5", "4"), *REPORTED)}
        a, b = verdict(*gap["3", "2"]), verdict(*gap["5", "4"])
        says[engine] = a, b, gap
        text += [f"## {'Drake, the headline' if engine == 'drake' else 'MuJoCo with the true numbers (report only)'}", "",
                 f"**A. Search only minus randomized: {show(gap['3', '2'])}: {a}; & search only minus randomized that knows the size: {show(gap['3', '2b'])}.**", "",
                 f"**B. Calibrated minus randomized + test pushes: {show(gap['5', '4'])}: {b}.**", "",
                 "| arm | within 2 cm, % | median miss, cm |" + "".join(f" with {k} more push{'es' * (k > 1)}, % |" for k in range(1, plan.extra + 1)),
                 "|---|---|---|" + "---|" * plan.extra]
        for arm in ("0", *ARMS):
            d = distances(folder, plan, arm, engine)
            text.append(f"| {NAMES[arm]} | {100 * (d[..., 0] < SUCCESS_RADIUS).mean():.1f} | {100 * np.median(d[..., 0]):.1f} |"
                        + "".join(f" {100 * (d[..., k] < SUCCESS_RADIUS).mean():.1f} |" for k in range(1, plan.extra + 1)))
        text += ["", "Reported, deciding nothing:", ""] + [f"- Arm {x} minus arm {y}{f', {why}' * bool(why)}: {show(gap[x, y])}." for (x, y), why in REPORTED.items()]
        off = np.array([abs(math.log(o["guess"] / o["true"]["mass"])) for o in (the_box(folder, plan, k) for k in range(plan.boxes))])
        by, close = difference(folder, plan, "3", "2", engine).mean(1), off < math.log(1.5)
        text += ["- A by how good Part B's weight guess was: " + "; ".join(
            f"{name} ({m.sum()} boxes) {100 * by[m].mean():+.1f}" for name, m in (("within 1.5x", close), ("further off", ~close)) if m.any()) + ".", ""]
    a, b, gap = says["drake"]
    works = all(gap["5", k][0] >= 10 and gap["5", k][1] > 0 for k in "01")
    first, second = advice(a, gap["3", "2b"][1] > 0, b, works)
    text += ["## What this says about buying an arm (from Drake)", "", f"- Without test pushes: {first}", f"- With test pushes: {second}",
             "- No outcome is a reason to buy an arm by itself: C28 must first show that a real arm's shove depends on weight.",
             "- Search's best case: the layer is assumed to recognise both materials. Weights are Amazon's listed ones; frictions are borrowed from other objects.", ""]
    for name, said, pair in (("A", a, ("3", "2")), ("B", b, ("5", "4"))):
        if said == NOT_SHOWN:
            text += [f"{name} is not shown. {settle(difference(folder, plan, *pair, 'drake'), plan)}", ""]
    return "\n".join(text)


# --- the command ----------------------------------------------------------------------------------------------------
def finish(runner, stage="auto"):
    """Runs a stage; whatever happens, the status file ends in one clear line. Returns the exit code."""
    try:
        runner.open_ledger()
        runner.status(f"{stage} on {this_machine()}, {runner.cores} cores, ${runner.price:g} an hour; {runner.money()}")
        getattr(runner, stage)()
    except Stopped as stop:
        runner.status(str(stop))
        return 2
    except (Exception, KeyboardInterrupt) as e:
        with open(runner.folder.path("failures.txt"), "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        runner.status(f"FAILED: {e}" if isinstance(e, Failed) else f"FAILED: {type(e).__name__}: {e}")
        return 1
    finally:
        runner.keep_ledger()
    runner.status(f"done {'report' if stage == 'auto' else stage}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("prepare", "auto", "dev"))
    p.add_argument("--max-hours", type=float, help="for the whole run, on all machines together")
    p.add_argument("--cores", type=int, help="processes at once")
    p.add_argument("--dollars-per-hour", type=float, help="this machine's price")
    p.add_argument("--folder", help="data/c30, or data/c30_dev for dev")
    a = p.parse_args(argv)
    a.folder = a.folder or os.path.join("data", "c30_dev" if a.stage == "dev" else "c30")
    if a.stage == "prepare":
        Folder(a.folder).write("boxes.json", make_boxes(boxes(), friction_pairs()))
        return
    if not (a.max_hours and a.cores and a.dollars_per_hour):
        p.error("this needs --max-hours, --cores & --dollars-per-hour")
    raise SystemExit(finish(Runner(a.folder, a.cores, a.dollars_per_hour, a.max_hours), a.stage))


if __name__ == "__main__":
    main()
