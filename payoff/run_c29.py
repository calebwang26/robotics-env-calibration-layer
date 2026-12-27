"""C29, step 2: the whole experiment of docs/c29_rules.md as one unattended command.

    uv run --group slide python -m payoff.run_c29 auto --cores 32 --dollars-per-hour 0.50 --max-hours 60

    auto     tests on this machine -> speed check -> estimate -> pilot -> gates -> (only if all pass) full run -> report
    pilot, gates, full, report    one stage; each refuses to start if what it needs is missing

Everything is written to data/c29/ (not in git), one file per finished job, each in one move, so a
run that was stopped goes on where it was: the same command again. Nothing is ever done twice. The machine
may vanish: copy the folder to a new one & give the same command. A file that is cut short counts as missing.
Hours & dollars of earlier machines are kept in spent.json & count.

    status.txt      what is happening, line by line. `auto` always ends in `done report`, `STOPPED by
                    gate N: ...` or `FAILED: ...`; whoever watches the machine can shut it down then.
                    Gate 0 is the starting policies' 80%; gate 6 is the cost, --max-hours & the $100 included
    gates.json      each gate's value, limit & pass or fail
    failures.txt    every job that crashed. A job gets one more try, then the run stops

How it is built: a `Plan` holds all sizes; start_jobs, record_jobs, train_jobs & score_jobs turn it into
`Job`s, in that order, since each step needs the files of the one before; `Runner.do` hands them to one
process each. The learner & the two engines are step 1's (payoff/slide_*.py).
"""

import argparse
import json
import math
import multiprocessing
import os
import socket
import subprocess
import sys
import time
import traceback
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
from xml.etree import ElementTree

import numpy as np
import torch

from payoff.bench_c18 import both
from payoff.bench_c29 import CORES, DOLLARS_PER_HOUR, SETUP_HOURS, speeds  # the first two: only for REFERENCE
from payoff.slide_env import FRAMES, GUESS, STEPS, SUCCESS_RADIUS, TEST_PUSHES, MujocoSlide, film
from payoff.slide_train import (FILM_EVERY, FIRST_FILMS, FIT_WORLDS, NARROW, SPREAD, UPDATES_PER_STEP, Agent, Worlds,
                                film_numbers, fit, score, train)

REALITIES = ("mujoco", "drake")
# The gates' limits, from the rules. No option changes them.
LIMITS = {"ceiling": 70, "room": 20, "last fifth": 3, "reads": 10, "fit": 0.10, "good fits": 7 / 8, "dollars": 60.0,
          "half-width": 7}
NO_STOP = ("3, arm 6", "3, arm 7")  # checks that are reported but can't stop the run
TOTAL_CAP = 100.0        # dollars: setup, speed check, pilot & full run together
# The machine the sizes were agreed for: 64 cores at $2.55 an hour. More pucks or practice must fit $60 there too, so
# that a cheaper machine makes the run cheaper, not bigger.
REFERENCE = (CORES, DOLLARS_PER_HOUR)
MARGIN = 1.2             # on every estimate made from speeds measured on the same machine
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = tuple(os.path.join(HERE, "tests", f) for f in ("test_c29.py", "test_run_c29.py"))
ERROR = (1.35, 1.6)      # how far off the first guess is, as a factor

# Arm 7, search only: how far off Part B's guess is, & the spread it states. Log scale; from RESULTS.md, see
# "Arm 7" in the rules. friction: guess / default = (true / default)^0.29 x error; mass: guess = true x error.
SEARCH = {"friction follows": 0.29, "friction error": 0.36, "mass error": 0.51}
SEARCH_SPREAD = {"friction": ("bell", 0.54), "mass": ("bell", 0.70), "contact": ("even", SPREAD["contact"])}


@dataclass(frozen=True)
class Plan:
    """All sizes. `stage` also picks the random streams, so pilot & full run share nothing."""
    stage: str = "pilot"
    pucks: int = 8                   # without the control; a multiple of 4
    seeds: int = 3
    start_steps: int = 200_000
    steps: int = 150_000             # B
    long: int = 4                    # the longer run of arms 2 & 3, in B
    long3: int = 4                   # arm 3's; 8 after gate 3 has doubled it
    ceiling_flat: bool = True        # else the report calls arm 6 "at least this high"
    long7: int = 1                   # arm 7's practice, in B; doubled once if its curves are still rising
    no_search: str = ""              # why the full run goes on without arm 7, if it does
    episodes: int = 200              # test episodes per policy & reality
    start_episodes: int = 500
    checks: int = 10                 # points per learning curve
    check_episodes: int = 100        # per point
    last_episodes: int = 500         # per point at the last four, which gate 3 compares
    start_limit: float = 0.80
    fit_worlds: int = FIT_WORLDS
    first_films: int = FIRST_FILMS


PILOT = Plan()
FULL = replace(PILOT, stage="full", pucks=48, seeds=8, last_episodes=100)  # no gate reads its curves
STREAM = {"pilot": 1, "full": 2}     # first number of every random stream


def draw_pucks(plan):
    """The hidden numbers: all four up & down combinations of friction & mass equally often, contact
    softness up & down in turn within each; last the control, which equals the first guess."""
    rng = np.random.default_rng([2910, STREAM[plan.stage]])
    out = []
    for k in range(plan.pucks):
        signs = (1 if k & 1 else -1, 1 if k & 2 else -1, 1 if (k >> 2) & 1 else -1)
        sizes = np.exp(rng.uniform(*np.log(ERROR), 3) * signs)
        out.append({n: float(v * s) for (n, v), s in zip(GUESS.items(), sizes)})
    return [*out, dict(GUESS)]


def search_guess(plan, puck, seed):
    """Arm 7's guess for a puck: a simulated search, as a made-up puck can't be looked up. A new error per puck &
    seed, so that one lucky guess can't decide a puck. Contact softness is never searched: the default."""
    true, z = draw_pucks(plan)[puck], np.random.default_rng([2912, STREAM[plan.stage], puck, seed]).normal(size=2)
    friction = GUESS["friction"] * (true["friction"] / GUESS["friction"]) ** SEARCH["friction follows"]
    return {"friction": float(friction * np.exp(SEARCH["friction error"] * z[0])),
            "mass": float(true["mass"] * np.exp(SEARCH["mass error"] * z[1])), "contact": GUESS["contact"]}


def train_seed(plan, seed, retry=False):
    return STREAM[plan.stage] * 1000 + seed + (500 if retry else 0)


def first_episode(plan, puck):
    """Test episodes of a puck: a block of its own. 90 million on: the starting policies' test."""
    return STREAM[plan.stage] * 100_000_000 + puck * 10_000


def world(reality, numbers):
    if reality == "mujoco":
        return MujocoSlide(**numbers)
    from payoff.slide_drake import DrakeSlide
    return DrakeSlide(numbers["friction"], numbers["mass"])


# --- files ---------------------------------------------------------------------------------------
class Folder:
    """data/c29, or a test's own folder."""

    def __init__(self, root):
        self.root, self.whole = root, set()

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def write(self, name, value):
        """In one move, so a stopped run never leaves half a file."""
        path = self.path(name)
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

    def read(self, name):
        if name.endswith(".pt"):
            return torch.load(self.path(name), weights_only=True)
        with open(self.path(name)) as f:
            return json.load(f)

    def has(self, name):
        """Is the file there & whole? One cut short (a copy that was interrupted) counts as missing."""
        try:
            stat = os.stat(self.path(name))
        except FileNotFoundError:
            return False
        key = (name, stat.st_size, stat.st_mtime_ns)
        if key not in self.whole:
            try:
                if name.endswith(".pt"):  # a zip file with a checksum per part
                    with zipfile.ZipFile(self.path(name)) as z:
                        good = z.testzip() is None
                else:
                    self.read(name)
                    good = True
            except (zipfile.BadZipFile, ValueError, EOFError, OSError):
                good = False
            if not good:
                return False
            self.whole.add(key)
        return True

    # For the two files that must not be lost: a copy next to each, written after it.
    def write_twice(self, name, value):
        self.write(name, value)
        self.write("copy_of_" + name, value)

    def read_twice(self, name):
        """None if neither is there & whole."""
        return next((self.read(n) for n in (name, "copy_of_" + name) if self.has(n)), None)


# --- jobs ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Job:
    """One process's work & the file that proves it is done. what: start, record, train or score.

    arm: "1" to "7". size: a training's length in B. puck: -1 for the arms trained
    once for all pucks. Arm 7 is trained once per puck, for both realities (reality ""). reality: which one the arm was calibrated to (4, 5) or practises in (6), or,
    for a score, the one it is tested in. swapped: arm 3 reads another puck's recordings (gate 4)."""
    what: str
    seed: int = 0
    arm: str = ""
    size: int = 1
    puck: int = -1
    reality: str = ""
    retry: bool = False
    swapped: bool = False

    def file(self, plan):
        if self.what == "record":
            return f"{plan.stage}/record/{self.reality}_p{self.puck}.json"
        if self.what == "start":
            return f"{plan.stage}/start/s{self.seed}{'_retry' if self.retry else ''}.pt"
        name = f"arm{self.arm}x{self.size}_s{self.seed}" if self.arm != "0" else f"arm0_s{self.seed}"
        if self.what == "train":
            return f"{plan.stage}/train/{name}" + (f"_{self.reality or 'both'}_p{self.puck}" if self.puck >= 0 else "") + ".pt"
        return f"{plan.stage}/score/{name}_{self.reality}_p{self.puck}{'_swapped' if self.swapped else ''}.json"

    def steps(self, plan):
        return plan.start_steps if self.what == "start" else self.size * plan.steps


def per_puck(arm):
    return arm in "4567"


def lengths(plan, arm):
    """Which training lengths of an arm exist, in B. Arm 3's middle one is gate 3's."""
    if arm == "2":  # the middle one, if any, is for the comparison with arm 7 at equal practice
        return tuple(sorted({1, plan.long7, plan.long}))
    if arm == "7":
        return (plan.long7,)
    if arm == "3":
        return tuple(sorted({1, plan.long3} | ({plan.long3 // 2, plan.long} if plan.stage == "pilot" else set())))
    return (1,)


def arms(plan):
    return "123456" if plan.no_search else "1234567"


def main_length(plan, arm):
    """The length the comparisons use: the longest."""
    return {"2": plan.long, "3": plan.long3, "7": plan.long7}.get(arm, 1)


def start_jobs(plan):
    return [Job("start", s) for s in range(plan.seeds)]


def record_jobs(plan):
    return [Job("record", puck=p, reality=r) for p in range(plan.pucks + 1) for r in REALITIES]


def train_jobs(plan):
    jobs = [Job("train", s, a, k) for s in range(plan.seeds) for a in "123" for k in lengths(plan, a)]
    if "7" in arms(plan):
        jobs += [Job("train", s, "7", plan.long7, p) for s in range(plan.seeds) for p in range(plan.pucks + 1)]
    return jobs + [Job("train", s, a, 1, p, r) for s in range(plan.seeds) for a in "456" for p in range(plan.pucks + 1) for r in REALITIES]


def score_jobs(plan):
    jobs = []
    for s in range(plan.seeds):
        for p in range(plan.pucks + 1):
            for r in REALITIES:
                jobs += [Job("score", s, "0", 1, p, r)]
                jobs += [Job("score", s, a, k, p, r) for a in arms(plan) for k in lengths(plan, a)]
            if plan.stage == "pilot" and p < plan.pucks:
                jobs.append(Job("score", s, "3", main_length(plan, "3"), p, "mujoco", swapped=True))
    return jobs


def starting(folder, plan, seed):
    """The accepted starting policy of a seed."""
    for retry in (False, True):
        name = Job("start", seed, retry=retry).file(plan)
        if folder.has(name) and folder.read(name)["success"] >= plan.start_limit:
            return folder.read(name)["weights"]
    raise RuntimeError(f"no accepted starting policy for seed {seed}")


def practice_worlds(folder, plan, job):
    if job.arm == "1":
        return Worlds()
    if job.arm in "23":
        return Worlds(spread=("even", SPREAD), films=job.arm == "3", first_films=plan.first_films)
    if job.arm == "6":
        return Worlds(draw_pucks(plan)[job.puck], engine=job.reality)
    if job.arm == "7":
        return Worlds(search_guess(plan, job.puck, job.seed), ("each", SEARCH_SPREAD))
    found = folder.read(Job("record", puck=job.puck, reality=job.reality).file(plan))["fit"]
    return Worlds(found, ("bell", NARROW) if job.arm == "5" else ("none",))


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
    """C29_TEST_CRASH="part of a file name:times" makes that job fail that many times (tests only)."""
    part, _, times = os.environ.get("C29_TEST_CRASH", "").rpartition(":")
    if part and part in name:
        k = 0
        while folder.has(f"crashes/{k}.json"):
            k += 1
        if k < int(times):
            folder.write(f"crashes/{k}.json", name)
            raise RuntimeError("crashed on purpose, for a test")


def summary(made):
    return {k: made[k] for k in ("weights", "curve", "seconds", "steps", "updates", "film_steps")}


def do_start(folder, plan, job):
    made = train(Worlds(), plan.start_steps, train_seed(plan, job.seed, job.retry), checks=plan.checks, check_episodes=plan.check_episodes)
    first = first_episode(plan, 9_000) + 1_000 * job.seed
    success = np.mean(score(Agent().load(made["weights"]), MujocoSlide(), plan.start_episodes, first) < SUCCESS_RADIUS)
    return {**summary(made), "success": float(success)}


def do_record(folder, plan, job):
    """The test pushes in the reality & the numbers fitted to them. The camera's noise has its own stream."""
    seen = film(world(job.reality, draw_pucks(plan)[job.puck]),
                np.random.default_rng([2911, STREAM[plan.stage], job.puck, REALITIES.index(job.reality)]))
    return {"seen": seen.tolist(), "fit": fit(seen, worlds=plan.fit_worlds)}


def do_train(folder, plan, job):
    made = train(practice_worlds(folder, plan, job), job.steps(plan), train_seed(plan, job.seed), starting(folder, plan, job.seed),
                 checks=plan.checks, check_episodes=plan.check_episodes, last_episodes=plan.last_episodes)
    return summary(made)


def do_score(folder, plan, job):
    films = None
    if job.arm == "0":
        weights = starting(folder, plan, job.seed)
    else:
        source = replace(job, what="train", swapped=False, reality="" if job.arm == "7" else job.reality) if per_puck(job.arm) else Job("train", job.seed, job.arm, job.size)
        weights = folder.read(source.file(plan))["weights"]
    if job.arm == "3":
        puck = other_puck(plan, job.puck) if job.swapped else job.puck
        films = film_numbers(np.array(folder.read(Job("record", puck=puck, reality=job.reality).file(plan))["seen"]))
    agent = Agent(films is not None).load(weights)
    return score(agent, world(job.reality, draw_pucks(plan)[job.puck]), plan.episodes, first_episode(plan, job.puck), films).tolist()


def other_puck(plan, puck):
    """One with the friction error in the other direction."""
    return puck ^ 1


# --- running jobs ------------------------------------------------------------------------------------
class Stopped(Exception):
    """A gate or the budget said no. An ending by the rules, not a crash."""


class Failed(Exception):
    pass


class Runner:
    def __init__(self, root, cores, dollars_per_hour, max_hours, pilot=PILOT, full=FULL, tests=TESTS):
        self.folder, self.cores, self.price, self.max_hours, self.tests = Folder(root), cores, dollars_per_hour, max_hours, tests
        self.pilot_plan, self.full_plan = pilot, full
        os.makedirs(root, exist_ok=True)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"  # the job processes inherit it: one thread each
        self.began, self.problem = time.time(), None
        self.before = self.folder.read_twice("spent.json")
        if self.before is None:
            self.before = {"hours": 0.0, "dollars": 0.0, "machines": []}
            if any(os.path.exists(self.folder.path(x)) for x in ("pilot", "full", "spent.json", "copy_of_spent.json")):
                self.problem = ("there are results but no readable spent.json, so nobody knows what was spent. Write it by hand: "
                                '{"hours": ..., "dollars": ..., "machines": []}')
        machine = socket.gethostname()
        if machine not in self.before["machines"]:  # its setup, before this program started, was paid for too
            self.before = {"hours": self.before["hours"] + SETUP_HOURS, "dollars": self.before["dollars"] + SETUP_HOURS * dollars_per_hour,
                           "machines": [*self.before["machines"], machine]}

    def elapsed(self):
        return (time.time() - self.began) / 3600

    def spent(self):
        """Hours so far, on all machines."""
        return self.before["hours"] + self.elapsed()

    def paid(self):
        """Dollars so far, on all machines, each at its own price."""
        return self.before["dollars"] + self.elapsed() * self.price

    def left(self):
        """Hours that may still be used: --max-hours & the $100, whichever ends first."""
        return min(self.max_hours - self.spent(), (TOTAL_CAP - self.paid()) / self.price)

    def note_spending(self):
        self.folder.write_twice("spent.json", {"hours": self.spent(), "dollars": self.paid(), "machines": self.before["machines"]})

    def status(self, line):
        with open(self.folder.path("status.txt"), "a") as f:
            f.write(line.replace("\n", " ") + "\n")
        print(line, flush=True)

    def do(self, plan, jobs, label):
        """All jobs that aren't done yet, the longest first. A job that crashes is tried once more."""
        todo = sorted((j for j in jobs if not self.folder.has(j.file(plan))), key=lambda j: -seconds(plan, j, self.rates()))
        self.status(f"{plan.stage} {label}: {len(todo)} of {len(jobs)} jobs to do, {self.spent():.2f} h & ${self.paid():.2f} spent")
        for attempt in (1, 2):
            crashed = self.attempt(plan, todo)
            if not crashed:
                break
            for job, why in crashed:
                with open(self.folder.path("failures.txt"), "a") as f:
                    f.write(f"--- {job.file(plan)}, try {attempt}\n{why}\n")
            if attempt == 2:
                raise Failed(f"{len(crashed)} jobs crashed twice, first {crashed[0][0].file(plan)}; see failures.txt")
            todo = [job for job, _ in crashed]
        missing = [j.file(plan) for j in jobs if not self.folder.has(j.file(plan))]
        if missing:
            raise Failed(f"{len(missing)} results are missing, first {missing[0]}")

    def pool(self):
        # "spawn": a forked copy of a process that has used torch can hang.
        return ProcessPoolExecutor(self.cores, mp_context=multiprocessing.get_context("spawn"))

    def attempt(self, plan, jobs):
        """Runs the jobs; returns the crashed ones as (job, reason). Out of time: kills what runs & stops."""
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
            self.note_spending()
            if self.left() < 0 and waiting:
                running = list(pool._processes.values())
                pool.shutdown(wait=False, cancel_futures=True)
                for p in running:
                    p.terminate()
                raise Stopped(f"STOPPED by gate 6: out of time or money, {self.spent():.1f} h & ${self.paid():.2f} spent, limits {self.max_hours:.1f} h & ${TOTAL_CAP:.0f}")
        pool.shutdown()
        return [(j, why) for j, why in crashed if not self.folder.has(j.file(plan))]

    # --- cost ---
    def rates(self):
        return self.folder.read("speed.json")

    def estimate(self, plan, cores=None):
        """Hours from now for what a plan still lacks, with MARGIN."""
        steps = [start_jobs(plan), record_jobs(plan), train_jobs(plan), score_jobs(plan)]
        return MARGIN * sum(finish_hours([seconds(plan, j, self.rates()) for j in step if not self.folder.has(j.file(plan))],
                                         cores or self.cores) for step in steps)

    def fits_reference(self, plan):
        """Would the plan stay within gate 6 on the machine the sizes were agreed for?"""
        cores, price = REFERENCE
        return self.estimate(plan, cores) * price <= LIMITS["dollars"]

    def make_room(self, hours, what):
        if hours > self.left():
            raise Stopped(f"STOPPED by gate 6: {what} needs about {hours:.1f} h, but only {self.left():.1f} h are left "
                          f"({self.spent():.1f} h & ${self.paid():.2f} spent, limits {self.max_hours:.1f} h & ${TOTAL_CAP:.0f})")

    # --- stages ---
    def test(self):
        """C29's own tests on this machine. A skipped test counts as failed: it has shown nothing."""
        out = self.folder.path("tests.xml")
        if os.path.exists(out):
            os.remove(out)
        ran = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={out}", *self.tests],
                             cwd=HERE, capture_output=True, text=True)
        with open(self.folder.path("tests.txt"), "w") as f:
            f.write(ran.stdout + ran.stderr)
        if not os.path.exists(out):
            raise Failed("the tests did not start; see tests.txt")
        suites = list(ElementTree.parse(out).getroot().iter("testsuite"))
        n = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
        self.status("tests: " + ", ".join(f"{v} {k}" for k, v in n.items()))
        if ran.returncode or not n["tests"] or n["failures"] or n["errors"] or n["skipped"]:
            raise Failed(f"the tests must all run & pass on this machine first ({n}); see tests.txt")

    def speed(self):
        if not self.folder.has("speed.json") or self.rates().get("cores", self.cores) != self.cores:
            with self.pool() as pool:
                found = list(pool.map(speeds, range(self.cores)))
            self.folder.write("speed.json", {**{k: float(np.mean([f[k] for f in found])) for k in found[0]}, "cores": self.cores})
        self.status("speed: " + ", ".join(f"{k} {v:.0f}" for k, v in self.rates().items()) + " per second & process")

    def stage(self, plan):
        if not self.folder.has("speed.json"):
            self.speed()
        hours = self.estimate(plan)
        self.status(f"{plan.stage}: about {hours:.1f} h to go, ${hours * self.price:.2f} at ${self.price} an hour on {self.cores} cores")
        self.make_room(hours, f"the {plan.stage}")
        self.do(plan, start_jobs(plan), "starting policies")
        weak = [s for s in range(plan.seeds) if self.folder.read(Job("start", s).file(plan))["success"] < plan.start_limit]
        if weak:
            again = [Job("start", s, retry=True) for s in weak]
            self.do(plan, again, "starting policies, second try")
            still = [j.seed for j in again if self.folder.read(j.file(plan))["success"] < plan.start_limit]
            if still:
                raise Stopped(f"STOPPED by gate 0: starting policies {still} of the {plan.stage} failed twice, under {100 * plan.start_limit:.0f}%")
        self.do(plan, record_jobs(plan), "recordings & fits")
        self.do(plan, train_jobs(plan), "trainings")
        self.do(plan, score_jobs(plan), "scores")

    def pilot(self):
        self.stage(self.pilot_plan)
        self.status("pilot done")

    def gates(self):
        plan = self.pilot_plan
        found = compute_gates(self.folder, plan)
        longer = plan
        if not found["3"]["pass"] and found["3"]["only arm 3"]:
            longer = self.if_it_fits(replace(plan, long3=2 * plan.long3), plan)
        others = all(found[n]["pass"] for n in "1245") and (found["3"]["pass"] or longer != plan)
        if others and not found["3, arm 7"]["pass"]:  # no money for arm 7 if the run stops anyway
            longer = self.if_it_fits(replace(longer, long7=2 * plan.long7), longer)
        if longer != plan:
            self.status(f"gate 3: practice doubled once where learning had not finished: arm 3 now {longer.long3} B, arm 7 {longer.long7} B")
            plan = longer
            self.do(plan, train_jobs(plan), "doubled practice")
            self.do(plan, score_jobs(plan), "scores after doubled practice")
            found = compute_gates(self.folder, plan)
        full, hours, width = self.size_full_run(plan, "" if found["3, arm 7"]["pass"] else "arm 7 had not finished learning")
        dollars = hours * self.price
        found["6"] = {"what": f"cost of the full run with {full.pucks} pucks, $", "value": round(dollars, 2),
                      "limit": f"<= {LIMITS['dollars']:.0f}, & its {hours:.1f} h fit into the {self.left():.1f} h left",
                      "pass": bool(self.affordable(hours))}
        found["7"] = {"what": f"predicted half-width of the main interval with {full.pucks} pucks, points", "value": round(width, 1),
                      "limit": f"<= {LIMITS['half-width']}, with as many pucks as gate 6 allows", "pass": bool(width <= LIMITS["half-width"])}
        stops = [n for n, g in found.items() if not g["pass"] and n not in NO_STOP]
        self.folder.write_twice("gates.json", {"gates": found, "all pass": not stops,
                                               "full plan": asdict(replace(full, ceiling_flat=bool(found["3, arm 6"]["pass"])))})
        for n, g in found.items():
            self.status(f"gate {n} {'passed' if g['pass'] else 'not met, goes on' if n in NO_STOP else 'FAILED'}: {g['what']}: {g['value']} (limit {g['limit']})")
        if full.no_search:
            self.status(f"the full run goes without arm 7: {full.no_search}")
        for n in stops:
            raise Stopped(f"STOPPED by gate {n}: {found[n]['what']}: {found[n]['value']}, limit {found[n]['limit']}")

    def if_it_fits(self, longer, plan):
        """The pilot plan with more practice if that & the full run it leads to can be paid, else the plan as it is."""
        after = replace(self.full_plan, long3=longer.long3, long7=longer.long7)
        extra, full = self.estimate(longer), self.estimate(after)
        fits = full * self.price <= LIMITS["dollars"] and extra + full <= self.left() and self.fits_reference(after)
        return longer if fits else plan

    def affordable(self, hours):
        return hours * self.price <= LIMITS["dollars"] and hours <= self.left()

    def size_full_run(self, plan, no_search):
        """(the full plan, its hours, its predicted half-width in points). Pucks are added 8 at a time, which keeps
        the hidden numbers balanced, until the half-width is small enough or 8 more would cost too much. If that
        fails with arm 7 & works without, arm 7 goes: the main comparison doesn't use it. no_search: why it is out."""
        gap = difference(self.folder, plan, "5", "3", "drake")
        full = replace(self.full_plan, long3=plan.long3, long7=1 if no_search else plan.long7, no_search=no_search)
        while half_width(gap, full) > LIMITS["half-width"]:
            more = replace(full, pucks=full.pucks + 8)
            if not self.affordable(self.estimate(more)) or not self.fits_reference(more):
                break
            full = more
        hours, width = self.estimate(full), half_width(gap, full)
        good = lambda h, w: self.affordable(h) and w <= LIMITS["half-width"]  # noqa: E731
        if not no_search and not good(hours, width):
            without = self.size_full_run(plan, "the money was needed for the main comparison")
            if good(*without[1:]) or self.affordable(without[1]) and not self.affordable(hours):
                return without
        return full, hours, width

    def agreed_plan(self):
        gates = self.folder.read_twice("gates.json")
        if not gates or not gates["all pass"]:
            raise Failed("the full run needs a gates.json in which every gate passed")
        return Plan(**gates["full plan"])

    def full(self):
        """Refuses unless the gates' own file says that all of them passed."""
        self.stage(self.agreed_plan())
        self.status("full done")

    def report(self):
        plan = self.agreed_plan()
        text = write_report(self.folder, plan, self)
        with open(self.folder.path("report.md"), "w") as f:
            f.write(text)
        print(text)

    def auto(self):
        if self.tests:
            self.test()
        self.speed()
        gates = self.folder.read_twice("gates.json")
        if not gates or not gates["all pass"]:
            self.pilot()
            self.gates()
        self.full()
        self.report()


# --- what a job costs -----------------------------------------------------------------------------------
def seconds(plan, job, rates):
    """One process's seconds for a job, from the measured speeds."""
    sim = {r: 1 / rates[r] for r in REALITIES}
    pushes = len(TEST_PUSHES) * (FRAMES[-1] + 1)
    if job.what == "record":
        return pushes * (sim[job.reality] + plan.fit_worlds * sim["mujoco"]) + 5
    if job.what == "score":
        return plan.episodes * STEPS * sim[job.reality] + 3
    films, inside = job.arm == "3", sim["drake"] if job.arm == "6" and job.reality == "drake" else sim["mujoco"]
    step = inside + UPDATES_PER_STEP / rates["updates with films" if films else "updates"]
    if films:
        step += sim["mujoco"] * pushes / (FILM_EVERY * STEPS)
    last = plan.last_episodes if job.what == "train" else plan.check_episodes
    checks = STEPS * ((plan.checks - 4) * plan.check_episodes + 4 * last)
    extra = plan.start_episodes * STEPS if job.what == "start" else plan.first_films * pushes if films else 0
    return job.steps(plan) * step + (checks + extra) * inside + 5


def finish_hours(jobs, processes):
    """When the last job ends if each free process takes the longest job left."""
    busy = np.zeros(processes)
    for t in sorted(jobs, reverse=True):
        busy[busy.argmin()] += t
    return float(busy.max()) / 3600


# --- numbers from the files -------------------------------------------------------------------------------
def successes(folder, plan, arm, reality, size=None, swapped=False):
    """Share of successes [pucks, seeds]; the control is the last row (absent when swapped)."""
    size = size or main_length(plan, arm)
    n = plan.pucks + (0 if swapped else 1)
    return np.array([[np.mean(np.array(folder.read(Job("score", s, arm, size, p, reality, swapped=swapped).file(plan))) < SUCCESS_RADIUS)
                      for s in range(plan.seeds)] for p in range(n)])


def difference(folder, plan, first, second, reality, second_size=None):
    """First arm minus second, [pucks, seeds], without the control. second_size: if not the longest practice."""
    return (successes(folder, plan, first, reality) - successes(folder, plan, second, reality, second_size))[:plan.pucks]


def half_width(gap, plan):
    """Predicted half-width of the 95% interval of the mean of `gap`, in points, if measured with the plan's pucks &
    seeds: 1.96 x sqrt(sp^2 / pucks + ss^2 / seeds). sp: spread of the puck means of `gap` [pucks, seeds]; ss: of
    its seed means. Both are measured, so test luck is in them."""
    sp, ss = (gap.mean(axis).std(ddof=1) if gap.shape[axis - 1] > 1 else 0.0 for axis in (1, 0))
    return float(100 * 1.96 * math.sqrt(sp ** 2 / plan.pucks + ss ** 2 / plan.seeds))


def curve_ends(folder, plan, arm, size):
    """Success in practice: (mean of the 7th & 8th tenth's checks, mean of the last two), averaged over an arm's
    policies, the control puck's left out. Two checks each, as a single one is too noisy."""
    jobs = [j for j in train_jobs(plan) if j.arm == arm and j.size == size and j.puck < plan.pucks]
    at = np.array([[c for _, c in folder.read(j.file(plan))["curve"]] for j in jobs]).mean(0)
    return float(at[-4:-2].mean()), float(at[-2:].mean())


def compute_gates(folder, plan):
    """Gates 1 to 5 of the rules, each {what, value, limit, pass}. Points are percentage points. The control puck
    counts in none of them."""
    points = lambda x: round(100 * float(x), 1)  # noqa: E731
    without_control = lambda *a, **k: successes(folder, plan, *a, **k)[:plan.pucks].mean()  # noqa: E731
    out = {}
    ceiling = {r: points(without_control("6", r)) for r in REALITIES}
    out["1"] = {"what": "ceiling: arm 6's success, %", "value": ceiling, "limit": ">= 70 in both", "pass": min(ceiling.values()) >= LIMITS["ceiling"]}
    room = points(difference(folder, plan, "6", "1", "drake").mean())
    out["2"] = {"what": "room: arm 6 minus arm 1 in Drake, points", "value": room, "limit": ">= 20", "pass": room >= LIMITS["room"]}
    gains = {}
    for arm in "1234567":
        before, end = curve_ends(folder, plan, arm, main_length(plan, arm))
        gains[f"arm {arm}"] = points(end - before)
    half, whole = (curve_ends(folder, plan, "3", k)[1] for k in (plan.long3 // 2, plan.long3))
    gains[f"arm 3, {plan.long3 // 2} B to {plan.long3} B"] = points(whole - half)
    arm6, arm7 = gains.pop("arm 6"), gains.pop("arm 7")
    steep = [k for k, v in gains.items() if not v <= LIMITS["last fifth"]]  # so that a missing number (nan) fails too
    out["3"] = {"what": "flat curves: points gained from the 70% & 80% checks to the 90% & 100% checks", "value": gains, "limit": "<= 3 each",
                "pass": not steep, "only arm 3": bool(steep) and all(k.startswith("arm 3") for k in steep) and plan.long3 == plan.long}
    out["3, arm 6"] = {"what": "flat curves of arm 6 (reported, no gate: a ceiling that still rises only makes gates 1 & 2 harder)",
                       "value": arm6, "limit": "<= 3", "pass": arm6 <= LIMITS["last fifth"]}
    out["3, arm 7"] = {"what": "flat curves of arm 7 (never stops the run: arm 7 is left out instead)", "value": arm7, "limit": "<= 3",
                       "pass": arm7 <= LIMITS["last fifth"]}
    reads = points((successes(folder, plan, "3", "mujoco")[:plan.pucks] - successes(folder, plan, "3", "mujoco", swapped=True)).mean())
    out["4"] = {"what": "arm 3 uses the recordings: points lost with another puck's", "value": reads, "limit": ">= 10", "pass": reads >= LIMITS["reads"]}
    off = [abs(folder.read(Job("record", puck=p, reality="mujoco").file(plan))["fit"]["friction"] / puck["friction"] - 1)
           for p, puck in enumerate(draw_pucks(plan)[:-1])]
    need = math.ceil(LIMITS["good fits"] * plan.pucks)
    good = sum(o <= LIMITS["fit"] for o in off)
    out["5"] = {"what": "the fit works: pucks whose friction is within 10%, MuJoCo reality", "value": good, "limit": f">= {need} of {plan.pucks}", "pass": good >= need}
    return out


# --- the report -------------------------------------------------------------------------------------------
def compare(gap):
    """(mean, low, high) in points, 95%, pucks & seeds drawn anew together."""
    low, high = both(gap, 0.95)
    return tuple(100 * float(x) for x in (gap.mean(), low, high))


BEATS, WORSE, SAME, NOT_SHOWN = "beats", "worse", "same", "not shown"
MAIN = {BEATS: "calibrated post-training beats a randomized policy that knows the same test pushes",
        WORSE: "randomization with test pushes is better",
        SAME: 'no difference that matters: "calibration is not worse", no more',
        NOT_SHOWN: "not shown"}
SEARCH_CASE = "for friction, in search's best case (surface known)"
SEARCH_SAYS = {BEATS: f"{SEARCH_CASE}, practising around the searched numbers beats blind randomization. This supports the claim "
                      "without test pushes",
               WORSE: f"{SEARCH_CASE}, blind randomization is better than practising around the searched numbers. The claim has to "
                      "rest on test pushes",
               SAME: f"{SEARCH_CASE}, search adds nothing that matters over blind randomization. The claim has to rest on test pushes",
               NOT_SHOWN: f"not shown, {SEARCH_CASE}: no conclusion"}


def verdict(mean, low, high):
    """The table under "Main comparison" in the rules, points."""
    if low > 0 and mean >= 5:
        return BEATS
    if high < 0 and mean <= -5:
        return WORSE
    return SAME if low >= -10 and high <= 10 else NOT_SHOWN


def clearly_better(gap):
    mean, low, _ = compare(gap)
    return low > 0 and mean >= 10


def arm_advice(main, beats_start, beats_uncalibrated):
    """The rules' section "What this says about buying an arm"."""
    if main == WORSE or not beats_uncalibrated or not beats_start:
        return "Do not buy an arm. Improve the method first."
    if main == NOT_SHOWN:
        return "No decision about an arm."
    claim = "" if main == BEATS else ' The claim for a real test must be "as good as randomization that sees the test pushes".'
    return "Continue towards an arm: C28 & a simulated SO-101 training run come next. This is not a reason to buy one yet." + claim


NAMES = {"0": "0 start", "1": "1 uncalibrated", "2": "2 randomized", "3": "3 randomized, sees the test pushes",
         "4": "4 calibrated", "5": "5 calibrated, narrow", "6": "6 ceiling", "7": "7 search only, surface known (search's best case)"}


def show(numbers):
    return "{:+.1f} points [{:+.1f}, {:+.1f}]".format(*numbers)


def sentence(text):
    return text[0].upper() + text[1:] + "."


def write_report(folder, plan, runner):
    text = [f"# C29: results ({plan.pucks} pucks, {plan.seeds} seeds, {plan.episodes} test episodes per policy & reality)", ""]
    verdicts = {}
    for r in ("drake", "mujoco"):
        gap = difference(folder, plan, "5", "3", r)
        mean, low, high = compare(gap)
        verdicts[r] = verdict(mean, low, high)
        text += [f"## {'Drake, the headline' if r == 'drake' else 'MuJoCo with hidden numbers'}", "",
                 f"**Arm 5 minus arm 3: {mean:+.1f} points [{low:+.1f}, {high:+.1f}]. {sentence(MAIN[verdicts[r]])}**", "",
                 "| arm | practice, B | success, % | control puck, % | arm 5 minus it, points |", "|---|---|---|---|---|"]
        for arm in "0" + arms(plan):
            for size in (lengths(plan, arm) if arm != "0" else (1,)):
                s = 100 * successes(folder, plan, arm, r, size)
                against = "" if arm == "5" else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*compare(
                    (successes(folder, plan, "5", r) - successes(folder, plan, arm, r, size))[:plan.pucks]))
                text.append(f"| {NAMES[arm]}{'' if arm != '6' or plan.ceiling_flat else ', still learning: at least this high'} | {0 if arm == '0' else size} | {s[:-1].mean():.1f} | {s[-1].mean():.1f} | {against} |")
        groups = []
        for bits, name in ((0, "both too high"), (1, "friction too low, mass too high"), (2, "friction too high, mass too low"), (3, "both too low")):
            rows = [p for p in range(plan.pucks) if p & 3 == bits]
            if rows:
                groups.append(f"{name} {100 * gap[rows].mean():+.1f}")
        if plan.no_search:
            text += ["", f"**Second comparison, arm 7 minus arm 2: not tested: {plan.no_search}.**", ""]
        else:
            search = compare(difference(folder, plan, "7", "2", r))
            lines = [f"**Second comparison, arm 7 minus arm 2 (neither sees test pushes): {show(search)}. {sentence(SEARCH_SAYS[verdict(*search)])}**"]
            for a, b, size, why in (("7", "2", plan.long7, f"with the same practice, {plan.long7} B each"),
                                    ("7", "1", None, "what search adds over one default"),
                                    ("5", "7", None, "what test pushes add on top of search")):
                lines.append(f"Arm {a} minus arm {b}, {why}: {show(compare(difference(folder, plan, a, b, r, size)))}.")
            text += ["", *[x for line in lines for x in (line, "")]]
        text += ["Arm 5 minus arm 3 by the first guess's error, points: " + "; ".join(groups) + ".", ""]
    control = 100 * float((successes(folder, plan, "5", "mujoco") - successes(folder, plan, "1", "mujoco"))[-1].mean())
    text += [f"**Control puck** (equal to the first guess), MuJoCo: arm 5 minus arm 1 {control:+.1f} points; "
             f"{'as it should be, not above +5' if control <= 5 else 'ABOVE +5: something is wrong, do not trust the rest'}.", ""]
    practice = {a: sum(j.steps(plan) for j in train_jobs(plan) if j.arm == a) / 1e6 for a in arms(plan)}
    text += ["Practice steps, millions, all trainings: " + ", ".join(f"arm {a} {v:.1f}" for a, v in practice.items()) + ".", ""]
    better = {a: clearly_better(difference(folder, plan, "5", a, "drake")) for a in "01"}
    claim = (f"not tested: {plan.no_search}" if plan.no_search else
             SEARCH_SAYS[verdict(*compare(difference(folder, plan, "7", "2", "drake")))])
    text += ["## What this says about buying an arm", "", arm_advice(verdicts["drake"], better["0"], better["1"]), "",
             f"On the claim without test pushes, from Drake: {claim}. "
             "This is about friction only. It says nothing about mass, which this task can't test, & does not replace the line above.", ""]
    if verdicts["drake"] == NOT_SHOWN:
        text += [what_would_settle(difference(folder, plan, "5", "3", "drake"), plan, runner), ""]
    return "\n".join(text)


def what_would_settle(gap, plan, runner):
    """The run whose interval would be +-5 points, by the spreads just seen, & its price."""
    for k in range(1, 41):
        bigger = replace(plan, stage="settle", pucks=plan.pucks * k, seeds=plan.seeds * max(1, round(k / 2)))
        if half_width(gap, bigger) <= 5:
            hours = runner.estimate(bigger)
            return (f"To settle it (an interval of ±5 points): a fresh run of about {bigger.pucks} pucks & {bigger.seeds} seeds, "
                    f"{hours:.0f} h, ${hours * self.price:.0f}.")
    return "Even 40 times as many pucks would not give an interval of ±5 points."


def finish(runner, stage):
    """Runs a stage; whatever happens, the status file ends in one clear line. Returns the exit code."""
    try:
        if runner.problem:
            raise Failed(runner.problem)
        getattr(runner, stage)()
    except Stopped as stop:
        runner.status(str(stop))
        return 2
    except (Exception, KeyboardInterrupt) as e:
        with open(runner.folder.path("failures.txt"), "a") as f:
            f.write(traceback.format_exc())
        runner.status(f"FAILED: {e}" if isinstance(e, Failed) else f"FAILED: {type(e).__name__}: {e}")
        return 1
    finally:
        if not runner.problem:
            runner.note_spending()
    runner.status("done report" if stage in ("auto", "report") else f"done {stage}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("auto", "test", "speed", "pilot", "gates", "full", "report"))
    p.add_argument("--max-hours", type=float, required=True, help="for the whole run, earlier starts included")
    p.add_argument("--cores", type=int, required=True, help="processes at once, one thread each")
    p.add_argument("--dollars-per-hour", type=float, required=True, help="price of this machine")
    p.add_argument("--folder", default=os.path.join("data", "c29"))
    a = p.parse_args(argv)
    raise SystemExit(finish(Runner(a.folder, a.cores, a.dollars_per_hour, a.max_hours), a.stage))


if __name__ == "__main__":
    main()
