"""A more accurate robot calibration (tracker item C18).

payoff/robot_cal.py (A19) fits the robot from films of the kit alone, by CMA-ES on a score
that is very rough near its minimum. Three things change here (`Recipe` switches the first
off, & picks the settings). Results: RESULTS.md, C18.

    more data      the robot's own hand position (joint encoders) during the kit pushes, & a
                   few FREE MOVES: the same motors with nothing in the way. Free moves give
                   gain / mass & damping / mass; pushing objects of known mass gives the scale
    more settings  the pusher's friction against the object, & the surface's two (contact
                   softness, turning resistance), which A19 left at C6's values
    better search  the misfit in units of the sensors' stated noise, inflated at first
                   (`noise`) so that the score is smooth; the one scale free moves leave open
                   on shrinking grids, each kit object fitted on its own; then a joint
                   refinement (`descend`) of the best few

`C20` is a better search for the common scale, which C19's fits sometimes missed by 20 to 63%
(docs/c20_rules.md). The default for new work since C20's fresh run (RESULTS.md, C20).

`guarded` gives C6's robot instead when the recordings do not speak against it.

New work should call `robot_to_plan_with`: C20's search, the guard & the surface put back to C6's
(RESULTS.md, C19 & C20).

The calibrator is told: the commands, the kit's shapes & masses, both recordings & the stated
sensor noise. It is never told the kit's friction or center of mass.
"""

import math
from dataclasses import dataclass, replace

import cma
import numpy as np

from envs.noise import DEG_PER_MM
from payoff import mismatch, robot_cal
from payoff.calibrate import OBSERVE_EVERY, Pushes, plan_pushes, wrap_angle
from payoff.env import BOX_QUAT, BOX_XY, PUSHER_XY, yaw_of
from scenes.builder import COM_MAX_FRACTION

# The hand's position from joint encoders: per-reading & per-push errors, m (std). Industrial
# arms repeat to about 0.1 mm; this is deliberately worse.
HAND_JITTER, HAND_OFFSET = 0.0005, 0.0005
# Free moves: one of FREE_FORCE N, then three sized (motion is proportional to force) to travel
# FREE_TRAVEL m, at most MAX_FREE_FORCE.
FREE_FORCE, FREE_TRAVEL, MAX_FREE_FORCE = 0.3, 0.25, 5.0
FREE_WAYS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
FREE_XY = 5.0                       # m: far from any object
TRAVEL, HARDER = (0.05, 0.30), 1.4  # m: how far a kit push should move its object; the force's step

SETTINGS = ("pusher_mass", "pusher_damping", "force_gain", "pusher_friction", "contact_time", "spin_friction")
RANGE = {**robot_cal.ROBOT_RANGE, "pusher_friction": (0.05, 1.2), "contact_time": (0.01, 0.1),
         "spin_friction": (1e-4, 0.05)}
SCALE = ("pusher_mass", "pusher_damping", "force_gain")
MASSES = np.geomspace(0.04, 0.6, 10)      # kg: pusher masses tried first, 35% apart
# & then these factors around the best, 6% & 2% apart, with this share of OWN_START's spread
ZOOMS = ((np.exp(np.arange(-5, 6) * 0.06), 0.4), (np.exp(np.arange(-4, 5) * 0.02), 0.15))
START_RANGE = {"pusher_mass": (0.04, 0.6), "pusher_damping": (0.3, 6.0), "force_gain": (0.6, 1.6)}
RANDOM_ROBOTS = 40                        # robots tried first when there are no free moves
FREE_SLACK = (100.0, 10.0, 0.0)           # mm
SLACK = (10.0, 3.0, 1.0)                  # mm, see RobotIdentifier.noise
# The first stage's search per robot & object: spread of the numbers every object fits for itself
# (log units), the smallest spread, & the size of the search.
OWN_START = {"pusher_friction": 0.4, "contact_time": 0.4, "spin_friction": 1.0}
OBJECT_FLOOR = 0.01
OBJECT_WORLDS, OBJECT_ROUNDS, OBJECT_ELITE = 32, 6, 5
# C20's joint search: spread of the scale, OWN_START's three (log units) & each object's friction
# & center of mass at the start, robots per round, rounds per leg, how many of the first stage's
# robots run the first leg, & the slack (mm) of the legs the best one goes on with.
JOINT_START = {"scale": 0.2, "pusher_friction": 0.15, "contact_time": 0.3, "spin_friction": 0.7}
JOINT_OBJECT = (0.15, 1.0, 1.0)
JOINT_WORLDS, JOINT_ROUNDS, JOINT_STARTS, JOINT_SLACK = 32, 50, 3, (10.0, 3.0, 1.0)
CAP = 1e3                       # a residual counts as at most this many noise stds
DAMPING = 10.0 ** np.arange(-4, 3)
STEPS = (0.03, 0.01, 0.003)     # slope steps, in log units (3%, ...)
COM_STEP = 0.1                  # a center of mass moves this share of a half side per log unit
MAX_ITERATIONS = 40

# The guard: half chi-square (2 settings, 99%) & score ratio below which C6's robot is kept.
GUARD_FREE, GUARD_KIT = 4.6, 1.2


@dataclass(frozen=True)
class Recipe:
    """What the calibration may use & fits."""
    hand: bool = True            # the encoders during the kit pushes
    free: bool = True            # free moves, seen by the encoders
    settings: tuple = SETTINGS   # which of SETTINGS are fitted; the rest stay at C6's values
    starts: int = 4              # first-stage robots refined further
    joint: bool = False          # C20's search (`robots`, `ways`, `search_jointly`); needs free moves


C20 = Recipe(joint=True)     # C20's search; `Recipe()` is C18's & C19's


@dataclass(frozen=True)
class Filmed(Pushes):
    hand: np.ndarray | None = None  # [k, frames, 2], the encoders' reading of the pusher's position


def read_hand(path, rng):
    """[k, frames, 2]: the pusher's true positions plus the encoders' errors."""
    true = path[..., PUSHER_XY]
    return (true + HAND_JITTER * rng.standard_normal(true.shape)
            + HAND_OFFSET * rng.standard_normal((len(true), 1, 2)))


def frames(sim, model, start, pushes):
    return sim.push(model, np.tile(start, (len(pushes.force_xy), 1)), pushes.pusher_xy, pushes.force_xy,
                    whole_path=True)[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]


def with_hand(film):
    """film(sim, real, start, pushes, seed) -> the same film, plus what the encoders read."""
    def both(sim, real, start, pushes, seed):
        seen = film(sim, real, start, pushes, seed)
        hand = read_hand(frames(sim, real, start, pushes), np.random.default_rng([seed, 18]))
        return Filmed(seen.pusher_xy, seen.force_xy, seen.seen, hand)
    return both


def adaptive_pushes(sim, real, start, known, n, seed, film):
    """n kit pushes, filmed one by one. Directions & offsets are random as in C6's test pushes,
    & the first is as strong; after a push that moved the object too little (TRAVEL) the next
    one is harder, after one that sent it too far softer. A push that does not move the object
    says little about the robot."""
    rng, harder, films = np.random.default_rng([seed, 20]), 1.0, []
    for k in range(n):
        push = plan_pushes(sim, robot_cal.known_estimate(known), 1, rng)
        push = replace(push, force_xy=push.force_xy * harder)
        films.append(film(sim, real, start, push, 100 * seed + k))
        seen = films[-1].seen[0, :, :2]
        gone = np.isnan(seen[-1]).any()
        travel = math.inf if gone else float(np.linalg.norm(seen[-1] - seen[0]))
        harder *= HARDER if travel < TRAVEL[0] else 1 / HARDER if travel > TRAVEL[1] else 1.0
    return Filmed(*(np.concatenate([getattr(f, a) for f in films]) for a in ("pusher_xy", "force_xy", "seen", "hand")))


def free_moves(sim, real, start, seed):
    """The motors commanded far from the object, read by the encoders: FREE_WAYS."""
    def move(ways, force, k):
        moves = Pushes(np.full((len(ways), 2), FREE_XY), force * ways)
        return Filmed(moves.pusher_xy, moves.force_xy, None,
                      read_hand(frames(sim, real, start, moves), np.random.default_rng([seed, 19, k])))
    first = move(FREE_WAYS[:1], FREE_FORCE, 0)
    travel = np.linalg.norm(first.hand[0, -1] - first.pusher_xy[0])
    rest = move(FREE_WAYS[1:], min(MAX_FREE_FORCE, FREE_FORCE * FREE_TRAVEL / travel), 1)
    return Filmed(*(np.concatenate([getattr(first, a), getattr(rest, a)]) for a in ("pusher_xy", "force_xy")),
                  None, np.concatenate([first.hand, rest.hand]))


def whiten(diff, jitter, offset):
    """Misfits [..., frames, 2] in stds of independent noise, for errors that have a part of
    their own in every frame & a part shared by the whole push."""
    n = diff.shape[-2]
    mean = diff.mean(axis=-2, keepdims=True)
    return (diff - mean) / jitter + mean / math.sqrt(jitter ** 2 + n * offset ** 2)


class RobotIdentifier:
    """fit(recorded kit, free moves) -> Reality. `sims`: one simulator per kit object, whose
    `start` is the object's observed resting pose. camera_mm: the camera's stated (jitter,
    offset). A position is [log settings, then per object: log friction, center of mass / COM_STEP
    in half sides]."""

    def __init__(self, sims, recorded, free=None, recipe=Recipe(), camera_mm=(2.0, 2.0), seed=0):
        self.sims, self.recorded, self.recipe, self.seed = sims, recorded, recipe, seed
        self.free = free if recipe.free else None
        if recipe.joint and self.free is None:
            raise ValueError("C20's search holds the ratios the free moves give, so it needs free moves")
        self.camera_mm = camera_mm
        self.slack = 0.0       # mm added to every sensor's per-frame noise, see `noise`
        self.names = recipe.settings
        self.n = len(self.names)
        self.low = np.log([RANGE[s][0] for s in self.names])
        self.high = np.log([RANGE[s][1] for s in self.names])
        com = COM_MAX_FRACTION / COM_STEP
        for _ in recorded:
            self.low = np.append(self.low, [math.log(0.05), -com, -com])
            self.high = np.append(self.high, [math.log(1.5), com, com])
        self.free_slack = 0.0  # the same for the free moves: only to find their fit, they are smooth
        self.runs = 0          # simulated pushes

    # --- positions ---
    def reality(self, x):
        return mismatch.Reality(**dict(zip(self.names, (float(v) for v in np.exp(x[:self.n])))))

    def numbers(self, x, j):
        """Kit object j's four numbers at position x."""
        obj = self.recorded[j][0]
        log_mu, cx, cy = x[self.n + 3 * j: self.n + 3 * j + 3]
        return robot_cal.params_of(obj, math.exp(log_mu), COM_STEP * np.array([cx, cy]) * obj.size[:2] / 2)

    def position(self, reality, objects):
        """The position of a Reality & the kit's [(friction, com)]."""
        x = [math.log(max(getattr(reality, s), RANGE[s][0])) for s in self.names]
        for (obj, _), (mu, com) in zip(self.recorded, objects):
            x += [math.log(mu), *(np.asarray(com) / (COM_STEP * np.array(obj.size[:2]) / 2))]
        return np.array(x)

    # --- misfit ---
    def noise(self):
        """((xy, angle) per frame, (xy, angle) per push, hand per frame), with `slack` mm added to
        the per-frame part: simulated paths jump by a few mm when a contact starts one time step
        earlier, so at the sensors' own precision the score is a field of narrow holes."""
        jitter, offset = math.hypot(self.camera_mm[0], self.slack), self.camera_mm[1]
        both = lambda mm: (1e-3 * mm, math.radians(DEG_PER_MM * mm))  # noqa: E731
        return both(jitter), both(offset), math.hypot(HAND_JITTER, 1e-3 * self.slack)

    def residuals(self, xs):
        """[groups] of [worlds, values]: one group per push, in noise stds. A group's values do
        not depend on other objects' numbers."""
        return self.kit_residuals(xs) + self.free_residuals(xs)

    def kit_residuals(self, xs):
        realities, out = [self.reality(x) for x in xs], []
        for j, (sim, (_, seen)) in enumerate(zip(self.sims, self.recorded)):
            out += self._groups(sim, [sim.model_with(self.numbers(x, j), r) for x, r in zip(xs, realities)], seen)
        return out

    def free_residuals(self, xs):
        if self.free is None:
            return []
        sim = self.sims[0]
        return self._groups(sim, [sim.model_with(self.numbers(x, 0), self.reality(x)) for x in xs], self.free)

    def _groups(self, sim, models, seen):
        w, k = len(models), len(seen.force_xy)
        path = sim.push([m for m in models for _ in range(k)], np.tile(sim.start, (w * k, 1)),
                        np.tile(seen.pusher_xy, (w, 1)), np.tile(seen.force_xy, (w, 1)),
                        whole_path=True)[:, OBSERVE_EVERY - 1::OBSERVE_EVERY]
        path = path.reshape(w, k, *path.shape[1:])
        self.runs += w * k
        out = []
        (xy, turn), (xy_all, turn_all), hand = self.noise()
        if seen.seen is None:
            hand = math.hypot(HAND_JITTER, 1e-3 * self.free_slack)
        for i in range(k):
            parts = []
            if seen.seen is not None:
                film = seen.seen[i]
                ok = np.isfinite(film[:, 0])
                if ok.any():
                    parts.append(whiten(path[:, i, ok][..., BOX_XY] - film[ok, :2], xy, xy_all))
                    yaw = wrap_angle(yaw_of(path[:, i, ok][..., BOX_QUAT]) - film[ok, 2])
                    parts.append(whiten(yaw[..., None], turn, turn_all))
            if self.recipe.hand and seen.hand is not None or seen.seen is None:
                parts.append(whiten(path[:, i][..., PUSHER_XY] - seen.hand[i], hand, HAND_OFFSET))
            flat = np.concatenate([p.reshape(w, -1) for p in parts], axis=1)
            out.append(np.clip(np.nan_to_num(flat, nan=CAP, posinf=CAP, neginf=-CAP), -CAP, CAP))
        return out

    @staticmethod
    def score(groups):
        """[worlds]: half the sum over pushes of n log(1 + mean squared misfit). As least squares
        near a good fit, but one push that cannot be matched (the simulator is rough: a contact
        a step earlier can change a whole path) does not outvote the others."""
        return sum(0.5 * g.shape[1] * np.log1p((g ** 2).mean(axis=1)) for g in groups)

    # --- search ---
    def fit_objects(self, robots, rng, around=None, narrow=1.0, own=True):
        """For each robot [w, settings] on its own, each object's friction, center of mass & (where
        fitted) pusher friction & surface, by the cross-entropy method. Letting every object have
        its own of the last keeps the objects independent; their medians start the joint fit.
        own=False: all keep the robot's. around: a position to start from, with `narrow` of the
        spread. Returns (positions [w, all], scores [w])."""
        w, slots = len(robots), [i for i, n in enumerate(self.names) if own and n in OWN_START]
        out = np.concatenate([robots, np.zeros((w, 3 * len(self.recorded)))], axis=1)
        total, owns = np.zeros(w), []
        for j, (sim, (_, seen)) in enumerate(zip(self.sims, self.recorded)):
            at = [*range(self.n + 3 * j, self.n + 3 * j + 3)] + slots
            mean = np.concatenate([np.tile([math.log(0.4), 0.0, 0.0], (w, 1)), robots[:, slots]], axis=1)
            std = np.tile([0.45, 3.0, 3.0, *(OWN_START[self.names[i]] for i in slots)], (w, 1))
            if around is not None:
                mean, std = np.tile(around[at], (w, 1)), narrow * std
            best, score = mean.copy(), np.full(w, np.inf)
            rows = np.arange(w)
            for _ in range(OBJECT_ROUNDS):
                y = mean[:, None] + std[:, None] * rng.standard_normal((w, OBJECT_WORLDS, len(at)))
                y[:, 0] = best
                y = np.clip(y, self.low[at], self.high[at])
                xs = np.repeat(out, OBJECT_WORLDS, axis=0)
                xs[:, at] = y.reshape(-1, len(at))
                models = [sim.model_with(self.numbers(x, j), self.reality(x)) for x in xs]
                s = self.score(self._groups(sim, models, seen)).reshape(w, OBJECT_WORLDS)
                order = np.argsort(s, axis=1)
                kept = y[rows[:, None], order[:, :OBJECT_ELITE]]
                mean, std = kept.mean(axis=1), np.maximum(kept.std(axis=1), OBJECT_FLOOR)
                best, score = y[rows, order[:, 0]], s[rows, order[:, 0]]
            out[:, at[:3]] = best[:, :3]
            owns.append(best[:, 3:])
            total += score
        out[:, slots] = np.median(np.stack(owns), axis=0)
        return out, total

    def ways(self, free):
        """[all numbers, all numbers]: column i is what one step of number i changes. Until C19 only
        number i itself. But mass alone cannot move: free moves pin gain / mass & damping / mass
        within 0.2%, so the refinement's steps along the common scale were damped to nothing. With
        C20's search a step of the mass takes damping & gain along, & the ratios stay."""
        ways = np.eye(self.n + 3 * len(self.recorded))
        three = [self.names.index(s) for s in SCALE if s in self.names]
        if self.recipe.joint and set(three) <= set(free):
            ways[three[1:], three[0]] = 1.0
        return ways

    def descend(self, x, free=None, residuals=None):
        """Levenberg-Marquardt from x over the numbers in `free` (all by default). Returns (x, score)."""
        residuals = residuals or self.residuals
        free = np.arange(len(x)) if free is None else np.asarray(free)
        x = np.clip(x, self.low, self.high)
        base = residuals(x[None])
        best = float(self.score(base)[0])
        level, ways = 0, self.ways(free)
        for _ in range(MAX_ITERATIONS):
            h = STEPS[level]
            jac = self.slopes(x, free, h, residuals, ways)
            a, b = np.zeros((len(free),) * 2), np.zeros(len(free))
            for g, d in zip(base, jac):
                weight = 1 / (1 + (g[0] ** 2).mean())
                a += weight * d @ d.T
                b += weight * d @ g[0]
            scale = np.diag(a) + 1e-9 * np.trace(a) + 1e-12
            tries = np.tile(x, (len(DAMPING), 1))
            for t, lam in zip(tries, DAMPING):  # bold to careful steps
                t -= ways[:, free] @ np.clip(np.linalg.solve(a + lam * np.diag(scale), b), -1, 1)
            tries = np.clip(tries, self.low, self.high)
            got = residuals(tries)
            scores = self.score(got)
            i = int(np.argmin(scores))
            gain = best - scores[i]
            if gain > 0:
                x, best, base = tries[i], float(scores[i]), [g[i:i + 1] for g in got]
            if gain < 0.5:  # half a unit of log likelihood
                level += 1
                if level == len(STEPS):
                    break
        return x, best

    def slopes(self, x, free, h, residuals, ways):
        """[groups] of [numbers, values], by central differences. The kit's objects do not touch
        each other's pushes, so their numbers are stepped together: 2 worlds per setting & 6 for
        all objects."""
        blocks = [[i] for i in free if i < self.n]
        blocks += [[i for i in free if i >= self.n and (i - self.n) % 3 == c] for c in range(3)]
        blocks = [b for b in blocks if b]
        points = np.tile(x, (2 * len(blocks), 1))
        for m, block in enumerate(blocks):
            step = h * ways[:, block].sum(axis=1)
            points[2 * m] += step
            points[2 * m + 1] -= step
        got = residuals(points)
        owner = [j for j, (_, p) in enumerate(self.recorded) for _ in p.force_xy]
        row = {int(i): r for r, i in enumerate(free)}
        out = []
        for g_i, g in enumerate(got):
            d = np.zeros((len(free), g.shape[1]))
            for m, block in enumerate(blocks):
                slope = (g[2 * m] - g[2 * m + 1]) / (2 * h)
                for i in block:
                    if i < self.n or (g_i < len(owner) and (i - self.n) // 3 == owner[g_i]):
                        d[row[int(i)]] = slope
            out.append(d)
        return out

    def scaled(self, robot, factors):
        """[w, settings]: the robot with its mass, damping & gain all times each factor. Free
        moves look the same for all of them."""
        out = np.tile(robot[:self.n], (len(factors), 1))
        for s in SCALE:
            if s in self.names:
                out[:, self.names.index(s)] += np.log(factors)
        return out

    def near(self, x, factors, rng):
        """[w, settings]: robots around x. With free moves: `scaled`. Without them: x, then as many
        again in each of SCALE's three directions, drawn with the factors' spread."""
        if self.free is not None:
            return self.scaled(x, factors)
        out = np.tile(x[:self.n], (3 * len(factors), 1))
        at = [self.names.index(s) for s in SCALE]
        out[1:, at] += np.log(factors).std() * rng.standard_normal((len(out) - 1, 3))
        return np.clip(out, self.low[:self.n], self.high[:self.n])

    def robots(self, rng):
        """[w, settings]: the robots tried first. With free moves gain / mass & damping / mass are
        known, so only the scale is open: MASSES. Without them all three are drawn.

        The free moves are fitted with one of the three held still. Until C19 that was the mass, at
        C6's 0.1 kg; a pusher of 0.35 kg with gain 0.9 then needs gain 0.26, below RANGE's 0.3, so
        the fit stopped at the limit with wrong ratios & no scale could be right (C20). Holding the
        gain at 1 (C20's search) keeps mass & damping well inside their ranges."""
        x = self.position(replace(mismatch.SAME, spin_friction=1e-3), [(0.4, (0.0, 0.0))] * len(self.recorded))
        if self.free is None:
            out = np.tile(x[:self.n], (RANDOM_ROBOTS, 1))
            for s in SCALE:
                out[1:, self.names.index(s)] = rng.uniform(*np.log(START_RANGE[s]), RANDOM_ROBOTS - 1)
            return out
        fitted = SCALE[:2] if self.recipe.joint else SCALE[1:]
        for self.free_slack in FREE_SLACK:
            x, _ = self.descend(x, [self.names.index(s) for s in fitted], self.free_residuals)
        at = self.reality(x).pusher_mass if self.recipe.joint else mismatch.SAME.pusher_mass
        return self.scaled(x, MASSES / at)

    def fit(self):
        """1. Robots tried on their own, each with its best objects. 2. Again on finer grids of
        scales around the best. 3. The best few refined jointly. The slack shrinks along the way.
        Sets best (position), best_score, scores."""
        rng = np.random.default_rng([self.seed, 18])
        self.slack = SLACK[0]
        xs, self.first = self.fit_objects(self.robots(rng), rng)
        if self.recipe.joint:
            self.search_jointly(xs[np.argsort(self.first)[:JOINT_STARTS]])
            self.compare_with_default(rng)
            return self.reality(self.best)
        x = xs[np.argmin(self.first)]
        self.slack = SLACK[1]
        for zoom, narrow in ZOOMS:
            xs, self.zoomed_scores = self.fit_objects(self.near(x, zoom, rng), rng, x, narrow)
            x = xs[np.argmin(self.zoomed_scores)]
        self.zoomed = x
        found = []
        for x in xs[np.argsort(self.zoomed_scores)[:self.recipe.starts]]:
            for self.slack in SLACK[1:]:
                x, score = self.descend(x)
            found.append((score, x))
        self.scores = [f[0] for f in found]
        self.best_score, self.best = min(found, key=lambda f: f[0])
        self.compare_with_default(rng)
        return self.reality(self.best)

    def search_jointly(self, starts):
        """C20: the scale, pusher friction, surface & every object's numbers searched together, by
        CMA-ES, with the ratios held where the free moves put them; at the end the slopes refine
        all. The old way fits each object alone, which leaves scores 3 times the truth's even at
        the true scale, so the scale was chosen by luck. Sets what `fit` sets."""
        own = [self.names.index(s) for s in SETTINGS[3:]]
        spread = np.array([JOINT_START["scale"], *(JOINT_START[self.names[i]] for i in own),
                           *(JOINT_OBJECT * len(self.recorded))])
        columns = np.concatenate([[self.names.index("pusher_mass")], own, np.arange(self.n, len(self.low))])
        ways = (self.ways(range(self.n))[:, columns] * spread).T

        def leg(x, search):
            for _ in range(JOINT_ROUNDS):
                z = search.ask()
                scores = self.score(self.kit_residuals(np.clip(x + z @ ways, self.low, self.high)))
                search.tell(z, scores.tolist())
            return float(scores.min())

        self.slack, runs = JOINT_SLACK[0], []
        for i, x in enumerate(starts):
            search = cma.CMAEvolutionStrategy(np.zeros(len(spread)), 1.0, {
                "popsize": JOINT_WORLDS, "seed": 10 * self.seed + i + 1, "verbose": -9})
            runs.append((leg(x, search), i, search))
        _, i, search = min(runs)
        for self.slack in JOINT_SLACK:
            search.sigma *= 2  # a sharper score moves the best answer: look around again
            leg(starts[i], search)
        self.best, self.best_score = self.descend(starts[i] + search.mean @ ways)
        self.scores = [self.best_score]
        self.slack = SLACK[1]
        self.zoomed_scores = self.score(self.kit_residuals(self.best[None]))

    def compare_with_default(self, rng):
        """Sets free_gap & kit_ratio: how much worse C6's own robot & surface explain the free moves
        (half chi-square) & the kit's films (score / the zoom stage's best) than the fit does."""
        self.slack = SLACK[1]
        x = self.position(mismatch.SAME, [(0.4, (0.0, 0.0))] * len(self.recorded))
        fixed, best = x[None, :self.n], math.inf
        for around, narrow in ((None, 1.0), (self.best, 0.4)):
            start = None if around is None else np.concatenate([x[:self.n], around[self.n:]])
            y, score = self.fit_objects(fixed, rng, start, narrow, own=False)
            if score[0] < best:
                best, kept = float(score[0]), y[0]
        _, score = self.fit_objects(fixed, rng, kept, 0.15, own=False)
        self.kit_ratio = min(best, float(score[0])) / float(self.zoomed_scores.min())
        free = [self.score(self.free_residuals(v[None]))[0] for v in (kept, self.best)] if self.free is not None else [0, 0]
        self.free_gap = float(free[0] - free[1])

    def guarded(self):
        """C6's robot unless the recordings clearly speak against it, else the fit."""
        keep = self.free_gap < GUARD_FREE and self.kit_ratio < GUARD_KIT
        return mismatch.SAME if keep else self.reality(self.best)


def without_surface(robot):
    """The robot with the surface's two settings back at C6's: they are fitted because the kit's
    films depend on them, but passing them on to the planner was not shown to help (C19)."""
    return replace(robot, contact_time=mismatch.SAME.contact_time, spin_friction=mismatch.SAME.spin_friction)


def robot_to_plan_with(sims, recorded, free, seed=0):
    """The default robot calibration for new work: the Reality to calibrate objects & plan in, from
    the kit's films (`adaptive_pushes`) & the `free_moves`, one simulator per kit object. The
    benchmarks keep their own rows & do not call this. C20's search needs about 2.3 GB of memory."""
    calibrator = RobotIdentifier(sims, recorded, free, recipe=C20, seed=seed)
    calibrator.fit()
    return without_surface(calibrator.guarded())
