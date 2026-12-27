"""The slide task of tracker item C29 in MuJoCo (rules: docs/c29_rules.md).

FetchSlide-v4 from gymnasium-robotics: an arm hits a puck, which slides on alone to a target. Here:

    draw_task        where the puck starts & where the target is, from a seed (both engines use it)
    fence, SlideTask what the policy may do & see; shared by both engines, so they cannot drift apart
    MujocoSlide      the stock MuJoCo scene, with the puck's friction & mass settable
    TEST_PUSHES      the 5 scripted hits a calibration looks at, & `film`, what a camera sees of them

The second engine is payoff/slide_drake.py. Needs the optional packages: uv sync --group slide
"""

import math

import mujoco
import numpy as np

# The stock puck, & everybody's first guess. "contact": how soft hand & puck meet, as MuJoCo's time
# constant in s (0.015 is the mean of the stock hand's & puck's). Soft contacts push a puck up to
# speed slowly, so it matters for short taps.
GUESS = {"friction": 0.1, "mass": 2.0, "contact": 0.015}
HARDEST = 0.004               # s, MuJoCo needs at least two time steps
STEPS = 50                    # control steps of 0.04 s per episode
CONTROL_DT = 0.04
MAX_MOVE = 0.05               # m, the hand's target is at most this far ahead of it
SUCCESS_RADIUS = 0.05
HAND_START = np.array([1.01300271, 0.74915414])
HAND_Z = 0.42                 # m, just above the table
REST_Z = 0.42                 # m, the puck's center when it lies on the table
SETTLE = 5                    # idle steps before an episode starts
FENCE = 1.15                  # m, the hand may not go further in x
TARGET_X = (1.28, 1.42)
TARGET_Y = 0.12               # m to either side of the hand's start
OBS_DIM, ACTION_DIM = 28, 2   # the stock 25 numbers & the target; the hand's x & y
PUCK, TARGET = slice(3, 6), slice(25, 28)  # where the observation holds them


def draw_task(seed):
    """(puck xy, target xy). The puck starts within 10 cm of the hand's start in x & y, but at
    least 10 cm away, as in the stock task; the target lies in C29's band."""
    rng = np.random.default_rng([29, seed])
    puck = HAND_START
    while np.linalg.norm(puck - HAND_START) < 0.1:
        puck = HAND_START + rng.uniform(-0.1, 0.1, 2)
    return puck, np.array([rng.uniform(*TARGET_X), HAND_START[1] + rng.uniform(-TARGET_Y, TARGET_Y)])


def fence(hand_x, action):
    """The action [-1, 1]^2 with the part cut off that would take the hand's target past the fence."""
    a = np.clip(np.asarray(action, dtype=float)[:2], -1, 1)
    return np.array([min(a[0], (FENCE - hand_x) / MAX_MOVE), a[1]])


class SlideTask:
    """What both engines share. A subclass gives `place(puck, target)` & `move(action)`."""

    def reset(self, seed):
        return self.place(*draw_task(seed))

    def step(self, action):
        return self.move(fence(self.hand_x(), action))


def distance(obs):
    return float(np.linalg.norm(obs[PUCK] - obs[TARGET]))


class MujocoSlide(SlideTask):
    def __init__(self, friction=GUESS["friction"], mass=GUESS["mass"], contact=GUESS["contact"]):
        import gymnasium as gym
        import gymnasium_robotics
        gym.register_envs(gymnasium_robotics)
        self.env = gym.make("FetchSlide-v4").unwrapped
        self.env.reset(seed=0)
        m = self.model = self.env.model
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC  # the default brakes x & y apart: slides curve
        self.body = m.body("object0").id
        self.geoms = [m.geom("object0").id, m.geom("table0").id]
        self.unit_inertia = m.body_inertia[self.body] / m.body_mass[self.body]
        self.weld = m.eq_data.copy()
        self.scratch = mujoco.MjData(m)
        self.hand = m.site("robot0:grip").id
        self.fingers = [m.geom(f"robot0:{side}_gripper_finger_link").id for side in "lr"]
        m.geom_priority[self.fingers] = 1  # hand & puck meet by the fingers' settings, not a mix
        self.set_numbers(friction, mass, contact)

    def set_numbers(self, friction, mass, contact=GUESS["contact"]):
        """Friction on puck & table alike, as MuJoCo takes the larger one. After a new mass
        mj_setConst is needed: without it gravity uses the new mass but inertia the old one. It also
        overwrites the offset of the weld that drags the hand, so that is put back."""
        self.numbers = (friction, mass, contact)
        m = self.model
        m.geom_friction[self.geoms, 0] = friction
        m.geom_solref[self.fingers, 0] = max(contact, HARDEST)
        m.body_mass[self.body] = mass
        m.body_inertia[self.body] = self.unit_inertia * mass
        mujoco.mj_setConst(m, self.scratch)
        m.eq_data[:] = self.weld

    def __reduce__(self):
        """How it is sent to another process: built anew there, with the same numbers. By default
        gymnasium would rebuild the stock scene & silently drop everything changed above."""
        return MujocoSlide, self.numbers

    def place(self, puck, target):
        """Everything at rest: the hand at its start, the puck at `puck`."""
        env, data = self.env, self.env.data
        env.reset(seed=0)
        q = env._utils.get_joint_qpos(self.model, data, "object0:joint").copy()
        q[:2] = puck
        env._utils.set_joint_qpos(self.model, data, "object0:joint", q)
        env.goal = np.array([*target, REST_Z])
        mujoco.mj_forward(self.model, data)
        for _ in range(SETTLE):  # after a reset the arm needs a moment; its first move would fall short
            obs = self.move(np.zeros(2))
        return obs

    def hand_x(self):
        return self.env.data.site_xpos[self.hand][0]

    def move(self, a):
        lift = np.clip((HAND_Z - self.env.data.site_xpos[self.hand][2]) / MAX_MOVE, -1, 1)
        return self.observe(self.env.step(np.array([a[0], a[1], lift, 0], dtype=np.float32))[0])

    @staticmethod
    def observe(obs):
        return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)


# --- test pushes --------------------------------------------------------------------------------
# Per hit: where the puck lies from the hand's start (m), direction (rad), speed (share of the
# hand's top speed), steps. Hits that follow through, slow, fast & slanted, & two taps that stop
# when the hand has just touched: only those show how soft the contact is.
TEST_PUSHES = (((0.10, 0.00), 0.0, 0.60, 7), ((0.10, 0.00), 0.0, 1.0, 6), ((0.10, 0.00), 0.0, 1.0, 3),
               ((0.10, 0.00), 0.0, 0.80, 3), ((0.09, 0.03), math.atan2(3, 9), 0.90, 5))
FRAMES = (4, 6, 8, 10, 13, 16, 20, 25, 30)  # the steps after which the camera looks
FILM_NOISE = 0.002                          # m
FILM_DIM = len(TEST_PUSHES) * len(FRAMES) * 2


def hit(world, offset, angle, speed, steps, total):
    """One scripted hit: move in a straight line for `steps`, then stop. Observations [total, OBS_DIM]."""
    world.place(HAND_START + np.array(offset), HAND_START + [0.4, 0])
    way = speed * np.array([math.cos(angle), math.sin(angle)])
    return np.array([world.step(way if t < steps else np.zeros(2)) for t in range(total)])


def film(world, rng=None):
    """The puck's xy in the FRAMES of all TEST_PUSHES [pushes, frames, 2], with the camera's noise if
    a generator is given."""
    out = np.array([hit(world, *p, total=FRAMES[-1] + 1)[list(FRAMES), 3:5] for p in TEST_PUSHES])
    return out if rng is None else out + rng.normal(0, FILM_NOISE, out.shape)
