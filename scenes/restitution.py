"""Bounciness for MuJoCo: from a coefficient of restitution to contact settings.

Tracker item B25. See the "Bounce" section of scenes/README.md.

What this is. MuJoCo has no restitution parameter. A contact in MuJoCo is a
soft constraint: while two bodies overlap, the solver pushes them apart as if
a spring & a damper sat between them. How bouncy the contact is follows from
how strong the damper is next to the spring. This module works out the spring
& damper that give a wanted restitution e (rebound speed / impact speed), in
the form MuJoCo takes them:

    solref = (-stiffness, -damping)      MuJoCo's "direct" format
    solimp = (d, d, ...)                 a constant impedance d

Why those two. With a constant impedance, MuJoCo's contact rule reduces
exactly to a spring-damper acting on the body's ACCELERATION:

    while overlapping & pushing:   r'' = -stiffness * r - damping * r' - (1 - d) * g

where r is the gap (negative = overlap). Mass does not appear, so the same
numbers give the same bounce for a 10 g & a 10 kg object. The contact can
push but never pull, so the body leaves as soon as the push reaches zero,
which is before the spring is back to its rest length. A spring-damper that
lets go at zero force has a known restitution (Schwager & Poschel 2007):

    e = exp(-zeta / sqrt(1 - zeta^2) * atan2(2 zeta sqrt(1 - zeta^2), 2 zeta^2 - 1))

with damping ratio zeta = damping / (2 sqrt(stiffness)). (The textbook
half-cycle formula exp(-pi zeta / sqrt(1 - zeta^2)) assumes the contact can
pull & is badly wrong for low bounce: it gives 0.10 where MuJoCo gives 0.25.)
`damping_ratio_for` inverts that formula; the stiffness then follows from how
long the contact should last, which has to be several simulation steps.

Where it breaks (measured; table in RESULTS.md "B25" & scenes/README.md):
  * A soft contact sinks in, & climbing back out of that dent against gravity
    costs speed. The loss matters when the dent is not small next to the
    rebound height, i.e. for low bounce, low drops or a long contact time.
    `predicted_restitution` computes it, & passing `impact_speed` to
    `bounce_contact` corrects for it at that one speed.
  * The contact must last several time steps. At the scene builder's 5 ms
    step that means a contact tens of milliseconds long & a dent of
    millimetres to centimetres: crisp bounces need a smaller step.
  * Only a square-on impact follows e. A box landing on a corner trades
    falling speed for spin, in simulation as in life.

What it connects to: `physest/materials/restitution.py` supplies an estimate
of e; this module turns a value of e into contact settings; nothing here
edits `scenes/builder.py`. The formulas need only the standard library;
MuJoCo is imported only by `drop_test`, the check that measures a bounce.
"""

import math
from dataclasses import dataclass

GRAVITY = 9.81

# Smallest & largest restitution the mapping accepts. Below 0.02 the damping
# ratio passes 3.5 & the damper is so strong that the solver, not the formula,
# decides what happens; ask for 0.02 & call it "does not bounce". Above 0.99
# the damping is under 0.3% of critical & round-off in the step decides.
MIN_RESTITUTION = 0.02
MAX_RESTITUTION = 0.99

# How many simulation steps one contact should last. Measured in
# `python -m scenes.restitution`: 10 steps keeps the achieved e within about
# 0.02 of the target; 5 steps is visibly off; under 3 the bounce is noise.
DEFAULT_STEPS_PER_CONTACT = 10

# The constant impedance. Any value below 1 gives the same bounce (measured);
# it only sets how far a RESTING object sinks: (1 - d) * g / stiffness.
DEFAULT_IMPEDANCE = 0.95


def _exit_angle(zeta):
    """Phase (in units of the damped frequency) at which the push reaches zero.

    Works for any zeta > 0; the three cases are the under-, critically &
    over-damped spring. Returned as (decay exponent, time * natural frequency)
    so both the restitution & the contact time can be read off.
    """
    if zeta < 0:
        raise ValueError(f"damping ratio must be >= 0, got {zeta}")
    if zeta == 0:
        return 0.0, math.pi
    if abs(zeta - 1) < 1e-9:
        return 2.0, 2.0
    if zeta < 1:
        s = math.sqrt(1 - zeta * zeta)
        theta = math.atan2(2 * zeta * s, 2 * zeta * zeta - 1)   # in (0, pi)
        return zeta / s * theta, theta / s
    s = math.sqrt(zeta * zeta - 1)
    theta = math.log((zeta + s) / (zeta - s))
    return zeta / s * theta, theta / s


def restitution_of(damping_ratio):
    """Restitution of a spring-damper contact that lets go at zero force.

    Exact for MuJoCo's contact with constant impedance when gravity is
    negligible during the contact. 0 -> 1.0 (no damper), 1 -> exp(-2) = 0.135:
    "critically damped" is not "no bounce". (MuJoCo's default contact shows no
    bounce on a drop only because its 20 ms time constant makes a dent deeper
    than that small rebound can climb out of; table 8 of `main`.)
    """
    return math.exp(-_exit_angle(damping_ratio)[0])


def contact_time_factor(damping_ratio):
    """Contact duration times the natural frequency sqrt(stiffness).

    pi for no damping (half an oscillation), shorter with more damping
    because the contact lets go earlier.
    """
    return _exit_angle(damping_ratio)[1]


def damping_ratio_for(restitution):
    """The damping ratio whose contact has this restitution (inverse of
    `restitution_of`, by bisection: the formula has no closed-form inverse)."""
    if not MIN_RESTITUTION <= restitution <= MAX_RESTITUTION:
        raise ValueError(
            f"restitution must be between {MIN_RESTITUTION} & {MAX_RESTITUTION}, "
            f"got {restitution}; clip it first (see the notes at the top of this file)")
    low, high = 0.0, 50.0          # restitution_of falls steadily from 1 to about 1e-4
    for _ in range(80):
        mid = (low + high) / 2
        if restitution_of(mid) > restitution:
            low = mid
        else:
            high = mid
    return (low + high) / 2


@dataclass(frozen=True)
class BounceContact:
    """Contact settings for one wanted restitution.

    restitution    the target e
    contact_time   how long the contact lasts, in seconds (ignoring gravity)
    damping_ratio  zeta = damping / (2 sqrt(stiffness))
    stiffness      spring, in 1/s^2 (an acceleration per metre of overlap)
    damping        damper, in 1/s
    impedance      the constant d written into solimp
    """

    restitution: float
    contact_time: float
    damping_ratio: float
    stiffness: float
    damping: float
    impedance: float = DEFAULT_IMPEDANCE

    @property
    def solref(self):
        """MuJoCo's direct format: both numbers negative."""
        return (-self.stiffness, -self.damping)

    @property
    def solimp(self):
        """Constant impedance: d0 = dmax, so the width & shape do not matter."""
        return (self.impedance, self.impedance, 0.001, 0.5, 2.0)

    def attributes(self):
        """The two XML attributes, ready for a <pair> or a <geom>."""
        return {"solref": " ".join(f"{x:.9g}" for x in self.solref),
                "solimp": " ".join(f"{x:.9g}" for x in self.solimp)}

    def max_penetration(self, impact_speed):
        """Deepest overlap during an impact at this speed, in metres (gravity
        ignored). This is the price of a long contact: speed * time / 3 or so."""
        return _spring_damper(self, impact_speed, gravity=0.0)[1]

    def resting_penetration(self, gravity=GRAVITY):
        """How far an object at rest sinks into the surface, in metres."""
        return (1 - self.impedance) * gravity / self.stiffness


def bounce_contact(restitution, timestep, steps_per_contact=DEFAULT_STEPS_PER_CONTACT,
                   contact_time=None, impedance=DEFAULT_IMPEDANCE, impact_speed=None,
                   gravity=GRAVITY):
    """Contact settings that give `restitution` in a simulation run at `timestep`.

    restitution        target e, MIN_RESTITUTION to MAX_RESTITUTION
    timestep           the simulation step, seconds
    steps_per_contact  how many steps one contact should last (default 10)
    contact_time       give the duration directly instead (seconds)
    impact_speed       if given (m/s), correct for the speed lost climbing out
                       of the dent under gravity, so the target is met AT THIS
                       SPEED. Without it the target is met for fast impacts &
                       undershot for slow ones.
    """
    if timestep <= 0:
        raise ValueError(f"timestep must be positive, got {timestep}")
    if contact_time is None:
        contact_time = steps_per_contact * timestep
    if contact_time < 2 * timestep:
        raise ValueError(
            f"contact_time {contact_time} s is under 2 time steps ({timestep} s each): "
            f"the bounce would be decided by the integrator, not by these settings")
    if not 0 < impedance < 1:
        raise ValueError(f"impedance must be between 0 & 1, got {impedance}")

    def build(e):
        zeta = damping_ratio_for(e)
        omega = contact_time_factor(zeta) / contact_time      # natural frequency
        return BounceContact(restitution=restitution, contact_time=contact_time,
                             damping_ratio=zeta, stiffness=omega * omega,
                             damping=2 * zeta * omega, impedance=impedance)

    contact = build(restitution)
    if impact_speed is None:
        return contact
    if impact_speed <= 0:
        raise ValueError(f"impact_speed must be positive, got {impact_speed}")
    # Ask the formula for a little MORE bounce until the bounce predicted with
    # gravity matches the target. predicted_restitution rises with e, so
    # bisection finds it; if even the bounciest contact falls short, say so.
    if predicted_restitution(build(MAX_RESTITUTION), impact_speed, gravity) < restitution:
        raise ValueError(
            f"restitution {restitution} cannot be reached at {impact_speed} m/s with a "
            f"{contact_time} s contact: the dent is too deep to climb out of. "
            f"Use a shorter contact (a smaller time step)")
    low, high = restitution, MAX_RESTITUTION
    for _ in range(40):
        mid = (low + high) / 2
        if predicted_restitution(build(mid), impact_speed, gravity) < restitution:
            low = mid
        else:
            high = mid
    return build((low + high) / 2)


def _spring_damper(contact, impact_speed, gravity=GRAVITY, n=4000):
    """Integrate one impact under MuJoCo's contact rule; return (e, max dent).

    A stand-alone copy of what the simulator does to a body falling straight
    down, written out so the bounce can be predicted without running it:

        unforced acceleration        a0   = -g
        reference acceleration       aref = -(damping / d) r' - (stiffness / d) r
        the contact pushes only if   aref > a0
        then                         r''  = (1 - d) a0 + d aref
        otherwise (still overlapping, but not pushing)   r'' = a0

    Starts at first touch (r = 0, moving down) & stops when the body is back
    out (r > 0) or has come to rest in the dent. Semi-implicit Euler with a
    step far below the contact time.
    """
    d, k, b = contact.impedance, contact.stiffness, contact.damping
    dt = contact.contact_time / n
    r, v, deepest = 0.0, -impact_speed, 0.0
    for _ in range(40 * n):
        a0 = -gravity
        aref = -(b / d) * v - (k / d) * r
        a = (1 - d) * a0 + d * aref if aref > a0 else a0
        v += a * dt
        r += v * dt
        deepest = min(deepest, r)
        if r > 0:
            return max(v, 0.0) / impact_speed, -deepest
    return 0.0, -deepest          # never left: it settled in the dent


def predicted_restitution(contact, impact_speed, gravity=GRAVITY):
    """The restitution MuJoCo should actually show at this impact speed.

    Lower than `contact.restitution` because the body has to climb out of the
    dent against gravity after the contact stops pushing. Equal to it when
    gravity is 0. Does not include time-step error.
    """
    if impact_speed <= 0:
        raise ValueError(f"impact_speed must be positive, got {impact_speed}")
    return _spring_damper(contact, impact_speed, gravity)[0]


def drop_scene_xml(contact, drop_height, timestep, mass=0.1, shape="sphere", half_size=0.02,
                   use_pair=True, tilt_deg=0.0, integrator="Euler"):
    """A one-object drop test as MuJoCo XML: a ball or box above a floor.

    use_pair=True writes the settings on an explicit <contact><pair>, which
    overrides both geoms. use_pair=False writes them on the object's geom with
    priority 1, so they win over the floor's defaults. (A scene from
    `scenes/builder.py` has pairs, which ignore the geom's settings.) The object starts with its lowest point
    `drop_height` above the floor.
    """
    att = contact.attributes()
    solver = f'solref="{att["solref"]}" solimp="{att["solimp"]}"'
    if shape == "sphere":
        geom = f'type="sphere" size="{half_size}"'
        lowest = half_size
    elif shape == "box":
        geom = f'type="box" size="{half_size} {half_size} {half_size}"'
        t = math.radians(tilt_deg)
        lowest = half_size * (math.cos(t) + math.sin(t))   # a corner hangs lower when tilted
    else:
        raise ValueError(f"shape must be 'sphere' or 'box', got {shape!r}")
    on_geom = "" if use_pair else f' priority="1" {solver}'
    pair = (f'<contact><pair geom1="floor" geom2="obj" condim="3" {solver}/></contact>'
            if use_pair else "")
    half = math.radians(tilt_deg) / 2
    quat = f"{math.cos(half):.9g} 0 {math.sin(half):.9g} 0"
    return f"""<mujoco>
  <option timestep="{timestep!r}" integrator="{integrator}" cone="elliptic"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="obj" pos="0 0 {drop_height + lowest!r}" quat="{quat}">
      <freejoint/>
      <geom name="obj" {geom} mass="{mass!r}"{on_geom}/>
    </body>
  </worldbody>
  {pair}
</mujoco>"""


def drop_test(contact, drop_height, timestep, mass=0.1, shape="sphere", half_size=0.02,
              use_pair=True, tilt_deg=0.0, integrator="Euler", gravity=GRAVITY):
    """Drop the object in MuJoCo & measure the first bounce.

    Returns a dict:
      e_speed        rebound speed / impact speed, both read at the moment the
                     object's lowest point crosses the floor level
      e_height       sqrt(rebound height / drop height), the way a drop test
                     in a lab measures it
      rebound_height metres, lowest point above the floor at the top of the bounce
      impact_speed   m/s
      contact_steps  how many steps the first contact lasted
      max_penetration metres
    """
    import mujoco   # only the check needs the simulator

    model = mujoco.MjModel.from_xml_string(drop_scene_xml(
        contact, drop_height, timestep, mass=mass, shape=shape, half_size=half_size,
        use_pair=use_pair, tilt_deg=tilt_deg, integrator=integrator))
    model.opt.gravity[2] = -gravity
    data = mujoco.MjData(model)
    t = math.radians(tilt_deg)
    lowest = half_size * ((math.cos(t) + math.sin(t)) if shape == "box" else 1.0)

    fall_time = math.sqrt(2 * drop_height / gravity)
    # Long enough to fall, bounce & reach the top of even a perfect bounce.
    n_steps = int((2.2 * fall_time + 4 * contact.contact_time) / timestep) + 20
    gap = []      # lowest point above the floor (exact for the sphere & the flat box)
    speed = []    # vertical speed of the centre
    touching = []
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        gap.append(data.qpos[2] - lowest)
        speed.append(data.qvel[2])
        touching.append(data.ncon > 0)
    if True not in touching:
        raise RuntimeError("the object never reached the floor; drop_height too large?")
    first = touching.index(True)
    last = first
    while last < n_steps and touching[last]:
        last += 1
    if last >= n_steps:
        # It never left the floor: no bounce at all.
        return {"e_speed": 0.0, "e_height": 0.0, "rebound_height": 0.0,
                "impact_speed": -speed[first - 1], "contact_steps": last - first,
                "max_penetration": -min(gap[first:])}
    impact_speed = -speed[first - 1]
    top = last
    while top < n_steps - 1 and speed[top] > 0:
        top += 1
    rebound = max(gap[top], 0.0)
    return {"e_speed": max(speed[last], 0.0) / impact_speed,
            "e_height": math.sqrt(rebound / drop_height),
            "rebound_height": rebound,
            "impact_speed": impact_speed,
            "contact_steps": last - first,
            "max_penetration": -min(gap[first:last])}


def _row(label, target, result, predicted=None):
    extra = "" if predicted is None else f"  predicted {predicted:.3f}"
    return (f"  {label:34s} target {target:.2f}  got {result['e_height']:.3f}  "
            f"(error {result['e_height'] - target:+.3f})  contact {result['contact_steps']:3d} steps  "
            f"dent {result['max_penetration'] * 1000:6.2f} mm{extra}")


def main():
    """Print the verification tables quoted in RESULTS.md & scenes/README.md."""
    targets = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)

    print("1. Converged: time step 0.02 ms, 2 ms contact, sphere, 0.1 kg, drop 0.30 m")
    for e in targets:
        c = bounce_contact(e, timestep=2e-5, contact_time=2e-3)
        print(_row(f"zeta {c.damping_ratio:.3f}", e, drop_test(c, 0.30, 2e-5),
                   predicted_restitution(c, math.sqrt(2 * GRAVITY * 0.30))))

    print("\n1b. The same contact at a 0.1 ms step (about 20 to 50 steps per contact)")
    for e in targets:
        c = bounce_contact(e, timestep=1e-4, contact_time=2e-3)
        print(_row(f"zeta {c.damping_ratio:.3f}", e, drop_test(c, 0.30, 1e-4)))

    print("\n1c. Scatter: the error depends on where inside a step the impact falls.")
    print("    21 drop heights from 0.25 to 0.35 m, dt 1 ms, speed-corrected for 0.30 m")
    for n in (10, 20):
        for e in (0.2, 0.5, 0.8):
            c = bounce_contact(e, timestep=1e-3, steps_per_contact=n,
                               impact_speed=math.sqrt(2 * GRAVITY * 0.30))
            errs = [drop_test(c, 0.25 + 0.005 * i, 1e-3)["e_height"] - e for i in range(21)]
            print(f"  {n:2d} steps per contact, target {e:.1f}: mean error {sum(errs) / 21:+.3f}, "
                  f"worst {max(errs, key=abs):+.3f}, dent "
                  f"{c.max_penetration(math.sqrt(2 * GRAVITY * 0.30)) * 1000:.1f} mm")

    print("\n2. Same settings, no gravity correction, across drop heights (target 0.5 & 0.2)")
    for e in (0.5, 0.2):
        c = bounce_contact(e, timestep=1e-4, contact_time=2e-3)
        for h in (0.01, 0.05, 0.30, 1.0):
            print(_row(f"drop {h:.2f} m", e, drop_test(c, h, 1e-4),
                       predicted_restitution(c, math.sqrt(2 * GRAVITY * h))))

    print("\n3. Time step: 10 steps per contact, drop 0.30 m, with & without the speed correction")
    v = math.sqrt(2 * GRAVITY * 0.30)
    for dt in (0.0005, 0.001, 0.002, 0.005):
        for e in (0.2, 0.5, 0.8):
            plain = bounce_contact(e, timestep=dt)
            print(_row(f"dt {dt * 1000:.1f} ms plain", e, drop_test(plain, 0.30, dt),
                       predicted_restitution(plain, v)))
            try:
                fixed = bounce_contact(e, timestep=dt, impact_speed=v)
                print(_row(f"dt {dt * 1000:.1f} ms corrected for 2.4 m/s", e,
                           drop_test(fixed, 0.30, dt)))
            except ValueError as err:
                print(f"  dt {dt * 1000:.1f} ms corrected: not possible ({str(err)[:60]}...)")

    print("\n4. Steps per contact (dt 1 ms, target 0.5, drop 0.30 m, corrected)")
    for n in (2, 3, 5, 10, 20, 40):
        c = bounce_contact(0.5, timestep=1e-3, steps_per_contact=n, impact_speed=v)
        print(_row(f"{n} steps asked", 0.5, drop_test(c, 0.30, 1e-3)))

    print("\n5. Mass (dt 0.1 ms, 2 ms contact, target 0.5, drop 0.30 m)")
    c = bounce_contact(0.5, timestep=1e-4, contact_time=2e-3)
    for mass in (0.001, 0.1, 10.0):
        print(_row(f"mass {mass} kg", 0.5, drop_test(c, 0.30, 1e-4, mass=mass)))

    print("\n6. Shape & how the settings are attached (same contact as 5)")
    print(_row("sphere, explicit pair", 0.5, drop_test(c, 0.30, 1e-4)))
    print(_row("sphere, on the geom with priority", 0.5, drop_test(c, 0.30, 1e-4, use_pair=False)))
    print(_row("box landing flat", 0.5, drop_test(c, 0.30, 1e-4, shape="box")))
    print(_row("box tilted 20 degrees", 0.5, drop_test(c, 0.30, 1e-4, shape="box", tilt_deg=20)))
    print(_row("sphere, implicitfast integrator", 0.5,
               drop_test(c, 0.30, 1e-4, integrator="implicitfast")))

    print("\n7. Tabletop drops at usable time steps: 10 steps per contact, speed-corrected,")
    print("   11 drop heights within 10% of the nominal one (mean & worst error in e)")
    for dt in (0.0005, 0.002, 0.005):
        for h in (0.02, 0.05, 0.10, 0.30):
            speed = math.sqrt(2 * GRAVITY * h)
            cells = []
            for e in (0.2, 0.5, 0.8):
                c = bounce_contact(e, timestep=dt, impact_speed=speed)
                errs = [drop_test(c, h * (1 + 0.02 * i), dt)["e_height"] - e for i in range(-5, 6)]
                cells.append(f"e {e}: {sum(errs) / 11:+.3f} / {max(errs, key=abs):+.3f}, "
                             f"dent {c.max_penetration(speed) * 1000:4.1f} mm")
            print(f"  dt {dt * 1000:.1f} ms, drop {h:.2f} m | " + " | ".join(cells))

    print("\n8. MuJoCo's default contact (solref 0.02 1, default solimp), for comparison")
    import mujoco
    for dt in (0.001, 0.005):
        xml = drop_scene_xml(c, 0.30, dt).replace(
            f'solref="{c.attributes()["solref"]}" solimp="{c.attributes()["solimp"]}"', "")
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        zs, vs = [], []
        for _ in range(int(1.0 / dt)):
            mujoco.mj_step(model, data)
            zs.append(data.qpos[2] - 0.02)
            vs.append(data.qvel[2])
        i = next(i for i, z in enumerate(zs) if z < 0)
        rebound = max(max(zs[i:]), 0.0)
        print(f"  dt {dt * 1000:.0f} ms: rebound {rebound * 1000:.2f} mm from 300 mm, "
              f"e = {math.sqrt(rebound / 0.30):.3f}")


if __name__ == "__main__":
    main()
