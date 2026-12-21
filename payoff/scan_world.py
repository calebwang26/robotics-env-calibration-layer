"""The scan-aware planning world (tracker item C12).

Benchmark v1 (payoff/bench_v1.py) made "reality" the object's scanned shape while
the planner, CMA-ES & the editor still simulated a box of the measured size. Here
the planner's world gets the same scanned collision shape as reality:

    shape     the posed scan, exactly as reality has it (bench_v1.reality_xml):
              convex hull of at most 128 vertices, several contact points per contact
    mass, friction, com_x, com_y   the four numbers being estimated, as in the box world;
              com_x & com_y are measured from the scan's bounding-box center
    com height & inertia   from the scan at one density (as reality), the inertia
              scaled to the believed mass
    contact   the PLANNER's settings (payoff/env.py): pusher friction 0.3, condim 3,
              elliptic cone. What still differs from reality: those contact settings,
              camera noise & the four numbers themselves.

`ScanSim` has the same methods as payoff.env.Simulator, so the planner, CMA-ES
(payoff/calibrate.py) & the editor (payoff/editor.py) run in it unchanged. Its
`size` is the scan's bounding box.

`editor_context` is what an editor trained on scans reads about the shape (8
numbers, `scan_context`); the C6 editor reads 3 (the size) & is not used here.
"""

import copy
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from payoff import bench_v1 as bv
from payoff import mismatch
from payoff.env import (_OWN, BOX_ID, BOX_QUAT, BOX_XY, LOST_DISTANCE, PUSHER_BOX_FRICTION, Simulator,
                        initial_state, pushing_xml)
from scenes.builder import COM_MAX_FRACTION

CTX_DIM = 8  # scan_context's length


def planner_xml(obj, scale=None):
    """Reality's XML (the posed scan) with the planner's contact settings put back.
    scale: optional per-axis factors for the mesh (training shapes, payoff/scan_editor.py)."""
    root = ET.fromstring(bv.reality_xml(obj))
    box = ET.fromstring(pushing_xml(obj["size"]))
    root.find("option").set("cone", box.find("option").get("cone"))
    geom = root.find(f".//body[@name='{BOX_ID}']/geom")
    geom.attrib.pop("condim")
    geom.set("friction", box.find(f".//body[@name='{BOX_ID}']/geom").get("friction"))
    f = PUSHER_BOX_FRICTION
    root.find("contact/pair").set("friction", f"{f} {f} 0.005 0.0001 0.0001")
    if scale is not None:
        root.find("asset/mesh").set("scale", " ".join(repr(float(s)) for s in scale))
    return ET.tostring(root, encoding="unicode")


def scan_context(obj):
    """What the scan says about the shape, for the editor (CTX_DIM numbers):
    log of the bounding box's sides / 10 cm (as the C6 editor's 3), how much of the
    bounding rectangle the footprint fills, the scan's own center of mass (one
    density) as a share of each side from the box center, & log of its spin inertia
    per kg against a box's of the same size."""
    sx, sy, sz = obj["scan_size"]
    hull = np.array(obj["footprint"])
    area = 0.5 * abs(np.dot(hull[:, 0], np.roll(hull[:, 1], -1)) - np.dot(hull[:, 1], np.roll(hull[:, 0], -1)))
    izz = np.array(obj["inertia"])[2, 2] / obj["mass_kg"]
    com = np.array(obj["com"]) / np.array(obj["scan_size"])
    return np.array([*np.log(np.array(obj["scan_size"]) / 0.1), area / (sx * sy), *com,
                     math.log(izz / ((sx * sx + sy * sy) / 12))], dtype=np.float32)


def true_numbers(obj, friction):
    """The scan world's numbers closest to reality: the true mass & friction & the
    scan's center of mass in x & y (kept inside the calibrators' range, 0.9 of each
    half side)."""
    lim = COM_MAX_FRACTION * np.array(obj["scan_size"][:2]) / 2
    com = np.clip(obj["com"][:2], -lim, lim)
    return {"friction": friction, "mass": obj["mass_kg"], "com_x": float(com[0]), "com_y": float(com[1])}


class ScanSim(bv.RealSim):
    """The planner's simulator on the posed scan. model_with takes the four numbers
    ({"friction", "mass", "com_x", "com_y"}), as payoff.env.Simulator's does.
    reality: robot & surface settings (payoff.mismatch.Reality) every world built here
    gets, as in Simulator (A19); None keeps the planner's own (C12, unchanged)."""

    def __init__(self, obj, nthread=1, scale=None, reality=None):
        Simulator.__init__(self, nthread=nthread, size=tuple(obj["scan_size"]), reality=reality)
        self.base = mujoco.MjModel.from_xml_string(planner_xml(obj, scale))
        self.base.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self._datas = [mujoco.MjData(self.base) for _ in range(self.nthread)]
        self.footprint = np.array(obj["footprint"])
        self.geom, self.body = self.base.geom(BOX_ID).id, self.base.body(BOX_ID).id
        # A mesh geom's size is its equivalent inertia box, not its bounding box; the
        # planner reads the object's size from here (payoff.env.size_of), so put the
        # bounding box in. MuJoCo collides meshes by their vertices, not by this.
        self.base.geom_size[self.geom] = np.array(self.size) / 2
        self.unit_inertia = self.base.body_inertia[self.body] / self.base.body_mass[self.body]
        self.com_z = float(self.base.body_ipos[self.body, 2])
        self.editor_context = scan_context(obj)
        # Where plans & test pushes start (payoff.calibrate.start_state); None = upright
        # at the origin. The benchmark sets it to reality's resting pose, as observed.
        self.start = None
        # Tilted further than this counts as lost when the planner scores a plan.
        self.tilt_lost = bv.TILT_LOST

    def model_with(self, params, reality=_OWN):
        """A copy of the world with these four numbers; the inertia is the scan's at that
        mass. reality: as payoff.env.Simulator.model_with."""
        model = copy.copy(self.base)
        mismatch.apply(model, self.reality if reality is _OWN else reality)
        b = self.body
        model.body_mass[b] = params["mass"]
        model.body_inertia[b] = self.unit_inertia * params["mass"]
        model.body_ipos[b] = [params["com_x"], params["com_y"], self.com_z]
        model.geom_friction[self.geom, 0] = params["friction"]
        mujoco.mj_setConst(model, mujoco.MjData(model))  # as scenes.builder.apply_params
        model.stat.meaninertia = model.dof_M0.mean()
        model.stat.meanmass = model.body_mass[1:].mean()
        return model

    def error(self, states, target_xy):
        """The planner's distance to the target, [n] m, scored as reality scores it
        (bench_v1.real_error): LOST_DISTANCE if blown up, 1 m away or tilted past 30
        degrees. The box world's test (payoff.env.box_error: the center back at its
        resting height within 5 mm) would call a scan that rocks or settles a little
        differently lost, so every plan would look equally bad."""
        d = np.linalg.norm(states[:, BOX_XY] - target_xy, axis=1)
        with np.errstate(invalid="ignore"):
            ok = (np.isfinite(states).all(axis=1) & (d < LOST_DISTANCE)
                  & (bv.tilt_of(states[:, BOX_QUAT]) <= self.tilt_lost))
        return np.where(ok, d, LOST_DISTANCE)

    def seen(self, real_state):
        """What the planner is told: the object at rest in reality's observed pose
        (position & full orientation; a scan rests a little tilted & is sensitive to it),
        the pusher parked. C10's box planner is told x, y & angle only (bench_v1.seen_as_box)."""
        state = initial_state(self.base)
        state[1:8] = real_state[1:8]  # the object's x, y, z & orientation
        return state
