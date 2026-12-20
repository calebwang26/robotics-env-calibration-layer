"""Object shapes for the push scene: box, cylinder (standing on end) & L-shape.

Every shape is 6 cm tall; only the outline seen from above varies. A shape is
placed relative to the *tracked point*, the point whose x & y are recorded &
from which the center of mass (com_x, com_y) is measured. For a true shape that
is the center of its outline area, where the center of mass of a uniform object
would be. A wrong shape in the simulator keeps the same tracked point, so the
two recordings still follow the same spot on the object.
"""

from dataclasses import dataclass, replace

import numpy as np

HALF_HEIGHT = 0.03
KINDS = ("box", "cylinder", "ell")
# Pushes start 11 cm from the tracked point with a 1.5 cm pusher, so anything
# reaching beyond 9.5 cm would overlap it.
MAX_REACH = 0.09
SIZE_ERROR = 0.1  # std of ln(assumed / true size), per side


@dataclass(frozen=True)
class Shape:
    """hx, hy  half the outline's width & depth, in m (a cylinder's radius, twice)
    arm     width of an L's two arms
    x, y    center of the outline, relative to the tracked point"""

    kind: str
    hx: float
    hy: float
    arm: float = 0.0
    x: float = 0.0
    y: float = 0.0

    def parts(self):
        """The shape as boxes & cylinders: [(type, (x, y), half sizes)]."""
        if self.kind == "box":
            return [("box", (self.x, self.y), (self.hx, self.hy, HALF_HEIGHT))]
        if self.kind == "cylinder":
            return [("cylinder", (self.x, self.y), (self.hx, HALF_HEIGHT))]
        # A bar along the bottom & a foot up the left side.
        a, foot = self.arm / 2, self.hy - self.arm / 2
        return [("box", (self.x, self.y - self.hy + a), (self.hx, a, HALF_HEIGHT)),
                ("box", (self.x - self.hx + a, self.y + a), (a, foot, HALF_HEIGHT))]

    def reach(self):
        """Distance from the tracked point to the far corner of the outline."""
        if self.kind == "cylinder":
            return np.hypot(self.x, self.y) + self.hx
        return np.hypot(abs(self.x) + self.hx, abs(self.y) + self.hy)

    def outline_box(self):
        """The box this shape just fits in, which is what scenes/builder.py
        puts in the simulator for every object."""
        return replace(self, kind="box", arm=0.0)

    def unit_inertia(self):
        """Inertia about the center of the shape's area for 1 kg, evenly filled.
        An L's small x-y cross term is left out: it only matters when tipping."""
        weight, center, own = [], [], []
        for kind, p, s in self.parts():
            if kind == "box":
                x, y, z = s
                weight.append(x * y * 4)
                own.append([(y * y + z * z) / 3, (x * x + z * z) / 3, (x * x + y * y) / 3])
            else:
                r, z = s
                weight.append(np.pi * r * r)
                own.append([r * r / 4 + z * z / 3, r * r / 4 + z * z / 3, r * r / 2])
            center.append(p)
        weight, center = np.array(weight) / sum(weight), np.array(center)
        dx, dy = (center - weight @ center).T
        return weight @ (np.array(own) + np.stack([dy**2, dx**2, dx**2 + dy**2], -1))

    def to_row(self):
        """As numbers, to store next to the recordings."""
        return [KINDS.index(self.kind), self.hx, self.hy, self.arm, self.x, self.y]


def from_row(row):
    """Inverse of to_row. Sizes are whole tenths of a mm, so float32 loses nothing."""
    return Shape(KINDS[int(row[0])], *(round(float(v), 4) for v in row[1:]))


def _shape(kind, hx, hy, arm=0.0, x=0.0, y=0.0):
    return Shape(kind, *(round(float(v), 4) for v in (hx, hy, arm, x, y)))


def ell(hx, hy, arm):
    """An L whose tracked point is the center of its area."""
    s = Shape("ell", hx, hy, arm)
    area = np.array([4 * h[0] * h[1] for _, _, h in s.parts()])
    x, y = area @ np.array([p for _, p, _ in s.parts()]) / area.sum()
    return _shape("ell", hx, hy, arm, -x, -y)


def sample_shape(rng, kinds):
    """A random kind & size. Outlines run from about 8 to 14 cm."""
    kind = kinds[rng.integers(len(kinds))]
    while True:
        if kind == "box":
            s = _shape("box", rng.uniform(0.045, 0.07), rng.uniform(0.03, 0.055))
        elif kind == "cylinder":
            r = rng.uniform(0.04, 0.065)
            s = _shape("cylinder", r, r)
        else:
            s = ell(rng.uniform(0.045, 0.06), rng.uniform(0.04, 0.05), rng.uniform(0.03, 0.045))
        if s.reach() <= MAX_REACH:
            return s


def wrong_size(rng, shape):
    """The same shape measured badly: each side off by about 10%."""
    fx, fy = np.exp(SIZE_ERROR * rng.normal(size=2))
    hx = max(shape.hx * fx, 0.035)
    hy = hx if shape.kind == "cylinder" else max(shape.hy * fy, 0.025)
    s = replace(shape, hx=hx, hy=hy)
    if s.reach() > MAX_REACH:  # shrink until the pusher has room again
        k = (MAX_REACH - np.hypot(s.x, s.y)) / np.hypot(s.hx, s.hy)
        s = replace(s, hx=s.hx * k, hy=s.hy * k)
    return _shape(s.kind, s.hx, s.hy, s.arm, s.x, s.y)


def wrong_shape(rng, shape):
    """A mistaken shape for training: always the wrong size & half the time also
    the wrong kind (a box taken for a cylinder, anything else for its outline box)."""
    if rng.uniform() < 0.5:
        if shape.kind == "box":
            r = (shape.hx + shape.hy) / 2
            shape = replace(shape, kind="cylinder", hx=r, hy=r)
        else:
            shape = shape.outline_box()
    return wrong_size(rng, shape)
