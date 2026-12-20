"""Mass properties of an object given as a cloud of small cells (tracker item B23).

XDen-1K describes each object as a list of filled grid cells, each with a
density reconstructed from X-rays. This file turns such a list into the same
numbers `mass_properties.py` gets from a mesh, in two flavours:

    the X-ray-derived answer   every cell weighted by its own density
    the uniform-density guess  every cell weighted the same, & closed-off
                               hollow spaces filled in

The second is what a surface scan can know: a camera sees the outside of a
sealed bottle, not that it is empty. Comparing the two is how B23 measures
how wrong the uniform-density assumption is. See `xden_check.py`.
"""

import numpy as np

# The cells of some XDen objects sit on a grid that is turned relative to the
# x, y, z axes. Sorting them into an axis-aligned grid of the same cell size
# would leave pinholes in solid walls. Bins twice as wide always catch at
# least one cell wherever there is material, so walls stay closed.
COARSE = 2.0


def enclosed_empty(occupied):
    """Empty cells that cannot be reached from outside the grid.

    occupied  [nx, ny, nz] booleans
    Returns the same shape: True for empty cells sealed in by occupied ones
    (moving face to face, never diagonally).

    A "flood fill": start from the empty cells on the grid's border & keep
    spreading to empty neighbours until nothing changes. Whatever empty space
    the flood never reached is sealed in.
    """
    occupied = np.asarray(occupied, dtype=bool)
    # One spare layer all round, so the flood can walk around the object.
    empty = np.pad(~occupied, 1, constant_values=True)
    reached = np.zeros_like(empty)
    reached[0], reached[-1] = True, True
    reached[:, 0], reached[:, -1] = True, True
    reached[:, :, 0], reached[:, :, -1] = True, True
    while True:
        grown = reached.copy()
        grown[1:] |= reached[:-1]
        grown[:-1] |= reached[1:]
        grown[:, 1:] |= reached[:, :-1]
        grown[:, :-1] |= reached[:, 1:]
        grown[:, :, 1:] |= reached[:, :, :-1]
        grown[:, :, :-1] |= reached[:, :, 1:]
        grown &= empty
        if (grown == reached).all():
            break
        reached = grown
    return (empty & ~reached)[1:-1, 1:-1, 1:-1]


def cavity_cells(xyz, step, coarse=COARSE):
    """Centers of the sealed hollow spaces inside a cloud of filled cells.

    xyz   [n, 3] centers of the filled cells
    step  their spacing
    Returns ([m, 3] centers of coarse cells that hold no material & are sealed
    in, the coarse cell's edge length).
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    edge = coarse * step
    lo = xyz.min(axis=0) - 0.5 * step
    index = np.floor((xyz - lo) / edge).astype(np.int64)
    occupied = np.zeros(index.max(axis=0) + 1, dtype=bool)
    occupied[tuple(index.T)] = True
    sealed = np.argwhere(enclosed_empty(occupied))
    return lo + (sealed + 0.5) * edge, edge


def cell_properties(xyz, mass, edge):
    """Total mass, center of mass & inertia tensor of a set of small cubes.

    xyz   [n, 3] cube centers
    mass  [n] mass of each cube (or weights; the results scale with them)
    edge  [n] or one number: each cube's edge length
    Returns (total mass, center of mass [3], inertia [3, 3] about that center).
    Each cube's own spread (mass * edge^2 / 6 about any axis through its
    center) is included, so coarse cubes are not treated as points.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    mass = np.broadcast_to(np.asarray(mass, dtype=np.float64), (len(xyz),))
    edge = np.broadcast_to(np.asarray(edge, dtype=np.float64), (len(xyz),))
    total = mass.sum()
    com = (xyz * mass[:, None]).sum(axis=0) / total
    r = xyz - com
    second = (r * mass[:, None]).T @ r
    inertia = np.trace(second) * np.eye(3) - second
    inertia += (mass * edge ** 2).sum() / 6.0 * np.eye(3)
    return float(total), com, inertia


def uniform_solid(xyz, step):
    """The uniform-density solid a surface scan would suggest: the filled
    cells plus any sealed hollow space.

    Returns (centers [n, 3], volume of each [n], edge of each [n], the share
    of the solid's volume that was sealed hollow space).
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    hollow, coarse_edge = cavity_cells(xyz, step)
    centers = np.concatenate([xyz, hollow])
    edges = np.concatenate([np.full(len(xyz), step), np.full(len(hollow), coarse_edge)])
    volumes = edges ** 3
    return centers, volumes, edges, float(volumes[len(xyz):].sum() / volumes.sum())
