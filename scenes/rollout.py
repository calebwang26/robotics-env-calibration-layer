"""Small helpers for moving objects in a built scene & reading where they are.

There is no robot in a scene yet, so tests & the demo push an object by
applying a force to it directly. C3 will replace this with a real pusher.
"""

import mujoco
import numpy as np


def object_pose(model, data, object_id):
    """Where an object is: (x, y, z, yaw) of its geometric center.

    The body's origin is the box's geometric center (not its center of mass),
    so this does not move when the center of mass is shifted.
    """
    body = model.body(object_id).id
    w, x, y, z = data.xquat[body]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([*data.xpos[body], yaw])


def step_for(model, data, seconds):
    """Advance the simulation by about `seconds`."""
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def push(model, data, object_id, force_xy, seconds):
    """Push an object with a constant horizontal force for `seconds`.

    The force acts at the box's GEOMETRIC center, like a finger pressing on
    the middle of its side. If the center of mass is somewhere else, the force
    line misses it & the box turns: that is how a push reveals the offset.
    """
    body = model.body(object_id).id
    force = np.array([force_xy[0], force_xy[1], 0.0])
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_forward(model, data)  # refresh positions before aiming the force
        data.qfrc_applied[:] = 0
        mujoco.mj_applyFT(model, data, force, np.zeros(3), data.xpos[body].copy(),
                          body, data.qfrc_applied)
        mujoco.mj_step(model, data)
    data.qfrc_applied[:] = 0
