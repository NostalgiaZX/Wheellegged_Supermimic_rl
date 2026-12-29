"""Firmware-style prone startup for the MuJoCo parallel-leg model."""

from enum import Enum, auto
import mujoco as mj
import numpy as np

from lqr_rollout import SIDES, STARTUP_HEIGHT, leg


def reset_startup_pose(m, d, qa, folded_pose, rng):
    """Sample independent world-sagittal virtual leg angles without floor penetration."""
    angles = rng.uniform(-np.pi, np.pi, size=2)
    mj.mj_resetData(m, d)
    d.qpos[:] = folded_pose
    pitch = -0.22
    d.qpos[2] = 0.0
    d.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
    # Rotate each entire closed chain about the hip; knee angles stay folded.
    for i, (side, sign) in enumerate(zip(SIDES, (1, -1))):
        local_angle = leg(d.qpos[qa[i]] * sign)[0][1]
        delta = local_angle - (angles[i] + pitch)
        rotation = sign * np.arctan2(np.sin(delta), np.cos(delta))
        d.qpos[qa[i, 0]] += rotation
        d.qpos[m.joint(side + "20_Joint").qposadr[0]] += rotation

    mj.mj_fwdPosition(m, d)  # Update geom poses too, not just body frames.
    floor = m.geom("teacher_floor").id
    lowest = np.inf
    for g in range(m.ngeom):
        if g == floor or not (
            m.geom_contype[g] & m.geom_conaffinity[floor]
            or m.geom_contype[floor] & m.geom_conaffinity[g]
        ):
            continue
        up = d.geom_xmat[g].reshape(3, 3)[2]
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            vertices = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
            offset = np.min(vertices @ up)
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
            radius, half_length = m.geom_size[g, :2]
            offset = -(radius * np.linalg.norm(up[:2]) + half_length * abs(up[2]))
        else:
            raise ValueError(
                f"Unsupported startup collision geometry: {m.geom(g).name}"
            )
        lowest = min(lowest, d.geom_xpos[g, 2] + offset)
    d.qpos[2] = -lowest + 1e-5
    mj.mj_forward(m, d)
    return angles


class Phase(Enum):
    ROTATE = auto()
    ADJUST_LEG_ANGLE = auto()
    BALANCE = auto()
    READY = auto()
    FAILED = auto()


class ProneStartup:
    """Rotate/center both legs with zero wheel torque, then hand off to LQR.

    Joint zeros are already known in simulation. This does not implement
    the firmware's arbitrary overturned recovery branches.
    """

    def __init__(self, teacher, height):
        self.teacher = teacher
        self.target_height = height
        self.height = STARTUP_HEIGHT
        self.phase = Phase.ROTATE
        self.elapsed = self.stable = 0.0
        self.failure = ""
        m = teacher.plant[0]
        self.floor = m.geom("teacher_floor").id
        self.wheels = {m.geom(s + "_wheel_Link_geom").id for s in SIDES}

    def fail(self, reason):
        self.failure = reason
        self.phase = Phase.FAILED
        self.teacher.plant[1].ctrl[:] = 0

    def step(self, record=False):
        """Step startup physics; caller must withhold driving until READY."""
        if self.phase in (Phase.READY, Phase.FAILED):
            return
        c = self.teacher
        m, d, qa, da, _, _ = c.plant
        dt = m.opt.timestep
        self.elapsed += dt
        if self.elapsed > 7 or not (
            np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        ):
            self.fail("Startup timed out or physics state is invalid")
            return
        if self.phase == Phase.BALANCE:
            self.height += np.clip(
                self.target_height - self.height, -0.10 * dt, 0.10 * dt
            )
            try:
                row = c.step(self.height, 0.0, 0.0, record)
            except StopIteration:
                self.fail("Lost balance after LQR takeover")
                return
            mj.mj_forward(m, d)
            R = d.xmat[c.bid].reshape(3, 3)
            if (
                abs(self.height - self.target_height) < 1e-6
                and abs(d.qpos[2] - self.target_height) < 0.022
                and R[2, 2] > np.cos(0.12)
                and np.max(np.abs(d.qvel[3:5])) < 0.5
                and self.floor_contacts(d) == self.wheels
            ):
                self.stable += dt
                if self.stable >= 0.20:
                    self.phase = Phase.READY
            else:
                self.stable = 0.0
            return row

        mj.mj_forward(m, d)
        R = d.xmat[c.bid].reshape(3, 3)
        pitch = np.arcsin(np.clip(-R[2, 0], -1, 1))
        wy = d.qvel[4]
        positions, jac = zip(*(leg(q) for q in d.qpos[qa] * c.signs))
        length, local_angle, _ = np.array(positions).T
        angle = np.arctan2(np.sin(local_angle - pitch), np.cos(local_angle - pitch))
        rate = np.einsum("ijk,ik->ij", jac, d.qvel[da] * c.signs)
        angle_rate = rate[:, 1] - wy
        if self.phase == Phase.ROTATE and np.max(np.abs(angle)) < 0.40:
            self.phase = Phase.ADJUST_LEG_ANGLE
        if (
            self.phase == Phase.ADJUST_LEG_ANGLE
            and np.max(np.abs(angle)) < 0.30
            and np.max(length) < 0.18
            and R[2, 2] > np.cos(0.29)
            and abs(wy) < 1.0
            and d.qpos[2] > 0.09
            and self.wheels <= self.floor_contacts(d)
        ):
            self.phase = Phase.BALANCE
            return c.step(self.height, 0.0, 0.0, record)

        # Firmware uses virtual leg angle/length control and disables the wheels
        # during startup. Keep enough support to clear the simulated chassis mesh.
        force = np.clip(
            c.mass * 9.81 / 2
            + 2000 * (STARTUP_HEIGHT + 0.02725 - length)
            - 80 * rate[:, 0],
            -300,
            300,
        )
        if self.phase == Phase.ROTATE:
            target_rate = np.clip(-9.5 * angle, -4.0, 4.0)
            moment = np.clip(4 * (target_rate - angle_rate), -42, 42)
        else:
            moment = np.clip(-38 * angle - 4 * angle_rate, -42, 42)
        wrench = np.stack((force, moment, np.zeros(2)), axis=1)
        try:
            torque = c.motor_torque(jac, wrench)
        except StopIteration:
            self.fail("Singular parallel linkage during startup")
            return
        d.ctrl[:] = np.clip(torque, *m.actuator_ctrlrange.T)
        row = (
            c.sample(
                self.height,
                (0.0, 0.0),
                STARTUP_HEIGHT + 0.02725,
                length,
                torque,
                np.full(
                    10, np.nan
                ),  # The rotate/center controller has no LQR reference.
            )
            if record
            else None
        )
        mj.mj_step(m, d)
        return row

    def floor_contacts(self, data):
        return {
            c.geom2 if c.geom1 == self.floor else c.geom1
            for c in data.contact
            if self.floor in (c.geom1, c.geom2)
        }
