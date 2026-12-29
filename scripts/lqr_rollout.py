"""Flat-ground CPU MuJoCo teacher; commands are base height [m], vx [m/s], wz [rad/s]."""

import argparse
import json
import re
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "resources/robots/infantry_V2/infantry_V2.xml"
RECORD_DIR = ROOT / "lqr_recordings"
ACTION_JOINT_NAMES = (
    "lf0_Joint", "l20_Joint", "l_wheel_Joint",
    "rf0_Joint", "r20_Joint", "r_wheel_Joint",
)
DEFAULT_GAIN = (
    ROOT.parent / "Wheel-Legged-Robot-2026/app/chassis_parameter/national_gold.h"
)
SIDES = ("l", "r")
GUIDE_JOINTS = frozenset(f"usher{i}_Joint" for i in range(1, 5))
GOLD_LEG_TRIM = (-10.825, 16.196, -8.7976, 1.9941, -0.2330)
# XML's nominal upright IK is defined with the axle directly below the hip.
# Transfer the *variation* of the Gold trim, not its encoder-frame constant.
XML_TRIM_ZERO = np.polyval(GOLD_LEG_TRIM, 0.18 + 0.08725 - 0.06)
# Static virtual-leg trim (rad) versus commanded height (m). Estimated from
# the parallel plant's steady velocity bias at 0 and +0.021 rad trim.
TRIM_HEIGHTS = (0.10, 0.125, 0.15, 0.18, 0.21, 0.23, 0.25)
PARALLEL_LEG_TRIM = (0.068, 0.046, 0.032, 0.021, 0.016, 0.013, 0.011)
# Measured steady yaw response is ~0.69 in the recording container and
# ~0.79 on MuJoCo 3.4. Compensate the internal target, not recorded commands.
YAW_FEEDFORWARD = 1.35


def gains(path):
    text = path.read_text()

    def coefficients(symbol, rows, cols):
        arrays = []
        for suffix in ("00", "01", "10", "02", "11", "20"):
            name = f"{symbol}{suffix}_data[{rows}][{cols}]"
            match = re.search(re.escape(name) + r"\s*=\s*\{(.*?)\};", text, re.S)
            if not match:
                raise ValueError(f"Missing {name} in {path}")
            arrays.append(
                np.array(
                    [
                        float(v)
                        for v in re.findall(
                            r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", match[1]
                        )
                    ]
                ).reshape(rows, cols)
            )
        return np.stack(arrays)

    return (
        coefficients("K", 4, 10),
        coefficients("A", 10, 10)[:, [1, 3]],
        coefficients("B", 10, 4)[:, [1, 3]],
    )


def leg(q):
    # Canonical left-side hinge angles; mirror right raw angles before calling.
    a, b = 0.17472, 0.208
    h, k, w = q
    x = a * np.cos(h) - b * np.sin(h + k)
    down = a * np.sin(h) + b * np.cos(h + k)
    L = np.hypot(x, down)
    dx = np.array([-down, -b * np.cos(h + k), 0.0])
    dz = np.array([x, -b * np.sin(h + k), 0.0])
    J = np.array([(x * dx + down * dz) / L, (down * dx - x * dz) / L**2, [1, 1, 1]])
    return np.array([L, np.arctan2(x, down), h + k + w]), J


STARTUP_HEIGHT = 0.10


def setup(height, dt, *, prone=False):
    spec = mj.MjSpec.from_file(str(XML))
    spec.worldbody.add_geom(
        name="teacher_floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        contype=2,
        conaffinity=1,
    )
    m = spec.compile()
    m.opt.timestep = dt
    d = mj.MjData(m)
    height = STARTUP_HEIGHT if prone else height
    d.qpos[2] = height
    if tuple(m.joint(i).name for i in m.actuator_trnid[:, 0]) != ACTION_JOINT_NAMES:
        raise ValueError("Expected parallel f0/20/wheel motor order")
    # Geometry coordinates, NOT motors. Local body rotations already include
    # ref, so qpos gives physical angles directly.
    joints = [
        [m.joint(n).id for n in (s + "f0_Joint", s + "f1_Joint", s + "_wheel_Joint")]
        for s in SIDES
    ]
    qa = m.jnt_qposadr[joints]
    da = m.jnt_dofadr[joints]
    rear = m.jnt_qposadr[
        [
            j
            for j in range(m.njnt)
            if m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
            and j not in np.ravel(joints)
            and m.joint(j).name not in GUIDE_JOINTS
        ]
    ]
    target = height + 0.08725 - 0.06
    ik = least_squares(
        lambda q: leg([*q, 0])[0][:2] - [target, 0],
        [0.4, 0.3],
        bounds=([-2, -0.63], [2, 1.1]),
    )
    if np.linalg.norm(ik.fun) > 1e-5:
        raise ValueError("height outside upright workspace")
    pairs = np.array(
        [
            [m.site(f"{s}_{p}_site{i}").id for p in ("front", "rear")]
            for s in ("Left", "Right")
            for i in (1, 2)
        ]
    )

    def residual(v):
        d.qpos[rear] = v
        mj.mj_forward(m, d)
        return (d.site_xpos[pairs[:, 0]] - d.site_xpos[pairs[:, 1]]).ravel()

    seed = m.qpos0[rear]
    for f in np.linspace(0, 1, 11)[1:]:
        for i, sign in enumerate((1, -1)):
            d.qpos[qa[i, :2]] = (1 - f) * m.qpos0[qa[i, :2]] + f * sign * ik.x
        sol = least_squares(residual, seed, gtol=1e-12, max_nfev=500)
        seed = sol.x
    residual(seed)
    if np.max(np.abs(sol.fun)) > 1e-7:
        raise ValueError(f"could not assemble closed chain: {sol.fun}")
    return m, d, qa, da, pairs


class Teacher:
    """Stateful CPU LQR. Commands can change at each physics tick."""

    def __init__(self, m, d, qa, da, pairs, K):
        self.plant = m, d, qa, da, pairs, K
        self.s = 0.0
        self.vref = 0.0
        self.predicted_wheel = np.zeros(2)
        self.last_leg_error = self.hip_d = 0.0
        self.half_track = abs(m.body("lf0_Link").pos[1] - m.body("rf0_Link").pos[1]) / 2
        self.integ = 0.0
        self.hinge = np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_HINGE)
        self.names = [m.joint(i).name for i in self.hinge]
        self.bid = m.body("base_Link_del").id
        self.mass = m.body_mass.sum()
        self.signs = np.array([[1], [-1]])
        self.link_dofs = np.array([
            [m.joint(s + suffix).dofadr[0] for suffix in (
                "f0_Joint", "20_Joint", "f1_Joint",
                "21_Joint" if s == "l" else "21_Link", "22_Joint", "23_Joint",
            )] for s in SIDES
        ])

    def motor_torque(self, jacs, wrench):
        """Map virtual work through both closed loops on each leg."""
        m, d, _, _, pairs, _ = self.plant
        # Differentiate site gaps in the base sagittal plane. The wheel is independent.
        # C_a dq(f0,20) + C_p dq(f1,21,22,23) = 0.
        plane = d.xmat[self.bid].reshape(3, 3).T[[0, 2]]
        C = np.empty((2, 4, 6))
        front = np.empty((3, m.nv))
        rear = np.empty_like(front)
        for i, (a, b) in enumerate(pairs):
            side, loop = divmod(i, 2)
            mj.mj_jacSite(m, d, front, None, a)
            mj.mj_jacSite(m, d, rear, None, b)
            C[side, 2 * loop : 2 * loop + 2] = plane @ (front - rear)[:, self.link_dofs[side]]
        try:
            knee = np.linalg.solve(C[:, :, 2:], -C[:, :, :2])[:, 0, :]
        except np.linalg.LinAlgError as exc:
            raise StopIteration("Singular parallel linkage") from exc
        # tau_motor = (d q_geometry / d q_motor)^T J_geometry^T wrench.
        tau = self.signs * np.einsum("ijk,ij->ik", jacs, wrench)
        tau[:, :2] = tau[:, [0]] * [1, 0] + tau[:, [1]] * knee
        return tau.ravel()

    def step(self, height, vx, yaw_rate, record=False):
        m, d, qa, da, _, K = self.plant
        signs, bid, mass = self.signs, self.bid, self.mass
        dt = m.opt.timestep
        cmd = (vx, yaw_rate)
        mj.mj_forward(m, d)
        R = d.xmat[bid].reshape(3, 3)
        pitch = np.arcsin(np.clip(-R[2, 0], -1, 1))
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        wx, wy, wz = d.qvel[3:6]
        if max(abs(pitch), abs(roll)) > 0.65 or not np.isfinite(d.qpos).all():
            raise StopIteration
        obs, jacs = zip(*(leg(q) for q in d.qpos[qa] * signs))
        obs = np.array(obs)
        rate = np.einsum("ijk,ik->ij", jacs, d.qvel[da] * signs)
        L, A, W = obs.T
        # Firmware uses wheel odometry. Here use wheel axle midpoint velocity, projected along heading.
        # Use velocities at the two actual axle origins, not root speed or an IMU surrogate.
        jac = np.zeros((3, m.nv))
        axle_vel = 0.0
        for side in SIDES:
            mj.mj_jacBody(m, d, jac, None, m.body(side + "_wheel_Link").id)
            axle_vel += 0.5 * (np.array([np.cos(yaw), np.sin(yaw), 0.0]) @ jac @ d.qvel)
        self.s += axle_vel * dt
        leg_angle = A - pitch
        leg_rate = rate[:, 1] - wy
        state = np.array(
            [
                self.s,
                axle_vel,
                yaw,
                wz,
                leg_angle[0],
                leg_rate[0],
                leg_angle[1],
                leg_rate[1],
                -pitch,
                -wy,
            ]
        )
        # Gold NORMAL: the 1.3 bound is a measured-speed error window, not m/s².
        vref = np.clip(np.clip(vx, -2.6, 2.6), axle_vel - 1.3, axle_vel + 1.3)
        # Smooth velocity steps without accumulating a position or heading target.
        self.vref += np.clip(vref - self.vref, -1.5 * dt, 1.5 * dt)
        yaw_bound = 15 * max(0.0, 1.0 - abs(axle_vel) / 2.0)
        wref = np.clip(YAW_FEEDFORWARD * yaw_rate, -yaw_bound, yaw_bound)
        trim = np.interp(height, TRIM_HEIGHTS, PARALLEL_LEG_TRIM)
        leg_ref = np.polyval(GOLD_LEG_TRIM, L) - XML_TRIM_ZERO + trim
        ref = np.array(
            [
                self.s,  # Match measured odometry: no displacement feedback.
                self.vref,
                yaw,  # Match measured heading: only yaw rate is commanded.
                wref,
                leg_ref[0],
                0,
                leg_ref[1],
                0,
                np.deg2rad(-0.45),
                0,
            ]
        )
        e = ref - state
        basis = np.array([1, L[1], L[0], L[1] ** 2, L.prod(), L[0] ** 2])
        kl = np.einsum("i,ijk->jk", basis, K[0])
        u = kl @ e
        projected_height = np.mean(L * np.cos(leg_angle))
        err = leg_angle[1] - leg_angle[0]
        # Firmware's D acts on per-millisecond increments, with low-pass alpha=.1.
        self.hip_d += (1 - 0.9 ** (dt / 0.001)) * (
            10 * (err - self.last_leg_error) * 0.001 / dt - self.hip_d
        )
        self.last_leg_error = err
        hip_comp = np.clip(150 * err + self.hip_d, -50, 50) * np.clip(
            (projected_height - 0.09) * 30, 0, 1
        )
        u[2:] += np.array([hip_comp, -hip_comp])
        # Equivalent forward wheel spin includes serial carrier rotation; firmware
        # encoder convention is negative for forward rolling on both sides.
        actual_wheel = -(rate[:, 2] + wy)
        wheel_comp = 0.3 * (self.predicted_wheel - actual_wheel)
        u[:2] += wheel_comp
        # Predictor runs AFTER Controller; the next tick consumes this estimate.
        accel = np.einsum("i,ijk,k->j", basis, K[1], state) + np.einsum(
            "i,ijk,k->j", basis, K[2], u
        )
        vhat, what = np.array([axle_vel, wz]) + dt * accel
        self.predicted_wheel = (
            -vhat + np.array([1, -1]) * what * self.half_track
        ) / 0.06
        length_ref = (height + 0.08725 * np.cos(pitch) - 0.06) / max(
            0.85, np.cos(leg_angle).mean()
        )
        le = length_ref - L.mean()
        self.integ = np.clip(self.integ + le * dt, -0.02, 0.02)
        support = mass * 9.81 / 2 + 2300 * le + 40 * self.integ - 90 * rate[:, 0]
        # Gold turn-load formula, evaluated with XML body/leg mass and geometry.
        mb = m.body_mass[bid]
        ml = (
            mass
            - mb
            - sum(m.body_mass[m.body(side + "_wheel_Link").id] for side in SIDES)
        ) / 2
        lc = m.body_ipos[bid, 2] - m.body("lf0_Link").pos[2]
        turn_load = (
            (mb * (lc + projected_height) + 0.8 * ml * projected_height)
            * axle_vel
            * wz
            / (2 * self.half_track)
        )
        support += np.array([-1, 1]) * (
            180 * (roll - np.deg2rad(0.373)) + 18 * wx + turn_load
        )
        wrench = np.stack([support, u[2:], -u[:2]], axis=1)
        tau = self.motor_torque(jacs, wrench)
        d.ctrl[:] = np.clip(tau, *m.actuator_ctrlrange.T)
        row = (
            self.sample(
                height, cmd, length_ref, L, tau, ref, hip_comp, wheel_comp, turn_load
            )
            if record
            else None
        )
        mj.mj_step(m, d)
        return row

    def sample(
        self,
        height,
        cmd,
        length_ref,
        L,
        tau,
        ref,
        hip_comp=0.0,
        wheel_comp=(0.0, 0.0),
        turn_load=0.0,
    ):
        """Capture the state and applied control before advancing one physics step."""
        m, d, _, _, pairs, _ = self.plant
        R = d.xmat[self.bid].reshape(3, 3)
        hinge = self.hinge
        mj.mj_fwdActuation(m, d)
        gap = d.site_xpos[pairs[:, 0]] - d.site_xpos[pairs[:, 1]]
        planar = np.linalg.norm((gap @ R)[:, [0, 2]], axis=1).max()
        residual = np.linalg.norm(gap, axis=1).max()
        contacts = set()
        for c in d.contact:
            contacts.update((m.geom(c.geom1).name, m.geom(c.geom2).name))
        return dict(
            wheel_contacts=[s + "_wheel_Link_geom" in contacts for s in SIDES],
            other_contact=bool(
                contacts - {"teacher_floor", "r_wheel_Link_geom", "l_wheel_Link_geom"}
            ),
            length_ref=length_ref,
            closure_planar=planar,
            time=d.time,
            command=[height, *cmd],
            controller_reference=ref.copy(),
            hip_compensation=hip_comp,
            wheel_compensation=np.array(wheel_comp),
            turn_load=turn_load,
            actual=[d.qpos[2], (R.T @ d.qvel[:3])[0], d.qvel[5]],
            torque_requested=tau.copy(),
            torque=d.actuator_force.copy(),
            closure=residual,
            leg_length=L.copy(),
            root_pos_w=d.qpos[:3].copy(),
            root_quat_w=d.qpos[3:7].copy(),
            root_lin_vel_w=d.qvel[:3].copy(),
            root_ang_vel_w=R @ d.qvel[3:6],
            joint_pos=d.qpos[m.jnt_qposadr[hinge]].copy(),
            joint_vel=d.qvel[m.jnt_dofadr[hinge]].copy(),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n, default in [("height", 0.18), ("vx", 0.25), ("wz", 0.35), ("seconds", 6.0)]:
        p.add_argument("--" + n, type=float, default=default)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gain", type=Path, default=DEFAULT_GAIN)
    p.add_argument("--dt", type=float, choices=(0.001, 0.002, 0.005), default=0.005)
    a = p.parse_args()
    dt = a.dt
    if not np.isfinite([a.height, a.vx, a.wz, a.seconds]).all() or a.seconds <= 1:
        p.error("finite commands and seconds > 1 required")
    K = gains(a.gain)
    m, d, qa, da, pairs = setup(a.height, dt)
    rows = []
    teacher = Teacher(m, d, qa, da, pairs, K)
    names = teacher.names
    fell = False
    for n in range(round(a.seconds / dt)):
        scale = np.clip(n * dt - 0.5, 0, 1)
        try:
            row = teacher.step(
                a.height, scale * a.vx, scale * a.wz, n % round(0.01 / dt) == 0
            )
        except StopIteration:
            fell = True
            break
        if row is not None:
            rows.append(row)
    values = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    metrics = np.abs(values["actual"] - values["command"])[len(rows) // 2 :].mean(
        axis=0
    )
    closure = values["closure"].max()
    sat = np.mean(
        np.any(np.abs(values["torque_requested"] - values["torque"]) > 0.001, axis=1)
    )
    tracking = bool(not fell and np.all(metrics < [0.015, 0.10, 0.10]))
    diagnostics = bool(
        not values["other_contact"].any()
        and values["closure_planar"].max() < 0.001
        and sat < 0.05
    )
    ok = bool(tracking and diagnostics and closure < 0.001)
    summary = dict(
        passed=ok,
        tracking_passed=tracking,
        planar_diagnostics_passed=diagnostics,
        peak_planar_gap_m=float(values["closure_planar"].max()),
        torque_saturation_fraction=float(sat),
        fell=fell,
        frames=len(rows),
        last_half_mae_height_vx_wz=metrics.tolist(),
        peak_closure_m=float(closure),
        requested=[a.height, a.vx, a.wz],
        controller="national_gold K + XML VMC and simulation support loop",
        dt=dt,
    )
    a.out.mkdir(parents=True, exist_ok=False)
    motion = {
        k: values.pop(k)
        for k in (
            "root_pos_w",
            "root_quat_w",
            "root_lin_vel_w",
            "root_ang_vel_w",
            "joint_pos",
            "joint_vel",
        )
    }
    np.savez_compressed(a.out / "motion.npz", fps=100.0, joint_names=names,
                        time=values["time"], command=values["command"],
                        command_names=["height", "vx", "wz"],
                        action_joint_names=ACTION_JOINT_NAMES, **motion)
    np.savez_compressed(a.out / "trace.npz", action_joint_names=ACTION_JOINT_NAMES, **values)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
