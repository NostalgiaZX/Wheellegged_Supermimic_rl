"""Check analytic teacher kinematics against MuJoCo FK and validate saved clip alignment."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from lqr_rollout import ACTION_JOINT_NAMES, Teacher, setup, leg, SIDES


def check_geometry():
    worst = 0.0
    for height in (0.10, 0.15, 0.18, 0.21, 0.25):
        m, d, qa, da, pairs = setup(height, 0.005)
        teacher = Teacher(m, d, qa, da, pairs, None)
        wrench = np.array([[81., -4., 1.5], [115., 3., -0.5]])
        jacs = [leg(q)[1] for q in d.qpos[qa] * teacher.signs]
        torque = teacher.motor_torque(jacs, wrench).reshape(2, 3)
        start = d.qpos.copy()
        for i, s in enumerate(SIDES):
            sign = (1, -1)[i]
            hip = m.body(s + "f0_Link").id
            wheel = m.body(s + "_wheel_Link").id

            def measured():
                mj.mj_kinematics(m, d)
                v = d.xpos[wheel] - d.xpos[hip]
                rot = d.xmat[wheel].reshape(3, 3)
                return np.array(
                    [
                        np.hypot(v[0], v[2]),
                        np.arctan2(v[0], -v[2]),
                        np.arctan2(-rot[2, 0], rot[0, 0]),
                    ]
                )

            expected, _ = leg(sign * d.qpos[qa[i]])
            np.testing.assert_allclose(measured(), expected, atol=3e-7)
            passive = m.jnt_qposadr[m.dof_jntid[teacher.link_dofs[i, 2:]]]
            sites = pairs[2 * i : 2 * i + 2]

            def close(v):
                d.qpos[passive] = v
                mj.mj_fwdPosition(m, d)
                return (d.site_xpos[sites[:, 0]] - d.site_xpos[sites[:, 1]]).ravel()

            # Perturb a real motor, independently reassemble the passive links,
            # and compare finite-difference virtual work to commanded torque.
            for j in range(3):
                eps = 1e-5
                addr = m.joint(ACTION_JOINT_NAMES[3 * i + j]).qposadr[0]
                samples = []
                for delta in (eps, -eps):
                    d.qpos[:] = start
                    d.qpos[addr] += delta
                    sol = least_squares(close, start[passive], gtol=1e-14)
                    np.testing.assert_allclose(close(sol.x), 0, atol=1e-10)
                    samples.append(measured())
                d.qpos[:] = start
                work = wrench[i] @ (samples[0] - samples[1]) / (2 * eps)
                worst = max(worst, abs(work - torque[i, j]))
                np.testing.assert_allclose(work, torque[i, j], atol=2e-5)
    return worst


def check_clip(path):
    with ExitStack() as stack:
        if path.is_dir():
            motion = stack.enter_context(np.load(path / "motion.npz", allow_pickle=False))
            trace = stack.enter_context(np.load(path / "trace.npz", allow_pickle=False))
        else:
            motion = trace = stack.enter_context(np.load(path, allow_pickle=False))
        for archive in (motion, trace):
            np.testing.assert_array_equal(archive["action_joint_names"], ACTION_JOINT_NAMES)
        n = len(trace["time"])
        assert motion["fps"] == 100 and n > 1
        m, d, _, _, pairs = setup(trace["command"][0, 0], 0.005)
        names = [m.joint(i).name for i in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_HINGE)]
        assert sorted(motion["joint_names"]) == sorted(names)
        assert trace["torque"].shape == (n, len(ACTION_JOINT_NAMES))
        for field, dim in [
            ("joint_pos", len(names)),
            ("joint_vel", len(names)),
            ("root_pos_w", 3),
            ("root_quat_w", 4),
            ("root_lin_vel_w", 3),
            ("root_ang_vel_w", 3),
        ]:
            assert motion[field].shape == (n, dim) and np.isfinite(motion[field]).all()
        np.testing.assert_allclose(
            np.linalg.norm(motion["root_quat_w"], axis=1), 1, atol=1e-6
        )
        np.testing.assert_allclose(np.diff(trace["time"]), 0.01)
        ad = [m.joint(str(name)).qposadr[0] for name in motion["joint_names"]]
        pos, quat = motion["root_pos_w"], motion["root_quat_w"]
        joints, closure = motion["joint_pos"], trace["closure"]
        for i in range(n):
            d.qpos[:3] = pos[i]
            d.qpos[3:7] = quat[i]
            d.qpos[ad] = joints[i]
            mj.mj_fwdPosition(m, d)
            gap = np.linalg.norm(
                d.site_xpos[pairs[:, 0]] - d.site_xpos[pairs[:, 1]], axis=1
            ).max()
            np.testing.assert_allclose(gap, closure[i], atol=1e-8)
    print(f"{path}: {n} frames validated by FK replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="*")
    args = parser.parse_args()
    print("max closed-chain virtual work error (Nm):", check_geometry())
    for clip in args.clips:
        check_clip(clip)
