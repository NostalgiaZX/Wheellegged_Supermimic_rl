"""Check analytic teacher kinematics against MuJoCo FK and validate saved clip alignment."""

import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
from lqr_rollout import setup, leg, SIDES


def check_geometry():
    worst = 0.0
    for height in (0.15, 0.18, 0.21):
        m, d, qa, _, _ = setup(height, 0.005)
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

            q = d.qpos[qa[i]].copy()
            expected, J = leg(sign * q)
            np.testing.assert_allclose(measured(), expected, atol=3e-7)
            for j in range(3):
                eps = 1e-6
                addr = qa[i, j]
                d.qpos[addr] += eps
                high = measured()
                d.qpos[addr] -= 2 * eps
                low = measured()
                d.qpos[addr] = q[j]
                col = (high - low) / (2 * eps)
                worst = max(worst, np.max(np.abs(col - sign * J[:, j])))
                np.testing.assert_allclose(col, sign * J[:, j], atol=1e-6)
    return worst


def check_clip(path):
    with (
        np.load(path / "motion.npz", allow_pickle=False) as motion,
        np.load(path / "trace.npz", allow_pickle=False) as trace,
    ):
        n = len(trace["time"])
        assert motion["fps"] == 100 and n > 1
        assert len(set(motion["joint_names"])) == 14
        for field, dim in [
            ("joint_pos", 14),
            ("joint_vel", 14),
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
        m, d, _, _, pairs = setup(trace["command"][0, 0], 0.005)
        ad = [m.joint(str(name)).qposadr[0] for name in motion["joint_names"]]
        for i in range(n):
            d.qpos[:3] = motion["root_pos_w"][i]
            d.qpos[3:7] = motion["root_quat_w"][i]
            d.qpos[ad] = motion["joint_pos"][i]
            mj.mj_kinematics(m, d)
            gap = np.linalg.norm(
                d.site_xpos[pairs[:, 0]] - d.site_xpos[pairs[:, 1]], axis=1
            ).max()
            np.testing.assert_allclose(gap, trace["closure"][i], atol=1e-8)
    print(f"{path}: {n} frames validated by FK replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="*")
    args = parser.parse_args()
    print("max FK Jacobian error:", check_geometry())
    for clip in args.clips:
        check_clip(clip)
