#!/usr/bin/env python3
"""Check how MuJoCo resolves the closed-chain connect solref time constant.

Run inside the container:
  python scripts/check_connect_solref.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

from envs.robot_cfg import ROBOT_XML


def qacc_after_one_step(sr: float, dt: float) -> np.ndarray:
  m = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
  m.opt.timestep = dt
  m.eq_solref[:, 0] = sr
  d = mujoco.MjData(m)
  d.qpos[:] = 0
  d.qpos[0:7] = [0.0, 0.0, 0.18, 1.0, 0.0, 0.0, 0.0]
  for name, val in {
      "lf0_Joint": 0.2,
      "lf1_Joint": 0.4,
      "rf0_Joint": -0.2,
      "rf1_Joint": -0.4,
  }.items():
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    d.qpos[m.jnt_qposadr[j]] = val
  mujoco.mj_step(m, d)
  return d.qacc[:3].copy()


def main() -> None:
  print("mujoco", mujoco.__version__, "robot", ROBOT_XML)
  for dt in (0.005, 0.002, 0.001):
    base = qacc_after_one_step(1e-5, dt)
    print(f"dt={dt}")
    for sr in (1e-5, 0.5 * dt, dt, 2 * dt, 3 * dt):
      qacc = qacc_after_one_step(sr, dt)
      print(
          f"  solref={sr:.6g}: same_as_1e-5={np.allclose(qacc, base, atol=1e-9)}"
          f" qacc={np.round(qacc, 4)}"
      )


if __name__ == "__main__":
  main()
