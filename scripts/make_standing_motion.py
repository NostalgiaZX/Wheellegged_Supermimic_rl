#!/usr/bin/env python3
"""Create a constant standing reference motion npz for SuperMimic.

The MotionLoader requires joint_names to equal the robot FK joint_names (all 18
hinges, including 8 passive linkage joints and 4 guide rollers) and arrays in the control
rate (100 Hz here: dt 0.005 * decimation 2).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

from envs.robot_cfg import ACTION_JOINT_NAMES, DEFAULT_BASE_HEIGHT, DEFAULT_JOINT_ANGLES, ROBOT_XML


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument(
      "--out",
      default=os.path.join(
          os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
          "resources",
          "motions",
          "wheelleg_parallel_standing_100fps.npz",
      ),
  )
  ap.add_argument("--frames", type=int, default=500, help="frames at 100 Hz")
  args = ap.parse_args()

  m = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
  joint_names = []
  for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
      joint_names.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j))
  q = np.array([DEFAULT_JOINT_ANGLES[name] for name in joint_names], dtype=np.float32)

  T = args.frames
  if T < 2:
    ap.error('At least two frames required')
  data = {
      "fps": np.float32(100.0),
      "action_joint_names": ACTION_JOINT_NAMES,
      "time": np.arange(T) / 100.0,
      "command_names": ["height", "vx", "wz"],
      "command": np.tile([DEFAULT_BASE_HEIGHT, 0., 0.], (T, 1)),
      "joint_names": np.array(joint_names),
      "joint_pos": np.tile(q, (T, 1)),
      "joint_vel": np.zeros((T, len(joint_names)), dtype=np.float32),
      "root_pos_w": np.tile(
          np.array([0.0, 0.0, DEFAULT_BASE_HEIGHT], dtype=np.float32), (T, 1)
      ),
      "root_quat_w": np.tile(
          np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T, 1)
      ),
      "root_lin_vel_w": np.zeros((T, 3), dtype=np.float32),
      "root_ang_vel_w": np.zeros((T, 3), dtype=np.float32),
  }
  out = args.out if args.out.endswith(".npz") else args.out + ".npz"
  os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
  with open(out, "xb") as f:
    np.savez(f, **data)
  print("wrote", out, "joints", len(joint_names), joint_names)


if __name__ == "__main__":
  main()
