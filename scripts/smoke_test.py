#!/usr/bin/env python3
"""Create each registered wheel-leg env with a few envs and step it."""
from __future__ import annotations

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402


def main() -> None:
  num_envs = int(os.environ.get("SMOKE_ENVS", "4"))
  device = os.environ.get("SMOKE_DEVICE", "cuda:0")
  for task in (tasks.PPO_TASK_ID, tasks.SUPERMIMIC_TASK_ID):
    print("=" * 70)
    print("TASK", task)
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
      obs, _ = env.reset()
      print("obs keys:", {k: tuple(v.shape) for k, v in obs.items()})
      print("action dim:", env.action_manager.total_action_dim)
      action = torch.zeros(num_envs, env.action_manager.total_action_dim, device=env.device)
      for step in range(3):
        out = env.step(action)
        print("step", step, "reward shape", tuple(out[1].shape),
              "mean rew", round(float(out[1].mean()), 4))
      robot = env.scene["robot"]
      print("joints", robot.joint_names)
      print("actuators", robot.actuator_names)
      print("base z", float(robot.data.root_link_pos_w[0, 2]))
    finally:
      env.close()


if __name__ == "__main__":
  main()
