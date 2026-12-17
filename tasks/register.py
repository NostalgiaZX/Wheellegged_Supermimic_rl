"""Register the wheel-leg PPO and SuperMimic tasks with mjlab."""

from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task
from .ppo.env_cfg import make_wheelleg_env_cfg
from .ppo.rl_cfg import wheelleg_ppo_runner_cfg
from .ppo.runner import WheelLegOnPolicyRunner
from .supermimic.env_cfg import make_wheelleg_supermimic_env_cfg

PPO_TASK_ID = "Mjlab-Velocity-Flat-WheelLeg"
SUPERMIMIC_TASK_ID = "Supermimic-GenCoord-WheelLeg"


def register_tasks() -> None:
  """Register both tasks; safe to call more than once."""
  try:
    register_mjlab_task(
      task_id=PPO_TASK_ID,
      env_cfg=make_wheelleg_env_cfg(play=False),
      play_env_cfg=make_wheelleg_env_cfg(play=True),
      rl_cfg=wheelleg_ppo_runner_cfg(),
      runner_cls=WheelLegOnPolicyRunner,
    )
  except ValueError:
    pass  # already registered

  try:
    register_mjlab_task(
      task_id=SUPERMIMIC_TASK_ID,
      env_cfg=make_wheelleg_supermimic_env_cfg(play=False),
      play_env_cfg=make_wheelleg_supermimic_env_cfg(play=True),
      rl_cfg=wheelleg_ppo_runner_cfg(),
    )
  except ValueError:
    pass
