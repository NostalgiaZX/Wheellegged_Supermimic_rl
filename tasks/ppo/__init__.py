"""PPO (mjlab velocity) task."""

from .env_cfg import make_wheelleg_env_cfg
from .rl_cfg import wheelleg_ppo_runner_cfg

__all__ = ["make_wheelleg_env_cfg", "wheelleg_ppo_runner_cfg"]
