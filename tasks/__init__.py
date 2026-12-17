"""Wheel-leg tasks: PPO (mjlab velocity) and SuperMimic (GenCoord)."""

from .register import PPO_TASK_ID, SUPERMIMIC_TASK_ID, register_tasks

register_tasks()

__all__ = ["PPO_TASK_ID", "SUPERMIMIC_TASK_ID", "register_tasks"]
