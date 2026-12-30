"""Wheel-leg PPO environment for two-stage training and playback."""

from .register import PPO_TASK_ID, register_tasks

register_tasks()

__all__ = ["PPO_TASK_ID", "register_tasks"]
