"""Wheel-leg PPO environment shared by both training entry points."""

from .register import PPO_TASK_ID, register_tasks

register_tasks()

__all__ = ["PPO_TASK_ID", "register_tasks"]
