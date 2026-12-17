#!/usr/bin/env python3
"""PPO training wrapper that registers the wheel-leg task before mjlab starts.

Usage (inside the supermimic container):
  python scripts/train_ppo.py Mjlab-Velocity-Flat-WheelLeg --env.scene.num-envs 2048
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tasks  # noqa: E402,F401  (registers tasks)
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
  main()
