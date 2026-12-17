#!/usr/bin/env python3
"""SuperMimic training wrapper that registers the wheel-leg task first.

Usage (inside the supermimic container):
  python scripts/train_supermimic.py Supermimic-GenCoord-WheelLeg \
      --num-envs 64 --motion-file resources/motions/wheelleg_standing_100fps.npz
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tasks  # noqa: E402,F401  (registers tasks)
from supermimic.scripts.train import main  # noqa: E402

if __name__ == "__main__":
  main()
