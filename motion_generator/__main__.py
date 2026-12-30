"""Run from the repository root with python -m motion_generator."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from .plant import Plant, Task
from .search import reference, search, validate


def main():
    p = argparse.ArgumentParser(description='Offline wheel-leg reference generation (CPU)')
    p.add_argument('skill', choices=['height', 'jump'])
    p.add_argument('--target', type=float, required=True, help='base height or jump wheel clearance [m]')
    p.add_argument('--start', type=float, default=.18)
    p.add_argument('--duration', type=float, default=2.)
    p.add_argument('--population', type=int, default=8)
    p.add_argument('--iterations', type=int, default=20)
    p.add_argument('--refine', type=int, default=4, help='force/hip/wheel spline refinement rounds')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=Path, required=True, help='new directory; existing paths are refused')
    args = p.parse_args()
    if args.out.exists():
        p.error('output already exists; choose a new directory')
    task = Task(args.skill, args.start, args.target, args.duration)
    plant = Plant(task)
    history = []

    def progress(i, best):
        stage = 'primitive' if i <= args.iterations else 'wrench'
        history.append(dict(iteration=i, stage=stage, score=best.score, failures=best.failures,
                            metrics=best.metrics))
        print(f'{stage} {i}: best={best.score:.4f} failures={best.failures}', flush=True)

    archive = []
    best = search(plant, args.population, args.iterations, args.seed, progress, args.refine, archive)
    result, data = validate(plant, best)
    # A nominal improvement must not displace a solution that passes perturbations.
    for candidate in reversed(archive):
        if not result.failures or candidate is best:
            continue
        trial, trajectory = validate(plant, candidate)
        if not trial.failures:
            result, data = trial, trajectory
            break
    report = dict(task=asdict(task), mujoco=mujoco.__version__, controller='virtual_leg',
                  seed=args.seed, population=args.population, history=history,
                  parameters=result.z.tolist(), score=result.score, metrics=result.metrics,
                  accepted=not result.failures, failures=result.failures)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'quality.json').open('x') as f:
        f.write(text+'\n')
    print(text)
    if result.failures:
        return 2
    with (args.out/'motion.npz').open('xb') as f:
        np.savez_compressed(f, **reference(plant, data))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
