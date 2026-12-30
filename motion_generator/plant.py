"""Parametric motion primitives and CPU MuJoCo rollouts (SI units)."""
from copy import copy
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.interpolate import BSpline, CubicSpline, PchipInterpolator
from scipy.spatial import ConvexHull

from .control import assemble

DT = 0.0025
STRIDE = 4


@dataclass(frozen=True)
class Task:
    skill: str = 'height'
    start: float = 0.18
    target: float = 0.13  # base height, or minimum of both wheel clearances
    duration: float = 2.0

    def __post_init__(self):
        if self.skill not in ('height', 'jump') or not 0.10 <= self.start <= 0.25:
            raise ValueError('Expected height/jump and start in [0.10, 0.25] m')
        low, high = (0.10, 0.25) if self.skill == 'height' else (0.005, 0.30)
        if not low <= self.target <= high or not 1.5 <= self.duration <= 6:
            raise ValueError(f'Target must be in [{low}, {high}] m; duration in [1.5, 6] s')

    @property
    def time(self):
        return np.arange(round(self.duration * 100) * STRIDE + 1) * DT

    @property
    def dimensions(self):
        return 6 if self.skill == 'height' else 9

    def residual(self, z):
        """Six clamped cubic control points in [axial N, hip Nm, wheel Nm]."""
        t = self.time
        if len(z) == self.dimensions:
            return np.zeros((len(t), 3))
        if self.skill == 'jump':
            start = .50 + .035*z[0] - .15
            end = start + .62 + 1.6*np.sqrt(2*self.target/9.81)
            scale = [24., 1.8, .35]
        else:
            start, end = .04*t[-1], .86*t[-1]
            scale = [10., .45, .10]
        coeff = np.zeros((10, 3))
        coeff[2:-2] = z[self.dimensions:].reshape(6, 3)*scale
        knots = np.r_[np.zeros(3), np.linspace(0,1,8), np.ones(3)]
        return BSpline(knots, coeff, 3)(np.clip((t-start)/(end-start), 0., 1.))

    def decode(self, z):
        # The commanded path stays fixed for scoring; optimize only controller inputs.
        t = self.time
        s = t / t[-1]
        ramp = np.clip(np.minimum(s - .10, .73 - s) / .24, 0, 1)
        blend = ramp**3 * (10 - 15*ramp + 6*ramp**2)
        goal = np.full_like(t, self.start)
        force = np.zeros_like(t)
        if self.skill == 'height':
            goal += (self.target - self.start) * blend
            h = goal + CubicSpline(np.linspace(.08, .84, 8), np.r_[0, .009*z[:6], 0],
                                    bc_type='clamped')(np.clip(s, .08, .84))
            # Cancel nominal impedance damping on a moving reference.
            force = 90*np.gradient(goal, DT)
        else:
            # Crouch, push, retract, extend for landing, settle. No imposed contacts.
            push = .50 + .035*z[0]
            width = .095 + .017*z[1]
            flight = 2 * np.sqrt(2*self.target / 9.81)
            land = push + width + max(.13, .8*flight + .04*z[2])
            times = [0, .12, push-.04, push+width, push+width+.065, land, land+.09, land+.35]
            levels = [self.start, self.start, .12+.009*z[3], .235+.01*z[4],
                      .15+.015*z[5], .205+.012*z[6], .15+.01*z[7], self.start]
            h = PchipInterpolator(times, levels)(np.minimum(t, times[-1]))
            force = (95 + 40*z[8]) * np.sin(np.pi*np.clip((t-push)/width, 0, 1))**2
        return goal, np.clip(h, .10, .25), force


class Plant:
    def __init__(self, task):
        self.task = task
        self.controller = assemble(task.start, DT)
        self.m = m = self.controller.m
        d = self.controller.d
        for _ in range(400):
            self.controller.step(task.start)
        self.wheels = []
        for side in ('l', 'r'):
            geom = m.geom(side + '_wheel_Link_geom')
            mesh = int(geom.dataid[0])
            start = m.mesh_vertadr[mesh]
            vertices = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
            self.wheels.append((geom.id, vertices[ConvexHull(vertices).vertices].astype(float)))
        self.snapshot = copy(d)

    def restore(self):
        # MuJoCo's native data copy includes integrator and solver warm-start state.
        d = copy(self.snapshot)
        self.controller.d = d
        return d

    def run(self, z, perturb=0.):
        d = self.restore()
        d.qvel[0] += perturb
        goal, heights, forces = self.task.decode(z)
        rows, controls, positions, velocities, clearances = [], [], [], [], []
        for h, f, (df, hip, wheel) in zip(heights, forces, self.task.residual(z), strict=True):
            row = self.controller.step(h, f+df, hip, wheel)
            # The controller records pre-integration state; xpos belongs to that tick.
            rows.append(row)
            clearances.append([d.geom_xpos[g, 2] + (vertices @ d.geom_xmat[g, 6:9]).min()
                               for g, vertices in self.wheels])
            controls.append(d.ctrl.copy())
            positions.append(d.qpos.copy())
            velocities.append(d.qvel.copy())
        data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
        data['command'][:, 0] = goal
        data['command'][:, 1:] = 0.
        data['time'] = self.task.time
        data['clearance'] = np.asarray(clearances)
        data['control'] = np.asarray(controls[:-1])
        data['qpos_next'] = np.asarray(positions[:-1])
        data['qvel_next'] = np.asarray(velocities[:-1])
        if not all(np.isfinite(x).all() for x in data.values()):
            raise StopIteration('non-finite simulation')
        return data

    def replay(self, data):
        d = self.restore()
        error = 0.
        for u, q, v in zip(data['control'], data['qpos_next'], data['qvel_next'], strict=True):
            mj.mj_forward(self.m, d)
            d.ctrl[:] = u
            mj.mj_step(self.m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise RuntimeError('non-finite physics replay')
            error = max(error, np.max(abs(d.qpos-q)), np.max(abs(d.qvel-v)))
        return float(error)
