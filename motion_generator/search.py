"""Quality gates and derivative-free search; no student policy or training code."""
from dataclasses import dataclass

import numpy as np

from .plant import DT, STRIDE, Plant


@dataclass
class Candidate:
    z: np.ndarray
    metrics: dict
    failures: list[str]
    score: float

    @property
    def rank(self):
        return len(self.failures), self.score


def evaluate(plant, data, z):
    task = plant.task
    tail = slice(-100, None)
    pos = data['root_pos_w']
    contact = data['wheel_contacts']
    tilt = 2 * np.arcsin(np.clip(np.linalg.norm(data['root_quat_w'][:, 1:3], axis=1), 0, 1))
    vz = data['root_lin_vel_w'][:, 2]
    speed = np.linalg.norm(data['root_lin_vel_w'][tail], axis=1)
    drift = np.linalg.norm(pos[:, :2]-pos[0, :2], axis=1).max()
    limited = np.flatnonzero(plant.m.jnt_limited)
    q = data['qpos_next'][:, plant.m.jnt_qposadr[limited]]
    lo, hi = plant.m.jnt_range[limited].T
    excess = max(0., (lo-q).max(), (q-hi).max())
    torque = data['torque'][:-1]
    limits = plant.m.actuator_ctrlrange[:, 1]
    dofs = plant.m.jnt_dofadr[plant.m.actuator_trnid[:, 0]]
    power = np.abs(torque * np.vstack((plant.snapshot.qvel[dofs], data['qvel_next'][:-1, dofs]))).sum(1)
    peak = data['clearance'].min(1).max()
    airborne = (~contact.any(1)) & (data['clearance'].min(1) > 0)
    edges = np.flatnonzero(np.diff(np.r_[False, airborne, False]))
    flight = max(np.diff(edges)[::2], default=0) * DT
    height = pos[:, 2]
    err = height - data['command'][:, 0]
    tracking = np.sqrt(np.mean(err**2)) if task.skill == 'height' else abs(peak-task.target)
    # A short peak on landing should not disappear into a clip-wide mean.
    peak_accel = np.abs(np.diff(vz)/DT).max()
    roughness = np.mean((np.diff(torque, axis=0)/limits)**2)**.5
    metrics = dict(tracking_error_m=tracking, peak_clearance_m=peak, flight_s=flight,
                   peak_vertical_accel_m_s2=peak_accel,
                   joint_limit_excess_rad=excess, penetration_m=max(0., -data['clearance'].min()),
                   closure_m=data['closure'].max(), drift_m=drift, max_tilt_rad=tilt.max(),
                   terminal_speed_m_s=speed.max(), terminal_height_error_m=abs(err[tail]).max(),
                   terminal_tilt_rad=tilt[tail].max(), peak_down_speed_m_s=max(0., -vz.min()),
                   saturation_fraction=(np.abs(data['torque_requested'][:-1]) > limits).any(1).mean(),
                   mechanical_work_j=power.sum()*DT, peak_power_w=power.max(), torque_change_rms=roughness)
    jump = task.skill == 'jump'
    checks = {
        'tracking': tracking <= (.012 if jump else .008),
        'contacts': not data['other_contact'].any() and contact[tail].all(),
        'support': flight >= .035 if jump else contact.all(),
        'closure': metrics['closure_m'] < .001,
        'joint_limits': excess < .002,
        'penetration': metrics['penetration_m'] < .01,
        'drift': drift <= (.06 if jump else .03),
        'recovery': speed.max() < .12 and abs(err[tail]).max() < .012 and tilt[tail].max() < .10,
        'saturation': metrics['saturation_fraction'] < .05,
    }
    if not jump:
        plateau = (data['time']/data['time'][-1] >= .34) & (data['time']/data['time'][-1] <= .49)
        metrics['plateau_error_m'] = np.mean(abs(err[plateau]))
        checks['plateau'] = metrics['plateau_error_m'] <= .008
    score = ((tracking/.005)**2 + (drift/.035)**2 + (speed.max()/.10)**2
             + (tilt.max()/.20)**2 + .005*metrics['mechanical_work_j']
             + 10*roughness + 10*metrics['saturation_fraction'] + .1*metrics['peak_down_speed_m_s']
             + .01*peak_accel + .25*(metrics['penetration_m']/.005)**2)
    return Candidate(z.copy(), {k: float(v) for k, v in metrics.items()},
                     [k for k, ok in checks.items() if not ok], float(score))


def search(plant: Plant, population=8, iterations=4, seed=42, progress=None, refine=0, archive=None):
    if population < 4 or iterations < 1 or refine < 0:
        raise ValueError('population >= 4, iterations >= 1 and refine >= 0 required')
    rng = np.random.default_rng(seed)
    mean = np.zeros(plant.task.dimensions)
    std = np.ones_like(mean)
    best = None
    for iteration in range(iterations+refine):
        if iteration == iterations:
            # Zero residual reproduces the incumbent exactly. Keep it in every pool.
            best.z = np.r_[best.z, np.zeros(18)]
            mean = best.z.copy()
            std = np.r_[np.full(plant.task.dimensions, .07), np.full(18, .45)]
        samples = np.clip(rng.normal(mean, std, (population, mean.size)), -2, 2)
        if iteration < iterations:
            samples[0] = mean
        else:
            # Block search avoids disturbing the other two actuator channels.
            for i in range(population-1):
                start = plant.task.dimensions
                mask = np.arange(18) % 3 == i % 3
                samples[i,:start] = best.z[:start]
                samples[i,start:] = np.where(mask, samples[i,start:], best.z[start:])
        pool = [] if best is None else [best]
        for z in samples:
            try:
                pool.append(evaluate(plant, plant.run(z), z))
            except StopIteration:
                continue  # Fall or singular linkage, never export as an expert.
        if not pool:
            raise RuntimeError('All candidates fell or encountered singularities')
        pool.sort(key=lambda c: c.rank)
        best = pool[0]
        if archive is not None and not best.failures and (not archive or archive[-1] is not best):
            archive.append(best)
        elite = np.stack([c.z for c in pool[:max(2, population//4)]])
        mean = .3*mean + .7*elite.mean(0)
        std = np.maximum(.08, .3*std + .7*elite.std(0))
        if progress:
            progress(iteration+1, best)
    return best


def validate(plant, candidate):
    data = plant.run(candidate.z)
    result = evaluate(plant, data, candidate.z)
    error = plant.replay(data)
    result.metrics['replay_max_abs'] = error
    if not np.isfinite(error) or error > 1e-6:
        result.failures.append('replay')
    for dv in (-.02, .02):
        try:
            trial = evaluate(plant, plant.run(candidate.z, dv), candidate.z)
            ok = not trial.failures
        except StopIteration:
            ok = False
        result.metrics[f'perturb_vx_{dv:+.2f}_passed'] = ok
        if not ok:
            result.failures.append(f'perturb_vx_{dv:+.2f}')
    return result, data


def reference(plant, data):
    keys = ('time', 'command', 'root_pos_w', 'root_quat_w', 'root_lin_vel_w',
            'root_ang_vel_w', 'joint_pos', 'joint_vel', 'leg_length', 'wheel_contacts', 'clearance')
    return dict(fps=1/(STRIDE*DT), joint_names=plant.controller.names,
                action_joint_names=plant.controller.motor_names, command_names=['height', 'vx', 'wz'],
                skill=plant.task.skill, target_m=plant.task.target,
                **{k: data[k][::STRIDE] for k in keys})
