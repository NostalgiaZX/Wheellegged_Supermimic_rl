"""Generate folded reset poses from the PPO scene's kinematics alone."""
from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares


def _collision_shapes(model):
  """Cache local support vertices/dimensions for the horizontal training plane."""
  floor, = np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_PLANE)
  for g in range(model.ngeom):
    if g == floor or not (model.geom_contype[g] & model.geom_conaffinity[floor]
                          or model.geom_contype[floor] & model.geom_conaffinity[g]):
      continue
    if model.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
      mesh = model.geom_dataid[g]
      start = model.mesh_vertadr[mesh]
      yield g, model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    elif model.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
      yield g, None
    else:
      raise ValueError(f"Unsupported reset geometry: {model.geom(g).name}")


def _ground_clearance(model, data, shapes):
  lowest = np.inf
  for g, vertices in shapes:
    up = data.geom_xmat[g].reshape(3, 3)[2]
    if vertices is None:
      r, half = model.geom_size[g, :2]
      depth = r * np.hypot(up[0], up[1]) + half * abs(up[2])
    else:
      depth = -(vertices @ up).min()
    lowest = min(lowest, data.geom_xpos[g, 2] - depth)
  return lowest


def make_startup_bank(model, joint_names, seed, count=2048):
  """Solve one folded closed chain, then sample independent hip rotations.

  Read the compiled training model without mutating its options, defaults or live
  simulation data. All emitted joint columns follow the training entity order.
  """
  data = mj.MjData(model)
  rng = np.random.default_rng(seed)
  root, = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)
  adr = model.jnt_qposadr[root]
  pose = data.qpos[adr:adr + 7]
  pose[:] = [0., 0., 0., 1., 0., 0., 0.]
  addresses = np.array([model.joint('robot/' + name).qposadr[0] for name in joint_names])
  pairs = np.array([[model.site(f'robot/{side}_{part}_site{i}').id for part in ('front', 'rear')]
                    for side in ('Left', 'Right') for i in (1, 2)])
  hinges = []
  # Fit the two planar closed loops and axle position simultaneously. Follow
  # the assembly branch from the neutral configuration to avoid flipped links.
  for side, loops in (('l', pairs[:2]), ('r', pairs[2:])):
    bodies = [model.body(f'robot/{side}{suffix}_Link').id for suffix in
              ('f0', 'f1', '20', '21', '22', '23')]
    if not np.all(model.body_jntnum[bodies] == 1):
      raise ValueError(f"Expected one hinge per {side} leg link")
    joints = model.body_jntadr[bodies]
    indices = model.jnt_qposadr[joints]
    hinges.append(indices[[0, 2]])
    axle = model.body(f'robot/{side}_wheel_Link').id
    mj.mj_forward(model, data)
    start_xz = data.xpos[axle, [0, 2]].copy()
    target_xz = np.array([0., -0.04])  # 10 cm folded base height, 6 cm wheel radius.
    bounds = model.jnt_range[joints].copy()
    bounds[~model.jnt_limited[joints].astype(bool)] = [-np.inf, np.inf]

    def residual(q):
      data.qpos[indices] = q
      mj.mj_forward(model, data)
      gap = data.site_xpos[loops[:, 0]] - data.site_xpos[loops[:, 1]]
      return np.concatenate((data.xpos[axle, [0, 2]] - desired, gap[:, [0, 2]].ravel()))

    q = data.qpos[indices].copy()
    for fraction in np.linspace(0., 1., 12):
      desired = start_xz + fraction * (target_xz - start_xz)
      q = least_squares(residual, q, bounds=bounds.T, gtol=1e-11).x
    if np.max(np.abs(residual(q))) > 1e-4:
      raise ValueError(f"Cannot assemble folded {side} leg on training model")

  pitch = -0.22
  pose[3:] = [np.cos(pitch / 2), 0., np.sin(pitch / 2), 0.]
  folded = data.qpos.copy()
  shapes = tuple(_collision_shapes(model))
  bank = np.zeros((count, 13 + len(addresses)), dtype=np.float32)
  hinges = np.asarray(hinges)
  for row, angles in zip(bank, rng.uniform(-np.pi, np.pi, (count, 2)), strict=True):
    data.qpos[:] = folded
    data.qpos[hinges] += angles[:, None]
    mj.mj_forward(model, data)
    pose[2] = 1e-5 - _ground_clearance(model, data, shapes)
    mj.mj_forward(model, data)
    gap = data.site_xpos[pairs[:, 0]] - data.site_xpos[pairs[:, 1]]
    if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qacc).all()
        or np.linalg.norm(gap, axis=1).max() > 1e-3):
      raise ValueError("Invalid folded pose or closed-chain gap above 1 mm")
    row[:7] = pose
    row[13:] = data.qpos[addresses]
  return bank
