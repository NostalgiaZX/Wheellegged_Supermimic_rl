#!/usr/bin/env python3
"""Real2sim parameter identification utility (Fudan/RM style).

Identify joint damping / dry friction / armature / motor torque scale from
recorded active-joint trajectories under known motor torques (single-joint or
whole-robot bench data, base can be prescribed).

Data format (npz):
  torque          (T, 6)   applied motor torques [lf0, l20, l_wheel, rf0, r20, r_wheel] (Nm)
  joint_names     (6,)     optional full joint names in that order (not legacy f1 data)
  joint_pos       (T, 6)   active joint positions [rad] (same order)
  joint_vel       (T, 6)   active joint velocities [rad/s] (optional)
  time            (T,)     seconds (optional; else --control-dt)
  optional prescribed root state:
  root_pos_w (T,3), root_quat_w (T,4, wxyz), root_lin_vel_w (T,3), root_ang_vel_w (T,3)

If root_* is absent the base is held fixed at the initial pose and the robot is
evaluated as a joint bench (other joints / passive chain still simulated).

Examples:
  python scripts/sysid.py --synthetic                 # self-test on synthetic data
  python scripts/sysid.py --data real.npz --out resources/sysid/identified.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares

from envs.parallel_kinematics import close_chain
from envs.robot_cfg import (
  ACTION_JOINT_NAMES,
  ACTUATOR_NAMES,
  DEFAULT_BASE_HEIGHT,
  DEFAULT_JOINT_ANGLES,
  LEG_TORQUE_LIMIT,
  ROBOT_XML,
  WHEEL_TORQUE_LIMIT,
)

PARAM_NAMES = ("damping", "frictionloss", "armature", "torque_scale")


def _active_adrs(m: mujoco.MjModel, names=ACTION_JOINT_NAMES):
  jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
  if min(jids) < 0:
    raise RuntimeError(f"missing joints: {[n for n,j in zip(names,jids) if j<0]}")
  return (
      [int(m.jnt_qposadr[j]) for j in jids],
      [int(m.jnt_dofadr[j]) for j in jids],
  )


def _set_root(d: mujoco.MjData, root: dict[str, np.ndarray] | None, k: int) -> None:
  if root is None:
    # Hold base at its initial state (fixed-base bench).
    return
  d.qpos[0:3] = root["pos"][k]
  d.qpos[3:7] = root["quat"][k]
  d.qvel[0:3] = root["lin_vel"][k]
  d.qvel[3:6] = root["ang_vel"][k]


def _params_from_x(x, names, active_count, nominal, param_set):
  out = {}
  i = 0
  for pname in param_set:
    out[pname] = x[i : i + active_count].copy() if pname != "torque_scale" else x[i : i + active_count].copy()
    i += active_count
  return out


def simulate(
    m,
    torque,
    q_init,
    qd_init,
    dt,
    decimation,
    root=None,
    delay_steps=0,
    params=None,
    param_set=PARAM_NAMES,
):
  """Replay torque sequence; return active q, qd sampled at control rate."""
  q_adr, v_adr = _active_adrs(m)
  if params is not None:
    for j, adr in enumerate(v_adr):
      if "damping" in params:
        m.dof_damping[adr] = params["damping"][j]
      if "frictionloss" in params:
        m.dof_frictionloss[adr] = params["frictionloss"][j]
      if "armature" in params:
        m.dof_armature[adr] = params["armature"][j]
  torque_scale = params.get("torque_scale", np.ones(len(q_adr))) if params else np.ones(len(q_adr))
  limits = np.array(
      [LEG_TORQUE_LIMIT if i in (0, 1, 3, 4) else WHEEL_TORQUE_LIMIT for i in range(6)]
  )
  d = mujoco.MjData(m)
  d.qpos[0:7] = [0.0, 0.0, DEFAULT_BASE_HEIGHT, 1.0, 0.0, 0.0, 0.0]
  # The standalone MJCF has a free root followed by scalar hinges in XML order.
  names = tuple(m.joint(i).name for i in range(1, m.njnt))
  d.qpos[7:] = [DEFAULT_JOINT_ANGLES[name] for name in names]
  d.qpos[q_adr] = q_init
  d.qvel[v_adr] = qd_init
  q, dq = close_chain(torch.from_numpy(d.qpos[None, 7:]), torch.from_numpy(d.qvel[None, 6:]), names)
  d.qpos[7:] = q[0].numpy()
  d.qvel[6:] = dq[0].numpy()
  motor_ids = [m.actuator(name).id for name in ACTUATOR_NAMES]
  if tuple(m.joint(i).name for i in m.actuator_trnid[motor_ids, 0]) != tuple(ACTION_JOINT_NAMES):
    raise ValueError("XML motor targets do not match the parallel six-axis order")
  if root is not None:
    _set_root(d, root, 0)
  mujoco.mj_forward(m, d)

  T = torque.shape[0]
  out_q = np.zeros((T, len(q_adr)))
  out_qd = np.zeros_like(out_q)
  for k in range(T):
    # The measured first sample is the reset state, before torque[0] acts.
    out_q[k] = d.qpos[q_adr]
    out_qd[k] = d.qvel[v_adr]
    if root is not None:
      _set_root(d, root, k)
    src = max(0, k - delay_steps)
    tau = torque[src] * torque_scale
    tau = np.clip(tau, -limits, limits)
    for _ in range(decimation):
      if root is not None:
        _set_root(d, root, k)
      else:
        # fixed-base bench: keep root at origin pose
        d.qpos[0:7] = [0.0, 0.0, DEFAULT_BASE_HEIGHT, 1.0, 0.0, 0.0, 0.0]
        d.qvel[0:6] = 0.0
      d.ctrl[motor_ids] = tau
      mujoco.mj_step(m, d)
  return out_q, out_qd


def identify(
    torque,
    joint_pos,
    joint_vel=None,
    time=None,
    dt=0.005,
    decimation=2,
    root=None,
    delay_steps=0,
    param_set=("damping", "frictionloss", "armature", "torque_scale"),
    max_nfev=60,
    verbose=True,
):
  m = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
  m.opt.timestep = dt
  q_adr, v_adr = _active_adrs(m)
  T = torque.shape[0]
  if joint_vel is None:
    joint_vel = np.gradient(joint_pos, axis=0) / (dt * decimation)

  nominal = {
      "damping": m.dof_damping[v_adr].copy(),
      "frictionloss": m.dof_frictionloss[v_adr].copy(),
      "armature": m.dof_armature[v_adr].copy(),
      "torque_scale": np.ones(len(v_adr)),
  }
  # Parameter bounds.
  bounds = {
      "damping": (np.full(6, 0.0), np.full(6, 1.0)),
      "frictionloss": (np.full(6, 0.0), np.full(6, 1.0)),
      "armature": (np.full(6, 0.0), np.full(6, 0.05)),
      "torque_scale": (np.full(6, 0.5), np.full(6, 1.5)),
  }
  x0 = np.concatenate([nominal[p] for p in param_set])
  lb = np.concatenate([bounds[p][0] for p in param_set])
  ub = np.concatenate([bounds[p][1] for p in param_set])

  def unpack(x):
    out = {}
    i = 0
    for p in param_set:
      out[p] = x[i : i + 6]
      i += 6
    return out

  def residual(x):
    params = unpack(x)
    q_sim, qd_sim = simulate(
        m, torque, joint_pos[0], joint_vel[0], dt, decimation,
        root=root, delay_steps=delay_steps, params=params, param_set=param_set,
    )
    rq = (q_sim - joint_pos).ravel()
    rqd = ((qd_sim - joint_vel) * 0.05).ravel()
    return np.concatenate([rq, rqd])

  if verbose:
    print("nominal:", {k: np.round(v, 4).tolist() for k, v in nominal.items()})
  res = least_squares(
      residual, x0, bounds=(lb, ub), max_nfev=max_nfev, xtol=1e-4, ftol=1e-4, verbose=0
  )
  params = unpack(res.x)
  r = residual(res.x)
  q_err = float(np.sqrt(np.mean(r[: T * 6] ** 2)))
  qd_err = float(np.sqrt(np.mean((r[T * 6 :] / 0.05) ** 2)))
  if verbose:
    print("success:", res.success, "cost:", res.cost, "nfev:", res.nfev)
    print("identified:")
    for k, v in params.items():
      print(" ", k, np.round(v, 5).tolist())
    print(f"q_rmse={q_err:.5g} rad, qd_rmse={qd_err:.5g} rad/s")
  return params, {"q_rmse": q_err, "qd_rmse": qd_err, "cost": float(res.cost),
                  "nominal": {k: v.tolist() for k, v in nominal.items()}}


def synthetic_data(seed=0, T=150, dt=0.005, decimation=2):
  """Generate synthetic replay data from a known perturbed model (self-test)."""
  rng = np.random.default_rng(seed)
  m = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
  m.opt.timestep = dt
  q_adr, v_adr = _active_adrs(m)
  true = {
      "damping": np.array([0.08, 0.08, 0.02, 0.08, 0.08, 0.02]),
      "frictionloss": np.array([0.05, 0.05, 0.01, 0.05, 0.05, 0.01]),
      "armature": np.array([0.01, 0.01, 0.002, 0.01, 0.01, 0.002]),
      "torque_scale": np.array([0.8, 0.85, 0.9, 0.8, 0.85, 0.9]),
  }
  for j, adr in enumerate(v_adr):
    m.dof_damping[adr] = true["damping"][j]
    m.dof_frictionloss[adr] = true["frictionloss"][j]
    m.dof_armature[adr] = true["armature"][j]
  q0 = np.array([DEFAULT_JOINT_ANGLES[name] for name in ACTION_JOINT_NAMES])
  qd0 = np.zeros(6)
  # Smooth random torque excitation (legs a few Nm, wheels < 0.5 Nm).
  t = np.arange(T) * dt * decimation
  torque = np.zeros((T, 6))
  for j in range(6):
    amp = 3.0 if j in (0, 1, 3, 4) else 0.2
    freq = rng.uniform(0.5, 2.0)
    phase = rng.uniform(0, 2 * np.pi)
    torque[:, j] = amp * np.sin(2 * np.pi * freq * t + phase)
  q, qd = simulate(m, torque, q0, qd0, dt, decimation, params=true)
  return torque, q, qd, true


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--data", type=str, default=None, help="recorded trajectory .npz")
  ap.add_argument("--out", type=str, default=None, help="output JSON path")
  ap.add_argument("--synthetic", action="store_true", help="run synthetic self-test")
  ap.add_argument("--dt", type=float, default=0.005, help="physics timestep")
  ap.add_argument("--decimation", type=int, default=2)
  ap.add_argument("--control-dt", type=float, default=None)
  ap.add_argument("--delay-steps", type=int, default=0)
  ap.add_argument("--max-nfev", type=int, default=60)
  ap.add_argument("--params", type=str, default="damping,frictionloss,armature,torque_scale")
  args = ap.parse_args()
  param_set = tuple(p.strip() for p in args.params.split(",") if p.strip())
  for p in param_set:
    if p not in PARAM_NAMES:
      raise SystemExit(f"unknown parameter {p}; valid: {PARAM_NAMES}")

  if args.synthetic:
    torque, q, qd, true = synthetic_data(dt=args.dt, decimation=args.decimation)
    params, stats = identify(
        torque, q, qd, dt=args.dt, decimation=args.decimation,
        delay_steps=args.delay_steps, param_set=param_set, max_nfev=args.max_nfev,
    )
    print("true:", {k: v.tolist() for k, v in true.items()})
    return

  if not args.data:
    raise SystemExit("provide --data or --synthetic")
  data = np.load(args.data)
  if "joint_names" in data and tuple(data["joint_names"].astype(str)) != tuple(ACTION_JOINT_NAMES):
    raise SystemExit(f"expected parallel joint_names in order: {ACTION_JOINT_NAMES}")
  torque = np.asarray(data["torque"], dtype=np.float64)
  q = np.asarray(data["joint_pos"], dtype=np.float64)
  qd = np.asarray(data["joint_vel"], dtype=np.float64) if "joint_vel" in data else None
  if (torque.ndim != 2 or torque.shape[1] != len(ACTION_JOINT_NAMES) or
      q.shape != torque.shape or (qd is not None and qd.shape != torque.shape)):
    raise SystemExit("torque, joint_pos and optional joint_vel must all have shape (T, 6)")
  time = data["time"] if "time" in data else None
  decimation = args.decimation
  if time is not None and len(time) > 1:
    control_dt = float(np.median(np.diff(time)))
    decimation = max(1, int(round(control_dt / args.dt)))
  elif args.control_dt:
    decimation = max(1, int(round(args.control_dt / args.dt)))
  root = None
  keys = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")
  if all(k in data for k in keys):
    root = {"pos": data["root_pos_w"], "quat": data["root_quat_w"],
            "lin_vel": data["root_lin_vel_w"], "ang_vel": data["root_ang_vel_w"]}
  params, stats = identify(
      torque, q, qd, time=time, dt=args.dt, decimation=decimation,
      root=root, delay_steps=args.delay_steps, param_set=param_set,
      max_nfev=args.max_nfev,
  )
  if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "joint_names": list(ACTION_JOINT_NAMES),
        "params": {k: v.tolist() for k, v in params.items()},
        "stats": stats,
    }
    with open(args.out, "w") as f:
      json.dump(payload, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
  main()
