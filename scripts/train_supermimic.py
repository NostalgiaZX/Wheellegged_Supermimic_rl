#!/usr/bin/env python3
"""LQR trajectory warmup followed by shared recovery and velocity PPO."""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "offline")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tasks  # noqa: E402  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.os import dump_yaml  # noqa: E402
from supermimic.scripts.train_utils import setup_device  # noqa: E402

from tasks.supermimic.mixed_recovery import configure_mixed  # noqa: E402
from tasks.supermimic.simulation import configure_simulation  # noqa: E402
from tasks.ppo.env_cfg import COMMAND_NAME  # noqa: E402

LQR_RECORDINGS = Path(__file__).resolve().parents[1] / "lqr_recordings"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--num-envs", type=int, default=64)
  parser.add_argument("--motion-file", default=str(LQR_RECORDINGS),
                      help="LQR NPZ, or a directory of LQR clips sampled per environment and reset")
  parser.add_argument("--run-name", default="wheelleg-sm")
  parser.add_argument("--max-iterations", type=int, default=4000,
                      help="Reference collection steps plus subsequent PPO updates")
  parser.add_argument("--save-interval", type=int, default=1000)
  parser.add_argument("--log-interval", type=int, default=10)
  parser.add_argument("--stage-switch-iter", type=int, default=2000,
                      help="Number of single-step trajectory collection iterations")
  parser.add_argument("--device", default=None)
  parser.add_argument("--recovery-ratio", type=float, default=0.30,
                      help="Probability of a folded start per PPO reset; 0 disables mixed training")
  args = parser.parse_args()
  if not 0 <= args.recovery_ratio <= 1:
    parser.error("--recovery-ratio must be in [0, 1]")
  if not 0 <= args.stage_switch_iter < args.max_iterations:
    parser.error("--stage-switch-iter must be nonnegative and smaller than --max-iterations")
  if min(args.num_envs, args.save_interval, args.log_interval) <= 0:
    parser.error("--num-envs, --save-interval and --log-interval must be positive")
  if Path(args.run_name).name != args.run_name or not args.run_name:
    parser.error("--run-name must be a nonempty directory name without slashes")

  task = tasks.PPO_TASK_ID
  motion_files = []
  references = []
  if args.stage_switch_iter:
    from tasks.supermimic.ppo_warmup import MotionReference, list_motions, warmup_reference
    from tasks.supermimic.warmup_critics import HORIZON

    try:
      motion_files = list_motions(args.motion_file)
      for motion_file in motion_files:
        references.append(MotionReference.from_motion(motion_file))
    except (OSError, ValueError, KeyError) as exc:
      parser.error(str(exc))
  ppo_iterations = args.max_iterations - args.stage_switch_iter
  env_cfg = load_env_cfg(task, play=False)
  agent = load_rl_cfg(task)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = agent.seed
  configure_simulation(env_cfg, training=True)
  if args.recovery_ratio:
    configure_mixed(env_cfg, args.recovery_ratio)
  agent.max_iterations = ppo_iterations
  agent.run_name = args.run_name
  agent.save_interval = args.save_interval
  agent.upload_model = False  # Metrics may use W&B; checkpoints stay local.
  timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
  log_dir = Path("logs", "rsl_rl", agent.experiment_name, f"{timestamp}_{args.run_name}")
  params = log_dir / "params"
  params.mkdir(parents=True, exist_ok=False)
  dump_yaml(params / "env.yaml", asdict(env_cfg))
  dump_yaml(params / "agent.yaml", asdict(agent))
  if references:
    dump_yaml(params / "reference.yaml", {
        "num_clips": len(references), "sampling": "uniform_per_environment_on_reset",
        "clips": [
            {"motion_file": str(path), "frames": len(ref.commands), "fps": ref.fps}
            for path, ref in zip(motion_files, references, strict=True)
        ],
        "warmup_steps": args.stage_switch_iter,
        "imagination_horizon": HORIZON, "dual_critic": True,
        "real_value_rollout_steps": agent.num_steps_per_env,
        "ppo_updates": ppo_iterations, "command_order": ["vx", "wz", "height"],
    })
    print(f"[INFO] LQR references: {len(references)} clip(s), independently sampled per environment")
  print(f"[INFO] {task}; envs={args.num_envs}; logs={log_dir}; "
        f"warmup_steps={args.stage_switch_iter}, standalone_ppo_updates={ppo_iterations}")

  device = setup_device(args.device)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device),
                           clip_actions=agent.clip_actions)
  try:
    runner_cls = load_runner_cls(task)
    runner = runner_cls(env, asdict(agent), str(log_dir), device)
    runner.export_onnx_on_save = False
    if references:
      warmup_reference(runner, references, args.stage_switch_iter, args.log_interval)
      warmup_dir = log_dir / "reference_warmup"
      warmup_dir.mkdir(exist_ok=False)
      runner.save(str(warmup_dir / "model_0.pt"), infos={"training_stage": "reference_warmup"})
      print("[INFO] Reference checkpoint saved")
    if args.recovery_ratio:
      from tasks.supermimic.recovery_poses import make_startup_bank

      raw = env.unwrapped
      cmd = raw.command_manager.get_term(COMMAND_NAME)
      print(f"[INFO] Precomputing zero-torque landings: {cmd.cfg.settle_s:g} s per pose")
      cmd.enable(make_startup_bank(raw.sim.mj_model, cmd.robot.joint_names, agent.seed))
      print(f"[INFO] Mixed PPO: folded reset probability={args.recovery_ratio:g}, "
            f"settled poses per env={len(cmd.poses)}, one shared reward")
    if references or args.recovery_ratio:
      env.unwrapped.command_manager.get_term(COMMAND_NAME).cfg.manual_control = False
      env.reset()
    # Randomizing episode age can leave a newly folded robot no time to rise.
    runner.learn(num_learning_iterations=ppo_iterations,
                 init_at_random_ep_len=not bool(args.recovery_ratio))
  finally:
    env.close()


if __name__ == "__main__":
  main()
