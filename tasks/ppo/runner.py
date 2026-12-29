"""Runner that exports ONNX metadata for the wheel-leg PD action term."""

from __future__ import annotations

from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from envs.robot_cfg import ACTION_JOINT_NAMES


class WheelLegOnPolicyRunner(VelocityOnPolicyRunner):
  """VelocityOnPolicyRunner with exporter metadata for the custom action term.

  mjlab's stock ``get_base_metadata`` assumes an action term named
  ``joint_pos`` of type ``JointPositionAction``. Our task uses the custom
  ``wheelleg_pd`` PD action term (6 motors), so we build equivalent metadata
  directly from the active action/observation configs.
  """

  def save(self, path, infos=None):
    # Serial and parallel actors have identical tensor shapes but different semantics.
    super().save(path, infos={**(infos or {}), 'action_joint_names': list(ACTION_JOINT_NAMES)})

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
    if tuple((infos or {}).get('action_joint_names', ())) != ACTION_JOINT_NAMES:
      raise ValueError('Not a parallel f0/20 checkpoint. Train a new parallel policy before playback.')
    return infos

  def get_export_metadata(self, run_name: str) -> dict:
    env = self.env.unwrapped
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term("wheelleg_pd")

    scale = action_term.scale
    if hasattr(scale, "cpu"):
      scale = scale.cpu().tolist()

    obs_names = env.observation_manager.active_terms["actor"]
    obs_scales, obs_clips, obs_hist, obs_flatten = [], [], [], []
    for name in obs_names:
      cfg = env.observation_manager.get_term_cfg("actor", name)
      if cfg.scale is None:
        obs_scales.append(1.0)
      elif hasattr(cfg.scale, "cpu"):
        obs_scales.append(cfg.scale.cpu().tolist())
      else:
        obs_scales.append(cfg.scale)
      obs_clips.append(
          [float("-inf"), float("inf")] if cfg.clip is None else list(cfg.clip)
      )
      obs_hist.append(cfg.history_length)
      obs_flatten.append(cfg.flatten_history_dim)

    return {
      "runner": "WheelLegOnPolicyRunner",
      "run_path": run_name,
      "joint_names": list(robot.joint_names),
      "action_joint_names": list(action_term.joint_names),
      "action_scale": scale,
      "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
      "command_names": list(env.command_manager.active_terms),
      "observation_names": obs_names,
      "observation_terms_scale": obs_scales,
      "observation_terms_clip": obs_clips,
      "observation_terms_history_length": obs_hist,
      "observation_terms_flatten_history_dim": obs_flatten,
    }
