"""Fudan-style history latent encoder models for rsl_rl 5.5.2.

Port of ``fudan_rl_wheel_leg/plane/.../rsl_rl/modules/actor_critic_sequence.py``:

    encoder: 125-D observation history -> 128 -> 64 -> 3-D latent
    actor:   [25-D current obs, latent.detach()] -> 128 -> 64 -> 32 -> 6 actions
    critic:  [privileged obs, latent] -> 256 -> 128 -> 64 -> 1

The actor observation group is a ``(num_envs, 5, 25)`` stack in
chronological order (oldest -> newest), so the newest frame is the current
observation and the flattened 125-D vector matches Fudan's ``obs_history``
ordering (frame-major).
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_class


def _history_frame_dim(history: torch.Tensor) -> tuple[int, int, int]:
  """Return (history_len, frame_dim, history_dim) for a 3D/2D history tensor."""
  if history.dim() == 3:
    history_len, frame_dim = int(history.shape[-2]), int(history.shape[-1])
    return history_len, frame_dim, history_len * frame_dim
  if history.dim() == 2:
    return 1, int(history.shape[-1]), int(history.shape[-1])
  raise ValueError(
      f"Expected observation history with 2 or 3 dims, got shape {tuple(history.shape)}"
  )


def _flatten_history(history: torch.Tensor) -> torch.Tensor:
  return history.reshape(history.shape[0], -1)


class SequenceActorModel(nn.Module):
  """History encoder + actor MLP (Fudan ActorCriticSequence actor part)."""

  is_recurrent = False

  def __init__(
      self,
      obs,
      obs_groups: dict[str, list[str]],
      obs_set: str,
      output_dim: int,
      hidden_dims: tuple[int, ...] | list[int] = (128, 64, 32),
      activation: str = "elu",
      obs_normalization: bool = False,
      distribution_cfg: dict | None = None,
      encoder_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
      latent_dim: int = 3,
      history_group: str = "actor",
      **kwargs: Any,
  ) -> None:
    super().__init__()
    del kwargs  # Extra rsl_rl model cfg fields are irrelevant here.
    self.obs_groups = list(obs_groups[obs_set])
    self.history_group = history_group if history_group in obs else self.obs_groups[0]
    sample = obs[self.history_group]
    self.history_len, self.frame_dim, self.history_dim = _history_frame_dim(sample)
    self.current_dim = self.frame_dim
    self.latent_dim = int(latent_dim)
    self.obs_normalization = bool(obs_normalization)
    self.obs_normalizer = nn.Identity()
    self.obs_dim = self.current_dim
    self._latent: torch.Tensor | None = None

    # Encoder: history (125) -> 128 -> 64 -> latent (3).
    self.encoder = MLP(
        self.history_dim,
        self.latent_dim,
        list(encoder_hidden_dims),
        activation,
    )

    # Distribution (GaussianDistribution with learnable std).
    if distribution_cfg is not None:
      dist_class, dist_cfg = resolve_class(distribution_cfg)
      self.distribution = dist_class(output_dim, **dist_cfg)
      mlp_output_dim = self.distribution.input_dim
    else:
      self.distribution = None
      mlp_output_dim = output_dim

    # Actor: [current obs (25), latent (3)] -> 128 -> 64 -> 32 -> 6.
    self.actor = MLP(
        self.current_dim + self.latent_dim,
        mlp_output_dim,
        list(hidden_dims),
        activation,
    )
    if self.distribution is not None:
      self.distribution.init_mlp_weights(self.actor)

  # ------------------------------------------------------------------
  # Observation splitting.
  # ------------------------------------------------------------------
  def _split_obs(self, obs) -> tuple[torch.Tensor, torch.Tensor]:
    x = obs[self.history_group]
    if x.dim() == 3:
      current = x[:, -1, :]
      history = _flatten_history(x)
    elif x.dim() == 2:
      current = x
      history = x
    else:
      raise ValueError(f"Unexpected obs shape: {tuple(x.shape)}")
    return current, history

  def encode(self, history: torch.Tensor) -> torch.Tensor:
    """Run the encoder on history of shape (B, H, 25) or (B, H*25)."""
    if history.dim() > 2:
      history = _flatten_history(history)
    return self.encoder(history)

  # ------------------------------------------------------------------
  # rsl_rl model interface.
  # ------------------------------------------------------------------
  def forward(
      self,
      obs,
      masks: torch.Tensor | None = None,
      hidden_state=None,
      stochastic_output: bool = False,
  ) -> torch.Tensor:
    del masks, hidden_state
    current, history = self._split_obs(obs)
    latent = self.encoder(history)
    self._latent = latent
    # Fudan: actor sees current obs + detached latent.
    actor_input = torch.cat((current, latent.detach()), dim=-1)
    mlp_output = self.actor(actor_input)
    if self.distribution is not None:
      if stochastic_output:
        self.distribution.update(mlp_output)
        return self.distribution.sample()
      return self.distribution.deterministic_output(mlp_output)
    return mlp_output

  def get_latent(self, obs=None, masks=None, hidden_state=None) -> torch.Tensor | None:
    if obs is not None:
      _, history = self._split_obs(obs)
      self._latent = self.encoder(history)
    return self._latent

  def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
    del dones, hidden_state

  def get_hidden_state(self):
    return None

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    del dones

  # Distribution helpers expected by PPO.
  @property
  def output_mean(self) -> torch.Tensor:
    return self.distribution.mean

  @property
  def output_std(self) -> torch.Tensor:
    return self.distribution.std

  @property
  def output_entropy(self) -> torch.Tensor:
    return self.distribution.entropy

  @property
  def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
    return self.distribution.params

  def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    return self.distribution.log_prob(outputs)

  def get_kl_divergence(self, old_params, new_params) -> torch.Tensor:
    return self.distribution.kl_divergence(old_params, new_params)

  def update_normalization(self, obs) -> None:
    # Fudan's ActorCriticSequence does not normalize observations.
    del obs

  # ------------------------------------------------------------------
  # Export.
  # ------------------------------------------------------------------
  def as_onnx(self) -> nn.Module:
    return _OnnxSequenceActor(self)

  def as_jit(self) -> nn.Module:
    return _TorchSequenceActor(self)


class SequenceCriticModel(nn.Module):
  """Critic MLP over [privileged obs, latent] (latent computed from history).

  The encoder is shared with the actor by ``SequencePPO`` after construction so
  both models use exactly the same latent.  Latent is detached, matching the
  stored rollout latent used by Fudan's critic.
  """

  is_recurrent = False

  def __init__(
      self,
      obs,
      obs_groups: dict[str, list[str]],
      obs_set: str,
      output_dim: int,
      hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
      activation: str = "elu",
      obs_normalization: bool = False,
      distribution_cfg: dict | None = None,
      encoder_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
      latent_dim: int = 3,
      history_group: str = "actor",
      critic_group: str = "critic",
      **kwargs: Any,
  ) -> None:
    super().__init__()
    del obs_normalization, distribution_cfg, kwargs
    self.obs_groups = list(obs_groups[obs_set])
    self.history_group = history_group
    self.critic_group = critic_group
    self.history_len, self.frame_dim, self.history_dim = _history_frame_dim(
        obs[history_group]
    )
    self.latent_dim = int(latent_dim)
    self.critic_dim = int(obs[critic_group].shape[-1])

    # Placeholder encoder (same architecture as actor); replaced by the actor's
    # encoder instance in SequencePPO.__init__.
    self.encoder = MLP(
        self.history_dim,
        self.latent_dim,
        list(encoder_hidden_dims),
        activation,
    )
    self.critic = MLP(
        self.critic_dim + self.latent_dim,
        output_dim,
        list(hidden_dims),
        activation,
    )

  def _history_flat(self, obs) -> torch.Tensor:
    h = obs[self.history_group]
    if h.dim() > 2:
      h = _flatten_history(h)
    return h

  def forward(
      self,
      obs,
      masks: torch.Tensor | None = None,
      hidden_state=None,
      stochastic_output: bool = False,
  ) -> torch.Tensor:
    del masks, hidden_state, stochastic_output
    history = self._history_flat(obs)
    latent = self.encoder(history).detach()
    critic_obs = torch.cat((obs[self.critic_group], latent), dim=-1)
    return self.critic(critic_obs)

  def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
    del dones, hidden_state

  def get_hidden_state(self):
    return None

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    del dones

  def update_normalization(self, obs) -> None:
    del obs


# ----------------------------------------------------------------------
# Export wrappers.
# ----------------------------------------------------------------------


class _OnnxSequenceActor(nn.Module):
  is_recurrent = False

  def __init__(self, model: SequenceActorModel) -> None:
    super().__init__()
    self.encoder = copy.deepcopy(model.encoder)
    self.actor = copy.deepcopy(model.actor)
    self.deterministic_output = (
        model.distribution.as_deterministic_output_module()
        if model.distribution is not None
        else nn.Identity()
    )
    self.history_len = model.history_len
    self.frame_dim = model.frame_dim
    self.history_dim = model.history_dim
    self.latent_dim = model.latent_dim

  def forward(self, obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    h = history.reshape(history.shape[0], -1)
    latent = self.encoder(h)
    out = self.actor(torch.cat((obs, latent), dim=-1))
    return self.deterministic_output(out)

  def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(1, self.frame_dim),
        torch.zeros(1, self.history_len, self.frame_dim),
    )

  @property
  def input_names(self) -> list[str]:
    return ["obs", "history"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]


class _TorchSequenceActor(nn.Module):
  def __init__(self, model: SequenceActorModel) -> None:
    super().__init__()
    self.encoder = copy.deepcopy(model.encoder)
    self.actor = copy.deepcopy(model.actor)
    self.deterministic_output = (
        model.distribution.as_deterministic_output_module()
        if model.distribution is not None
        else nn.Identity()
    )

  def forward(self, obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    latent = self.encoder(history.reshape(history.shape[0], -1))
    out = self.actor(torch.cat((obs, latent), dim=-1))
    return self.deterministic_output(out)

  @torch.jit.export
  def reset(self) -> None:
    pass
