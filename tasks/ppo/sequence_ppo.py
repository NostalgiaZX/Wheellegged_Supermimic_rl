"""PPO subclass that trains the Fudan latent encoder with an auxiliary loss.

Fudan's ``ActorCriticSequence`` detaches the encoder latent from the actor
gradient and trains the encoder separately to predict the base linear velocity
(the first 3 channels of the privileged critic observation):

    loss = MSE(encoder(obs_history)[:, :3], critic_obs[:, :3])

with a separate optimizer (``extra_learning_rate``, default 1e-3) and gradient
clip 0.1.  rsl_rl 5.5.2's stock PPO has no hook for this, so this subclass adds
a second pass over the rollout observations after the normal PPO update.
"""

from __future__ import annotations

from itertools import chain

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_optimizer


class SequencePPO(PPO):
  """PPO + separate encoder optimizer/loss (Fudan ActorCriticSequence)."""

  def __init__(
      self,
      *args,
      extra_learning_rate: float = 1e-3,
      optimizer: str = "adam",
      **kwargs,
  ) -> None:
    super().__init__(*args, optimizer=optimizer, **kwargs)
    self.extra_learning_rate = extra_learning_rate

    # Share the actor's encoder with the critic (like Fudan's single
    # ActorCriticSequence.encoder) and rebuild the main optimizer so the shared
    # parameters appear only once.
    if hasattr(self._raw_actor, "encoder") and hasattr(self._raw_critic, "encoder"):
      self._raw_critic.encoder = self._raw_actor.encoder
      self.critic = self._raw_critic
      self.optimizer = resolve_optimizer(optimizer)(
          list(
              dict.fromkeys(
                  chain(self.actor.parameters(), self.critic.parameters())
              )
          ),
          lr=self.learning_rate,
      )
      self.extra_optimizer = torch.optim.Adam(
          self._raw_actor.encoder.parameters(), lr=extra_learning_rate
      )
    else:
      self.extra_optimizer = None

  def update(self) -> dict[str, float]:
    loss_dict = super().update()

    if self.extra_optimizer is not None:
      actor = self._raw_actor
      # PPO.update() only resets storage.step to 0; the buffers still hold the
      # rollout observations.
      obs_flat = self.storage.observations.flatten(0, 1)
      history = obs_flat["actor"]          # (B, H, frame_dim)
      critic_obs = obs_flat["critic"]      # (B, critic_dim), base_lin_vel first
      target = critic_obs[:, :3]           # base_lin_vel * 2.0 (Fudan scale)

      batch_size = history.shape[0]
      num_mini_batches = int(self.num_mini_batches)
      mini_batch_size = batch_size // num_mini_batches
      if mini_batch_size <= 0:
        raise ValueError(
            f"rollout batch {batch_size} too small for {num_mini_batches} mini batches"
        )
      total = 0.0
      count = 0
      for _ in range(self.num_learning_epochs):
        indices = torch.randperm(
            num_mini_batches * mini_batch_size, device=self.device
        )
        for i in range(num_mini_batches):
          idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]
          latent = actor.encode(history[idx])
          velocity_loss = (latent[:, :3] - target[idx]).pow(2).mean()
          # If latent_dim > 3, Fudan also trains the extra latent channels to
          # denoise privileged obs channels 3:latent_dim.
          if getattr(actor, "latent_dim", 3) > 3:
            extra_dim = actor.latent_dim
            denoise_loss = (
                (latent[:, 3:extra_dim] - critic_obs[idx, 3:extra_dim])
                .pow(2)
                .mean()
            )
            loss = velocity_loss + denoise_loss
          else:
            loss = velocity_loss
          self.extra_optimizer.zero_grad()
          loss.backward()
          nn.utils.clip_grad_norm_(actor.encoder.parameters(), 0.1)
          self.extra_optimizer.step()
          total += loss.item()
          count += 1
      loss_dict["encoder"] = total / max(count, 1)
    else:
      loss_dict["encoder"] = 0.0

    return loss_dict
