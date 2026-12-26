"""Separate value targets for imagined imitation and real PPO transitions."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

HORIZON = 16


@torch.no_grad()
def lambda_returns(rewards, values, next_values, bootstrap, trace, gamma, lam):
  """Time-major GAE. A truncation can bootstrap without crossing a reset."""
  targets = torch.empty_like(rewards)
  advantage = torch.zeros_like(rewards[0])
  for t in reversed(range(len(rewards))):
    delta = rewards[t] + gamma * bootstrap[t] * next_values[t] - values[t]
    advantage = delta + gamma * lam * trace[t] * advantage
    targets[t] = values[t] + advantage
  return targets


def fit_value(head, optimizer, features, targets):
  loss = F.mse_loss(head(features).squeeze(-1), targets)
  optimizer.zero_grad(set_to_none=True)
  loss.backward()
  nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
  optimizer.step()
  return loss.detach()


class RealValueWarmup:
  """Fit just the existing PPO value MLP on contiguous real simulator steps."""

  def __init__(self, runner):
    self.alg = runner.alg
    self.head = self.alg.critic.critic
    self.opt = torch.optim.Adam(self.head.parameters(), lr=self.alg.learning_rate)
    self.length = runner.cfg["num_steps_per_env"]
    self.buffer = []
    self.last_loss = None
    self.updates = 0

  @torch.no_grad()
  def features(self, obs):
    # Identical to SequenceCriticModel.forward; store detached rollout-time
    # latents, not the next version of the independently supervised encoder.
    return torch.cat((obs["critic"], self.alg.get_policy().encode(obs["actor"])), -1)

  @torch.no_grad()
  def append(self, features, reward, next_obs, terminated, reset):
    next_value = self.head(self.features(next_obs)).squeeze(-1)
    self.buffer.append((features, reward.reshape(-1).clone(), next_value,
                        ~terminated.reshape(-1).bool(), ~reset.reshape(-1).bool()))

  def update(self, *, final=False):
    if not self.buffer or (len(self.buffer) < self.length and not final):
      return
    features, reward, next_value, bootstrap, trace = (
        torch.stack(field) for field in zip(*self.buffer, strict=True)
    )
    self.buffer.clear()
    with torch.no_grad():
      values = self.head(features).squeeze(-1)
      valid = (torch.isfinite(features).all(-1) & torch.isfinite(reward)
               & torch.isfinite(values) & (torch.isfinite(next_value) | ~bootstrap))
      targets = lambda_returns(
          torch.where(valid, reward, 0.), torch.where(valid, values, 0.),
          torch.where(valid & bootstrap, next_value, 0.), bootstrap & valid,
          trace & valid, self.alg.gamma, self.alg.lam,
      )
    x, y = features[valid], targets[valid]
    if not len(x):
      return
    # Bound the working set on large parallel runs. No PPO policy gradients.
    losses = []
    for idx in torch.randperm(len(x), device=x.device).split(4096):
      losses.append(fit_value(self.head, self.opt, x[idx], y[idx]))
    self.last_loss = torch.stack(losses).mean()
    self.updates += 1


class MimicValue(nn.Module):
  """Value of tracking the current recording, not of the PPO velocity task."""

  def __init__(self, context_dim):
    super().__init__()
    # State, reference, scaled command, DR, previous action and remaining time.
    self.net = nn.Sequential(
        nn.Linear(20 + 20 + 3 + context_dim + 6 + 1, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1),
    )
    nn.init.zeros_(self.net[-1].weight)
    nn.init.zeros_(self.net[-1].bias)

  def forward(self, features):
    return self.net(features)

  @staticmethod
  def features(state, target, hist, ctx, remaining, dt):
    return torch.cat((state, target, hist[:, -1, 6:9], ctx, hist[:, -1, 19:25],
                      (remaining * dt).unsqueeze(-1)), -1)

  def fit_rollout(self, opt, inputs, rewards, continuation, valid, gamma, lam, vmax):
    with torch.no_grad():
      x = torch.stack(inputs)
      v = self(x).squeeze(-1).clamp(max=vmax)
      masks = torch.stack(continuation)
      targets = lambda_returns(torch.stack(rewards), v[:-1], v[1:], masks, masks,
                               gamma, lam).clamp(max=vmax)
      mask = torch.stack(valid)
    return fit_value(self, opt, x[:-1][mask], targets[mask])
