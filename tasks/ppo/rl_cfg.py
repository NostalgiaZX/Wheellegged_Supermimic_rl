"""PPO runner configuration ported from fudan plane LeggedRobotCfgPPO.

Uses the Fudan ``ActorCriticSequence`` architecture: a 128-64-3 history encoder
whose latent is fed to the actor (detached) and critic (detached), while the
encoder is trained with a separate supervised base-velocity loss.
"""

from dataclasses import dataclass

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


@dataclass
class SequenceActorModelCfg(RslRlModelCfg):
  """Actor model with history encoder (Fudan ActorCriticSequence)."""

  class_name: str = "tasks.ppo.sequence_model:SequenceActorModel"
  encoder_hidden_dims: tuple[int, ...] = (128, 64)
  latent_dim: int = 3
  history_group: str = "actor"


@dataclass
class SequenceCriticModelCfg(RslRlModelCfg):
  """Critic model consuming [privileged obs, encoder latent]."""

  class_name: str = "tasks.ppo.sequence_model:SequenceCriticModel"
  encoder_hidden_dims: tuple[int, ...] = (128, 64)
  latent_dim: int = 3
  history_group: str = "actor"
  critic_group: str = "critic"


@dataclass
class SequencePPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """PPO + auxiliary encoder loss optimizer."""

  class_name: str = "tasks.ppo.sequence_ppo:SequencePPO"
  extra_learning_rate: float = 1e-3


def wheelleg_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=SequenceActorModelCfg(
      hidden_dims=(128, 64, 32),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
      },
    ),
    critic=SequenceCriticModelCfg(
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=False,
    ),
    algorithm=SequencePPOAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.005,
      max_grad_norm=1.0,
      optimizer="adam",
      clip_actions=100.0,
      clip_observations=100.0,
      extra_learning_rate=1.0e-3,
    ),
    experiment_name="wheelleg_plane",
    save_interval=100,
    num_steps_per_env=48,
    max_iterations=5000,
    logger="wandb",
    wandb_project="mjlab",
  )
