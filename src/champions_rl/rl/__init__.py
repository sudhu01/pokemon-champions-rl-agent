"""Battle-model training: network, PPO self-play trainer, and checkpoint loading."""

from champions_rl.rl.features import ACTION_FEATURES, ActionFeaturizer, hp_potential
from champions_rl.rl.network import BattleNet, NetConfig
from champions_rl.rl.policy import ActOutput, TorchPolicy
from champions_rl.rl.ppo import PPOConfig, Trajectory, collate, gae, ppo_update, rewards_of
from champions_rl.rl.trainer import League, TrainConfig, Trainer, load_policy

__all__ = [
    "ACTION_FEATURES",
    "ActOutput",
    "ActionFeaturizer",
    "BattleNet",
    "League",
    "NetConfig",
    "PPOConfig",
    "TorchPolicy",
    "TrainConfig",
    "Trainer",
    "Trajectory",
    "collate",
    "gae",
    "hp_potential",
    "load_policy",
    "ppo_update",
    "rewards_of",
]
