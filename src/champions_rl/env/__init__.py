"""Self-play battle environment, action space and observation encoders for the battle model."""

from champions_rl.env.actions import (
    N_SLOT_ACTIONS,
    N_TEAMPREVIEW,
    PASS,
    SWITCH_ACTIONS,
    ActionMask,
    Kind,
    build_mask,
    joint_mask2,
    sample_uniform,
    teampreview_choice,
    to_choice,
)
from champions_rl.env.encoder import ObsEncoder, stack
from champions_rl.env.selfplay import Batch, Decision, Finished, Matchup, SelfPlayEnv, run_policies
from champions_rl.env.vocab import Vocab, build_static_tables, default_vocab

__all__ = [
    "N_SLOT_ACTIONS",
    "N_TEAMPREVIEW",
    "PASS",
    "SWITCH_ACTIONS",
    "ActionMask",
    "Batch",
    "Decision",
    "Finished",
    "Kind",
    "Matchup",
    "ObsEncoder",
    "SelfPlayEnv",
    "Vocab",
    "build_mask",
    "build_static_tables",
    "default_vocab",
    "joint_mask2",
    "run_policies",
    "sample_uniform",
    "stack",
    "teampreview_choice",
    "to_choice",
]
