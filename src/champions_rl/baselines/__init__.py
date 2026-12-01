"""Fixed baseline players and the damage estimate they share (see policies.py)."""

from champions_rl.baselines.policies import (
    BASELINES,
    Baseline,
    HeuristicPolicy,
    MaxDamagePolicy,
    RandomPolicy,
    make_baseline,
)

__all__ = ["BASELINES", "Baseline", "HeuristicPolicy", "MaxDamagePolicy", "RandomPolicy", "make_baseline"]
