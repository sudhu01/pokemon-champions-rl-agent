"""Direct simulator bridge: Showdown's battle engine in a Node worker, state tracked by poke-env."""

from champions_rl.sim.bridge import (
    BattleResult,
    BridgeBattle,
    Policy,
    RunStats,
    feed_protocol,
    run_battles,
    to_sim_choice,
)
from champions_rl.sim.worker import SimWorker, SimWorkerError

__all__ = [
    "BattleResult",
    "BridgeBattle",
    "Policy",
    "RunStats",
    "SimWorker",
    "SimWorkerError",
    "feed_protocol",
    "run_battles",
    "to_sim_choice",
]
