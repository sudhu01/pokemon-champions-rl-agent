"""What a policy actually does: how often it Protects, Fake Outs, switches, sets speed control.

`TacticCounter` wraps any batched env policy (`List[Decision] -> List[Action]`) and
tallies the slot actions it returns on move turns (forced switches and passes are not
counted). Comparing these rates between the PPO agent and the heuristic shows which
tactics the agent hasn't learned.

Categories (each counted per slot action on a move turn; `n` is the number of such
slot actions, `turn1_n` those on battle turn 1):

  attack     damaging move
  spread     damaging move that hits both foes (or everything adjacent)
  ally_hit   damaging move aimed at our own ally
  protect    Protect-like move (Protect, Detect, Wide Guard, ...)
  fakeout    Fake Out; `fakeout_t1` is Fake Out on turn 1 (out of turn1_n)
  speed      Tailwind or Trick Room
  status     any other status move
  switch     voluntary switch
  mega       Mega Evolution this turn
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

from champions_rl.baselines.damage import damaging, move_targets
from champions_rl.baselines.policies import PROTECT_MOVES
from champions_rl.env.actions import Kind, decode_action
from champions_rl.env.selfplay import Action, Decision

GUARDS = PROTECT_MOVES | {"wideguard", "quickguard", "craftyshield", "matblock"}
SPEED_MOVES = {"tailwind", "trickroom"}
SPREAD_TARGETS = {"allAdjacentFoes", "allAdjacent"}
CATEGORIES = ("attack", "spread", "ally_hit", "protect", "fakeout", "fakeout_t1", "speed", "status",
              "switch", "mega")


def classify(decision: Decision, slot: int, action: int) -> List[str]:
    """Categories of one slot action on a move turn ([] for pass)."""
    kind, index, target, mega = decode_action(action)
    if kind == "switch":
        return ["switch"]
    if kind != "move":
        return []
    out = ["mega"] if mega else []
    active = (decision.request or {}).get("active") or []
    moves = active[slot].get("moves", []) if slot < len(active) else []
    if index >= len(moves):
        return out
    move = moves[index]
    move_id = move.get("id", "")
    if move_id in GUARDS:
        out.append("protect")
    elif move_id == "fakeout":
        out.append("fakeout")
        if decision.turn <= 1:
            out.append("fakeout_t1")
    elif move_id in SPEED_MOVES:
        out.append("speed")
    elif damaging(move_id):
        out.append("attack")
        if move_targets(move_id, move.get("target")) in SPREAD_TARGETS:
            out.append("spread")
        elif target == 2:
            out.append("ally_hit")
    else:
        out.append("status")
    return out


class TacticCounter:
    def __init__(self, policy) -> None:
        self.policy = policy
        self.counts: Counter = Counter()

    def __call__(self, decisions: Sequence[Decision]) -> List[Action]:
        actions = self.policy(decisions)
        for d, (a1, a2) in zip(decisions, actions):
            if d.kind != Kind.MOVE:
                continue
            for slot, a in enumerate((a1, a2)):
                cats = classify(d, slot, a)
                if not cats:
                    continue
                self.counts["n"] += 1
                if d.turn <= 1:
                    self.counts["turn1_n"] += 1
                self.counts.update(cats)
        return actions

    def rates(self) -> Dict[str, float]:
        """Share of counted slot actions in each category (fakeout_t1: share of turn-1 ones)."""
        n = max(self.counts["n"], 1)
        out = {c: self.counts[c] / n for c in CATEGORIES if c != "fakeout_t1"}
        out["fakeout_t1"] = self.counts["fakeout_t1"] / max(self.counts["turn1_n"], 1)
        out["n"] = self.counts["n"]
        return out


def format_rates(rates: Dict[str, float]) -> str:
    return " ".join(f"{c} {100 * rates[c]:.1f}%" for c in CATEGORIES if c in rates)
