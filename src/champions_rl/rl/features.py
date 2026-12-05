"""Per-action features for the battle model, from the baselines' damage estimate.

For every decision and every (slot, slot action) pair this gives a short vector of what
that action is expected to do: damage to each foe and to our ally, whether it KOs,
whether it moves first, Fake Out flinches, Protect, Mega, speed control, and for
switches how well the incoming Pokémon matches up. The network still sees the full
observation; these features save it from having to learn the damage formula and the
type chart from the win/loss signal alone, which would take far more battles than a
CPU run has.

Everything comes from `baselines.policies.situation` / `evaluate_slot`, which use only
what the deciding player can see (own request + public state). With a `belief`
(`usage.SetBelief`) foes are estimated from usage data: stats, a likely item, and the
threat over the moves they probably have rather than only the revealed ones.
"""

from __future__ import annotations

import logging
from typing import List, Sequence

import numpy as np

from champions_rl.baselines.policies import (
    HeuristicPolicy,
    _switch_value,
    evaluate_slot,
    situation,
)
from champions_rl.env.actions import N_MOVE_ACTIONS, N_SLOT_ACTIONS, SWITCH_ACTIONS
from champions_rl.env.encoder import F_HP
from champions_rl.env.selfplay import Decision

_logger = logging.getLogger("champions_rl.rl.features")

# Column layout of one (slot, action) feature vector.
A_DMG = 0  # expected damage to foe a, foe b, our ally (fraction of max HP, capped at 2)
A_DMG_REL = 3  # damage to foe a, foe b as a fraction of their remaining HP (capped at 1)
A_KO = 5  # expected to KO foe a, foe b, our ally
A_FIRST = 8  # moves before the foes it hits
A_FLINCH = 9  # Fake Out on a foe that can flinch
A_PROTECT = 10
A_FLAT = 11  # status move (+0.05) or a move that fails (Fake Out after turn 1, repeated Protect)
A_MEGA = 12
A_SPEED = 13  # Tailwind / Trick Room: speed pairs flipped (heuristic's estimate)
A_SWITCH = 14  # incoming Pokémon: matchup value, threat it would face (fraction of its HP)
A_INCOMING = 16  # threat to the Pokémon in this slot if it stays (fraction of its HP)
A_LEGAL = 17
ACTION_FEATURES = 18

_speed_helper = HeuristicPolicy()


class ActionFeaturizer:
    """decisions -> float32 [n, 2, N_SLOT_ACTIONS, ACTION_FEATURES]. Never raises:
    a decision whose features fail is left at zeros (counted in `failures`)."""

    def __init__(self, belief=None) -> None:
        self.failures = 0
        self.belief = belief

    def __call__(self, decisions: Sequence[Decision]) -> np.ndarray:
        out = np.zeros((len(decisions), 2, N_SLOT_ACTIONS, ACTION_FEATURES), dtype=np.float32)
        for i, d in enumerate(decisions):
            try:
                self._fill(out[i], d, self.belief)
            except Exception:  # the estimate is a helper; a bad case must not stop training
                self.failures += 1
                _logger.debug("action features failed for %s %s", d.battle_id, d.side, exc_info=True)
        return out

    @staticmethod
    def _fill(f: np.ndarray, d: Decision, belief=None) -> None:
        mask = d.mask
        if mask is None or mask.auto:
            return
        sit = situation(d, belief)
        foes = sit.foes
        for s in range(2):
            legal = np.flatnonzero(mask.masks[s])
            f[s, legal, A_LEGAL] = 1.0
            mine = sit.own[s] if s < len(sit.own) else None
            if mine is not None:
                incoming = sum(sit.aim[k][s] * sit.threat[k][s] for k in sit.alive_foes())
                f[s, :, A_INCOMING] = min(incoming / max(mine.hp_frac, 0.05), 2.0)
            ally = sit.own[1 - s] if 1 - s < len(sit.own) else None
            for a in legal.tolist():
                row = f[s, a]
                if a in SWITCH_ACTIONS:
                    pos = a - SWITCH_ACTIONS[0] + 2
                    mon = sit.own[pos] if pos < len(sit.own) else None
                    if mon is not None:
                        row[A_SWITCH] = _switch_value(sit, pos)
                        threat = sum(0.5 * sit.threat[k][pos] for k in sit.alive_foes())
                        row[A_SWITCH + 1] = min(threat / max(mon.hp_frac, 0.05), 2.0)
                    continue
                if a >= N_MOVE_ACTIONS:
                    continue
                ev = evaluate_slot(sit, s, a, mask)
                for k in range(3):
                    dmg = ev.dmg[k]
                    if dmg <= 0:
                        continue
                    row[A_DMG + k] = min(dmg, 2.0)
                    who = foes[k] if k < 2 else ally
                    hp = max(who.hp_frac, 0.01) if who is not None else 1.0
                    if k < 2:
                        row[A_DMG_REL + k] = min(dmg / hp, 1.0)
                    row[A_KO + k] = float(dmg >= hp)
                row[A_FIRST] = float(ev.first)
                row[A_FLINCH] = float(ev.flinch[0] or ev.flinch[1])
                row[A_PROTECT] = float(ev.protect)
                row[A_FLAT] = ev.flat
                row[A_MEGA] = float(ev.mega)
                if ev.speed_move:
                    row[A_SPEED] = _speed_helper._speed_move_value(sit, ev.speed_move)


def hp_potential(mon_feats: np.ndarray) -> np.ndarray:
    """Reward-shaping potential from actor observations [n, 10, F]: our HP left minus
    the opponent's, in Pokémon (each side's 4 count, so the range is about -4..4).

    Opponent rows not yet seen count as full HP. Six rows exist for them but only four
    are brought, so the two never seen add a constant 2, which is subtracted. The
    potential is 0 at the start of a battle (all HP full on both sides).
    """
    ours = mon_feats[:, :4, F_HP].sum(axis=1)
    theirs = mon_feats[:, 4:10, F_HP].sum(axis=1)
    return (ours - (theirs - 2.0)) / 4.0


__all__: List[str] = ["ACTION_FEATURES", "ActionFeaturizer", "hp_potential"]
