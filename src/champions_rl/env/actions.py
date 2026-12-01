"""Battle action space, legality masks and choice strings, all built from Showdown's request JSON.

Each active slot picks one of `N_SLOT_ACTIONS` = 27 actions:

    0..23  move j (0-3), target t (0-2), Mega flag g:  index = 6*j + 2*t + g
           t: 0 = foe slot a (Showdown target 1), 1 = foe slot b (2), 2 = our other slot.
           Moves that take no target choice (spread, self, field, locked, Struggle)
           use t = 0 only and are sent without a target.
    24, 25 switch to the Pokémon at request position 3 / 4 (the two bench slots)
    26     pass (fainted or Commanding slot, or a slot that doesn't have to switch)

A doubles choice is two slot actions. The second slot is chosen after the first, under
the rules in `joint_mask2`: the same bench Pokémon can't come in twice, only one
Pokémon can Mega Evolve, and in a forced switch with one replacement for two empty
slots exactly one slot passes.

Team preview is one categorical over `N_TEAMPREVIEW` = 90 picks: which 4 of the 6
(15 ways) times which 2 of those 4 lead (6 ways). The other two go to the bench in team
order.

Masks come from `battle.last_request`, not poke-env's `valid_orders` (which sometimes
offers illegal switches and is slow). Moves are always sent by slot index, never by id.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

N_MOVE_SLOTS = 4
N_TARGETS = 3
N_MOVE_ACTIONS = N_MOVE_SLOTS * N_TARGETS * 2  # 24
SWITCH_ACTIONS = (24, 25)
PASS = 26
N_SLOT_ACTIONS = 27

MEGA_ACTIONS = np.arange(1, N_MOVE_ACTIONS, 2)  # odd move actions carry the Mega flag

# Target types where Showdown requires a target in doubles (battle-actions.ts CHOOSABLE_TARGETS).
_CHOOSABLE = {"normal", "any", "adjacentAlly", "adjacentAllyOrSelf", "adjacentFoe"}


def move_action(move_slot: int, target: int, mega: bool) -> int:
    return 6 * move_slot + 2 * target + int(mega)


def decode_action(action: int) -> Tuple[str, int, int, bool]:
    """-> (kind, index, target, mega). kind is "move", "switch" or "pass"."""
    if action < N_MOVE_ACTIONS:
        return "move", action // 6, (action % 6) // 2, bool(action % 2)
    if action in SWITCH_ACTIONS:
        return "switch", action - SWITCH_ACTIONS[0], 0, False
    if action == PASS:
        return "pass", 0, 0, False
    raise ValueError(f"bad slot action {action}")


class Kind(IntEnum):
    TEAMPREVIEW = 0
    MOVE = 1
    SWITCH = 2  # forced switch after a faint, U-turn, Eject Button...


# --- team preview ---------------------------------------------------------------------

TEAMPREVIEW_ORDERS: Tuple[Tuple[int, int, int, int], ...] = tuple(
    (*lead, *sorted(set(four) - set(lead)))
    for four in itertools.combinations(range(6), 4)
    for lead in itertools.combinations(four, 2)
)
N_TEAMPREVIEW = len(TEAMPREVIEW_ORDERS)  # 90
_TEAMPREVIEW_INDEX = {order: i for i, order in enumerate(TEAMPREVIEW_ORDERS)}


def teampreview_choice(index: int) -> str:
    """90-way index -> "team 3412" (team positions are 1-based; the first two lead)."""
    return "team " + "".join(str(p + 1) for p in TEAMPREVIEW_ORDERS[index])


def teampreview_index(leads: Sequence[int], back: Sequence[int]) -> int:
    """0-based team positions of the two leads and two bench picks -> 90-way index."""
    return _TEAMPREVIEW_INDEX[(*sorted(leads), *sorted(back))]


# --- move / switch requests -----------------------------------------------------------


@dataclass
class ActionMask:
    """What one side may do for one request, plus what's needed to write the choice."""

    kind: Kind
    masks: np.ndarray  # bool [2, N_SLOT_ACTIONS], slot 2 before the joint rules
    pass_exclusive: bool = False  # forced switch where exactly one of two slots passes
    # Per slot, per move slot: Showdown target location for t = 0, 1, 2, or None when the
    # move is sent without a target.
    target_locs: List[List[Optional[Tuple[int, int, int]]]] = field(default_factory=list)
    mega_word: List[str] = field(default_factory=lambda: ["", ""])
    auto: bool = False  # nothing in our action space is legal: send "default"


def _fainted(mon: Dict[str, Any]) -> bool:
    return mon.get("condition", "").endswith(" fnt")


def build_mask(request: Dict[str, Any], opponent_alive: Sequence[bool] = (True, True)) -> ActionMask:
    """Legal slot actions for a move or forced-switch request.

    `opponent_alive[k]` says whether the foe in slot k can be targeted (from the
    player's view: `battle.opponent_active_pokemon[k] is not None`).
    """
    if request.get("teamPreview"):
        raise ValueError("team preview uses the 90-way TEAMPREVIEW_ORDERS space")
    side = request["side"]["pokemon"]
    masks = np.zeros((2, N_SLOT_ACTIONS), dtype=bool)
    bench = [i for i in (2, 3) if i < len(side)]

    force = request.get("forceSwitch")
    if force:
        flagged = [i for i in range(2) if i < len(force) and force[i]]
        can_in = sum(1 for i in bench if not _fainted(side[i]))
        forced_passes = len(flagged) - min(len(flagged), can_in)
        for i in range(2):
            if i not in flagged:
                masks[i, PASS] = True
                continue
            reviving = side[i].get("reviving", False)
            for k, pos in enumerate(bench):
                if _fainted(side[pos]) == reviving:
                    masks[i, SWITCH_ACTIONS[k]] = True
            if forced_passes > 0:
                masks[i, PASS] = True
        am = ActionMask(Kind.SWITCH, masks, pass_exclusive=len(flagged) == 2 and forced_passes == 1)
        am.auto = not masks.any(axis=1).all()
        return am

    active = request.get("active") or []
    am = ActionMask(Kind.MOVE, masks, target_locs=[[], []])
    for i in range(2):
        if i >= len(active) or i >= len(side) or _fainted(side[i]) or side[i].get("commanding"):
            masks[i, PASS] = True
            continue
        slot = active[i]
        other = 1 - i
        ally_alive = other < len(side) and not _fainted(side[other])
        ally_loc = -(other + 1)
        moves = slot.get("moves", [])
        mega_word = ("mega" if slot.get("canMegaEvo") else "megax" if slot.get("canMegaEvoX")
                     else "megay" if slot.get("canMegaEvoY") else "")
        am.mega_word[i] = mega_word
        locked = len(moves) == 1 and "target" not in moves[0]
        fallback = []  # targets that are valid by position even if nobody is there
        for j, move in enumerate(moves[:N_MOVE_SLOTS]):
            ttype = move.get("target", "")
            if locked or ttype not in _CHOOSABLE:
                am.target_locs[i].append(None)
                legal_targets = positional = [0]
            else:
                self_loc = -(i + 1)
                own_loc = ally_loc if ttype != "adjacentAllyOrSelf" or ally_alive else self_loc
                am.target_locs[i].append((1, 2, own_loc))
                positional = {"adjacentFoe": [0, 1], "adjacentAlly": [2],
                              "adjacentAllyOrSelf": [2]}.get(ttype, [0, 1, 2])
                legal_targets = [t for t in positional
                                 if (opponent_alive[t] if t < 2 else ally_alive or ttype == "adjacentAllyOrSelf")]
            if not locked and (move.get("disabled") or move.get("pp", 1) <= 0):
                continue
            fallback.append((j, positional))
            for t in legal_targets:
                masks[i, move_action(j, t, False)] = True
                if mega_word:
                    masks[i, move_action(j, t, True)] = True
        if not slot.get("trapped") and not locked:
            for k, pos in enumerate(bench):
                if not _fainted(side[pos]):
                    masks[i, SWITCH_ACTIONS[k]] = True
        if not masks[i].any():
            # Only moves aimed at an empty slot are left (Helping Hand with the ally
            # fainted). Showdown accepts them by position; the move just fails.
            for j, positional in fallback:
                for t in positional:
                    masks[i, move_action(j, t, False)] = True
    am.auto = not masks.any(axis=1).all()
    return am


def joint_mask2(mask2: np.ndarray, a1: np.ndarray, pass_exclusive: np.ndarray) -> np.ndarray:
    """Slot-2 mask given slot 1's action. Works on one decision or a batch.

    mask2: bool [..., N_SLOT_ACTIONS]; a1: int [...]; pass_exclusive: bool [...].
    """
    mask2 = np.array(mask2, dtype=bool, copy=True)
    a1 = np.asarray(a1)
    pass_exclusive = np.asarray(pass_exclusive, dtype=bool)
    batch = mask2.ndim > 1
    m = mask2 if batch else mask2[None]
    a = a1.reshape(-1)
    pe = np.broadcast_to(pass_exclusive, a.shape)
    rows = np.arange(len(a))
    is_switch = (a == SWITCH_ACTIONS[0]) | (a == SWITCH_ACTIONS[1])
    m[rows[is_switch], a[is_switch]] = False  # the same Pokémon can't switch in twice
    is_mega = (a < N_MOVE_ACTIONS) & (a % 2 == 1)
    m[np.ix_(rows[is_mega], MEGA_ACTIONS)] = False  # one Mega Evolution per side
    m[rows[(a == PASS) & pe], PASS] = False  # the other slot must take the replacement
    return m if batch else m[0]


def slot_choice(am: ActionMask, slot: int, action: int) -> str:
    kind, index, target, mega = decode_action(action)
    if kind == "pass":
        return "pass"
    if kind == "switch":
        return f"switch {index + 3}"
    locs = am.target_locs[slot][index]
    text = f"move {index + 1}"
    if locs is not None:
        text += f" {locs[target]}"
    if mega:
        text += f" {am.mega_word[slot]}"
    return text


def to_choice(am: ActionMask, a1: int, a2: int) -> str:
    """Two slot actions -> the Showdown choice string ("move 1 2 mega, switch 3")."""
    if am.auto:
        return "default"
    return f"{slot_choice(am, 0, int(a1))}, {slot_choice(am, 1, int(a2))}"


def sample_uniform(am: ActionMask, rng: random.Random) -> Tuple[int, int]:
    """A uniformly random legal action pair (slot 1 uniform, then slot 2 uniform given it)."""
    if am.auto:
        return PASS, PASS
    a1 = rng.choice(np.flatnonzero(am.masks[0]).tolist())
    m2 = joint_mask2(am.masks[1], a1, am.pass_exclusive)
    a2 = rng.choice(np.flatnonzero(m2).tolist())
    return a1, a2
