"""Fixed baseline players for evaluation, written as batched env policies.

Each baseline is a callable `List[Decision] -> List[Action]`, the same interface the
trained model will have, so `run_policies` and `champions_rl.eval` can pit any two
against each other. They read only what the deciding player can see: `decision.request`
(our own team, exact) and `decision.view` (public battle state). `other_view` is never
touched.

- `RandomPolicy`: uniform over legal actions (slot 1, then slot 2 given slot 1).
- `MaxDamagePolicy`: each slot independently uses the move and target with the highest
  expected damage on the foes (minus damage to our ally), Mega Evolving when it can.
  Forced switches bring in the bench Pokémon with the best matchup.
- `HeuristicPolicy`: scores whole (slot 1, slot 2) pairs: damage on each foe capped at
  its HP with a bonus for KOs, so the two slots focus fire without overkill; spread
  moves for hitting both foes; Fake Out on a Pokémon's first turn against the most
  dangerous foe; Protect when a slot is threatened (never twice in a row); Tailwind or
  Trick Room when the speed matchup calls for it; switching out when the bench
  Pokémon takes much less damage.

All three are deterministic given their seed (see `Baseline.rng`).
"""

from __future__ import annotations

import random
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from poke_env.battle import Field, Pokemon, SideCondition, Status

from champions_rl.baselines.damage import (
    Combatant,
    FieldState,
    damaging,
    estimated_stats,
    expected_damage,
    is_grounded,
    mega_forme,
    move_targets,
    moves,
    phantom_stab,
    species_abilities,
    species_entry,
    species_types,
)
from champions_rl.env.actions import (
    N_MOVE_ACTIONS,
    PASS,
    SWITCH_ACTIONS,
    ActionMask,
    Kind,
    decode_action,
    joint_mask2,
    sample_uniform,
)
from champions_rl.env.selfplay import Action, Decision
from champions_rl.sim.bridge import TrackedBattle, to_id

# Heuristic weights. Units: fractions of one Pokémon's max HP.
KO_BONUS = 0.5  # a KO is worth more than the HP it removes
ALLY_WEIGHT = 1.2  # damage to our own ally counts a bit more than damage to a foe
FOCUS_PRED = 0.5  # how strongly foes are expected to aim at the active they hurt most (0: 50/50)
MEGA_BONUS = 0.15
STATUS_MOVE_VALUE = 0.05
FAILED_MOVE_VALUE = -1.0
SPEED_PAIR_VALUE = 0.15  # Tailwind / Trick Room: per (our active, foe active) speed order flipped
SWITCH_COST = 0.1
TOP_K = 10  # candidates per slot kept for the joint search
THREAT_WEIGHT = 0.5  # damage on the foe that threatens us more is worth more (0: all foes equal)

PROTECT_MOVES = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap",
                 "burningbulwark", "obstruct", "maxguard"}
FIRST_TURN_MOVES = {"fakeout", "firstimpression"}
FLINCH_FIRST_TURN = {"fakeout"}

_SPREAD = {"allAdjacentFoes", "allAdjacent"}
_SINGLE = {"normal", "any", "adjacentFoe", "adjacentAlly", "adjacentAllyOrSelf"}


# --- what a decision looks like to the baselines --------------------------------------


@dataclass
class SlotEval:
    """Effect of one slot action: expected damage per target and flat value."""

    action: int
    dmg: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # foe a, foe b, our ally
    flat: float = 0.0
    flinch: Tuple[bool, bool] = (False, False)  # Fake Out on foe a / foe b
    first: bool = False  # moves before the foes (speed or priority)
    protect: bool = False
    switch_to: Optional[int] = None  # request position of the incoming Pokémon
    mega: bool = False
    speed_move: str = ""  # "tailwind" / "trickroom"


@dataclass
class Situation:
    decision: Decision
    side: str
    foe_side: str
    state: FieldState
    own: List[Optional[Combatant]]  # request positions 0..3 (0, 1 active)
    own_mons: List[Optional[Pokemon]]
    own_mega: List[Optional[Combatant]]
    foes: List[Optional[Combatant]]  # foe slot a / b, None if empty
    foe_mons: List[Optional[Pokemon]]
    threat: List[List[float]] = field(default_factory=list)  # [foe k][own position p]
    aim: List[List[float]] = field(default_factory=list)  # [foe k][active slot s]: P(foe k attacks s)
    foe_weight: List[float] = field(default_factory=list)  # value of 1 HP fraction of damage on foe k

    def alive_foes(self) -> List[int]:
        return [k for k in range(2) if self.foes[k] is not None]


def _condition(cond: str) -> Tuple[float, float]:
    """'123/180 par' -> (hp fraction, max hp)."""
    if not cond or cond.endswith(" fnt") or cond.startswith("0"):
        return 0.0, 1.0
    hp = cond.split(" ", 1)[0]
    cur, _, mx = hp.partition("/")
    if not mx:
        return float(cur) / 100, 100.0
    return int(cur) / max(int(mx), 1), float(mx)


def _status(cond: str) -> Optional[Status]:
    parts = cond.split(" ")
    if len(parts) > 1:
        try:
            return Status[parts[1].upper()]
        except KeyError:
            return None
    return None


def own_combatant(req_mon: Dict[str, Any], mon: Optional[Pokemon], forme: Optional[str],
                  mega: bool = False) -> Optional[Combatant]:
    cond = req_mon.get("condition", "")
    hp_frac, max_hp = _condition(cond)
    if hp_frac <= 0:
        return None
    species = forme or to_id(req_mon["details"].split(",", 1)[0])
    stats = {k: float(v) for k, v in req_mon.get("stats", {}).items()}
    stats["hp"] = max_hp
    ability = to_id(req_mon.get("ability") or req_mon.get("baseAbility") or "")
    item = req_mon.get("item", "")
    types = species_types(species)
    if mega:
        target = mega_forme(item)
        if target:
            old, new = species_entry(species).get("baseStats", {}), species_entry(target).get("baseStats", {})
            for s in ("atk", "def", "spa", "spd", "spe"):
                if s in old and s in new:
                    stats[s] += new[s] - old[s]
            species, types = target, species_types(target)
            ability = (species_abilities(target) or (ability,))[0]
    abilities = (ability,) if ability else ()
    return Combatant(
        species=species, types=types, stats=stats, hp_frac=hp_frac,
        boosts=dict(mon.boosts) if mon is not None else {}, abilities=abilities, item=item,
        status=_status(cond), weight=species_entry(species).get("weightkg", 50.0),
        grounded=is_grounded(types, abilities, item), exact=True,
    )


def foe_combatant(mon: Pokemon, forme: Optional[str]) -> Combatant:
    species = forme or mon.species
    entry = species_entry(species)
    if not entry:
        species = mon.species
    is_mega = "Mega" in (species_entry(species).get("forme") or "")
    if mon.ability and not is_mega:
        abilities: Tuple[str, ...] = (to_id(mon.ability),)
    else:
        abilities = species_abilities(species)
    item = mon.item if mon.item and mon.item != "unknown_item" else ""
    types = species_types(species) or tuple(t.name for t in mon.types if t is not None)
    return Combatant(
        species=species, types=types, stats=estimated_stats(species), hp_frac=mon.current_hp_fraction,
        boosts=dict(mon.boosts), abilities=abilities, item=item, status=mon.status,
        weight=species_entry(species).get("weightkg", 50.0), grounded=is_grounded(types, abilities, item),
    )


def _field_state(view: TrackedBattle, side: str, foe_side: str) -> FieldState:
    weather = next(iter(view.weather), None) if view.weather else None
    terrain = next((f for f in view.fields if f in (Field.ELECTRIC_TERRAIN, Field.GRASSY_TERRAIN,
                                                      Field.MISTY_TERRAIN, Field.PSYCHIC_TERRAIN)), None)
    return FieldState(weather=weather, terrain=terrain, trick_room=Field.TRICK_ROOM in view.fields,
                      sides={side: dict(view.side_conditions), foe_side: dict(view.opponent_side_conditions)})


def situation(decision: Decision) -> Situation:
    view = decision.view
    request = decision.request
    side = decision.side
    foe_side = "p2" if side == "p1" else "p1"
    state = _field_state(view, side, foe_side)
    req_side = request.get("side", {}).get("pokemon", [])[:4]
    active = request.get("active") or []
    own, own_mons, own_mega = [], [], []
    for p, req_mon in enumerate(req_side):
        ident = req_mon["ident"]
        mon = view.team.get(ident)
        forme = view.formes.get(ident) if p < 2 else None
        own.append(own_combatant(req_mon, mon, forme))
        own_mons.append(mon)
        can_mega = p < len(active) and any(active[p].get(k) for k in ("canMegaEvo", "canMegaEvoX", "canMegaEvoY"))
        own_mega.append(own_combatant(req_mon, mon, forme, mega=True) if can_mega else None)
    foes: List[Optional[Combatant]] = []
    foe_mons: List[Optional[Pokemon]] = []
    if view.opponent_role:
        idents = {id(m): ident for ident, m in view._opponent_team.items()}
        for mon in view.opponent_active_pokemon[:2]:
            if mon is None or mon.fainted:
                foes.append(None)
                foe_mons.append(None)
                continue
            ident = idents.get(id(mon), "")
            foes.append(foe_combatant(mon, view.formes.get(ident)))
            foe_mons.append(mon)
    while len(foes) < 2:
        foes.append(None)
        foe_mons.append(None)
    sit = Situation(decision, side, foe_side, state, own, own_mons, own_mega, foes, foe_mons)
    sit.threat = [[_threat(sit, k, c) for c in own] for k in range(2)]
    sit.aim = [_aim(sit, k) for k in range(2)]
    sit.foe_weight = [_foe_weight(sit, k) for k in range(2)]
    return sit


def _foe_weight(sit: Situation, k: int) -> float:
    """1 +- THREAT_WEIGHT/2: how much foe k threatens our actives, relative to their HP."""
    pressure = max((min(sit.threat[k][s] / max(sit.own[s].hp_frac, 0.05), 1.0)
                    for s in range(min(2, len(sit.own))) if sit.own[s] is not None), default=0.0)
    return 1 + THREAT_WEIGHT * (pressure - 0.5)


def _aim(sit: Situation, k: int) -> List[float]:
    """Predicted chance foe k aims at our slot a / b: mostly at the one it hurts most,
    measured against that Pokémon's remaining HP."""
    pressure = []
    for s in range(2):
        mine = sit.own[s] if s < len(sit.own) else None
        pressure.append(0.0 if mine is None else min(sit.threat[k][s] / max(mine.hp_frac, 0.05), 1.5))
    alive = [s for s in range(2) if s < len(sit.own) and sit.own[s] is not None]
    if len(alive) < 2:
        return [1.0 if s in alive else 0.0 for s in range(2)]
    total = pressure[0] + pressure[1]
    share = [0.5, 0.5] if total <= 0 else [pressure[0] / total, pressure[1] / total]
    return [(1 - FOCUS_PRED) * 0.5 + FOCUS_PRED * share[s] for s in range(2)]


def _threat(sit: Situation, k: int, target: Optional[Combatant]) -> float:
    """Expected damage foe k can do to `target` with one attack (fraction of max HP)."""
    foe, mon = sit.foes[k], sit.foe_mons[k]
    if foe is None or target is None:
        return 0.0
    best = phantom_stab(foe, target, sit.state)
    for move_id in mon.moves if mon is not None else ():
        if damaging(move_id):
            spread = move_targets(move_id) in _SPREAD
            best = max(best, expected_damage(move_id, foe, target, sit.state, sit.side, spread=spread))
    return best


def speed(c: Combatant, side_conditions: Dict[SideCondition, int]) -> float:
    s = c.stat("spe")
    if c.status == Status.PAR:
        s *= 0.5
    if SideCondition.TAILWIND in side_conditions:
        s *= 2
    if c.item == "choicescarf":
        s *= 1.5
    return s


def _outspeeds(sit: Situation, mine: Combatant, foe: Combatant, priority: int = 0) -> bool:
    if priority > 0:
        return True
    if priority < 0:
        return False
    a = speed(mine, sit.state.sides.get(sit.side, {}))
    b = speed(foe, sit.state.sides.get(sit.foe_side, {}))
    return a < b if sit.state.trick_room else a > b


# --- per-slot evaluation ----------------------------------------------------------------


def evaluate_slot(sit: Situation, slot: int, action: int, mask: ActionMask) -> SlotEval:
    kind, index, target, mega = decode_action(action)
    ev = SlotEval(action=action)
    if kind == "pass":
        return ev
    if kind == "switch":
        ev.switch_to = index + 2
        return ev
    me = sit.own_mega[slot] if mega and sit.own_mega[slot] is not None else sit.own[slot]
    ev.mega = mega
    active = sit.decision.request.get("active") or []
    req_moves = active[slot].get("moves", []) if slot < len(active) else []
    if me is None or index >= len(req_moves):
        return ev
    req_move = req_moves[index]
    move_id = req_move.get("id") or to_id(req_move.get("move", ""))
    move = moves().get(move_id) or {}
    priority = int(move.get("priority", 0))
    mon = sit.own_mons[slot]
    first_turn = bool(mon is not None and mon.first_turn)

    if move_id in PROTECT_MOVES:
        if mon is not None and mon.protect_counter > 0:
            ev.flat = FAILED_MOVE_VALUE * 0.5  # 1/3 chance to work
        else:
            ev.protect = True
        return ev
    if move_id in FIRST_TURN_MOVES and not first_turn:
        ev.flat = FAILED_MOVE_VALUE
        return ev
    if move_id in ("tailwind", "trickroom"):
        ev.speed_move = move_id
        return ev
    if not damaging(move_id):
        ev.flat = STATUS_MOVE_VALUE
        return ev

    ttype = move_targets(move_id, req_move.get("target"))
    locs = mask.target_locs[slot][index] if slot < len(mask.target_locs) and index < len(mask.target_locs[slot]) else None
    alive = sit.alive_foes()
    hits: List[Tuple[int, float]] = []  # (target index 0/1 foe, 2 ally; weight)
    ally = sit.own[1 - slot]
    if locs is not None and ttype in _SINGLE:
        if target < 2:
            hits = [(target, 1.0)]
        else:
            hits = [(2, 1.0)]
    elif ttype == "allAdjacentFoes":
        hits = [(k, 1.0) for k in alive]
    elif ttype == "allAdjacent":
        hits = [(k, 1.0) for k in alive] + ([(2, 1.0)] if ally is not None else [])
    elif alive:  # randomNormal, or a locked single-target move: a random foe
        hits = [(k, 1.0 / len(alive)) for k in alive]
    spread = ttype in _SPREAD and len(hits) > 1
    dmg = [0.0, 0.0, 0.0]
    for who, weight in hits:
        defender = sit.foes[who] if who < 2 else ally
        if defender is None:
            continue
        dside = sit.foe_side if who < 2 else sit.side
        dmg[who] += weight * expected_damage(move_id, me, defender, sit.state, dside, spread=spread)
    ev.dmg = (dmg[0], dmg[1], dmg[2])
    if move_id in FLINCH_FIRST_TURN and first_turn and target < 2 and sit.foes[target] is not None:
        foe = sit.foes[target]
        immune = "GHOST" in foe.types or foe.has_ability("innerfocus") >= 1
        if not immune:
            ev.flinch = (target == 0, target == 1)
    hit_foes = [who for who, _ in hits if who < 2 and sit.foes[who] is not None]
    ev.first = bool(hit_foes) and all(_outspeeds(sit, me, sit.foes[k], priority) for k in hit_foes)
    return ev


# --- baselines --------------------------------------------------------------------------


class Baseline:
    """Batched policy over env decisions; subclasses implement `act`.

    Randomness comes from `rng(decision)`, seeded by the policy seed, the battle, the
    side and the request id. A decision's outcome then doesn't depend on which other
    battles happened to be in the same batch, so evaluations replay exactly whatever
    the worker count or concurrency.
    """

    name = "baseline"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def rng(self, decision: Decision) -> random.Random:
        key = f"{self.seed}|{decision.view.battle_tag}|{decision.side}|{decision.request.get('rqid', decision.turn)}"
        return random.Random(zlib.crc32(key.encode()))

    def __call__(self, decisions: Sequence[Decision]) -> List[Action]:
        return [self.act(d) for d in decisions]

    def act(self, decision: Decision) -> Action:
        raise NotImplementedError


class RandomPolicy(Baseline):
    name = "random"

    def act(self, decision: Decision) -> Action:
        assert decision.mask is not None
        return sample_uniform(decision.mask, self.rng(decision))


def _legal(mask: np.ndarray) -> List[int]:
    return np.flatnonzero(mask).tolist()


def _switch_value(sit: Situation, position: int) -> float:
    """How well the Pokémon at request position `position` would do against the foes."""
    mon = sit.own[position] if position < len(sit.own) else None
    if mon is None:
        return -10.0
    req_moves = sit.decision.request["side"]["pokemon"][position].get("moves", [])
    offense = 0.0
    for k in sit.alive_foes():
        for move_id in req_moves:
            if damaging(move_id):
                offense = max(offense, min(expected_damage(move_id, mon, sit.foes[k], sit.state, sit.foe_side),
                                           sit.foes[k].hp_frac))
    incoming = sum(0.5 * sit.threat[k][position] for k in sit.alive_foes())
    return offense - min(incoming, mon.hp_frac) / max(mon.hp_frac, 0.05) * 0.5


class MaxDamagePolicy(Baseline):
    name = "maxdamage"

    def act(self, decision: Decision) -> Action:
        mask = decision.mask
        assert mask is not None
        if mask.auto:
            return PASS, PASS
        sit = situation(decision)
        a1 = self._pick(sit, 0, _legal(mask.masks[0]), mask)
        m2 = joint_mask2(mask.masks[1], a1, mask.pass_exclusive)
        a2 = self._pick(sit, 1, _legal(m2), mask)
        return a1, a2

    def _pick(self, sit: Situation, slot: int, legal: List[int], mask: ActionMask) -> int:
        if len(legal) == 1:
            return legal[0]
        if mask.kind == Kind.SWITCH:
            switches = [a for a in legal if a in SWITCH_ACTIONS]
            if not switches:
                return legal[0]
            return max(switches, key=lambda a: _switch_value(sit, a - SWITCH_ACTIONS[0] + 2))
        best, best_value = None, 0.0
        for a in legal:
            if a >= N_MOVE_ACTIONS:
                continue
            ev = evaluate_slot(sit, slot, a, mask)
            value = ev.dmg[0] + ev.dmg[1] - ev.dmg[2] + (1e-3 if ev.mega else 0.0)
            if value > best_value:
                best, best_value = a, value
        if best is not None:
            return best
        moves_only = [a for a in legal if a < N_MOVE_ACTIONS]
        return self.rng(sit.decision).choice(moves_only or legal)


class HeuristicPolicy(Baseline):
    name = "heuristic"

    def act(self, decision: Decision) -> Action:
        mask = decision.mask
        assert mask is not None
        if mask.auto:
            return PASS, PASS
        sit = situation(decision)
        evals = [{a: evaluate_slot(sit, s, a, mask) for a in _legal(mask.masks[s])} for s in range(2)]
        if mask.kind == Kind.MOVE:
            # Prune each slot to its best few on its own (partner passing), then search pairs.
            solo = [{a: self._value(sit, ev, None) for a, ev in evals[s].items()} for s in range(2)]
            cands = [sorted(solo[s], key=solo[s].get, reverse=True)[:TOP_K] for s in range(2)]
        else:
            cands = [list(evals[0]), list(evals[1])]
        best, best_value = None, -np.inf
        for a1 in cands[0]:
            m2 = joint_mask2(mask.masks[1], a1, mask.pass_exclusive)
            for a2 in cands[1]:
                if not m2[a2]:
                    continue
                value = self._value(sit, evals[0][a1], evals[1][a2])
                if value > best_value:
                    best, best_value = (a1, a2), value
        if best is None:  # pruning removed every legal partner: fall back to slot 2's full list
            a1 = cands[0][0]
            m2 = joint_mask2(mask.masks[1], a1, mask.pass_exclusive)
            a2 = max(_legal(m2), key=lambda a: self._value(sit, evals[0][a1], evals[1][a]))
            best = (a1, a2)
        return best

    def _value(self, sit: Situation, e1: SlotEval, e2: Optional[SlotEval]) -> float:
        """Value of one turn where slot 1 does e1 and slot 2 does e2 (None: slot 2 passes)."""
        evs = [e1, e2 if e2 is not None else SlotEval(action=PASS)]
        value = sum(e.flat + (MEGA_BONUS if e.mega else 0.0) for e in evs)
        removed = [False, False]  # foe can't hurt us this turn (flinched, or KO'd before it moves)
        for k in sit.alive_foes():
            foe = sit.foes[k]
            d = evs[0].dmg[k] + evs[1].dmg[k]
            hp = max(foe.hp_frac, 0.01)
            w = sit.foe_weight[k]
            value += w * min(d, hp)
            if d >= hp:
                value += w * KO_BONUS
                if any(e.first and e.dmg[k] > 0 for e in evs):
                    removed[k] = True
            if evs[0].flinch[k] or evs[1].flinch[k]:
                removed[k] = True
        # Damage to our own side: friendly fire from spread moves, then the foes' attacks.
        for s in range(2):
            mine = sit.own[s] if s < len(sit.own) else None
            friendly = evs[1 - s].dmg[2]
            if mine is not None and friendly > 0:
                value -= ALLY_WEIGHT * min(friendly, mine.hp_frac) + (KO_BONUS if friendly >= mine.hp_frac else 0.0)
            e = evs[s]
            position = e.switch_to if e.switch_to is not None else s
            if e.switch_to is not None:
                value -= SWITCH_COST if sit.decision.kind == Kind.MOVE else 0.0
                if sit.decision.kind == Kind.SWITCH:
                    value += 0.5 * _switch_value(sit, position)
            target = sit.own[position] if position < len(sit.own) else None
            if target is None or e.protect:
                continue
            # Foes aim at the slot; whoever is in it when they move takes the hit.
            attackers = [k for k in sit.alive_foes() if not removed[k]]
            incoming = sum(sit.aim[k][s] * sit.threat[k][position] for k in attackers)
            value -= min(incoming, target.hp_frac)
            p_ko = max((sit.aim[k][s] for k in attackers if sit.threat[k][position] >= target.hp_frac), default=0.0)
            value -= KO_BONUS * p_ko
        # Speed control.
        for e in evs:
            if e.speed_move:
                value += self._speed_move_value(sit, e.speed_move)
        if evs[0].speed_move and evs[0].speed_move == evs[1].speed_move:
            value -= 1.0  # the second one is wasted (or undoes Trick Room)
        return value

    def _speed_move_value(self, sit: Situation, move: str) -> float:
        own_side = sit.state.sides.get(sit.side, {})
        if move == "tailwind" and (SideCondition.TAILWIND in own_side or sit.state.trick_room):
            return FAILED_MOVE_VALUE * 0.5
        flipped = 0
        for s in range(2):
            mine = sit.own[s] if s < len(sit.own) else None
            if mine is None:
                continue
            for foe in sit.foes:
                if foe is None:
                    continue
                a = speed(mine, own_side)
                b = speed(foe, sit.state.sides.get(sit.foe_side, {}))
                if move == "tailwind":
                    flipped += a <= b < 2 * a
                else:  # Trick Room: good if the foes are faster now, bad if we are
                    faster_now = (a < b) if sit.state.trick_room else (a > b)
                    flipped += -1 if faster_now else 1
        return SPEED_PAIR_VALUE * flipped


BASELINES = {cls.name: cls for cls in (RandomPolicy, MaxDamagePolicy, HeuristicPolicy)}


def make_baseline(name: str, seed: int = 0) -> Baseline:
    try:
        return BASELINES[name](seed=seed)
    except KeyError:
        raise ValueError(f"unknown baseline {name!r}; choose from {sorted(BASELINES)}") from None
