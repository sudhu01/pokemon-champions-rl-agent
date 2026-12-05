"""Evidence about opponent sets that the protocol gives away: speed order and items.

Speed. Within a turn, two Pokémon using moves of the same priority act in Speed order
(reversed under Trick Room). When one of ours and one of theirs both move, the order
bounds the foe's speed: its Speed stat times its item multiplier (Choice Scarf) is at
least, or at most, our effective Speed divided by the foe's known multipliers (stat
stages, paralysis, Tailwind). `TrackedBattle.speed_bounds[(ident, forme)]` keeps
(low, high) per opponent Pokémon and forme; the belief keeps only sets whose spreads fit
(with Choice Scarf x1.5 and Iron Ball x0.5 per set; Lagging Tail, Full Incense and
Quick Claw sets fit any bound).

Only clean comparisons count. A pair is skipped when either move is a status move
(Prankster), heals (Triage), is Grassy Glide, or reorders the turn (After You, Quash,
Instruct, Round, Pledges); when either side may have a speed-changing ability in play
(Chlorophyll in sun, Swift Swim in rain, Unburden after losing its item, Quick Feet,
Protosynthesis, Quark Drive, Quick Draw, Stall, Slow Start...) or our item changes
speed or order (Iron Ball, Lagging Tail, Quick Claw...); and for the rest of a turn once
anything that changes speed or order happened in it (stat changes, Tailwind, Trick Room,
weather, status, items, abilities, Mega Evolution, Quick Claw, Speed Swap, Skill Swap,
Transform). A Pokémon whose Speed or ability was swapped or copied stays out until it
switches out. Speed ties are allowed for
(bounds are inclusive), and a contradiction drops that Pokémon's bounds.

Illusion. A Pokémon disguised by Illusion shows up under another's name, so anything
learned would be pinned on the wrong Pokémon. Speed and item evidence is not collected
for a side whose team may hold an Illusion user (opponent: any team-preview species
that can have it; ours: a Pokémon that has it).

Items. `TrackedBattle.original_items[ident]` is the first item seen on a Pokémon (from
`-item` or `-enditem`), so a consumed berry or a knocked-off item still counts as
evidence. Items that changed hands (Trick, Switcheroo, Thief, Pickpocket...) make it
unknown (None).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from poke_env.battle import Field, SideCondition, Status, Weather

from champions_rl.config import DEX_DIR
from champions_rl.setlib import ORDER_ITEMS, SPEED_ITEMS

DIRTY_TAGS = {
    "-boost", "-unboost", "-setboost", "-clearboost", "-clearallboost", "-clearnegativeboost",
    "-clearpositiveboost", "-copyboost", "-swapboost", "-invertboost", "-sidestart", "-sideend",
    "-fieldstart", "-fieldend", "-weather", "-status", "-curestatus", "-cureteam", "-enditem", "-item",
    "-transform", "-formechange", "-ability", "-endability", "-swapsideconditions", "detailschange", "-mega",
}
ORDER_ACTIVATES = ("Quick Claw", "Quick Draw", "Custap")
SWAP_ACTIVATES = ("move: Speed Swap", "move: Skill Swap", "move: Role Play", "move: Entrainment", "move: Doodle",
                  "move: Transform", "ability: Imposter", "ability: Trace", "ability: Receiver",
                  "ability: Power of Alchemy")
ORDER_MOVES = {"afteryou", "quash", "instruct", "round", "firepledge", "grasspledge", "waterpledge"}
ALWAYS_SKIP = {"quickdraw", "stall", "myceliummight", "slowstart", "protosynthesis", "quarkdrive"}
OWN_SKIP = ALWAYS_SKIP | {"chlorophyll", "swiftswim", "sandrush", "slushrush", "surgesurfer", "unburden",
                          "quickfeet", "galewings"}
OWN_SKIP_ITEMS = {"ironball", "laggingtail", "fullincense", "quickclaw", "custapberry", "boosterenergy"}
WEATHER_ABILITIES = {
    "chlorophyll": {Weather.SUNNYDAY, Weather.DESOLATELAND},
    "swiftswim": {Weather.RAINDANCE, Weather.PRIMORDIALSEA},
    "sandrush": {Weather.SANDSTORM},
    "slushrush": {Weather.SNOWSCAPE, Weather.HAIL},
}
SWAP_SOURCES = ("move: Trick", "move: Switcheroo", "move: Thief", "move: Covet", "move: Bestow",
                "ability: Pickpocket", "ability: Magician", "ability: Pickup", "move: Fling")
TOL = 0.02


@lru_cache(maxsize=1)
def _dex() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    moves = json.loads((DEX_DIR / "moves.json").read_text(encoding="utf-8"))
    pokedex = json.loads((DEX_DIR / "pokedex.json").read_text(encoding="utf-8"))
    return moves, pokedex


def to_id(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def _stage(b: int) -> float:
    return (2 + b) / 2 if b >= 0 else 2 / (2 - b)


def _ident(position: str) -> str:
    return position[:2] + position[3:]  # "p2a: Incineroar" -> "p2: Incineroar"


def init_tracking(battle: Any) -> None:
    battle.speed_bounds = {}
    battle.original_items = {}
    battle._spd_moves = []
    battle._spd_dirty = False
    battle._spd_tainted = set()


def track(battle: Any, tag: str, msg: List[str]) -> None:
    """Update speed bounds and original items from one protocol line (before poke-env parses it)."""
    if tag == "turn":
        battle._spd_moves = []
        battle._spd_dirty = False
        return
    if tag in ("-item", "-enditem") and len(msg) > 3:
        _track_item(battle, tag, msg)
    if tag == "move" and len(msg) > 3:
        _track_move(battle, msg)
    elif tag in DIRTY_TAGS:
        if tag == "-weather" and "[upkeep]" in msg:
            return
        battle._spd_dirty = True
        if tag == "-transform" and len(msg) > 2:
            battle._spd_tainted.add(_ident(msg[2]))
    elif tag == "-activate":
        if any(src in p for p in msg for src in ORDER_ACTIVATES):
            battle._spd_dirty = True
        if any(src in p for p in msg for src in SWAP_ACTIVATES):
            # Speed or abilities swapped: both Pokémon's Speed is unknown until they switch out.
            battle._spd_dirty = True
            if len(msg) > 2:
                battle._spd_tainted.add(_ident(msg[2]))
            for p in msg:
                if p.startswith("[of] "):
                    battle._spd_tainted.add(_ident(p[5:]))
    elif tag in ("switch", "drag") and len(msg) > 2:
        battle._spd_tainted.discard(_ident(msg[2]))  # switching out reset its stats


def _illusion(battle: Any, side: str) -> bool:
    """Could a Pokémon on `side` be disguised by Illusion?"""
    key = "_spd_illusion_" + side
    cached = battle.__dict__.get(key)
    if cached is not None:
        return cached
    if side == battle.player_role:
        team = list(battle.team.values())
        if not team:
            return False
        out = any(to_id(m.ability or "") == "illusion" for m in team)
    else:
        preview = battle.teampreview_opponent_team
        if not preview:
            return True  # not known yet: assume the worst
        _, pokedex = _dex()
        out = any("illusion" in {to_id(a) for a in (pokedex.get(to_id(m.species), {}).get("abilities") or {}).values()}
                  for m in preview)
    battle.__dict__[key] = out
    return out


def _track_item(battle: Any, tag: str, msg: List[str]) -> None:
    ident = _ident(msg[2])
    if battle.player_role and _illusion(battle, ident[:2]):
        return
    tags = msg[4:]
    if any(src in p for p in tags for src in SWAP_SOURCES):
        battle.original_items[ident] = None  # changed hands: unknown from now on
        for p in tags:
            if p.startswith("[of] "):
                battle.original_items[_ident(p[5:])] = None
        return
    if ident not in battle.original_items:
        battle.original_items[ident] = to_id(msg[3])


def _track_move(battle: Any, msg: List[str]) -> None:
    if any(p.startswith("[from]") for p in msg[4:]):
        return  # called by another move or an ability (or pulled forward by Round)
    move = to_id(msg[3])
    if battle._spd_dirty:
        return
    moves, _ = _dex()
    data = moves.get(move, {})
    side, ident = msg[2][:2], _ident(msg[2])
    valid = (data.get("category", "Status") != "Status" and not data.get("flags", {}).get("heal")
             and move != "grassyglide" and move not in ORDER_MOVES)
    entry = None
    if valid and battle.player_role and not _illusion(battle, side) and ident not in battle._spd_tainted:
        prio = data.get("priority", 0)
        if side == battle.player_role:
            eff = _own_speed(battle, ident)
            if eff:
                entry = (True, ident, prio, eff, None)
        else:
            foe = _foe_mult(battle, ident, data)
            if foe:
                entry = (False, ident, prio, foe[0], foe[1])
    if entry is not None:
        for e in battle._spd_moves:
            if e[0] == entry[0] or e[2] != entry[2]:
                continue
            own_e, foe_e = (entry, e) if entry[0] else (e, entry)
            foe_first = foe_e is e
            threshold = own_e[3] / foe_e[3]
            faster = foe_first != (Field.TRICK_ROOM in battle.fields)
            key = (foe_e[1], foe_e[4])
            if key not in battle.speed_bounds and key in getattr(battle, "_spd_bad", ()):
                continue
            lo, hi = battle.speed_bounds.get(key, (0.0, math.inf))
            if faster:
                lo = max(lo, threshold)
            else:
                hi = min(hi, threshold)
            if lo > hi * (1 + TOL) + 1:
                battle.speed_bounds.pop(key, None)
                if not hasattr(battle, "_spd_bad"):
                    battle._spd_bad = set()
                battle._spd_bad.add(key)
            else:
                battle.speed_bounds[key] = (lo, hi)
        battle._spd_moves.append(entry)
    if move in ORDER_MOVES:
        battle._spd_dirty = True


def _own_speed(battle: Any, ident: str) -> Optional[float]:
    mon = battle.team.get(ident)
    if mon is None or not mon.stats or not mon.stats.get("spe"):
        return None
    if to_id(mon.ability or "") in OWN_SKIP or to_id(mon.item or "") in OWN_SKIP_ITEMS:
        return None
    s = mon.stats["spe"] * _stage(mon.boosts.get("spe", 0))
    if mon.status == Status.PAR:
        s *= 0.5
    if SideCondition.TAILWIND in battle.side_conditions:
        s *= 2
    if to_id(mon.item or "") == "choicescarf":
        s *= 1.5
    return s


def _foe_mult(battle: Any, ident: str, move: Dict[str, Any]) -> Optional[Tuple[float, str]]:
    mon = battle.opponent_team.get(ident)
    if mon is None:
        return None
    _, pokedex = _dex()
    forme = battle.formes.get(ident) or to_id(mon.species)
    if mon.ability:
        abilities = {to_id(mon.ability)}
    else:
        abilities = {to_id(a) for a in (pokedex.get(forme, {}).get("abilities") or {}).values()}
    if abilities & ALWAYS_SKIP:
        return None
    if "galewings" in abilities and move.get("type") == "Flying":
        return None
    weather = set(battle.weather or ())
    for ability, kinds in WEATHER_ABILITIES.items():
        if ability in abilities and weather & kinds:
            return None
    if "surgesurfer" in abilities and Field.ELECTRIC_TERRAIN in battle.fields:
        return None
    if "unburden" in abilities and not mon.item:
        return None
    if "quickfeet" in abilities and mon.status is not None:
        return None
    if to_id(mon.item or "") in ORDER_ITEMS:
        return None
    m = _stage(mon.boosts.get("spe", 0))
    if mon.status == Status.PAR:
        m *= 0.5
    if SideCondition.TAILWIND in battle.opponent_side_conditions:
        m *= 2
    return m, forme


def speed_with_item(mon: Any) -> Optional[float]:
    """A Pokémon's Speed stat times its item's multiplier, the quantity speed bounds hold
    (None when its item changes turn order instead). For checks against the own view."""
    item = to_id(mon.item or "")
    if item in ORDER_ITEMS:
        return None
    return mon.stats["spe"] * SPEED_ITEMS.get(item, 1.0)


def known_item(battle: Any, ident: str, mon: Any) -> Optional[str]:
    """The opponent's item as far as the protocol showed it (its original one if it was
    consumed or knocked off), or None if unknown."""
    items = getattr(battle, "original_items", {})
    if ident in items:
        return items[ident]  # None if it changed hands
    item = mon.item
    if item and item not in ("unknown_item",):
        return to_id(item)
    return None
