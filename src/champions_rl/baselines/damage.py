"""A small expected-damage estimator for the baseline players.

It follows Showdown's level-50 damage formula with the modifiers that matter most in
doubles: STAB, type effectiveness, spread reduction, weather, terrain, screens, burn,
stat stages, common items and abilities, multi-hit moves and accuracy. It is not an
exact calculator. It only has to rank moves sensibly, and it has to be fast and never
raise.

Everything is built from what the deciding player can see: its own request (exact stats,
items, abilities) and the public state of the opponent. Opponent stats are estimated
from base stats with an average Stat Point spread (Champions: stat = base + 20 + SP at
level 50 with a neutral nature, HP = base + 75 + SP).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from poke_env.battle import Field, SideCondition, Status, Weather

from champions_rl.config import DEX_DIR
from champions_rl.dex import install_champions_dex

LEVEL = 50
SP_GUESS = 11  # 66 Stat Points spread evenly over 6 stats
STATS = ("atk", "def", "spa", "spd", "spe")
SPREAD_MOD = 0.75
RANDOM_AVG = 0.925  # mean of the 85-100% damage roll

_STAGE = {i: (2 + i) / 2 if i >= 0 else 2 / (2 - i) for i in range(-6, 7)}

TYPE_ITEMS = {
    "blackbelt": "FIGHTING", "blackglasses": "DARK", "charcoal": "FIRE", "dragonfang": "DRAGON",
    "fairyfeather": "FAIRY", "hardstone": "ROCK", "magnet": "ELECTRIC", "metalcoat": "STEEL",
    "miracleseed": "GRASS", "mysticwater": "WATER", "nevermeltice": "ICE", "poisonbarb": "POISON",
    "sharpbeak": "FLYING", "silkscarf": "NORMAL", "silverpowder": "BUG", "softsand": "GROUND",
    "spelltag": "GHOST", "twistedspoon": "PSYCHIC",
}
RESIST_BERRIES = {
    "babiriberry": "STEEL", "chartiberry": "ROCK", "chilanberry": "NORMAL", "chopleberry": "FIGHTING",
    "cobaberry": "FLYING", "colburberry": "DARK", "habanberry": "DRAGON", "kasibberry": "GHOST",
    "kebiaberry": "POISON", "occaberry": "FIRE", "passhoberry": "WATER", "payapaberry": "PSYCHIC",
    "rindoberry": "GRASS", "roseliberry": "FAIRY", "shucaberry": "GROUND", "tangaberry": "BUG",
    "wacanberry": "ELECTRIC", "yacheberry": "ICE",
}
# Defender abilities that make it immune to a move type.
TYPE_IMMUNITIES = {
    "levitate": "GROUND", "eartheater": "GROUND", "flashfire": "FIRE", "wellbakedbody": "FIRE",
    "waterabsorb": "WATER", "stormdrain": "WATER", "dryskin": "WATER", "voltabsorb": "ELECTRIC",
    "lightningrod": "ELECTRIC", "motordrive": "ELECTRIC", "sapsipper": "GRASS",
}
_ATE = {"pixilate": "FAIRY", "aerilate": "FLYING", "refrigerate": "ICE", "galvanize": "ELECTRIC"}
_TYPE_BOOST_ABILITIES = {"transistor": ("ELECTRIC", 1.3), "dragonsmaw": ("DRAGON", 1.5),
                         "steelworker": ("STEEL", 1.5), "rockypayload": ("ROCK", 1.5),
                         "waterbubble": ("WATER", 2.0)}
_FLAG_BOOSTS = {"ironfist": ("punch", 1.2), "strongjaw": ("bite", 1.5), "megalauncher": ("pulse", 1.5),
                "sharpness": ("slicing", 1.5), "toughclaws": ("contact", 1.3), "punkrock": ("sound", 1.3)}
_FLAG_IMMUNITIES = {"bulletproof": "bullet", "soundproof": "sound", "windrider": "wind"}
_TERRAIN_TYPES = {Field.ELECTRIC_TERRAIN: "ELECTRIC", Field.GRASSY_TERRAIN: "GRASS",
                  Field.PSYCHIC_TERRAIN: "PSYCHIC"}
# Damage that depends on what happens during the turn (being hit first, the item flung):
# nothing to estimate beforehand, so these score 0.
_REACTIVE = {"counter", "mirrorcoat", "metalburst", "comeuppance", "bide", "fling"}
_SUN = {Weather.SUNNYDAY, Weather.DESOLATELAND}
_RAIN = {Weather.RAINDANCE, Weather.PRIMORDIALSEA}


@dataclass
class Combatant:
    """One Pokémon as the damage estimate sees it."""

    species: str
    types: Tuple[str, ...]
    stats: Dict[str, float]  # hp, atk, def, spa, spd, spe (exact for our own, estimated for foes)
    hp_frac: float = 1.0
    boosts: Dict[str, int] = field(default_factory=dict)
    abilities: Tuple[str, ...] = ()  # the known ability, or every ability the species may have
    item: str = ""
    status: Optional[Status] = None
    weight: float = 50.0
    grounded: bool = True
    exact: bool = False  # stats/item/ability are known, not guessed

    def stat(self, name: str) -> float:
        stage = self.boosts.get(name, 0)
        return self.stats[name] * _STAGE[max(-6, min(6, stage))]

    def has_ability(self, ability: str) -> float:
        """Probability the Pokémon has `ability` (uniform over the possible ones)."""
        # Hot path (dozens of calls per damage estimate): keep the shares per abilities tuple.
        cached = self.__dict__.get("_ability_shares")
        if cached is None or cached[0] is not self.abilities:
            n = len(self.abilities)
            shares: Dict[str, float] = {}
            for a in self.abilities:
                shares[a] = shares.get(a, 0.0) + 1.0 / n
            cached = self.__dict__["_ability_shares"] = (self.abilities, shares)
        return cached[1].get(ability, 0.0)


@dataclass
class FieldState:
    weather: Optional[Weather] = None
    terrain: Optional[Field] = None
    trick_room: bool = False
    # Side conditions of the attacker's side and the defender's side, by side key.
    sides: Dict[str, Dict[SideCondition, int]] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _data() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, float]], Dict[str, Any]]:
    gen = install_champions_dex()
    with (DEX_DIR / "items.json").open(encoding="utf-8") as f:
        items = json.load(f)
    return gen.pokedex, gen.moves, gen.type_chart, items


def pokedex() -> Dict[str, Any]:
    return _data()[0]


def moves() -> Dict[str, Any]:
    return _data()[1]


def type_multiplier(move_type: str, types: Iterable[str]) -> float:
    chart = _data()[2]
    mult = 1.0
    for t in types:
        mult *= chart.get(t, {}).get(move_type, 1.0)
    return mult


def species_entry(species: str) -> Dict[str, Any]:
    return pokedex().get(species) or {}


def mega_forme(item: str) -> Optional[str]:
    """Species id the holder of Mega Stone `item` turns into, or None."""
    stone = _data()[3].get(item, {}).get("megaStone")
    if isinstance(stone, dict) and stone:
        return _to_id(next(iter(stone.values())))
    if isinstance(stone, str):
        return _to_id(stone)
    return None


def _to_id(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def estimated_stats(species: str, sp: int = SP_GUESS) -> Dict[str, float]:
    base = species_entry(species).get("baseStats") or {s: 80 for s in ("hp", *STATS)}
    stats = {s: float(base[s] + 20 + sp) for s in STATS}
    stats["hp"] = float(base["hp"] + 75 + sp)
    return stats


def species_types(species: str) -> Tuple[str, ...]:
    return tuple(t.upper() for t in species_entry(species).get("types", ()))


def species_abilities(species: str) -> Tuple[str, ...]:
    return tuple(_to_id(a) for a in species_entry(species).get("abilities", {}).values())


def is_grounded(types: Sequence[str], abilities: Sequence[str], item: str) -> bool:
    if "FLYING" in types or item == "airballoon":
        return False
    return not (abilities and all(a == "levitate" for a in abilities))


def multihit_count(move: Dict[str, Any], attacker: Combatant) -> float:
    hits = move.get("multihit")
    if hits is None:
        return 1.0
    if isinstance(hits, list):
        if attacker.has_ability("skilllink") >= 1:
            return float(hits[1])
        return 3.1 if hits == [2, 5] else (hits[0] + hits[1]) / 2
    return float(hits)


def _variable_power(move_id: str, attacker: Combatant, defender: Combatant) -> float:
    """Base power of moves whose power is computed in a callback (exported as 0)."""
    if move_id in ("lowkick", "grassknot"):
        w = defender.weight
        return 20 if w < 10 else 40 if w < 25 else 60 if w < 50 else 80 if w < 100 else 100 if w < 200 else 120
    if move_id in ("heavyslam", "heatcrash"):
        ratio = attacker.weight / max(defender.weight, 0.1)
        return 40 if ratio < 2 else 60 if ratio < 3 else 80 if ratio < 4 else 100 if ratio < 5 else 120
    if move_id in ("eruption", "waterspout", "dragonenergy"):
        return max(1.0, 150 * attacker.hp_frac)
    if move_id == "hardpress":
        return max(1.0, 100 * defender.hp_frac)
    if move_id in ("crushgrip", "wringout"):
        return max(1.0, 120 * defender.hp_frac)
    if move_id in ("reversal", "flail"):
        f = attacker.hp_frac
        return 200 if f < 0.0417 else 150 if f < 0.1042 else 100 if f < 0.2083 else 80 if f < 0.3542 else 40 if f < 0.6875 else 20
    if move_id in ("gyroball",):
        return min(150.0, 25 * defender.stat("spe") / max(attacker.stat("spe"), 1) + 1)
    if move_id in ("electroball",):
        r = attacker.stat("spe") / max(defender.stat("spe"), 1)
        return 150 if r >= 4 else 120 if r >= 3 else 80 if r >= 2 else 60 if r >= 1 else 40
    return 60.0


def expected_damage(
    move_id: str,
    attacker: Combatant,
    defender: Combatant,
    state: FieldState,
    defender_side: str,
    spread: bool = False,
) -> float:
    """Expected damage of one use of `move_id`, as a fraction of the defender's max HP.

    Not capped at the defender's remaining HP; accuracy is folded in. `defender_side`
    ("p1"/"p2") picks the screens that apply from `state.sides`.
    """
    move = moves().get(move_id)
    if not move or move.get("category") == "Status" or move_id in _REACTIVE:
        return 0.0
    mtype = str(move.get("type", "???")).upper()
    flags = move.get("flags") or {}
    category = move["category"]

    # --- immunities ---------------------------------------------------------------
    p_hit = 1.0
    for ability, immune_type in TYPE_IMMUNITIES.items():
        if immune_type == mtype:
            p_hit -= defender.has_ability(ability)
    for ability, flag in _FLAG_IMMUNITIES.items():
        if flags.get(flag):
            p_hit -= defender.has_ability(ability)
    if mtype == "GROUND" and not defender.grounded and defender.item != "ironball":
        return 0.0
    if p_hit <= 0:
        return 0.0

    # --- fixed damage -------------------------------------------------------------
    hp = max(defender.stats["hp"], 1.0)
    acc = move.get("accuracy", 100)
    acc = 1.0 if acc is True else acc / 100
    if move.get("damage") == "level":
        if type_multiplier(mtype, defender.types) == 0:
            return 0.0
        return p_hit * acc * LEVEL / hp
    if move_id in ("superfang", "ruination", "naturesmadness"):
        return p_hit * acc * defender.hp_frac / 2
    if move_id == "endeavor":
        return p_hit * acc * max(0.0, defender.hp_frac - attacker.hp_frac * attacker.stats["hp"] / hp)
    if move_id == "finalgambit":
        return p_hit * acc * attacker.hp_frac * attacker.stats["hp"] / hp

    # --- base power ---------------------------------------------------------------
    power = float(move.get("basePower") or 0) or _variable_power(move_id, attacker, defender)
    type_mods = 1.0
    ate = next((t for a, t in _ATE.items() if attacker.has_ability(a) >= 1), None)
    if ate and mtype == "NORMAL":
        mtype, type_mods = ate, 1.2
    if attacker.has_ability("technician") >= 1 and power <= 60:
        power *= 1.5
    for ability, (flag, mult) in _FLAG_BOOSTS.items():
        if flags.get(flag) and attacker.has_ability(ability) >= 1:
            power *= mult
    for ability, (btype, mult) in _TYPE_BOOST_ABILITIES.items():
        if btype == mtype and attacker.has_ability(ability) >= 1:
            power *= mult
    if attacker.has_ability("sheerforce") >= 1 and move.get("secondary"):
        power *= 1.3
    if attacker.has_ability("reckless") >= 1 and (move.get("recoil") or move.get("hasCrashDamage")):
        power *= 1.2
    if move_id == "payback":
        power *= 1.5  # doubled when the target moves first: about half the time
    if TYPE_ITEMS.get(attacker.item) == mtype:
        power *= 1.2
    elif attacker.item == "muscleband" and category == "Physical":
        power *= 1.1
    elif attacker.item == "wiseglasses" and category == "Special":
        power *= 1.1
    if move_id == "facade" and attacker.status in (Status.BRN, Status.PSN, Status.TOX, Status.PAR):
        power *= 2
    if move_id in ("knockoff",) and defender.item not in ("", None):
        power *= 1.5
    if state.terrain in _TERRAIN_TYPES and _TERRAIN_TYPES[state.terrain] == mtype and attacker.grounded:
        power *= 1.3
    if state.terrain == Field.MISTY_TERRAIN and mtype == "DRAGON" and defender.grounded:
        power *= 0.5
    if state.terrain == Field.GRASSY_TERRAIN and move_id in ("earthquake", "bulldoze") and defender.grounded:
        power *= 0.5
    if move_id == "expandingforce" and state.terrain == Field.PSYCHIC_TERRAIN and attacker.grounded:
        power *= 1.5

    # --- attack and defense -------------------------------------------------------
    physical = category == "Physical"
    atk_stat = move.get("overrideOffensiveStat") or ("atk" if physical else "spa")
    def_stat = move.get("overrideDefensiveStat") or ("def" if physical else "spd")
    attack = (defender if move_id == "foulplay" else attacker).stat(atk_stat)
    if physical and (attacker.has_ability("hugepower") >= 1 or attacker.has_ability("purepower") >= 1):
        attack *= 2
    if attacker.has_ability("hustle") >= 1 and physical:
        attack *= 1.5
        acc *= 0.8
    if attacker.has_ability("guts") >= 1 and attacker.status is not None and physical:
        attack *= 1.5
    if attacker.has_ability("solarpower") >= 1 and not physical and state.weather in _SUN:
        attack *= 1.5
    if attacker.item == "lightball" and attacker.species.startswith("pikachu"):
        attack *= 2
    defense = defender.stat(def_stat)
    if state.weather == Weather.SNOWSCAPE and physical and "ICE" in defender.types:
        defense *= 1.5
    if state.weather == Weather.SANDSTORM and not physical and "ROCK" in defender.types:
        defense *= 1.5
    if defender.has_ability("furcoat") >= 1 and physical:
        defense *= 2

    base = (2 * LEVEL / 5 + 2) * power * attack / max(defense, 1.0) / 50 + 2

    # --- modifiers ----------------------------------------------------------------
    mod = type_mods * RANDOM_AVG
    if spread:
        mod *= SPREAD_MOD
    if state.weather in _SUN:
        mod *= 1.5 if mtype == "FIRE" else 0.5 if mtype == "WATER" else 1.0
    elif state.weather in _RAIN:
        mod *= 1.5 if mtype == "WATER" else 0.5 if mtype == "FIRE" else 1.0
    if mtype in attacker.types:
        mod *= 2.0 if attacker.has_ability("adaptability") >= 1 else 1.5
    eff = type_multiplier(mtype, defender.types)
    if eff == 0:
        return 0.0
    mod *= eff
    if eff < 1 and attacker.has_ability("tintedlens") >= 1:
        mod *= 2
    if eff > 1:
        if attacker.item == "expertbelt":
            mod *= 1.2
        mod *= 1 - 0.25 * (defender.has_ability("filter") + defender.has_ability("solidrock")
                           + defender.has_ability("prismarmor"))
        if RESIST_BERRIES.get(defender.item) == mtype:
            mod *= 0.5
    if physical and attacker.status == Status.BRN and not attacker.has_ability("guts") and move_id != "facade":
        mod *= 0.5
    screens = state.sides.get(defender_side, {})
    if SideCondition.AURORA_VEIL in screens or (
            SideCondition.REFLECT if physical else SideCondition.LIGHT_SCREEN) in screens:
        mod *= 2732 / 4096
    if defender.hp_frac >= 1:
        mod *= 1 - 0.5 * (defender.has_ability("multiscale") + defender.has_ability("shadowshield"))
    if mtype == "FIRE" or mtype == "ICE":
        mod *= 1 - 0.5 * defender.has_ability("thickfat")
    if mtype == "FIRE":
        mod *= 1 - 0.5 * defender.has_ability("heatproof") + 0.25 * defender.has_ability("dryskin")
    if mtype == "GHOST":
        mod *= 1 - 0.5 * defender.has_ability("purifyingsalt")
    if not physical:
        mod *= 1 - 0.5 * defender.has_ability("icescales")
    if flags.get("contact"):
        mod *= 1 - 0.5 * defender.has_ability("fluffy")
    if attacker.item == "lifeorb":
        mod *= 1.3
    if move.get("willCrit"):
        mod *= 1.5

    hits = multihit_count(move, attacker)
    return p_hit * acc * hits * base * mod / hp


def damaging(move_id: str) -> bool:
    move = moves().get(move_id)
    return bool(move) and move.get("category") != "Status"


def move_targets(move_id: str, request_target: Optional[str] = None) -> str:
    """The move's target type (from the request when given: it knows about Pollen Puff etc.)."""
    if request_target:
        return request_target
    return (moves().get(move_id) or {}).get("target", "normal")


def phantom_stab(attacker: Combatant, defender: Combatant, state: FieldState) -> float:
    """Expected damage of an 80 BP STAB move on the attacker's better attacking stat.

    Stands in for a foe's moves we haven't seen yet.
    """
    physical = attacker.stat("atk") >= attacker.stat("spa")
    best = 0.0
    for t in attacker.types:
        eff = type_multiplier(t, defender.types)
        if eff == 0:
            continue
        immune = sum(defender.has_ability(a) for a, it in TYPE_IMMUNITIES.items() if it == t)
        if t == "GROUND" and not defender.grounded:
            continue
        attack = attacker.stat("atk" if physical else "spa")
        defense = defender.stat("def" if physical else "spd")
        base = (2 * LEVEL / 5 + 2) * 80 * attack / max(defense, 1.0) / 50 + 2
        mod = RANDOM_AVG * 1.5 * eff
        if state.weather in _SUN:
            mod *= 1.5 if t == "FIRE" else 0.5 if t == "WATER" else 1.0
        elif state.weather in _RAIN:
            mod *= 1.5 if t == "WATER" else 0.5 if t == "FIRE" else 1.0
        best = max(best, (1 - immune) * base * mod / max(defender.stats["hp"], 1.0))
    return best
