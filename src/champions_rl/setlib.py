"""Coherent sets: a library of complete sets per species, the team generator that draws
from it, and the opponent-set belief that filters it.

Why. A set is built around a role, so its moves, item, ability, nature and spread go
together: Choice Specs means no Protect and special attacks, a Brave 0-Speed spread goes
with Trick Room. Smogon's chaos files only hold per-species marginals, so drawing each
part on its own (usage.sample_usage_team, usage.SetBelief) gives sets nobody plays and a
belief that learns nothing about the rest of a set from one revealed move.

The library (`build_library`, saved as data/sets/library_<format>.json) holds, for every
species legal in the format, a list of complete sets ("particles") with prior weights:

  * Real sets from open team sheets (champions_rl.sheets): moves, item, ability and
    nature exactly as a player built them. Reg M-D sheets count double M-C ones.
  * Model sets from a role-aware sampler, which fills the tail and covers species with
    few sheets. It draws a nature, then an item, then four moves one at a time. Each
    choice is weighted by the species' own usage (chaos marginals blended with the
    sheet marginals, nothing cut off) times lifts learned from the sheets across all
    species: move x nature (raised and lowered stat, backing off to the move's category),
    item x nature, item x move category (Choice Specs and Assault Vest with status moves
    ~0), and move x move within a species (Fake Out + Parting Shot up, Trick Room +
    Tailwind down). Lifts are observed / expected counts where "expected" assumes
    independence *within each species*, so they measure how parts go together, not
    which species are common.
  * A species' prior mixes the two: lambda * sheets + (1 - lambda) * model, with
    lambda = n / (n + 20) for n sheet sets.
  * When the library loads, model sets whose nature fights their moves are dropped
    (`nature_fits`: Adamant with only special attacks, Timid on a Trick Room setter...).
    Real sets are kept as players built them.

Spreads: chaos spreads are grouped by nature and where the points went (each stat
bucketed 0-3 / 4-15 / 16-27 / 28-32). Every spread is kept, so no usage share is lost;
each group is represented by its usage-weighted mean spread. A set's spread is drawn
from the groups of its nature, weighted by its moves (`_spread_for`): no points (4+) in
Attack without a physical move, in Special Attack without a special move, or in Speed on
a Trick Room setter; groups that put 16+ into the attacking stat two or more moves use
count double; groups spending under 60 of the 66 points (unset spreads) never. When no group is left (or the species has no chaos spreads for that
nature), `heuristic_spread` builds one from the set's nature, item, ability and moves.

Team context: lifts from the sheets' teams for "a teammate provides X" (Trick Room,
Tailwind, sun, rain, sand, snow) on a set's own features (slow or fast nature, moves,
ability). For example, slow natures are more likely on a team with a Trick Room setter.

The belief (`LibraryBelief`) starts from the species' prior particles and multiplies
each by EPS for every fact it contradicts (a revealed move it lacks, a different item or
ability): contradicted sets fade instead of vanishing, so an off-library set still gets
the closest sets' guesses. Team context and speed bounds (who moved first, see
sim/speed.py) re-weight the rest. Move probabilities are read off the weighted
particles, with a TAIL share spread over the species' whole legal movepool so no legal
move is ever impossible. Before Mega Evolution, a base-forme query also includes the
Mega sets of that species (holding the stone), weighted by how often each forme is used.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from champions_rl.config import DATA_DIR, DEX_DIR, FORMAT_ID, PROJECT_ROOT
from champions_rl.usage import NATURES, STATS, SetPosterior, _cap_to_total, _parse_spread, to_id

SETS_DIR = DATA_DIR / "sets"
NEUTRAL_NATURES = ("Hardy", "Docile", "Serious", "Bashful", "Quirky")
NATURE_LIST = tuple(sorted(set(NATURES) | set(NEUTRAL_NATURES)))
MAX_SP, MAX_SP_TOTAL = 32, 66
SP_BUCKETS = (4, 16, 28)  # bucket edges: 0-3, 4-15, 16-27, 28-32
CATEGORIES = ("Physical", "Special", "Status")

TEAM_FEATURES = ("trickroom", "tailwind", "sun", "rain", "sand", "snow")
PROVIDERS: Dict[str, Tuple[frozenset, frozenset]] = {  # feature -> (moves, abilities)
    "trickroom": (frozenset({"trickroom"}), frozenset()),
    "tailwind": (frozenset({"tailwind"}), frozenset()),
    "sun": (frozenset({"sunnyday"}), frozenset({"drought", "orichalcumpulse", "desolateland"})),
    "rain": (frozenset({"raindance"}), frozenset({"drizzle", "primordialsea"})),
    "sand": (frozenset({"sandstorm"}), frozenset({"sandstream", "sandspit"})),
    "snow": (frozenset({"snowscape", "chillyreception"}), frozenset({"snowwarning"})),
}

K_SMOOTH = 5.0  # pseudo-count shrinking every lift toward its prior
LIFT_CLIP = (0.02, 20.0)
SHEET_LAMBDA = 20.0  # lambda = n / (n + SHEET_LAMBDA)
CHAOS_PRIOR = 30.0  # chaos marginals count as this many sheet sets when blending
SHEET_WEIGHTS = {"gen9championsvgc2026regmdbo3": 2.0, "gen9championsvgc2026regmcbo3": 1.0}
EPS = 1e-3  # weight factor per contradicted fact
TAIL = 0.02  # share of unrevealed-move probability spread over the legal movepool
SPEED_TOL = 0.02
SPEED_ITEMS = {"choicescarf": 1.5, "ironball": 0.5}  # Speed multipliers a held item applies
ORDER_ITEMS = frozenset({"laggingtail", "fullincense", "quickclaw", "custapberry"})  # change order, not Speed


def library_path(format_id: str = FORMAT_ID) -> Path:
    return SETS_DIR / f"library_{format_id}.json"


def plus_minus(nature: str) -> Tuple[str, str]:
    return NATURES.get(nature, ("", ""))


def _bucket(v: int) -> int:
    return sum(v >= e for e in SP_BUCKETS)


def legal_sp(values: Sequence[float]) -> Tuple[int, ...]:
    sp = [min(max(int(round(v)), 0), MAX_SP) for v in values]
    while sum(sp) > MAX_SP_TOTAL:
        sp[sp.index(max(sp))] -= 1
    return tuple(sp)


def group_spreads(raw_spreads: Dict[str, float]) -> Dict[str, List[Tuple[Tuple[int, ...], float]]]:
    """chaos "Spreads" counts -> nature -> [(mean SP of the group, probability)], all kept."""
    acc: Dict[tuple, list] = {}
    for key, w in raw_spreads.items():
        parsed = _parse_spread(key)
        if not parsed or w <= 0:
            continue
        nature, sp = parsed
        vals = [sp[s] for s in STATS]
        a = acc.setdefault((nature, tuple(_bucket(v) for v in vals)), [0.0, [0.0] * 6])
        a[0] += w
        for i, v in enumerate(vals):
            a[1][i] += w * v
    total = sum(a[0] for a in acc.values()) or 1.0
    out: Dict[str, List[Tuple[Tuple[int, ...], float]]] = {}
    for (nature, _), (w, sums) in acc.items():
        out.setdefault(nature, []).append((legal_sp([s / w for s in sums]), w / total))
    for groups in out.values():
        groups.sort(key=lambda g: -g[1])
    return out


def default_spread(nature: str, base: Dict[str, int]) -> Tuple[int, ...]:
    """HP plus the raised stat (or the better attacking stat) maxed, 2 points left over."""
    plus, _ = plus_minus(nature)
    if not plus or plus in ("def", "spd"):
        plus = plus or ("atk" if base.get("atk", 0) >= base.get("spa", 0) else "spa")
    sp = {s: 0 for s in STATS}
    sp["hp"], sp[plus] = MAX_SP, MAX_SP
    rest = next(s for s in ("def", "spd", "spe") if s != plus)
    sp[rest] = MAX_SP_TOTAL - 2 * MAX_SP
    return tuple(sp[s] for s in STATS)


# Moves whose damage doesn't come from the user's Attack / Special Attack.
OFF_STAT_MOVES = {"foulplay": None, "bodypress": "def"}
FAST_ITEMS = frozenset({"choicescarf", "focussash"})
BULK_ITEMS = frozenset({"leftovers", "sitrusberry", "eviolite", "rockyhelmet", "covertcloak", "mentalherb",
                        "aguavberry", "figyberry", "iapapaberry", "magoberry", "wikiberry"})
SPEED_ABILITIES = frozenset({"swiftswim", "chlorophyll", "sandrush", "slushrush", "surgesurfer", "unburden",
                             "speedboost", "quickfeet"})
BULKY_ABILITIES = frozenset({"intimidate", "regenerator", "friendguard", "multiscale", "fluffy", "thickfat",
                             "armortail", "queenlymajesty", "dazzling"})
SUPPORT_MOVES = frozenset({"trickroom", "tailwind", "followme", "ragepowder", "helpinghand", "spore",
                           "sleeppowder", "willowisp", "thunderwave", "reflect", "lightscreen", "auroraveil",
                           "partingshot", "encore", "taunt", "wideguard", "quickguard", "pollenpuff",
                           "lifedew", "healpulse", "afteryou", "allyswitch", "icywind", "electroweb",
                           "snarl", "faketears", "yawn", "haze", "coaching", "decorate"})


def move_profile(moves: Sequence[str], dex: "Dex") -> Tuple[int, int, int]:
    """(physical, special, Defence-based) attacking moves; Fake Out and Foul Play don't
    count toward Attack, Body Press counts toward Defence."""
    phys = spec = dfn = 0
    for m in (to_id(x) for x in moves):
        if m == "fakeout" or (m in OFF_STAT_MOVES and OFF_STAT_MOVES[m] is None):
            continue
        if OFF_STAT_MOVES.get(m) == "def":
            dfn += 1
            continue
        cat = dex.category(m)
        phys += cat == "Physical"
        spec += cat == "Special"
    return phys, spec, dfn


def nature_fits(nature: str, moves: Sequence[str], dex: "Dex") -> bool:
    """False for a nature that fights the set's moves: it raises Attack with no physical
    attack, or Special Attack with no special attack; it lowers the stat that two or more
    attacks use while no attack uses the other one; or it raises Speed on a Trick Room
    setter. (A support with one weak attack may lower that stat.)"""
    plus, minus = plus_minus(nature)
    phys, spec, _ = move_profile(moves, dex)
    if (plus == "atk" and phys == 0) or (plus == "spa" and spec == 0):
        return False
    if (minus == "atk" and phys >= 2 and spec == 0) or (minus == "spa" and spec >= 2 and phys == 0):
        return False
    return not (plus == "spe" and "trickroom" in {to_id(m) for m in moves})


def heuristic_spread(nature: str, base: Dict[str, int], item: str, ability: str, moves: Sequence[str],
                     dex: "Dex") -> Tuple[int, ...]:
    """A plausible spread for a set without usage data, built from what the set is for.

    Attacking stat: the category most of its attacks use (Body Press: Defence; no attacks:
    none). Speed: none under Trick Room or a Speed-lowering nature; full with a
    Speed-raising nature, Choice Scarf or Focus Sash; else none with a speed-doubling
    ability, full for a fast (base 80+) attacker. The rest goes to HP and bulk, toward the stat the nature raises,
    Special Defence with Assault Vest, both evenly for a support. Never into the stat the
    nature lowers. Stat Points: at most 32 per stat, 66 in all."""
    plus, minus = plus_minus(nature)
    item, ability = to_id(item), to_id(ability)
    ids = {to_id(m) for m in moves}
    phys, spec, dfn = move_profile(moves, dex)
    if phys + spec == 0:
        attack = "def" if dfn else None
    elif phys != spec:
        attack = "atk" if phys > spec else "spa"
    else:
        attack = plus if plus in ("atk", "spa") else ("atk" if base.get("atk", 0) >= base.get("spa", 0) else "spa")
    support = (phys + spec + dfn) <= 1 or len(ids & SUPPORT_MOVES) >= 2
    if "trickroom" in ids or minus == "spe":
        fast = False
    elif plus == "spe" or item in FAST_ITEMS:
        fast = True
    elif ability in SPEED_ABILITIES:
        fast = False
    else:
        fast = not support and attack in ("atk", "spa") and base.get("spe", 0) >= 80
    bulky = (support or item in BULK_ITEMS or item == "assaultvest" or ability in BULKY_ABILITIES
             or plus in ("def", "spd"))
    if item == "focussash":
        bulky = False

    sp = {s: 0 for s in STATS}

    def put(stat: Optional[str], n: int) -> None:
        if stat is None or stat == minus:
            return
        room = min(MAX_SP - sp[stat], MAX_SP_TOTAL - sum(sp.values()))
        sp[stat] += max(min(n, room), 0)

    bulk_order = ["spd", "def"] if item == "assaultvest" or plus == "spd" else ["def", "spd"]
    if plus in ("def", "spd"):
        bulk_order = [plus, "spd" if plus == "def" else "def"]
    if fast:
        put("spe", MAX_SP)
        put(attack if not support else "hp", MAX_SP)
        put("hp", MAX_SP)
    elif support or attack is None:
        put("hp", MAX_SP)
        if plus in ("def", "spd") or item == "assaultvest":
            put(bulk_order[0], MAX_SP)
        else:  # no lean: split evenly
            put("def", (MAX_SP_TOTAL - MAX_SP) // 2)
            put("spd", (MAX_SP_TOTAL - MAX_SP) // 2)
    elif bulky:
        put("hp", MAX_SP)
        put(attack, 18)
        put(bulk_order[0], MAX_SP)
    else:
        put("hp", MAX_SP)
        put(attack, MAX_SP)
    for stat in bulk_order + ["hp", attack, "spe"]:  # leftovers: bulk first, never Speed under Trick Room
        if stat == "spe" and not fast:
            continue
        put(stat, MAX_SP_TOTAL)
    return tuple(sp[s] for s in STATS)


def stat_line(base: Dict[str, int], nature: str, sp: Sequence[int]) -> np.ndarray:
    plus, minus = plus_minus(nature)
    out = np.empty(6)
    out[0] = base.get("hp", 0) + 75 + sp[0]
    for i, s in enumerate(STATS[1:], start=1):
        mult = 1.1 if s == plus else 0.9 if s == minus else 1.0
        out[i] = int((base.get(s, 0) + 20 + sp[i]) * mult)
    return out


# --------------------------------------------------------------------------- dex

class Dex:
    """The bits of the exported dex the library needs."""

    def __init__(self, dex_dir: Path = DEX_DIR):
        def load(name):
            return json.loads((dex_dir / name).read_text(encoding="utf-8"))

        self.pokedex = load("pokedex.json")
        self.moves = load("moves.json")
        legal = load("legal.json")
        self.legal = {to_id(n): info for n, info in legal["species"].items()}
        self.legal_items = {to_id(i) for i in legal["items"]}
        self.stone_owner = {to_id(stone): info for info in self.legal.values() for stone in info.get("megaStones", ())}
        self.megas: Dict[str, List[str]] = defaultdict(list)  # base id -> Mega forme names
        for e in self.pokedex.values():
            if (e.get("forme") or "").startswith("Mega") and e.get("requiredItem") and e.get("baseSpecies"):
                self.megas[to_id(e["baseSpecies"])].append(e["name"])

    def entry(self, species: str) -> Dict[str, Any]:
        e = self.pokedex.get(to_id(species))
        if e is None and "-" in species:  # cosmetic formes (Vivillon-Jungle) share the base entry
            e = self.pokedex.get(to_id(species.split("-")[0]))
        return e or {}

    def name(self, species: str) -> str:
        return self.entry(species).get("name") or species

    def base_stats(self, species: str) -> Dict[str, int]:
        return self.entry(species).get("baseStats") or {}

    def is_mega(self, species: str) -> bool:
        return (self.entry(species).get("forme") or "").startswith("Mega")

    def base_of(self, species: str) -> str:
        """Base species (Species Clause): Metagross for Metagross-Mega, Rotom for Rotom-Wash."""
        e = self.entry(species)
        return e.get("baseSpecies") or e.get("name") or species

    def category(self, move: str) -> str:
        return self.moves.get(move, {}).get("category", "Status")

    def forme_for(self, species: str, item: str) -> str:
        """The Mega forme when `item` is that species' stone, else the species itself."""
        base = to_id(self.entry(species).get("baseSpecies") or species)
        for forme in self.megas.get(base, ()):
            if to_id(self.entry(forme).get("requiredItem") or "") == item:
                return forme
        return self.name(species)

    def legal_key(self, species: str) -> Optional[str]:
        """The species' name if it is legal in the format (Megas: base legal + stone allowed)."""
        if self.is_mega(species):
            stone = to_id(self.entry(species).get("requiredItem") or "")
            return self.name(species) if stone in self.stone_owner else None
        name = self.name(species)
        return name if to_id(name) in self.legal else None

    def learnset(self, species: str) -> List[str]:
        if self.is_mega(species):
            info = self.stone_owner.get(to_id(self.entry(species).get("requiredItem") or ""))
        else:
            info = self.legal.get(to_id(self.name(species)))
        return [to_id(m) for m in (info or {}).get("moves", ())]

    def abilities(self, species: str) -> List[str]:
        return [to_id(a) for a in (self.entry(species).get("abilities") or {}).values()]

    def stone(self, species: str) -> str:
        return to_id(self.entry(species).get("requiredItem") or "") if self.is_mega(species) else ""


# --------------------------------------------------------------------------- lifts

def _cooc(groups: Dict[str, List[Tuple[float, Counter, Counter]]], k: float = K_SMOOTH,
          prior=None, min_support: float = 0.0) -> Dict[str, Dict[str, float]]:
    """Lift of feature a with feature b: (obs + k * prior) / (exp + k), with exp the count
    expected if a and b were independent within each species. groups: species ->
    [(weight, Counter of a features, Counter of b features)] per set."""
    obs: Dict[str, Counter] = defaultdict(Counter)
    exp: Dict[str, Counter] = defaultdict(Counter)
    for rows in groups.values():
        n = sum(w for w, _, _ in rows)
        if n <= 0:
            continue
        na, nb = Counter(), Counter()
        for w, fa, fb in rows:
            for a, ca in fa.items():
                na[a] += w * ca
                for b, cb in fb.items():
                    obs[a][b] += w * ca * cb
            for b, cb in fb.items():
                nb[b] += w * cb
        for a, ca in na.items():
            for b, cb in nb.items():
                exp[a][b] += ca * cb / n
    out: Dict[str, Dict[str, float]] = {}
    for a, row in exp.items():
        for b, e in row.items():
            o = obs[a][b]
            if o + e < min_support:
                continue
            p = prior(a, b) if prior else 1.0
            out.setdefault(a, {})[b] = float(np.clip((o + k * p) / (e + k), *LIFT_CLIP))
    return out


@dataclass
class Lifts:
    move_plus: Dict[str, Dict[str, float]]
    move_minus: Dict[str, Dict[str, float]]
    item_plus: Dict[str, Dict[str, float]]
    item_minus: Dict[str, Dict[str, float]]
    item_cat: Dict[str, Dict[str, float]]
    item_move: Dict[str, Dict[str, float]]  # item x specific move, backing off to item_cat
    pair: Dict[str, Dict[str, float]]
    team: Dict[str, Dict[str, float]]  # team feature -> set feature -> P(x | f) / P(x | not f)

    def to_json(self) -> Dict[str, Any]:
        return self.__dict__

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Lifts":
        return cls(**d)

    def move_nature(self, move: str, cat: str, nature: str, cat_lifts: "Lifts" = None) -> float:
        plus, minus = plus_minus(nature)
        lp = self.move_plus.get(move, {}).get(plus or "-")
        if lp is None:
            lp = self.move_plus.get("cat:" + cat, {}).get(plus or "-", 1.0)
        lm = self.move_minus.get(move, {}).get(minus or "-")
        if lm is None:
            lm = self.move_minus.get("cat:" + cat, {}).get(minus or "-", 1.0)
        return lp * lm

    def item_with_move(self, item: str, move: str, cat: str) -> float:
        lift = self.item_move.get(item, {}).get(move)
        return lift if lift is not None else self.item_cat.get(item, {}).get(cat, 1.0)

    def item_nature(self, item: str, nature: str) -> float:
        plus, minus = plus_minus(nature)
        return self.item_plus.get(item, {}).get(plus or "-", 1.0) * self.item_minus.get(item, {}).get(minus or "-", 1.0)


def set_features(s: Dict[str, Any], dex: Dex) -> List[str]:
    """Features a team context can act on: speed class of the nature, moves, ability."""
    plus, minus = plus_minus(s["nature"])
    out = ["m:" + m for m in s["moves"]] + ["a:" + s["ability"]]
    if minus == "spe":
        out.append("slow")
    elif plus == "spe":
        out.append("fast")
    return out


def provides(moves: Iterable[str], abilities: Iterable[str]) -> Dict[str, bool]:
    moves, abilities = set(moves), set(abilities)
    return {f: bool(moves & mv or abilities & ab) for f, (mv, ab) in PROVIDERS.items()}


def learn_lifts(sheet_sets: Sequence[Dict[str, Any]], dex: Dex) -> Lifts:
    """sheet_sets: {"key", "item", "ability", "moves", "nature", "w", "team"} per set."""
    by_species: Dict[str, list] = defaultdict(list)
    for s in sheet_sets:
        by_species[s["key"]].append(s)

    def rows(fa, fb):
        return {k: [(s["w"], Counter(fa(s)), Counter(fb(s))) for s in v] for k, v in by_species.items()}

    def plus_of(s):
        return [plus_minus(s["nature"])[0] or "-"]

    def minus_of(s):
        return [plus_minus(s["nature"])[1] or "-"]

    def cats(s):
        return ["cat:" + dex.category(m) for m in s["moves"]]

    cat_plus = _cooc(rows(cats, plus_of))
    cat_minus = _cooc(rows(cats, minus_of))
    move_plus = _cooc(rows(lambda s: s["moves"], plus_of),
                      prior=lambda m, v: cat_plus.get("cat:" + dex.category(m), {}).get(v, 1.0))
    move_minus = _cooc(rows(lambda s: s["moves"], minus_of),
                       prior=lambda m, v: cat_minus.get("cat:" + dex.category(m), {}).get(v, 1.0))
    move_plus.update(cat_plus)
    move_minus.update(cat_minus)
    item_plus = _cooc(rows(lambda s: [s["item"]], plus_of))
    item_minus = _cooc(rows(lambda s: [s["item"]], minus_of))
    item_cat = _cooc(rows(lambda s: [s["item"]], lambda s: [dex.category(m) for m in s["moves"]]))
    item_move = _cooc(rows(lambda s: [s["item"]], lambda s: s["moves"]), min_support=3.0,
                      prior=lambda i, m: item_cat.get(i, {}).get(dex.category(m), 1.0))
    pair = _cooc(rows(lambda s: s["moves"], lambda s: s["moves"]), min_support=3.0)
    for m, row in pair.items():
        row.pop(m, None)

    # Team context: per set, which features its teammates provide.
    teams: Dict[Any, list] = defaultdict(list)
    for s in sheet_sets:
        teams[s["team"]].append(s)
    ctx_rows: Dict[str, list] = defaultdict(list)
    for members in teams.values():
        prov = [provides(m["moves"], {m["ability"], *m.get("forme_abilities", ())}) for m in members]
        for i, s in enumerate(members):
            fs = Counter()
            for f in TEAM_FEATURES:
                has = any(prov[j][f] for j in range(len(members)) if j != i)
                fs[f if has else "!" + f] = 1
            ctx_rows[s["key"]].append((s["w"], Counter(set_features(s, dex)), fs))
    raw = _cooc(ctx_rows)
    team: Dict[str, Dict[str, float]] = {}
    for x, row in raw.items():
        for f in TEAM_FEATURES:
            if f in row and "!" + f in row:
                lift = row[f] / row["!" + f]
                if abs(math.log(lift)) >= math.log(1.2):
                    team.setdefault(f, {})[x] = float(np.clip(lift, *LIFT_CLIP))
    return Lifts(move_plus, move_minus, item_plus, item_minus, item_cat, item_move, pair, team)


# --------------------------------------------------------------------------- building

def _norm(d: Dict[str, float]) -> Dict[str, float]:
    t = sum(v for v in d.values() if v > 0)
    return {k: v / t for k, v in d.items() if v > 0} if t > 0 else {}


def _blend(sheet: Dict[str, float], n_sheet: float, chaos: Dict[str, float]) -> Dict[str, float]:
    if not chaos:
        return _norm(sheet)
    if not sheet:
        return _norm(chaos)
    keys = set(sheet) | set(chaos)
    return _norm({k: (n_sheet * sheet.get(k, 0.0) + CHAOS_PRIOR * chaos.get(k, 0.0)) / (n_sheet + CHAOS_PRIOR)
                  for k in keys})


def _choice(rng: np.random.Generator, w: np.ndarray) -> int:
    c = np.cumsum(w)
    return int(np.searchsorted(c, rng.random() * c[-1], side="right"))


def _model_sets(moves: Dict[str, float], items: Dict[str, float], abilities: Dict[str, float],
                natures: Dict[str, float], lifts: Lifts, dex: Dex, rng: np.random.Generator,
                n: int) -> Counter:
    """n draws from the role-aware sampler -> Counter of (moves, item, ability, nature)."""
    mv = list(moves)
    if not mv or not natures:
        return Counter()
    base = np.array([moves[m] for m in mv])
    cat = [dex.category(m) for m in mv]
    k = len(mv)
    pair = np.ones((k, k))
    index = {m: i for i, m in enumerate(mv)}
    for i, m in enumerate(mv):
        for other, lift in lifts.pair.get(m, {}).items():
            j = index.get(other)
            if j is not None:
                pair[i, j] = lift
    nat_list = list(natures)
    nat_w = np.array([natures[x] for x in nat_list])
    it_list = list(items) or [""]
    ab_list = list(abilities) or [""]
    ab_w = np.array([abilities.get(a, 1.0) for a in ab_list])
    nat_lift = {}
    item_w = {}
    item_cat = {}
    out: Counter = Counter()
    for _ in range(n):
        nature = nat_list[_choice(rng, nat_w)]
        if nature not in nat_lift:
            nat_lift[nature] = np.array([lifts.move_nature(m, c, nature) for m, c in zip(mv, cat)])
            item_w[nature] = np.array([items.get(i, 1.0) * lifts.item_nature(i, nature) for i in it_list])
        item = it_list[_choice(rng, item_w[nature])]
        if item not in item_cat:
            item_cat[item] = np.array([lifts.item_with_move(item, m, c) for m, c in zip(mv, cat)])
        ability = ab_list[_choice(rng, ab_w)]
        w = base * nat_lift[nature] * item_cat[item]
        chosen = []
        for _slot in range(4):
            if w.sum() <= 0:
                break
            j = _choice(rng, w)
            chosen.append(mv[j])
            w = w * pair[j]
            w[j] = 0.0
        out[(tuple(sorted(chosen)), item, ability, nature)] += 1
    return out


def build_library(chaos_path: Path, sheets: Sequence[Dict[str, Any]], dex: Optional[Dex] = None,
                  n_model: int = 600, seed: int = 0, min_usage: float = 0.0005) -> Dict[str, Any]:
    """The library as a JSON-able dict (see the module docstring)."""
    dex = dex or Dex()
    rng = np.random.default_rng(seed)
    raw = json.loads(Path(chaos_path).read_text(encoding="utf-8"))["data"]

    # Real sets, keyed by their usage entry (Mega forme when holding the stone).
    sheet_sets = []
    for t, rec in enumerate(sheets):
        w = SHEET_WEIGHTS.get(rec.get("format", ""), 1.0)
        for s in rec["team"]:
            forme = dex.forme_for(s["species"], s["item"])
            key = dex.legal_key(forme)
            if key is None or len(s["moves"]) == 0:
                continue
            sheet_sets.append({"key": key, "item": s["item"], "ability": s["ability"],
                               "moves": sorted(set(s["moves"])), "nature": s["nature"], "w": w, "team": t,
                               "forme_abilities": dex.abilities(key) if dex.is_mega(key) else ()})
    lifts = learn_lifts(sheet_sets, dex)
    by_key: Dict[str, list] = defaultdict(list)
    for s in sheet_sets:
        by_key[s["key"]].append(s)

    # Sheet co-occurrence: P(teammate on the team | species on it).
    team_keys: Dict[int, set] = defaultdict(set)
    for s in sheet_sets:
        team_keys[s["team"]].add(s["key"])
    co_counts: Dict[str, Counter] = defaultdict(Counter)
    n_teams: Counter = Counter()
    for members in team_keys.values():
        for a in members:
            n_teams[a] += 1
            for b in members:
                if b != a:
                    co_counts[a][b] += 1

    keys = set(by_key)
    chaos_by_key = {}
    for name, entry in raw.items():
        key = dex.legal_key(name)
        if key is not None and entry.get("usage", 0) >= min_usage:
            chaos_by_key[key] = entry
            keys.add(key)

    species_out = {}
    for key in sorted(keys):
        entry = chaos_by_key.get(key)
        sets = by_key.get(key, [])
        n = sum(s["w"] for s in sets)
        is_mega = dex.is_mega(key)
        stone = dex.stone(key)
        # Marginals: sheets blended with chaos, nothing cut off.
        s_moves, s_items, s_abil, s_nat = Counter(), Counter(), Counter(), Counter()
        for s in sets:
            for m in s["moves"]:
                s_moves[m] += s["w"] / 4
            s_items[s["item"]] += s["w"]
            s_abil[s["ability"]] += s["w"]
            s_nat[s["nature"]] += s["w"]
        c_moves, c_items, c_abil, c_nat, spreads = {}, {}, {}, {}, {}
        if entry is not None:
            c_moves = {m: v for m, v in entry["Moves"].items() if m}
            c_items = {i: v for i, v in entry["Items"].items() if i and i != "nothing"
                       and (is_mega or i in dex.legal_items)}
            c_abil = {a: v for a, v in entry["Abilities"].items() if a}
            spreads = group_spreads(entry["Spreads"])
            c_nat = {nat: sum(p for _, p in g) for nat, g in spreads.items()}
        c_mates = {}
        if entry is not None:
            ab_total = sum(entry["Abilities"].values()) or 1.0
            c_mates = {dex.legal_key(t) or t: v / ab_total for t, v in entry["Teammates"].items() if v > 0}
        nt = n_teams.get(key, 0)
        s_mates = {t: c / nt for t, c in co_counts.get(key, {}).items()} if nt else {}
        if c_mates and s_mates:
            mates = {t: (nt * s_mates.get(t, 0.0) + CHAOS_PRIOR * c_mates.get(t, 0.0)) / (nt + CHAOS_PRIOR)
                     for t in set(c_mates) | set(s_mates)}
        else:
            mates = c_mates or s_mates
        moves = _blend(_norm(s_moves), n, _norm(c_moves))
        items = {stone: 1.0} if is_mega else _blend(_norm(s_items), n, _norm(c_items))
        abilities = _blend(_norm(s_abil), n, _norm(c_abil))
        natures = _blend(_norm(s_nat), n, _norm(c_nat))
        model = _model_sets(moves, items, abilities, natures, lifts, dex, rng, n_model)
        lam = n / (n + SHEET_LAMBDA)
        prior: Dict[tuple, float] = defaultdict(float)
        is_sheet = set()
        for s in sets:
            k = (tuple(s["moves"]), stone or s["item"], s["ability"], s["nature"])
            prior[k] += lam * s["w"] / n
            is_sheet.add(k)
        total_model = sum(model.values())
        for k, c in model.items():
            prior[k] += (1 - lam) * c / total_model
        if not prior:
            continue
        particles = sorted(prior.items(), key=lambda kv: -kv[1])
        species_out[key] = {
            "base": dex.base_of(key), "is_mega": is_mega, "stone": stone,
            "usage": float(entry["usage"]) if entry else 0.0, "n_sheets": n,
            "sets": [[list(k[0]), k[1], k[2], k[3], round(w, 8), int(k in is_sheet)] for k, w in particles],
            "spreads": {nat: [[list(sp), round(p, 8)] for sp, p in g] for nat, g in spreads.items()},
            "moves": {m: round(p, 8) for m, p in moves.items()},
            "teammates": {t: round(v, 6) for t, v in mates.items() if v > 1e-5},
        }
    # Usage for species the chaos file lacks: their share among sheet sets, on the chaos scale.
    if species_out:
        both = [k for k, v in species_out.items() if v["usage"] > 0 and v["n_sheets"] > 0]
        scale = (sum(species_out[k]["usage"] for k in both) / max(sum(species_out[k]["n_sheets"] for k in both), 1e-9)
                 if both else 1e-3)
        for v in species_out.values():
            if v["usage"] <= 0:
                v["usage"] = v["n_sheets"] * scale
    return {
        "meta": {"format": FORMAT_ID, "chaos": str(Path(chaos_path).name), "n_sheet_sets": len(sheet_sets),
                 "n_sheet_teams": len(sheets), "n_model": n_model, "seed": seed},
        "lifts": lifts.to_json(),
        "species": species_out,
    }


# --------------------------------------------------------------------------- runtime

class SpeciesLib:
    """One species' particles as arrays."""

    def __init__(self, key: str, d: Dict[str, Any], lib: "SetLibrary"):
        self.key = key
        self.base = d["base"]
        self.is_mega = d["is_mega"]
        self.stone = d["stone"]
        self.usage = d["usage"]
        self.n_sheets = d["n_sheets"]
        # Model sets whose nature fights their moves are dropped; real (sheet) sets are kept.
        sets = [s for s in d["sets"] if s[5] or nature_fits(s[3], s[0], lib.dex)] or d["sets"]
        p = len(sets)
        self.moves = np.full((p, 4), -1, dtype=np.int32)
        for i, s in enumerate(sets):
            for j, m in enumerate(s[0][:4]):
                self.moves[i, j] = lib.move_index(m)
        self.item = np.array([lib.item_index(s[1]) for s in sets], dtype=np.int32)
        self.ability = np.array([lib.ability_index(s[2]) for s in sets], dtype=np.int32)
        self.nature = np.array([NATURE_LIST.index(s[3]) if s[3] in NATURE_LIST else NATURE_LIST.index("Serious")
                                for s in sets], dtype=np.int32)
        w = np.array([s[4] for s in sets], dtype=np.float64)
        self.w = w / w.sum()
        self.sheet = np.array([bool(s[5]) for s in sets])
        self.sets = sets
        self.spreads = {nat: (np.array([g[0] for g in groups], dtype=np.int32),
                              np.array([g[1] for g in groups], dtype=np.float64))
                        for nat, groups in d["spreads"].items()}
        self.move_marginal = d["moves"]
        self.teammates = d["teammates"]
        forme_ab = lib.dex.abilities(key) if self.is_mega else []
        self.provides = {f: np.zeros(p, dtype=bool) for f in TEAM_FEATURES}
        self.team_lift = {f: np.ones(p) for f in TEAM_FEATURES}
        for i, s in enumerate(sets):
            prov = provides(s[0], [s[2], *forme_ab])
            feats = set_features({"moves": s[0], "ability": s[2], "nature": s[3]}, lib.dex)
            for f in TEAM_FEATURES:
                self.provides[f][i] = prov[f]
                table = lib.lifts.team.get(f, {})
                self.team_lift[f][i] = float(np.clip(np.prod([table.get(x, 1.0) for x in feats]), *LIFT_CLIP))
        self.learnset = [i for i in (lib.move_index(m) for m in lib.dex.learnset(key)) if i >= 0]

    def spread_groups(self, nature: str, base: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
        groups = self.spreads.get(nature)
        if groups is None:
            return np.array([default_spread(nature, base)], dtype=np.int32), np.ones(1)
        sp, p = groups
        total = p.sum()
        return sp, (p / total if total > 0 else np.full(len(p), 1.0 / len(p)))  # tiny groups round to 0


class SetLibrary:
    def __init__(self, data: Dict[str, Any], dex: Optional[Dex] = None, path: Optional[Path] = None):
        self.dex = dex or Dex()
        self.path = path
        self.meta = data["meta"]
        self.lifts = Lifts.from_json(data["lifts"])
        self.moves: List[str] = []
        self.items: List[str] = []
        self.abilities: List[str] = []
        self._mi: Dict[str, int] = {}
        self._ii: Dict[str, int] = {}
        self._ai: Dict[str, int] = {}
        self.species: Dict[str, SpeciesLib] = {k: SpeciesLib(k, d, self) for k, d in data["species"].items()}
        self._by_id = {to_id(k): k for k in self.species}
        self.bases: Dict[str, List[str]] = defaultdict(list)
        for k, s in self.species.items():
            self.bases[to_id(s.base)].append(k)

    @classmethod
    def load(cls, path: Path, dex: Optional[Dex] = None) -> "SetLibrary":
        path = Path(path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return cls(json.loads(path.read_text(encoding="utf-8")), dex, path)

    def _index(self, table: Dict[str, int], names: List[str], name: str) -> int:
        i = table.get(name)
        if i is None:
            i = table[name] = len(names)
            names.append(name)
        return i

    def move_index(self, m: str) -> int:
        return self._index(self._mi, self.moves, m) if m else -1

    def item_index(self, i: str) -> int:
        return self._index(self._ii, self.items, i)

    def ability_index(self, a: str) -> int:
        return self._index(self._ai, self.abilities, a)

    def get(self, species: str) -> Optional[SpeciesLib]:
        k = self._by_id.get(to_id(species))
        return self.species.get(k) if k else None

    def query(self, species: str) -> List[Tuple[SpeciesLib, float]]:
        """Particle groups for an observed species with their shares: a Mega forme is only
        itself; a base forme also covers its Mega formes (not evolved yet)."""
        own = self.get(species)
        if own is not None and own.is_mega:
            return [(own, 1.0)]
        base = to_id(self.dex.base_of(species)) if own is None else to_id(own.base)
        libs = [self.species[k] for k in self.bases.get(base, ())]
        libs = [s for s in libs if s.is_mega or s is own]
        if not libs:
            return []
        total = sum(s.usage for s in libs) or 1.0
        return [(s, s.usage / total) for s in libs]

    def move_frequency(self) -> Dict[str, float]:
        """Share of all move slots each move fills, weighted by species usage."""
        out: Dict[str, float] = defaultdict(float)
        total = sum(s.usage for s in self.species.values()) or 1.0
        for s in self.species.values():
            for m, p in s.move_marginal.items():
                out[m] += s.usage / total * p
        return dict(out)


# --------------------------------------------------------------------------- belief

class LibraryBelief:
    """Opponent-set belief over the library (drop-in for usage.SetBelief)."""

    def __init__(self, library: SetLibrary):
        self.library = library
        self.dex = library.dex
        self._cache: Dict[tuple, Optional[SetPosterior]] = {}
        self._prov_cache: Dict[str, Dict[str, float]] = {}
        self._tables: Dict[tuple, Dict[str, Any]] = {}
        self._speed_class: Dict[str, np.ndarray] = {}  # per species: 0 plain, 1+ SPEED_ITEMS, last ORDER_ITEMS

    # -- posterior
    def posterior(self, species: str, revealed_moves: Iterable[str] = (), item: Optional[str] = None,
                  ability: Optional[str] = None, context: Optional[Tuple[Tuple[str, float], ...]] = None,
                  speed: Optional[Tuple[float, float]] = None) -> Optional[SetPosterior]:
        """Cached: callers must not modify the result. `context`: ((team feature, P(a
        teammate provides it)), ...); `speed`: (low, high) bounds on speed x item multiplier."""
        revealed = frozenset(to_id(m) for m in revealed_moves if m)
        item = to_id(item) if item else None
        ability = to_id(ability) if ability else None
        if speed is not None:
            speed = (round(speed[0]), round(speed[1]) if math.isfinite(speed[1]) else math.inf)
        key = (to_id(species), revealed, item, ability, context, speed)
        hit = self._cache.get(key)
        if hit is not None or key in self._cache:
            return hit
        if len(self._cache) > 200_000:
            self._cache.clear()
        post = self._cache[key] = self._posterior(species, revealed, item, ability, context, speed)
        return post

    def expected_stats(self, species: str, base: Dict[str, int] = None) -> Optional[Dict[str, float]]:
        post = self.posterior(species)
        return post.stats if post is not None else None

    def _speed_classes(self, s: SpeciesLib) -> np.ndarray:
        cls = self._speed_class.get(s.key)
        if cls is None:
            order = {item: k + 1 for k, item in enumerate(SPEED_ITEMS)}
            last = len(SPEED_ITEMS) + 1
            names = self.library.items
            cls = self._speed_class[s.key] = np.array(
                [order.get(names[i], last if names[i] in ORDER_ITEMS else 0) for i in s.item], dtype=np.int64)
        return cls

    def _nature_table(self, s: SpeciesLib, species: str, base_stats: Dict[str, int]) -> Dict[str, Any]:
        """Per nature of s's particles: spread groups, their stat lines (for the queried
        forme's base stats) and mean stats; "pos" maps particles to their nature's mean."""
        key = (s.key, to_id(species))
        table = self._tables.get(key)
        if table is None:
            natures = {}
            uniq = np.unique(s.nature)
            for nat_i in uniq:
                nature = NATURE_LIST[nat_i]
                sp, gp = s.spread_groups(nature, base_stats)
                lines = (np.array([stat_line(base_stats, nature, g) for g in sp]) if base_stats
                         else np.zeros((len(sp), 6)))
                natures[int(nat_i)] = (sp, gp, lines, gp @ lines)
            mean = np.array([natures[int(n)][3] for n in uniq])
            pos = np.searchsorted(uniq, s.nature)
            # All groups flattened, tagged with their nature's position, for the speed step.
            g_nat = np.concatenate([np.full(len(natures[int(n)][1]), i) for i, n in enumerate(uniq)])
            g_p = np.concatenate([natures[int(n)][1] for n in uniq])
            g_lines = np.concatenate([natures[int(n)][2] for n in uniq])
            table = self._tables[key] = {"natures": natures, "mean": mean, "pos": pos,
                                         "g_nat": g_nat, "g_p": g_p, "g_lines": g_lines}
        return table

    def _posterior(self, species, revealed, item, ability, context, speed) -> Optional[SetPosterior]:
        libs = self.library.query(species)
        if not libs:
            return None
        lib = self.library
        query_mega = self.dex.is_mega(species)
        base_stats = self.dex.base_stats(species)
        log_eps = math.log(EPS)
        parts = []  # (SpeciesLib, weights)
        for s, share in libs:
            logw = np.log(s.w) + math.log(max(share, 1e-12))
            for m in revealed:
                idx = lib._mi.get(m)
                has = (s.moves == idx).any(axis=1) if idx is not None else np.zeros(len(s.w), dtype=bool)
                logw += np.where(has, 0.0, log_eps)
            if item:
                idx = lib._ii.get(item)
                logw += np.where(s.item == idx, 0.0, log_eps) if idx is not None else log_eps
            if ability and not query_mega:
                idx = lib._ai.get(ability)
                logw += np.where(s.ability == idx, 0.0, log_eps) if idx is not None else log_eps
            for f, p in context or ():
                if p > 0:
                    logw += np.log((1 - p) + p * s.team_lift[f])
            parts.append([s, logw])
        top = max(float(lw.max()) for _, lw in parts)
        total = 0.0
        for part in parts:
            part[1] = np.exp(part[1] - top)
            total += part[1].sum()
        # Speed bounds re-weight by P(spread consistent | nature, scarf); expected stats follow.
        stats_acc = np.zeros(6)
        nature_acc: Dict[str, float] = defaultdict(float)
        for part in parts:
            s, w = part
            w /= total
            table = self._nature_table(s, species, base_stats)
            if speed is None or not base_stats:
                part.append(table["mean"][table["pos"]])
                continue
            lo, hi = speed
            g_nat, g_p, g_lines = table["g_nat"], table["g_p"], table["g_lines"]
            n_nat = len(table["mean"])
            mults = (1.0, *SPEED_ITEMS.values())
            p_ok = np.ones((n_nat, len(mults) + 1))  # last column: order items, any Speed fits
            cond = np.repeat(table["mean"][:, None, :], len(mults) + 1, axis=1)
            for k, mult in enumerate(mults):
                eff = g_lines[:, 5] * mult
                ok = (eff >= lo * (1 - SPEED_TOL) - 1) & (eff <= hi * (1 + SPEED_TOL) + 1)
                gw = g_p * ok
                p_ok[:, k] = np.bincount(g_nat, weights=gw, minlength=n_nat)
                sums = np.stack([np.bincount(g_nat, weights=gw * g_lines[:, c], minlength=n_nat) for c in range(6)], 1)
                cond[:, k] = np.where(p_ok[:, k:k + 1] > 0, sums / np.maximum(p_ok[:, k:k + 1], 1e-12), table["mean"])
            cls = self._speed_classes(s)
            pos = table["pos"]
            part[1] = w * np.maximum(p_ok[pos, cls], EPS)
            part.append(cond[pos, cls])
        total = sum(float(w.sum()) for _, w, _ in parts) or 1.0
        move_acc = np.zeros(len(lib.moves))
        item_acc: Dict[str, float] = defaultdict(float)
        ability_acc: Dict[str, float] = defaultdict(float)
        top_sets: List[Tuple[float, Tuple[str, ...]]] = []
        for s, w, exp_stats in parts:
            w = w / total
            stats_acc += w @ exp_stats
            flat = s.moves.ravel()
            ok = flat >= 0
            move_acc += np.bincount(flat[ok], weights=np.repeat(w, 4)[ok], minlength=len(move_acc))
            for idx in np.flatnonzero(tot := np.bincount(s.item, weights=w)):
                item_acc[lib.items[idx]] += float(tot[idx])
            if not query_mega:
                for idx in np.flatnonzero(tot := np.bincount(s.ability, weights=w)):
                    ability_acc[lib.abilities[idx]] += float(tot[idx])
            for idx in np.flatnonzero(tot := np.bincount(s.nature, weights=w)):
                nature_acc[NATURE_LIST[idx]] += float(tot[idx])
            order = np.argpartition(-w, 15)[:16] if len(w) > 16 else range(len(w))
            for i in order:
                top_sets.append((float(w[i]), tuple(lib.moves[j] for j in s.moves[i] if j >= 0)))
        # Moves: revealed are certain; the rest share 4 - r slots, with a TAIL floor.
        slots = max(4 - len(revealed), 0)
        rest = {lib.moves[i]: float(p) for i, p in enumerate(move_acc) if p > 1e-9 and lib.moves[i] not in revealed}
        learn = [lib.moves[i] for i in libs[0][0].learnset if lib.moves[i] not in revealed]
        if learn and slots:
            mass = sum(rest.values()) or 1.0
            floor = TAIL * mass / len(learn)
            rest = {m: (1 - TAIL) * p for m, p in rest.items()}
            for m in learn:
                rest[m] = rest.get(m, 0.0) + floor
        moves = {m: 1.0 for m in revealed}
        moves.update(_cap_to_total(rest, float(slots)))
        if item:
            items = {item: 1.0}
        else:
            items = dict(sorted(item_acc.items(), key=lambda kv: -kv[1]))
        if query_mega:
            abilities = {a: 1.0 for a in self.dex.abilities(species)[:1]}
        elif ability:
            abilities = {ability: 1.0}
        else:
            abilities = dict(sorted(ability_acc.items(), key=lambda kv: -kv[1]))
        top_sets.sort(key=lambda t: -t[0])
        top_sets = top_sets[:16]
        z = sum(p for p, _ in top_sets) or 1.0
        # Likeliest spreads: top natures x their groups (speed bounds not applied here).
        spreads = []
        groups_of = libs[0][0]
        for nature, pn in sorted(nature_acc.items(), key=lambda kv: -kv[1])[:3]:
            sp, gp = groups_of.spread_groups(nature, base_stats)
            spreads += [(nature, dict(zip(STATS, map(int, g))), pn * float(pg)) for g, pg in zip(sp[:4], gp[:4])]
        z_sp = sum(p for *_, p in spreads) or 1.0
        return SetPosterior(
            moves=moves, items=items, abilities=abilities,
            spreads=[(nat, sp, p / z_sp) for nat, sp, p in sorted(spreads, key=lambda t: -t[2])],
            natures=dict(sorted(nature_acc.items(), key=lambda kv: -kv[1])),
            stats=dict(zip(STATS, map(float, stats_acc))) if base_stats else None,
            sets=[(ms, p / z) for p, ms in top_sets],
        )

    # -- sampling whole sets (determinized search)
    def sample_set(self, species: str, revealed_moves: Iterable[str] = (), item: Optional[str] = None,
                   ability: Optional[str] = None, context: Optional[Tuple[Tuple[str, float], ...]] = None,
                   speed: Optional[Tuple[float, float]] = None, rng: Optional[random.Random] = None,
                   avoid_items: Iterable[str] = ()) -> Optional[Dict[str, Any]]:
        """One complete set drawn from the posterior: a particle weighted exactly as in
        `posterior` (revealed facts, team context, speed bounds), then a spread group of its
        nature that fits its moves and the speed bounds. Revealed moves, a known item and a
        known ability always appear in the result. `avoid_items`: items a teammate already
        holds (Item Clause), down-weighted unless `item` is known. `species` is the current
        forme; a base forme can draw its Mega sets, which then hold their stone."""
        rng = rng or random.Random()
        libs = self.library.query(species)
        if not libs:
            return None
        lib = self.library
        query_mega = self.dex.is_mega(species)
        base_stats = self.dex.base_stats(species)
        revealed = [to_id(m) for m in revealed_moves if m][:4]
        item = to_id(item) if item else None
        ability = to_id(ability) if ability else None
        avoid = {to_id(i) for i in avoid_items if i}
        log_eps = math.log(EPS)
        mults = (1.0, *SPEED_ITEMS.values())
        parts = []  # (SpeciesLib, weights, nature table)
        for s, share in libs:
            logw = np.log(s.w) + math.log(max(share, 1e-12))
            for m in revealed:
                idx = lib._mi.get(m)
                has = (s.moves == idx).any(axis=1) if idx is not None else np.zeros(len(s.w), dtype=bool)
                logw += np.where(has, 0.0, log_eps)
            if item:
                idx = lib._ii.get(item)
                logw += np.where(s.item == idx, 0.0, log_eps) if idx is not None else log_eps
            elif avoid:
                held = s.stone if s.is_mega else None
                bad = np.array([(held or lib.items[i]) in avoid for i in s.item])
                logw += np.where(bad, 2 * log_eps, 0.0)
            if ability and not query_mega:
                idx = lib._ai.get(ability)
                logw += np.where(s.ability == idx, 0.0, log_eps) if idx is not None else log_eps
            for f, p in context or ():
                if p > 0:
                    logw += np.log((1 - p) + p * s.team_lift[f])
            table = self._nature_table(s, species, base_stats) if base_stats else None
            if speed is not None and table is not None:
                lo, hi = speed
                n_nat = len(table["mean"])
                p_ok = np.ones((n_nat, len(mults) + 1))
                for k, mult in enumerate(mults):
                    eff = table["g_lines"][:, 5] * mult
                    ok = (eff >= lo * (1 - SPEED_TOL) - 1) & (eff <= hi * (1 + SPEED_TOL) + 1)
                    p_ok[:, k] = np.bincount(table["g_nat"], weights=table["g_p"] * ok, minlength=n_nat)
                logw += np.log(np.maximum(p_ok[table["pos"], self._speed_classes(s)], EPS))
            parts.append((s, logw, table))
        top = max(float(lw.max()) for _, lw, _ in parts)
        weights = [np.exp(lw - top) for _, lw, _ in parts]
        total = sum(float(w.sum()) for w in weights)
        u = rng.random() * total
        for (s, _, table), w in zip(parts, weights):
            if u < w.sum() or s is parts[-1][0]:
                i = int(min(np.searchsorted(np.cumsum(w), u, side="right"), len(w) - 1))
                break
            u -= float(w.sum())
        raw = s.sets[i]
        nature = raw[3] if raw[3] in NATURE_LIST else "Serious"
        moves = list(revealed)
        for m in raw[0]:
            if len(moves) >= 4:
                break
            if m and m not in moves:
                moves.append(m)
        held = item if item else (s.stone if s.is_mega else raw[1])
        legal = self.dex.abilities(species)
        if query_mega:
            ab = None  # a Mega forme's ability is fixed
        elif ability:
            ab = ability
        else:
            ab = raw[2] if not legal or raw[2] in {to_id(a) for a in legal} else to_id(legal[0])
        # Spread: the nature's groups, weighted by fit to the moves and to the speed bounds.
        sp_out = None
        if table is not None:
            sp, gp, lines, _ = table["natures"].get(NATURE_LIST.index(nature), (None, None, None, None))
            if sp is not None and len(sp):
                phys, spec, _ = move_profile(moves, self.dex)
                tr = "trickroom" in moves
                w = np.array([float(p) * spread_weight(g, phys, spec, tr) for g, p in zip(sp, gp)])
                if speed is not None:
                    mult = SPEED_ITEMS.get(held, 1.0) if held not in ORDER_ITEMS else None
                    if mult is not None:
                        eff = lines[:, 5] * mult
                        ok = (eff >= speed[0] * (1 - SPEED_TOL) - 1) & (eff <= speed[1] * (1 + SPEED_TOL) + 1)
                        w_ok = w * ok
                        w = w_ok if w_ok.sum() > 0 else gp * ok if (gp * ok).sum() > 0 else w
                if w.sum() <= 0:
                    w = np.asarray(gp, dtype=np.float64)
                if w.sum() > 0:
                    sp_out = tuple(int(v) for v in sp[rng.choices(range(len(sp)), weights=w.tolist())[0]])
        if sp_out is None:
            sp_out = heuristic_spread(nature, base_stats or self.dex.base_stats(s.key), held, ab or raw[2],
                                      moves, self.dex)
        return {"species": species, "moves": moves, "item": held, "ability": ab, "nature": nature,
                "evs": dict(zip(STATS, sp_out))}

    # -- team context
    def provider_probs(self, species: str) -> Dict[str, float]:
        """P(this species' set provides each team feature), from the prior."""
        key = to_id(species)
        hit = self._prov_cache.get(key)
        if hit is None:
            hit = {f: 0.0 for f in TEAM_FEATURES}
            for s, share in self.library.query(species):
                for f in TEAM_FEATURES:
                    hit[f] += share * float((s.w * s.provides[f]).sum())
            self._prov_cache[key] = hit
        return hit

    def team_context(self, team: Sequence[str], revealed: Sequence[Iterable[str]] = (),
                     abilities: Sequence[Optional[str]] = ()) -> List[Tuple[Tuple[str, float], ...]]:
        """For each member of a team (species list, e.g. team preview), the probability
        that one of its teammates provides each feature. `revealed` / `abilities` per
        member: moves and ability seen so far (a revealed provider counts as certain)."""
        q = []
        for i, species in enumerate(team):
            probs = dict(self.provider_probs(species))
            moves = set(revealed[i]) if i < len(revealed) and revealed[i] else set()
            ab = abilities[i] if i < len(abilities) else None
            if moves or ab:
                seen = provides(moves, {to_id(ab)} if ab else set())
                for f, has in seen.items():
                    if has:
                        probs[f] = 1.0
            q.append(probs)
        out = []
        for i in range(len(team)):
            ctx = []
            for f in TEAM_FEATURES:
                none = 1.0
                for j, probs in enumerate(q):
                    if j != i:
                        none *= 1.0 - probs[f]
                p = round(1.0 - none, 2)
                if p >= 0.05:
                    ctx.append((f, p))
            out.append(tuple(ctx))
        return out


def load_library_belief(path: Optional[Path] = None) -> LibraryBelief:
    return LibraryBelief(SetLibrary.load(path or library_path()))


# --------------------------------------------------------------------------- teams

SP_SOME, SP_LOT = SP_BUCKETS[0], SP_BUCKETS[1]  # 4+: points in a stat; 16+: invested in it
MIN_SP_SPENT = 60  # of 66: a group spending less is an unset or unfinished spread


def spread_weight(g: Sequence[int], phys: int, spec: int, trick_room: bool) -> float:
    """How much a spread group fits the moves (see the module docstring)."""
    atk, spa, spe = g[1], g[3], g[5]
    if sum(g) < MIN_SP_SPENT:  # empty or unfinished spreads in the chaos data
        return 0.0
    if (atk >= SP_SOME and phys == 0) or (spa >= SP_SOME and spec == 0) or (spe >= SP_SOME and trick_room):
        return 0.0
    f = 1.0
    if atk >= SP_LOT and phys >= 2:
        f *= 2.0
    if spa >= SP_LOT and spec >= 2:
        f *= 2.0
    return f


def _spread_for(s: SpeciesLib, nature: str, moves: Sequence[str], dex: Dex, rng: random.Random,
                item: str = "", ability: str = "") -> Tuple[int, ...]:
    """A spread group for the set: its nature's chaos groups weighted by `spread_weight`,
    else (no groups for the nature, or none fits) `heuristic_spread`."""
    base = dex.base_stats(s.key)
    groups = s.spreads.get(nature)
    if groups is not None:
        sp, p = groups
        phys, spec, _ = move_profile(moves, dex)
        trick_room = "trickroom" in {to_id(m) for m in moves}
        w = [float(pg) * spread_weight(g, phys, spec, trick_room) for g, pg in zip(sp, p)]
        if sum(w) > 0:
            return tuple(int(v) for v in sp[rng.choices(range(len(sp)), weights=w)[0]])
    return heuristic_spread(nature, base, item or s.stone, ability, moves, dex)


def _particle_set(s: SpeciesLib, i: int, lib: SetLibrary, rng: random.Random) -> Dict[str, Any]:
    raw = s.sets[i]
    moves = list(raw[0])
    nature = raw[3]
    sp = _spread_for(s, nature, moves, lib.dex, rng, raw[1], raw[2])
    return {"species": s.key, "item": "" if s.is_mega else raw[1], "ability": raw[2], "moves": moves,
            "nature": nature, "evs": dict(zip(STATS, sp))}


def _draw_particle(s: SpeciesLib, rng: random.Random, used_items: Iterable[str],
                   context: Dict[str, bool]) -> int:
    lib_items = set(used_items)
    w = s.w.copy()
    for f, on in context.items():
        if on:
            w = w * s.team_lift[f]
    if lib_items and not s.is_mega:
        names = [s.sets[i][1] for i in range(len(w))]
        w = w * np.array([0.0 if n in lib_items else 1.0 for n in names])
    if w.sum() <= 0:
        w = s.w.copy()
    return int(rng.choices(range(len(w)), weights=w.tolist())[0])


def _team_context(sets: Sequence[Dict[str, Any]], dex: Dex, skip: int) -> Dict[str, bool]:
    ctx = {f: False for f in TEAM_FEATURES}
    for j, s in enumerate(sets):
        if j == skip or s is None:
            continue
        for f, has in _member_provides(s, dex).items():
            ctx[f] = ctx[f] or has
    return ctx


def pick_species(lib: SetLibrary, rng: random.Random, n: int = 6, floor: float = 0.05,
                 keep: Sequence[SpeciesLib] = ()) -> List[SpeciesLib]:
    """Species by co-usage (as usage.sample_usage_team): Species Clause, at most one Mega."""
    chosen = list(keep)
    bases = {s.base for s in chosen}
    mega = any(s.is_mega for s in chosen)
    cands = list(lib.species.values())
    while len(chosen) < n:
        weights = []
        for c in cands:
            if c.base in bases or (c.is_mega and mega):
                weights.append(0.0)
            elif chosen:
                co = sum(m.teammates.get(c.key, 0.0) for m in chosen) / len(chosen)
                weights.append((1 - floor) * co + floor * c.usage)
            else:
                weights.append(c.usage)
        pick = rng.choices(cands, weights=weights)[0]
        chosen.append(pick)
        bases.add(pick.base)
        mega = mega or pick.is_mega
    return chosen


def sample_library_team(lib: SetLibrary, rng: random.Random, sweeps: int = 1) -> List[Dict[str, Any]]:
    """Six coherent sets: species by co-usage, each set a library particle, then `sweeps`
    passes re-drawing every set given what its teammates provide (Trick Room, weather...)."""
    species = pick_species(lib, rng)
    picks = [0] * 6
    sets: List[Optional[Dict[str, Any]]] = [None] * 6
    for sweep in range(sweeps + 1):
        for i, s in enumerate(species):
            ctx = _team_context(sets, lib.dex, i) if sweep else {}
            used = [x["item"] for j, x in enumerate(sets) if x is not None and j != i and x["item"]]
            picks[i] = _draw_particle(s, rng, used, ctx)
            sets[i] = _particle_set(s, picks[i], lib, rng)
    return [s for s in sets if s is not None]


def complete_sheet_team(team: Sequence[Dict[str, Any]], lib: SetLibrary, rng: random.Random) -> Optional[List[Dict]]:
    """A real team sheet (no Stat Points) as validator-ready sets, spreads drawn from its
    species' groups for its nature and moves. None if a member is not in the library."""
    out = []
    for m in team:
        forme = lib.dex.forme_for(m["species"], m["item"])
        s = lib.get(forme)
        if s is None:
            return None
        sp = _spread_for(s, m["nature"], m["moves"], lib.dex, rng, m["item"], m["ability"])
        # Cosmetic formes (Florges-Blue, Vivillon-Jungle) are valid for Showdown but unknown
        # to poke-env's Pokédex: use the species they belong to.
        species = m["species"] if to_id(m["species"]) in lib.dex.pokedex else lib.dex.name(m["species"])
        out.append({"species": species, "item": m["item"], "ability": m["ability"], "moves": list(m["moves"]),
                    "nature": m["nature"], "evs": dict(zip(STATS, sp))})
    return out


LIBRARY_MUTATIONS = ("set", "move", "item", "spread", "member")


def _swap_move(s: SpeciesLib, sset: Dict[str, Any], lib: SetLibrary, rng: random.Random) -> None:
    """Replace one move with one that fits the rest of the set (nature, item, other moves),
    drawn from the species' full movepool so tail moves come up too."""
    if not sset["moves"]:
        return
    k = rng.randrange(len(sset["moves"]))
    keep = [m for j, m in enumerate(sset["moves"]) if j != k]
    cands = [m for m in set(s.move_marginal) | set(lib.dex.learnset(s.key)) if m not in sset["moves"]]
    if not cands:
        return
    lifts = lib.lifts
    item = to_id(sset["item"]) or s.stone
    w = []
    for m in cands:
        cat = lib.dex.category(m)
        p = s.move_marginal.get(m, 0.0) + 0.002  # tail floor: every legal move can come up
        p *= lifts.move_nature(m, cat, sset["nature"]) * lifts.item_with_move(item, m, cat)
        for o in keep:
            p *= lifts.pair.get(m, {}).get(o, 1.0)
        w.append(p)
    sset["moves"][k] = rng.choices(cands, weights=w)[0]


def mutate_library_team(sets: Sequence[Dict[str, Any]], lib: SetLibrary, rng: random.Random,
                        n_ops: int = 2, ops: Sequence[str] = LIBRARY_MUTATIONS) -> List[Dict[str, Any]]:
    """Copy of a team with n_ops coherent edits. May be illegal (validate and retry)."""
    # Validated sets carry display names ("Close Combat"); compare everything as ids.
    team = [dict(s, moves=[to_id(m) for m in s["moves"]], item=to_id(s.get("item") or ""),
                 ability=to_id(s.get("ability") or ""), evs=dict(s.get("evs") or {})) for s in sets]
    for _ in range(n_ops):
        op = rng.choice(list(ops))
        i = rng.randrange(len(team))
        s = lib.get(lib.dex.forme_for(team[i]["species"], to_id(team[i].get("item") or "")))
        if op == "member" or s is None:
            others = [lib.get(lib.dex.forme_for(x["species"], to_id(x.get("item") or "")))
                      for j, x in enumerate(team) if j != i]
            others = [o for o in others if o is not None]
            new = pick_species(lib, rng, n=len(others) + 1, keep=others)[-1]
            used = [x["item"] for j, x in enumerate(team) if j != i and x.get("item")]
            team[i] = _particle_set(new, _draw_particle(new, rng, used, _team_context(team, lib.dex, i)), lib, rng)
        elif op == "set":
            used = [x["item"] for j, x in enumerate(team) if j != i and x.get("item")]
            team[i] = _particle_set(s, _draw_particle(s, rng, used, _team_context(team, lib.dex, i)), lib, rng)
        elif op == "move":
            _swap_move(s, team[i], lib, rng)
        elif op == "item" and not s.is_mega:
            used = {to_id(x.get("item") or "") for x in team}
            nature = team[i]["nature"]
            cats = [lib.dex.category(m) for m in team[i]["moves"]]
            items = Counter()
            for row_i in range(len(s.w)):
                items[s.sets[row_i][1]] += s.w[row_i]
            cands = [x for x in items if x and x not in used]
            if cands:
                w = [items[x] * lib.lifts.item_nature(x, nature)
                     * np.prod([lib.lifts.item_with_move(x, m, c) for m, c in zip(team[i]["moves"], cats)])
                     for x in cands]
                team[i]["item"] = rng.choices(cands, weights=w)[0]
        elif op == "spread":
            sp = _spread_for(s, team[i]["nature"], team[i]["moves"], lib.dex, rng, team[i]["item"],
                             team[i]["ability"])
            team[i]["evs"] = dict(zip(STATS, sp))
    return team


WEATHERS = ("sun", "rain", "sand", "snow")
SPEED_MODES = ("trickroom", "tailwind")
MAX_MEGAS = 2
SYNERGY_FLOOR = 1e-3  # co-usage floor inside the geometric mean
LOCKED_CORES = (frozenset({"tatsugiri", "dondozo"}),)  # pairs that only work together (Commander)


def _member_provides(sset: Dict[str, Any], dex: Dex) -> Dict[str, bool]:
    """What one set gives its team; a Mega stone holder counts its Mega forme's ability
    (Mega Froslass sets snow)."""
    forme = dex.forme_for(sset["species"], to_id(sset.get("item") or ""))
    ab = {to_id(sset.get("ability") or ""), *(dex.abilities(forme) if dex.is_mega(forme) else ())}
    return provides([to_id(m) for m in sset["moves"]], ab)


def replace_members(sets: Sequence[Dict[str, Any]], lib: SetLibrary, rng: random.Random,
                    k: Optional[int] = None, k_weights: Sequence[float] = (0.45, 0.35, 0.2)
                    ) -> Optional[List[Dict[str, Any]]]:
    """A real team with k (1-3) members replaced by Pokémon that fit the rest of it.

    One member at a time: the replacement species is drawn by its synergy with *every*
    remaining member (geometric mean of the library's teammate rates: chaos co-usage
    blended with sheet co-occurrence), and its set from its library particles, re-weighted
    by what the team provides (slow natures with Trick Room...). The team keeps its
    archetype: if the removed member was the only Trick Room, Tailwind or weather setter,
    the new set must set it too; and nothing may clash with the rest (a second weather,
    Trick Room on a Tailwind team or the reverse, one set bringing two weathers). Hard
    cores (Tatsugiri + Dondozo) are never broken up. Species and Item Clause, at most two
    Mega stones. The other members keep their real sets. None if no fitting replacement
    exists or a member isn't in the library. May be illegal: validate.
    """
    dex = lib.dex
    team = [dict(s, moves=[to_id(m) for m in s["moves"]], item=to_id(s.get("item") or ""),
                 ability=to_id(s.get("ability") or ""), evs=dict(s.get("evs") or {})) for s in sets]
    libs = [lib.get(dex.forme_for(s["species"], s["item"])) for s in team]
    if any(x is None for x in libs):
        return None
    k = k or rng.choices((1, 2, 3), weights=list(k_weights))[0]
    bases = [to_id(x.base) for x in libs]
    locked = {j for core in LOCKED_CORES if core <= set(bases) for j, b in enumerate(bases) if b in core}
    replaced: List[int] = []
    for i in rng.sample(range(len(team)), len(team)):
        if len(replaced) == k:
            break
        if i in locked:
            continue
        rest = [j for j in range(len(team)) if j != i]
        rest_prov = [_member_provides(team[j], dex) for j in rest]
        mine = _member_provides(team[i], dex)
        need = [f for f in (*SPEED_MODES, *WEATHERS) if mine[f] and not any(p[f] for p in rest_prov)]
        have = {f for p in rest_prov for f, on in p.items() if on}
        keep = have | set(need)  # what the team has, or must keep, after the swap
        banned = set()
        if keep & set(WEATHERS):
            banned |= set(WEATHERS) - keep
        if "trickroom" in keep and "tailwind" not in keep:
            banned.add("tailwind")
        if "tailwind" in keep and "trickroom" not in keep:
            banned.add("trickroom")
        if set(need) & banned:
            continue
        bases = {libs[j].base for j in rest}
        megas = sum(libs[j].is_mega for j in rest)
        used_items = {team[j]["item"] for j in rest if team[j]["item"]}
        context = {f: f in have for f in TEAM_FEATURES}
        cands, weights, particle_w = [], [], []
        for c in lib.species.values():
            if c.base in bases or c.base == libs[i].base or (c.is_mega and megas >= MAX_MEGAS):
                continue
            syn = math.exp(sum(math.log(libs[j].teammates.get(c.key, 0.0) + SYNERGY_FLOOR) for j in rest) / len(rest))
            if syn <= 2 * SYNERGY_FLOOR:
                continue
            w = c.w.copy()
            for f in need:
                w = w * c.provides[f]
            for f in banned:
                w = w * ~c.provides[f]
            # One set never brings two weathers, or both speed modes, that the team didn't have.
            w = w * (sum(c.provides[f].astype(int) for f in WEATHERS if f not in keep) <= 1)
            if not {"trickroom", "tailwind"} <= keep:
                w = w * ~(c.provides["trickroom"] & c.provides["tailwind"])
            for f, on in context.items():
                if on:
                    w = w * c.team_lift[f]
            if not c.is_mega and used_items:
                w = w * np.array([0.0 if to_id(c.sets[r][1]) in used_items else 1.0 for r in range(len(w))])
            if w.sum() <= 0:
                continue
            cands.append(c)
            weights.append(syn ** 2 * float(min(w.sum() / c.w.sum(), 1.0)) ** 0.5)
            particle_w.append(w)
        if not cands:
            continue
        pick = rng.choices(range(len(cands)), weights=weights)[0]
        c = cands[pick]
        row = int(rng.choices(range(len(particle_w[pick])), weights=particle_w[pick].tolist())[0])
        team[i] = _particle_set(c, row, lib, rng)
        libs[i] = c
        replaced.append(i)
    return team if replaced else None
