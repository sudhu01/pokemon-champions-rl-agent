"""Smogon usage statistics for the Champions VGC format, and what we build from them.

Source: the monthly "chaos" JSON files at https://www.smogon.com/stats/<month>/chaos/,
which Showdown publishes for every ladder format. For Reg M-C (November 2026) the 1500+
file covers about a million battles. Each species entry has weighted counts of its
abilities, items, moves, Stat Point spreads ("Nature:hp/atk/def/spa/spd/spe") and
teammates. Megas appear under their battle forme ("Metagross-Mega").

Three users:
  * `sample_usage_team`  draws whole teams (species picked by teammate co-usage, sets by
    each species' own distributions). These stand in for real teams: pokebase.app's team
    listings are disallowed in its robots.txt, so we don't scrape them.
  * `mutate_team`         perturbs an existing team (move / item / ability / spread / member).
  * `SetBelief`           the independent opponent-set belief: each part of a set on its
    own, updated only by revealed moves. Kept so checkpoints trained with it still
    evaluate as trained; new runs use the coherent `setlib.LibraryBelief` (`load_belief`
    with a library path), which also drives the coherent team generator.

All sampled or mutated teams must still pass Showdown's validator
(`showdown_tools/team_tools.js validate`, wrapped by `champions_rl.teams.validate_sets`).
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from champions_rl.config import DATA_DIR, DEX_DIR, FORMAT_ID

USAGE_DIR = DATA_DIR / "usage"
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
STATS_URL = "https://www.smogon.com/stats/{month}/chaos/{format_id}-{rating}.json"

# The opponent-set prior the battle model uses. Reg M-D stats (expected early January
# 2027) replace these M-C ones; a model trained with one prior should be evaluated with it.
BELIEF_MONTH = "2026-11"
BELIEF_FORMAT = "gen9championsvgc2026regmc"
BELIEF_RATING = 1500

# nature -> (raised stat, lowered stat); neutral natures are absent.
NATURES = {
    "Lonely": ("atk", "def"), "Brave": ("atk", "spe"), "Adamant": ("atk", "spa"), "Naughty": ("atk", "spd"),
    "Bold": ("def", "atk"), "Relaxed": ("def", "spe"), "Impish": ("def", "spa"), "Lax": ("def", "spd"),
    "Timid": ("spe", "atk"), "Hasty": ("spe", "def"), "Jolly": ("spe", "spa"), "Naive": ("spe", "spd"),
    "Modest": ("spa", "atk"), "Mild": ("spa", "def"), "Quiet": ("spa", "spe"), "Rash": ("spa", "spd"),
    "Calm": ("spd", "atk"), "Gentle": ("spd", "def"), "Sassy": ("spd", "spe"), "Careful": ("spd", "spa"),
}


def spread_stats(base: Dict[str, int], nature: str, sp: Dict[str, int]) -> Dict[str, float]:
    """Level-50 stats in Champions: base + 20 + Stat Points (HP: base + 75 + SP), times nature."""
    plus, minus = NATURES.get(nature, ("", ""))
    out = {"hp": float(base["hp"] + 75 + sp.get("hp", 0))}
    for s in STATS[1:]:
        mult = 1.1 if s == plus else 0.9 if s == minus else 1.0
        out[s] = float(int((base[s] + 20 + sp.get(s, 0)) * mult))
    return out


def to_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def fetch_usage(month: str, format_id: str = FORMAT_ID, rating: int = 1500,
                out_dir: Path = USAGE_DIR, force: bool = False) -> Path:
    """Download one chaos JSON (10-15 MB) unless it is already on disk."""
    out = out_dir / month / f"{format_id}-{rating}.json"
    if out.exists() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    url = STATS_URL.format(month=month, format_id=format_id, rating=rating)
    req = urllib.request.Request(url, headers={"User-Agent": "champions-rl/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        out.write_bytes(resp.read())
    return out


def _normalise(counts: Dict[str, float], min_share: float, drop: Iterable[str] = ()) -> Dict[str, float]:
    drop = set(drop)
    kept = {k: v for k, v in counts.items() if k and k not in drop and v > 0}
    total = sum(kept.values())
    if total <= 0:
        return {}
    kept = {k: v / total for k, v in kept.items() if v / total >= min_share}
    total = sum(kept.values())
    return {k: v / total for k, v in sorted(kept.items(), key=lambda kv: -kv[1])}


def _parse_spread(key: str) -> Optional[Tuple[str, Dict[str, int]]]:
    try:
        nature, values = key.split(":")
        nums = [int(x) for x in values.split("/")]
    except ValueError:
        return None
    if len(nums) != 6:
        return None
    return nature, dict(zip(STATS, nums))


@dataclass
class SpeciesUsage:
    name: str             # as Smogon writes it, e.g. "Metagross-Mega"
    base: str             # base species for Species Clause, e.g. "Metagross"
    is_mega: bool
    stone: str            # mega stone id for Mega formes, else ""
    usage: float          # share of teams that carry it
    abilities: Dict[str, float]  # ability id -> probability
    items: Dict[str, float]      # item id -> probability
    moves: Dict[str, float]      # move id -> probability the set has it (sums to ~4)
    spreads: List[Tuple[str, Dict[str, int], float]]  # (nature, Stat Points, probability)
    teammates: Dict[str, float] = field(default_factory=dict)  # name -> P(on team | self)


class UsageStats:
    def __init__(self, species: Dict[str, SpeciesUsage], info: Dict):
        self.species = species
        self.info = info
        self._by_id = {to_id(name): s for name, s in species.items()}

    def get(self, species: str) -> Optional[SpeciesUsage]:
        return self._by_id.get(to_id(species))

    @classmethod
    def load(cls, path: Path, dex_dir: Path = DEX_DIR, min_share: float = 0.01,
             min_usage: float = 0.001) -> "UsageStats":
        """Parse a chaos file, keeping only species legal in the format (from legal.json)
        and dropping options seen in fewer than `min_share` of a species' sets."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        legal = json.loads((dex_dir / "legal.json").read_text(encoding="utf-8"))
        pokedex = json.loads((dex_dir / "pokedex.json").read_text(encoding="utf-8"))
        legal_ids = {to_id(n): info for n, info in legal["species"].items()}
        legal_items = {to_id(i) for i in legal["items"]}

        species: Dict[str, SpeciesUsage] = {}
        for name, entry in raw["data"].items():
            sid = to_id(name)
            dex_entry = pokedex.get(sid, {})
            is_mega = dex_entry.get("forme", "").startswith("Mega")
            if is_mega:
                base_name = dex_entry.get("baseSpecies", name.split("-")[0])
                base_info = legal_ids.get(to_id(base_name))
                stone = to_id(dex_entry.get("requiredItem", ""))
                if base_info is None or stone not in {to_id(s) for s in base_info["megaStones"]}:
                    continue
                base = base_info["baseSpecies"]
            else:
                stone = ""
                info = legal_ids.get(sid)
                if info is None:
                    continue
                base = info["baseSpecies"]
            if entry["usage"] < min_usage:
                continue

            weight_total = sum(entry["Abilities"].values()) or 1.0
            moves = _normalise(entry["Moves"], min_share / 4)
            moves = {m: p * 4 for m, p in moves.items()}  # 4 moves per set
            spreads = []
            for key, p in _normalise(entry["Spreads"], min_share).items():
                parsed = _parse_spread(key)
                if parsed:
                    spreads.append((parsed[0], parsed[1], p))
            items = _normalise(entry["Items"], min_share, drop=("nothing",))
            if not is_mega:
                items = _normalise({k: v for k, v in items.items() if k in legal_items}, 0.0)
            species[name] = SpeciesUsage(
                name=name, base=base, is_mega=is_mega, stone=stone if is_mega else "", usage=entry["usage"],
                abilities=_normalise(entry["Abilities"], min_share),
                items=items, moves=moves, spreads=spreads,
                teammates={t: v / weight_total for t, v in entry["Teammates"].items() if v > 0},
            )
        return cls(species, raw.get("info", {}))


# --------------------------------------------------------------------------- sampling

def _weighted(rng: random.Random, dist: Dict[str, float], exclude: Iterable[str] = ()) -> Optional[str]:
    exclude = set(exclude)
    keys = [k for k in dist if k not in exclude]
    if not keys:
        return None
    return rng.choices(keys, weights=[dist[k] for k in keys])[0]


def sample_set(sp: SpeciesUsage, rng: random.Random, used_items: Iterable[str] = ()) -> Dict:
    """One set for `sp` from its usage distributions. Item Clause is respected via used_items."""
    moves: List[str] = []
    pool = dict(sp.moves)
    while len(moves) < 4 and pool:
        m = _weighted(rng, pool)
        moves.append(m)
        del pool[m]
    nature, evs, _ = rng.choices(sp.spreads, weights=[p for *_, p in sp.spreads])[0] \
        if sp.spreads else ("Serious", {"hp": 32, "atk": 0, "def": 2, "spa": 0, "spd": 32, "spe": 0}, 1.0)
    item = "" if sp.is_mega else (_weighted(rng, sp.items, exclude=used_items) or "")
    return {
        "species": sp.name,  # team_tools.js turns a Mega forme into base + stone
        "item": item,
        "ability": _weighted(rng, sp.abilities) or "",
        "moves": moves,
        "nature": nature,
        "evs": dict(evs),
    }


def sample_usage_team(stats: UsageStats, rng: random.Random, temperature: float = 1.0,
                      floor: float = 0.05) -> List[Dict]:
    """Six sets. The first species is drawn by usage; each next one by the mean
    P(candidate on team | chosen member) over the members so far, mixed with a small
    `floor` share of plain usage so rarer cores still appear. At most one Mega; Species
    Clause on base species. temperature < 1 sharpens towards the common cores."""
    chosen: List[SpeciesUsage] = []
    bases, mega = set(), False
    cands = list(stats.species.values())
    while len(chosen) < 6:
        weights = []
        for c in cands:
            if c.base in bases or (c.is_mega and mega):
                weights.append(0.0)
                continue
            if chosen:
                co = sum(m.teammates.get(c.name, 0.0) for m in chosen) / len(chosen)
                w = (1 - floor) * co + floor * c.usage
            else:
                w = c.usage
            weights.append(max(w, 0.0) ** (1.0 / temperature))
        if sum(weights) <= 0:
            raise RuntimeError("ran out of candidate species")
        pick = rng.choices(cands, weights=weights)[0]
        chosen.append(pick)
        bases.add(pick.base)
        mega = mega or pick.is_mega
    used_items: List[str] = []
    sets = []
    for sp in chosen:
        s = sample_set(sp, rng, used_items)
        if s["item"]:
            used_items.append(s["item"])
        sets.append(s)
    return sets


# --------------------------------------------------------------------------- mutation

MUTATIONS = ("move", "item", "ability", "spread", "member")


def usage_entry_for_set(stats: UsageStats, s: Dict) -> Optional[SpeciesUsage]:
    """The usage entry describing set `s`: its Mega forme's entry when it holds that stone."""
    own = stats.get(s["species"])
    item = to_id(s.get("item") or "")
    if item and (own is None or not own.is_mega):
        for sp in stats.species.values():
            if sp.is_mega and sp.stone == item and (own is None or sp.base == own.base):
                return sp
    return own


def mutate_team(sets: Sequence[Dict], stats: UsageStats, rng: random.Random,
                n_ops: int = 1, ops: Sequence[str] = MUTATIONS) -> List[Dict]:
    """Copy of `sets` with n_ops random usage-guided edits. The result may be illegal
    (e.g. a duplicated item); validate it and retry on failure."""
    team = [dict(s, moves=list(s["moves"]), evs=dict(s.get("evs") or {})) for s in sets]
    for _ in range(n_ops):
        op = rng.choice(list(ops))
        i = rng.randrange(len(team))
        s = team[i]
        sp = usage_entry_for_set(stats, s)
        if op == "member" or sp is None:
            others = [x for j, x in enumerate(team) if j != i]
            bases = {e.base for e in (usage_entry_for_set(stats, x) for x in others) if e}
            has_mega = any((e := usage_entry_for_set(stats, x)) and e.is_mega for x in others)
            cands = [c for c in stats.species.values()
                     if c.base not in bases and not (c.is_mega and has_mega)]
            mates = [usage_entry_for_set(stats, x) for x in others]
            weights = [sum(m.teammates.get(c.name, 0.0) for m in mates if m) + 0.05 * c.usage
                       for c in cands]
            new_sp = rng.choices(cands, weights=weights)[0]
            used = [to_id(x.get("item", "")) for x in others]
            team[i] = sample_set(new_sp, rng, used)
        elif op == "move" and sp.moves:
            have = {to_id(m) for m in s["moves"]}
            new = _weighted(rng, sp.moves, exclude=have)
            if new and s["moves"]:
                s["moves"][rng.randrange(len(s["moves"]))] = new
        elif op == "item" and sp.items and not sp.is_mega:
            used = {to_id(x.get("item", "")) for x in team}
            new = _weighted(rng, sp.items, exclude=used)
            if new:
                s["item"] = new
        elif op == "ability" and sp.abilities:
            new = _weighted(rng, sp.abilities, exclude={to_id(s.get("ability", ""))})
            if new:
                s["ability"] = new
        elif op == "spread" and sp.spreads:
            nature, evs, _ = rng.choices(sp.spreads, weights=[p for *_, p in sp.spreads])[0]
            s["nature"], s["evs"] = nature, dict(evs)
    return team


# --------------------------------------------------------------------------- belief

@dataclass
class SetPosterior:
    moves: Dict[str, float]      # move id -> P(the Pokémon has it); revealed moves are 1.0
    items: Dict[str, float]
    abilities: Dict[str, float]
    spreads: List[Tuple[str, Dict[str, int], float]]
    # Filled by setlib.LibraryBelief (the coherent belief); empty for the independent one.
    natures: Dict[str, float] = field(default_factory=dict)
    stats: Optional[Dict[str, float]] = None  # expected level-50 stats given the evidence
    sets: List[Tuple[Tuple[str, ...], float]] = field(default_factory=list)  # likeliest whole movesets


class SetBelief:
    """Opponent-set prior from usage, conditioned on what has been revealed.

    Moves are treated as independent draws without replacement (the chaos files only
    hold marginals, not joint sets): after r moves are revealed, the remaining 4 - r
    slots are spread over the unrevealed moves in proportion to their usage, capped at
    probability 1. A revealed item or ability collapses that distribution; a consumed or
    knocked-off item is passed as the item it was."""

    def __init__(self, stats: UsageStats):
        self.stats = stats
        self._cache: Dict[tuple, Optional[SetPosterior]] = {}
        self._stats_cache: Dict[str, Optional[Dict[str, float]]] = {}

    def posterior(self, species: str, revealed_moves: Iterable[str] = (),
                  item: Optional[str] = None, ability: Optional[str] = None) -> Optional[SetPosterior]:
        """Cached: callers must not modify the result."""
        revealed = frozenset(to_id(m) for m in revealed_moves)
        key = (species, revealed, item, ability)
        if key in self._cache:
            return self._cache[key]
        if len(self._cache) > 200_000:
            self._cache.clear()
        post = self._cache[key] = self._posterior(species, revealed, item, ability)
        return post

    def expected_stats(self, species: str, base: Dict[str, int]) -> Optional[Dict[str, float]]:
        """Stats averaged over the species' usage spreads (None without usage data)."""
        if species in self._stats_cache:
            return self._stats_cache[species]
        sp = self.stats.get(species)
        out = None
        if sp is not None and sp.spreads and base:
            total = sum(p for *_, p in sp.spreads)
            out = {s: 0.0 for s in STATS}
            for nature, evs, p in sp.spreads:
                for s, v in spread_stats(base, nature, evs).items():
                    out[s] += v * p / total
        self._stats_cache[species] = out
        return out

    def _posterior(self, species: str, revealed: frozenset, item: Optional[str],
                   ability: Optional[str]) -> Optional[SetPosterior]:
        sp = self.stats.get(species)
        if sp is None:
            return None
        slots = max(4 - len(revealed), 0)
        rest = {m: p for m, p in sp.moves.items() if m not in revealed}
        moves = {m: 1.0 for m in revealed}
        moves.update(_cap_to_total(rest, float(slots)))
        items = {to_id(item): 1.0} if item else dict(sp.items)
        abilities = {to_id(ability): 1.0} if ability else dict(sp.abilities)
        return SetPosterior(moves=moves, items=items, abilities=abilities, spreads=list(sp.spreads))


def load_belief(month: str = BELIEF_MONTH, format_id: str = BELIEF_FORMAT, rating: int = BELIEF_RATING,
                library: Optional[str] = None, download: bool = True):
    """The opponent-set belief. With `library` (a set-library JSON, see setlib.py) it is
    the coherent `setlib.LibraryBelief`; without, the independent `SetBelief` from one
    chaos file (downloaded once if missing), which older checkpoints were trained with."""
    if library:
        from champions_rl.setlib import load_library_belief  # setlib imports this module

        return load_library_belief(Path(library))
    path = USAGE_DIR / month / f"{format_id}-{rating}.json"
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path = fetch_usage(month, format_id, rating)
    return SetBelief(UsageStats.load(path))


def _cap_to_total(weights: Dict[str, float], total: float) -> Dict[str, float]:
    """Scale weights to sum to `total` with each value capped at 1 (water-filling)."""
    out: Dict[str, float] = {}
    free = dict(weights)
    left = total
    while free and left > 1e-9:
        s = sum(free.values())
        if s <= 0:
            break
        scale = left / s
        over = {k for k, v in free.items() if v * scale >= 1.0}
        if not over:
            out.update({k: v * scale for k, v in free.items()})
            return out
        for k in over:
            out[k] = 1.0
            left -= 1.0
            del free[k]
    out.update({k: 0.0 for k in free})
    return out
