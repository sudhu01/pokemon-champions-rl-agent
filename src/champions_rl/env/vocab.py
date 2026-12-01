"""Integer ids for species, moves, items and abilities, and static per-id feature tables.

Everything comes from the Showdown dex export (data/dex/<format>/). Ids are assigned in
sorted key order, so the same export always gives the same ids. Id 0 means unknown (or
padding). For items, id 1 means "no item" (none held, or it was consumed/knocked off).

The observation encoder emits only ids plus battle-state numbers. Static facts about an
id (types, base stats, a move's power and target) live in the tables built here, which
the network looks up, so they cost nothing per decision.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from champions_rl.config import DEX_DIR

UNKNOWN = 0
NO_ITEM = 1

TYPES = ("bug", "dark", "dragon", "electric", "fairy", "fighting", "fire", "flying", "ghost",
         "grass", "ground", "ice", "normal", "poison", "psychic", "rock", "steel", "water")
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
MOVE_TARGETS = ("normal", "self", "allAdjacentFoes", "adjacentFoe", "any", "all", "allAdjacent",
                "allySide", "randomNormal", "adjacentAlly", "allies", "scripted", "foeSide",
                "adjacentAllyOrSelf", "allyTeam")
MOVE_FLAGS = ("contact", "sound", "punch", "bite", "slicing", "pulse", "bullet", "wind", "powder",
              "dance", "heal", "charge", "recharge", "protect", "reflectable", "bypasssub")
_NUMBERED_MOVE = re.compile(r"^(return|frustration)\d+$")


def _load(dex_dir: Path, name: str) -> Dict[str, Any]:
    with (dex_dir / f"{name}.json").open(encoding="utf-8") as f:
        return json.load(f)


@dataclass
class Vocab:
    species: Dict[str, int]
    moves: Dict[str, int]
    items: Dict[str, int]
    abilities: Dict[str, int]
    mega_stones: Dict[str, str]  # item id -> species id it Mega Evolves
    fingerprint: str  # changes whenever any id assignment changes; store it with checkpoints

    @classmethod
    def from_dex(cls, dex_dir: Path = DEX_DIR) -> "Vocab":
        species = sorted(_load(dex_dir, "pokedex"))
        moves = sorted(_load(dex_dir, "moves"))
        items_raw = _load(dex_dir, "items")
        abilities = sorted(_load(dex_dir, "abilities"))
        mega_stones = {}
        for item_id, item in items_raw.items():
            for base in (item.get("megaStone") or {}):
                mega_stones[item_id] = _to_id(base)
        vocab = cls(
            species={k: i + 1 for i, k in enumerate(species)},
            moves={k: i + 1 for i, k in enumerate(moves)},
            items={k: i + 2 for i, k in enumerate(sorted(items_raw))},
            abilities={k: i + 1 for i, k in enumerate(abilities)},
            mega_stones=mega_stones,
            fingerprint="",
        )
        digest = hashlib.sha256()
        for table in (species, moves, sorted(items_raw), abilities):
            digest.update("\n".join(table).encode())
        vocab.fingerprint = digest.hexdigest()[:16]
        return vocab

    @property
    def sizes(self) -> Dict[str, int]:
        """Embedding table sizes (largest id + 1)."""
        return {
            "species": len(self.species) + 1,
            "moves": len(self.moves) + 1,
            "items": len(self.items) + 2,
            "abilities": len(self.abilities) + 1,
        }

    def move_id(self, move: str) -> int:
        """Request move ids carry extras ("return102", "hiddenpowerfire60")."""
        idx = self.moves.get(move)
        if idx is not None:
            return idx
        if move.startswith("hiddenpower"):
            return self.moves.get("hiddenpower", UNKNOWN)
        m = _NUMBERED_MOVE.match(move)
        return self.moves.get(m.group(1), UNKNOWN) if m else UNKNOWN

    def item_id(self, item: str | None) -> int:
        """poke-env: "unknown_item" (or None) when not revealed, "" when it has none."""
        if item is None or item == "unknown_item":
            return UNKNOWN
        if item == "":
            return NO_ITEM
        return self.items.get(item, UNKNOWN)


def _to_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


@lru_cache(maxsize=4)
def default_vocab(dex_dir: Path = DEX_DIR) -> Vocab:
    return Vocab.from_dex(dex_dir)


# --- static tables --------------------------------------------------------------------

SPECIES_FEATURES = len(TYPES) + len(STATS) + 4  # types, base stats, BST, log weight, is Mega, can Mega
MOVE_FEATURES = len(TYPES) + 3 + 6 + len(MOVE_TARGETS) + len(MOVE_FLAGS) + 12


def build_static_tables(vocab: Vocab, dex_dir: Path = DEX_DIR) -> Dict[str, np.ndarray]:
    """Per-id feature tables: {"species": [n_species, SPECIES_FEATURES], "moves": [...]}."""
    pokedex = _load(dex_dir, "pokedex")
    moves = _load(dex_dir, "moves")
    can_mega = set(vocab.mega_stones.values())

    species = np.zeros((vocab.sizes["species"], SPECIES_FEATURES), dtype=np.float32)
    for key, idx in vocab.species.items():
        entry = pokedex[key]
        row = species[idx]
        for t in entry.get("types", []):
            if t.lower() in TYPE_INDEX:
                row[TYPE_INDEX[t.lower()]] = 1
        base = entry.get("baseStats", {})
        o = len(TYPES)
        for k, stat in enumerate(STATS):
            row[o + k] = base.get(stat, 0) / 255
        o += len(STATS)
        row[o] = sum(base.values()) / 720
        row[o + 1] = np.log1p(entry.get("weightkg", 0)) / 7
        row[o + 2] = "Mega" in (entry.get("forme") or "")
        row[o + 3] = key in can_mega

    move_table = np.zeros((vocab.sizes["moves"], MOVE_FEATURES), dtype=np.float32)
    for key, idx in vocab.moves.items():
        move_table[idx] = _move_features(moves[key])
    return {"species": species, "moves": move_table}


def _move_features(move: Dict[str, Any]) -> List[float]:
    row = [0.0] * MOVE_FEATURES
    t = (move.get("type") or "").lower()
    if t in TYPE_INDEX:
        row[TYPE_INDEX[t]] = 1
    o = len(TYPES)
    row[o + ("Physical", "Special", "Status").index(move.get("category", "Status"))] = 1
    o += 3
    acc = move.get("accuracy", True)
    row[o] = min(move.get("basePower", 0), 250) / 150
    row[o + 1] = 1.0 if acc is True else acc / 100
    row[o + 2] = float(acc is True)  # never misses
    row[o + 3] = move.get("priority", 0) / 5
    row[o + 4] = move.get("pp", 0) / 40
    row[o + 5] = move.get("critRatio", 1) - 1
    o += 6
    target = move.get("target", "normal")
    if target in MOVE_TARGETS:
        row[o + MOVE_TARGETS.index(target)] = 1
    o += len(MOVE_TARGETS)
    flags = move.get("flags", {})
    for k, flag in enumerate(MOVE_FLAGS):
        row[o + k] = float(flag in flags)
    o += len(MOVE_FLAGS)
    secondary = move.get("secondary") or (move.get("secondaries") or [None])[0] or {}
    boosts = move.get("boosts") or {}
    self_boosts = (move.get("self") or {}).get("boosts") or move.get("selfBoost", {}).get("boosts") or {}
    extras = [
        float(bool(move.get("multihit"))),
        float(bool(move.get("drain"))),
        float(bool(move.get("recoil") or move.get("mindBlownRecoil") or move.get("hasCrashDamage"))),
        float(bool(move.get("heal") or flags.get("heal"))),
        secondary.get("chance", 0) / 100,
        float(secondary.get("volatileStatus") == "flinch"),
        float(bool(move.get("status") or secondary.get("status"))),
        sum(boosts.values()) / 4 if boosts else 0.0,
        sum(self_boosts.values()) / 4 if self_boosts else 0.0,
        float(bool(move.get("stallingMove"))),  # Protect, Detect, Wide Guard...
        float(bool(move.get("selfSwitch"))),  # U-turn, Parting Shot...
        float(bool(move.get("weather") or move.get("terrain") or move.get("pseudoWeather")
                   or move.get("sideCondition"))),
    ]
    row[o:o + len(extras)] = extras
    return row
