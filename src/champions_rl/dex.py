"""Make poke-env use Champions game data instead of its bundled Scarlet/Violet data.

poke-env picks its data by generation (every Champions format is "gen9..."), and its
bundled gen 9 files lack Champions-only content (new Megas such as Garchomp-Mega-Z,
~35 changed moves, Stat Point rules). We export the data straight from Showdown's
`champions` mod (showdown_tools/export_dex.js) and register it as poke-env's gen 9 data.

Call `install_champions_dex()` once, before any battle objects are created.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

from poke_env.data import GenData

from champions_rl.config import DEX_DIR, FORMAT_ID

_GEN = 9


class ChampionsGenData(GenData):
    """GenData that reads from an exported Showdown mod instead of poke-env's static files."""

    __slots__ = ("dex_dir",)

    def __init__(self, dex_dir: Path):
        self.dex_dir = dex_dir
        super().__init__(_GEN)

    def _load(self, name: str) -> Dict[str, Any]:
        path = self.dex_dir / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run: node showdown_tools/export_dex.js --format {FORMAT_ID}"
            )
        with path.open(encoding="utf-8") as f:
            return json.load(f)

    def load_moves(self, gen: int) -> Dict[str, Any]:
        return self._load("moves")

    def load_learnset(self) -> Dict[str, Dict[str, Any]]:
        return self._load("learnsets")

    def load_pokedex(self, gen: int) -> Dict[str, Any]:
        dex = self._load("pokedex")
        # Same post-processing poke-env applies to its own pokedex.
        for name, value in dex.items():
            if "baseSpecies" in value:
                value["species"] = value["baseSpecies"]
            else:
                value["baseSpecies"] = name
        return dex

    def load_type_chart(self, gen: int) -> Dict[str, Dict[str, float]]:
        raw = self._load("typechart")
        types = [t.upper() for t in raw]
        chart = {t1: {t2: 1.0 for t2 in types} for t1 in types}
        multiplier = {0: 1.0, 1: 2.0, 2: 0.5, 3: 0.0}
        for defending, data in raw.items():
            for attacking, code in data["damageTaken"].items():
                if attacking.upper() in types:
                    chart[defending.upper()][attacking.upper()] = multiplier[code]
        return chart


def install_champions_dex(dex_dir: Path = DEX_DIR) -> ChampionsGenData:
    """Register Champions data as poke-env's gen 9 data. Safe to call more than once."""
    existing = GenData._gen_data_per_gen.get(_GEN)
    if isinstance(existing, ChampionsGenData):
        return existing
    # GenData refuses to build a generation that is already cached, so drop poke-env's own.
    GenData._gen_data_per_gen.pop(_GEN, None)
    data = ChampionsGenData(dex_dir)
    GenData._gen_data_per_gen[_GEN] = data
    return data


@lru_cache(maxsize=1)
def legal_data(dex_dir: Path = DEX_DIR) -> Dict[str, Any]:
    """Legal species/abilities/moves/items for the configured format (from export_dex.js)."""
    with (dex_dir / "legal.json").open(encoding="utf-8") as f:
        return json.load(f)
