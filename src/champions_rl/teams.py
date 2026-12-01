"""Team pool for self-play: each battle draws a fresh 6-Pokémon team.

For now the pool holds randomly generated legal teams (showdown_tools/random_team.js).
Real tournament/ladder teams and mutated copies of them will be added as further sources.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path
from typing import List, Optional

from poke_env.teambuilder import Teambuilder

from champions_rl.config import FORMAT_ID, SHOWDOWN_TOOLS_DIR, TEAMS_DIR


def load_packed_teams(path: Path) -> List[str]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["packed"] for line in f if line.strip()]


def generate_random_teams(
    n: int, seed: int, out: Optional[Path] = None, format_id: str = FORMAT_ID
) -> Path:
    """Generate n validated random teams via Showdown and write them as JSONL."""
    out = out or TEAMS_DIR / f"random_{format_id}_{seed}.jsonl"
    subprocess.run(
        [
            "node", str(SHOWDOWN_TOOLS_DIR / "random_team.js"),
            "--format", format_id, "--n", str(n), "--seed", str(seed), "--out", str(out),
        ],
        check=True,
    )
    return out


class TeamPool(Teambuilder):
    """Hands poke-env a random team from the pool every time a battle starts."""

    def __init__(self, packed_teams: List[str], seed: Optional[int] = None):
        if not packed_teams:
            raise ValueError("TeamPool needs at least one team")
        self.teams = packed_teams
        self._rng = random.Random(seed)

    @classmethod
    def from_file(cls, path: Path, seed: Optional[int] = None) -> "TeamPool":
        return cls(load_packed_teams(path), seed=seed)

    def yield_team(self) -> str:
        return self._rng.choice(self.teams)
