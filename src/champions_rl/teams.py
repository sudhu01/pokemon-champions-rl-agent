"""Team pool for self-play: each battle draws a fresh 6-Pokémon team.

Sources (each JSONL line is {"packed", "export", "source"}):
  * "usage":  teams sampled from Smogon ladder usage stats (champions_rl.usage),
  * "paste":  real teams imported from Showdown export / pokepaste text files,
  * "mutant": usage-guided mutations of the above,
  * "random": random legal teams (showdown_tools/random_team.js).
Everything is checked by Showdown's own validator before it enters a pool.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from poke_env.teambuilder import Teambuilder

from champions_rl.config import FORMAT_ID, SHOWDOWN_TOOLS_DIR, TEAMS_DIR


def load_team_records(path: Path) -> List[Dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_packed_teams(path: Path) -> List[str]:
    return [r["packed"] for r in load_team_records(path)]


def write_team_records(records: Iterable[Dict], path: Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _team_tools(args: Sequence[str], stdin: str = "", format_id: str = FORMAT_ID) -> List[Dict]:
    proc = subprocess.run(
        ["node", str(SHOWDOWN_TOOLS_DIR / "team_tools.js"), *args, "--format", format_id],
        input=stdin, capture_output=True, text=True, encoding="utf-8", check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def validate_sets(teams: Sequence[Sequence[Dict]], format_id: str = FORMAT_ID) -> List[Dict]:
    """Validate raw set dicts (names or ids; Mega formes allowed) with Showdown.
    Returns one result per team: {"ok", "problems", "packed", "export", "sets"}."""
    lines = "".join(json.dumps({"id": i, "sets": list(t)}) + "\n" for i, t in enumerate(teams))
    results = _team_tools(["validate"], stdin=lines, format_id=format_id)
    results.sort(key=lambda r: r["id"])
    return results


def import_pastes(paths: Sequence[Path], format_id: str = FORMAT_ID) -> List[Dict]:
    """Parse and validate Showdown export / pokepaste text files (one or many teams each)."""
    if not paths:
        return []
    return _team_tools(["import", *map(str, paths)], format_id=format_id)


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

        self._groups: Optional[List[List[str]]] = None
        self._weights: Optional[List[float]] = None

    @classmethod
    def from_file(cls, path: Path, seed: Optional[int] = None,
                  source_weights: Optional[Dict[str, float]] = None) -> "TeamPool":
        """source_weights (e.g. {"usage": 0.5, "mutant": 0.35, "random": 0.15}) sets how
        often each source is drawn; without it every team is equally likely."""
        records = load_team_records(path)
        pool = cls([r["packed"] for r in records], seed=seed)
        if source_weights:
            groups: Dict[str, List[str]] = {}
            for r in records:
                groups.setdefault(r.get("source", "random"), []).append(r["packed"])
            names = [s for s in source_weights if groups.get(s) and source_weights[s] > 0]
            if not names:
                raise ValueError(f"no teams for sources {list(source_weights)}")
            pool._groups = [groups[s] for s in names]
            pool._weights = [source_weights[s] for s in names]
        return pool

    def sample(self) -> str:
        if self._groups is None:
            return self._rng.choice(self.teams)
        group = self._rng.choices(self._groups, weights=self._weights)[0]
        return self._rng.choice(group)

    def yield_team(self) -> str:
        return self.sample()
