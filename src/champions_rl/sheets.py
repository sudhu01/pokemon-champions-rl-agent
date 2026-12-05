"""Real team sheets from public Showdown replays.

The Champions Bo3 formats (`gen9championsvgc2026reg*bo3`) force Open Team Sheets: at turn
0 the log has one `|showteam|<side>|<packed team>` line per player with every Pokémon's
species, item, ability, four moves and nature (no Stat Points). That is a complete set
except for the spread, which the usage stats supply per nature (see setlib.py).

Replays come from replay.pokemonshowdown.com: `search.json?format=<id>&before=<time>`
lists 51 per page, newest first, and `<id>.json` holds the log. The site has no
robots.txt. A Bo3 series repeats the same two teams, so only one game per series is
fetched, and a player who brings the same team to several series counts once. Player
names are not stored; a short hash is kept for that de-duplication only.

Output: data/sheets/<format>.jsonl, one {"id", "uploadtime", "rating", "player", "team"}
per (player, team), team = [{"species", "item", "ability", "moves", "nature"}].
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from champions_rl.config import DATA_DIR

SHEETS_DIR = DATA_DIR / "sheets"
REPLAY_URL = "https://replay.pokemonshowdown.com"
USER_AGENT = "champions-rl/0.1"


def to_id(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def parse_packed_team(packed: str) -> List[Dict]:
    """Showdown's packed team format: name|species|item|ability|moves|nature|evs|gender|..."""
    team = []
    for chunk in packed.split("]"):
        f = chunk.split("|")
        if len(f) < 6 or not (f[0] or f[1]):
            continue
        team.append({
            "species": f[1] or f[0],
            "item": to_id(f[2]),
            "ability": to_id(f[3]),
            "moves": [to_id(m) for m in f[4].split(",") if m],
            "nature": f[5] or "Serious",
        })
    return team


def sheets_from_log(log: str) -> Dict[str, List[Dict]]:
    """side ("p1"/"p2") -> team, from a replay log's showteam lines."""
    out = {}
    for line in log.split("\n"):
        if line.startswith("|showteam|"):
            _, _, side, packed = line.split("|", 3)
            team = parse_packed_team(packed)
            if team:
                out[side] = team
    return out


def players_from_log(log: str) -> Dict[str, str]:
    out = {}
    for line in log.split("\n"):
        if line.startswith("|player|"):
            parts = line.split("|")
            if len(parts) > 3 and parts[3]:
                out[parts[2]] = parts[3]
    return out


def _get(url: str, timeout: float = 30.0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def search(format_id: str, sleep: float = 0.5, max_pages: Optional[int] = None) -> Iterator[Dict]:
    """Replay listings for a format, newest first."""
    before = None
    pages = 0
    while max_pages is None or pages < max_pages:
        url = f"{REPLAY_URL}/search.json?format={format_id}" + (f"&before={before}" if before else "")
        rows = _get(url)
        pages += 1
        yield from rows[:50]
        if len(rows) < 51:
            return
        before = rows[49]["uploadtime"]
        time.sleep(sleep)


def _hash(name: str) -> str:
    return hashlib.sha1(to_id(name).encode()).hexdigest()[:12]


def scrape(format_id: str, out: Path, max_series: int = 5000, sleep: float = 0.4,
           series_window: int = 3 * 3600, log=print) -> int:
    """Append new (player, team) sheets for `format_id` to `out` (resumable)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    seen_ids, seen_teams = set(), set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            seen_ids.add(r["id"])
            seen_teams.add((r["player"], json.dumps(r["team"], sort_keys=True)))
    recent: Dict[tuple, int] = {}  # player pair -> upload time of the game fetched for it
    fetched = added = series = 0
    with out.open("a", encoding="utf-8") as f:
        for row in search(format_id, sleep=sleep):
            if series >= max_series:
                break
            pair = tuple(sorted(row.get("players") or ()))
            t = row["uploadtime"]
            if pair in recent and abs(recent[pair] - t) < series_window:
                continue  # another game of a series already fetched: same teams
            recent[pair] = t
            series += 1
            if row["id"] in seen_ids:
                continue
            try:
                d = _get(f"{REPLAY_URL}/{row['id']}.json")
            except Exception as e:  # one bad replay must not stop the scrape
                log(f"  skip {row['id']}: {e}")
                time.sleep(sleep)
                continue
            fetched += 1
            names = players_from_log(d.get("log", ""))
            for side, team in sheets_from_log(d.get("log", "")).items():
                player = _hash(names.get(side, side + row["id"]))
                key = (player, json.dumps(team, sort_keys=True))
                if key in seen_teams:
                    continue
                seen_teams.add(key)
                f.write(json.dumps({"id": row["id"], "uploadtime": t, "rating": d.get("rating"),
                                    "player": player, "team": team}) + "\n")
                added += 1
            if fetched % 100 == 0:
                f.flush()
                log(f"  {format_id}: {series} series, {fetched} fetched, {added} new sheets")
            time.sleep(sleep)
    log(f"{format_id}: {series} series, {fetched} fetched, {added} new sheets -> {out}")
    return added


def load_sheets(format_ids, sheets_dir: Path = SHEETS_DIR) -> List[Dict]:
    """All stored sheets for the given formats (missing files are skipped)."""
    out = []
    for fmt in ([format_ids] if isinstance(format_ids, str) else format_ids):
        path = sheets_dir / f"{fmt}.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                r["format"] = fmt
                out.append(r)
    return out
