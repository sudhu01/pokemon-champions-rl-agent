"""Team pool from real data: usage stats, sampling, mutation, paste import, set belief.

Needs the Smogon chaos file (fetched by scripts/build_team_pool.py, or
`champions_rl.usage.fetch_usage("2026-11")`) and a Showdown build; skipped otherwise.
"""

from __future__ import annotations

import random

import pytest

from champions_rl.config import DEX_DIR, FORMAT_ID, SHOWDOWN_DIR
from champions_rl.teams import TeamPool, import_pastes, validate_sets, write_team_records
from champions_rl.usage import (USAGE_DIR, SetBelief, UsageStats, _cap_to_total, mutate_team,
                                sample_usage_team, to_id, usage_entry_for_set)

# Latest published stats (M-C, used as the prior until M-D stats exist).
USAGE_FILE = USAGE_DIR / "2026-11" / "gen9championsvgc2026regmc-1500.json"
needs_data = pytest.mark.skipif(
    not USAGE_FILE.exists() or not (DEX_DIR / "legal.json").exists()
    or not (SHOWDOWN_DIR / "dist" / "sim").exists(),
    reason="usage stats, dex export or Showdown build missing",
)

PASTE = """=== [gen9championsvgc2026regmd] test ===

Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 32 HP / 2 Atk / 32 SpD
Careful Nature
- Fake Out
- Parting Shot
- Flare Blitz
- Protect

Sneasler @ White Herb
Ability: Unburden
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Close Combat
- Dire Claw
- Protect
- Fake Out

Garchomp @ Choice Scarf
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Rock Slide
- Stomping Tantrum

Metagross @ Metagrossite
Ability: Clear Body
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Iron Head
- Protect
- Zen Headbutt
- Bullet Punch

Pelipper @ Damp Rock
Ability: Drizzle
Level: 50
EVs: 32 HP / 2 SpA / 32 SpD
Calm Nature
- Hurricane
- Weather Ball
- Tailwind
- Protect

Rillaboom @ Miracle Seed
Ability: Grassy Surge
Level: 50
EVs: 32 HP / 32 Atk / 2 Spe
Adamant Nature
- Fake Out
- Grassy Glide
- Wood Hammer
- U-turn

=== [gen9championsvgc2026regmd] broken ===

Incineroar @ Sitrus Berry
Ability: Intimidate
- Fake Out
"""


@pytest.fixture(scope="module")
def stats() -> UsageStats:
    return UsageStats.load(USAGE_FILE)


def test_cap_to_total():
    out = _cap_to_total({"a": 10.0, "b": 1.0, "c": 1.0}, 2.0)
    assert out["a"] == 1.0 and abs(out["b"] - 0.5) < 1e-9 and abs(sum(out.values()) - 2.0) < 1e-9


@needs_data
def test_usage_load(stats):
    assert len(stats.species) > 150
    inc = stats.get("Incineroar")
    assert inc is not None and not inc.is_mega
    assert abs(sum(inc.items.values()) - 1) < 1e-6 and abs(sum(inc.moves.values()) - 4) < 1e-6
    megas = [s for s in stats.species.values() if s.is_mega]
    assert megas and all(s.stone and not s.items or s.stone for s in megas)
    # Mega stones never show up as a non-Mega set's item.
    stones = {s.stone for s in megas}
    assert not any(set(s.items) & stones for s in stats.species.values() if not s.is_mega)


@needs_data
def test_sampled_and_mutated_teams_validate(stats):
    rng = random.Random(0)
    teams = [sample_usage_team(stats, rng) for _ in range(40)]
    for t in teams:
        bases = [stats.get(s["species"]).base for s in t]
        assert len(set(bases)) == 6
        assert sum(stats.get(s["species"]).is_mega for s in t) <= 1
    res = validate_sets(teams)
    ok = [r for r in res if r["ok"]]
    assert len(ok) >= 38, [r["problems"] for r in res if not r["ok"]]

    mutants = [mutate_team(r["sets"], stats, rng, n_ops=2) for r in ok]
    mres = validate_sets(mutants)
    assert sum(r["ok"] for r in mres) >= len(mres) - 2
    changed = sum(r["ok"] and r["packed"] != o["packed"] for r, o in zip(mres, ok))
    assert changed >= len(ok) * 0.8


@needs_data
def test_import_pastes(tmp_path, stats):
    f = tmp_path / "teams.txt"
    f.write_text(PASTE, encoding="utf-8")
    res = import_pastes([f])
    assert len(res) == 2
    good, bad = res
    assert good["ok"], good["problems"]
    assert not bad["ok"]
    meta = next(s for s in good["sets"] if s["species"] == "Metagross")
    assert usage_entry_for_set(stats, meta).name == "Metagross-Mega"


@needs_data
def test_set_belief(stats):
    belief = SetBelief(stats)
    post = belief.posterior("incineroar", revealed_moves=["Fake Out", "Flare Blitz"], item="Sitrus Berry")
    assert post.moves["fakeout"] == 1.0 and post.moves["flareblitz"] == 1.0
    assert abs(sum(post.moves.values()) - 4) < 1e-6 and max(post.moves.values()) <= 1.0
    assert post.items == {"sitrusberry": 1.0}
    assert belief.posterior("Metagross-Mega") is not None
    assert belief.posterior("Missingno") is None


def test_team_pool_source_weights(tmp_path):
    path = tmp_path / "pool.jsonl"
    write_team_records([{"packed": f"u{i}", "export": "", "source": "usage"} for i in range(5)]
                       + [{"packed": "r0", "export": "", "source": "random"}], path)
    pool = TeamPool.from_file(path, seed=0, source_weights={"usage": 0.0, "random": 1.0})
    assert {pool.sample() for _ in range(20)} == {"r0"}
    pool = TeamPool.from_file(path, seed=0)
    assert len({pool.sample() for _ in range(200)}) == 6
    assert to_id("Metagross-Mega") == "metagrossmega"
