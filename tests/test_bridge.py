"""Direct simulator bridge: battles finish, match Showdown's stock engine, and each
player's poke-env view is consistent and limited to what that player can see.

Needs the Showdown build, the dex export and the random team file (see README).
"""

from __future__ import annotations

import logging
import random
import subprocess
from pathlib import Path

import orjson
import pytest

from champions_rl.config import DEX_DIR, SHOWDOWN_DIR, SHOWDOWN_TOOLS_DIR, TEAMS_DIR
from champions_rl.players import random_policy
from champions_rl.sim import SimWorker, run_battles, to_sim_choice
from champions_rl.teams import load_packed_teams

TEAMS_FILE = TEAMS_DIR / "random_regmc.jsonl"

pytestmark = pytest.mark.skipif(
    not (SHOWDOWN_DIR / "dist" / "sim").exists()
    or not (DEX_DIR / "legal.json").exists()
    or not TEAMS_FILE.exists(),
    reason="needs the Showdown build, dex export and random team file",
)


@pytest.fixture(scope="module")
def teams():
    return load_packed_teams(TEAMS_FILE)


@pytest.fixture(scope="module")
def workers():
    ws = [SimWorker(), SimWorker()]
    yield ws
    for w in ws:
        w.close()


def _pairs(teams, seed):
    rng = random.Random(seed)
    return lambda: tuple(rng.sample(teams, 2))


def _strip_timestamps(lines):
    return [line for line in lines if not line.startswith("|t:|")]


def test_to_sim_choice():
    assert to_sim_choice("/choose move 1 2, switch 3") == "move 1 2, switch 3"
    assert to_sim_choice("/team 3142") == "team 3142"
    assert to_sim_choice("/choose default") == "default"
    assert to_sim_choice("move 1 -1, pass") == "move 1 -1, pass"


def test_random_battles_finish_and_match_stock_engine(workers, teams, tmp_path: Path, caplog):
    caplog.set_level(logging.ERROR)
    random.seed(0)
    stats = run_battles(workers, (random_policy, random_policy), _pairs(teams, 0), 40,
                        concurrency=8, seed=0, export_logs=True)
    assert len(stats.results) == 40
    assert all(r.turns > 0 and r.inputlog and r.log for r in stats.results)
    assert sum(r.winner is None for r in stats.results) <= 2  # ties are rare
    # poke-env's random orders are occasionally illegal; the bridge must absorb that.
    assert sum(sum(r.invalid_choices.values()) for r in stats.results) < 20

    # Replay every battle through Showdown's stock BattleStream: same seed and choices
    # must give the identical log.
    path = tmp_path / "battles.jsonl"
    path.write_bytes(b"".join(
        orjson.dumps({"id": r.battle_id, "inputlog": r.inputlog, "log": r.log}) + b"\n"
        for r in stats.results
    ))
    proc = subprocess.run(
        ["node", str(SHOWDOWN_TOOLS_DIR / "replay_check.js"), str(path)],
        capture_output=True, text=True, timeout=300,
    )
    summary = orjson.loads(proc.stdout.strip().splitlines()[-1])
    assert summary == {"battles": 40, "mismatches": []}, proc.stdout + proc.stderr
    assert proc.returncode == 0


def test_same_seeds_and_choices_reproduce(workers, teams, caplog):
    caplog.set_level(logging.ERROR)

    def scripted(battle):  # deterministic: fixed picks, then Showdown's default choice
        return "team 1234" if battle.teampreview else "default"

    seeds = [f"sodium,{i:032x}" for i in range(1, 7)]
    runs = []
    for _ in range(2):
        rng = random.Random(7)
        pairs = [tuple(rng.sample(teams, 2)) for _ in seeds]
        it = iter(pairs)
        stats = run_battles(workers[0], (scripted, scripted), lambda: next(it), len(seeds),
                            concurrency=3, seeds=seeds, export_logs=True)
        runs.append({r.battle_id: (r.winner, _strip_timestamps(r.log)) for r in stats.results})
    assert runs[0] == runs[1]


def test_views_are_consistent_and_hide_opponent_info(workers, teams, caplog):
    caplog.set_level(logging.ERROR)
    random.seed(1)
    stats = run_battles(workers, (random_policy, random_policy), _pairs(teams, 1), 30,
                        concurrency=8, seed=1, keep_battles=True)
    for r in stats.results:
        views = r.battles
        assert views is not None
        for me, them in (("p1", "p2"), ("p2", "p1")):
            mine, theirs = views[me], views[them]
            assert mine.finished
            if r.winner is not None:
                assert mine.won == (r.winner == me)
            # Bring 6, pick 4: at most 4 of the opponent's Pokémon can ever appear.
            seen = [m for m in mine.opponent_team.values() if m.revealed]
            assert len(seen) <= 4
            if any(m.ability == "illusion" for m in theirs.team.values()):
                continue  # Illusion deliberately shows the opponent false information
            # What I saw faint on their side is exactly what they lost. poke-env keeps
            # an opponent's `species` at its base forme after Mega Evolution / forme
            # changes (only types, stats and abilities follow), so compare base species.
            their_fainted = {m.base_species for m in theirs.team.values() if m.fainted}
            assert {m.base_species for m in mine.opponent_team.values() if m.fainted} == their_fainted
            truth = {m.base_species: m for m in theirs.team.values()}
            for mon in mine.opponent_team.values():
                real = truth.get(mon.base_species)
                if real is None:
                    continue
                # The forme change itself is tracked: same types and base stats as the owner sees.
                assert mon.base_stats == real.base_stats, (r.battle_id, mon.species, real.species)
                assert set(mon.types) == set(real.types), (r.battle_id, mon.species, real.species)
                # Opponent HP is only known as a percentage, never exact stats.
                assert mon.max_hp in (0, 100)
                # Revealed moves must be moves the opponent actually has. Moves called
                # through another move (Copycat, Metronome...) aren't revealed by poke-env.
                known = set(mon.moves) - {"struggle", "recharge"}
                assert known <= set(real.moves), (r.battle_id, mon.species, known - set(real.moves))


def test_opponent_mega_z_keeps_its_forme():
    """poke-env's own -mega handler would turn Garchomp-Mega-Z into Garchomp-Mega."""
    from poke_env.battle import DoubleBattle
    from poke_env.data import GenData

    from champions_rl.dex import install_champions_dex
    from champions_rl.sim import feed_protocol

    install_champions_dex()
    battle = DoubleBattle("battle-test", "bridge-p1", logging.getLogger("test"), gen=9)
    feed_protocol(battle, "\n".join([
        "|player|p1|bridge-p1||",
        "|player|p2|bridge-p2||",
        "|switch|p2a: Garchomp|Garchomp, L50, M|100/100",
        "|detailschange|p2a: Garchomp|Garchomp-Mega-Z, L50, M",
        "|-mega|p2a: Garchomp|Garchomp|Garchompite Z",
    ]))
    mon = battle.opponent_team["p2: Garchomp"]
    mega_z = GenData.from_gen(9).pokedex["garchompmegaz"]
    assert mon.base_stats == mega_z["baseStats"]
    assert battle.opponent_used_mega_evolve
