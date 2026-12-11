"""Baseline players, their damage estimate, and the evaluation suite.

- The damage estimate is checked against Showdown's own `getDamage` on thousands of
  (attacker, defender, move) cases from random teams (showdown_tools/damage_oracle.js).
- The baselines must only ever send legal choices, and they must be stronger than
  random: max-damage and the heuristic should beat random almost every game.
- The evaluation suite must replay the same battles: deterministic players on the same
  suite give identical results.
"""

from __future__ import annotations

import json
import logging
import subprocess

import pytest
from poke_env.battle import Field, Weather

from champions_rl.baselines import HeuristicPolicy, MaxDamagePolicy, RandomPolicy, make_baseline
from champions_rl.baselines import damage as D
from champions_rl.config import DEX_DIR, SHOWDOWN_DIR, SHOWDOWN_TOOLS_DIR, TEAMS_DIR
from champions_rl.eval import EvalSuite, evaluate
from champions_rl.sim import SimWorker
from champions_rl.teams import load_packed_teams

TEAMS_FILE = TEAMS_DIR / "random_regmd.jsonl"
needs_sim = pytest.mark.skipif(
    not (SHOWDOWN_DIR / "dist" / "sim").exists()
    or not (DEX_DIR / "legal.json").exists()
    or not TEAMS_FILE.exists(),
    reason="needs the Showdown build, dex export and random team file",
)
needs_dex = pytest.mark.skipif(not (DEX_DIR / "legal.json").exists(), reason="needs the dex export")

# Effects the oracle can't see: getDamage skips the ModifyType/ModifyMove events.
_ORACLE_BLIND_ABILITIES = {"pixilate", "aerilate", "refrigerate", "galvanize", "normalize", "sheerforce",
                           "liquidvoice"}
_ORACLE_BLIND_MOVES = {"weatherball", "terrainblast", "payback", "snore", "dig", "dive", "fly", "bounce"}
_TERRAINS = {"electricterrain": Field.ELECTRIC_TERRAIN, "grassyterrain": Field.GRASSY_TERRAIN,
             "mistyterrain": Field.MISTY_TERRAIN, "psychicterrain": Field.PSYCHIC_TERRAIN}


def _combatant(d):
    types = tuple(t.upper() for t in d["types"])
    abilities = (d["ability"],)
    return D.Combatant(species=d["species"], types=types, stats={k: float(v) for k, v in d["stats"].items()},
                       boosts=dict(d.get("boosts", {})), abilities=abilities, item=d["item"], weight=d["weight"],
                       grounded=D.is_grounded(types, abilities, d["item"]), exact=True)


def oracle_errors(pairs: int = 150, seed: int = 1):
    """(relative errors on damaging cases, immunity disagreements, cases compared)."""
    out = subprocess.run(["node", str(SHOWDOWN_TOOLS_DIR / "damage_oracle.js"), "--pairs", str(pairs),
                          "--seed", str(seed), "--teams", str(TEAMS_FILE)],
                         capture_output=True, text=True, check=True).stdout
    errors, immunity, cases = [], [], 0
    for line in out.splitlines():
        r = json.loads(line)
        a, d = r["attacker"], r["defender"]
        if a["ability"] in _ORACLE_BLIND_ABILITIES or r["move"] in _ORACLE_BLIND_MOVES:
            continue
        if d["ability"] in D.TYPE_IMMUNITIES and d["ability"] != "levitate":
            continue  # absorbing abilities act in onTryHit, which getDamage skips too
        move = D.moves()[r["move"]]
        att, dfn = _combatant(a), _combatant(d)
        weather = Weather[r["weather"].upper()] if r.get("weather") and r["weather"].upper() in Weather.__members__ else None
        state = D.FieldState(weather=weather, terrain=_TERRAINS.get(r.get("terrain") or ""))
        est = D.expected_damage(r["move"], att, dfn, state, "p2")
        acc = move.get("accuracy", 100)
        acc = 1.0 if acc is True else acc / 100
        if a["ability"] == "hustle" and move["category"] == "Physical":
            acc *= 0.8
        est /= acc * D.multihit_count(move, att)
        true = r["damage"] / d["stats"]["hp"]
        cases += 1
        if (true == 0) != (est == 0):
            immunity.append((r["move"], a["species"], d["species"], d["ability"]))
        elif true > 0:
            errors.append(abs(est / true - 1))
    return sorted(errors), immunity, cases


@needs_sim
def test_damage_estimate_matches_showdown():
    errors, immunity, cases = oracle_errors()
    assert cases > 1500
    assert len(immunity) <= 0.03 * cases, immunity[:10]
    median = errors[len(errors) // 2]
    within = sum(e <= 0.15 for e in errors) / len(errors)
    assert median < 0.03, median
    assert within > 0.9, within


@needs_dex
def test_damage_estimate_basics():
    flat = {"hp": 180.0, "atk": 150.0, "def": 100.0, "spa": 150.0, "spd": 100.0, "spe": 100.0}
    garchomp = D.Combatant("garchomp", ("DRAGON", "GROUND"), dict(flat), abilities=("roughskin",))
    rotom = D.Combatant("rotomwash", ("ELECTRIC", "WATER"), dict(flat), abilities=("levitate",), grounded=False)
    heatran = D.Combatant("heatran", ("FIRE", "STEEL"), dict(flat), abilities=("flashfire",))
    field = D.FieldState()
    assert D.expected_damage("earthquake", garchomp, rotom, field, "p2") == 0  # Levitate
    assert D.expected_damage("earthquake", garchomp, heatran, field, "p2") > \
        3 * D.expected_damage("dragonclaw", garchomp, heatran, field, "p2")  # 4x vs 0.5x
    single = D.expected_damage("earthquake", garchomp, heatran, field, "p2")
    assert D.expected_damage("earthquake", garchomp, heatran, field, "p2", spread=True) == pytest.approx(0.75 * single)
    unknown = D.Combatant("heatran", ("FIRE", "STEEL"), dict(flat), abilities=("flashfire", "flamebody"))
    assert D.expected_damage("flamethrower", garchomp, unknown, field, "p2") == pytest.approx(
        0.5 * D.expected_damage("flamethrower", garchomp, D.Combatant(
            "heatran", ("FIRE", "STEEL"), dict(flat), abilities=("flamebody",)), field, "p2"))
    # Champions stat formula at level 50, neutral nature: base + 20 + SP (HP: base + 75 + SP).
    assert D.estimated_stats("garchomp", sp=32)["spe"] == 102 + 20 + 32
    assert D.estimated_stats("garchomp", sp=0)["hp"] == 108 + 75
    assert D.mega_forme("garchompitez") == "garchompmegaz"


@pytest.fixture(scope="module")
def teams():
    return load_packed_teams(TEAMS_FILE)


@needs_sim
def test_baselines_legal_and_stronger_than_random(teams, caplog):
    caplog.set_level(logging.WARNING, logger="champions_rl.env")
    suite = EvalSuite.build(teams, n=60, seed=3)
    workers = [SimWorker(), SimWorker()]
    try:
        results = {name: evaluate(suite, make_baseline(name, seed=1), RandomPolicy(seed=2), workers,
                                  (name, "random"))
                   for name in ("maxdamage", "heuristic", "cautious", "pivot", "speedcontrol")}
    finally:
        for w in workers:
            w.close()
    for name, r in results.items():
        assert r.games == 120
        assert r.stats["invalid"] == 0, (name, r.stats)
        assert r.stats["auto"] == 0, (name, r.stats)
        assert r.stats["parse_failures"] == 0, (name, r.stats)
        assert r.score > 0.85, r.summary()


@needs_sim
def test_suite_replays_identically(teams):
    suite = EvalSuite.build(teams, n=30, seed=5)
    assert suite.fingerprint() == EvalSuite.build(teams, n=30, seed=5).fingerprint()
    assert suite.fingerprint() != EvalSuite.build(teams, n=30, seed=6).fingerprint()
    workers = [SimWorker(), SimWorker()]
    try:
        first = evaluate(suite, HeuristicPolicy(), MaxDamagePolicy(), workers)
        # Different worker count and concurrency: the same battles must come out.
        second = evaluate(suite, HeuristicPolicy(), MaxDamagePolicy(), workers[:1], battles_per_worker=5)
    finally:
        for w in workers:
            w.close()
    assert first.pair_scores == second.pair_scores
    assert (first.wins, first.losses, first.ties) == (second.wins, second.losses, second.ties)


@needs_sim
def test_suite_slices_replay_the_full_suite(teams):
    # RandomPolicy's dice are keyed on the battle id, so this only holds if slices keep
    # the full suite's battle ids.
    suite = EvalSuite.build(teams, n=12, seed=7)
    workers = [SimWorker()]
    try:
        full = evaluate(suite, RandomPolicy(seed=1), RandomPolicy(seed=2), workers)
        parts = [evaluate(suite.slice(a, b), RandomPolicy(seed=1), RandomPolicy(seed=2), workers)
                 for a, b in ((0, 5), (5, 12))]
    finally:
        for w in workers:
            w.close()
    assert suite.slice(5, 12).offset == 5
    assert full.pair_scores == parts[0].pair_scores + parts[1].pair_scores
