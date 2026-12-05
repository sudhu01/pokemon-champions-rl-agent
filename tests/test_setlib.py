"""Coherent sets: team-sheet parsing, the set library, the belief over it, coherent team
generation, and the speed / item evidence the bridge tracks.

The library tests build a small library from the M-C chaos file and the scraped Reg M-D
team sheets (scripts/scrape_team_sheets.py); they skip when those are missing.
"""

from __future__ import annotations

import logging
import random

import pytest

from champions_rl.config import DEX_DIR, SHOWDOWN_DIR
from champions_rl.setlib import (MAX_SP, MAX_SP_TOTAL, Dex, LibraryBelief, SetLibrary, build_library,
                                 group_spreads, legal_sp, mutate_library_team, sample_library_team)
from champions_rl.sheets import SHEETS_DIR, load_sheets, parse_packed_team, sheets_from_log
from champions_rl.usage import USAGE_DIR

USAGE_FILE = USAGE_DIR / "2026-11" / "gen9championsvgc2026regmc-1500.json"
SHEETS = "gen9championsvgc2026regmdbo3"
needs_data = pytest.mark.skipif(
    not USAGE_FILE.exists() or not (DEX_DIR / "legal.json").exists() or not (SHEETS_DIR / f"{SHEETS}.jsonl").exists(),
    reason="usage stats, dex export or team sheets missing",
)
needs_sim = pytest.mark.skipif(not (SHOWDOWN_DIR / "dist" / "sim").exists(), reason="needs the Showdown build")

SHOWTEAM = ("|showteam|p1|Latias||Latiasite|Levitate|Protect,MistBall,IcyWind,DragonPulse|Timid||F|||50|]"
            "Gholdengo||ChoiceSpecs|GoodasGold|MakeItRain,ShadowBall,PowerGem,Thunderbolt|Modest|||||50|")


def test_parse_open_team_sheet():
    sheets = sheets_from_log("|player|p1|someone|1|\n" + SHOWTEAM + "\n|turn|1")
    team = sheets["p1"]
    assert [m["species"] for m in team] == ["Latias", "Gholdengo"]
    assert team[1] == {"species": "Gholdengo", "item": "choicespecs", "ability": "goodasgold",
                       "moves": ["makeitrain", "shadowball", "powergem", "thunderbolt"], "nature": "Modest"}
    assert parse_packed_team("") == []


def test_spread_groups_keep_every_spread():
    raw = {"Careful:32/2/0/0/32/0": 60.0, "Careful:31/3/0/0/32/0": 10.0, "Adamant:2/32/0/0/0/32": 30.0,
           "Jolly:0/1/0/0/0/0": 0.5}
    groups = group_spreads(raw)
    total = sum(p for g in groups.values() for _, p in g)
    assert total == pytest.approx(1.0)  # nothing is dropped, however rare
    careful = groups["Careful"]
    assert len(careful) == 1 and careful[0][1] == pytest.approx(70 / 100.5)
    assert careful[0][0][0] in (31, 32)  # usage-weighted mean of the group
    assert legal_sp([40, 40, 40, 0, 0, 0]) == tuple(legal_sp([40, 40, 40, 0, 0, 0]))
    sp = legal_sp([40, 40, 40, 0, 0, 0])
    assert max(sp) <= MAX_SP and sum(sp) <= MAX_SP_TOTAL


@pytest.fixture(scope="module")
def lib() -> SetLibrary:
    dex = Dex()
    data = build_library(USAGE_FILE, load_sheets([SHEETS]), dex, n_model=150, seed=0)
    return SetLibrary(data, dex)


@needs_data
def test_library_holds_whole_sets(lib):
    s = lib.get("Incineroar")
    assert s is not None and s.n_sheets > 0
    assert abs(s.w.sum() - 1) < 1e-9 and (s.moves >= 0).sum(axis=1).max() == 4
    assert s.sheet.any() and (~s.sheet).any()  # real sets plus model sets for the tail
    mega = lib.get("Metagross-Mega")
    assert mega is not None and mega.is_mega and (mega.item == lib.item_index("metagrossite")).all()
    # Lifts learned from sheets: Choice items rarely carry status moves.
    assert lib.lifts.item_cat["choicespecs"]["Status"] < 0.6


@needs_data
def test_belief_uses_the_whole_set(lib):
    belief = LibraryBelief(lib)
    prior = belief.posterior("Gholdengo")
    specs = belief.posterior("Gholdengo", item="choicespecs")
    assert abs(sum(prior.moves.values()) - 4) < 1e-6 and max(prior.moves.values()) <= 1 + 1e-9
    assert specs.moves["protect"] < 0.25 * prior.moves["protect"]  # a revealed item changes the move guesses
    assert specs.items == {"choicespecs": 1.0}
    post = belief.posterior("Incineroar", ["Fake Out"])
    assert post.moves["fakeout"] == 1.0 and abs(sum(post.moves.values()) - 4) < 1e-6
    assert post.stats is not None and post.sets and abs(sum(p for _, p in post.sets) - 1) < 1e-6
    # Tail floor: a legal move no set carries is unlikely but never impossible.
    rare = next(m for m in lib.dex.learnset("Incineroar") if m not in post.moves or post.moves[m] < 1e-3)
    assert 0 < post.moves.get(rare, 0) < 0.01
    # Before Mega Evolution a base forme covers its Mega sets (holding the stone).
    assert belief.posterior("Metagross").items.get("metagrossite", 0) > 0.3
    assert belief.posterior("Missingno") is None


@needs_data
def test_speed_bounds_and_team_context(lib):
    belief = LibraryBelief(lib)
    base = belief.posterior("Incineroar")
    # Incineroar's Speed runs from 72 (0 points, -Spe nature) to 123 (32 points, +Spe).
    fast = belief.posterior("Incineroar", speed=(100.0, float("inf")))
    slow = belief.posterior("Incineroar", speed=(0.0, 75.0))
    assert slow.stats["spe"] < base.stats["spe"] < fast.stats["spe"]
    assert fast.stats["spe"] >= 100 * 0.98 - 1 or fast.items.get("choicescarf", 0) > 0.5
    ctx = belief.team_context(["Hatterene", "Incineroar", "Torkoal"])
    assert dict(ctx[1]).get("trickroom", 0) > 0.3  # Hatterene usually sets Trick Room
    assert dict(ctx[1]).get("sun", 0) > 0.5  # Torkoal brings Drought
    tr = belief.posterior("Incineroar", context=(("trickroom", 1.0),))
    plain = belief.posterior("Incineroar")
    slow_natures = ("Brave", "Relaxed", "Quiet", "Sassy")
    assert sum(tr.natures.get(n, 0) for n in slow_natures) > sum(plain.natures.get(n, 0) for n in slow_natures)


@needs_data
@needs_sim
def test_coherent_teams_validate(lib):
    from champions_rl.teams import validate_sets

    rng = random.Random(0)
    teams = [sample_library_team(lib, rng) for _ in range(40)]
    results = validate_sets(teams)
    assert sum(r["ok"] for r in results) >= 38, [r["problems"] for r in results if not r["ok"]][:3]
    parents = [r["sets"] for r in results if r["ok"]]
    mutants = [mutate_library_team(rng.choice(parents), lib, rng, n_ops=2) for _ in range(40)]
    assert sum(r["ok"] for r in validate_sets(mutants)) >= 36


def _battle_with_request(spe: int):
    from champions_rl.dex import install_champions_dex
    from champions_rl.sim import TrackedBattle, feed_protocol

    install_champions_dex()
    battle = TrackedBattle("battle-test", "bridge-p1", logging.getLogger("test"), gen=9)
    feed_protocol(battle, "|player|p1|bridge-p1||\n|player|p2|bridge-p2||\n"
                          "|poke|p1|Incineroar, L50, M|\n|poke|p2|Garchomp, L50, F|")  # no Illusion user
    mon = {"ident": "p1: Incineroar", "details": "Incineroar, L50, M", "condition": "200/200", "active": True,
           "stats": {"atk": 130, "def": 110, "spa": 90, "spd": 110, "spe": spe},
           "moves": ["flareblitz", "knockoff", "fakeout", "partingshot"], "baseAbility": "intimidate",
           "ability": "intimidate", "item": "sitrusberry"}
    battle.parse_request({"side": {"name": "bridge-p1", "id": "p1", "pokemon": [mon]}, "rqid": 1,
                          "active": [{"moves": [{"move": "Flare Blitz", "id": "flareblitz"}]}]})
    feed_protocol(battle, "\n".join([
        "|switch|p1a: Incineroar|Incineroar, L50, M|200/200", "|switch|p2a: Garchomp|Garchomp, L50, F|100/100",
    ]))
    return battle, feed_protocol


def test_speed_order_bounds_the_foe():
    logging.disable(logging.WARNING)
    battle, feed = _battle_with_request(spe=80)
    feed(battle, "|turn|1\n|move|p2a: Garchomp|Dragon Claw|p1a: Incineroar\n|move|p1a: Incineroar|Flare Blitz|p2a: Garchomp")
    assert battle.speed_bounds[("p2: Garchomp", "garchomp")] == (80, float("inf"))  # it moved first: faster
    feed(battle, "|turn|2\n|move|p1a: Incineroar|Fake Out|p2a: Garchomp\n|move|p2a: Garchomp|Dragon Claw|p1a: Incineroar")
    assert battle.speed_bounds[("p2: Garchomp", "garchomp")] == (80, float("inf"))  # +3 priority: no information
    feed(battle, "\n".join(["|turn|3", "|move|p2a: Garchomp|Icy Wind|p1a: Incineroar|[spread] p1a",
                            "|-unboost|p1a: Incineroar|spe|1", "|move|p1a: Incineroar|Flare Blitz|p2a: Garchomp",
                            "|move|p2a: Garchomp|Dragon Claw|p1a: Incineroar"]))
    assert battle.speed_bounds[("p2: Garchomp", "garchomp")] == (80, float("inf"))  # speed changed mid-turn
    logging.disable(logging.NOTSET)


def test_items_are_remembered_after_they_are_gone():
    logging.disable(logging.WARNING)
    battle, feed = _battle_with_request(spe=80)
    feed(battle, "|turn|1\n|-enditem|p2a: Garchomp|Sitrus Berry|[eat]")
    assert battle.original_items["p2: Garchomp"] == "sitrusberry"
    feed(battle, "|-item|p2a: Garchomp|Choice Scarf|[from] move: Trick|[of] p1a: Incineroar")
    assert battle.original_items["p2: Garchomp"] is None and battle.original_items["p1: Incineroar"] is None
    logging.disable(logging.NOTSET)


def test_psych_up_copies_the_targets_boosts():
    logging.disable(logging.WARNING)
    battle, feed = _battle_with_request(spe=80)
    feed(battle, "|turn|1\n|-boost|p2a: Garchomp|atk|2\n|-unboost|p1a: Incineroar|spe|1\n"
                 "|-copyboost|p1a: Incineroar|p2a: Garchomp|[from] move: Psych Up")
    assert battle.team["p1: Incineroar"].boosts["atk"] == 2 and battle.team["p1: Incineroar"].boosts["spe"] == 0
    assert battle.opponent_team["p2: Garchomp"].boosts["atk"] == 2  # poke-env had this backwards
    logging.disable(logging.NOTSET)


def test_speed_swap_hides_speed_until_switch_out():
    logging.disable(logging.WARNING)
    battle, feed = _battle_with_request(spe=80)
    feed(battle, "\n".join(["|turn|1", "|move|p1a: Incineroar|Speed Swap|p2a: Garchomp",
                            "|-activate|p1a: Incineroar|move: Speed Swap|[of] p2a: Garchomp", "|turn|2",
                            "|move|p2a: Garchomp|Dragon Claw|p1a: Incineroar",
                            "|move|p1a: Incineroar|Flare Blitz|p2a: Garchomp"]))
    assert ("p2: Garchomp", "garchomp") not in battle.speed_bounds  # swapped Speed: no information
    logging.disable(logging.NOTSET)


# --- spreads and replacement mutants ------------------------------------------------------


def test_spread_weight_rules():
    from champions_rl.setlib import spread_weight

    special = (2, 0, 0, 32, 0, 32)
    assert spread_weight(special, phys=0, spec=2, trick_room=False) == 2.0  # 16+ SpA with 2 special moves
    assert spread_weight(special, phys=2, spec=0, trick_room=False) == 0.0  # SpA points, no special move
    assert spread_weight((2, 32, 0, 0, 0, 32), phys=0, spec=3, trick_room=False) == 0.0  # Atk, no physical
    assert spread_weight((32, 0, 2, 32, 0, 0), phys=0, spec=1, trick_room=True) == 1.0
    assert spread_weight((28, 0, 2, 32, 0, 4), phys=0, spec=1, trick_room=True) == 0.0  # Speed on a TR setter
    assert spread_weight((0, 0, 0, 0, 0, 0), phys=0, spec=2, trick_room=False) == 0.0  # unset spread


@needs_data
def test_nature_must_fit_the_moves(lib):
    from champions_rl.setlib import nature_fits

    dex = lib.dex
    assert not nature_fits("Adamant", ["dracometeor", "hypervoice", "protect", "tailwind"], dex)
    assert not nature_fits("Modest", ["closecombat", "rockslide", "protect", "fakeout"], dex)
    assert not nature_fits("Timid", ["closecombat", "rockslide", "protect", "uturn"], dex)  # lowers the only attack stat
    assert not nature_fits("Timid", ["psychic", "protect", "helpinghand", "trickroom"], dex)
    assert nature_fits("Bold", ["moonblast", "tailwind", "encore", "protect"], dex)
    assert nature_fits("Bold", ["spiritbreak", "fakeout", "partingshot", "reflect"], dex)  # one weak attack
    assert nature_fits("Relaxed", ["bodypress", "irondefense", "protect", "trickroom"], dex)
    assert nature_fits("Brave", ["foulplay", "helpinghand", "trickroom", "protect"], dex) is False  # Foul Play uses the foe's Attack
    for s in lib.species.values():  # model sets that clash are gone; real ones stay
        for raw in s.sets:
            assert raw[5] or nature_fits(raw[3], raw[0], dex)


@needs_data
def test_heuristic_spread():
    from champions_rl.setlib import heuristic_spread

    dex = Dex()

    def spread(species, nature, item, ability, moves):
        sp = heuristic_spread(nature, dex.base_stats(species), item, ability, moves, dex)
        assert max(sp) <= MAX_SP and sum(sp) == MAX_SP_TOTAL
        return dict(zip(("hp", "atk", "def", "spa", "spd", "spe"), sp))

    sash = spread("sneasler", "Jolly", "focussash", "unburden", ["direclaw", "closecombat", "fakeout", "protect"])
    assert sash["atk"] == sash["spe"] == MAX_SP
    tr = spread("farigiraf", "Quiet", "sitrusberry", "armortail", ["trickroom", "psychic", "hypervoice", "protect"])
    assert tr["spe"] == 0 and tr["hp"] == MAX_SP and tr["spa"] > 0 and tr["atk"] == 0
    support = spread("amoonguss", "Bold", "rockyhelmet", "regenerator", ["spore", "ragepowder", "pollenpuff", "protect"])
    assert support["hp"] == support["def"] == MAX_SP and support["spe"] == support["atk"] == 0
    press = spread("corviknight", "Impish", "leftovers", "mirrorarmor", ["bodypress", "irondefense", "roost", "tailwind"])
    assert press["def"] == MAX_SP and press["atk"] == 0  # Body Press runs off Defence
    av = spread("kingambit", "Adamant", "assaultvest", "defiant", ["ironhead", "kowtowcleave", "lowkick", "suckerpunch"])
    assert av["spd"] > 0 and av["atk"] > 0 and av["spa"] == 0  # never the stat the nature lowers


def _provides(team, dex):
    from champions_rl.setlib import _member_provides

    out = set()
    for s in team:
        out |= {f for f, on in _member_provides(dict(s, species=dex.forme_for(s["species"], s["item"])), dex).items()
                if on}
    return out


@needs_data
def test_sheet_spreads_follow_the_moves(lib):
    from champions_rl.setlib import SP_SOME, complete_sheet_team, move_profile

    rng = random.Random(0)
    n = 0
    for rec in load_sheets([SHEETS])[:150]:
        team = complete_sheet_team(rec["team"], lib, rng)
        for s in team or []:
            phys, spec, _ = move_profile(s["moves"], lib.dex)
            ev = s["evs"]
            assert sum(ev.values()) >= 60
            assert not (ev["atk"] >= SP_SOME and phys == 0), s
            assert not (ev["spa"] >= SP_SOME and spec == 0), s
            moves = {m.lower().replace(" ", "").replace("-", "") for m in s["moves"]}
            assert not (ev["spe"] >= SP_SOME and "trickroom" in moves), s
            n += 1
    assert n > 500


@needs_data
def test_replacement_mutants_keep_the_team(lib):
    from champions_rl.setlib import SPEED_MODES, WEATHERS, complete_sheet_team, replace_members, to_id

    rng = random.Random(1)
    dex = lib.dex
    made = 0
    for rec in load_sheets([SHEETS])[:300]:
        parent = complete_sheet_team(rec["team"], lib, rng)
        if parent is None:
            continue
        child = replace_members(parent, lib, rng)
        if child is None:
            continue
        made += 1
        base = lambda t: [dex.base_of(dex.forme_for(s["species"], to_id(s.get("item") or ""))) for s in t]
        kept = sum(b in base(parent) for b in base(child))
        assert 3 <= kept <= 5, (base(parent), base(child))  # 1-3 replaced
        assert len(set(base(child))) == 6  # Species Clause
        items = [to_id(s["item"]) for s in child if s["item"]]
        assert len(items) == len(set(items))  # Item Clause
        before, after = _provides(parent, dex), _provides(child, dex)
        for f in (*SPEED_MODES, *WEATHERS):  # the archetype stays, nothing new clashes
            if f in before:
                assert f in after, (f, base(parent), base(child))
        new_weathers = (after - before) & set(WEATHERS)
        assert not (new_weathers and (after & set(WEATHERS)) - new_weathers)
        if "trickroom" in before and "tailwind" not in before:
            assert "tailwind" not in after
        if "tailwind" in before and "trickroom" not in before:
            assert "trickroom" not in after
    assert made > 200
