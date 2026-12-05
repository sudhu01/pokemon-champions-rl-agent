"""Self-play env, action masks and encoders.

The unit tests use hand-written requests. The integration tests play random masked
battles through the bridge and check that no illegal choice is ever sent and that the
actor's observation only holds what that player could know.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import pytest

from champions_rl.config import DEX_DIR, SHOWDOWN_DIR, TEAMS_DIR
from champions_rl.env import (
    N_SLOT_ACTIONS,
    N_TEAMPREVIEW,
    PASS,
    SWITCH_ACTIONS,
    Kind,
    ObsEncoder,
    SelfPlayEnv,
    build_mask,
    build_static_tables,
    default_vocab,
    joint_mask2,
    run_policies,
    sample_uniform,
    teampreview_choice,
    to_choice,
)
from champions_rl.env import encoder as E
from champions_rl.env.actions import MEGA_ACTIONS, TEAMPREVIEW_ORDERS, move_action, teampreview_index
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


def _mon(name, cond="100/100", active=False, item="leftovers", **extra):
    return {"ident": f"p1: {name}", "details": f"{name}, L50", "condition": cond, "active": active,
            "stats": {"atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100},
            "moves": ["tackle"], "baseAbility": "pressure", "ability": "pressure", "item": item, **extra}


def _move(move_id, target="normal", pp=10, disabled=False):
    return {"move": move_id, "id": move_id, "pp": pp, "maxpp": 10, "target": target, "disabled": disabled}


def _side(*conds):
    return {"name": "p1", "id": "p1",
            "pokemon": [_mon(f"Mon{i}", c, active=i < 2) for i, c in enumerate(conds)]}


# --- team preview ---------------------------------------------------------------------


def test_teampreview_space():
    assert N_TEAMPREVIEW == 90 == len(set(TEAMPREVIEW_ORDERS))
    for order in TEAMPREVIEW_ORDERS:
        assert len(set(order)) == 4 and all(0 <= p < 6 for p in order)
        assert list(order[:2]) == sorted(order[:2]) and list(order[2:]) == sorted(order[2:])
    assert teampreview_index([2, 0], [5, 1]) == TEAMPREVIEW_ORDERS.index((0, 2, 1, 5))
    assert teampreview_choice(teampreview_index([2, 0], [5, 1])) == "team 1326"


# --- masks and choice strings ---------------------------------------------------------


def test_move_request_targets_mega_and_switches():
    request = {
        "active": [
            {"moves": [_move("tackle"), _move("earthquake", "allAdjacent"), _move("helpinghand", "adjacentAlly"),
                       _move("protect", "self", pp=0)], "canMegaEvo": True},
            {"moves": [_move("icywind", "allAdjacentFoes"), _move("taunt", disabled=True)], "trapped": True},
        ],
        "side": _side("100/100", "50/100", "100/100", "0 fnt"),
    }
    am = build_mask(request, opponent_alive=[True, False])
    assert am.kind == Kind.MOVE and not am.auto
    legal1 = set(np.flatnonzero(am.masks[0]))
    # Tackle at foe a only (foe b is gone) or at the ally; Earthquake without a target;
    # Helping Hand at the ally; Protect has no PP. Each with and without Mega. Switch to
    # position 3 only (position 4 fainted).
    expected = {move_action(0, 0, g) for g in (0, 1)} | {move_action(0, 2, g) for g in (0, 1)}
    expected |= {move_action(1, 0, g) for g in (0, 1)} | {move_action(2, 2, g) for g in (0, 1)}
    assert legal1 == expected | {SWITCH_ACTIONS[0]}
    # Slot 2: trapped, Taunt disabled, can't Mega.
    assert set(np.flatnonzero(am.masks[1])) == {move_action(0, 0, False)}
    assert to_choice(am, move_action(0, 0, True), move_action(0, 0, False)) == "move 1 1 mega, move 1"
    assert to_choice(am, move_action(0, 2, False), move_action(0, 0, False)) == "move 1 -2, move 1"
    assert to_choice(am, move_action(2, 2, False), move_action(0, 0, False)) == "move 3 -2, move 1"
    assert to_choice(am, SWITCH_ACTIONS[0], move_action(0, 0, False)) == "switch 3, move 1"


def test_locked_move_fainted_slot_and_ally_targets_from_slot_b():
    request = {
        "active": [{"moves": [{"move": "Recharge", "id": "recharge"}], "trapped": True},
                   {"moves": [_move("tackle"), _move("helpinghand", "adjacentAlly")]}],
        "side": _side("100/100", "100/100", "100/100", "100/100"),
    }
    am = build_mask(request)
    assert set(np.flatnonzero(am.masks[0])) == {0}
    assert to_choice(am, 0, move_action(1, 2, False)) == "move 1, move 2 -1"

    request["side"] = _side("0 fnt", "100/100", "100/100", "100/100")
    am = build_mask(request)
    assert set(np.flatnonzero(am.masks[0])) == {PASS}
    # The ally slot is empty: Tackle can't aim at it and Helping Hand drops out.
    assert move_action(1, 2, False) not in set(np.flatnonzero(am.masks[1]))
    assert move_action(0, 2, False) not in set(np.flatnonzero(am.masks[1]))


def test_only_move_left_aims_at_empty_ally_slot():
    request = {
        "active": [{"moves": [_move("helpinghand", "adjacentAlly"), _move("charm", pp=0)]}, None],
        "side": _side("50/100", "0 fnt", "0 fnt", "0 fnt"),
    }
    am = build_mask(request)
    assert not am.auto
    assert set(np.flatnonzero(am.masks[0])) == {move_action(0, 2, False)}
    assert to_choice(am, move_action(0, 2, False), PASS) == "move 1 -2, pass"


def test_forced_switches():
    # Both slots fainted, one replacement: exactly one slot passes.
    request = {"forceSwitch": [True, True], "side": _side("0 fnt", "0 fnt", "100/100", "0 fnt")}
    am = build_mask(request)
    assert am.kind == Kind.SWITCH and am.pass_exclusive
    for slot in range(2):
        assert set(np.flatnonzero(am.masks[slot])) == {SWITCH_ACTIONS[0], PASS}
    assert set(np.flatnonzero(joint_mask2(am.masks[1], SWITCH_ACTIONS[0], True))) == {PASS}
    assert set(np.flatnonzero(joint_mask2(am.masks[1], PASS, True))) == {SWITCH_ACTIONS[0]}
    assert to_choice(am, PASS, SWITCH_ACTIONS[0]) == "pass, switch 3"

    # One slot fainted, two replacements: the other slot passes, no pass for the empty one.
    request = {"forceSwitch": [False, True], "side": _side("100/100", "0 fnt", "100/100", "100/100")}
    am = build_mask(request)
    assert set(np.flatnonzero(am.masks[0])) == {PASS}
    assert set(np.flatnonzero(am.masks[1])) == set(SWITCH_ACTIONS)
    assert not am.pass_exclusive


def test_joint_mask2_batched_matches_single():
    rng = np.random.default_rng(0)
    masks = rng.random((64, N_SLOT_ACTIONS)) < 0.6
    a1 = rng.integers(0, N_SLOT_ACTIONS, 64)
    pe = rng.random(64) < 0.5
    batched = joint_mask2(masks, a1, pe)
    for i in range(64):
        assert (batched[i] == joint_mask2(masks[i], a1[i], pe[i])).all()
        if a1[i] % 2 == 1 and a1[i] < 24:
            assert not batched[i][MEGA_ACTIONS].any()
        if a1[i] in SWITCH_ACTIONS:
            assert not batched[i][a1[i]]


@needs_dex
def test_static_tables():
    vocab = default_vocab()
    tables = build_static_tables(vocab)
    assert tables["species"].shape[0] == vocab.sizes["species"]
    assert tables["moves"].shape[0] == vocab.sizes["moves"]
    assert np.isfinite(tables["species"]).all() and np.isfinite(tables["moves"]).all()
    assert vocab.move_id("return102") == vocab.moves["return"]
    assert vocab.item_id("unknown_item") == 0 and vocab.item_id("") == 1
    assert vocab.mega_stones["garchompitez"] == "garchomp"


# --- integration ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def teams():
    return load_packed_teams(TEAMS_FILE)


@needs_sim
def test_random_masked_play_never_sends_illegal_choices(teams, caplog):
    """Uniform play over the masks, team preview included, every decision encoded."""
    caplog.set_level(logging.ERROR)
    rng = random.Random(0)
    encoder = ObsEncoder()
    seen = {"mega": 0, "switch": 0, "preview": 0, "pass_exclusive": 0}
    vocab = encoder.vocab

    def policy(decisions):
        actions = []
        for d in decisions:
            if d.kind == Kind.TEAMPREVIEW:
                seen["preview"] += 1
                obs = encoder.encode_teampreview(d.view)
                assert (obs["mon_ids"][:, 0] > 0).all()
                actions.append(rng.randrange(N_TEAMPREVIEW))
                continue
            obs = encoder.encode_actor(d.view, d.kind)
            state = encoder.encode_state(d.other_view)
            for arr in (*obs.values(), *state.values()):
                assert np.isfinite(arr).all()
            batched = encoder.encode_batch([d])
            for key, arr in (*obs.items(), *state.items()):
                assert (batched[key][0] == arr).all(), key
            assert obs["mon_ids"].shape == (E.ACTOR_ROWS, E.ID_COLS)
            assert obs["mon_feats"].shape == (E.ACTOR_ROWS, E.MON_FEATURES)
            assert obs["field"].shape == (E.FIELD_FEATURES,)
            assert (obs["mon_ids"][:, 0] < vocab.sizes["species"]).all()
            a1, a2 = sample_uniform(d.mask, rng)
            seen["mega"] += a1 < 24 and a1 % 2 == 1 or a2 < 24 and a2 % 2 == 1
            seen["switch"] += d.kind == Kind.SWITCH
            seen["pass_exclusive"] += d.mask.pass_exclusive
            actions.append((a1, a2))
        return actions

    env = SelfPlayEnv([SimWorker(), SimWorker()], lambda: tuple(rng.sample(teams, 2)),
                      battles_per_worker=12, max_battles=200, teampreview="agent", seed=0)
    try:
        finished = run_policies(env, {"p1": policy, "p2": policy})
    finally:
        env.close()
    assert len(finished) == 200
    assert env.stats["invalid"] == 0, env.stats
    assert env.stats["auto"] == 0, env.stats
    assert env.stats["parse_failures"] == 0, env.stats
    assert seen["preview"] == 400 and seen["mega"] > 50 and seen["switch"] > 50
    assert sum(f.winner is None for f in finished) <= 4


@needs_sim
def test_actor_sees_only_public_info_and_critic_sees_truth(teams, caplog):
    caplog.set_level(logging.ERROR)
    rng = random.Random(1)
    encoder = ObsEncoder()
    checked = {"rows": 0, "formes": 0}
    base_of = _base_species_by_id(encoder)

    def policy(decisions):
        for d in decisions:
            obs = encoder.encode_actor(d.view, d.kind)
            exact = encoder.encode_state(d.other_view)
            ids, feats = obs["mon_ids"], obs["mon_feats"]
            # Our own rows are exact; the opponent's never are.
            assert (feats[:4, E.F_EXACT] == 1).all() and (feats[4:, E.F_EXACT] == 0).all()
            assert (feats[4:, E.F_STATS:E.F_STATS + 6] == 0).all()
            # Opponent rows: at most 4 seen; unseen rows hold the species and nothing else.
            revealed = feats[4:, E.F_REVEALED] == 1
            assert revealed.sum() <= 4
            assert (ids[4:][~revealed][:, 1:] == 0).all()
            if any(m.ability == "illusion" for m in d.other_view.team.values()):
                continue  # Illusion deliberately shows false information
            # Truth rows: the opponent's own view of its four.
            truth = {}
            for r in range(4):
                truth[d.other_view.team[d.other_view.last_request["side"]["pokemon"][r]["ident"]].base_species] = r
            for r in np.flatnonzero(revealed):
                row = 4 + r
                mon_ids = ids[row]
                base = base_of[mon_ids[0]]
                t = truth.get(base)
                assert t is not None, (d.battle_id, base, truth)
                true_ids = exact["opp_exact_ids"][t]
                # Revealed moves, item and ability are the real ones.
                known_moves = {m for m in mon_ids[3:] if m}
                assert known_moves <= set(true_ids[3:]) | {encoder.vocab.moves["struggle"]}, d.battle_id
                if mon_ids[1] > 1:  # a known held item (0 unknown, 1 none: may be consumed)
                    assert mon_ids[1] == true_ids[1] or feats[row, E.F_FAINTED], d.battle_id
                # On the field, the current forme (Mega...) matches the owner's request.
                # (Benched formes can differ: Palafin becomes Hero as it switches out.)
                if feats[row, E.F_SLOT] or feats[row, E.F_SLOT + 1]:
                    assert mon_ids[0] == true_ids[0], (d.battle_id, mon_ids[0], true_ids[0])
                    checked["formes"] += mon_ids[0] != encoder.vocab.species.get(base, -1)
                checked["rows"] += 1
        return [sample_uniform(d.mask, rng) for d in decisions]

    env = SelfPlayEnv([SimWorker()], lambda: tuple(rng.sample(teams, 2)), battles_per_worker=16,
                      max_battles=80, seed=1)
    try:
        run_policies(env, {"p1": policy, "p2": policy})
    finally:
        env.close()
    assert checked["rows"] > 1000
    assert checked["formes"] > 0  # some opponent Megas were seen and tracked


@needs_sim
@pytest.mark.parametrize("kind", ["independent", "library"])
def test_belief_fills_only_unrevealed_opponent_slots(teams, caplog, kind):
    from champions_rl.setlib import library_path
    from champions_rl.sim.speed import TOL, speed_with_item
    from champions_rl.usage import load_belief

    try:
        belief = load_belief(download=False, library=str(library_path()) if kind == "library" else None)
    except FileNotFoundError:
        pytest.skip("needs the usage stats file / set library")
    caplog.set_level(logging.ERROR)
    rng = random.Random(2)
    plain, encoder = ObsEncoder(), ObsEncoder(belief=belief)
    counts = {"filled_moves": 0, "unseen_rows": 0, "unseen_filled": 0, "last_moved": 0, "last_slot": 0,
              "speed_checked": 0, "speed_wrong": 0}

    def policy(decisions):
        for d in decisions:
            if d.kind == Kind.TEAMPREVIEW:
                continue
            a, b = plain.encode_actor(d.view, d.kind), encoder.encode_actor(d.view, d.kind)
            ids, feats = b["mon_ids"], b["mon_feats"]
            known = feats[:, E.F_MOVE_KNOWN:E.F_MOVE_KNOWN + 4] == 1
            prob = feats[:, E.F_MOVE_PROB:E.F_MOVE_PROB + 4]
            # Revealed facts are unchanged and have probability 1; beliefs are probabilities.
            np.testing.assert_array_equal(np.where(known, ids[:, 3:], 0), np.where(known, a["mon_ids"][:, 3:], 0))
            assert (prob[known] == 1).all() and (prob >= 0).all() and (prob <= 1 + 1e-6).all()
            assert (feats[:4, E.F_MOVE_PROB:E.F_MOVE_PROB + 4][ids[:4, 3:] > 0] == 1).all()  # ours: exact
            item_known = feats[4:, E.F_ITEM_KNOWN] == 1
            np.testing.assert_array_equal(ids[4:, 1][item_known], a["mon_ids"][4:, 1][item_known])
            counts["filled_moves"] += int(((ids[4:, 3:] > 0) & ~known[4:]).sum())
            unseen = feats[4:, E.F_REVEALED] == 0
            counts["unseen_rows"] += int(unseen.sum())
            counts["unseen_filled"] += int((prob[4:][unseen].max(axis=1, initial=0) > 0).sum())
            moved = feats[:, E.F_LAST_MOVED] == 1
            counts["last_moved"] += int(moved.sum())
            counts["last_slot"] += int(feats[moved, E.F_LAST_MOVE:E.F_LAST_MOVE + 4].sum())
            # Speed bounds from turn order hold the foe's true Speed (times its item's multiplier).
            for (ident, forme), (lo, hi) in d.view.speed_bounds.items():
                mon = d.other_view.team.get(ident)
                if mon is None or (d.other_view.formes.get(ident) or "") != forme:
                    continue
                true = speed_with_item(mon)
                if true is None:
                    continue
                counts["speed_checked"] += 1
                counts["speed_wrong"] += not (lo * (1 - TOL) - 1 <= true <= hi * (1 + TOL) + 1)
        return [sample_uniform(d.mask, rng) for d in decisions]

    env = SelfPlayEnv([SimWorker()], lambda: tuple(rng.sample(teams, 2)), battles_per_worker=8,
                      max_battles=24, seed=2)
    try:
        run_policies(env, {"p1": policy, "p2": policy})
    finally:
        env.close()
    assert counts["filled_moves"] > 1000
    # Random teams: about half their species have no M-C usage entry (new in M-D or too rare);
    # pool teams built from usage are ~96% covered.
    assert counts["unseen_filled"] > 0.35 * counts["unseen_rows"]
    assert counts["last_moved"] > 500 and counts["last_slot"] > 0.8 * counts["last_moved"]
    assert counts["speed_checked"] > 100 and counts["speed_wrong"] == 0


def _base_species_by_id(encoder: ObsEncoder) -> dict:
    """species id -> base species id, the same way poke-env's Pokemon.base_species does."""
    from poke_env.data import GenData

    from champions_rl.sim import to_id

    dex = GenData.from_gen(9).pokedex
    return {idx: to_id(dex[name]["baseSpecies"]) for name, idx in encoder.vocab.species.items()}


def test_move_order_tracks_the_latest_turn():
    from champions_rl.dex import install_champions_dex
    from champions_rl.sim import TrackedBattle, feed_protocol

    install_champions_dex()
    logging.disable(logging.WARNING)  # poke-env can't place moves of Pokémon never switched in
    battle = TrackedBattle("battle-test", "bridge-p1", logging.getLogger("test"), gen=9)
    feed_protocol(battle, "\n".join([
        "|player|p1|bridge-p1||", "|player|p2|bridge-p2||", "|turn|1",
        "|move|p2a: Garchomp|Earthquake||[spread] p1a,p1b", "|move|p1a: Incineroar|Fake Out|p2b: Amoonguss",
        "|move|p1b: Sinistcha|Copycat|p1b: Sinistcha", "|move|p1b: Sinistcha|Earthquake||[from]move: Copycat",
        "|move|p2b: Amoonguss|Rage Powder|p2b: Amoonguss|[still]",
    ]))
    assert battle.move_order == {"p2: Garchomp": (0, "earthquake"), "p1: Incineroar": (1, "fakeout"),
                                 "p1: Sinistcha": (2, "copycat"), "p2: Amoonguss": (3, "ragepowder")}
    feed_protocol(battle, "|turn|2\n|move|p1a: Incineroar|Protect|p1a: Incineroar")
    assert battle.move_order == {"p1: Incineroar": (0, "protect")}
    logging.disable(logging.NOTSET)


def test_weather_clock_survives_upkeep():
    from champions_rl.dex import install_champions_dex
    from champions_rl.sim import TrackedBattle, feed_protocol

    install_champions_dex()
    battle = TrackedBattle("battle-test", "bridge-p1", logging.getLogger("test"), gen=9)
    feed_protocol(battle, "\n".join([
        "|player|p1|bridge-p1||", "|player|p2|bridge-p2||", "|turn|1",
        "|-weather|RainDance", "|turn|2", "|-weather|RainDance|[upkeep]", "|turn|3",
        "|-weather|RainDance|[upkeep]", "|turn|4",
    ]))
    assert battle.weather_start == 1 and battle.turn == 4
    field = ObsEncoder()._field(battle, {}, Kind.MOVE)
    assert field[E.G_WEATHER + 1] == 1 and field[E.G_WEATHER_TURNS] == pytest.approx(3 / 8)
