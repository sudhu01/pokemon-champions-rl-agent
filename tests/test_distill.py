"""Search distillation: target construction, exploration candidates, and a recorded
self-play shard that the trainer replays the same way the search acted."""

from __future__ import annotations

import logging
import random

import numpy as np
import pytest
import torch

from champions_rl.distill import load_shards, losses, policy_outputs, prepare, search_target, to_torch, write_shard
from champions_rl.env import SelfPlayEnv
from champions_rl.env.actions import N_SLOT_ACTIONS, PASS
from champions_rl.env.encoder import ObsEncoder
from champions_rl.env.vocab import default_vocab
from champions_rl.rl import ActionFeaturizer, BattleNet
from champions_rl.search import SearchPolicy, random_joint
from champions_rl.sim import SimWorker
from champions_rl.teams import load_packed_teams

from test_ppo import POOL, _belief, needs_sim


def test_search_target_softmax_and_padding():
    score = torch.tensor([[0.10, 0.00, 0.50, 0.0], [0.0, 0.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, False, False], [False, False, False, False]])
    pi = search_target(score, valid, temp=0.1)
    e = np.exp(1.0)
    assert torch.allclose(pi[0], torch.tensor([e / (e + 1), 1 / (e + 1), 0.0, 0.0], dtype=torch.float32), atol=1e-6)
    assert float(pi[1].sum()) == 0.0  # no valid candidate: no target


def test_random_joint_is_legal_and_avoids_given_actions():
    mask1 = np.zeros(N_SLOT_ACTIONS, dtype=bool)
    mask1[[0, 6]] = True
    mask2 = np.zeros(N_SLOT_ACTIONS, dtype=bool)
    mask2[[1, PASS]] = True
    rng = random.Random(0)
    avoid = [(0, 1), (6, 1), (0, PASS)]
    for _ in range(20):
        assert random_joint(mask1, mask2, False, rng, avoid, tries=50) == (6, PASS)
    assert random_joint(mask1, mask2, False, rng, avoid + [(6, PASS)]) is None


@needs_sim
def test_recorded_search_shard_replays_and_trains(tmp_path):
    logging.disable(logging.WARNING)
    belief = _belief()
    if belief is None or not hasattr(belief, "sample_set"):
        pytest.skip("needs the set-library belief")
    torch.manual_seed(0)
    vocab = default_vocab()
    net = BattleNet(vocab).eval()
    policy = SearchPolicy(net, ObsEncoder(vocab, belief=belief), ActionFeaturizer(belief=belief), k_ours=2,
                          k_theirs=2, samples=1, fair=True, explore=1, play_temp=0.05, explore_turns=2,
                          record=True)
    teams = load_packed_teams(POOL)
    rng = random.Random(0)
    worker = SimWorker()
    env = SelfPlayEnv([worker], lambda: tuple(rng.sample(teams, 2)), battles_per_worker=2, max_battles=2, seed=0)
    open_, done = {}, []
    try:
        while not env.done:
            batch = env.recv()
            for f in batch.finished:
                policy.forget(f.battle_id)
                for side in ("p1", "p2"):
                    if open_.get((f.battle_id, side)):
                        done.append((open_.pop((f.battle_id, side)), f.reward(side)))
            if batch.decisions:
                actions = policy(batch.decisions)
                for d, step in zip(batch.decisions, policy.last_steps):
                    open_.setdefault((d.battle_id, d.side), []).append(step)
                env.send(batch, actions)
    finally:
        env.close()
    # Both sides searched the same battles: no leaf may be rejected (each side has its own
    # sampled copies in the worker).
    assert policy.stats["rejected"] == 0
    write_shard(tmp_path / "shard.npz", done, {})
    data = prepare(load_shards([tmp_path / "shard.npz"]))
    assert len(data["lengths"]) == 4 and data["lengths"].sum() == len(data["a1"])
    assert data["target"].any()
    t = to_torch(data)
    lengths = torch.from_numpy(data["lengths"])
    with torch.no_grad():
        cand_logp, _, _ = policy_outputs(net, t, lengths)
        logp, _ = net.evaluate_actions(t, t["a1"], torch.from_numpy(data["a2"]).long(), t["mask1"], t["mask2"],
                                       lengths)
    # The played candidate is the action stored, and replaying the memory gives the same
    # log-probability as the PPO path; the policy's own top-2 come first, in order.
    played = cand_logp.gather(1, t["played"][:, None])[:, 0]
    assert torch.allclose(played, logp, atol=1e-5)
    two = data["target"] & (data["n_cand"] >= 2)
    assert np.all(cand_logp[torch.from_numpy(two)][:, 0].numpy() >= cand_logp[torch.from_numpy(two)][:, 1].numpy() - 1e-5)
    # One optimiser step on the losses runs and gives finite values.
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    out = losses(net, None, t, lengths, temp=0.05, renorm=False, value_mix=0.5)
    (out["policy_loss"] + out["value_loss"]).backward()
    opt.step()
    assert all(torch.isfinite(v).all() for v in out.values())


def test_widened_student_keeps_rare_moves_and_loads(tmp_path):
    from champions_rl.config import FORMAT_ID
    from champions_rl.distill import make_student, parse_net_overrides
    from champions_rl.rl.network import NetConfig
    from champions_rl.rl.trainer import load_policy

    vocab = default_vocab()
    base = BattleNet(vocab, NetConfig(shared_rare_moves=True))
    base.set_rare_moves([3, 5, 7])
    overrides = parse_net_overrides(["d_model=96", "n_layers=3", "d_ff=192", "head_hidden=96", "memory=96"])
    assert overrides == {"d_model": 96, "n_layers": 3, "d_ff": 192, "head_hidden": 96, "memory": 96}
    with pytest.raises(ValueError):
        parse_net_overrides(["width=3"])
    student = make_student(base, vocab, overrides)
    assert student.cfg.d_model == 96 and student.cfg.shared_rare_moves
    rows = {k: v for k, v in student.state_dict().items() if k.endswith("move_row")}
    assert rows and all(torch.equal(v, base.state_dict()[k]) for k, v in rows.items())
    assert sum(p.numel() for p in student.parameters()) > sum(p.numel() for p in base.parameters())
    # Saved the way scripts/distill.py saves (the student's own config), it loads.
    path = tmp_path / "student.pt"
    torch.save({"net": student.state_dict(), "net_config": student.cfg.to_dict(), "update": "0+d1", "obs": {},
                "vocab_fingerprint": vocab.fingerprint, "format": FORMAT_ID}, path)
    loaded = load_policy(path).net
    assert loaded.cfg == student.cfg
    assert all(torch.equal(v, student.state_dict()[k]) for k, v in loaded.state_dict().items())


def test_two_turn_search_plays_both_sides():
    """depth=2 on both sides of the same battles (fair): the worker keeps each side's
    first-turn positions apart, every second-turn leaf is accepted, and both turns count."""
    logging.disable(logging.WARNING)
    belief = _belief()
    if belief is None or not hasattr(belief, "sample_set"):
        pytest.skip("needs the set-library belief")
    torch.manual_seed(0)
    vocab = default_vocab()
    net = BattleNet(vocab).eval()
    policy = SearchPolicy(net, ObsEncoder(vocab, belief=belief), ActionFeaturizer(belief=belief), k_ours=2,
                          k_theirs=2, samples=1, fair=True, depth=2)
    teams = load_packed_teams(POOL)
    rng = random.Random(0)
    env = SelfPlayEnv([SimWorker()], lambda: tuple(rng.sample(teams, 2)), battles_per_worker=1, max_battles=1, seed=0)
    try:
        while not env.done:
            batch = env.recv()
            for f in batch.finished:
                policy.forget(f.battle_id)
            if batch.decisions:
                env.send(batch, policy(batch.decisions))
    finally:
        env.close()
    assert policy.stats["rejected"] == 0 and policy.stats["rejected2"] == 0
    assert policy.stats["leaves2"] > policy.stats["leaves"]
    assert env.stats["invalid"] == 0
