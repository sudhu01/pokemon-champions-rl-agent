"""PPO battle-model training: returns, network consistency, and a short end-to-end run.

The unit tests check GAE and the shaped rewards on hand-made episodes. The integration
tests play real battles: the network must only pick legal actions, the training pass
must reproduce the log-probabilities the acting pass sampled with, and a two-update run
must checkpoint, resume and keep counting.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import pytest
import torch

from champions_rl.config import DEX_DIR, FORMAT_ID, SHOWDOWN_DIR, TEAMS_DIR
from champions_rl.env import SelfPlayEnv, run_policies
from champions_rl.env.encoder import F_HP, MON_FEATURES
from champions_rl.env.vocab import default_vocab
from champions_rl.rl import BattleNet, TorchPolicy, gae, hp_potential, rewards_of
from champions_rl.rl.network import ACTOR_KEYS
from champions_rl.rl.policy import to_tensors
from champions_rl.rl.trainer import TrainConfig, Trainer, load_policy
from champions_rl.sim import SimWorker
from champions_rl.teams import load_packed_teams

POOL = TEAMS_DIR / f"pool_{FORMAT_ID}.jsonl"
needs_sim = pytest.mark.skipif(
    not (SHOWDOWN_DIR / "dist" / "sim").exists() or not (DEX_DIR / "legal.json").exists() or not POOL.exists(),
    reason="needs the Showdown build, dex export and team pool",
)


# --- returns ----------------------------------------------------------------------------


def test_gae_matches_direct_computation():
    rewards = np.array([0.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32)
    values = np.array([0.1, 0.2, 0.5, -0.3, -0.6], dtype=np.float32)
    end = np.array([False, False, True, False, True])
    gamma, lam = 0.9, 0.8
    adv = gae(rewards, values, end, gamma, lam)
    expected = []
    for lo, hi in ((0, 3), (3, 5)):
        for t in range(lo, hi):
            total, coef = 0.0, 1.0
            for k in range(t, hi):
                nv = values[k + 1] if k + 1 < hi else 0.0
                total += coef * (rewards[k] + gamma * nv - values[k])
                coef *= gamma * lam
            expected.append(total)
    np.testing.assert_allclose(adv, expected, rtol=1e-5)
    # lambda = 1: advantage = discounted return - value.
    adv1 = gae(rewards, values, end, gamma, 1.0)
    np.testing.assert_allclose(adv1[0], gamma ** 2 * 1.0 - values[0], rtol=1e-5)


def test_shaping_is_potential_based():
    """With gamma = 1 the shaping terms telescope: an episode's shaped rewards add up to
    its outcome minus the potential of its first state, whatever happens in between."""
    rng = np.random.default_rng(0)
    phi = rng.uniform(-1, 1, 7).astype(np.float32)
    end = np.array([False, False, False, True, False, False, True])
    final = np.array([1, 1, 1, 1, -1, -1, -1], dtype=np.float32)
    data = {"phi": phi, "episode_end": end, "final_reward": final}
    r = rewards_of(data, gamma=1.0, shaping=0.5)
    assert r[:4].sum() == pytest.approx(1.0 - 0.5 * phi[0], abs=1e-6)
    assert r[4:].sum() == pytest.approx(-1.0 - 0.5 * phi[4], abs=1e-6)
    np.testing.assert_array_equal(rewards_of(data, 0.99, 0.0), np.where(end, final, 0.0))


def test_hp_potential_is_zero_at_start():
    feats = np.zeros((2, 10, MON_FEATURES), dtype=np.float32)
    feats[:, :, F_HP] = 1.0
    feats[1, 0, F_HP] = 0.0  # we lost a Pokémon's worth of HP
    feats[1, 4, F_HP] = 0.5  # they lost half of one
    np.testing.assert_allclose(hp_potential(feats), [0.0, (3.0 - 3.5) / 4], atol=1e-6)


# --- network on real battles ------------------------------------------------------------


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    model = BattleNet(default_vocab())
    # Random final layer so the policy isn't uniform and the checks below mean something.
    torch.nn.init.normal_(model.score[-1].weight, std=0.5)
    model.eval()
    return model


@needs_sim
def test_policy_plays_legal_moves_and_logp_matches(net):
    logging.disable(logging.WARNING)
    teams = load_packed_teams(POOL)
    rng = random.Random(1)
    policy = TorchPolicy(net, seed=3)
    seen = []

    def act(decisions):
        out = policy.act(decisions, critic=True)
        seen.append(out)
        return out.actions

    workers = [SimWorker(), SimWorker()]
    try:
        env = SelfPlayEnv(workers, lambda: tuple(rng.sample(teams, 2)), battles_per_worker=8, max_battles=40, seed=2)
        finished = run_policies(env, {"p1": act, "p2": act})
    finally:
        for w in workers:
            w.close()
    assert len(finished) == 40
    assert env.stats["invalid"] == 0 and env.stats["auto"] == 0
    assert policy.featurizer.failures == 0

    obs = {k: np.concatenate([o.obs[k] for o in seen]) for k in seen[0].obs}
    a1 = np.concatenate([o.a1 for o in seen])
    a2 = np.concatenate([o.a2 for o in seen])
    m1 = np.concatenate([o.mask1 for o in seen])
    m2 = np.concatenate([o.mask2 for o in seen])
    logp = np.concatenate([o.logp for o in seen])
    assert m1[np.arange(len(a1)), a1].all() and m2[np.arange(len(a2)), a2].all()
    with torch.no_grad():
        lp, ent = net.evaluate_actions(to_tensors(obs, ACTOR_KEYS, torch.device("cpu")), torch.from_numpy(a1).long(),
                                       torch.from_numpy(a2).long(), torch.from_numpy(m1), torch.from_numpy(m2))
        values = net.value({k: torch.from_numpy(v) for k, v in obs.items()})
    np.testing.assert_allclose(lp.numpy(), logp, atol=1e-4)
    assert torch.isfinite(ent).all() and torch.isfinite(values).all()
    # Action features carry real damage numbers for most move decisions.
    assert (obs["action_feats"][..., 0:2].max(axis=(1, 2, 3)) > 0).mean() > 0.5


@needs_sim
def test_short_training_run_checkpoints_and_resumes(tmp_path):
    logging.disable(logging.WARNING)
    cfg = TrainConfig(run_dir=str(tmp_path / "run"), teams=str(POOL), workers=2, battles_per_worker=8,
                      rollout_steps=300, total_updates=1, eval_every=0, eval_matchups=20, checkpoint_every=1,
                      snapshot_every=1, league_prob=0.5, update_threads=2, ppo={"minibatch": 128, "epochs": 2})
    Trainer(cfg).train()
    ckpt = tmp_path / "run" / "checkpoints" / "latest.pt"
    assert ckpt.exists() and (tmp_path / "run" / "checkpoints" / "update_00001.pt").exists()
    first = torch.load(ckpt, weights_only=False)
    assert first["update"] == 1 and len(first["league"]) == 2  # the initial net and update 1

    cfg.total_updates = 2
    trainer = Trainer(cfg, resume=True)
    assert trainer.update == 1 and trainer.total_steps == first["total_steps"]
    trainer.train()
    second = torch.load(ckpt, weights_only=False)
    assert second["update"] == 2 and second["total_steps"] > first["total_steps"]
    lines = (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    policy = load_policy(tmp_path / "run" / "checkpoints" / "update_00002.pt")
    assert policy.greedy


def test_league_keeps_evicted_snapshot_while_in_use(net):
    from champions_rl.rl.trainer import League

    league = League(size=2, encoder=None, featurizer=None, seed=0)  # type: ignore[arg-type]
    for update in (0, 5):
        league.add(update, net)
    in_use = league.policy(0)  # a battle is playing snapshot 0
    league.add(10, net)  # evicts snapshot 0 from sampling
    assert [u for u, _ in league.snapshots] == [5, 10]
    league.prune({0})
    assert league.policy(0) is in_use  # still playable until its battles end
    league.prune(set())
    assert 0 not in league.policies


@needs_sim
def test_baseline_opponents_are_played_and_scored(tmp_path):
    logging.disable(logging.WARNING)
    cfg = TrainConfig(run_dir=str(tmp_path / "run"), teams=str(POOL), workers=2, battles_per_worker=8,
                      rollout_steps=300, total_updates=1, eval_every=0, eval_matchups=20, checkpoint_every=0,
                      league_prob=0.0, baseline_probs={"heuristic": 0.5, "maxdamage": 0.5}, update_threads=2,
                      ppo={"minibatch": 128, "epochs": 1})
    trainer = Trainer(cfg)
    kinds = {trainer._controllers(f"b{i}")["kind"] for i in range(50)}
    assert kinds == {"heuristic", "maxdamage"}  # probabilities sum to 1: no mirror games
    trainer.controllers.clear()
    trainer.train()
    import json
    row = json.loads((tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert "heuristic_score" in row or "maxdamage_score" in row


def test_entropy_and_shaping_schedules(tmp_path):
    cfg = TrainConfig(run_dir=str(tmp_path / "run"), teams=str(POOL), eval_matchups=20, shaping=0.5,
                      shaping_end=0.1, shaping_anneal_updates=10, ent_coef_end=0.005, ent_anneal_updates=10,
                      ppo={"ent_coef": 0.02})
    if not POOL.exists():
        pytest.skip("needs the team pool")
    trainer = Trainer(cfg)
    assert trainer.shaping_coef() == pytest.approx(0.5) and trainer.ent_coef() == pytest.approx(0.02)
    trainer.update = 5
    assert trainer.shaping_coef() == pytest.approx(0.3) and trainer.ent_coef() == pytest.approx(0.0125)
    trainer.update = 50
    assert trainer.shaping_coef() == pytest.approx(0.1) and trainer.ent_coef() == pytest.approx(0.005)


@needs_sim
def test_tactic_counter_sees_heuristic_protect_and_fakeout():
    from champions_rl.baselines import make_baseline
    from champions_rl.eval import EvalSuite, evaluate

    logging.disable(logging.WARNING)
    from champions_rl.teams import load_team_records
    teams = [r["packed"] for r in load_team_records(POOL) if r.get("source") == "usage"]
    suite = EvalSuite.build(teams, n=40, seed=3)
    workers = [SimWorker(), SimWorker()]
    try:
        r = evaluate(suite, make_baseline("heuristic"), make_baseline("maxdamage"), workers)
    finally:
        for w in workers:
            w.close()
    heur, maxd = r.tactics["a"], r.tactics["b"]
    assert heur["n"] > 0 and maxd["n"] > 0
    assert heur["protect"] > maxd["protect"]  # max-damage never chooses Protect over a damaging move
    assert maxd["switch"] == 0.0  # and never switches by choice
    assert abs(sum(heur[c] for c in ("attack", "protect", "fakeout", "speed", "status", "switch")) - 1) < 1e-9


@needs_sim
def test_value_epochs_leave_the_policy_unchanged(net):
    """Critic-only epochs must not move the actor: same log-probs before and after."""
    import copy

    from champions_rl.rl.ppo import PPOConfig, Trajectory, collate, ppo_update

    net = copy.deepcopy(net)  # the fixture is shared across tests; this one trains it
    logging.disable(logging.WARNING)
    teams = load_packed_teams(POOL)
    rng = random.Random(0)
    policy = TorchPolicy(net, greedy=False, seed=0)
    trajs = {}

    def learner(decisions):
        out = policy.act(decisions, critic=True)
        for j, d in enumerate(decisions):
            step = {k: v[j] for k, v in out.obs.items()}
            step.update(mask1=out.mask1[j], mask2=out.mask2[j], a1=out.a1[j], a2=out.a2[j], logp=out.logp[j])
            trajs.setdefault((d.battle_id, d.side), Trajectory()).steps.append(step)
        return out.actions

    workers = [SimWorker()]
    try:
        env = SelfPlayEnv(workers, lambda: tuple(rng.sample(teams, 2)), battles_per_worker=4, max_battles=4)
        run_policies(env, {"p1": learner, "p2": learner})
    finally:
        for w in workers:
            w.close()
    data = collate(list(trajs.values()))
    n = len(data["a1"])
    tensors = to_tensors(data, ACTOR_KEYS, torch.device("cpu"))
    m1, m2 = torch.from_numpy(data["mask1"]), torch.from_numpy(data["mask2"])
    a1, a2 = torch.from_numpy(data["a1"]).long(), torch.from_numpy(data["a2"]).long()
    before, _ = net.evaluate_actions(tensors, a1, a2, m1, m2)
    critic_before = [p.detach().clone() for p in net.critic_torso.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    out = ppo_update(net, opt, data, np.zeros(n, np.float32), np.ones(n, np.float32),
                     PPOConfig(epochs=0, value_epochs=2, minibatch=64), np.random.default_rng(0))
    after, _ = net.evaluate_actions(tensors, a1, a2, m1, m2)
    assert torch.allclose(before, after)
    assert "value_loss_extra" in out
    assert any(not torch.equal(b, p) for b, p in zip(critic_before, net.critic_torso.parameters()))
