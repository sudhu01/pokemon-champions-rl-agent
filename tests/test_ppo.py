"""PPO battle-model training: returns, network consistency, and a short end-to-end run.

The unit tests check GAE and the shaped rewards on hand-made episodes, and that the
policy memory gives the same states stepped one decision at a time as replayed over a
whole trajectory. The integration tests play real battles: the network must only pick
legal actions, the training pass (replaying trajectories through the memory) must
reproduce the log-probabilities the acting pass sampled with, and a two-update run must
checkpoint, resume and keep counting.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import pytest
import torch

from champions_rl.config import DEX_DIR, FORMAT_ID, SHOWDOWN_DIR, TEAMS_DIR
from champions_rl.env import SelfPlayEnv, run_policies
from champions_rl.env.encoder import F_HP, MON_FEATURES, ObsEncoder
from champions_rl.env.vocab import default_vocab
from champions_rl.rl import ActionFeaturizer, BattleNet, TorchPolicy, gae, hp_potential, rewards_of
from champions_rl.rl.network import ACTOR_KEYS, MEMORY_KEYS, NO_ACTION
from champions_rl.rl.policy import to_tensors
from champions_rl.rl.ppo import Trajectory, collate
from champions_rl.rl.trainer import TrainConfig, Trainer, load_policy
from champions_rl.sim import SimWorker
from champions_rl.teams import load_packed_teams

POOL = TEAMS_DIR / f"pool_{FORMAT_ID}.jsonl"
needs_sim = pytest.mark.skipif(
    not (SHOWDOWN_DIR / "dist" / "sim").exists() or not (DEX_DIR / "legal.json").exists() or not POOL.exists(),
    reason="needs the Showdown build, dex export and team pool",
)
POLICY_KEYS = ACTOR_KEYS + MEMORY_KEYS


def _belief():
    """The coherent set-library belief if built, else the independent usage one."""
    from champions_rl.setlib import library_path
    from champions_rl.usage import load_belief

    try:
        if library_path().exists():
            return load_belief(library=str(library_path()))
        return load_belief(download=False)
    except FileNotFoundError:
        return None


def _play(policy, n_battles, seed, workers=2, concurrency=8):
    """Self-play with `policy` on both sides; returns trajectories (in decision order) and the env."""
    teams = load_packed_teams(POOL)
    rng = random.Random(seed)
    trajs = {}

    def act(decisions):
        out = policy.act(decisions, critic=True)
        for j, d in enumerate(decisions):
            trajs.setdefault((d.battle_id, d.side), Trajectory()).steps.append(out.step(j))
        return out.actions

    sims = [SimWorker() for _ in range(workers)]
    try:
        env = SelfPlayEnv(sims, lambda: tuple(rng.sample(teams, 2)), battles_per_worker=concurrency,
                          max_battles=n_battles, seed=seed)
        finished = run_policies(env, {"p1": act, "p2": act})
    finally:
        for w in sims:
            w.close()
    return list(trajs.values()), env, finished


def _replay(net, data, lengths):
    t = to_tensors(data, POLICY_KEYS, torch.device("cpu"))
    with torch.no_grad():
        return net.evaluate_actions(t, torch.from_numpy(data["a1"]).long(), torch.from_numpy(data["a2"]).long(),
                                    torch.from_numpy(data["mask1"]), torch.from_numpy(data["mask2"]),
                                    torch.from_numpy(lengths))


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
    # Random final layer so the policy isn't uniform and the checks below mean something;
    # likewise the memory's output, which starts at zero.
    torch.nn.init.normal_(model.score[-1].weight, std=0.5)
    torch.nn.init.normal_(model.mem_out.weight, std=0.5)
    model.eval()
    return model


def test_memory_steps_match_sequence_replay(net):
    torch.manual_seed(1)
    lengths = torch.tensor([3, 1, 5])
    x = torch.randn(int(lengths.sum()), net.cfg.d_model)
    with torch.no_grad():
        replay = net.sequence_memory(x, lengths)
        stepped = []
        for xs in torch.split(x, lengths.tolist()):
            h = net.initial_state(1)
            for t in range(len(xs)):
                h = net.memory_step(xs[t:t + 1], h)
                stepped.append(h)
    torch.testing.assert_close(replay, torch.cat(stepped))


@needs_sim
def test_policy_plays_legal_moves_and_logp_matches(net):
    logging.disable(logging.WARNING)
    belief = _belief()
    policy = TorchPolicy(net, ObsEncoder(belief=belief), ActionFeaturizer(belief=belief), seed=3)
    trajs, env, finished = _play(policy, 40, seed=2)
    assert len(finished) == 40
    assert env.stats["invalid"] == 0 and env.stats["auto"] == 0
    assert policy.featurizer.failures == 0
    assert len(policy.memory) == 80  # one state per (battle, side) until told the battle is over
    for battle_id in {f.battle_id for f in finished}:
        policy.forget(battle_id)
    assert not policy.memory

    data = collate(trajs)
    a1, a2, m1, m2 = data["a1"], data["a2"], data["mask1"], data["mask2"]
    assert m1[np.arange(len(a1)), a1].all() and m2[np.arange(len(a2)), a2].all()
    # The first decision of each trajectory has no previous action; later ones have the last one taken.
    starts = np.concatenate(([0], np.cumsum(data["lengths"])[:-1]))
    later = np.setdiff1d(np.arange(len(a1)), starts)
    assert (data["prev_a1"][starts] == NO_ACTION).all() and (data["prev_a2"][starts] == NO_ACTION).all()
    assert (data["prev_a1"][later] == a1[later - 1]).all() and (data["prev_a2"][later] == a2[later - 1]).all()
    lp, ent = _replay(net, data, data["lengths"])
    np.testing.assert_allclose(lp.numpy(), data["logp"], atol=1e-4)
    # Replaying each step as its own trajectory loses the memory and changes the policy.
    lp_alone, _ = _replay(net, data, np.ones(len(a1), dtype=np.int64))
    assert np.abs(lp_alone.numpy() - data["logp"]).max() > 1e-2
    with torch.no_grad():
        values = net.value({k: torch.from_numpy(v) for k, v in data.items() if k not in ("lengths",)})
    assert torch.isfinite(ent).all() and torch.isfinite(values).all()
    # Action features carry real damage numbers for most move decisions.
    assert (data["action_feats"][..., 0:2].max(axis=(1, 2, 3)) > 0).mean() > 0.5


@needs_sim
def test_short_training_run_checkpoints_and_resumes(tmp_path):
    logging.disable(logging.WARNING)
    cfg = TrainConfig(run_dir=str(tmp_path / "run"), teams=str(POOL), workers=2, battles_per_worker=8,
                      rollout_steps=300, total_updates=1, eval_every=0, eval_matchups=20, checkpoint_every=1,
                      snapshot_every=1, league_prob=0.5, update_threads=2, ppo={"minibatch": 128, "epochs": 2},
                      net={"shared_rare_moves": True}, eval_source=None)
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
    # Rare moves share one embedding row, and the map survives the checkpoint.
    rows = policy.net.actor_torso.rows.move_row
    assert (rows == len(rows)).sum() > 100 and (rows < len(rows)).sum() > 100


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

    from champions_rl.rl.ppo import PPOConfig, ppo_update

    net = copy.deepcopy(net)  # the fixture is shared across tests; this one trains it
    logging.disable(logging.WARNING)
    trajs, _, _ = _play(TorchPolicy(net, greedy=False, seed=0), 4, seed=0, workers=1, concurrency=4)
    data = collate(trajs)
    n = len(data["a1"])
    before, _ = _replay(net, data, data["lengths"])
    critic_before = [p.detach().clone() for p in net.critic_torso.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    out = ppo_update(net, opt, data, np.zeros(n, np.float32), np.ones(n, np.float32),
                     PPOConfig(epochs=0, value_epochs=2, minibatch=64), np.random.default_rng(0))
    after, _ = _replay(net, data, data["lengths"])
    assert torch.allclose(before, after)
    assert "value_loss_extra" in out
    assert any(not torch.equal(b, p) for b, p in zip(critic_before, net.critic_torso.parameters()))


# --- critic options (no simulator needed) --------------------------------------------------


def _blank_obs(n: int, seed: int = 0):
    from champions_rl.env.encoder import FIELD_FEATURES, STATE_ROWS

    rng = np.random.default_rng(seed)
    return {"mon_ids": np.zeros((n, 10, 7), np.int32),
            "mon_feats": rng.random((n, 10, MON_FEATURES), dtype=np.float32),
            "field": rng.random((n, FIELD_FEATURES), dtype=np.float32),
            "opp_exact_ids": np.zeros((n, STATE_ROWS - 4, 7), np.int32),
            "opp_exact_feats": rng.random((n, STATE_ROWS - 4, MON_FEATURES), dtype=np.float32)}


def test_critic_view_and_size():
    from champions_rl.rl.network import NetConfig

    torch.manual_seed(0)
    keys = ("mon_ids", "mon_feats", "field", "opp_exact_ids", "opp_exact_feats")
    obs = _blank_obs(4)
    other = dict(obs, opp_exact_feats=obs["opp_exact_feats"] + 1.0)  # different hidden information
    full = BattleNet(default_vocab()).eval()
    actor = BattleNet(default_vocab(), NetConfig(critic_view="actor")).eval()
    with torch.no_grad():
        assert not torch.allclose(full.value(to_tensors(obs, keys, torch.device("cpu"))),
                                  full.value(to_tensors(other, keys, torch.device("cpu"))))
        assert torch.equal(actor.value(to_tensors(obs, keys, torch.device("cpu"))),
                           actor.value(to_tensors(other, keys, torch.device("cpu"))))

    big = BattleNet(default_vocab(), NetConfig(critic_d_model=128, critic_layers=3))
    assert big.actor_torso.norm.normalized_shape == (64,) and big.critic_torso.norm.normalized_shape == (128,)
    assert len(big.critic_torso.mixer.layers) == 3 and big.critic_torso.mixer.layers[0].linear1.out_features == 256
    assert big.value(to_tensors(obs, keys, torch.device("cpu"))).shape == (4,)
    critic = {id(p) for p in big.critic_parameters()}
    assert critic == {id(p) for p in big.critic_torso.parameters()} | {id(p) for p in big.value_head.parameters()}
    with pytest.raises(ValueError):
        BattleNet(default_vocab(), NetConfig(critic_view="nope"))


def test_split_critic_optimizer_and_layout_change():
    from champions_rl.rl.ppo import PPOConfig, clip_gradients, load_optimizer, make_optimizer, set_learning_rates

    torch.manual_seed(0)
    model = BattleNet(default_vocab())
    single_cfg, split_cfg = PPOConfig(), PPOConfig(critic_lr=1e-3, critic_max_grad_norm=2.0)
    single = make_optimizer(model, single_cfg)
    split = make_optimizer(model, split_cfg)
    assert len(single.param_groups) == 1 and [g["lr"] for g in split.param_groups] == [3e-4, 1e-3]
    a, c = (list(map(id, g["params"])) for g in split.param_groups)
    assert not set(a) & set(c) and len(a) + len(c) == len(list(model.parameters()))

    # Separate clipping: a huge actor gradient no longer shrinks the critic's.
    for p in model.parameters():
        p.grad = torch.full_like(p, 100.0)
    for p in model.critic_parameters():
        p.grad = torch.full_like(p, 1e-4)
    before = [p.grad.clone() for p in model.critic_parameters()]
    clip_gradients(model, split_cfg)
    assert all(torch.equal(b, p.grad) for b, p in zip(before, model.critic_parameters()))
    clip_gradients(model, single_cfg)
    assert not all(torch.equal(b, p.grad) for b, p in zip(before, model.critic_parameters()))

    # Adam moments survive switching the layout on resume, in both directions.
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    single.step()
    p0 = model.value_head[0].weight
    moments = single.state[p0]["exp_avg"].clone()
    load_optimizer(split, single.state_dict(), model, split_cfg)
    set_learning_rates(split, split_cfg)
    assert torch.equal(split.state[p0]["exp_avg"], moments) and split.param_groups[1]["lr"] == 1e-3
    back = make_optimizer(model, single_cfg)
    load_optimizer(back, split.state_dict(), model, single_cfg)
    assert torch.equal(back.state[p0]["exp_avg"], moments)


# --- paired games -----------------------------------------------------------------------


def test_paired_matchups_swap_seats_later():
    from champions_rl.rl.trainer import PairedMatchups, paired_reward, team_of

    class Sampler:
        n = 0

        def __call__(self):
            Sampler.n += 1
            return f"A{Sampler.n}", f"B{Sampler.n}"

        def size(self):
            return 0

    sched = PairedMatchups(Sampler(), seed=0, min_gap=16, pool=64)
    games = [(i, sched()) for i in range(3000)]
    by_pair = {}
    for i, m in games:
        by_pair.setdefault(m.pair, {})[m.game] = (i, m)
    complete = [g for g in by_pair.values() if len(g) == 2]
    assert len(complete) > 1000
    gaps = []
    for g in complete:
        (i0, m0), (i1, m1) = g[0], g[1]
        assert (m1.p1, m1.p2) == (m0.p2, m0.p1) and m1.seed == m0.seed
        assert m1.picks == {"p1": m0.picks["p2"], "p2": m0.picks["p1"]}  # each team brings the same four
        gaps.append(i1 - i0)
    assert min(gaps) >= 16 and len(set(gaps)) > 20  # never straight after, and at random
    assert len(sched.pending) <= 64 + 16
    # Team A plays p1 in game 0 and p2 in game 1; credit is relative to the same team's other game.
    assert team_of("p1", 0) == "A" == team_of("p2", 1) and team_of("p2", 0) == "B" == team_of("p1", 1)
    assert paired_reward(1.0, 1.0) == 0.0 and paired_reward(1.0, -1.0) == 1.0 and paired_reward(-1.0, 0.0) == -0.5


@needs_sim
def _collect_paired(tmp_path, paired_credit):
    logging.disable(logging.WARNING)
    cfg = TrainConfig(run_dir=str(tmp_path / "run"), teams=str(POOL), workers=2, battles_per_worker=8,
                      rollout_steps=400, total_updates=1, eval_every=0, league_prob=0.0, pair_min_gap=4,
                      eval_matchups=20, eval_source=None, paired_credit=paired_credit)
    trainer = Trainer(cfg)
    env = SelfPlayEnv([SimWorker(), SimWorker()], trainer.matchups, battles_per_worker=8, seed=0)
    trainer.env = env
    stats = {k: 0.0 for k in ("battles", "turns", "act_seconds", "opp_seconds")}
    try:
        while trainer.done_steps < cfg.rollout_steps:
            batch = env.recv()
            trainer._finish(batch, stats)
            if batch.decisions:
                env.send(batch, trainer._step(batch, stats))
    finally:
        env.close()
    assert env.stats["invalid"] == 0
    return trainer


def test_paired_games_credit_own_result_by_default(tmp_path):
    trainer = _collect_paired(tmp_path, paired_credit=False)
    rewards = [t.reward for t in trainer.done]
    assert set(rewards) <= {-1.0, 0.0, 1.0}  # each game's own result
    assert not trainer.pair_waiting  # nothing waits for its partner
    assert all(len(r) == 1 for r in trainer.pair_results.values())  # finished pairs are cleaned up
    m = trainer.matchups
    assert m.next_pair > len(trainer.pair_results) + len(m.pending)  # some pairs played both games


def test_paired_games_credit_relative_to_the_other_game(tmp_path):
    trainer = _collect_paired(tmp_path, paired_credit=True)
    rewards = [t.reward for t in trainer.done]
    assert set(rewards) <= {-1.0, -0.5, 0.0, 0.5, 1.0}
    assert 0.0 in rewards  # some matchups were won by the same team twice
    assert abs(sum(rewards)) < 1e-9  # mirror games: every pair's credit cancels out
    assert len(trainer.done) % 4 == 0  # released per pair: two games x two learner sides
