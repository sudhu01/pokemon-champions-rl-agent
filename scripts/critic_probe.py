"""Is the critic undertrained, or close to what can be predicted at all?

Plays `--decisions` learner decisions with a run's frozen checkpoint, against the same
opponent mix it trained with (mirror, league snapshots, baselines), splits the battles
80/20 (both sides of a battle land on the same side of the split) and trains critics on
the 80% for many epochs. After each epoch it prints explained variance (EV) on both
parts. Every variant fits the same fixed targets, so the numbers compare directly.

Variants (`--variants`):
  ckpt      the checkpoint's critic as it is, untrained: the reference
  continue  the checkpoint's critic, trained further on this data
  fresh     a new critic, same size and inputs
  big       a new critic, `--big-width` wide with `--big-layers` layers
  actor     a new critic that sees only the actor's observation (no hidden opponent info)

Reading it:
  * continue / fresh / big end well above ckpt on the held-out 20%: the critic in the
    run was undertrained (more value epochs, its own learning rate, more data or a
    bigger critic should help);
  * they end near ckpt: that is close to the noise ceiling for this policy, and the
    critic isn't what holds training back;
  * actor vs fresh: what seeing the opponent's hidden information is worth.

Targets: the discounted return with the run's last shaping coefficient and lambda = 1
(the real result plus HP shaping, no bootstrapping), so no target depends on a critic.
The "outcome" column is EV against the final result alone (+1 / -1 / 0). The training
log's EV is measured against lambda = 0.95 returns, which bootstrap from the critic and
so are easier to predict; the probe prints that number for the checkpoint's critic too.

The collected data is saved to `<out>/<run>_<decisions>.npz`; `--data` reuses it.

Usage:
    uv run python scripts/critic_probe.py runs/ppo/cpu5
    uv run python scripts/critic_probe.py runs/ppo/cpu5 --data runs/probe/cpu5_60000.npz --variants big --epochs 40
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from champions_rl.config import PROJECT_ROOT
from champions_rl.env.selfplay import SelfPlayEnv
from champions_rl.env.vocab import default_vocab
from champions_rl.rl.features import hp_potential
from champions_rl.rl.network import CRITIC_KEYS, BattleNet, NetConfig
from champions_rl.rl.policy import to_tensors
from champions_rl.rl.ppo import Trajectory, explained_variance, gae, rewards_of
from champions_rl.rl.trainer import TrainConfig, Trainer
from champions_rl.sim.worker import SimWorker

KEYS = tuple(k for k in CRITIC_KEYS if k != "action_feats")  # what `BattleNet.value` reads
VARIANTS = ("ckpt", "continue", "fresh", "big", "actor")


# --- data -------------------------------------------------------------------------------


def collect(trainer: Trainer, n: int, workers: int, concurrency: int) -> List[Trajectory]:
    """Finished learner trajectories holding at least n decisions, played by the frozen net."""
    sims = [SimWorker() for _ in range(workers)]
    env = SelfPlayEnv(sims, trainer.teams, battles_per_worker=concurrency,
                      seed=trainer.rng.randrange(2 ** 31), id_prefix="probe-")
    stats = {k: 0.0 for k in ("battles", "turns", "act_seconds", "opp_seconds")}
    t0, last = time.perf_counter(), 0.0
    try:
        while trainer.done_steps < n:
            batch = env.recv()
            trainer._finish(batch, stats)
            if batch.decisions:
                env.send(batch, trainer._step(batch, stats))
            if time.perf_counter() - last > 30:
                last = time.perf_counter()
                print(f"  {trainer.done_steps:,} / {n:,} decisions, {int(stats['battles']):,} battles, "
                      f"{last - t0:.0f}s", flush=True)
    finally:
        env.close()
    return trainer.done


def to_arrays(trajectories: Sequence[Trajectory]) -> Dict[str, np.ndarray]:
    steps = [s for t in trajectories for s in t.steps]
    out = {k: np.stack([s[k] for s in steps]) for k in KEYS}
    lengths = np.array([len(t) for t in trajectories])
    battles = {b: i for i, b in enumerate(dict.fromkeys(t.battle_id for t in trajectories))}
    out["lengths"] = lengths
    out["battle"] = np.repeat(np.array([battles[t.battle_id] for t in trajectories]), lengths)
    out["episode_end"] = np.zeros(len(steps), dtype=bool)
    out["episode_end"][np.cumsum(lengths) - 1] = True
    out["final_reward"] = np.repeat(np.array([t.reward for t in trajectories], dtype=np.float32), lengths)
    out["phi"] = hp_potential(out["mon_feats"]).astype(np.float32)
    return out


def split(data: Dict[str, np.ndarray], test_share: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Step indices of the train and test battles."""
    battles = np.unique(data["battle"])
    rng = np.random.default_rng(seed)
    test = set(rng.choice(battles, size=int(round(test_share * len(battles))), replace=False).tolist())
    is_test = np.array([b in test for b in data["battle"]])
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


# --- critics ----------------------------------------------------------------------------


@torch.no_grad()
def predict(net: BattleNet, data: Dict[str, np.ndarray], idx: np.ndarray, chunk: int = 4096) -> np.ndarray:
    out = []
    for i in range(0, len(idx), chunk):
        part = {k: data[k][idx[i:i + chunk]] for k in KEYS}
        out.append(net.value(to_tensors(part, KEYS, torch.device("cpu"))).numpy())
    return np.concatenate(out)


def fit(name: str, net: BattleNet, data: Dict[str, np.ndarray], target: np.ndarray, train: np.ndarray,
        test: np.ndarray, epochs: int, lr: float, minibatch: int, seed: int) -> List[Dict[str, float]]:
    """Train only the critic; EV on train and test before and after every epoch."""
    params = net.critic_parameters()
    opt = torch.optim.Adam(params, lr=lr, eps=1e-5)
    rng = np.random.default_rng(seed)
    outcome = data["final_reward"]
    history = []

    def record(epoch: int, seconds: float) -> None:
        net.eval()
        v_tr, v_te = predict(net, data, train), predict(net, data, test)
        row = {"epoch": epoch, "train_ev": explained_variance(v_tr, target[train]),
               "test_ev": explained_variance(v_te, target[test]),
               "test_outcome_ev": explained_variance(v_te, outcome[test]), "seconds": seconds}
        history.append(row)
        print(f"  {name:8s} epoch {epoch:3d} | train EV {row['train_ev']:.3f} | test EV {row['test_ev']:.3f} "
              f"| test outcome EV {row['test_outcome_ev']:.3f} | {seconds:.0f}s", flush=True)

    record(0, 0.0)
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(train)
        for start in range(0, len(order), minibatch):
            idx = order[start:start + minibatch]
            if len(idx) < minibatch // 4:
                continue
            mb = to_tensors({k: data[k][idx] for k in KEYS}, KEYS, torch.device("cpu"))
            loss = 0.5 * (net.value(mb) - torch.from_numpy(target[idx])).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
        record(epoch, time.perf_counter() - t0)
    return history


def fresh_net(base: BattleNet, overrides: Dict[str, object], seed: int) -> BattleNet:
    """A new network with the checkpoint's config plus `overrides` and the same rare-move map."""
    torch.manual_seed(seed)
    cfg = NetConfig(**{**base.cfg.to_dict(), **overrides})
    net = BattleNet(default_vocab(), cfg)
    if cfg.shared_rare_moves:
        rows = base.actor_torso.rows.move_row
        net.set_rare_moves(torch.nonzero(rows == len(rows)).flatten().tolist())
    return net


# --- main -------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run directory (uses <run>/checkpoints/latest.pt)")
    parser.add_argument("--decisions", type=int, default=60000, help="learner decisions to collect")
    parser.add_argument("--data", help="reuse a saved .npz instead of collecting")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--test-share", type=float, default=0.2)
    parser.add_argument("--big-width", type=int, default=128)
    parser.add_argument("--big-layers", type=int, default=3)
    parser.add_argument("--shaping", type=float, default=None, help="shaping coefficient (default: the run's last)")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--threads", type=int, default=6, help="torch threads while fitting")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "probe"))
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    run = Path(args.run)
    ckpt_path = run / "checkpoints" / "latest.pt"
    ckpt = torch.load(ckpt_path, weights_only=False)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The run's own trainer, pointed at a scratch directory so nothing in the run changes.
    cfg = TrainConfig(**{**ckpt["config"], "run_dir": str(out_dir / f"{run.name}_trainer")})
    trainer = Trainer(cfg)
    trainer._load(ckpt_path)
    # _load restores the run's random states; reseed so --seed picks the battles.
    for i, rng in enumerate((trainer.rng, trainer.teams.rng, trainer.league.rng)):
        rng.seed(args.seed + 1000 + i)
    trainer.learner.generator.manual_seed(args.seed + 1003)
    shaping = trainer.shaping_coef() if args.shaping is None else args.shaping
    gamma, lam = trainer.ppo_cfg.gamma, trainer.ppo_cfg.gae_lambda
    print(f"{ckpt_path} | update {trainer.update} | shaping {shaping:.2f} | gamma {gamma} | lambda {lam}", flush=True)

    if args.data:
        data = dict(np.load(args.data))
        print(f"loaded {args.data}: {len(data['episode_end']):,} decisions", flush=True)
    else:
        torch.set_num_threads(cfg.threads)
        t0 = time.perf_counter()
        data = to_arrays(collect(trainer, args.decisions, args.workers, args.concurrency))
        path = out_dir / f"{run.name}_{args.decisions}.npz"
        np.savez(path, **data)
        print(f"collected {len(data['episode_end']):,} decisions in {time.perf_counter() - t0:.0f}s -> {path}",
              flush=True)
    torch.set_num_threads(args.threads)

    target = rewards_of(data, gamma, shaping)
    target = gae(target, np.zeros_like(target), data["episode_end"], gamma, 1.0)  # lambda 1, no critic: returns
    train, test = split(data, args.test_share, args.seed)
    print(f"{len(np.unique(data['battle'])):,} battles, {int(data['episode_end'].sum()):,} trajectories | "
          f"train {len(train):,} / test {len(test):,} decisions | target mean {target.mean():+.3f}, "
          f"std {target.std():.3f}", flush=True)

    base = trainer.net
    base.eval()
    v = predict(base, data, np.arange(len(target)))
    rewards = rewards_of(data, gamma, shaping)
    lam_returns = gae(rewards, v, data["episode_end"], gamma, lam) + v
    print(f"checkpoint critic, training-log EV (lambda {lam} returns, all data): "
          f"{explained_variance(v, lam_returns):.3f}", flush=True)

    results: Dict[str, List[Dict[str, float]]] = {}
    for name in args.variants:
        if name == "ckpt":
            results[name] = fit(name, base, data, target, train, test, 0, args.lr, args.minibatch, args.seed)
            continue
        if name == "continue":
            net = fresh_net(base, {}, args.seed)
            net.load_state_dict(base.state_dict())
        elif name == "fresh":
            net = fresh_net(base, {}, args.seed)
        elif name == "big":
            net = fresh_net(base, {"critic_d_model": args.big_width, "critic_layers": args.big_layers}, args.seed)
        else:
            net = fresh_net(base, {"critic_view": "actor"}, args.seed)
        n_params = sum(p.numel() for p in net.critic_parameters())
        print(f"{name}: {n_params:,} critic parameters", flush=True)
        results[name] = fit(name, net, data, target, train, test, args.epochs, args.lr, args.minibatch, args.seed)

    print("\nheld-out EV (return target / outcome only):")
    print(f"  {'variant':8s} | {'start':>13s} | {'best':>20s} | {'last':>13s} | train EV at last")
    for name, hist in results.items():
        best = max(hist, key=lambda r: r["test_ev"])
        first, last = hist[0], hist[-1]
        print(f"  {name:8s} | {first['test_ev']:.3f} / {first['test_outcome_ev']:.3f} | "
              f"{best['test_ev']:.3f} / {best['test_outcome_ev']:.3f} (ep {best['epoch']:2d}) | "
              f"{last['test_ev']:.3f} / {last['test_outcome_ev']:.3f} | {last['train_ev']:.3f}", flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report = out_dir / f"{run.name}_probe_{stamp}.json"
    report.write_text(json.dumps({"checkpoint": str(ckpt_path), "update": trainer.update, "shaping": shaping,
                                  "decisions": int(len(target)), "train": int(len(train)), "test": int(len(test)),
                                  "args": vars(args), "results": results}, indent=2), encoding="utf-8")
    print(f"-> {report}", flush=True)


if __name__ == "__main__":
    main()
