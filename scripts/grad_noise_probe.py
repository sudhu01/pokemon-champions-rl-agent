"""How noisy is one PPO policy-gradient step? (gradient noise scale, McCandlish et al. 2018)

Plays `--decisions` learner decisions with a run's frozen checkpoint (the same collection
as `critic_probe.py`), computes advantages exactly as the trainer would (the checkpoint's
critic, GAE with the run's gamma / lambda / last shaping), then takes the actor's loss
gradient at the acting policy (ratio = 1, so the clip is inactive) over disjoint
minibatches of whole trajectories.

With G the true gradient and S = tr(cov) of a single decision's gradient,
E|g_B|^2 = |G|^2 + S / B. From the small-batch gradients and the full-data gradient:

    B_noise = S / |G|^2

the batch size at which gradient noise equals gradient signal. Reading it:
  * B_noise well below the minibatch (1,024): steps already see the signal; more data
    per step buys nothing.
  * B_noise well above the minibatch: each step is mostly noise. Bigger minibatches (with
    the learning rate re-tuned), or a lower learning rate, settle closer to the optimum;
    the rollout size alone (minibatch fixed) changes nothing.
The script also prints the signal-to-noise ratio |G|^2 / (S/B) at a few batch sizes and
the cosine between the gradients of two disjoint halves of the data.

Usage:
    uv run python scripts/grad_noise_probe.py runs/ppo/cpu6
    uv run python scripts/grad_noise_probe.py runs/ppo/cpu6 --weights runs/ppo/cpu6/checkpoints/update_00040.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from champions_rl.config import PROJECT_ROOT
from champions_rl.rl.ppo import STEP_KEYS, collate, gae, rewards_of, trajectory_batches, values_of
from champions_rl.rl.trainer import TrainConfig, Trainer

import importlib.util
import sys

_spec = importlib.util.spec_from_file_location("critic_probe", Path(__file__).with_name("critic_probe.py"))
critic_probe = importlib.util.module_from_spec(_spec)
sys.modules["critic_probe"] = critic_probe
_spec.loader.exec_module(critic_probe)


def actor_params(net) -> List[torch.nn.Parameter]:
    critic = {id(p) for p in net.critic_parameters()}
    return [p for p in net.parameters() if id(p) not in critic and p.requires_grad]


def flat_grad(loss: torch.Tensor, params: List[torch.nn.Parameter], retain: bool = False) -> torch.Tensor:
    grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--weights", help="weights-only checkpoint to use instead of latest.pt's net")
    parser.add_argument("--decisions", type=int, default=65536)
    parser.add_argument("--data", help="reuse a saved .npz")
    parser.add_argument("--small", type=int, default=256, help="small-batch size (decisions)")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "probe"))
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    run = Path(args.run)
    ckpt_path = run / "checkpoints" / "latest.pt"
    ckpt = torch.load(ckpt_path, weights_only=False)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(**{**ckpt["config"], "run_dir": str(out_dir / f"{run.name}_gn_trainer")})
    trainer = Trainer(cfg)
    trainer._load(ckpt_path)
    tag = "latest"
    if args.weights:
        w = torch.load(args.weights, weights_only=False)
        trainer.net.load_state_dict(w["net"])
        trainer.update = w["update"]
        tag = f"u{w['update']}"
    for i, rng in enumerate((trainer.rng, trainer.teams.rng, trainer.league.rng)):
        rng.seed(args.seed + 1000 + i)
    trainer.learner.generator.manual_seed(args.seed + 1003)
    pcfg = trainer.ppo_cfg
    shaping = trainer.shaping_coef()
    ent_coef = trainer.ent_coef()
    print(f"{run.name} {tag} | update {trainer.update} | shaping {shaping:.2f} | ent_coef {ent_coef:.4f} | "
          f"gamma {pcfg.gamma} lambda {pcfg.gae_lambda}", flush=True)

    data_path = out_dir / f"{run.name}_{tag}_gn_{args.decisions}.npz"
    if args.data:
        data = dict(np.load(args.data))
    else:
        torch.set_num_threads(cfg.threads)
        t0 = time.perf_counter()
        trajs = critic_probe.collect(trainer, args.decisions, args.workers, args.concurrency)
        data = collate(trajs)
        np.savez(data_path, **data)
        print(f"collected {len(data['a1']):,} decisions in {time.perf_counter() - t0:.0f}s -> {data_path}",
              flush=True)
    torch.set_num_threads(args.threads)

    net = trainer.net
    net.eval()  # dropout-free either way; eval keeps it deterministic
    rewards = rewards_of(data, pcfg.gamma, shaping)
    values = values_of(net, data)
    adv = gae(rewards, values, data["episode_end"], pcfg.gamma, pcfg.gae_lambda).astype(np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # one global normalisation, so batches share a scale
    n = len(adv)

    tensors = {k: torch.from_numpy(np.ascontiguousarray(data[k])) for k in STEP_KEYS}
    tensors["a1"] = tensors["a1"].long()
    tensors["a2"] = tensors["a2"].long()
    adv_t = torch.from_numpy(adv)
    params = actor_params(net)
    n_params = sum(p.numel() for p in params)
    print(f"{n:,} decisions, {int(data['episode_end'].sum()):,} trajectories, {n_params:,} actor parameters",
          flush=True)

    rng = np.random.default_rng(args.seed)
    batches = trajectory_batches(data["lengths"], args.small, rng)
    sums = {"pg": torch.zeros(n_params, dtype=torch.float64), "total": torch.zeros(n_params, dtype=torch.float64)}
    sq = {"pg": [], "total": []}
    sizes = []
    halves = {"pg": [torch.zeros(n_params, dtype=torch.float64) for _ in range(2)],
              "total": [torch.zeros(n_params, dtype=torch.float64) for _ in range(2)]}
    half_n = [0, 0]
    t0 = time.perf_counter()
    for bi, (idx_np, lens) in enumerate(batches):
        idx = torch.from_numpy(idx_np)
        mb = {k: v[idx] for k, v in tensors.items()}
        logp, entropy = net.evaluate_actions(mb, mb["a1"], mb["a2"], mb["mask1"], mb["mask2"], torch.from_numpy(lens))
        # At ratio = 1 the clipped surrogate's gradient is -adv * grad log p.
        pg_loss = -(adv_t[idx] * logp).mean()
        total_loss = pg_loss - ent_coef * entropy.mean()
        g_pg = flat_grad(pg_loss, params, retain=True).double()
        g_tot = flat_grad(total_loss, params).double()
        b = len(idx_np)
        sizes.append(b)
        h = bi % 2
        half_n[h] += b
        for name, g in (("pg", g_pg), ("total", g_tot)):
            sums[name] += b * g
            sq[name].append(float(g.pow(2).sum()))
            halves[name][h] += b * g
    print(f"{len(batches)} minibatches of ~{args.small} in {time.perf_counter() - t0:.0f}s", flush=True)

    sizes_a = np.array(sizes, dtype=np.float64)
    b_small = float(sizes_a.mean())
    report: Dict[str, Dict[str, float]] = {}
    for name in ("pg", "total"):
        g_full = sums[name] / n
        big2 = float(g_full.pow(2).sum())
        small2 = float(np.mean(sq[name]))
        # Unbiased estimators (McCandlish et al. 2018, appendix A).
        g2 = (n * big2 - b_small * small2) / (n - b_small)
        s = (small2 - big2) / (1.0 / b_small - 1.0 / n)
        b_noise = s / g2 if g2 > 0 else float("inf")
        h0, h1 = halves[name][0] / half_n[0], halves[name][1] / half_n[1]
        cos = float((h0 @ h1) / (h0.norm() * h1.norm()))
        snr = {B: g2 / (s / B) for B in (256, 1024, 8192, 65536)}
        report[name] = {"g2": g2, "S": s, "B_noise": b_noise, "half_cosine": cos, "small_batch": b_small,
                        **{f"snr_{B}": v for B, v in snr.items()}}
        print(f"\n[{name}] |G|^2 {g2:.3e}  S {s:.3e}  ->  B_noise = {b_noise:,.0f} decisions", flush=True)
        print("  signal / noise per step: " + ", ".join(f"B={B:,}: {v:.2f}" for B, v in snr.items()), flush=True)
        print(f"  cosine between the two halves' gradients (~{n // 2:,} decisions each): {cos:.3f}", flush=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{run.name}_{tag}_gradnoise_{stamp}.json"
    path.write_text(json.dumps({"run": str(run), "tag": tag, "update": trainer.update, "decisions": n,
                                "shaping": shaping, "ent_coef": ent_coef, "results": report}, indent=2),
                    encoding="utf-8")
    print(f"-> {path}", flush=True)


if __name__ == "__main__":
    main()
