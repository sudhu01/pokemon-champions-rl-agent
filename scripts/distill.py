"""Train a battle model on search data (see champions_rl/distill.py for the losses).

Starts from `checkpoint` (the network the data came from), trains on the shards under
`--data`, holds out `--val-shards` shards (whole battles) for validation, and writes
`<out>/epoch_XX.pt` and `<out>/best.pt` (lowest validation policy loss) in the
checkpoint format `load_policy` / eval_ppo.py / eval_search.py read.

Validation reports the policy loss, `agree` (the network's most likely candidate is the
search's best), the anchor KL to the starting network, and the critic's explained
variance against the outcome. Epoch 0 is the starting network.

`--net key=value ...` trains a freshly initialised student instead, with the checkpoint's
NetConfig plus these overrides (e.g. `--net d_model=128 n_layers=4 d_ff=256 head_hidden=128
memory=128`); the checkpoint stays the base for prior/anchor targets and its observation
(belief) settings and rare-move map carry over. The student's own config is saved.

`--device auto` (the default) trains on CUDA when available; checkpoints are always saved
with CPU tensors so they load anywhere.

Usage:
    uv run python scripts/distill.py runs/ppo/cpu6/checkpoints/latest.pt --data runs/distill/d1/data --out runs/distill/d1/model
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from champions_rl.config import FORMAT_ID
from champions_rl.system import keep_awake
from champions_rl.distill import (explained_variance, load_shards, losses, make_student, parse_net_overrides,
                                  prepare, to_torch, value_target)
from champions_rl.env.vocab import default_vocab
from champions_rl.rl.ppo import trajectory_batches
from champions_rl.rl.trainer import load_policy


def run_epoch(net, base, data: Dict[str, torch.Tensor], lengths: np.ndarray, args, rng: np.random.Generator,
              optimizer=None, schedule=None) -> Dict[str, float]:
    train = optimizer is not None
    net.train(train)
    sums: Dict[str, List[float]] = {}
    values, targets = [], []
    for idx_np, lens in trajectory_batches(lengths, args.minibatch, rng if train else np.random.default_rng(0)):
        idx = torch.from_numpy(idx_np).to(args.device)
        mb = {k: v[idx] for k, v in data.items()}
        with torch.set_grad_enabled(train):
            if args.value_only:  # critic only: the actor is neither run nor changed
                value = net.value(mb)
                vl = 0.5 * (value - value_target(mb, args.value_mix)).pow(2).mean()
                out = {"value_loss": vl, "outcome_mse": (value - mb["outcome"]).pow(2).mean(), "value": value}
                loss = vl
            else:
                out = losses(net, base, mb, torch.from_numpy(lens), args.temp, args.renorm, args.value_mix,
                         target=args.target, min_gap=args.min_gap, anchor=args.anchor > 0 or not train)
                loss = out["policy_loss"] + args.vf_coef * out["value_loss"] - args.ent_coef * out["entropy"]
                if args.anchor > 0 and "anchor_kl" in out:
                    loss = loss + args.anchor * out["anchor_kl"]
        if train:
            if schedule is not None:
                schedule()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
            optimizer.step()
        w = len(idx_np)
        for k, v in out.items():
            if k != "value":
                sums.setdefault(k, []).append((float(v.detach()), w))
        values.append(out["value"].detach().cpu().numpy())
        targets.append(mb["outcome"].cpu().numpy())
    net.eval()
    res = {k: sum(a * b for a, b in v) / sum(b for _, b in v) for k, v in sums.items()}
    res["value_ev"] = explained_variance(np.concatenate(values), np.concatenate(targets))
    return res


def fmt(r: Dict[str, float]) -> str:
    keys = ("policy_loss", "agree", "anchor_kl", "entropy", "value_loss", "outcome_mse", "value_ev")
    return " ".join(f"{k} {r[k]:.4f}" for k in keys if k in r)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--data", nargs="+", required=True, help="shard directories (or .npz files)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-shards", type=int, default=0, help="held-out shards (default: about 10%%)")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5, help="cosine decay to this")
    parser.add_argument("--temp", type=float, default=0.03, help="target softmax temperature over search scores")
    parser.add_argument("--renorm", action="store_true", help="normalise the policy over the candidates only")
    parser.add_argument("--target", default="search", choices=["search", "prior"],
                        help="search: softmax(score/temp); prior: starting policy x exp(score/temp)")
    parser.add_argument("--min-gap", type=float, default=0.0, help="train the policy only where best - second >= this")
    parser.add_argument("--anchor", type=float, default=0.1, help="KL(start || net) coefficient")
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--value-mix", type=float, default=0.5, help="share of the search value in the value target")
    parser.add_argument("--value-only", action="store_true",
                        help="train only the critic (critic_parameters); the policy is unchanged. Best epoch by "
                             "val value loss")
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--net", nargs="*", default=[], metavar="KEY=VALUE",
                        help="train a fresh student with these NetConfig overrides (default: fine-tune the checkpoint)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto (cuda when available)")
    args = parser.parse_args()
    overrides = parse_net_overrides(args.net)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    keep_awake()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    paths: List[Path] = []
    for p in map(Path, args.data):
        paths.extend(sorted(p.glob("*.npz")) if p.is_dir() else [p])
    paths = [p for p in paths if not p.name.endswith(".tmp.npz")]
    order = list(np.random.default_rng(12345).permutation(len(paths)))
    n_val = args.val_shards or max(1, round(0.1 * len(paths)))
    val_paths = [paths[i] for i in order[:n_val]]
    train_paths = [paths[i] for i in order[n_val:]]
    train_np, val_np = prepare(load_shards(train_paths)), prepare(load_shards(val_paths))
    train = {k: v.to(args.device) for k, v in to_torch(train_np).items()}
    val = {k: v.to(args.device) for k, v in to_torch(val_np).items()}
    print(f"{len(train_paths)} train shards ({len(train_np['lengths'])} trajectories, {len(train_np['a1'])} steps, "
          f"{int(train_np['target'].sum())} with a target) | {len(val_paths)} val shards "
          f"({len(val_np['a1'])} steps)", flush=True)

    state = torch.load(args.checkpoint, weights_only=False)
    policy = load_policy(Path(args.checkpoint), greedy=True)
    base = copy.deepcopy(policy.net).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    net = make_student(policy.net, default_vocab(), overrides) if args.net else policy.net
    net_config = net.cfg.to_dict()
    base, net = base.to(args.device), net.to(args.device)
    print(f"student: {sum(p.numel() for p in net.parameters()):,} parameters on {args.device}"
          f"{' (fresh, ' + ' '.join(args.net) + ')' if args.net else ' (fine-tuning the checkpoint)'}", flush=True)
    params = net.critic_parameters() if args.value_only else list(net.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, eps=1e-5)
    per_epoch = len(trajectory_batches(train_np["lengths"], args.minibatch, np.random.default_rng(0)))
    total = per_epoch * args.epochs
    step = [0]

    def schedule() -> None:
        frac = min(1.0, step[0] / max(total, 1))
        lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1 + math.cos(math.pi * frac))
        for g in optimizer.param_groups:
            g["lr"] = lr
        step[0] += 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "metrics.jsonl").open("a", encoding="utf-8")
    base_update = state.get("update")

    def save(path: Path, epoch: int, metrics: Dict[str, float]) -> None:
        torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "net_config": net_config, "update": f"{base_update}+{'v' if args.value_only else 'd'}{epoch}",
                    "obs": state.get("obs", {}), "vocab_fingerprint": state["vocab_fingerprint"], "format": FORMAT_ID,
                    "distill": {"base": str(args.checkpoint), "epoch": epoch, "args": vars(args), "val": metrics,
                                "train_shards": [str(p) for p in train_paths],
                                "val_shards": [str(p) for p in val_paths]}}, path)

    r = run_epoch(net, base, val, val_np["lengths"], args, rng)
    print(f"epoch 0 | val {fmt(r)}", flush=True)
    log.write(json.dumps({"epoch": 0, "val": r}) + "\n")
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr = run_epoch(net, base, train, train_np["lengths"], args, rng, optimizer, schedule)
        vr = run_epoch(net, base, val, val_np["lengths"], args, rng)
        print(f"epoch {epoch} | {time.perf_counter() - t0:.0f}s lr {optimizer.param_groups[0]['lr']:.1e} | "
              f"train {fmt(tr)}\n        | val   {fmt(vr)}", flush=True)
        log.write(json.dumps({"epoch": epoch, "train": tr, "val": vr}) + "\n")
        log.flush()
        save(out / f"epoch_{epoch:02d}.pt", epoch, vr)
        key = "value_loss" if args.value_only else "policy_loss"
        if vr[key] < best:
            best = vr[key]
            save(out / "best.pt", epoch, vr)
    print(f"best val {'value' if args.value_only else 'policy'} loss {best:.4f} -> {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
