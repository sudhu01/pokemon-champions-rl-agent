"""Train the battle model with PPO self-play.

Prints one line per update and writes runs/ppo/<name>/metrics.jsonl (training stats and
evaluation results), config.json and checkpoints/ (latest.pt for resuming, plus one
weights-only file per checkpoint). Ctrl+C saves a checkpoint before exiting.

Usage:
    uv run python scripts/train_ppo.py --name cpu1 --updates 60
    uv run python scripts/train_ppo.py --name cpu1 --updates 120 --resume   # continue
    uv run python scripts/train_ppo.py --name tiny --updates 2 --rollout-steps 512 --eval-every 0
"""

from __future__ import annotations

import argparse
import json
import logging

from champions_rl.config import PROJECT_ROOT
from champions_rl.rl.trainer import TrainConfig, Trainer


def main() -> None:
    d = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default", help="run name (directory under runs/ppo/)")
    parser.add_argument("--resume", action="store_true", help="continue from runs/ppo/<name>/checkpoints/latest.pt")
    parser.add_argument("--updates", type=int, default=d.total_updates, help="train until this many updates in total")
    parser.add_argument("--rollout-steps", type=int, default=d.rollout_steps)
    parser.add_argument("--workers", type=int, default=d.workers)
    parser.add_argument("--concurrency", type=int, default=d.battles_per_worker, help="battles per worker")
    parser.add_argument("--teams", default=d.teams)
    parser.add_argument("--league-prob", type=float, default=d.league_prob)
    parser.add_argument("--snapshot-every", type=int, default=d.snapshot_every)
    parser.add_argument("--shaping", type=float, default=d.shaping)
    parser.add_argument("--shaping-anneal", type=int, default=d.shaping_anneal_updates)
    parser.add_argument("--shaping-end", type=float, default=d.shaping_end, help="shaping floor after annealing")
    parser.add_argument("--ent-coef-end", type=float, default=None,
                        help="anneal the entropy coefficient from ppo.ent_coef to this")
    parser.add_argument("--ent-anneal", type=int, default=0, help="updates over which to anneal it")
    parser.add_argument("--baselines", type=json.loads, default={},
                        help='share of battles against fixed baselines, e.g. \'{"heuristic": 0.15, "maxdamage": 0.05}\'')
    parser.add_argument("--eval-every", type=int, default=d.eval_every, help="0 disables evaluation")
    parser.add_argument("--eval-matchups", type=int, default=d.eval_matchups)
    parser.add_argument("--eval-opponents", nargs="+", default=d.eval_opponents)
    parser.add_argument("--checkpoint-every", type=int, default=d.checkpoint_every)
    parser.add_argument("--threads", type=int, default=d.threads)
    parser.add_argument("--update-threads", type=int, default=d.update_threads)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--net", type=json.loads, default={}, help='NetConfig overrides, e.g. \'{"d_model": 96}\'')
    parser.add_argument("--ppo", type=json.loads, default={}, help='PPOConfig overrides, e.g. \'{"lr": 1e-4}\'')
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    cfg = TrainConfig(
        run_dir=str(PROJECT_ROOT / "runs" / "ppo" / args.name), teams=args.teams, workers=args.workers,
        battles_per_worker=args.concurrency, rollout_steps=args.rollout_steps, total_updates=args.updates,
        shaping=args.shaping, shaping_anneal_updates=args.shaping_anneal, shaping_end=args.shaping_end,
        ent_coef_end=args.ent_coef_end, ent_anneal_updates=args.ent_anneal, baseline_probs=args.baselines,
        league_prob=args.league_prob,
        snapshot_every=args.snapshot_every, eval_every=args.eval_every, eval_matchups=args.eval_matchups,
        eval_opponents=args.eval_opponents, checkpoint_every=args.checkpoint_every, threads=args.threads,
        update_threads=args.update_threads, seed=args.seed, net=args.net, ppo=args.ppo,
    )
    Trainer(cfg, resume=args.resume).train()


if __name__ == "__main__":
    main()
