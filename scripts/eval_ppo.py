"""Evaluate a PPO checkpoint against the baselines on the fixed evaluation suite.

The suite is built the same way as the trainer's (usage teams, seed 0), so with the
default 100 matchups it is exactly the suite the trainer held out of training. A larger
suite starts with those 100 matchups; their score is also printed on its own.

The policy plays greedily (most likely action in each slot), so results replay exactly.
Results go to runs/eval/ as JSON with the suite fingerprint.

Usage:
    uv run python scripts/eval_ppo.py runs/ppo/cpu1/checkpoints/latest.pt --matchups 500
    uv run python scripts/eval_ppo.py runs/ppo/cpu1/checkpoints/update_00030.pt --opponents maxdamage heuristic
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from champions_rl.baselines import BASELINES, make_baseline
from champions_rl.config import FORMAT_ID, PROJECT_ROOT, TEAMS_DIR
from champions_rl.eval import EvalSuite, evaluate
from champions_rl.rl.trainer import load_policy
from champions_rl.sim import SimWorker
from champions_rl.tactics import format_rates
from champions_rl.teams import load_team_records

HELD_OUT = 100  # the trainer's default eval_matchups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--opponents", nargs="+", default=["random", "maxdamage", "heuristic"], choices=list(BASELINES))
    parser.add_argument("--matchups", type=int, default=500)
    parser.add_argument("--suite-seed", type=int, default=0)
    parser.add_argument("--teams", default=str(TEAMS_DIR / f"pool_{FORMAT_ID}.jsonl"))
    parser.add_argument("--source", nargs="*", default=["usage"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sample", action="store_true", help="sample actions instead of playing greedily")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "eval"))
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)

    records = load_team_records(Path(args.teams))
    teams = [r["packed"] for r in records if not args.source or r.get("source", "random") in args.source]
    suite = EvalSuite.build(teams, n=args.matchups, seed=args.suite_seed)
    policy = load_policy(Path(args.checkpoint), greedy=not args.sample)
    update = torch.load(args.checkpoint, weights_only=False).get("update")
    name = f"ppo@{update}" + ("-sampled" if args.sample else "")
    print(f"{args.checkpoint} | suite {suite.name} ({suite.fingerprint()}): {len(suite)} matchups, "
          f"{2 * len(suite)} games per opponent", flush=True)
    workers = [SimWorker() for _ in range(args.workers)]
    results = []
    try:
        for opp in args.opponents:
            r = evaluate(suite, policy, make_baseline(opp, seed=args.suite_seed), workers, names=(name, opp))
            line = r.summary()
            held = r.pair_scores[:HELD_OUT]
            if len(suite) > HELD_OUT and len(held) == HELD_OUT:
                line += f" | first {HELD_OUT} (held out of training): {100 * float(np.mean(held)):.1f}%"
            print(line, flush=True)
            print(f"    {name}: {format_rates(r.tactics['a'])}\n    {opp}: {format_rates(r.tactics['b'])}",
                  flush=True)
            results.append({"a": r.a, "b": r.b, "score": r.score, "ci95": r.ci95, "wins": r.wins,
                            "losses": r.losses, "ties": r.ties, "games": r.games, "mean_turns": r.mean_turns,
                            "held_out_score": float(np.mean(held)) if held else None,
                            "seconds": r.seconds, "env_stats": r.stats, "tactics": r.tactics})
    finally:
        for w in workers:
            w.close()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ppo_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"format": FORMAT_ID, "checkpoint": str(args.checkpoint), "update": update,
                                "greedy": not args.sample, "suite": suite.name,
                                "suite_fingerprint": suite.fingerprint(), "teams": Path(args.teams).name,
                                "sources": args.source, "results": results}, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
