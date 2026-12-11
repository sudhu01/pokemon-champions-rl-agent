"""Generate search-distillation data: self-play battles with fair search on both sides.

Both players are `SearchPolicy(fair=True, record=True)` on the same checkpoint, so every
decision becomes a training step (see champions_rl/distill.py). Teams come from the
training pool with the evaluation suite's teams left out. Shards of `--shard-battles`
battles go to `--out` as shard_<seed>_<n>.npz (+ .json with the settings and search
stats). Run several processes with different `--seed` to use more cores.

Usage:
    uv run python scripts/gen_search_data.py runs/ppo/cpu6/checkpoints/latest.pt --out runs/distill/d1/data --battles 600 --seed 1
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from champions_rl.config import FORMAT_ID, TEAMS_DIR
from champions_rl.system import keep_awake
from champions_rl.distill import write_shard
from champions_rl.env.selfplay import SelfPlayEnv
from champions_rl.eval import EvalSuite
from champions_rl.rl.trainer import TeamSampler, load_policy
from champions_rl.search import SearchPolicy
from champions_rl.sim import SimWorker
from champions_rl.teams import load_team_records


def parse_weights(text: str) -> Dict[str, float]:
    return {k: float(v) for k, v in (p.split("=") for p in text.split(","))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--battles", type=int, default=600)
    parser.add_argument("--shard-battles", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--teams", default=str(TEAMS_DIR / f"pool_{FORMAT_ID}.jsonl"))
    parser.add_argument("--source-weights", default="sheet=0.47,usage=0.35,mutant=0.18")
    parser.add_argument("--exclude-suite", type=int, default=200, help="leave out this many eval-suite matchups' teams")
    parser.add_argument("--suite-source", nargs="*", default=["sheet"])
    parser.add_argument("--k-ours", type=int, default=4)
    parser.add_argument("--k-theirs", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--explore", type=int, default=1, help="extra uniformly drawn candidates per decision")
    parser.add_argument("--play-temp", type=float, default=0.05)
    parser.add_argument("--explore-turns", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--battles-per-worker", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--depth", type=int, default=1, choices=(1, 2), help="turns of lookahead")
    parser.add_argument("--k2-ours", type=int, default=None, help="second-turn candidates (default --k-ours)")
    parser.add_argument("--k2-theirs", type=int, default=None, help="(default --k-theirs)")
    args = parser.parse_args()
    keep_awake()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)

    records = load_team_records(Path(args.teams))
    suite_teams = [r["packed"] for r in records if r.get("source", "random") in args.suite_source]
    suite = EvalSuite.build(suite_teams, n=args.exclude_suite, seed=0)
    held_out = {t for m in suite.matchups for t in m.teams}
    sampler = TeamSampler(records, parse_weights(args.source_weights), held_out, seed=args.seed)
    base = load_policy(Path(args.checkpoint), greedy=True)
    update = torch.load(args.checkpoint, weights_only=False).get("update")
    policy = SearchPolicy(base.net, base.encoder, base.featurizer, args.k_ours, args.k_theirs, args.samples,
                          "prior", seed=args.seed, fair=True, explore=args.explore, play_temp=args.play_temp,
                          explore_turns=args.explore_turns, record=True, depth=args.depth,
                          k2_ours=args.k2_ours, k2_theirs=args.k2_theirs)
    out = Path(args.out)
    print(f"{args.checkpoint} (update {update}) | {sampler.size()} training teams, {len(held_out)} held out | "
          f"{args.battles} battles -> {out}", flush=True)

    workers = [SimWorker() for _ in range(args.workers)]
    env = SelfPlayEnv(workers, sampler, battles_per_worker=args.battles_per_worker, max_battles=args.battles,
                      seed=args.seed, id_prefix=f"g{args.seed}-")
    open_: Dict[Tuple[str, str], List[Dict[str, np.ndarray]]] = {}
    done: List[Tuple[List[Dict[str, np.ndarray]], float]] = []
    battles = shards = steps = 0
    t0 = last = time.perf_counter()

    def flush() -> None:
        nonlocal done, shards, last
        if not done:
            return
        path = out / f"shard_{args.seed:03d}_{shards:04d}.npz"
        n = sum(len(t) for t, _ in done)
        write_shard(path, done, {"checkpoint": str(args.checkpoint), "update": update, "args": vars(args),
                                 "trajectories": len(done), "steps": n, "search_stats": dict(policy.stats),
                                 "env_stats": dict(env.stats)})
        now = time.perf_counter()
        st = policy.stats
        k = max(st["decisions"], 1)
        print(f"{path.name}: {len(done)} trajectories, {n} steps | total {battles} battles, {steps} steps, "
              f"{steps / (now - t0) * 3600:,.0f} steps/h | best was explored {100 * st['explored_best'] / k:.1f}%, "
              f"sampled play {100 * st['sampled_play'] / k:.1f}%, changed {100 * st['changed'] / k:.1f}%, "
              f"{st['rejected']} rejected, {st['failed_samples']} failed samples", flush=True)
        done, shards, last = [], shards + 1, now

    try:
        while not env.done:
            batch = env.recv()
            for f in batch.finished:
                policy.forget(f.battle_id)
                battles += 1
                for side in ("p1", "p2"):
                    traj = open_.pop((f.battle_id, side), None)
                    if traj:
                        done.append((traj, f.reward(side)))
                        steps += len(traj)
                if battles % args.shard_battles == 0:
                    flush()
            if batch.decisions:
                actions = policy(batch.decisions)
                for d, step in zip(batch.decisions, policy.last_steps):
                    open_.setdefault((d.battle_id, d.side), []).append(step)
                env.send(batch, actions)
        flush()
    finally:
        env.close()
    print(f"done: {battles} battles, {steps} steps in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
