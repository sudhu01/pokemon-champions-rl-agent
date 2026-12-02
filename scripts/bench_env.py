"""Throughput of the self-play env: uniform random play over the action masks.

Runs the env with and without the observation encoders (actor + critic input for every
decision) and prints battles/s, decisions/s and the time spent inside the encoders per
decision. One Python process; scale out with more processes as in bench_bridge.py.

Usage: uv run python scripts/bench_env.py --workers 2 --battles 300
"""

from __future__ import annotations

import argparse
import logging
import random
import time
from pathlib import Path

from champions_rl.config import TEAMS_DIR
from champions_rl.env import ObsEncoder, SelfPlayEnv, run_policies, sample_uniform
from champions_rl.sim import SimWorker
from champions_rl.teams import load_packed_teams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2, help="Node workers (lanes)")
    parser.add_argument("--concurrency", type=int, default=16, help="battles per worker at a time")
    parser.add_argument("--battles", type=int, default=300)
    parser.add_argument("--teams", default=str(TEAMS_DIR / "random_regmd.jsonl"))
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    teams = load_packed_teams(Path(args.teams))
    encoder = ObsEncoder()
    workers = [SimWorker() for _ in range(args.workers)]
    print(f"{args.workers} worker(s), {args.concurrency} battles/worker, {args.battles} battles")
    print(f"{'encode':>6} {'battles/s':>10} {'decisions/s':>12} {'turns/s':>8} {'invalid':>7} {'auto':>5}")
    try:
        # Warm-up: dex loading and JIT outside the timed runs.
        _run(workers, teams, encoder, 2 * args.workers, args.concurrency, encode=True, seed=99)
        for encode in (False, True):
            env, finished, seconds, enc_seconds = _run(workers, teams, encoder, args.battles,
                                                       args.concurrency, encode=encode, seed=1)
            decisions = env.stats["decisions"]
            print(f"{str(encode):>6} {len(finished) / seconds:>10.1f} {decisions / seconds:>12.0f} "
                  f"{sum(f.turns for f in finished) / seconds:>8.0f} {env.stats['invalid']:>7} "
                  f"{env.stats['auto']:>5}", flush=True)
            if encode:
                print(f"encoders: {1e6 * enc_seconds / decisions:.0f} us per decision "
                      f"(actor + critic input, stacked), {100 * enc_seconds / seconds:.0f}% of wall time")
    finally:
        for w in workers:
            w.close()


def _run(workers, teams, encoder, n, concurrency, encode, seed):
    rng = random.Random(seed)
    spent = [0.0]

    def policy(decisions):
        if encode:
            t = time.perf_counter()
            encoder.encode_batch(decisions)
            spent[0] += time.perf_counter() - t
        return [sample_uniform(d.mask, rng) for d in decisions]

    env = SelfPlayEnv(workers, lambda: tuple(rng.sample(teams, 2)), battles_per_worker=concurrency,
                      max_battles=n, seed=seed)
    t0 = time.perf_counter()
    finished = run_policies(env, {"p1": policy, "p2": policy})
    return env, finished, time.perf_counter() - t0, spent[0]


if __name__ == "__main__":
    main()
