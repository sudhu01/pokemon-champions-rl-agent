"""Throughput of the direct simulator bridge: random vs random, no server.

Each Python process drives `--workers` Node simulator workers (pipelined), each hosting
`--concurrency` battles at a time. Runs every process count in `--procs` and prints
battles/s against the total number of Node workers.

Usage: uv run python scripts/bench_bridge.py --procs 1 2 4 6 --workers 2 --battles 200
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import random
import time
from pathlib import Path
from typing import Dict

from champions_rl.config import FORMAT_ID, TEAMS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--workers", type=int, default=2, help="Node workers per Python process")
    parser.add_argument("--concurrency", type=int, default=24, help="battles per worker at a time")
    parser.add_argument("--battles", type=int, default=200, help="battles per Python process")
    parser.add_argument("--teams", default=str(TEAMS_DIR / "random_regmd.jsonl"))
    parser.add_argument("--format", default=FORMAT_ID)
    return parser.parse_args()


def _run(proc_index: int, args: argparse.Namespace, barrier, out: Dict) -> None:
    logging.disable(logging.WARNING)
    from champions_rl.players import random_policy
    from champions_rl.sim import SimWorker, run_battles
    from champions_rl.teams import load_packed_teams

    teams = load_packed_teams(Path(args.teams))
    rng = random.Random(proc_index)
    pick = lambda: tuple(rng.sample(teams, 2))  # noqa: E731
    workers = [SimWorker() for _ in range(args.workers)]
    try:
        # Warm-up: dex loading and JIT in every process, outside the timed window.
        run_battles(workers, (random_policy, random_policy), pick, 2 * args.workers,
                    concurrency=2, seed=proc_index, format_id=args.format, id_prefix="w")
        barrier.wait()
        stats = run_battles(workers, (random_policy, random_policy), pick, args.battles,
                            concurrency=args.concurrency, seed=1000 + proc_index,
                            format_id=args.format)
        out[proc_index] = (
            len(stats.results),
            sum(r.turns for r in stats.results),
            stats.seconds,
            sum(sum(r.invalid_choices.values()) for r in stats.results),
            sum(r.parse_failures for r in stats.results),
        )
    finally:
        for w in workers:
            w.close()


def main() -> None:
    args = parse_args()
    print(f"cpu count {os.cpu_count()}, {args.workers} worker(s)/process, "
          f"concurrency {args.concurrency}/worker, {args.battles} battles/process")
    print(f"{'procs':>5} {'workers':>7} {'battles/s':>10} {'turns/s':>8} {'b/s/worker':>10} "
          f"{'invalid':>7} {'parsefail':>9}")
    with mp.Manager() as manager:
        for n_procs in args.procs:
            out = manager.dict()
            barrier = manager.Barrier(n_procs + 1)
            procs = [mp.Process(target=_run, args=(i, args, barrier, out)) for i in range(n_procs)]
            for p in procs:
                p.start()
            barrier.wait()
            t0 = time.perf_counter()
            for p in procs:
                p.join()
            wall = time.perf_counter() - t0
            if len(out) != n_procs:
                raise SystemExit(f"{n_procs - len(out)} process(es) failed")
            battles = sum(v[0] for v in out.values())
            turns = sum(v[1] for v in out.values())
            invalid = sum(v[3] for v in out.values())
            parsefail = sum(v[4] for v in out.values())
            n_workers = n_procs * args.workers
            print(f"{n_procs:>5} {n_workers:>7} {battles / wall:>10.1f} {turns / wall:>8.0f} "
                  f"{battles / wall / n_workers:>10.1f} {invalid:>7} {parsefail:>9}", flush=True)


if __name__ == "__main__":
    main()
