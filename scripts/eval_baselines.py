"""Round robin between the baseline players on the fixed evaluation suite.

Every pair plays each matchup of the suite from both seats (2 games per matchup), so
the default 500 matchups give 1,000 games per pairing. Results print as they finish
and are written to runs/eval/ as JSON together with the suite's fingerprint.

Usage: uv run python scripts/eval_baselines.py --matchups 500 --workers 3
       uv run python scripts/eval_baselines.py --players maxdamage heuristic --matchups 100
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from champions_rl.baselines import BASELINES, make_baseline
from champions_rl.config import FORMAT_ID, PROJECT_ROOT, TEAMS_DIR
from champions_rl.eval import EvalSuite, round_robin
from champions_rl.sim import SimWorker
from champions_rl.tactics import format_rates
from champions_rl.teams import load_team_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--players", nargs="+", default=list(BASELINES), choices=list(BASELINES))
    parser.add_argument("--matchups", type=int, default=500, help="suite size; games per pairing = 2x this")
    parser.add_argument("--suite-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=16, help="battles per worker at a time")
    parser.add_argument("--teams", default=str(TEAMS_DIR / "random_regmd.jsonl"))
    parser.add_argument("--source", nargs="*", default=None, help="only teams from these pool sources (usage, mutant, paste, random)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "eval"))
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    records = load_team_records(Path(args.teams))
    teams = [r["packed"] for r in records if not args.source or r.get("source", "random") in args.source]
    suite = EvalSuite.build(teams, n=args.matchups, seed=args.suite_seed)
    print(f"suite {suite.name} ({suite.fingerprint()}): {len(suite)} matchups, "
          f"{2 * len(suite)} games per pairing, teams from {Path(args.teams).name}", flush=True)
    workers = [SimWorker() for _ in range(args.workers)]
    try:
        results = round_robin(
            suite, {name: (lambda name=name: make_baseline(name, seed=args.suite_seed)) for name in args.players},
            workers, battles_per_worker=args.concurrency, on_result=lambda r: print(f"{r.summary()}\n    {r.a}: {format_rates(r.tactics['a'])}"
                                     f"\n    {r.b}: {format_rates(r.tactics['b'])}", flush=True),
        )
    finally:
        for w in workers:
            w.close()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"baselines_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({
        "format": FORMAT_ID, "suite": suite.name, "suite_fingerprint": suite.fingerprint(),
        "teams": Path(args.teams).name, "sources": args.source,
        "results": [{"a": r.a, "b": r.b, "score": r.score, "ci95": r.ci95, "wins": r.wins,
                     "losses": r.losses, "ties": r.ties, "games": r.games, "mean_turns": r.mean_turns,
                     "seconds": r.seconds, "env_stats": r.stats, "tactics": r.tactics} for r in results],
    }, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
