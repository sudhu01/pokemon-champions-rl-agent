"""Does one-turn lookahead on top of a checkpoint beat the checkpoint alone?

Plays the checkpoint with `SearchPolicy` (champions_rl/search.py: perfect-information,
one-turn lookahead, critic at the leaves; `--fair` samples the opponent's hidden sets from
the belief instead of using the real ones) against scripted opponents on the evaluation
suite, and, with `--plain`, the plain greedy checkpoint on the same matchups.

Usage:
    uv run python scripts/eval_search.py runs/ppo/cpu6/checkpoints/latest.pt --matchups 200 --plain
    uv run python scripts/eval_search.py runs/ppo/cpu6/checkpoints/latest.pt --k-ours 6 --k-theirs 6 --mode nash
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch

from champions_rl.baselines import BASELINES, make_baseline
from champions_rl.config import FORMAT_ID, PROJECT_ROOT, TEAMS_DIR
from champions_rl.eval import EvalSuite, evaluate
from champions_rl.rl.trainer import load_policy
from champions_rl.search import MODES, SearchPolicy
from champions_rl.sim import SimWorker
from champions_rl.tactics import format_rates
from champions_rl.teams import load_team_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--opponents", nargs="+", default=["heuristic"], choices=list(BASELINES))
    parser.add_argument("--matchups", type=int, default=200)
    parser.add_argument("--suite-seed", type=int, default=0)
    parser.add_argument("--teams", default=str(TEAMS_DIR / f"pool_{FORMAT_ID}.jsonl"))
    parser.add_argument("--source", nargs="*", default=["sheet"])
    parser.add_argument("--k-ours", type=int, default=4)
    parser.add_argument("--k-theirs", type=int, default=4)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--mode", default="prior", choices=MODES)
    parser.add_argument("--fair", action="store_true",
                        help="fair search: opponent sets sampled from the belief, opponent model on a sampled request")
    parser.add_argument("--plain", action="store_true", help="also play the plain greedy checkpoint")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--battles-per-worker", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "eval"))
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)

    records = load_team_records(Path(args.teams))
    teams = [r["packed"] for r in records if not args.source or r.get("source", "random") in args.source]
    suite = EvalSuite.build(teams, n=args.matchups, seed=args.suite_seed)
    update = torch.load(args.checkpoint, weights_only=False).get("update")
    base = load_policy(Path(args.checkpoint), greedy=True)
    tag = f"search-{'fair' if args.fair else 'perfect'}-{args.mode}-k{args.k_ours}x{args.k_theirs}-s{args.samples}"
    print(f"{args.checkpoint} (update {update}) | suite {suite.name} ({suite.fingerprint()}), "
          f"{len(suite)} matchups, {2 * len(suite)} games per opponent | {tag}", flush=True)
    workers = [SimWorker() for _ in range(args.workers)]
    results = []
    try:
        for opp in args.opponents:
            players = [("search", SearchPolicy(base.net, base.encoder, base.featurizer, args.k_ours, args.k_theirs,
                                                args.samples, args.mode, fair=args.fair))]
            if args.plain:
                players.append(("plain", load_policy(Path(args.checkpoint), greedy=True)))
            for kind, policy in players:
                name = f"ppo@{update}" + (f"+{tag}" if kind == "search" else "")
                r = evaluate(suite, policy, make_baseline(opp, seed=args.suite_seed), workers, names=(name, opp),
                             battles_per_worker=args.battles_per_worker)
                print(r.summary(), flush=True)
                print(f"    {name}: {format_rates(r.tactics['a'])}", flush=True)
                row = {"a": r.a, "b": r.b, "score": r.score, "ci95": r.ci95, "wins": r.wins, "losses": r.losses,
                       "ties": r.ties, "games": r.games, "mean_turns": r.mean_turns, "seconds": r.seconds,
                       "pair_scores": r.pair_scores, "env_stats": r.stats, "tactics": r.tactics}
                if kind == "search":
                    st = policy.stats
                    n = max(st["decisions"], 1)
                    print(f"    search: {st['decisions']:,} decisions, {st['leaves'] / n:.1f} leaves each, "
                          f"{1000 * st['seconds'] / n:.0f} ms each ({1000 * st['sim_seconds'] / n:.0f} sim + views, "
                          f"{1000 * st['value_seconds'] / n:.0f} critic), changed the policy's top action in "
                          f"{100 * st['changed'] / n:.1f}%, {st['forced']} with one option, "
                          f"{st["rejected"]} rejected leaves, {st.get("failed_samples", 0)} samples whose copy failed", flush=True)
                    row["search_stats"] = dict(st)
                results.append(row)
    finally:
        for w in workers:
            w.close()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"search_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"format": FORMAT_ID, "checkpoint": str(args.checkpoint), "update": update,
                                "suite": suite.name, "suite_fingerprint": suite.fingerprint(),
                                "sources": args.source, "args": vars(args), "results": results}, indent=2),
                    encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
