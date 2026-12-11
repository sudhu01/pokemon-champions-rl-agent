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
import re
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
    parser.add_argument("--critic", default="", help="checkpoint whose value head scores the leaves "
                        "(default: the searched checkpoint's own)")
    parser.add_argument("--depth", type=int, default=1, choices=(1, 2), help="turns of lookahead")
    parser.add_argument("--k2-ours", type=int, default=None, help="our candidates on the second turn (default --k-ours)")
    parser.add_argument("--k2-theirs", type=int, default=None, help="theirs on the second turn (default --k-theirs)")
    parser.add_argument("--against-depth", type=int, default=0, choices=(0, 1, 2),
                        help="head-to-head: the opponent is the same checkpoint and search settings at this "
                             "depth instead of --opponents")
    parser.add_argument("--against", default="", help="head-to-head opponent checkpoint (default: the same "
                        "checkpoint); with --against-depth")
    parser.add_argument("--against-k2-ours", type=int, default=None, help="the head-to-head opponent's second-turn "
                        "candidates (default: --k2-ours)")
    parser.add_argument("--against-k2-theirs", type=int, default=None)
    parser.add_argument("--replays", type=int, default=0, help="save both games of the first N matchups (of the "
                        "shard) as Showdown replay pages in --out/replays")
    parser.add_argument("--replay-names", default="", help="A,B: short player names for the replays")
    parser.add_argument("--shard", default="", help="START:END, play only these matchups of the suite "
                        "(same battles as in the full run; join shards with scripts/merge_evals.py)")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)

    records = load_team_records(Path(args.teams))
    teams = [r["packed"] for r in records if not args.source or r.get("source", "random") in args.source]
    suite = EvalSuite.build(teams, n=args.matchups, seed=args.suite_seed)
    full_name, full_fingerprint = suite.name, suite.fingerprint()
    if args.shard:
        start, end = (int(x) for x in args.shard.split(":"))
        suite = suite.slice(start, end)
    update = torch.load(args.checkpoint, weights_only=False).get("update")
    base = load_policy(Path(args.checkpoint), greedy=True)
    tag = f"search-{'fair' if args.fair else 'perfect'}-{args.mode}-k{args.k_ours}x{args.k_theirs}-s{args.samples}"
    if args.depth == 2:
        k2o = args.k_ours if args.k2_ours is None else args.k2_ours
        k2t = args.k_theirs if args.k2_theirs is None else args.k2_theirs
        tag += f"-d2k{k2o}x{k2t}"
    critic = None
    if args.critic:
        c = load_policy(Path(args.critic), greedy=True)
        critic = (c.net, c.encoder)
        tag += f"-critic@{torch.load(args.critic, weights_only=False).get('update')}"
    print(f"{args.checkpoint} (update {update}) | suite {suite.name} ({suite.fingerprint()}), "
          f"{len(suite)} matchups, {2 * len(suite)} games per opponent | {tag}", flush=True)
    workers = [SimWorker() for _ in range(args.workers)]
    results = []
    try:
        opponents = ["search-d%d" % args.against_depth] if args.against_depth else args.opponents
        for opp in opponents:
            players = [("search", SearchPolicy(base.net, base.encoder, base.featurizer, args.k_ours, args.k_theirs,
                                                args.samples, args.mode, fair=args.fair, critic=critic,
                                                depth=args.depth, k2_ours=args.k2_ours, k2_theirs=args.k2_theirs))]
            if args.plain:
                players.append(("plain", load_policy(Path(args.checkpoint), greedy=True)))
            for kind, policy in players:
                name = f"ppo@{update}" + (f"+{tag}" if kind == "search" else "")
                if args.against_depth:
                    ao = args.k2_ours if args.against_k2_ours is None else args.against_k2_ours
                    at = args.k2_theirs if args.against_k2_theirs is None else args.against_k2_theirs
                    ob = load_policy(Path(args.against), greedy=True) if args.against else base
                    opp_policy = SearchPolicy(ob.net, ob.encoder, ob.featurizer, args.k_ours, args.k_theirs,
                                              args.samples, args.mode, fair=args.fair, critic=critic,
                                              depth=args.against_depth, k2_ours=ao, k2_theirs=at)
                    opp_name = re.sub(r"-d2k\d+x\d+", "", name)
                    if args.against:
                        opp_name = opp_name.replace(f"ppo@{update}", f"ppo@{torch.load(args.against, weights_only=False).get('update')}")
                    if args.against_depth == 2:
                        opp_name += f"-d2k{opp_policy.k2_ours}x{opp_policy.k2_theirs}"
                    if opp_name == name:
                        opp_name += "-opp"
                else:
                    opp_policy, opp_name = make_baseline(opp, seed=args.suite_seed), opp
                r = evaluate(suite, policy, opp_policy, workers, names=(name, opp_name),
                             battles_per_worker=args.battles_per_worker, replays=args.replays)
                print(r.summary(), flush=True)
                if r.replays and kind == "search":
                    from eval_ppo import write_replay
                    rdir = Path(args.out) / "replays"
                    rdir.mkdir(parents=True, exist_ok=True)
                    short = tuple(args.replay_names.split(",")) if args.replay_names else (name, opp_name)
                    for i, a_side, lines in r.replays:
                        write_replay(rdir / f"m{suite.offset + i:04d}_{short[0]}-as-{a_side}.html", lines, a_side, short)
                    print(f"    {len(r.replays)} replays in {rdir}", flush=True)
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
                          f"{st["rejected"]} rejected leaves, {st.get("failed_samples", 0)} samples whose copy failed"
                          + (f", {st['leaves2'] / n:.0f} second-turn leaves each ({st['rejected2']} rejected)"
                             if st.get("leaves2") else ""), flush=True)
                    row["search_stats"] = dict(st)
                results.append(row)
    finally:
        for w in workers:
            w.close()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"search_shard{suite.offset:05d}.json" if args.shard else f"search_{time.strftime('%Y%m%d-%H%M%S')}.json")
    path.write_text(json.dumps({"format": FORMAT_ID, "checkpoint": str(args.checkpoint), "update": update,
                                "suite": suite.name, "suite_fingerprint": suite.fingerprint(),
                                "full_suite": full_name, "full_suite_fingerprint": full_fingerprint,
                                "shard": [suite.offset, suite.offset + len(suite)],
                                "sources": args.source, "args": vars(args), "results": results}, indent=2),
                    encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
