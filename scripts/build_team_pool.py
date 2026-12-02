"""Build the self-play team pool from Smogon usage stats, pasted teams, mutations and
random legal teams. Every team is checked by Showdown's validator.

    uv run python scripts/build_team_pool.py --month 2026-11 --usage 3000 --mutants 2000 --random 500
    uv run python scripts/build_team_pool.py --pastes data/pastes   # add real teams (*.txt)

Output: data/teams/pool_<format>.jsonl, one {"packed", "export", "source"} per line.
Load it with TeamPool.from_file(path, source_weights={...}).
"""

from __future__ import annotations

import argparse
import collections
import random
from pathlib import Path

from champions_rl.config import FORMAT_ID, TEAMS_DIR
from champions_rl.teams import (generate_random_teams, import_pastes, load_team_records,
                                validate_sets, write_team_records)
from champions_rl.usage import UsageStats, fetch_usage, mutate_team, sample_usage_team


def validated(make, n, label, max_rounds=5):
    """Call make(k) for k candidate set lists until n of them validate."""
    good, failed = [], collections.Counter()
    for _ in range(max_rounds):
        if len(good) >= n:
            break
        need = n - len(good)
        for r in validate_sets(make(int(need * 1.1) + 1)):
            if r["ok"]:
                good.append(r)
            else:
                failed[r["problems"][0][:80]] += 1
    print(f"{label}: {min(len(good), n)} valid, {sum(failed.values())} rejected")
    for problem, k in failed.most_common(3):
        print(f"    {k} x {problem}")
    return good[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2026-11")
    ap.add_argument("--rating", type=int, default=1500)
    ap.add_argument("--usage-format", default=FORMAT_ID,
                    help="format whose usage stats to sample from; teams are still validated "
                         "for FORMAT_ID (e.g. M-C stats as a prior until M-D stats exist)")
    ap.add_argument("--usage", type=int, default=3000, help="teams sampled from usage stats")
    ap.add_argument("--mutants", type=int, default=2000, help="mutations of usage/paste teams")
    ap.add_argument("--mutation-ops", type=int, default=2)
    ap.add_argument("--random", type=int, default=500, help="random legal teams")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--pastes", type=Path, default=None, help="folder of Showdown export .txt files")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=TEAMS_DIR / f"pool_{FORMAT_ID}.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    stats = UsageStats.load(fetch_usage(args.month, args.usage_format, args.rating))
    print(f"usage: {args.month} {args.usage_format}-{args.rating}, "
          f"{stats.info.get('number of battles', '?')} battles, {len(stats.species)} species kept")

    records = []
    seen = set()

    def add(results, source):
        for r in results:
            if r["packed"] not in seen:
                seen.add(r["packed"])
                records.append({"packed": r["packed"], "export": r["export"], "source": source,
                                "_sets": r.get("sets")})

    if args.pastes:
        pasted = import_pastes(sorted(args.pastes.glob("*.txt")))
        bad = [r for r in pasted if not r["ok"]]
        print(f"paste: {len(pasted) - len(bad)} valid, {len(bad)} rejected")
        for r in bad[:5]:
            print(f"    {r['id']}: {r['problems'][:2]}")
        add([r for r in pasted if r["ok"]], "paste")

    add(validated(lambda k: [sample_usage_team(stats, rng, args.temperature) for _ in range(k)],
                  args.usage, "usage"), "usage")

    parents = [r["_sets"] for r in records]
    if parents and args.mutants:
        add(validated(lambda k: [mutate_team(rng.choice(parents), stats, rng, args.mutation_ops)
                                 for _ in range(k)], args.mutants, "mutant"), "mutant")

    if args.random:
        path = generate_random_teams(args.random, args.seed,
                                     out=TEAMS_DIR / f"random_{FORMAT_ID}_{args.seed}.jsonl")
        add(load_team_records(path), "random")

    for r in records:
        r.pop("_sets", None)
    n = write_team_records(records, args.out)
    counts = collections.Counter(r["source"] for r in records)
    print(f"wrote {n} teams to {args.out}: {dict(counts)}")


if __name__ == "__main__":
    main()
