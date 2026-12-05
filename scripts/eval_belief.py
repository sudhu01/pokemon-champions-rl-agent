"""How well do the opponent-set beliefs guess hidden parts of real sets?

Holds out a share of real team sheets (by team), builds a set library without them, and
asks each belief about every held-out set after revealing k of its moves (and, in a
second pass, its item too). Reports, for the moves still hidden:

  precision  share of the belief's top (4 - k) guesses that are in the set
  p(true)    mean probability the belief gives each hidden move
  item top-1 share of sets whose likeliest item (when unrevealed) is the real one

Beliefs: "independent" (usage.SetBelief, each part on its own from usage marginals) and
"library" (setlib.LibraryBelief), the latter also with team context from the held-out
team's other species.

    uv run python scripts/eval_belief.py --holdout 0.15
"""

from __future__ import annotations

import argparse
import random
import zlib
from collections import defaultdict

from champions_rl.setlib import Dex, LibraryBelief, SetLibrary, build_library
from champions_rl.sheets import load_sheets
from champions_rl.usage import SetBelief, UsageStats, fetch_usage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--eval-format", default="gen9championsvgc2026regmdbo3")
    ap.add_argument("--sheets", nargs="+", default=["gen9championsvgc2026regmdbo3", "gen9championsvgc2026regmcbo3"])
    ap.add_argument("--month", default="2026-11")
    ap.add_argument("--usage-format", default="gen9championsvgc2026regmc")
    ap.add_argument("--n-model", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", dest="common", action="store_false",
                    help="score each belief on every set it covers (default: only sets all beliefs cover)")
    args = ap.parse_args()

    sheets = load_sheets(args.sheets)

    def held(r):  # by player + team, so the same team never lands on both sides
        return r["format"] == args.eval_format and zlib.crc32((r["player"] + r["id"]).encode()) % 1000 < args.holdout * 1000

    train = [r for r in sheets if not held(r)]
    test = [r for r in sheets if held(r)]
    chaos = fetch_usage(args.month, args.usage_format, 1500)
    dex = Dex()
    lib = SetLibrary(build_library(chaos, train, dex, n_model=args.n_model, seed=args.seed), dex)
    beliefs = {"independent": SetBelief(UsageStats.load(chaos)), "library": LibraryBelief(lib)}
    print(f"train {len(train)} teams, held out {len(test)} teams ({args.eval_format})")

    rng = random.Random(args.seed)
    acc = defaultdict(lambda: defaultdict(float))
    for rec in test:
        team = [dex.forme_for(m["species"], m["item"]) for m in rec["team"]]
        pre = [dex.base_of(f) if dex.is_mega(f) else f for f in team]  # species as team preview shows it
        ctxs = beliefs["library"].team_context(pre)
        for i, m in enumerate(rec["team"]):
            species = pre[i]  # not Mega Evolved yet: the hardest (and most common) case
            true = set(m["moves"])
            if len(true) < 4:
                continue
            for item_known in (False, True):
                for k in range(4):
                    shown = rng.sample(sorted(true), k)
                    hidden = true - set(shown)
                    posts = {}
                    for name in ("independent", "library", "library+team"):
                        b = beliefs["library" if name.startswith("library") else name]
                        kwargs = {}
                        if name == "library+team":
                            kwargs["context"] = ctxs[i] or None
                        posts[name] = b.posterior(species, shown, item=m["item"] if item_known else None, **kwargs)
                    if args.common and any(post is None for post in posts.values()):
                        continue  # compare on sets every belief covers
                    for name, post in posts.items():
                        if post is None:
                            continue
                        rest = sorted(((mv, p) for mv, p in post.moves.items() if mv not in shown), key=lambda t: -t[1])
                        guess = [mv for mv, _ in rest[:len(hidden)]]
                        key = (name, item_known, k)
                        a = acc[key]
                        a["n"] += 1
                        a["prec"] += len(set(guess) & hidden) / len(hidden)
                        a["ptrue"] += sum(post.moves.get(mv, 0.0) for mv in hidden) / len(hidden)
                        if not item_known and post.items:
                            a["item_n"] += 1
                            a["item"] += max(post.items, key=post.items.get) == m["item"]
    print(f"{'belief':<14}{'item shown':<12}{'k':>2}{'precision':>11}{'p(true)':>9}{'item top-1':>12}{'n':>7}")
    for (name, item_known, k), a in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        item = f"{a['item'] / a['item_n']:.3f}" if a["item_n"] else "-"
        print(f"{name:<14}{str(item_known):<12}{k:>2}{a['prec'] / a['n']:>11.3f}{a['ptrue'] / a['n']:>9.3f}{item:>12}{int(a['n']):>7}")


if __name__ == "__main__":
    main()
