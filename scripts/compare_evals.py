"""Paired comparison of evaluation results on the same suite.

Reads result JSONs from eval_ppo.py / eval_search.py (runs/eval/*.json), picks the row
for each named player against one opponent, and prints the score difference over the
same matchups (mean of per-matchup differences, 95% interval).

Usage:
    uv run python scripts/compare_evals.py runs/eval/ppo_A.json runs/eval/search_B.json --opponent heuristic
    uv run python scripts/compare_evals.py runs/eval/x.json:ppo@160 runs/eval/y.json:ppo@160+d3
    uv run python scripts/compare_evals.py a.json b.json --first 200   # also the first 200 matchups alone
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Tuple

import numpy as np


def rows(spec: str, opponent: str) -> List[Tuple[str, Dict[str, Any], str]]:
    path, _, player = spec.partition(":")
    d = json.loads(open(path, encoding="utf-8").read())
    out = []
    for r in d["results"]:
        if r["b"] == opponent and "pair_scores" in r and (not player or r["a"] == player):
            out.append((f"{r['a']} ({path})", r, d.get("suite_fingerprint", "?")))
    if not out:
        raise SystemExit(f"no row vs {opponent} with pair_scores in {spec}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", help="file.json or file.json:player")
    parser.add_argument("--opponent", default="heuristic")
    parser.add_argument("--first", type=int, default=0, help="also compare over the first N matchups only")
    args = parser.parse_args()
    players = [row for spec in args.results for row in rows(spec, args.opponent)]
    for name, r, fp in players:
        print(f"{100 * r['score']:5.1f}% +/- {100 * r['ci95']:.1f}  {name}  suite {fp}")
    ref_name, ref, ref_fp = players[0]
    a = np.array(ref["pair_scores"])
    for name, r, fp in players[1:]:
        b = np.array(r["pair_scores"])
        if fp != ref_fp or len(a) != len(b):
            print(f"  {name}: different suite, not paired")
            continue
        for n in [len(a)] + ([args.first] if 0 < args.first < len(a) else []):
            diff = b[:n] - a[:n]
            ci = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
            extra = f" (first {n}: {100 * a[:n].mean():.1f}% -> {100 * b[:n].mean():.1f}%)" if n < len(a) else ""
            print(f"  {name} - {ref_name}: {100 * diff.mean():+.1f} +/- {100 * ci:.1f} points over {n} matchups{extra}")


if __name__ == "__main__":
    main()
