"""Join the shard files of one sharded `eval_search.py --shard START:END` run into one result
file, as if the full suite had been played in one go (`compare_evals.py` reads it like any other).

    uv run python scripts/merge_evals.py runs/x/eval/64x2/search_shard*.json --out runs/x/eval/64x2.json

The shards must come from the same full suite and cover it exactly, without gaps or overlaps.
Per-matchup scores are concatenated in suite order; counts, seconds and env/search counters are
summed; tactic rates are averaged weighted by games (an approximation: the exact weights are
per-decision counts, which the files don't keep).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List


def ci95(scores: List[float]) -> float:
    n = len(scores)
    if n < 2:
        return float("nan")
    mean = sum(scores) / n
    return 1.96 * math.sqrt(sum((x - mean) ** 2 for x in scores) / (n - 1) / n)


def add(into: Dict[str, Any], d: Dict[str, Any]) -> None:
    for k, v in d.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            into[k] = into.get(k, 0) + v


def merge_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    games = sum(r["games"] for r in rows)
    out: Dict[str, Any] = {"a": rows[0]["a"], "b": rows[0]["b"]}
    for k in ("wins", "losses", "ties", "games", "seconds"):
        out[k] = sum(r[k] for r in rows)
    out["score"] = (out["wins"] + 0.5 * out["ties"]) / games
    out["pair_scores"] = [x for r in rows for x in r["pair_scores"]]
    out["ci95"] = ci95(out["pair_scores"])
    out["mean_turns"] = sum(r["mean_turns"] * r["games"] for r in rows) / games
    out["env_stats"] = {}
    for r in rows:
        add(out["env_stats"], r.get("env_stats", {}))
    out["tactics"] = {}
    for side in ("a", "b"):
        keys = rows[0].get("tactics", {}).get(side, {})
        out["tactics"][side] = {k: sum(r["tactics"][side][k] * r["games"] for r in rows) / games for k in keys}
    if "search_stats" in rows[0]:
        out["search_stats"] = {}
        for r in rows:
            add(out["search_stats"], r["search_stats"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shards", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    files = sorted((json.loads(Path(p).read_text(encoding="utf-8")) for p in args.shards), key=lambda d: d["shard"][0])
    first = files[0]
    fp, n = first["full_suite_fingerprint"], first["args"]["matchups"]
    pos = 0
    for d in files:
        if d["full_suite_fingerprint"] != fp or d["checkpoint"] != first["checkpoint"]:
            raise SystemExit(f"shard {d['shard']} is from a different suite or checkpoint")
        if d["shard"][0] != pos:
            raise SystemExit(f"shards don't tile the suite: expected one starting at {pos}, got {d['shard']}")
        pos = d["shard"][1]
    if pos != n:
        raise SystemExit(f"shards end at matchup {pos}, the suite has {n}")
    players = [r["a"] for r in first["results"]]
    results = []
    for i, name in enumerate(players):
        rows = [d["results"][i] for d in files]
        if any(r["a"] != name for r in rows):
            raise SystemExit("shards list their players in different orders")
        results.append(merge_rows(rows))
    merged = {k: first[k] for k in ("format", "checkpoint", "update", "sources")}
    merged.update({"suite": first["full_suite"], "suite_fingerprint": fp, "args": {**first["args"], "shard": ""},
                   "merged_from": len(files), "results": results})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    for r in results:
        print(f"{r['a']} vs {r['b']}: {100 * r['score']:.1f}% +/- {100 * r['ci95']:.1f} "
              f"({r['wins']}-{r['losses']}-{r['ties']} in {r['games']} games)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
