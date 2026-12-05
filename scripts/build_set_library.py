"""Build the coherent set library (champions_rl.setlib) from usage stats and team sheets.

    uv run python scripts/scrape_team_sheets.py          # data/sheets/*.jsonl first
    uv run python scripts/build_set_library.py           # -> data/sets/library_<format>.json

The library feeds the team pool (build_team_pool.py) and the opponent-set belief
(train_ppo.py --belief-library). Rebuild both, and train a new model, when it changes.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

from champions_rl.config import FORMAT_ID
from champions_rl.setlib import Dex, LibraryBelief, SetLibrary, build_library, library_path
from champions_rl.sheets import load_sheets
from champions_rl.usage import fetch_usage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2026-11")
    ap.add_argument("--usage-format", default="gen9championsvgc2026regmc")
    ap.add_argument("--rating", type=int, default=1500)
    ap.add_argument("--sheets", nargs="+", default=["gen9championsvgc2026regmdbo3", "gen9championsvgc2026regmcbo3"])
    ap.add_argument("--n-model", type=int, default=600, help="model sets drawn per species")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=library_path())
    args = ap.parse_args()

    t0 = time.time()
    chaos = fetch_usage(args.month, args.usage_format, args.rating)
    sheets = load_sheets(args.sheets)
    print(f"sheets: {len(sheets)} teams {dict(collections.Counter(s['format'] for s in sheets))}")
    data = build_library(chaos, sheets, Dex(), n_model=args.n_model, seed=args.seed)
    data["meta"].update(month=args.month, usage_format=args.usage_format, rating=args.rating,
                        sheets=args.sheets, target_format=FORMAT_ID)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    sp = data["species"]
    n_sets = sum(len(v["sets"]) for v in sp.values())
    with_sheets = sum(v["n_sheets"] > 0 for v in sp.values())
    print(f"{len(sp)} species ({with_sheets} with sheets), {n_sets} sets, {data['meta']['n_sheet_sets']} sheet sets, "
          f"{args.out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s -> {args.out}")

    # A few lifts and one belief update, as a sanity check.
    lib = SetLibrary(data)
    lifts = lib.lifts
    for item, cat in (("choicespecs", "Status"), ("assaultvest", "Status"), ("choiceband", "Special")):
        print(f"  lift {item} x {cat} moves: {lifts.item_cat.get(item, {}).get(cat, 1.0):.2f}")
    print(f"  lift trickroom x lowered Speed: {lifts.move_minus.get('trickroom', {}).get('spe', 1.0):.2f}")
    print(f"  team lift slow nature | Trick Room teammate: {lifts.team.get('trickroom', {}).get('slow', 1.0):.2f}")
    belief = LibraryBelief(lib)
    for species, item in (("Gholdengo", None), ("Gholdengo", "choicespecs")):
        post = belief.posterior(species, item=item)
        if post:
            top = sorted(post.moves.items(), key=lambda kv: -kv[1])[:6]
            print(f"  {species} item={item}: " + ", ".join(f"{m} {p:.2f}" for m, p in top))


if __name__ == "__main__":
    main()
