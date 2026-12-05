"""Build the self-play team pool. Every team is checked by Showdown's validator.

    uv run python scripts/scrape_team_sheets.py      # real team sheets -> data/sheets/
    uv run python scripts/build_set_library.py       # coherent set library -> data/sets/
    uv run python scripts/build_team_pool.py         # -> data/teams/pool_<format>.jsonl

Sources (the "source" field of each line):
  sheet   real teams from open team sheets, with Stat Points drawn from the species'
          spread groups for the sheet's nature and moves (sheets don't show them)
  usage   coherent generated teams: species by co-usage, each set a whole set from the
          library, re-drawn given what its teammates provide (setlib.sample_library_team)
  mutant  real (sheet/paste) teams with 1-3 members replaced by Pokémon that synergise
          with the rest and keep its archetype (setlib.replace_members); --mutant-mode
          edit gives the old small edits of sheet/usage teams (setlib.mutate_library_team)
  paste   real teams from Showdown export text (--pastes)
  random  random legal teams (random_team.js)

`--sampler independent` builds usage/mutant teams the old way instead (each part of a
set drawn on its own from usage marginals; usage.sample_usage_team / mutate_team).

Output: one {"packed", "export", "source"} per line.
Load it with TeamPool.from_file(path, source_weights={...}).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from poke_env.data import GenData

from champions_rl.config import FORMAT_ID, TEAMS_DIR
from champions_rl.dex import install_champions_dex
from champions_rl.setlib import (SetLibrary, complete_sheet_team, library_path, mutate_library_team, replace_members,
                                 sample_library_team)
from champions_rl.sheets import load_sheets
from champions_rl.teams import (generate_random_teams, import_pastes, load_team_records,
                                validate_sets, write_team_records)
from champions_rl.usage import UsageStats, fetch_usage, mutate_team, sample_usage_team, to_id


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
    ap.add_argument("--library", type=Path, default=library_path())
    ap.add_argument("--sheets", nargs="+", default=["gen9championsvgc2026regmdbo3", "gen9championsvgc2026regmcbo3"])
    ap.add_argument("--max-sheets", type=int, default=10000, help="sheet teams to keep at most")
    ap.add_argument("--sampler", choices=("library", "independent"), default="library")
    ap.add_argument("--month", default="2026-11", help="usage stats for --sampler independent")
    ap.add_argument("--rating", type=int, default=1500)
    ap.add_argument("--usage-format", default="gen9championsvgc2026regmc")
    ap.add_argument("--usage", type=int, default=3000, help="generated teams")
    ap.add_argument("--mutants", type=int, default=2000, help="mutant teams")
    ap.add_argument("--mutant-mode", choices=("replace", "edit"), default="replace",
                    help="replace: 1-3 members of a real team swapped for fitting ones; edit: the old edits")
    ap.add_argument("--mutation-ops", type=int, default=2)
    ap.add_argument("--random", type=int, default=500, help="random legal teams")
    ap.add_argument("--pastes", type=Path, default=None, help="folder of Showdown export .txt files")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=TEAMS_DIR / f"pool_{FORMAT_ID}.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    records = []
    seen = set()

    def add(results, source):
        for r in results:
            if r["packed"] not in seen:
                seen.add(r["packed"])
                records.append({"packed": r["packed"], "export": r["export"], "source": source,
                                "_sets": r.get("sets")})

    lib = SetLibrary.load(args.library) if args.sampler == "library" or args.sheets else None
    if lib is not None:
        print(f"library: {args.library} ({len(lib.species)} species, {lib.meta.get('n_sheet_sets')} sheet sets)")

    if args.sheets and lib is not None:
        sheets = load_sheets(args.sheets)
        # One copy of each distinct team (several players can run the same one), newest format first.
        order = {f: i for i, f in enumerate(args.sheets)}
        sheets.sort(key=lambda r: (order.get(r["format"], 99), -r["uploadtime"]))
        uniq, keys = [], set()
        for r in sheets:
            key = json.dumps(sorted(json.dumps(m, sort_keys=True) for m in r["team"]))
            if key not in keys:
                keys.add(key)
                uniq.append(r["team"])
        teams = [t for t in (complete_sheet_team(t, lib, rng) for t in uniq[:args.max_sheets]) if t]
        results = validate_sets(teams)
        bad = collections.Counter(r["problems"][0][:80] for r in results if not r["ok"])
        add([r for r in results if r["ok"]], "sheet")
        print(f"sheet: {sum(r['ok'] for r in results)} valid of {len(uniq)} distinct teams, "
              f"{sum(bad.values())} rejected")
        for problem, k in bad.most_common(3):
            print(f"    {k} x {problem}")

    if args.pastes:
        pasted = import_pastes(sorted(args.pastes.glob("*.txt")))
        bad = [r for r in pasted if not r["ok"]]
        print(f"paste: {len(pasted) - len(bad)} valid, {len(bad)} rejected")
        add([r for r in pasted if r["ok"]], "paste")

    if args.sampler == "library":
        add(validated(lambda k: [sample_library_team(lib, rng) for _ in range(k)], args.usage, "usage"), "usage")
        if args.mutant_mode == "replace":
            parents = [r["_sets"] for r in records if r["_sets"] and r["source"] in ("sheet", "paste")]

            def make_mutants(k):
                out = []
                while len(out) < k:
                    child = replace_members(rng.choice(parents), lib, rng)
                    if child is not None:
                        out.append(child)
                return out
        else:
            parents = [r["_sets"] for r in records if r["_sets"]]

            def make_mutants(k):
                return [mutate_library_team(rng.choice(parents), lib, rng, args.mutation_ops) for _ in range(k)]
        if parents and args.mutants:
            add(validated(make_mutants, args.mutants, "mutant"), "mutant")
    else:
        stats = UsageStats.load(fetch_usage(args.month, args.usage_format, args.rating))
        add(validated(lambda k: [sample_usage_team(stats, rng) for _ in range(k)], args.usage, "usage"), "usage")
        parents = [r["_sets"] for r in records if r["_sets"]]
        if parents and args.mutants:
            add(validated(lambda k: [mutate_team(rng.choice(parents), stats, rng, args.mutation_ops)
                                     for _ in range(k)], args.mutants, "mutant"), "mutant")

    if args.random:
        path = generate_random_teams(args.random, args.seed,
                                     out=TEAMS_DIR / f"random_{FORMAT_ID}_{args.seed}.jsonl")
        add(load_team_records(path), "random")

    # Every species must be one poke-env knows, or the battle crashes when it shows up.
    install_champions_dex()
    pokedex = GenData.from_gen(9).pokedex

    def known(packed):
        return all(to_id(f[1] or f[0]) in pokedex for f in (c.split("|") for c in packed.split("]")) if len(f) > 1)

    unknown = [r for r in records if not known(r["packed"])]
    if unknown:
        print(f"dropped {len(unknown)} teams with a species poke-env doesn't know")
        records = [r for r in records if known(r["packed"])]
    for r in records:
        r.pop("_sets", None)
    n = write_team_records(records, args.out)
    counts = collections.Counter(r["source"] for r in records)
    print(f"wrote {n} teams to {args.out}: {dict(counts)}")


if __name__ == "__main__":
    main()
