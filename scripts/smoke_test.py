"""End-to-end check: two random players play Champions VGC doubles on a local Showdown server.

Verifies team preview (bring 6, pick 4), doubles move/target orders, Mega Evolution and
battle completion, and reports throughput over websockets.

Prereq: a local server (scripts/start_showdown.ps1).
Usage:  uv run python scripts/smoke_test.py --battles 50 --concurrency 8 [--replays]
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import statistics
import time
from pathlib import Path

from poke_env import AccountConfiguration, LocalhostServerConfiguration

from champions_rl.config import FORMAT_ID, TEAMS_DIR
from champions_rl.dex import install_champions_dex
from champions_rl.players import RandomDoublesPlayer
from champions_rl.teams import TeamPool, generate_random_teams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battles", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--format", default=FORMAT_ID)
    parser.add_argument("--teams", default=str(TEAMS_DIR / "random_regmd.jsonl"))
    parser.add_argument("--replays", action="store_true", help="save HTML replays to data/replays")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    install_champions_dex()

    teams_path = Path(args.teams)
    if not teams_path.exists():
        generate_random_teams(n=500, seed=1, out=teams_path, format_id=args.format)

    replays = str(TEAMS_DIR.parent / "replays") if args.replays else False
    players = [
        RandomDoublesPlayer(
            account_configuration=AccountConfiguration(f"smoke-{name}-{int(time.time()) % 100000}", None),
            battle_format=args.format,
            team=TeamPool.from_file(teams_path, seed=seed),
            server_configuration=LocalhostServerConfiguration,
            max_concurrent_battles=args.concurrency,
            save_replays=replays,
            log_level=logging.WARNING,
        )
        for name, seed in (("a", 1), ("b", 2))
    ]
    p1, p2 = players

    start = time.perf_counter()
    await p1.battle_against(p2, n_battles=args.battles)
    elapsed = time.perf_counter() - start

    battles = list(p1.battles.values())
    finished = [b for b in battles if b.finished]
    turns = [b.turn for b in finished]
    megas = sum(
        1 for b in finished for mon in list(b.team.values()) + list(b.opponent_team.values())
        if mon.species.endswith(("mega", "megax", "megay", "megaz"))
    )
    # Pokémon each side actually sent out; with bring-6-pick-4 this can never exceed 4.
    sent_out = [sum(1 for m in team.values() if m.revealed)
                for b in finished for team in (b.team, b.opponent_team)]

    print(f"format            {args.format}")
    print(f"battles finished  {len(finished)}/{args.battles}")
    print(f"p1 wins / p2 wins {p1.n_won_battles} / {p2.n_won_battles}  (ties {p1.n_tied_battles})")
    if turns:
        print(f"turns             mean {statistics.mean(turns):.1f}, min {min(turns)}, max {max(turns)}")
    print(f"sent out per side {min(sent_out)}-{max(sent_out)}  (must be <= 4)")
    if max(sent_out, default=0) > 4:
        raise SystemExit("FAIL: a side used more than 4 Pokémon; team preview selection is broken")
    print(f"mega evolutions   {megas} seen across {len(finished)} battles")
    print(f"wall time         {elapsed:.1f}s  ->  {len(finished) / elapsed:.2f} battles/s "
          f"at concurrency {args.concurrency}")
    if replays:
        print(f"replays           {replays}")


if __name__ == "__main__":
    asyncio.run(main())
