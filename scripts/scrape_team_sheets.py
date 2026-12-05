"""Download open team sheets from public Champions Bo3 replays (see champions_rl.sheets).

    uv run python scripts/scrape_team_sheets.py                      # M-D and M-C Bo3
    uv run python scripts/scrape_team_sheets.py --formats gen9championsvgc2026regmdbo3 --max-series 2000

Resumable: replays already in data/sheets/<format>.jsonl are skipped.
"""

from __future__ import annotations

import argparse

from champions_rl.sheets import SHEETS_DIR, scrape


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="+",
                    default=["gen9championsvgc2026regmdbo3", "gen9championsvgc2026regmcbo3"])
    ap.add_argument("--max-series", type=int, default=3000, help="per format")
    ap.add_argument("--sleep", type=float, default=0.4, help="seconds between requests")
    args = ap.parse_args()
    for fmt in args.formats:
        scrape(fmt, SHEETS_DIR / f"{fmt}.jsonl", max_series=args.max_series, sleep=args.sleep)


if __name__ == "__main__":
    main()
