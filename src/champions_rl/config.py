"""Project-wide settings. Everything regulation-specific hangs off FORMAT_ID, so moving
from Reg M-C to M-D means changing one value and re-exporting the dex."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FORMAT_ID = os.environ.get("CHAMPIONS_FORMAT", "gen9championsvgc2026regmc")

# Pokémon Showdown checkout (kept outside OneDrive so node_modules isn't synced).
SHOWDOWN_DIR = Path(os.environ.get("SHOWDOWN_DIR", Path.home() / "dev" / "pokemon-showdown"))
SHOWDOWN_PORT = int(os.environ.get("SHOWDOWN_PORT", "8000"))

DATA_DIR = PROJECT_ROOT / "data"
DEX_DIR = DATA_DIR / "dex" / FORMAT_ID
TEAMS_DIR = DATA_DIR / "teams"
SHOWDOWN_TOOLS_DIR = PROJECT_ROOT / "showdown_tools"
