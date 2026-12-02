"""Checks that the Champions data pipeline (Showdown export -> poke-env) is wired correctly.

Needs the dex export and team file (scripts/setup_showdown.ps1, showdown_tools/random_team.js);
no server required.
"""

from pathlib import Path

import pytest
from poke_env.battle import Move, Pokemon
from poke_env.data import GenData

from champions_rl.config import DEX_DIR, FORMAT_ID, TEAMS_DIR
from champions_rl.dex import install_champions_dex, legal_data
from champions_rl.teams import load_packed_teams

pytestmark = pytest.mark.skipif(
    not (DEX_DIR / "legal.json").exists(), reason="run showdown_tools/export_dex.js first"
)


def test_poke_env_uses_champions_data():
    data = install_champions_dex()
    assert GenData.from_format(FORMAT_ID) is data
    # Champions-only Mega that poke-env's bundled data doesn't know.
    assert Pokemon(gen=9, species="garchompmegaz").base_stats["spe"] > 0
    # Champions changed Make It Rain from 100% to 95% accuracy.
    assert Move("makeitrain", gen=9).accuracy == pytest.approx(0.95)


def test_type_chart():
    chart = install_champions_dex().type_chart
    assert chart["FAIRY"]["DRAGON"] == 0.0
    assert chart["STEEL"]["FIRE"] == 2.0
    assert chart["WATER"]["FIRE"] == 0.5


def test_legal_pool_covers_core_archetypes():
    species = legal_data()["species"]
    # Weather, protect-the-king and meta staples named in the project brief.
    for name in ["Charizard", "Pelipper", "Torkoal", "Sinistcha", "Blastoise", "Incineroar", "Rillaboom"]:
        assert name in species, name
    assert "Charizardite Y" in species["Charizard"]["megaStones"]
    assert "Drizzle" in species["Pelipper"]["abilities"]
    assert "Hospitality" in species["Sinistcha"]["abilities"]


def test_random_team_file():
    path: Path = TEAMS_DIR / "random_regmd.jsonl"
    if not path.exists():
        pytest.skip("generate teams with showdown_tools/random_team.js first")
    teams = load_packed_teams(path)
    assert teams
    assert all(team.count("]") == 5 for team in teams)  # packed format: 6 members
