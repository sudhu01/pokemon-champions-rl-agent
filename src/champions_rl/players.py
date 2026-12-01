"""Baseline players. These are the fixed opponents used to measure training progress."""

from __future__ import annotations

import random

from poke_env.battle import AbstractBattle, DoubleBattle
from poke_env.player import BattleOrder, Player


def random_bring_four(battle: AbstractBattle, rng: random.Random = random) -> str:  # type: ignore[assignment]
    """Pick a random 4 (the first 2 picked lead) and mark them as selected."""
    team = list(battle.team.values())
    picked_size = battle.max_team_size or 4
    order = rng.sample(range(1, len(team) + 1), k=min(picked_size, len(team)))
    for slot in order:
        team[slot - 1]._selected_in_teampreview = True
    return "/team " + "".join(str(slot) for slot in order)


class RandomDoublesPlayer(Player):
    """Uniformly random legal choices at team preview and on every turn."""

    def teampreview(self, battle: AbstractBattle) -> str:
        return random_bring_four(battle)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        assert isinstance(battle, DoubleBattle), "Champions VGC is a doubles format"
        return self.choose_random_doubles_move(battle)
