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


def fix_locked_moves(battle: DoubleBattle, message: str) -> str:
    """Send locked moves (Outrage, Uproar, recharge...) as `move 1`.

    poke-env names moves by id. For a locked move the request carries no target type,
    so Showdown parses a named move as single-target and rejects it with "needs a
    target". The slot index form is what Showdown's own client sends.
    """
    active = (battle.last_request or {}).get("active")
    if not active or not message.startswith("/choose "):
        return message
    parts = message[len("/choose "):].split(", ")
    for i, slot in enumerate(active[: len(parts)]):
        moves = slot.get("moves", [])
        if len(moves) == 1 and "target" not in moves[0] and parts[i].startswith("move "):
            parts[i] = "move 1"
    return "/choose " + ", ".join(parts)


def random_policy(battle: DoubleBattle) -> str:
    """Policy form of RandomDoublesPlayer, for the direct simulator bridge."""
    if battle.teampreview:
        return random_bring_four(battle)
    return fix_locked_moves(battle, Player.choose_random_doubles_move(battle).message)
