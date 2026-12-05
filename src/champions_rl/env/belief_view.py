"""What a player's view tells the opponent-set belief, in one place for the observation
encoder and the action features.

With the coherent belief (`setlib.LibraryBelief`) a foe's posterior uses everything
revealed: moves, item (the original one if consumed or knocked off), ability, speed
bounds from turn order (sim/speed.py), and what its teammates seen at team preview
probably provide (Trick Room, Tailwind, weather). With the independent
`usage.SetBelief`, which older checkpoints were trained with, only revealed moves are
passed, exactly as before, so those checkpoints see the inputs they were trained on.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from champions_rl.sim.speed import known_item, to_id

Context = Tuple[Tuple[str, float], ...]


def coherent(belief: Any) -> bool:
    return belief is not None and hasattr(belief, "team_context")


def line_up(view: Any) -> Dict[str, int]:
    """Each seen opponent Pokémon's team-preview row (by base species), cached on the view."""
    preview = view.teampreview_opponent_team[:6]
    seen = view._opponent_team  # not .opponent_team: that falls back to the preview team
    slots = view.preview_rows
    if len(slots) < len(seen):
        taken = set(slots.values())
        for ident, mon in seen.items():
            if ident in slots:
                continue
            base = mon.base_species
            row = next((i for i, p in enumerate(preview) if i not in taken and p.base_species == base), None)
            if row is None:  # Illusion and other mismatches: first free row
                row = next((i for i in range(6) if i not in taken), None)
            if row is not None:
                slots[ident] = row
                taken.add(row)
    return slots


_ctx_cache: Dict[tuple, List[Context]] = {}


def opponent_contexts(belief: Any, view: Any) -> List[Context]:
    """Team context for each opponent team-preview row (empty for the independent belief)."""
    preview = view.teampreview_opponent_team[:6]
    if not coherent(belief) or not preview:
        return [()] * max(len(preview), 6)
    species = [p.species for p in preview]
    revealed: List[Tuple[str, ...]] = [()] * len(species)
    abilities: List[Optional[str]] = [None] * len(species)
    seen = view._opponent_team
    for ident, row in line_up(view).items():
        mon = seen.get(ident)
        if mon is not None and row < len(species):
            revealed[row] = tuple(sorted(mon.moves))
            abilities[row] = to_id(mon.ability) if mon.ability else None
    key = (id(belief), tuple(species), tuple(revealed), tuple(abilities))
    hit = _ctx_cache.get(key)
    if hit is None:
        if len(_ctx_cache) > 50_000:
            _ctx_cache.clear()
        hit = _ctx_cache[key] = belief.team_context(species, revealed, abilities)
    return list(hit) + [()] * (6 - len(hit))


def speed_bounds(view: Any, ident: str, species: str) -> Optional[Tuple[float, float]]:
    return getattr(view, "speed_bounds", {}).get((ident, to_id(species)))


def foe_posterior(belief: Any, view: Any, ident: str, mon: Any, forme: Optional[str],
                  context: Context = ()) -> Any:
    """The belief's posterior for one seen opponent Pokémon (None without usage data)."""
    species = forme or mon.species
    revealed = tuple(mon.moves)
    if not coherent(belief):
        return belief.posterior(species, revealed)
    return belief.posterior(species, revealed, item=known_item(view, ident, mon),
                            ability=to_id(mon.ability) if mon.ability else None,
                            context=context or None, speed=speed_bounds(view, ident, species))


def preview_context(belief: Any, view: Any, ident: str) -> Context:
    if not coherent(belief):
        return ()
    row = line_up(view).get(ident)
    return opponent_contexts(belief, view)[row] if row is not None else ()
