"""Observation encoders for the battle model.

Actor (`encode_actor`): only what the deciding player can see. Ten Pokémon rows:

    rows 0-3  our four, in request order (active slot a, active slot b, bench, bench),
              which is also the order switch actions refer to
    rows 4-9  the opponent's six, in team-preview order. Rows for Pokémon not yet seen
              in battle carry only the species (from team preview).

Critic (`encode_state`): the full state, for the asymmetric critic only. It is the actor
observation plus four more rows: the opponent's four as the opponent's own request
describes them (exact HP, stats, items, abilities, all moves). Both players' views live
in the same Python process, so this needs no extra simulator output.

Opponent-set belief (optional `belief`): opponent rows (seen or not) get their
unrevealed move slots filled with the most likely remaining moves, an unknown item /
ability with the most likely one, and expected stats. `F_MOVE_PROB` / `F_ITEM_PROB` /
`F_ABILITY_PROB` hold the probabilities (1 for revealed facts) and `F_MOVE_KNOWN` still
marks what was actually revealed. With the coherent `setlib.LibraryBelief` the guesses
use every revealed fact about the Pokémon (moves, item, ability, speed order) and its
team-preview teammates (env/belief_view.py); with the independent `usage.SetBelief`
only revealed moves. Without a belief those columns are 0 for the opponent and 1 for
our own rows.

Last turn (`TrackedBattle.move_order`): which Pokémon used a move in the most recent
turn with moves, in what order, and which of its move slots. With the policy's memory
this is how it can learn who outspeeds whom.

Each row is 7 integer ids (species/forme, item, ability, moves 1-4; see vocab.py)
plus `MON_FEATURES` floats. Static facts about ids (types, base stats, move power)
are in vocab.build_static_tables, for the network to look up. The species id is the
current forme (Mega, Mega-Z...), which poke-env doesn't track for the opponent. `field` holds weather,
terrain, rooms, both sides' conditions, turn number and request type.

Rows are filled as Python lists and copied into numpy once; per-set constants of
our own rows are cached. The Python process is the throughput bottleneck, so keep this cheap.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from poke_env.battle import Effect, Field, Pokemon, SideCondition, Weather

from champions_rl.env.actions import Kind
from champions_rl.env.belief_view import coherent, foe_posterior, line_up, opponent_contexts
from champions_rl.env.vocab import STATS, TYPE_INDEX, UNKNOWN, Vocab, default_vocab
from champions_rl.sim.bridge import TrackedBattle, to_id

ACTOR_ROWS = 10
STATE_ROWS = 8
TEAMPREVIEW_ROWS = 12
ID_COLS = 7  # species, item, ability, move 1-4

# --- per-Pokémon feature layout -------------------------------------------------------

_STATUS = ("brn", "frz", "par", "psn", "tox", "slp")
_BOOSTS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")

# Volatile effects worth a column. Grouped effects share one column.
_EFFECT_GROUPS: Sequence[Tuple[str, ...]] = (
    ("SUBSTITUTE",), ("PROTECT", "BANEFUL_BUNKER", "BURNING_BULWARK", "KINGS_SHIELD",
                      "SILK_TRAP", "SPIKY_SHIELD", "OBSTRUCT", "MAX_GUARD"),
    ("CONFUSION",), ("ENCORE",), ("TAUNT",), ("LEECH_SEED",), ("YAWN",), ("TORMENT",),
    ("DISABLE",), ("HEAL_BLOCK",), ("ATTRACT",), ("FOLLOW_ME", "RAGE_POWDER", "SPOTLIGHT"),
    ("HELPING_HAND",), ("FOCUS_ENERGY", "DRAGON_CHEER", "LASER_FOCUS"), ("SALT_CURE",),
    ("PARTIALLY_TRAPPED", "BIND", "WRAP", "FIRE_SPIN", "WHIRLPOOL", "SAND_TOMB", "INFESTATION",
     "MAGMA_STORM", "CLAMP", "SNAP_TRAP", "THUNDER_CAGE"),
    ("TRAPPED", "OCTOLOCK", "NO_RETREAT"), ("MAGNET_RISE", "TELEKINESIS"), ("SMACK_DOWN",),
    ("ROOST",), ("GLAIVE_RUSH",), ("CHARGE",), ("STOCKPILE", "STOCKPILE1", "STOCKPILE2", "STOCKPILE3"),
    ("LOCKED_MOVE", "UPROAR"), ("THROAT_CHOP",), ("SYRUP_BOMB",), ("TAR_SHOT",), ("COMMANDER",),
    ("FLASH_FIRE",), ("PROTOSYNTHESIS", "PROTOSYNTHESISATK", "PROTOSYNTHESISDEF", "PROTOSYNTHESISSPA",
                      "PROTOSYNTHESISSPD", "PROTOSYNTHESISSPE", "QUARK_DRIVE", "QUARKDRIVEATK",
                      "QUARKDRIVEDEF", "QUARKDRIVESPA", "QUARKDRIVESPD", "QUARKDRIVESPE"),
    ("SLOW_START",), ("IMPRISON",), ("ENDURE",), ("DESTINY_BOND", "GRUDGE"), ("POWDER",),
    ("ELECTRIFY",), ("INGRAIN", "AQUA_RING"), ("CURSE", "NIGHTMARE"), ("EMBARGO",),
    ("MIRACLE_EYE", "FORESIGHT"), ("TYPECHANGE", "TYPEADD"), ("MINIMIZE",), ("DEFENSE_CURL",),
    ("GASTRO_ACID",), ("POWER_TRICK",), ("MUST_RECHARGE",),
)
_EFFECT_COLUMN: Dict[Effect, int] = {
    Effect[name]: col for col, group in enumerate(_EFFECT_GROUPS) for name in group if name in Effect.__members__
}
_PERISH = {Effect.PERISH0: 0, Effect.PERISH1: 1, Effect.PERISH2: 2, Effect.PERISH3: 3}
_MUST_RECHARGE_COL = _EFFECT_COLUMN[Effect.MUST_RECHARGE]
_RETYPE = {Effect.TYPECHANGE, Effect.TYPEADD}
_STATUS_COL = {s: i for i, s in enumerate(_STATUS)}


class _Layout:
    def __init__(self) -> None:
        self.size = 0

    def add(self, n: int) -> int:
        start = self.size
        self.size += n
        return start


_L = _Layout()
F_HP = _L.add(1)
F_STATUS = _L.add(len(_STATUS))
F_STATUS_TURNS = _L.add(1)
F_BOOSTS = _L.add(len(_BOOSTS))
F_SLOT = _L.add(3)  # active slot a, active slot b, bench
F_FAINTED = _L.add(1)
F_REVEALED = _L.add(1)  # seen in this battle (always 1 for our own)
F_EXACT = _L.add(1)  # row comes from the owner's request (exact info)
F_CAN_MEGA = _L.add(1)  # holds its Mega Stone (if known) and the side hasn't Mega Evolved
F_ITEM_KNOWN = _L.add(1)
F_ABILITY_KNOWN = _L.add(1)
F_STATS = _L.add(len(STATS))  # exact for our own; the belief's expected stats for the opponent
F_MOVE_PP = _L.add(4)
F_MOVE_DISABLED = _L.add(4)
F_MOVE_KNOWN = _L.add(4)
F_MOVE_PROB = _L.add(4)  # P(the Pokémon has this move): 1 if known, the belief's estimate otherwise
F_ITEM_PROB = _L.add(1)
F_ABILITY_PROB = _L.add(1)
F_LAST_MOVED = _L.add(1)  # used a move in the most recent turn with moves
F_LAST_ORDER = _L.add(1)  # its place in that turn's order: 0 first .. 1 fourth or later
F_LAST_MOVE = _L.add(4)  # which move slot it used
F_TYPES = _L.add(len(TYPE_INDEX))  # types set by a move/ability (Soak...); 0 = the species' own
F_PROTECT_COUNT = _L.add(1)
F_FIRST_TURN = _L.add(1)
F_PREPARING = _L.add(1)
F_PERISH = _L.add(1)
F_EFFECTS = _L.add(len(_EFFECT_GROUPS))
MON_FEATURES = _L.size

# --- field layout ---------------------------------------------------------------------

_WEATHER_COL = {Weather.SUNNYDAY: 0, Weather.RAINDANCE: 1, Weather.SANDSTORM: 2, Weather.SNOWSCAPE: 3,
                Weather.HAIL: 3, Weather.DESOLATELAND: 4, Weather.PRIMORDIALSEA: 5, Weather.DELTASTREAM: 6}
_TERRAIN_COL = {Field.ELECTRIC_TERRAIN: 0, Field.GRASSY_TERRAIN: 1, Field.MISTY_TERRAIN: 2,
                Field.PSYCHIC_TERRAIN: 3}
_ROOM_COL = {Field.TRICK_ROOM: 0, Field.GRAVITY: 1, Field.MAGIC_ROOM: 2, Field.WONDER_ROOM: 3,
             Field.FAIRY_LOCK: 4}
# Timed side conditions get a flag and a turns-elapsed column.
_TIMED_SIDE = {SideCondition.TAILWIND: 0, SideCondition.REFLECT: 1, SideCondition.LIGHT_SCREEN: 2,
               SideCondition.AURORA_VEIL: 3, SideCondition.SAFEGUARD: 4, SideCondition.MIST: 5}
_FLAG_SIDE = {SideCondition.STEALTH_ROCK: 0, SideCondition.STICKY_WEB: 1, SideCondition.WIDE_GUARD: 2,
              SideCondition.QUICK_GUARD: 3, SideCondition.CRAFTY_SHIELD: 4, SideCondition.MATBLOCK: 5,
              SideCondition.FIRE_PLEDGE: 6, SideCondition.GRASS_PLEDGE: 7, SideCondition.WATER_PLEDGE: 8}
_LAYERED_SIDE = {SideCondition.SPIKES: (0, 3), SideCondition.TOXIC_SPIKES: (1, 2)}
_SIDE_SIZE = 2 * len(_TIMED_SIDE) + len(_FLAG_SIDE) + len(_LAYERED_SIDE)

_FL = _Layout()
G_WEATHER = _FL.add(7)
G_WEATHER_TURNS = _FL.add(1)
G_TERRAIN = _FL.add(4)
G_TERRAIN_TURNS = _FL.add(1)
G_ROOMS = _FL.add(len(_ROOM_COL))
G_ROOM_TURNS = _FL.add(len(_ROOM_COL))
G_SIDE_OURS = _FL.add(_SIDE_SIZE)
G_SIDE_THEIRS = _FL.add(_SIDE_SIZE)
G_TURN = _FL.add(2)  # turn / 10 and min(turn, 20) / 20
G_MEGA_USED = _FL.add(2)  # us, them
G_LEFT = _FL.add(2)  # Pokémon not fainted: ours / 4, theirs / 4 (as far as we know)
G_KIND = _FL.add(2)  # move request, forced switch
G_FORCED = _FL.add(2)  # which of our slots must switch
FIELD_FEATURES = _FL.size


class ObsEncoder:
    def __init__(self, vocab: Optional[Vocab] = None, belief: Optional[Any] = None):
        self.vocab = vocab or default_vocab()
        self.belief = belief  # usage.SetBelief or None
        self._belief_cache: Dict[tuple, Optional[tuple]] = {}
        self._unseen_cache: Dict[tuple, Tuple[List[int], List[float]]] = {}
        self._species_cache: Dict[str, int] = {}
        # Per-set constants of our own rows (ids, known-move flags, stats), keyed by set.
        self._own_static_cache: Dict[tuple, Tuple[List[int], List[float]]] = {}
        self._max_pp: Dict[str, int] = {}
        self._mega_stone_items = set(self.vocab.mega_stones)

    # --- public API -------------------------------------------------------------------

    def encode_batch(self, decisions: Sequence[Any], critic: bool = True) -> Dict[str, np.ndarray]:
        """Stacked actor observations (and critic rows) for move/switch `Decision`s.

        Same arrays as `encode_actor` / `encode_state` with a leading batch axis, but
        converted to numpy once per batch, which is most of the saving.
        """
        ids, feats, fields, x_ids, x_feats = [], [], [], [], []
        for d in decisions:
            i, f, g = self._actor_lists(d.view, d.kind)
            ids.append(i)
            feats.append(f)
            fields.append(g)
            if critic:
                i, f = _blank(STATE_ROWS - 4)
                self._own_rows(i, f, 0, d.other_view, d.other_view.last_request or {})
                x_ids.append(i)
                x_feats.append(f)
        out = {"mon_ids": np.array(ids, dtype=np.int32), "mon_feats": np.array(feats, dtype=np.float32),
               "field": np.array(fields, dtype=np.float32)}
        if critic:
            out["opp_exact_ids"] = np.array(x_ids, dtype=np.int32)
            out["opp_exact_feats"] = np.array(x_feats, dtype=np.float32)
        return out

    def encode_actor(self, view: TrackedBattle, kind: Kind = Kind.MOVE) -> Dict[str, np.ndarray]:
        """The deciding player's observation: `mon_ids`, `mon_feats` (10 rows), `field`."""
        ids, feats, field = self._actor_lists(view, kind)
        return {"mon_ids": np.array(ids, dtype=np.int32), "mon_feats": np.array(feats, dtype=np.float32),
                "field": np.array(field, dtype=np.float32)}

    def _actor_lists(self, view: TrackedBattle, kind: Kind) -> Tuple[list, list, List[float]]:
        ids, feats = _blank(ACTOR_ROWS)
        request = view.last_request or {}
        self._own_rows(ids, feats, 0, view, request)
        self._opponent_rows(ids, feats, 4, view)
        return ids, feats, self._field(view, request, kind)

    def encode_state(self, other: TrackedBattle) -> Dict[str, np.ndarray]:
        """Critic-only extra input: the opponent's four as their own request describes them.

        The critic's full state is the actor observation plus these rows (`other` is the
        opponent's own view, `Decision.other_view`).
        """
        ids, feats = _blank(STATE_ROWS - 4)
        self._own_rows(ids, feats, 0, other, other.last_request or {})
        return {"opp_exact_ids": np.array(ids, dtype=np.int32),
                "opp_exact_feats": np.array(feats, dtype=np.float32)}

    def encode_teampreview(self, view: TrackedBattle) -> Dict[str, np.ndarray]:
        """Team preview: our six (full sets) then their six (species only)."""
        ids, feats = _blank(TEAMPREVIEW_ROWS)
        request = view.last_request or {}
        for r, req_mon in enumerate(request.get("side", {}).get("pokemon", [])[:6]):
            self._own_row(ids, feats, r, req_mon, None, None, 2, False)
        for r, mon in enumerate(view.teampreview_opponent_team[:6]):
            ids[6 + r] = [self.vocab.species.get(mon.species, UNKNOWN), 0, 0, 0, 0, 0, 0]
            feats[6 + r] = _UNSEEN
        return {"mon_ids": np.array(ids, dtype=np.int32), "mon_feats": np.array(feats, dtype=np.float32)}

    # --- rows -------------------------------------------------------------------------

    def _species(self, name: str) -> int:
        idx = self._species_cache.get(name)
        if idx is None:
            idx = self.vocab.species.get(to_id(name), UNKNOWN)
            self._species_cache[name] = idx
        return idx

    def _move_pp(self, move: Any) -> float:
        mx = self._max_pp.get(move.id)
        if mx is None:
            mx = self._max_pp[move.id] = max(move.max_pp, 1)
        return move.current_pp / mx

    def _own_rows(self, ids: List[List[int]], feats: List[List[float]], row0: int, view: TrackedBattle,
                  request: Dict[str, Any]) -> None:
        order = getattr(view, "move_order", _NO_ORDER)
        side = request.get("side", {}).get("pokemon", [])[:4]
        active = request.get("active") or []
        team = view.team
        formes = view.formes
        mega_used = view.used_mega_evolve
        for r, req_mon in enumerate(side):
            is_active = r < 2 and req_mon.get("active", False)
            req_active = active[r] if is_active and r < len(active) else None
            ident = req_mon["ident"]
            self._own_row(ids, feats, row0 + r, req_mon, req_active, team.get(ident),
                          r if is_active else 2, mega_used, order.get(ident))
            if is_active:
                # Request details miss temporary formes (Aegislash-Blade, Mimikyu-Busted...).
                forme = formes.get(ident)
                if forme:
                    row = ids[row0 + r]  # shared with the per-set cache: replace, don't mutate
                    ids[row0 + r] = [self.vocab.species.get(forme, row[0]), *row[1:]]

    def _own_static(self, req_mon: Dict[str, Any]) -> Tuple[List[int], List[float]]:
        item = req_mon.get("item", "")
        ability = req_mon.get("ability") or req_mon.get("baseAbility", "")
        moves = req_mon.get("moves", [])
        key = (req_mon["details"], item, ability, *moves)
        cached = self._own_static_cache.get(key)
        if cached is not None:
            return cached
        vocab = self.vocab
        id_row = [self._species(req_mon["details"].split(",", 1)[0]), vocab.item_id(item),
                  vocab.abilities.get(ability, UNKNOWN), 0, 0, 0, 0]
        row = [0.0] * MON_FEATURES
        for k, move in enumerate(moves[:4]):
            id_row[3 + k] = vocab.move_id(move)
            row[F_MOVE_KNOWN + k] = row[F_MOVE_PROB + k] = 1.0
        row[F_REVEALED] = row[F_EXACT] = row[F_ITEM_KNOWN] = row[F_ABILITY_KNOWN] = 1.0
        row[F_ITEM_PROB] = row[F_ABILITY_PROB] = 1.0
        stats = req_mon.get("stats", {})
        for k, stat in enumerate(STATS[1:], start=1):
            row[F_STATS + k] = stats.get(stat, 0) / 250
        cached = self._own_static_cache[key] = (id_row, row)
        return cached

    def _own_row(self, ids: List[List[int]], feats: List[List[float]], r: int, req_mon: Dict[str, Any],
                 req_active: Optional[Dict[str, Any]], mon: Optional[Pokemon], slot: int,
                 mega_used: bool, last: Optional[Tuple[int, str]] = None) -> None:
        """slot: 0 / 1 for active slot a / b, 2 for the bench."""
        id_row, static = self._own_static(req_mon)
        row = static.copy()
        cond = req_mon.get("condition", "")
        if cond.endswith(" fnt") or cond == "0":
            row[F_FAINTED] = 1.0
        else:
            hp, _, status = cond.partition(" ")
            cur, _, mx = hp.partition("/")
            if mx:
                row[F_HP] = int(cur) / int(mx)
                row[F_STATS] = int(mx) / 250
            if status:
                col = _STATUS_COL.get(status)
                if col is not None:
                    row[F_STATUS + col] = 1.0
            row[F_SLOT + slot] = 1.0
        if req_mon.get("item", "") in self._mega_stone_items and not mega_used:
            row[F_CAN_MEGA] = 1.0
        if req_active is not None:
            for k, move in enumerate(req_active.get("moves", ())[:4]):
                maxpp = move.get("maxpp")
                if maxpp:
                    row[F_MOVE_PP + k] = move.get("pp", 0) / maxpp
                if move.get("disabled"):
                    row[F_MOVE_DISABLED + k] = 1.0
        elif mon is not None:
            for k, move in enumerate(list(mon.moves.values())[:4]):
                row[F_MOVE_PP + k] = self._move_pp(move)
        if mon is not None:
            self._dynamic(row, mon)
        if last is not None:
            _last_move(row, last, req_mon.get("moves", ()))
        ids[r] = id_row
        feats[r] = row

    def _opponent_rows(self, ids: List[List[int]], feats: List[List[float]], row0: int, view: TrackedBattle) -> None:
        preview = view.teampreview_opponent_team[:6]
        seen = view._opponent_team  # not .opponent_team: that falls back to the preview team
        active = view.opponent_active_pokemon
        mega_used = view.opponent_used_mega_evolve
        role = view.opponent_role or ""
        slots = line_up(view)  # each seen Pokémon's team-preview row (by base species)
        contexts = opponent_contexts(self.belief, view)
        shown = {}
        for ident, row in slots.items():
            mon = seen.get(ident)
            if mon is not None:
                shown[row] = (ident, mon)
        order = getattr(view, "move_order", _NO_ORDER)
        for i in range(6):
            entry = shown.get(i)
            if entry is not None:
                ident, mon = entry
                pos = 0 if active[0] is mon else 1 if active[1] is mon else 2
                forme = view.formes.get(ident) if role else None
                self._opponent_row(ids, feats, row0 + i, mon, forme, pos, mega_used, order.get(ident),
                                   view=view, ident=ident, context=contexts[i])
            elif i < len(preview):
                ids[row0 + i], feats[row0 + i] = self._unseen_row(preview[i].species, contexts[i])

    def _unseen_row(self, species: str, context: Tuple = ()) -> Tuple[List[int], List[float]]:
        """A team-preview-only opponent: species, plus the belief's likely set if any."""
        key = (species, context)
        cached = self._unseen_cache.get(key)
        if cached is not None:
            return cached
        if len(self._unseen_cache) > 50_000:
            self._unseen_cache.clear()
        id_row = [self.vocab.species.get(species, UNKNOWN), 0, 0, 0, 0, 0, 0]
        row = _UNSEEN
        fill = self._belief_fill(species, (), context=context)
        if fill is not None:
            row = list(_UNSEEN)
            self._apply_belief(id_row, row, fill, 0, item_known=False, ability_known=False)
        cached = self._unseen_cache[key] = (id_row, row)
        return cached

    def _belief_fill(self, species: str, revealed: Tuple[str, ...], post: Any = None,
                     context: Tuple = ()) -> Optional[tuple]:
        """(moves [(id, p)] best first, (item id, p), (ability id, p), stats or None), cached.
        `post`: the posterior when the caller already has it (seen opponents)."""
        if self.belief is None:
            return None
        given = post
        key = (species, revealed, id(post) if post is not None else None, context)
        hit = self._belief_cache.get(key)
        if hit is not None and hit[0] is given:  # identity check: ids can be reused
            return hit[1]
        if len(self._belief_cache) > 100_000:
            self._belief_cache.clear()
        if post is None:
            if coherent(self.belief):
                post = self.belief.posterior(species, revealed, context=context or None)
            else:
                post = self.belief.posterior(species, revealed)
        fill = None
        if post is not None:
            vocab = self.vocab
            moves = sorted(((vocab.move_id(m), p) for m, p in post.moves.items() if m not in revealed and p > 0),
                           key=lambda mp: -mp[1])
            moves = [(m, p) for m, p in moves if m != UNKNOWN][:4]
            items = [(vocab.item_id(i), p) for i, p in post.items.items()]
            items = [ip for ip in items if ip[0] > 1]
            abilities = [(vocab.abilities.get(a, UNKNOWN), p) for a, p in post.abilities.items()]
            abilities = [ap for ap in abilities if ap[0] != UNKNOWN]
            stats = post.stats
            if stats is None:
                from champions_rl.baselines.damage import species_entry  # baselines import env: keep lazy

                stats = self.belief.expected_stats(species, species_entry(species).get("baseStats") or {})
            fill = (moves, max(items, key=lambda ip: ip[1], default=None),
                    max(abilities, key=lambda ap: ap[1], default=None),
                    [stats[s] / 250 for s in STATS] if stats else None)
        self._belief_cache[key] = (given, fill)
        return fill

    @staticmethod
    def _apply_belief(id_row: List[int], row: List[float], fill: tuple, n_known: int, item_known: bool,
                      ability_known: bool) -> None:
        moves, item, ability, stats = fill
        for k, (move, p) in zip(range(n_known, 4), moves):
            id_row[3 + k] = move
            row[F_MOVE_PROB + k] = p
            row[F_MOVE_PP + k] = 1.0  # full PP as far as we know
        if not item_known and item is not None:
            id_row[1] = item[0]
            row[F_ITEM_PROB] = item[1]
        if not ability_known and ability is not None:
            id_row[2] = ability[0]
            row[F_ABILITY_PROB] = ability[1]
        if stats is not None:
            row[F_STATS:F_STATS + len(STATS)] = stats

    def _opponent_row(self, ids: List[List[int]], feats: List[List[float]], r: int, mon: Pokemon,
                      forme: Optional[str], pos: int, mega_used: bool,
                      last: Optional[Tuple[int, str]] = None, view: Optional[TrackedBattle] = None,
                      ident: str = "", context: Tuple = ()) -> None:
        vocab = self.vocab
        row = [0.0] * MON_FEATURES
        species = forme or mon.species
        id_row = [vocab.species.get(species, UNKNOWN), vocab.item_id(mon.item), 0, 0, 0, 0, 0]
        item_known = id_row[1] != UNKNOWN
        if item_known:
            row[F_ITEM_KNOWN] = row[F_ITEM_PROB] = 1.0
        ability = mon.ability
        if ability:
            id_row[2] = vocab.abilities.get(ability, UNKNOWN)
            row[F_ABILITY_KNOWN] = row[F_ABILITY_PROB] = 1.0
        revealed = list(mon.moves.values())[:4]
        for k, move in enumerate(revealed):
            id_row[3 + k] = vocab.move_id(move.id)
            row[F_MOVE_KNOWN + k] = row[F_MOVE_PROB + k] = 1.0
            row[F_MOVE_PP + k] = self._move_pp(move)
        if self.belief is not None:
            rev_ids = tuple(m.id for m in revealed)
            post = None
            if coherent(self.belief) and view is not None:
                post = foe_posterior(self.belief, view, ident, mon, forme, context)
            fill = self._belief_fill(species, rev_ids, post)
            if fill is not None:
                self._apply_belief(id_row, row, fill, len(revealed), item_known, bool(ability))
        if last is not None:
            _last_move(row, last, [m.id for m in revealed])
        if mon.fainted:
            row[F_FAINTED] = 1.0
        else:
            row[F_HP] = mon.current_hp_fraction
            status = mon.status
            if status is not None:
                col = _STATUS_COL.get(status.name.lower())
                if col is not None:
                    row[F_STATUS + col] = 1.0
            row[F_SLOT + pos] = 1.0
        row[F_REVEALED] = 1.0
        if mon.item in self._mega_stone_items and not mega_used:
            row[F_CAN_MEGA] = 1.0
        self._dynamic(row, mon)
        ids[r] = id_row
        feats[r] = row

    @staticmethod
    def _dynamic(row: List[float], mon: Pokemon) -> None:
        """Battle state poke-env tracks from the protocol (same for both sides)."""
        boosts = mon._boosts
        for k, stat in enumerate(_BOOSTS):
            b = boosts.get(stat, 0)
            if b:
                row[F_BOOSTS + k] = b / 6
        counter = mon._status_counter
        if counter:
            row[F_STATUS_TURNS] = min(counter, 4) / 4
        if mon._protect_counter:
            row[F_PROTECT_COUNT] = min(mon._protect_counter, 3) / 3
        if mon._active_turns == 1:
            row[F_FIRST_TURN] = 1.0
        if mon._preparing_move is not None:
            row[F_PREPARING] = 1.0
        if mon._must_recharge:
            row[F_EFFECTS + _MUST_RECHARGE_COL] = 1.0
        effects = mon._effects
        if effects:
            retyped = False
            for effect in effects:
                col = _EFFECT_COLUMN.get(effect)
                if col is not None:
                    row[F_EFFECTS + col] = 1.0
                    retyped = retyped or effect in _RETYPE
                elif effect in _PERISH:
                    row[F_PERISH] = (_PERISH[effect] + 1) / 4
            if retyped:  # Soak, Burn Up, Forest's Curse...: the species' types no longer hold
                for t in mon.types:
                    col = TYPE_INDEX.get(t.name.lower())
                    if col is not None:
                        row[F_TYPES + col] = 1.0

    # --- field ------------------------------------------------------------------------

    def _field(self, view: TrackedBattle, request: Dict[str, Any], kind: Kind) -> List[float]:
        g = [0.0] * FIELD_FEATURES
        turn = view.turn
        for weather in view.weather:
            col = _WEATHER_COL.get(weather)
            if col is not None:
                g[G_WEATHER + col] = 1
                g[G_WEATHER_TURNS] = min(turn - view.weather_start, 8) / 8
        for fld, start in view.fields.items():
            col = _TERRAIN_COL.get(fld)
            if col is not None:
                g[G_TERRAIN + col] = 1
                g[G_TERRAIN_TURNS] = min(turn - start, 8) / 8
                continue
            col = _ROOM_COL.get(fld)
            if col is not None:
                g[G_ROOMS + col] = 1
                g[G_ROOM_TURNS + col] = min(turn - start, 5) / 5
        self._side(g, G_SIDE_OURS, view.side_conditions, turn)
        self._side(g, G_SIDE_THEIRS, view.opponent_side_conditions, turn)
        g[G_TURN] = turn / 10
        g[G_TURN + 1] = min(turn, 20) / 20
        g[G_MEGA_USED] = float(view.used_mega_evolve)
        g[G_MEGA_USED + 1] = float(view.opponent_used_mega_evolve)
        side = request.get("side", {}).get("pokemon", [])
        g[G_LEFT] = sum(1 for m in side[:4] if not m.get("condition", "").endswith(" fnt")) / 4
        g[G_LEFT + 1] = (4 - sum(1 for m in view._opponent_team.values() if m.fainted)) / 4
        if kind == Kind.MOVE:
            g[G_KIND] = 1
        elif kind == Kind.SWITCH:
            g[G_KIND + 1] = 1
            for i, flag in enumerate((request.get("forceSwitch") or [])[:2]):
                g[G_FORCED + i] = float(bool(flag))
        return g

    @staticmethod
    def _side(g: List[float], base: int, conditions: Dict[SideCondition, int], turn: int) -> None:
        n_timed = len(_TIMED_SIDE)
        for cond, value in conditions.items():
            col = _TIMED_SIDE.get(cond)
            if col is not None:
                g[base + col] = 1
                g[base + n_timed + col] = min(turn - value, 8) / 8
                continue
            col = _FLAG_SIDE.get(cond)
            if col is not None:
                g[base + 2 * n_timed + col] = 1
                continue
            layered = _LAYERED_SIDE.get(cond)
            if layered is not None:
                g[base + 2 * n_timed + len(_FLAG_SIDE) + layered[0]] = value / layered[1]


_NO_ORDER: Dict[str, Tuple[int, str]] = {}


def _last_move(row: List[float], last: Tuple[int, str], move_ids: Sequence[str]) -> None:
    order, move = last
    row[F_LAST_MOVED] = 1.0
    row[F_LAST_ORDER] = min(order, 3) / 3
    for k, m in enumerate(move_ids[:4]):
        if m == move:
            row[F_LAST_MOVE + k] = 1.0
            break


_ZERO_IDS = [0] * ID_COLS
_ZERO_FEATS = [0.0] * MON_FEATURES
_UNSEEN = [0.0] * MON_FEATURES  # an opponent not seen yet: full HP as far as we know
_UNSEEN[F_HP] = 1.0


def _blank(rows: int) -> Tuple[List[List[int]], List[List[float]]]:
    """Row buffers. Rows are only ever replaced whole, so they can share one zero list."""
    return [_ZERO_IDS] * rows, [_ZERO_FEATS] * rows


def stack(observations: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """List of per-decision dicts -> dict of batched arrays."""
    if not observations:
        return {}
    return {k: np.stack([o[k] for o in observations]) for k in observations[0]}
