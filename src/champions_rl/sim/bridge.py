"""Run Champions battles through the direct simulator worker, tracked by poke-env.

Each side of a battle gets its own poke-env `DoubleBattle`, fed exactly the protocol
lines that player would receive in a Showdown battle room. That reuses poke-env's state
tracking (and everything built on it, such as `valid_orders`) without a server or
websockets. `feed_protocol` mirrors `Player._handle_battle_message`.

A policy is any callable `DoubleBattle -> str` that returns a choice: either the bare
simulator form ("team 1234", "move 1 2, switch 3", "default") or poke-env's message form
("/team 1234", "/choose move 1 2, switch 3").
"""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import orjson
from poke_env.battle import DoubleBattle

from champions_rl.config import FORMAT_ID
from champions_rl.dex import install_champions_dex
from champions_rl.sim import speed
from champions_rl.sim.worker import SimWorker

Policy = Callable[[DoubleBattle], str]


class TrackedBattle(DoubleBattle):
    """A poke-env `DoubleBattle` plus the state poke-env loses, kept up by `feed_protocol`.

    - `formes`: current species id of every Pokémon seen, keyed like poke-env's team
      dicts ("p2: Garchomp"). poke-env keeps an opponent's `species` at the base forme
      after Mega Evolution and forme changes; this follows `switch`/`detailschange`/
      `-formechange` instead.
    - `weather_start`: turn the current weather began. poke-env restarts its weather
      clock on every `[upkeep]` line, so its own start turn is always the current turn.
    - `preview_rows`: the observation encoder's cache of which team-preview row each
      seen opponent Pokémon belongs to.
    - `move_order`: who used a move in the most recent turn that had moves, keyed like
      `formes`, as (order, move id); order 0 moved first. Moves called by another move
      or an ability (Copycat, Dancer...) are not counted; Round's pulled-forward move is.
    - `speed_bounds`, `original_items`: evidence about opponent sets for the belief
      (speed order and first-seen items, see sim/speed.py).
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.formes: Dict[str, str] = {}
        self.weather_start: int = 0
        self.preview_rows: Dict[str, int] = {}
        self.move_order: Dict[str, Tuple[int, str]] = {}
        self._order_turn = -1
        speed.init_tracking(self)

SIDES = ("p1", "p2")
# Same set poke-env's Player skips, plus the open-team-sheet button the sim emits.
_IGNORED = {"expire", "uhtml", "uhtmlchange", "tempnotify", "tempnotifyoff"}
_ROUND_TAGS = {"[from] move: Round", "[from]move: Round"}

_logger = logging.getLogger("champions_rl.sim")


@dataclass
class FeedResult:
    request: bool = False  # a new |request| arrived
    errors: List[str] = field(default_factory=list)  # |error| payloads
    parse_failures: int = 0  # lines poke-env's parser raised on (logged and skipped)


def feed_protocol(battle: DoubleBattle, text: str) -> FeedResult:
    """Apply one chunk of a player's protocol stream to its poke-env battle."""
    result = FeedResult()
    for line in text.split("\n"):
        if not line:
            continue
        msg = line.split("|")
        if len(msg) == 1:
            continue  # plain room text
        tag = msg[1]
        if tag in _IGNORED:
            continue
        if tag == "request":
            payload = "|".join(msg[2:])
            if payload:
                battle.parse_request(orjson.loads(payload))
                result.request = True
        elif tag == "win":
            battle.won_by(msg[2])
        elif tag == "tie":
            battle.tied()
        elif tag == "error":
            result.errors.append("|".join(msg[2:]))
        elif tag == "bigerror":
            _logger.warning("bigerror in %s: %s", battle.battle_tag, line)
        elif tag == "-mega":
            _handle_mega(battle, msg)
        elif tag == "-copyboost" and len(msg) > 3:
            # "|-copyboost|SOURCE|TARGET": SOURCE copies TARGET's stat stages (Psych Up).
            # poke-env applies it the other way round.
            if isinstance(battle, TrackedBattle):
                _track(battle, tag, msg)
            try:
                battle.get_pokemon(msg[2]).copy_boosts(battle.get_pokemon(msg[3]))
            except Exception:
                result.parse_failures += 1
                _logger.warning("could not apply %r in %s", line, battle.battle_tag)
        else:
            if isinstance(battle, TrackedBattle):
                _track(battle, tag, msg)
            if tag == "move" and msg[-1] in _ROUND_TAGS:
                # Round pulls the partner's own Round forward in the turn order and tags
                # it "[from] move: Round". poke-env reads that as a called move (like
                # Copycat) and crashes if Round isn't already a known move. It is the
                # Pokémon's own move, so parse it as a normal one.
                msg = msg[:-1]
            try:
                battle.parse_message(msg)
            except Exception:  # poke-env parser gaps must not kill a training run
                result.parse_failures += 1
                _logger.warning("poke-env failed to parse %r in %s", line, battle.battle_tag,
                                exc_info=_logger.isEnabledFor(logging.DEBUG))
    return result


_FORME_TAGS = {"switch", "drag", "replace", "detailschange"}


def _track(battle: TrackedBattle, tag: str, msg: List[str]) -> None:
    speed.track(battle, tag, msg)
    if tag in _FORME_TAGS and len(msg) > 3:
        battle.formes[msg[2][:2] + msg[2][3:]] = to_id(msg[3].split(",", 1)[0])
    elif tag == "-formechange" and len(msg) > 3:
        battle.formes[msg[2][:2] + msg[2][3:]] = to_id(msg[3])
    elif tag == "-weather" and "[upkeep]" not in msg:
        battle.weather_start = battle.turn
    elif tag == "move" and len(msg) > 3:
        if any(p.startswith("[from]") and ":" in p and p not in _ROUND_TAGS for p in msg[4:]):
            return
        if battle._order_turn != battle.turn:
            battle._order_turn = battle.turn
            battle.move_order = {}
        battle.move_order[msg[2][:2] + msg[2][3:]] = (len(battle.move_order), to_id(msg[3]))


def to_id(text: str) -> str:
    """Showdown's toID: lowercase, letters and digits only."""
    return _NON_ID.sub("", text.lower())


_NON_ID = re.compile(r"[^a-z0-9]")


def _handle_mega(battle: DoubleBattle, msg: List[str]) -> None:
    """`|-mega|POKEMON|SPECIES|STONE`, without poke-env's forme guess.

    Showdown sends `|detailschange|` with the exact Mega forme just before `|-mega|`, and
    poke-env applies it. poke-env's own -mega handler then re-derives the forme as
    species + "mega" (+ X/Y from the stone), which overwrites Champions' Mega-Z formes
    (Garchomp-Mega-Z, Lucario-Mega-Z...) with the wrong Mega. Keep only its bookkeeping.
    """
    pokemon = msg[2]
    if battle.player_role is not None and pokemon.startswith(battle.player_role):
        battle._used_mega_evolve = True
    else:
        battle._opponent_used_mega_evolve = True
    battle.get_pokemon(pokemon).temporary_ability = None


def to_sim_choice(message: str) -> str:
    """poke-env order message -> the string Battle.choose() expects."""
    message = message.strip()
    if message.startswith("/choose "):
        return message[len("/choose "):]
    if message.startswith("/team "):
        return "team " + message[len("/team "):]
    return message


def random_seed(rng: random.Random) -> str:
    """A seed in the same form Showdown's server generates (PRNG.generateSeed)."""
    return f"sodium,{rng.getrandbits(128):032x}"


@dataclass
class BattleResult:
    battle_id: str
    seed: str
    winner: Optional[str]  # "p1", "p2", or None for a tie
    turns: int
    invalid_choices: Dict[str, int]
    parse_failures: int
    battles: Optional[Dict[str, TrackedBattle]] = None  # kept when keep_battles=True
    inputlog: Optional[List[str]] = None  # kept when export_logs=True (seed, teams, choices)
    log: Optional[List[str]] = None  # omniscient protocol log, kept when export_logs=True


class BridgeBattle:
    """One battle in a worker: both players' poke-env views plus whose move it is."""

    def __init__(self, battle_id: str, format_id: str, policies: Dict[str, Policy], seed: str):
        self.id = battle_id
        self.seed = seed
        self.format_id = format_id
        self.policies = policies
        self.names = {side: f"bridge-{side}" for side in SIDES}
        self.views: Dict[str, TrackedBattle] = {
            side: TrackedBattle(
                battle_tag=f"battle-{format_id}-{battle_id}",
                username=self.names[side],
                logger=_logger,
                gen=9,
            )
            for side in SIDES
        }
        self.invalid = {side: 0 for side in SIDES}
        self.parse_failures = 0
        self.ended = False
        self.winner: Optional[str] = None

    def start_command(self, teams: Tuple[str, str]) -> Dict[str, Any]:
        return {
            "op": "start",
            "id": self.id,
            "format": self.format_id,
            "seed": self.seed,
            "p1": {"name": self.names["p1"], "team": teams[0]},
            "p2": {"name": self.names["p2"], "team": teams[1]},
        }

    def on_response(self, resp: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Feed a worker response to both views; return the choices now due."""
        commands = []
        for side in SIDES:
            text = resp.get(side)
            if not text:
                continue
            view = self.views[side]
            fed = feed_protocol(view, text)
            self.parse_failures += fed.parse_failures
            retry = False
            for err in fed.errors:
                if err.startswith("[Invalid choice]") or err.startswith("[Unavailable choice]"):
                    self.invalid[side] += 1
                    _logger.warning("%s %s: %s", self.id, side, err)
                    # An [Unavailable choice] comes with a fresh request; otherwise retry.
                    retry = retry or not fed.request
            if fed.request and view._wait:
                continue
            if (fed.request or retry) and not resp.get("ended"):
                if retry and self.invalid[side] > 3:
                    choice = "default"
                else:
                    choice = to_sim_choice(self.policies[side](view))
                commands.append({"op": "choose", "id": self.id, "side": side, "choice": choice})
        if resp.get("ended"):
            self.ended = True
            name = resp.get("winner") or ""
            self.winner = next((s for s in SIDES if self.names[s] == name), None)
        return commands

    def result(self, keep_battles: bool) -> BattleResult:
        return BattleResult(
            battle_id=self.id,
            seed=self.seed,
            winner=self.winner,
            turns=self.views["p1"].turn,
            invalid_choices=dict(self.invalid),
            parse_failures=self.parse_failures,
            battles=dict(self.views) if keep_battles else None,
        )


@dataclass
class RunStats:
    results: List[BattleResult]
    seconds: float

    @property
    def battles_per_second(self) -> float:
        return len(self.results) / self.seconds if self.seconds else 0.0

    @property
    def turns_per_second(self) -> float:
        return sum(r.turns for r in self.results) / self.seconds if self.seconds else 0.0


def run_battles(
    workers: Union[SimWorker, Sequence[SimWorker]],
    policies: Tuple[Policy, Policy],
    teams: Callable[[], Tuple[str, str]],
    n_battles: int,
    concurrency: int = 16,
    seed: int = 0,
    format_id: str = FORMAT_ID,
    keep_battles: bool = False,
    seeds: Optional[Sequence[str]] = None,
    id_prefix: str = "b",
    export_logs: bool = False,
) -> RunStats:
    """Play n_battles between two policies, `concurrency` battles per worker at a time.

    With several workers the calls are pipelined: while Python parses one worker's
    reply, the other workers are simulating. `teams()` returns (p1 packed team, p2 packed
    team) for each new battle. Battle seeds come from `seeds` if given, else from `seed`.
    With `export_logs`, each result also carries the simulator's input log and full log.
    """
    install_champions_dex()
    lanes = [_Lane(w) for w in ([workers] if isinstance(workers, SimWorker) else workers)]
    rng = random.Random(seed)
    policy_map = {"p1": policies[0], "p2": policies[1]}
    seed_iter: Iterator[str] = (
        iter(seeds) if seeds is not None else (random_seed(rng) for _ in iter(int, 1))
    )
    results: List[BattleResult] = []
    awaiting_export: Dict[str, BattleResult] = {}
    started = 0

    def launch(lane: _Lane) -> None:
        nonlocal started
        battle = BridgeBattle(f"{id_prefix}{started}", format_id, policy_map, next(seed_iter))
        started += 1
        lane.live[battle.id] = battle
        lane.outbox.append(battle.start_command(teams()))

    t0 = time.perf_counter()
    for lane in lanes:
        while len(lane.live) < concurrency and started < n_battles:
            launch(lane)
        lane.flush()
    while any(lane.in_flight for lane in lanes):
        for lane in lanes:
            if not lane.in_flight:
                continue
            for resp in lane.receive():
                if "inputlog" in resp:
                    exported = awaiting_export.pop(resp["id"])
                    exported.inputlog, exported.log = resp["inputlog"], resp["log"]
                    continue
                battle = lane.live.get(resp.get("id", ""))
                if battle is None or "p1" not in resp:
                    continue
                lane.outbox.extend(battle.on_response(resp))
                if battle.ended:
                    result = battle.result(keep_battles)
                    results.append(result)
                    del lane.live[battle.id]
                    if export_logs:
                        awaiting_export[battle.id] = result
                        lane.outbox.append({"op": "export", "id": battle.id})
                    else:
                        lane.outbox.append({"op": "close", "id": battle.id})
                    if started < n_battles:
                        launch(lane)
            lane.flush()
            if not lane.in_flight and lane.live:
                stuck = ", ".join(sorted(lane.live))
                raise RuntimeError(f"battles waiting with no pending choice: {stuck}")
    return RunStats(results=results, seconds=time.perf_counter() - t0)


class _Lane:
    """One worker, its live battles, and the commands queued for its next round trip."""

    def __init__(self, worker: SimWorker):
        self.worker = worker
        self.live: Dict[str, BridgeBattle] = {}
        self.outbox: List[Dict[str, Any]] = []
        self.in_flight = False

    def flush(self) -> None:
        if self.outbox:
            self.worker.send(self.outbox)
            self.outbox = []
            self.in_flight = True

    def receive(self) -> List[Dict[str, Any]]:
        self.in_flight = False
        return self.worker.receive()
