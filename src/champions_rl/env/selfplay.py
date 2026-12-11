"""Two-agent self-play environment on top of the direct simulator bridge.

The env runs many battles at once across several Node workers and hands out
*decisions*: one per (battle, side) that currently owes the simulator a choice. Both
sides of a battle are agents; a trainer, an evaluator or a baseline answers them.

The API is asynchronous, in the style of EnvPool, so Python never sits idle while Node
simulates:

    env = SelfPlayEnv(workers, team_pairs)
    batch = env.recv()                 # decisions from one worker ("lane")
    env.send(batch, actions)           # one action per decision, same order
    batch = env.recv()                 # meanwhile, the next lane's reply is ready

`recv` returns a `Batch` holding the decisions of one lane plus the battles that ended
since that lane was last received. While Python encodes and runs the policy on one
lane's batch, the other lanes simulate. With one worker this is plain step/reset.

Actions: a (slot 1, slot 2) pair of ints in [0, 27) for move and forced-switch
decisions (see actions.py), an int in [0, 90) for team preview. By default team preview
is picked uniformly at random inside the env and never shown (the battle model trains
on random selections); pass `teampreview="agent"` to receive TEAMPREVIEW decisions.

`teams` may also return a `Matchup` instead of a (p1, p2) pair: it can fix the battle
seed and each side's team-preview pick, and it comes back on the battle's `Finished`
(and in `env.matchups` while the battle runs). Paired games use this (rl/trainer.py).

Rewards are left to the trainer: each `Finished` says who won. A side's trajectory is
its decisions for one battle id, in order, and ends when that battle finishes.

Requests the agent can't answer inside our action space (nothing legal, which should
not happen) are answered with "default" and counted in `stats["auto"]`. Rejected
choices are counted in `stats["invalid"]` and answered with "default"; tests require 0.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from champions_rl.config import FORMAT_ID
from champions_rl.dex import install_champions_dex
from champions_rl.env.actions import (
    N_TEAMPREVIEW,
    ActionMask,
    Kind,
    build_mask,
    teampreview_choice,
    to_choice,
)
from champions_rl.sim.bridge import SIDES, TrackedBattle, feed_protocol, random_seed
from champions_rl.sim.worker import SimWorker

_logger = logging.getLogger("champions_rl.env")

Action = Union[int, Tuple[int, int]]


@dataclass
class Decision:
    battle_id: str
    side: str  # "p1" or "p2"
    kind: Kind
    view: TrackedBattle  # the deciding player's view (all the actor may use)
    other_view: TrackedBattle  # the opponent's own view: for the critic's full state only
    mask: Optional[ActionMask]  # None for team preview (all 90 picks are legal)
    turn: int
    # The worker hosting this battle. It is idle until the decision's batch is answered, so
    # a policy may send it extra commands meanwhile (search.py's lookahead does).
    worker: Optional[SimWorker] = field(default=None, repr=False, compare=False)

    @property
    def request(self) -> Dict[str, Any]:
        return self.view.last_request


@dataclass
class Matchup:
    """What `teams` may return for a new battle instead of a (p1, p2) pair."""

    p1: str  # packed teams
    p2: str
    seed: Optional[str] = None  # simulator seed (None: the env draws one)
    picks: Optional[Dict[str, int]] = None  # side -> 90-way team-preview index, used in "random" mode
    pair: Optional[int] = None  # caller's bookkeeping: which pair of games ...
    game: int = 0  # ... and which game of it


@dataclass
class Finished:
    battle_id: str
    winner: Optional[str]  # "p1", "p2", or None for a tie
    turns: int
    views: Dict[str, TrackedBattle]
    matchup: Optional[Matchup] = None

    def reward(self, side: str) -> float:
        """+1 win, -1 loss, 0 tie."""
        return 0.0 if self.winner is None else (1.0 if self.winner == side else -1.0)


@dataclass
class Batch:
    lane: int
    decisions: List[Decision]
    finished: List[Finished]

    def __len__(self) -> int:
        return len(self.decisions)


class _Battle:
    def __init__(self, battle_id: str, seed: str, format_id: str):
        self.id = battle_id
        self.seed = seed
        self.names = {side: f"bridge-{side}" for side in SIDES}
        self.views = {
            side: TrackedBattle(battle_tag=f"battle-{format_id}-{battle_id}",
                                username=self.names[side], logger=_logger, gen=9)
            for side in SIDES
        }
        self.invalid = {side: 0 for side in SIDES}


class _Lane:
    def __init__(self, worker: SimWorker):
        self.worker = worker
        self.live: Dict[str, _Battle] = {}
        self.outbox: List[Dict[str, Any]] = []
        self.in_flight = False
        self.finished: List[Finished] = []
        self.pending: Optional[List[Decision]] = None  # handed out by recv, awaiting send


class SelfPlayEnv:
    def __init__(
        self,
        workers: Union[SimWorker, Sequence[SimWorker]],
        teams: Callable[[], Tuple[str, str]],
        battles_per_worker: int = 16,
        max_battles: Optional[int] = None,
        teampreview: Union[str, Callable[[TrackedBattle], int]] = "random",
        seed: int = 0,
        format_id: str = FORMAT_ID,
        id_prefix: str = "b",
        seeds: Optional[Iterable[str]] = None,
        export_logs: int = 0,
        id_offset: int = 0,
    ):
        """
        teams: returns (p1 packed team, p2 packed team) for each new battle.
        max_battles: stop starting new battles after this many (None: run forever).
        teampreview: "random" (uniform over the 90 picks, inside the env), "agent"
            (returned as TEAMPREVIEW decisions), or a function view -> 90-way index.
        seeds: simulator seeds for the battles in start order (default: drawn from `seed`).
            With `teams` and a `teampreview` function that are fixed too, this replays
            the same battles, which is what the evaluation suite relies on.
        export_logs: keep the omniscient protocol log of the first this-many battles (by
            start order) in `self.logs` (battle id -> lines), e.g. to write replays.
        id_offset: number battles from here (`{id_prefix}{id_offset + n}`), so a slice of an
            evaluation suite keeps the battle ids, and with them the seeds keyed on them,
            of the full suite.
        """
        install_champions_dex()
        self.lanes = [_Lane(w) for w in ([workers] if isinstance(workers, SimWorker) else workers)]
        self.teams = teams
        self.battles_per_worker = battles_per_worker
        self.max_battles = max_battles
        self.teampreview = teampreview
        self.format_id = format_id
        self.id_prefix = id_prefix
        self.id_offset = id_offset
        self.rng = random.Random(seed)
        self._seeds: Optional[Iterator[str]] = iter(seeds) if seeds is not None else None
        self.started = 0
        self.export_logs = export_logs
        self.logs: Dict[str, List[str]] = {}
        self.matchups: Dict[str, Matchup] = {}  # live battle id -> its Matchup (when `teams` gave one)
        self.stats = {"decisions": 0, "auto": 0, "invalid": 0, "unavailable": 0, "parse_failures": 0,
                      "finished": 0}
        self._next_lane = 0
        for lane in self.lanes:
            self._top_up(lane)
            self._flush(lane)

    # --- public API -------------------------------------------------------------------

    @property
    def done(self) -> bool:
        """True once max_battles have all finished and been handed out."""
        return all(not lane.in_flight and not lane.live and not lane.finished and lane.pending is None
                   for lane in self.lanes)

    def recv(self) -> Batch:
        """Decisions from the next lane that has any (blocks on that worker).

        Lanes whose last batch hasn't been answered yet are skipped. Returns an empty
        batch (lane -1) when no lane has anything left.
        """
        for _ in range(len(self.lanes)):
            index = self._next_lane
            self._next_lane = (self._next_lane + 1) % len(self.lanes)
            lane = self.lanes[index]
            if lane.pending is not None:
                continue
            decisions: List[Decision] = []
            while lane.in_flight:
                decisions = self._receive(lane)
                if decisions:
                    break  # choices the env made itself go out with the agent's answers
                self._flush(lane)
            if not decisions and not lane.in_flight and lane.live:
                raise RuntimeError(f"battles waiting with no pending choice: {sorted(lane.live)}")
            if decisions or lane.finished:
                finished, lane.finished = lane.finished, []
                lane.pending = decisions or None
                return Batch(index, decisions, finished)
        return Batch(-1, [], [])

    def send(self, batch: Batch, actions: Sequence[Action]) -> None:
        """Answer every decision of `batch`, in order, and let that lane simulate."""
        if not batch.decisions:
            return
        lane = self.lanes[batch.lane]
        if lane.pending is not batch.decisions:
            raise RuntimeError("send() must answer the most recent recv() of that lane")
        if len(actions) != len(batch.decisions):
            raise ValueError(f"{len(actions)} actions for {len(batch.decisions)} decisions")
        for decision, action in zip(batch.decisions, actions):
            lane.outbox.append(self._command(decision.battle_id, decision.side,
                                             self.choice_for(decision, action)))
        lane.pending = None
        self._flush(lane)

    @staticmethod
    def choice_for(decision: Decision, action: Action) -> str:
        if decision.kind == Kind.TEAMPREVIEW:
            return teampreview_choice(int(action))  # type: ignore[arg-type]
        a1, a2 = action  # type: ignore[misc]
        assert decision.mask is not None
        return to_choice(decision.mask, a1, a2)

    def close(self) -> None:
        for lane in self.lanes:
            lane.worker.close()

    # --- internals --------------------------------------------------------------------

    def _command(self, battle_id: str, side: str, choice: str) -> Dict[str, Any]:
        return {"op": "choose", "id": battle_id, "side": side, "choice": choice}

    def _flush(self, lane: _Lane) -> None:
        if lane.outbox and not lane.in_flight:
            lane.worker.send(lane.outbox)
            lane.outbox = []
            lane.in_flight = True

    def _top_up(self, lane: _Lane) -> None:
        while len(lane.live) < self.battles_per_worker and (
                self.max_battles is None or self.started < self.max_battles):
            battle_seed = next(self._seeds) if self._seeds is not None else random_seed(self.rng)
            got = self.teams()
            if isinstance(got, Matchup):
                p1, p2 = got.p1, got.p2
                battle_seed = got.seed or battle_seed
            else:
                p1, p2 = got
            battle = _Battle(f"{self.id_prefix}{self.id_offset + self.started}", battle_seed, self.format_id)
            self.started += 1
            lane.live[battle.id] = battle
            if isinstance(got, Matchup):
                self.matchups[battle.id] = got
            lane.outbox.append({
                "op": "start", "id": battle.id, "format": self.format_id, "seed": battle.seed,
                "p1": {"name": battle.names["p1"], "team": p1},
                "p2": {"name": battle.names["p2"], "team": p2},
            })

    def _receive(self, lane: _Lane) -> List[Decision]:
        """Process one worker reply. Choices the env makes itself go straight to the outbox."""
        lane.in_flight = False
        decisions: List[Decision] = []
        for resp in lane.worker.receive():
            if "log" in resp and "inputlog" in resp:
                self.logs[resp["id"]] = resp["log"]
                continue
            battle = lane.live.get(resp.get("id", ""))
            if battle is None or "p1" not in resp:
                continue  # close acknowledgements
            for side in SIDES:
                text = resp.get(side)
                if not text:
                    continue
                decision = self._feed(battle, side, text, ended=resp.get("ended", False))
                if decision is None:
                    continue
                if isinstance(decision, str):
                    lane.outbox.append(self._command(battle.id, side, decision))
                else:
                    decision.worker = lane.worker
                    decisions.append(decision)
            if resp.get("ended"):
                name = resp.get("winner") or ""
                winner = next((s for s in SIDES if battle.names[s] == name), None)
                lane.finished.append(Finished(battle.id, winner, battle.views["p1"].turn, battle.views,
                                              self.matchups.pop(battle.id, None)))
                self.stats["finished"] += 1
                del lane.live[battle.id]
                index = int(battle.id[len(self.id_prefix):]) - self.id_offset
                op = "export" if index < self.export_logs else "close"
                lane.outbox.append({"op": op, "id": battle.id})
                self._top_up(lane)
        self.stats["decisions"] += len(decisions)
        return decisions

    def _feed(self, battle: _Battle, side: str, text: str, ended: bool) -> Union[None, str, Decision]:
        view = battle.views[side]
        fed = feed_protocol(view, text)
        self.stats["parse_failures"] += fed.parse_failures
        retry = False
        for err in fed.errors:
            if err.startswith("[Unavailable choice]"):
                # Hidden information (the opponent's Imprison, a disable we couldn't see):
                # Showdown rejects the choice and sends an updated request. Not a mask bug.
                self.stats["unavailable"] += 1
                retry = retry or not fed.request
            elif err.startswith("[Invalid choice]"):
                battle.invalid[side] += 1
                self.stats["invalid"] += 1
                _logger.warning("%s %s: %s", battle.id, side, err)
                retry = retry or not fed.request
        if ended or not (fed.request or retry) or (fed.request and view._wait):
            return None
        if retry:
            return "default"
        request = view.last_request
        other = battle.views["p2" if side == "p1" else "p1"]
        if request.get("teamPreview"):
            if self.teampreview == "agent":
                return Decision(battle.id, side, Kind.TEAMPREVIEW, view, other, None, view.turn)
            if self.teampreview == "random":
                m = self.matchups.get(battle.id)
                index = m.picks[side] if m is not None and m.picks else self.rng.randrange(N_TEAMPREVIEW)
            else:
                index = self.teampreview(view)  # type: ignore[operator]
            return teampreview_choice(index)
        opp_alive = [m is not None for m in view.opponent_active_pokemon] if view.opponent_role else [True, True]
        mask = build_mask(request, opp_alive)
        if mask.auto:
            self.stats["auto"] += 1
            _logger.warning("%s %s: no legal action in our action space; sending default: %s",
                            battle.id, side, request)
            return "default"
        kind = Kind.SWITCH if request.get("forceSwitch") else Kind.MOVE
        return Decision(battle.id, side, kind, view, other, mask, view.turn)


def run_policies(
    env: SelfPlayEnv,
    policies: Dict[str, Callable[[List[Decision]], List[Action]]],
    on_batch: Optional[Callable[[Batch, List[Action]], None]] = None,
) -> List[Finished]:
    """Drive the env to completion (needs max_battles). `policies[side]` answers a list of
    that side's decisions with a list of actions. Returns every finished battle."""
    if env.max_battles is None:
        raise ValueError("run_policies needs an env with max_battles set")
    finished: List[Finished] = []
    while not env.done:
        batch = env.recv()
        finished.extend(batch.finished)
        if not batch.decisions:
            continue
        actions: List[Action] = [None] * len(batch.decisions)  # type: ignore[list-item]
        for side, policy in policies.items():
            idx = [i for i, d in enumerate(batch.decisions) if d.side == side]
            if idx:
                for i, a in zip(idx, policy([batch.decisions[i] for i in idx])):
                    actions[i] = a
        if on_batch is not None:
            on_batch(batch, actions)
        env.send(batch, actions)
    return finished
