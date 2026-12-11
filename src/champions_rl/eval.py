"""Fixed evaluation suite: the same battles every time, played from both sides.

A suite is a list of matchups. Each matchup fixes both teams, the simulator seed and
both sides' team-preview picks (uniformly random, as in battle-model training). To
compare policy A with policy B, every matchup is played twice on identical terms: once
with A as p1 and once with A as p2. Swapping seats cancels out team strength and seat
bias, and with deterministic policies the whole evaluation reproduces exactly.

Win rates count a tie as half a win. The 95% interval treats the two games of a matchup
as one sample, because their results are correlated. At 500 matchups (1,000 games)
the half-width is about ±2 points near 50%. With deterministic players most
random-team matchups split 1-1, and only about a quarter of them decide anything.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from champions_rl.env.actions import N_TEAMPREVIEW
from champions_rl.env.selfplay import Action, Decision, SelfPlayEnv, run_policies
from champions_rl.sim.bridge import TrackedBattle, random_seed
from champions_rl.sim.worker import SimWorker

Policy = Callable[[List[Decision]], List[Action]]

_ID_PREFIX = "e"


@dataclass(frozen=True)
class Matchup:
    teams: Tuple[str, str]  # packed p1 team, packed p2 team
    seed: str  # simulator seed
    picks: Tuple[int, int]  # 90-way team-preview index for p1, p2


@dataclass
class EvalSuite:
    matchups: List[Matchup]
    name: str = ""
    offset: int = 0  # index of the first matchup in the suite this one was sliced from

    @classmethod
    def build(cls, teams: Sequence[str], n: int = 500, seed: int = 0, name: str = "") -> "EvalSuite":
        """n matchups between distinct teams drawn from `teams`, all from one seed."""
        if len(teams) < 2:
            raise ValueError("an evaluation suite needs at least two teams")
        rng = random.Random(seed)
        matchups = []
        for _ in range(n):
            a, b = rng.sample(range(len(teams)), 2)
            matchups.append(Matchup((teams[a], teams[b]), random_seed(rng),
                                    (rng.randrange(N_TEAMPREVIEW), rng.randrange(N_TEAMPREVIEW))))
        return cls(matchups, name=name or f"n{n}-s{seed}")

    def __len__(self) -> int:
        return len(self.matchups)

    def slice(self, start: int, end: int) -> "EvalSuite":
        """Matchups [start, end) of this suite. They play under their battle ids in the full
        suite, so they replay the same battles as the full suite's run of them."""
        return EvalSuite(self.matchups[start:end], name=f"{self.name}[{start}:{end}]", offset=self.offset + start)

    def fingerprint(self) -> str:
        """Short hash of every team, seed and pick: store it next to results."""
        h = hashlib.sha256()
        for m in self.matchups:
            h.update("\x1f".join((*m.teams, m.seed, str(m.picks[0]), str(m.picks[1]))).encode())
            h.update(b"\x1e")
        return h.hexdigest()[:12]


@dataclass
class MatchResult:
    a: str
    b: str
    games: int
    wins: int  # for A
    losses: int
    ties: int
    mean_turns: float
    pair_scores: List[float] = field(default_factory=list)  # A's mean score per matchup
    seconds: float = 0.0
    stats: Dict[str, int] = field(default_factory=dict)  # env counters summed over both seatings
    tactics: Dict[str, Dict[str, float]] = field(default_factory=dict)  # "a"/"b" -> TacticCounter rates
    replays: List[Tuple[int, str, List[str]]] = field(default_factory=list)  # (matchup, A's side, log)

    @property
    def score(self) -> float:
        """A's win rate, ties counting half."""
        return (self.wins + 0.5 * self.ties) / self.games if self.games else float("nan")

    @property
    def ci95(self) -> float:
        """Half-width of the 95% interval on `score`, over matchups."""
        n = len(self.pair_scores)
        if n < 2:
            return float("nan")
        mean = sum(self.pair_scores) / n
        var = sum((x - mean) ** 2 for x in self.pair_scores) / (n - 1)
        return 1.96 * math.sqrt(var / n)

    def summary(self) -> str:
        return (f"{self.a} vs {self.b}: {100 * self.score:.1f}% +/- {100 * self.ci95:.1f} "
                f"({self.wins}-{self.losses}-{self.ties} in {self.games} games, "
                f"{self.mean_turns:.1f} turns, {self.seconds:.0f}s)")


def _battle_index(view: TrackedBattle) -> int:
    return int(view.battle_tag.rsplit("-", 1)[1][len(_ID_PREFIX):])


def play_suite(suite: EvalSuite, policies: Dict[str, Policy], workers: Sequence[SimWorker],
               battles_per_worker: int = 16, logs: Optional[Dict[int, List[str]]] = None,
               n_logs: int = 0) -> Tuple[List[Optional[str]], List[int], Dict[str, int]]:
    """Play every matchup once with `policies` ("p1"/"p2" -> policy). Returns the winners
    ("p1", "p2", or None for a tie) and turn counts in suite order, and the env counters.
    The protocol logs of the first `n_logs` matchups go into `logs` (matchup -> lines)."""
    matchups = suite.matchups
    team_iter = iter(m.teams for m in matchups)

    def teampreview(view: TrackedBattle) -> int:
        picks = matchups[_battle_index(view) - suite.offset].picks
        return picks[0] if view.player_role == "p1" else picks[1]

    env = SelfPlayEnv(list(workers), lambda: next(team_iter), battles_per_worker=battles_per_worker,
                      max_battles=len(matchups), teampreview=teampreview,
                      seeds=[m.seed for m in matchups], id_prefix=_ID_PREFIX,
                      export_logs=n_logs, id_offset=suite.offset)
    finished = run_policies(env, policies)
    if logs is not None:
        for bid, lines in env.logs.items():
            logs[int(bid[len(_ID_PREFIX):]) - suite.offset] = lines
    winners: List[Optional[str]] = [None] * len(matchups)
    turns = [0] * len(matchups)
    for f in finished:
        i = int(f.battle_id[len(_ID_PREFIX):]) - suite.offset
        winners[i], turns[i] = f.winner, f.turns
    if len(finished) != len(matchups):
        raise RuntimeError(f"{len(finished)} of {len(matchups)} battles finished")
    return winners, turns, dict(env.stats)


def evaluate(
    suite: EvalSuite,
    a: Policy,
    b: Policy,
    workers: Sequence[SimWorker],
    names: Tuple[str, str] = ("A", "B"),
    battles_per_worker: int = 16,
    replays: int = 0,
) -> MatchResult:
    """Play every matchup of `suite` twice, A as p1 then A as p2. Scores are A's.
    The result also carries how often each side used each tactic (`champions_rl.tactics`),
    and the protocol logs of both games of the first `replays` matchups."""
    from champions_rl.tactics import TacticCounter

    t0 = time.perf_counter()
    a, b = TacticCounter(a), TacticCounter(b)
    scores = [0.0] * len(suite)
    wins = losses = ties = 0
    all_turns: List[int] = []
    stats: Dict[str, int] = {}
    kept: List[Tuple[int, str, List[str]]] = []
    for a_side, policies in (("p1", {"p1": a, "p2": b}), ("p2", {"p1": b, "p2": a})):
        logs: Dict[int, List[str]] = {}
        winners, turns, env_stats = play_suite(suite, policies, workers, battles_per_worker, logs, replays)
        kept.extend((i, a_side, logs[i]) for i in sorted(logs))
        all_turns.extend(turns)
        for k, v in env_stats.items():
            stats[k] = stats.get(k, 0) + v
        for i, w in enumerate(winners):
            if w is None:
                ties += 1
                scores[i] += 0.25
            elif w == a_side:
                wins += 1
                scores[i] += 0.5
            else:
                losses += 1
    return MatchResult(
        a=names[0], b=names[1], games=2 * len(suite), wins=wins, losses=losses, ties=ties,
        mean_turns=sum(all_turns) / max(len(all_turns), 1), pair_scores=scores,
        seconds=time.perf_counter() - t0, stats=stats, tactics={"a": a.rates(), "b": b.rates()},
        replays=sorted(kept),
    )


def round_robin(
    suite: EvalSuite,
    policies: Dict[str, Callable[[], Policy]],
    workers: Sequence[SimWorker],
    battles_per_worker: int = 16,
    on_result: Optional[Callable[[MatchResult], None]] = None,
) -> List[MatchResult]:
    """Every pair of policies on the same suite. `policies` maps a name to a factory, so
    each match starts from a freshly seeded policy and results don't depend on order."""
    names = list(policies)
    results = []
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            result = evaluate(suite, policies[x](), policies[y](), workers, (x, y), battles_per_worker)
            results.append(result)
            if on_result is not None:
                on_result(result)
    return results
