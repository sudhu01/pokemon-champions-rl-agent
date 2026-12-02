"""PPO self-play trainer for the battle model.

One Python process drives several Node workers through `SelfPlayEnv`. Each new battle
gets controllers for its two sides when its first decision arrives:

  * mirror (probability 1 - league_prob): the learner plays both sides and both
    trajectories are trained on;
  * league: the learner plays one side (chosen at random) against a frozen past
    checkpoint, and only the learner's side is trained on. Snapshots are added every
    `snapshot_every` updates and the newest `league_size` are kept. Playing old
    versions of itself keeps the policy from cycling between strategies that only beat
    the most recent one.
  * baseline (probabilities in `baseline_probs`): the learner plays one side against a
    fixed baseline player (max-damage, heuristic). Self-play alone can settle into a
    style that only beats itself; the heuristic punishes a learner that never Protects
    or uses Fake Out, so its games keep those tactics worth learning.

Exploration: the entropy coefficient goes linearly from `ppo.ent_coef` to `ent_coef_end`
over `ent_anneal_updates` (constant when that is 0). HP shaping anneals from `shaping`
to `shaping_end` rather than necessarily to 0; it is potential-based, so a constant
floor doesn't change the optimal policy, it only keeps denser credit for the critic.

Team preview is uniformly random inside the env (the battle model trains on random
selections). Teams come from the pool file with source weights; the teams of the
evaluation suite are held out of training.

The update runs whenever finished trajectories hold `rollout_steps` learner steps.
Battles still running carry over into the next rollout (see ppo.py).

Everything needed to continue is checkpointed (network, optimizer, league, counters,
RNG states) to `<run_dir>/checkpoints/latest.pt`, written atomically, so a spot
instance can be killed at any time and resumed with `--resume`. Battles in flight at
the moment of the kill are lost, which costs nothing but a few seconds of play.

Every `eval_every` updates the greedy policy plays the fixed evaluation suite against
each baseline in `eval_opponents`, on separate Node workers. Results go to
`metrics.jsonl` with the suite fingerprint.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from champions_rl.baselines import make_baseline
from champions_rl.config import FORMAT_ID, PROJECT_ROOT, TEAMS_DIR
from champions_rl.env.encoder import ObsEncoder
from champions_rl.env.selfplay import Action, Batch, Decision, SelfPlayEnv
from champions_rl.env.vocab import default_vocab
from champions_rl.eval import EvalSuite, MatchResult, evaluate
from champions_rl.rl.features import ActionFeaturizer
from champions_rl.rl.network import BattleNet, NetConfig
from champions_rl.rl.policy import TorchPolicy
from champions_rl.rl.ppo import PPOConfig, Trajectory, collate, explained_variance, gae, ppo_update, rewards_of, values_of
from champions_rl.sim.worker import SimWorker
from champions_rl.tactics import format_rates
from champions_rl.teams import load_team_records

_logger = logging.getLogger("champions_rl.rl.trainer")

LEARNER = "learner"


@dataclass
class TrainConfig:
    run_dir: str = str(PROJECT_ROOT / "runs" / "ppo" / "default")
    teams: str = str(TEAMS_DIR / f"pool_{FORMAT_ID}.jsonl")
    source_weights: Dict[str, float] = field(default_factory=lambda: {"usage": 0.5, "mutant": 0.35, "random": 0.15})
    workers: int = 3
    battles_per_worker: int = 16
    rollout_steps: int = 8192  # learner decisions per update
    total_updates: int = 100
    shaping: float = 0.5  # HP-difference shaping coefficient at the start
    shaping_anneal_updates: int = 60  # linearly down to shaping_end over this many updates
    shaping_end: float = 0.0
    ent_coef_end: Optional[float] = None  # None: keep ppo.ent_coef constant
    ent_anneal_updates: int = 0
    league_prob: float = 0.2  # share of battles against a past checkpoint
    baseline_probs: Dict[str, float] = field(default_factory=dict)  # e.g. {"heuristic": 0.15}
    league_size: int = 10
    snapshot_every: int = 5
    eval_every: int = 10
    eval_matchups: int = 100  # 2 games each
    eval_seed: int = 0
    eval_source: Optional[List[str]] = field(default_factory=lambda: ["usage"])
    eval_opponents: List[str] = field(default_factory=lambda: ["random", "maxdamage", "heuristic"])
    eval_workers: int = 3
    checkpoint_every: int = 5
    threads: int = 2  # torch threads while collecting (Node workers need the cores)
    update_threads: int = 6  # torch threads during the update (workers are idle then)
    seed: int = 0
    net: Dict[str, int] = field(default_factory=dict)  # NetConfig overrides
    ppo: Dict[str, float] = field(default_factory=dict)  # PPOConfig overrides


class TeamSampler:
    def __init__(self, records: Sequence[Dict[str, Any]], weights: Dict[str, float], exclude: set, seed: int):
        groups: Dict[str, List[str]] = {}
        for r in records:
            if r["packed"] in exclude:
                continue
            groups.setdefault(r.get("source", "random"), []).append(r["packed"])
        self.names = [s for s, w in weights.items() if w > 0 and groups.get(s)]
        if not self.names:
            raise ValueError(f"no training teams for sources {list(weights)}")
        self.groups = [groups[s] for s in self.names]
        self.weights = [weights[s] for s in self.names]
        self.rng = random.Random(seed)

    def one(self) -> str:
        return self.rng.choice(self.rng.choices(self.groups, weights=self.weights)[0])

    def __call__(self) -> Tuple[str, str]:
        a = self.one()
        b = self.one()
        while b == a:
            b = self.one()
        return a, b

    def size(self) -> int:
        return sum(len(g) for g in self.groups)


class League:
    """Frozen past versions of the learner, each as a sampling TorchPolicy."""

    def __init__(self, size: int, encoder: ObsEncoder, featurizer: ActionFeaturizer, seed: int):
        self.size = size
        self.encoder = encoder
        self.featurizer = featurizer
        self.snapshots: List[Tuple[int, Dict[str, torch.Tensor]]] = []  # (update, state_dict)
        self.policies: Dict[int, TorchPolicy] = {}
        self.rng = random.Random(seed)
        self._template: Optional[BattleNet] = None

    def add(self, update: int, net: BattleNet) -> None:
        state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        self.snapshots.append((update, state))
        self._template = self._template or copy.deepcopy(net)
        while len(self.snapshots) > self.size:
            self.snapshots.pop(0)  # its policy stays loaded until prune(): battles may still use it

    def sample(self) -> Optional[int]:
        return self.rng.choice(self.snapshots)[0] if self.snapshots else None

    def prune(self, in_use: set) -> None:
        """Unload policies of evicted snapshots that no running battle still plays."""
        kept = {u for u, _ in self.snapshots} | in_use
        for update in [u for u in self.policies if u not in kept]:
            del self.policies[update]

    def policy(self, update: int) -> TorchPolicy:
        """The snapshot's policy. A battle is assigned a snapshot and asks for its policy
        in the same step, so an evicted snapshot is always still loaded when asked for."""
        policy = self.policies.get(update)
        if policy is None:
            state = dict(self.snapshots)[update]
            assert self._template is not None
            net = copy.deepcopy(self._template)
            net.load_state_dict(state)
            net.eval()
            policy = TorchPolicy(net, self.encoder, self.featurizer, greedy=False, seed=update)
            self.policies[update] = policy
        return policy

    def state(self) -> List[Tuple[int, Dict[str, torch.Tensor]]]:
        return self.snapshots

    def load(self, snapshots: List[Tuple[int, Dict[str, torch.Tensor]]], template: BattleNet) -> None:
        self.snapshots = list(snapshots)
        self._template = copy.deepcopy(template)
        self.policies = {}


class Trainer:
    def __init__(self, cfg: TrainConfig, resume: bool = False):
        self.cfg = cfg
        self.run_dir = Path(cfg.run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.ppo_cfg = PPOConfig(**cfg.ppo)
        self.net_cfg = NetConfig(**cfg.net)

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(cfg.threads)

        self.vocab = default_vocab()
        self.net = BattleNet(self.vocab, self.net_cfg)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.ppo_cfg.lr, eps=1e-5)
        self.encoder = ObsEncoder(self.vocab)
        self.featurizer = ActionFeaturizer()
        self.learner = TorchPolicy(self.net, self.encoder, self.featurizer, greedy=False, seed=cfg.seed)
        self.league = League(cfg.league_size, self.encoder, self.featurizer, seed=cfg.seed + 1)
        self.baselines = {name: make_baseline(name, seed=cfg.seed + 5 + i)
                          for i, name in enumerate(sorted(cfg.baseline_probs))}
        if sum(cfg.baseline_probs.values()) + cfg.league_prob > 1:
            raise ValueError("league_prob + baseline_probs must not exceed 1")
        self.rng = random.Random(cfg.seed + 2)
        self.np_rng = np.random.default_rng(cfg.seed + 3)

        records = load_team_records(Path(cfg.teams))
        eval_teams = [r["packed"] for r in records
                      if not cfg.eval_source or r.get("source", "random") in cfg.eval_source]
        self.suite = EvalSuite.build(eval_teams, n=cfg.eval_matchups, seed=cfg.eval_seed)
        held_out = {t for m in self.suite.matchups for t in m.teams}
        self.teams = TeamSampler(records, cfg.source_weights, held_out, seed=cfg.seed + 4)

        self.update = 0
        self.total_steps = 0
        self.total_battles = 0
        self.version = 0
        self.wall = 0.0
        if resume and (self.ckpt_dir / "latest.pt").exists():
            self._load(self.ckpt_dir / "latest.pt")
        else:
            self.league.add(0, self.net)

        self.metrics_path = self.run_dir / "metrics.jsonl"
        (self.run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

        # Per-battle state.
        self.controllers: Dict[str, Dict[str, Any]] = {}  # battle id -> side -> LEARNER or snapshot update
        self.open: Dict[Tuple[str, str], Trajectory] = {}
        self.done: List[Trajectory] = []
        self.done_steps = 0

    # --- checkpoints ------------------------------------------------------------------

    def save(self) -> Path:
        state = {
            "net": self.net.state_dict(), "optimizer": self.optimizer.state_dict(),
            "league": self.league.state(), "update": self.update, "total_steps": self.total_steps,
            "total_battles": self.total_battles, "version": self.version, "wall": self.wall,
            "config": asdict(self.cfg), "net_config": self.net_cfg.to_dict(),
            "vocab_fingerprint": self.vocab.fingerprint, "format": FORMAT_ID,
            "suite_fingerprint": self.suite.fingerprint(),
            "rng": {"py": self.rng.getstate(), "np": self.np_rng.bit_generator.state,
                    "torch": torch.get_rng_state(), "league": self.league.rng.getstate(),
                    "teams": self.teams.rng.getstate(), "policy": self.learner.generator.get_state()},
        }
        tmp = self.ckpt_dir / "latest.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.ckpt_dir / "latest.pt")
        keep = self.ckpt_dir / f"update_{self.update:05d}.pt"
        torch.save({"net": state["net"], "net_config": state["net_config"], "update": self.update,
                    "vocab_fingerprint": self.vocab.fingerprint, "format": FORMAT_ID}, keep)
        return keep

    def _load(self, path: Path) -> None:
        state = torch.load(path, weights_only=False)
        if state["vocab_fingerprint"] != self.vocab.fingerprint:
            raise RuntimeError(f"checkpoint vocab {state['vocab_fingerprint']} != dex {self.vocab.fingerprint}")
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        for group in self.optimizer.param_groups:  # a resumed run may change the learning rate
            group["lr"] = self.ppo_cfg.lr
        self.league.load(state["league"], self.net)
        self.update, self.total_steps = state["update"], state["total_steps"]
        self.total_battles, self.version, self.wall = state["total_battles"], state["version"], state["wall"]
        rng = state["rng"]
        self.rng.setstate(rng["py"])
        self.np_rng.bit_generator.state = rng["np"]
        torch.set_rng_state(rng["torch"])
        self.league.rng.setstate(rng["league"])
        self.teams.rng.setstate(rng["teams"])
        self.learner.generator.set_state(rng["policy"])
        _logger.info("resumed from %s at update %d", path, self.update)

    # --- collection -------------------------------------------------------------------

    def _controllers(self, battle_id: str) -> Dict[str, Any]:
        ctl = self.controllers.get(battle_id)
        if ctl is None:
            u = self.rng.random()
            opponent: Any = None
            kind = "mirror"
            for name in sorted(self.cfg.baseline_probs):
                u -= self.cfg.baseline_probs[name]
                if u < 0:
                    opponent, kind = name, name
                    break
            else:
                if u < self.cfg.league_prob:
                    opponent = self.league.sample()
                    kind = "league" if opponent is not None else "mirror"
            if opponent is None:
                ctl = {"p1": LEARNER, "p2": LEARNER, "kind": "mirror"}
            else:
                learner_side = self.rng.choice(("p1", "p2"))
                other = "p2" if learner_side == "p1" else "p1"
                ctl = {learner_side: LEARNER, other: opponent, "kind": kind}
            self.controllers[battle_id] = ctl
        return ctl

    def _step(self, batch: Batch, stats: Dict[str, float]) -> List[Action]:
        actions: List[Action] = [None] * len(batch.decisions)  # type: ignore[list-item]
        groups: Dict[Any, List[int]] = {}
        for i, d in enumerate(batch.decisions):
            groups.setdefault(self._controllers(d.battle_id)[d.side], []).append(i)
        for who, idx in groups.items():
            decisions = [batch.decisions[i] for i in idx]
            if who == LEARNER:
                t0 = time.perf_counter()
                out = self.learner.act(decisions, critic=True)
                stats["act_seconds"] += time.perf_counter() - t0
                for j, (i, d) in enumerate(zip(idx, decisions)):
                    actions[i] = out.actions[j]
                    traj = self.open.get((d.battle_id, d.side))
                    if traj is None:
                        traj = self.open[(d.battle_id, d.side)] = Trajectory(version=self.version)
                    step = {k: v[j] for k, v in out.obs.items()}
                    step.update(mask1=out.mask1[j], mask2=out.mask2[j], a1=out.a1[j], a2=out.a2[j],
                                logp=out.logp[j])
                    traj.steps.append(step)
            else:
                t0 = time.perf_counter()
                policy = self.baselines[who] if isinstance(who, str) else self.league.policy(who)
                for i, a in zip(idx, policy(decisions)):
                    actions[i] = a
                stats["opp_seconds"] += time.perf_counter() - t0
        return actions

    def _finish(self, batch: Batch, stats: Dict[str, float]) -> None:
        for f in batch.finished:
            ctl = self.controllers.pop(f.battle_id, None)
            self.total_battles += 1
            stats["battles"] += 1
            stats["turns"] += f.turns
            if ctl is None:
                continue
            for side in ("p1", "p2"):
                traj = self.open.pop((f.battle_id, side), None)
                if ctl[side] != LEARNER or traj is None or not traj.steps:
                    continue
                traj.reward = f.reward(side)
                self.done.append(traj)
                self.done_steps += len(traj)
                kind = ctl["kind"]
                if kind != "mirror":
                    stats[f"{kind}_games"] = stats.get(f"{kind}_games", 0.0) + 1
                    stats[f"{kind}_score"] = stats.get(f"{kind}_score", 0.0) + 0.5 * (traj.reward + 1)

    # --- main loop --------------------------------------------------------------------

    def shaping_coef(self) -> float:
        cfg = self.cfg
        if cfg.shaping_anneal_updates <= 0:
            return cfg.shaping_end
        frac = min(1.0, self.update / cfg.shaping_anneal_updates)
        return cfg.shaping + frac * (cfg.shaping_end - cfg.shaping)

    def ent_coef(self) -> float:
        start = self.cfg.ppo.get("ent_coef", PPOConfig().ent_coef)
        end, n = self.cfg.ent_coef_end, self.cfg.ent_anneal_updates
        if end is None or n <= 0:
            return start
        return start + min(1.0, self.update / n) * (end - start)

    def train(self) -> None:
        cfg = self.cfg
        workers = [SimWorker() for _ in range(cfg.workers)]
        eval_workers: List[SimWorker] = []
        env = SelfPlayEnv(workers, self.teams, battles_per_worker=cfg.battles_per_worker,
                          seed=self.rng.randrange(2 ** 31), id_prefix=f"u{self.update}-")
        print(f"run {self.run_dir} | {sum(p.numel() for p in self.net.parameters()):,} params | "
              f"{self.teams.size()} training teams | eval suite {self.suite.name} ({self.suite.fingerprint()}), "
              f"{len(self.suite)} matchups, held out", flush=True)
        try:
            eval_workers = [SimWorker() for _ in range(cfg.eval_workers)]
            if self.update == 0 and cfg.eval_every:
                self._evaluate(eval_workers)
            while self.update < cfg.total_updates:
                stats = {k: 0.0 for k in ("battles", "turns", "act_seconds", "opp_seconds")}
                t0 = time.perf_counter()
                while self.done_steps < cfg.rollout_steps:
                    batch = env.recv()
                    self._finish(batch, stats)
                    if batch.decisions:
                        env.send(batch, self._step(batch, stats))
                collect_s = time.perf_counter() - t0
                self._learn(stats, collect_s, env)
                if cfg.checkpoint_every and self.update % cfg.checkpoint_every == 0:
                    self.save()
                if cfg.eval_every and self.update % cfg.eval_every == 0:
                    self._evaluate(eval_workers)
            self.save()
        except KeyboardInterrupt:
            print("interrupted: saving checkpoint", flush=True)
            self.save()
            raise
        finally:
            env.close()
            for w in eval_workers:
                w.close()

    def _learn(self, stats: Dict[str, float], collect_s: float, env: SelfPlayEnv) -> None:
        cfg, pcfg = self.cfg, self.ppo_cfg
        t0 = time.perf_counter()
        torch.set_num_threads(cfg.update_threads)
        trajectories, self.done, self.done_steps = self.done, [], 0
        lag = float(np.mean([self.version - t.version for t in trajectories]))
        data = collate(trajectories)
        shaping = self.shaping_coef()
        rewards = rewards_of(data, pcfg.gamma, shaping)
        pcfg.ent_coef = self.ent_coef()
        values = values_of(self.net, data)
        adv = gae(rewards, values, data["episode_end"], pcfg.gamma, pcfg.gae_lambda)
        returns = (adv + values).astype(np.float32)
        self.net.train()
        out = ppo_update(self.net, self.optimizer, data, adv.astype(np.float32), returns, pcfg, self.np_rng)
        self.net.eval()
        torch.set_num_threads(cfg.threads)
        self.update += 1
        self.version += 1
        n = len(rewards)
        self.total_steps += n
        update_s = time.perf_counter() - t0
        self.wall += collect_s + update_s
        if cfg.snapshot_every and self.update % cfg.snapshot_every == 0:
            self.league.add(self.update, self.net)
        self.league.prune({who for ctl in self.controllers.values() for side, who in ctl.items()
                           if side in ("p1", "p2") and who != LEARNER})
        wins = float(np.mean(data["final_reward"][data["episode_end"]] > 0))
        row = {
            "update": self.update, "steps": self.total_steps, "battles": self.total_battles,
            "rollout_steps": n, "episodes": int(data["episode_end"].sum()),
            "mean_ep_len": n / max(int(data["episode_end"].sum()), 1),
            "mean_turns": stats["turns"] / max(stats["battles"], 1),
            "battles_per_s": stats["battles"] / max(collect_s, 1e-9), "steps_per_s": n / max(collect_s, 1e-9),
            "collect_s": collect_s, "update_s": update_s, "act_s": stats["act_seconds"],
            "opp_s": stats["opp_seconds"], "shaping": shaping, "lag": lag, "learner_win": wins,
            "league_score": stats["league_score"] / stats["league_games"] if stats.get("league_games") else None,
            **{f"{k}_score": stats[f"{k}_score"] / stats[f"{k}_games"]
               for k in self.cfg.baseline_probs if stats.get(f"{k}_games")},
            "explained_var": explained_variance(values, returns), "value_mean": float(values.mean()),
            "feature_failures": self.featurizer.failures, "env_invalid": env.stats["invalid"],
            "env_auto": env.stats["auto"], "wall": self.wall, "lr": self.ppo_cfg.lr,
            "ent_coef": self.ppo_cfg.ent_coef, **out,
        }
        self._log(row)
        league = row["league_score"]
        vs_base = "".join(f" | vs {k} {100 * row[f'{k}_score']:.0f}%" for k in self.cfg.baseline_probs
                          if f"{k}_score" in row)
        print(f"upd {self.update:4d} | steps {self.total_steps:>8,} | battles {self.total_battles:>6,} | "
              f"{row['battles_per_s']:.1f} b/s, {row['steps_per_s']:.0f} st/s | collect {collect_s:.0f}s "
              f"update {update_s:.0f}s | ent {out['entropy']:.2f} kl {out['approx_kl']:.3f} "
              f"clip {out['clipfrac']:.2f} vloss {out['value_loss']:.3f} ev {row['explained_var']:.2f} | "
              f"vs league {'-' if league is None else f'{100 * league:.0f}%'}{vs_base} | "
              f"turns {row['mean_turns']:.1f}",
              flush=True)

    def _evaluate(self, workers: Sequence[SimWorker]) -> List[MatchResult]:
        policy = TorchPolicy(self.net, self.encoder, self.featurizer, greedy=True)
        results = []
        for name in self.cfg.eval_opponents:
            r = evaluate(self.suite, policy, make_baseline(name, seed=self.cfg.eval_seed), workers,
                         names=(f"ppo@{self.update}", name), battles_per_worker=16)
            results.append(r)
            print(f"  eval {r.summary()}", flush=True)
            print(f"       tactics {format_rates(r.tactics['a'])}", flush=True)
            self._log({"eval": name, "update": self.update, "steps": self.total_steps, "score": r.score,
                       "ci95": r.ci95, "wins": r.wins, "losses": r.losses, "ties": r.ties, "games": r.games,
                       "mean_turns": r.mean_turns, "suite": self.suite.name,
                       "suite_fingerprint": self.suite.fingerprint(), "seconds": r.seconds,
                       "invalid": r.stats.get("invalid", 0), "tactics": r.tactics})
        return results

    def _log(self, row: Dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def load_policy(path: Path, greedy: bool = True, seed: int = 0) -> TorchPolicy:
    """A TorchPolicy from a checkpoint file (latest.pt or update_XXXXX.pt)."""
    state = torch.load(path, weights_only=False)
    vocab = default_vocab()
    if state["vocab_fingerprint"] != vocab.fingerprint:
        raise RuntimeError(f"checkpoint vocab {state['vocab_fingerprint']} != dex {vocab.fingerprint}")
    net = BattleNet(vocab, NetConfig(**state["net_config"]))
    net.load_state_dict(state["net"])
    net.eval()
    return TorchPolicy(net, ObsEncoder(vocab), greedy=greedy, seed=seed)
