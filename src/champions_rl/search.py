"""One- or two-turn lookahead on top of a trained battle model.

With depth=2, step 3 scores each first-turn position by a second turn of the same kind
instead of the critic: both sides' top candidates from their own views, played once each
with that sample's dice, scored by result or critic, our best response to the opponent model
(`SearchPolicy._second_turn`).

For each decision, `SearchPolicy`:
1. takes our K most likely joint actions (slot 1, slot 2) under the policy network, and
   the opponent's K most likely under the same network applied to the opponent's own view;
2. plays every (ours, theirs) pair for one turn on copies of the live battle in the Node
   worker (`search` op in sim_worker.js), `samples` times with different dice. Every pair
   uses the same dice seeds, so the comparison between our candidates is paired;
3. scores each resulting position: +1 / -1 / 0 if the battle ended, otherwise the critic,
   from both players' sides where each has a real request (ours, and minus theirs);
4. solves the K x K payoff table for our action (`mode`):
     "prior" - best response to the opponent model's probabilities (renormalised over its K);
     "nash"  - the zero-sum equilibrium (regret matching); we play its most likely action;
     "maximin" - the action with the best worst case.

Two information settings:
  * perfect (default): the copies hold the opponent's true sets and the opponent model
    reads the opponent's own view: an upper bound. Only the dice are unknown.
  * fair (`fair=True`): for every sample the opponent's hidden information is drawn from
    our view with the set-library belief (`sample_opponent`): sets for the Pokémon we've
    seen keep everything revealed, unseen team-preview Pokémon fill the rest of the 4
    brought. The worker builds that copy (`prepare` op), and the opponent model reads the
    opponent's public view with the request from the sampled copy. Each sample then has its
    own opponent candidates and payoff table; scores are averaged over samples.

The search needs `Decision.worker` (set by SelfPlayEnv): the battle's worker is idle while
the decision's batch waits for its answer.
"""

from __future__ import annotations

import copy
import random
import time
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from champions_rl.env.actions import Kind, build_mask, joint_mask2, to_choice
from champions_rl.env.selfplay import Action, Decision
from champions_rl.rl.network import ACTOR_KEYS, CRITIC_KEYS, NO_ACTION, ActorContext, BattleNet
from champions_rl.rl.policy import TorchPolicy, to_tensors
from champions_rl.env.belief_view import coherent, line_up, opponent_contexts, preview_context, speed_bounds
from champions_rl.sim.bridge import TrackedBattle, feed_protocol, random_seed
from champions_rl.sim.speed import known_item, to_id

VALUE_KEYS = tuple(k for k in CRITIC_KEYS if k != "action_feats")
MODES = ("prior", "nash", "maximin")

Joint = Tuple[int, int, float]  # (a1, a2, log P)


def _select(ctx: ActorContext, rows: torch.Tensor) -> ActorContext:
    return ActorContext(ctx.tokens[rows], ctx.glob[rows], ctx.move_h[rows], ctx.targets[rows],
                        ctx.action_feats[rows])


@torch.no_grad()
def top_joint(net: BattleNet, ctx: ActorContext, decisions: Sequence[Decision], k: int) -> List[List[Joint]]:
    """The k most likely (a1, a2) per decision, best first, with log P(a1) + log P(a2 | a1)."""
    mask1 = np.stack([d.mask.masks[0] for d in decisions])  # type: ignore[union-attr]
    mask2_raw = np.stack([d.mask.masks[1] for d in decisions])  # type: ignore[union-attr]
    exclusive = np.array([d.mask.pass_exclusive for d in decisions])  # type: ignore[union-attr]
    l1, h1 = net.slot_logits(ctx, 0, torch.from_numpy(mask1))
    lp1 = torch.log_softmax(l1, -1).numpy()
    rows, firsts = [], []
    for j in range(len(decisions)):
        legal = np.flatnonzero(mask1[j])
        for a1 in legal[np.argsort(-lp1[j, legal])][:k]:
            rows.append(j)
            firsts.append(int(a1))
    rows_np, firsts_np = np.array(rows), np.array(firsts)
    m2 = joint_mask2(mask2_raw[rows_np], firsts_np, exclusive[rows_np])
    keep = m2.any(axis=1)
    rows_np, firsts_np, m2 = rows_np[keep], firsts_np[keep], m2[keep]
    r = torch.from_numpy(rows_np)
    l2, _ = net.slot_logits(_select(ctx, r), 1, torch.from_numpy(m2), h1[r, torch.from_numpy(firsts_np)])
    lp2 = torch.log_softmax(l2, -1).numpy()
    out: List[List[Joint]] = [[] for _ in decisions]
    for i, (j, a1) in enumerate(zip(rows_np, firsts_np)):
        legal = np.flatnonzero(m2[i])
        for a2 in legal[np.argsort(-lp2[i, legal])][:k]:
            out[j].append((int(a1), int(a2), float(lp1[j, a1] + lp2[i, a2])))
    return [sorted(c, key=lambda x: -x[2])[:k] for c in out]


def solve_zero_sum(m: np.ndarray, iters: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
    """Equilibrium of the zero-sum game m (row player maximises), by regret matching
    (average strategies). Returns (row strategy, column strategy)."""
    n_r, n_c = m.shape
    reg_r, reg_c = np.zeros(n_r), np.zeros(n_c)
    sum_r, sum_c = np.zeros(n_r), np.zeros(n_c)
    for _ in range(iters):
        pos_r, pos_c = np.maximum(reg_r, 0), np.maximum(reg_c, 0)
        x = pos_r / pos_r.sum() if pos_r.sum() > 0 else np.full(n_r, 1 / n_r)
        y = pos_c / pos_c.sum() if pos_c.sum() > 0 else np.full(n_c, 1 / n_c)
        sum_r += x
        sum_c += y
        u_r = m @ y  # row payoffs against y
        u_c = -(x @ m)  # column payoffs against x
        reg_r += u_r - x @ u_r
        reg_c += u_c - y @ u_c
    return sum_r / iters, sum_c / iters


def clone_view(view: TrackedBattle) -> TrackedBattle:
    return copy.deepcopy(view, {id(view.logger): view.logger})


def _waiting(view: TrackedBattle) -> bool:
    req = view.last_request or {}
    return not req or bool(req.get("wait")) or bool(req.get("teamPreview")) or bool(getattr(view, "_wait", False))


class _Leaf:
    __slots__ = ("d", "i", "j", "s", "value", "persp", "key")

    def __init__(self, d: int, i: int, j: int, s: int, key: str = ""):
        self.d, self.i, self.j, self.s, self.key = d, i, j, s, key
        self.value: Optional[float] = None
        self.persp: List[Tuple[int, float]] = []  # (index into the critic batch, sign)


class _View:
    """What `ObsEncoder.encode_batch(critic=True)` reads from a decision."""

    __slots__ = ("view", "other_view", "kind")

    def __init__(self, view: TrackedBattle, other_view: TrackedBattle):
        self.view, self.other_view = view, other_view
        self.kind = Kind.SWITCH if (view.last_request or {}).get("forceSwitch") else Kind.MOVE


def random_joint(mask1: np.ndarray, mask2_raw: np.ndarray, exclusive: bool, rng: random.Random,
                 avoid: Sequence[Tuple[int, int]], tries: int = 10) -> Optional[Tuple[int, int]]:
    """A legal (a1, a2) drawn uniformly per slot (slot 1, then slot 2 given it), not in `avoid`."""
    legal1 = np.flatnonzero(mask1)
    for _ in range(tries):
        a1 = int(rng.choice(legal1))
        m2 = joint_mask2(mask2_raw[None], np.array([a1]), np.array([exclusive]))[0]
        legal2 = np.flatnonzero(m2)
        if not len(legal2):
            continue
        a = (a1, int(rng.choice(legal2)))
        if a not in avoid:
            return a
    return None


class SearchPolicy(TorchPolicy):
    """Search player. For data generation (`champions_rl.distill`):
      explore - extra candidates per decision, legal joint actions drawn uniformly outside
                the policy's top K, so the search can find what the network ranks low;
      play_temp / explore_turns - in the first `explore_turns` turns, play an action drawn
                from softmax(scores / play_temp) over the candidates instead of the best;
      record  - keep, per decision of the last call, everything training needs in
                `last_steps` (observation with critic rows, masks, candidates and their
                search scores, the action played)."""

    def __init__(self, net: BattleNet, encoder: Any, featurizer: Any, k_ours: int = 4, k_theirs: int = 4,
                 samples: int = 2, mode: str = "prior", seed: int = 0, fair: bool = False, explore: int = 0,
                 play_temp: float = 0.0, explore_turns: int = 0, record: bool = False,
                 critic: Optional[Tuple[BattleNet, Any]] = None, depth: int = 1,
                 k2_ours: Optional[int] = None, k2_theirs: Optional[int] = None):
        """critic: (net, encoder) whose value head scores the leaves instead of `net`'s, to
        separate what the candidates/opponent model contribute from what the critic does.
        depth=2: look two turns ahead (see `_second_turn`), with k2_ours x k2_theirs
        candidates on the second turn (default: k_ours x k_theirs)."""
        super().__init__(net, encoder, featurizer, greedy=True, seed=seed)
        self.critic_net, self.critic_encoder = critic if critic is not None else (net, encoder)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.fair = fair
        self.belief = getattr(encoder, "belief", None)
        if fair and not coherent(self.belief):
            raise ValueError("fair search samples opponent sets from the set-library belief (LibraryBelief)")
        self.k_ours, self.k_theirs, self.samples, self.mode, self.seed = k_ours, k_theirs, samples, mode, seed
        if depth not in (1, 2):
            raise ValueError("depth must be 1 or 2")
        self.depth = depth
        self.k2_ours = k_ours if k2_ours is None else k2_ours
        self.k2_theirs = k_theirs if k2_theirs is None else k2_theirs
        self.explore, self.play_temp, self.explore_turns, self.record = explore, play_temp, explore_turns, record
        self.rng = random.Random(seed)
        self.last_steps: List[Dict[str, np.ndarray]] = []
        self.rejections: List[Dict[str, Any]] = []  # the first rejected leaves, for debugging
        self.stats = {"decisions": 0, "leaves": 0, "changed": 0, "rejected": 0, "seconds": 0.0,
                      "sim_seconds": 0.0, "value_seconds": 0.0, "forced": 0, "failed_samples": 0,
                      "explored_best": 0, "sampled_play": 0, "leaves2": 0, "rejected2": 0}

    @property
    def n_candidates(self) -> int:
        return self.k_ours + self.explore

    # --- network passes ---------------------------------------------------------------

    @torch.no_grad()
    def _our_context(self, decisions: Sequence[Decision]) -> Tuple[ActorContext, Optional[torch.Tensor], Dict[str, np.ndarray]]:
        """Actor context with this policy's memory, the new memory states, and the
        observation (with critic rows and the previous actions when recording)."""
        obs = self.observe(decisions, critic=self.record)
        ctx = self.net.actor_context(to_tensors(obs, ACTOR_KEYS, self.device))
        n = len(decisions)
        prev_a1 = np.full(n, NO_ACTION, dtype=np.int64)
        prev_a2 = np.full(n, NO_ACTION, dtype=np.int64)
        obs["prev_a1"], obs["prev_a2"] = prev_a1, prev_a2
        if not self.net.cfg.memory:
            return ctx, None, obs
        self.calls += 1
        h = self.net.initial_state(n, self.device)
        for j, d in enumerate(decisions):
            state = self.memory.get((d.battle_id, d.side))
            if state is not None:
                h[j], prev_a1[j], prev_a2[j] = state[0], state[1], state[2]
        x = self.net.memory_input(ctx, torch.from_numpy(prev_a1), torch.from_numpy(prev_a2))
        h = self.net.memory_step(x, h)
        return self.net.with_memory(ctx, h), h, obs

    @torch.no_grad()
    def _their_context(self, decisions: Sequence[Decision]) -> ActorContext:
        """The opponent model: the same network on the opponent's view, memoryless."""
        obs = self.observe(decisions, critic=False)
        ctx = self.net.actor_context(to_tensors(obs, ACTOR_KEYS, self.device))
        if self.net.cfg.memory:
            n = len(decisions)
            no = torch.full((n,), NO_ACTION, dtype=torch.long)
            h = self.net.memory_step(self.net.memory_input(ctx, no, no), self.net.initial_state(n, self.device))
            ctx = self.net.with_memory(ctx, h)
        return ctx

    @torch.no_grad()
    def _values(self, views: List[_View]) -> np.ndarray:
        out = []
        for i in range(0, len(views), 512):
            obs = self.critic_encoder.encode_batch(views[i:i + 512], critic=True)
            out.append(self.critic_net.value(to_tensors(obs, VALUE_KEYS, self.device)).numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    # --- the policy -------------------------------------------------------------------

    def _opponent_decision(self, d: Decision) -> Optional[Decision]:
        other = d.other_view
        if _waiting(other):
            return None
        req = other.last_request
        alive = [m is not None for m in other.opponent_active_pokemon] if other.opponent_role else [True, True]
        mask = build_mask(req, alive)
        if mask.auto:
            return None
        kind = Kind.SWITCH if req.get("forceSwitch") else Kind.MOVE
        side = "p2" if d.side == "p1" else "p1"
        return Decision(d.battle_id, side, kind, other, d.view, mask, other.turn)

    def _seeds(self, d: Decision) -> List[str]:
        key = f"{self.seed}|{d.battle_id}|{d.side}|{d.turn}|{(d.request or {}).get('rqid')}"
        rng = random.Random(zlib.crc32(key.encode()))
        return [random_seed(rng) for _ in range(self.samples)]

    def _det_rng(self, d: Decision, s: int) -> random.Random:
        key = f"{self.seed}|det|{d.battle_id}|{d.side}|{d.turn}|{(d.request or {}).get('rqid')}|{s}"
        return random.Random(zlib.crc32(key.encode()))

    def _fair_opponents(self, decisions: Sequence[Decision], active: List[int]) -> Dict[Tuple[int, int], Optional[Decision]]:
        """Per (decision, sample): sample the opponent's hidden sets from our view, store that
        copy in the worker (`prepare`), and build the opponent model's decision from it."""
        out: Dict[Tuple[int, int], Optional[Decision]] = {}
        commands: Dict[int, Tuple[Any, List[Dict[str, Any]], List[Tuple[int, int]]]] = {}
        for n in active:
            d = decisions[n]
            other = "p2" if d.side == "p1" else "p1"
            for s in range(self.samples):
                det = sample_opponent(d.view, self.belief, self._det_rng(d, s))
                w = commands.setdefault(id(d.worker), (d.worker, [], []))
                w[1].append({"op": "prepare", "id": d.battle_id, "key": f"{d.side}s{s}", "side": other, **det})
                w[2].append((n, s))
        for worker, cmds, keys in commands.values():
            for resp, (n, s) in zip(worker.request(cmds), keys):
                d = decisions[n]
                if resp.get("failed"):
                    self.stats["failed_samples"] += 1
                    continue  # no copy for this sample: it's left out
                req = resp.get("request")
                if not req or req.get("wait") or req.get("teamPreview"):
                    out[(n, s)] = None
                    continue
                other_view = d.other_view
                alive = ([m is not None for m in other_view.opponent_active_pokemon] if other_view.opponent_role
                         else [True, True])
                mask = build_mask(req, alive)
                if mask.auto:
                    out[(n, s)] = None
                    continue
                kind = Kind.SWITCH if req.get("forceSwitch") else Kind.MOVE
                side = "p2" if d.side == "p1" else "p1"
                out[(n, s)] = Decision(d.battle_id, side, kind, _RequestView(other_view, req), d.view, mask,
                                       other_view.turn)
        return out

    def __call__(self, decisions: Sequence[Decision]) -> List[Action]:
        if not decisions:
            return []
        t0 = time.perf_counter()
        for d in decisions:
            if d.kind == Kind.TEAMPREVIEW or d.mask is None or d.worker is None:
                raise ValueError("SearchPolicy needs move/switch decisions from SelfPlayEnv (Decision.worker)")
        ctx, h, obs = self._our_context(decisions)
        ours = top_joint(self.net, ctx, decisions, self.k_ours)
        if self.explore:
            for n, d in enumerate(decisions):
                for _ in range(self.explore):
                    a = random_joint(d.mask.masks[0], d.mask.masks[1], d.mask.pass_exclusive, self.rng,  # type: ignore[union-attr]
                                     [(c[0], c[1]) for c in ours[n]])
                    if a is not None:
                        ours[n].append((a[0], a[1], float("nan")))
        active = [n for n in range(len(decisions)) if len(ours[n]) > 1]  # others have nothing to choose

        # The opponent's decision per (decision, sample): its own (perfect information), or
        # rebuilt from a sampled copy (fair).
        if self.fair:
            opp = self._fair_opponents(decisions, active)
        else:
            opp = {}
            for n in active:
                o = self._opponent_decision(decisions[n])
                for s in range(self.samples):
                    opp[(n, s)] = o
        theirs: Dict[Tuple[int, int], List[Optional[Joint]]] = {k: [None] for k in opp}
        unique: Dict[int, Decision] = {id(o): o for o in opp.values() if o is not None}
        if unique:
            dec = list(unique.values())
            cands = dict(zip(unique, top_joint(self.net, self._their_context(dec), dec, self.k_theirs)))
            for k, o in opp.items():
                if o is not None:
                    theirs[k] = cands[id(o)]  # type: ignore[assignment]

        # Leaves, one search command per decision, grouped by worker.
        leaves: List[_Leaf] = []
        commands: Dict[int, Tuple[Any, List[Dict[str, Any]], List[List[_Leaf]]]] = {}
        for n in active:
            d = decisions[n]
            other = "p2" if d.side == "p1" else "p1"
            seeds = self._seeds(d)
            spec, mine = [], []
            for s, seed in enumerate(seeds):
                if (n, s) not in opp:
                    continue  # its copy couldn't be built
                o = opp[(n, s)]
                for i, (a1, a2, _) in enumerate(ours[n]):
                    for j, t in enumerate(theirs[(n, s)]):
                        leaf: Dict[str, Any] = {d.side: to_choice(d.mask, a1, a2), "seed": seed}  # type: ignore[arg-type]
                        if t is not None:
                            leaf[other] = to_choice(o.mask, t[0], t[1])  # type: ignore[union-attr]
                        if self.fair:
                            leaf["snapshot"] = f"{d.side}s{s}"  # per side: both may search the same battle at once
                        key = ""
                        if self.depth == 2:
                            key = leaf["save"] = f"{d.side}L{len(mine)}"
                        spec.append(leaf)
                        mine.append(_Leaf(n, i, j, s, key))
            w = commands.setdefault(id(d.worker), (d.worker, [], []))
            w[1].append({"op": "search", "id": d.battle_id, "leaves": spec})
            w[2].append(mine)
            leaves.extend(mine)

        t_sim = time.perf_counter()
        views: List[_View] = []
        pending: Dict[int, List[Tuple[_Leaf, TrackedBattle, TrackedBattle]]] = {}
        for worker, cmds, groups in commands.values():
            for resp, cmd, group in zip(worker.request(cmds), cmds, groups):
                for leaf, out, leaf_spec in zip(group, resp["leaves"], cmd["leaves"]):
                    d = decisions[leaf.d]
                    other = "p2" if d.side == "p1" else "p1"
                    if not out["ok"]:
                        self.stats["rejected"] += 1
                        if len(self.rejections) < 50:
                            errors = [ln for side in ("p1", "p2") for ln in (out.get(side) or "").split("\n")
                                      if ln.startswith("|error|")]
                            self.rejections.append({"leaf": leaf_spec, "candidate": leaf.i, "errors": errors or out.get("error")})
                        leaf.value = float("nan")
                        continue
                    if out["ended"]:
                        winner = out["winner"]
                        names = {d.side: d.view.player_username, other: d.other_view.player_username}
                        leaf.value = 0.0 if not winner else (1.0 if winner == names[d.side] else -1.0)
                        continue
                    us, them = clone_view(d.view), clone_view(d.other_view)
                    feed_protocol(us, out[d.side])
                    feed_protocol(them, out[other])
                    if self.depth == 2 and (not _waiting(us) or not _waiting(them)):
                        pending.setdefault(leaf.d, []).append((leaf, us, them))
                        continue
                    if not _waiting(us):
                        leaf.persp.append((len(views), 1.0))
                        views.append(_View(us, them))
                    if not _waiting(them):
                        leaf.persp.append((len(views), -1.0))
                        views.append(_View(them, us))
        for n, items in pending.items():
            self._second_turn(decisions[n], items)
        t_val = time.perf_counter()
        values = self._values(views)
        for leaf in leaves:
            if leaf.value is None:
                leaf.value = float(np.mean([sign * values[k] for k, sign in leaf.persp])) if leaf.persp else 0.0
        t_end = time.perf_counter()

        # Payoff tables, one per (decision, sample) -> actions.
        tables: Dict[Tuple[int, int], np.ndarray] = {}
        for leaf in leaves:
            key = (leaf.d, leaf.s)
            m = tables.get(key)
            if m is None:
                m = tables[key] = np.zeros((len(ours[leaf.d]), len(theirs[key])))
            m[leaf.i, leaf.j] = leaf.value
        actions: List[Action] = []
        self.last_steps = []
        active_set = set(active)
        for n, d in enumerate(decisions):
            best, scores, values = 0, None, None
            per_sample = [(tables[(n, s)], theirs[(n, s)]) for s in range(self.samples) if (n, s) in tables]
            if n in active_set and per_sample:
                scores, values = self._scores(per_sample)
                best = int(np.argmax(scores))
                self.stats["changed"] += best != 0
                self.stats["explored_best"] += best >= self.k_ours
                if self.play_temp > 0 and d.turn <= self.explore_turns and self.mode == "prior":
                    p = np.exp((scores - scores.max()) / self.play_temp)
                    played = int(self.rng.choices(range(len(p)), weights=p.tolist())[0])
                    self.stats["sampled_play"] += played != best
                    best = played
            else:
                self.stats["forced"] += 1
            a1, a2, _ = ours[n][best]
            actions.append((a1, a2))
            if self.record:
                self.last_steps.append(self._step_record(obs, n, d, ours[n], scores, values, best))
            if h is not None:
                self.memory[(d.battle_id, d.side)] = [h[n], a1, a2, self.calls]
        if h is not None and self.calls % 500 == 0:
            cutoff = self.calls - 5000
            for key in [k for k, v in self.memory.items() if v[3] < cutoff]:
                del self.memory[key]
        self.stats["decisions"] += len(decisions)
        self.stats["leaves"] += len(leaves)
        self.stats["sim_seconds"] += t_val - t_sim
        self.stats["value_seconds"] += t_end - t_val
        self.stats["seconds"] += time.perf_counter() - t0
        return actions

    # --- second turn (depth=2) -----------------------------------------------------------

    def _side_decision(self, d: Decision, side: str, view: TrackedBattle, other_view: TrackedBattle) -> Optional[Decision]:
        if _waiting(view):
            return None
        req = view.last_request
        alive = [m is not None for m in view.opponent_active_pokemon] if view.opponent_role else [True, True]
        mask = build_mask(req, alive)
        kind = Kind.SWITCH if req.get("forceSwitch") else Kind.MOVE
        return Decision(d.battle_id, side, kind, view, other_view, mask, view.turn, worker=d.worker)

    def _candidates(self, decs: List[Optional[Decision]], k: int) -> List[List[Tuple[Optional[str], float]]]:
        """Per decision: up to k (choice, log P) under the network (memoryless, on that side's
        own view); [(None, 0)] for a side that isn't asked, [("default", 0)] for no legal action."""
        out: List[List[Tuple[Optional[str], float]]] = [[(None, 0.0)] for _ in decs]
        real = [t for t, x in enumerate(decs) if x is not None and not x.mask.auto]  # type: ignore[union-attr]
        for t, x in enumerate(decs):
            if x is not None and x.mask.auto:  # type: ignore[union-attr]
                out[t] = [("default", 0.0)]
        for start in range(0, len(real), 256):
            idx = real[start:start + 256]
            batch = [decs[t] for t in idx]
            for t, joints in zip(idx, top_joint(self.net, self._their_context(batch), batch, k)):  # type: ignore[arg-type]
                out[t] = [(to_choice(decs[t].mask, a1, a2), lp) for a1, a2, lp in joints]  # type: ignore[union-attr]
        return out

    def _second_turn(self, d: Decision, items: List[Tuple["_Leaf", TrackedBattle, TrackedBattle]],
                     chunk: int = 16) -> None:
        """Values the first-turn leaves `items` of decision `d` by a second turn of lookahead.
        From each leaf's position (stored by the worker under the leaf's key), both sides
        propose their top candidates from their own view (the opponent from the sampled copy's
        request in fair mode), every pair is played once with that sample's second-turn dice
        (shared by all pairs, so the comparison is paired), and the resulting positions are
        scored like first-turn leaves (result or critic). The leaf's value is our best
        response to the opponent model over that table ("prior"). Chunked to bound memory."""
        other = "p2" if d.side == "p1" else "p1"
        names = {d.side: d.view.player_username, other: d.other_view.player_username}
        key = f"{self.seed}|t2|{d.battle_id}|{d.side}|{d.turn}|{(d.request or {}).get('rqid')}"
        rng = random.Random(zlib.crc32(key.encode()))
        seeds2 = [random_seed(rng) for _ in range(self.samples)]
        for c0 in range(0, len(items), chunk):
            part = items[c0:c0 + chunk]
            ours = self._candidates([self._side_decision(d, d.side, us, them) for _, us, them in part], self.k2_ours)
            theirs = self._candidates([self._side_decision(d, other, them, us) for _, us, them in part], self.k2_theirs)
            spec: List[Dict[str, Any]] = []
            where: List[Tuple[int, int, int]] = []
            for t, (leaf, _, _) in enumerate(part):
                for i, (mine, _) in enumerate(ours[t]):
                    for j, (yours, _) in enumerate(theirs[t]):
                        s: Dict[str, Any] = {"snapshot": leaf.key, "seed": seeds2[leaf.s]}
                        if mine is not None:
                            s[d.side] = mine
                        if yours is not None:
                            s[other] = yours
                        spec.append(s)
                        where.append((t, i, j))
            resp = d.worker.request([{"op": "search", "id": d.battle_id, "leaves": spec}])[0]  # type: ignore[union-attr]
            if "leaves" not in resp:
                raise RuntimeError(f"second-turn search failed: {resp.get('error')}")
            tables = [np.full((len(ours[t]), len(theirs[t])), np.nan) for t in range(len(part))]
            views: List[_View] = []
            persp: List[Tuple[int, int, int, int, float]] = []
            for (t, i, j), out in zip(where, resp["leaves"]):
                if not out["ok"]:
                    self.stats["rejected2"] += 1
                    continue
                if out["ended"]:
                    winner = out["winner"]
                    tables[t][i, j] = 0.0 if not winner else (1.0 if winner == names[d.side] else -1.0)
                    continue
                us, them = clone_view(part[t][1]), clone_view(part[t][2])
                try:
                    feed_protocol(us, out[d.side])
                    feed_protocol(them, out[other])
                except ValueError:
                    # A sampled opponent copy can reveal a Pokémon our tracked view can't hold
                    # (poke-env: "team already has 4 pokemons"); seen once in ~500k decisions.
                    self.stats["rejected2"] += 1
                    continue
                tables[t][i, j] = 0.0
                if not _waiting(us):
                    persp.append((t, i, j, len(views), 1.0))
                    views.append(_View(us, them))
                if not _waiting(them):
                    persp.append((t, i, j, len(views), -1.0))
                    views.append(_View(them, us))
            values = self._values(views)
            sums: Dict[Tuple[int, int, int], List[float]] = {}
            for t, i, j, v, sign in persp:
                sums.setdefault((t, i, j), []).append(sign * float(values[v]))
            for (t, i, j), vs in sums.items():
                tables[t][i, j] = float(np.mean(vs))
            self.stats["leaves2"] += len(spec)
            for t, (leaf, _, _) in enumerate(part):
                m = tables[t]
                if np.all(np.isnan(m)):
                    leaf.value = 0.0
                    continue
                m = np.where(np.all(np.isnan(m), axis=0)[None, :], 0.0, m)
                m = np.where(np.isnan(m), -10.0, m)
                q = np.exp(np.array([lp for _, lp in theirs[t]]))
                q = q / q.sum()
                leaf.value = float((m @ q).max())

    def _scores(self, per_sample: List[Tuple[np.ndarray, List[Optional[Joint]]]]) -> Tuple[np.ndarray, np.ndarray]:
        """Per our candidate, from each sample's payoff table [ours, theirs] averaged over
        samples: the score `mode` picks by (the best is played), and the expected value
        against the opponent model ("prior" scores). A rejected leaf (NaN) rules out our
        action (-10); a column with no valid leaf scores 0."""
        scores, values = [], []
        for m, theirs in per_sample:
            bad_col = np.all(np.isnan(m), axis=0)
            m = np.where(bad_col[None, :], 0.0, m)
            m = np.where(np.isnan(m), -10.0, m)
            if theirs[0] is None:
                q = np.ones(1)
            else:
                q = np.exp(np.array([t[2] for t in theirs]))  # type: ignore[index]
                q = q / q.sum()
            values.append(m @ q)
            if m.shape[1] == 1 or self.mode == "prior":
                scores.append(values[-1])
            elif self.mode == "maximin":
                scores.append(m.min(axis=1))
            else:
                x, _ = solve_zero_sum(m)
                scores.append(x)
        return np.mean(scores, axis=0), np.mean(values, axis=0)

    def _step_record(self, obs: Dict[str, np.ndarray], n: int, d: Decision, cands: List[Joint],
                     scores: Optional[np.ndarray], values: Optional[np.ndarray], played: int) -> Dict[str, np.ndarray]:
        """One decision for training (see champions_rl.distill): the observation, masks,
        up to `n_candidates` candidates with search scores (NaN padding), the action played.
        `target` is False where the search had nothing to choose (the step still feeds
        the memory)."""
        c = self.n_candidates
        cand = np.zeros((c, 2), dtype=np.int64)
        score = np.full(c, np.nan, dtype=np.float32)
        value = np.full(c, np.nan, dtype=np.float32)
        k = min(len(cands), c)
        cand[:k] = [(a1, a2) for a1, a2, _ in cands[:k]]
        if scores is not None:
            score[:k], value[:k] = scores[:k], values[:k]  # type: ignore[index]
        mask = d.mask
        a1, a2 = cands[played][0], cands[played][1]
        step = {key: v[n] for key, v in obs.items()}
        step.update(mask1=mask.masks[0], mask2_raw=mask.masks[1],  # type: ignore[union-attr]
                    exclusive=np.bool_(mask.pass_exclusive),  # type: ignore[union-attr]
                    mask2=joint_mask2(mask.masks[1][None], np.array([a1]),  # type: ignore[union-attr]
                                      np.array([mask.pass_exclusive]))[0],  # type: ignore[union-attr]
                    a1=np.int64(a1), a2=np.int64(a2), cand=cand, cand_score=score, cand_value=value,
                    n_cand=np.int64(k), played=np.int64(played), target=np.bool_(scores is not None),
                    turn=np.int64(d.turn))
        return step


class _RequestView:
    """The opponent's own view with its request replaced by the one from a sampled copy:
    what the opponent model reads in fair search. Everything else is the opponent's
    public knowledge (what it has seen of us)."""

    def __init__(self, view: TrackedBattle, request: Dict[str, Any]):
        object.__setattr__(self, "_view", view)
        object.__setattr__(self, "last_request", request)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._view, name)


def sample_opponent(view: TrackedBattle, belief: Any, rng: random.Random) -> Dict[str, Any]:
    """One guess at the opponent's hidden information from our view, for `prepare`.

    "seen": per Pokémon we've seen, a whole set from the belief that keeps everything
    revealed (moves, the original item, the ability) and fits the speed order; item /
    ability are None where revealed (the copy keeps the real one) and HP is our view's
    fraction. "hidden": sets for the team-preview Pokémon not seen yet, drawn without
    replacement to fill the 4 brought. Items follow Item Clause."""
    seen_out: Dict[str, Dict[str, Any]] = {}
    seen = view._opponent_team
    known = {ident: known_item(view, ident, mon) for ident, mon in seen.items()}
    used = [i for i in known.values() if i]
    for ident, mon in seen.items():
        forme = view.formes.get(ident) or mon.species
        ability = to_id(mon.ability) if mon.ability else None
        s = belief.sample_set(forme, tuple(mon.moves), item=known[ident], ability=ability,
                              context=preview_context(belief, view, ident) or None,
                              speed=speed_bounds(view, ident, forme), rng=rng, avoid_items=used)
        if s is None:
            continue  # no library data for the species: it keeps its real set
        if not known[ident] and s["item"]:
            used.append(s["item"])
        seen_out[ident] = {"moves": s["moves"], "item": None if known[ident] else s["item"],
                           "ability": None if ability else s["ability"], "nature": s["nature"], "evs": s["evs"],
                           "hp": float(mon.current_hp_fraction)}
    preview = view.teampreview_opponent_team[:6]
    taken = set(line_up(view).values())
    unseen = [r for r in range(len(preview)) if r not in taken]
    contexts = opponent_contexts(belief, view)
    hidden = []
    for r in rng.sample(unseen, min(max(0, 4 - len(seen)), len(unseen))):
        s = belief.sample_set(preview[r].species, context=contexts[r] or None, rng=rng, avoid_items=used)
        if s is None:
            continue
        if s["item"]:
            used.append(s["item"])
        hidden.append({"species": s["species"], "moves": s["moves"], "item": s["item"], "ability": s["ability"],
                       "nature": s["nature"], "evs": s["evs"]})
    return {"seen": seen_out, "hidden": hidden}
