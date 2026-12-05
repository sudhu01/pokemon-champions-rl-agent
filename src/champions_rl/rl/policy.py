"""Running a `BattleNet` on env decisions: encode, featurize, sample slot 1 then slot 2.

`TorchPolicy` is a batched env policy (`List[Decision] -> List[Action]`), so it plugs into
`run_policies` and `champions_rl.eval.evaluate` like the baselines. `act` also returns
everything PPO stores for a step (observation, masks, actions, log-probability).

For a network with memory the policy keeps each (battle, side)'s GRU state and previous
actions between calls, so every decision must reach `act` exactly once and in order
(the env asks once per decision). `forget(battle_id)` drops a finished battle's state;
states not used for `STALE_CALLS` calls are dropped too, for callers that never say a
battle has ended.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from champions_rl.env.actions import Kind, joint_mask2
from champions_rl.env.encoder import ObsEncoder
from champions_rl.env.selfplay import Action, Decision
from champions_rl.rl.features import ActionFeaturizer
from champions_rl.rl.network import ACTOR_KEYS, NO_ACTION, BattleNet

STALE_CALLS = 5000


@dataclass
class ActOutput:
    actions: List[Action]
    obs: Dict[str, np.ndarray]
    mask1: np.ndarray  # bool [n, 27]
    mask2: np.ndarray  # bool [n, 27], slot 2's mask given the sampled a1
    a1: np.ndarray
    a2: np.ndarray
    logp: np.ndarray  # log P(a1, a2) under the acting policy
    prev_a1: np.ndarray  # previous slot actions the memory saw (NO_ACTION at the first decision)
    prev_a2: np.ndarray

    def step(self, j: int) -> Dict[str, np.ndarray]:
        """Everything PPO stores for decision j (see ppo.STEP_KEYS)."""
        out = {k: v[j] for k, v in self.obs.items()}
        out.update(mask1=self.mask1[j], mask2=self.mask2[j], a1=self.a1[j], a2=self.a2[j], logp=self.logp[j],
                   prev_a1=self.prev_a1[j], prev_a2=self.prev_a2[j])
        return out


def to_tensors(obs: Dict[str, np.ndarray], keys: Sequence[str], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(obs[k]).to(device) for k in keys}


class TorchPolicy:
    """greedy=True picks the most likely action in each slot (evaluation); otherwise it
    samples from the policy with its own seeded generator."""

    def __init__(self, net: BattleNet, encoder: Optional[ObsEncoder] = None,
                 featurizer: Optional[ActionFeaturizer] = None, greedy: bool = False, seed: int = 0,
                 device: str = "cpu"):
        self.net = net
        self.encoder = encoder or ObsEncoder()
        self.featurizer = featurizer or ActionFeaturizer()
        self.greedy = greedy
        self.device = torch.device(device)
        self.generator = torch.Generator().manual_seed(seed)
        # (battle id, side) -> [GRU state, previous a1, previous a2, last call]
        self.memory: Dict[Tuple[str, str], list] = {}
        self.calls = 0

    def forget(self, battle_id: str) -> None:
        for side in ("p1", "p2"):
            self.memory.pop((battle_id, side), None)

    def reset(self) -> None:
        self.memory.clear()

    def observe(self, decisions: Sequence[Decision], critic: bool) -> Dict[str, np.ndarray]:
        obs = self.encoder.encode_batch(decisions, critic=critic)
        obs["action_feats"] = self.featurizer(decisions)
        return obs

    def _pick(self, logits: torch.Tensor) -> torch.Tensor:
        if self.greedy:
            return logits.argmax(dim=-1)
        probs = torch.softmax(logits.float().cpu(), dim=-1)
        return torch.multinomial(probs, 1, generator=self.generator).squeeze(-1).to(logits.device)

    @torch.no_grad()
    def act(self, decisions: Sequence[Decision], critic: bool = False) -> ActOutput:
        for d in decisions:
            if d.kind == Kind.TEAMPREVIEW or d.mask is None:
                raise ValueError("TorchPolicy plays move/switch decisions only; team preview is the env's")
        obs = self.observe(decisions, critic)
        mask1 = np.stack([d.mask.masks[0] for d in decisions])  # type: ignore[union-attr]
        mask2_raw = np.stack([d.mask.masks[1] for d in decisions])  # type: ignore[union-attr]
        exclusive = np.array([d.mask.pass_exclusive for d in decisions])  # type: ignore[union-attr]

        net = self.net
        n = len(decisions)
        ctx = net.actor_context(to_tensors(obs, ACTOR_KEYS, self.device))
        prev_a1 = np.full(n, NO_ACTION, dtype=np.int64)
        prev_a2 = np.full(n, NO_ACTION, dtype=np.int64)
        keys = [(d.battle_id, d.side) for d in decisions]
        if net.cfg.memory:
            self.calls += 1
            h = net.initial_state(n, self.device)
            for j, key in enumerate(keys):
                state = self.memory.get(key)
                if state is not None:
                    h[j], prev_a1[j], prev_a2[j] = state[0], state[1], state[2]
            x = net.memory_input(ctx, torch.from_numpy(prev_a1).to(self.device),
                                 torch.from_numpy(prev_a2).to(self.device))
            h = net.memory_step(x, h)
            ctx = net.with_memory(ctx, h)
        l1, h1 = net.slot_logits(ctx, 0, torch.from_numpy(mask1).to(self.device))
        a1 = self._pick(l1)
        a1_np = a1.cpu().numpy()
        mask2 = joint_mask2(mask2_raw, a1_np, exclusive)
        rows = torch.arange(len(decisions), device=self.device)
        l2, _ = net.slot_logits(ctx, 1, torch.from_numpy(mask2).to(self.device), h1[rows, a1])
        a2 = self._pick(l2)
        logp = torch.log_softmax(l1, -1)[rows, a1] + torch.log_softmax(l2, -1)[rows, a2]
        a2_np = a2.cpu().numpy()
        actions: List[Action] = [(int(x), int(y)) for x, y in zip(a1_np, a2_np)]
        if net.cfg.memory:
            for j, key in enumerate(keys):
                self.memory[key] = [h[j], int(a1_np[j]), int(a2_np[j]), self.calls]
            if self.calls % 500 == 0:
                cutoff = self.calls - STALE_CALLS
                for key in [k for k, v in self.memory.items() if v[3] < cutoff]:
                    del self.memory[key]
        return ActOutput(actions, obs, mask1, mask2, a1_np, a2_np, logp.cpu().numpy(), prev_a1, prev_a2)

    def __call__(self, decisions: Sequence[Decision]) -> List[Action]:
        if not decisions:
            return []
        return self.act(decisions).actions
