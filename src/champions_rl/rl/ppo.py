"""PPO pieces: trajectories, rewards with HP shaping, GAE, and the clipped update.

A trajectory is one side's decisions in one battle, in order. It ends when the battle
does, with reward +1 / -1 / 0 for a win / loss / tie. Optional shaping adds
coef * (gamma * phi(s') - phi(s)) between consecutive decisions, where phi is the HP
difference (`features.hp_potential`) and phi = 0 after the last decision. Being
potential-based, the shaping doesn't change which policy is optimal; it only gives
earlier credit. The trainer anneals coef to 0.

Values are recomputed with the current critic when a rollout is used, so GAE never
mixes value estimates from different networks. Steps from a battle that was still
running at the previous update keep the log-probabilities of the policy that took them,
so PPO's ratio stays relative to the policy that acted.

Minibatches are made of whole trajectories (shuffled, about `minibatch` steps each), so
a policy with memory can replay each battle from its first decision. The critic-only
passes have no memory and use plain shuffled steps.

Optimizer (`make_optimizer`). By default one Adam group over the whole network and one
gradient-norm clip over all of it, so a large actor gradient also shrinks the critic's
step. Setting `critic_lr` or `critic_max_grad_norm` splits it: the critic gets its own
group (learning rate `critic_lr`, else `lr`) and its own clip (`critic_max_grad_norm`,
else `max_grad_norm`), and the actor is clipped on its own.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from champions_rl.rl.features import hp_potential
from champions_rl.rl.network import CRITIC_KEYS, MEMORY_KEYS, BattleNet
from champions_rl.rl.policy import to_tensors

STEP_KEYS = CRITIC_KEYS + MEMORY_KEYS + ("mask1", "mask2", "a1", "a2", "logp")


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 1024
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.05  # stop the epoch loop early past this (0 disables)
    value_epochs: int = 0  # extra critic-only epochs after the PPO epochs (not cut by target_kl)
    critic_lr: float = 0.0  # > 0: the critic's own learning rate (splits the optimizer, see above)
    critic_max_grad_norm: float = 0.0  # > 0: the critic's own gradient clip (splits the optimizer)

    @property
    def split_critic(self) -> bool:
        return self.critic_lr > 0 or self.critic_max_grad_norm > 0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class Trajectory:
    steps: List[Dict[str, np.ndarray]] = field(default_factory=list)
    version: int = 0  # policy version of the first step
    reward: float = 0.0  # final outcome, set when the battle ends
    battle_id: str = ""

    def __len__(self) -> int:
        return len(self.steps)


def _param_groups(net: BattleNet, split: bool) -> List[List[torch.nn.Parameter]]:
    """[all parameters], or [actor parameters, critic parameters]."""
    if not split:
        return [list(net.parameters())]
    critic = net.critic_parameters()
    ids = {id(p) for p in critic}
    return [[p for p in net.parameters() if id(p) not in ids], critic]


def make_optimizer(net: BattleNet, cfg: PPOConfig, split: Any = None) -> torch.optim.Adam:
    """Adam with one group, or with an actor and a critic group (`cfg.split_critic`).
    `split` overrides the config's layout (used to read a checkpoint saved with the other)."""
    split = cfg.split_critic if split is None else split
    groups = _param_groups(net, split)
    if not split:
        return torch.optim.Adam(groups[0], lr=cfg.lr, eps=1e-5)
    return torch.optim.Adam([{"params": groups[0], "lr": cfg.lr, "name": "actor"},
                             {"params": groups[1], "lr": cfg.critic_lr or cfg.lr, "name": "critic"}], eps=1e-5)


def set_learning_rates(optimizer: torch.optim.Optimizer, cfg: PPOConfig) -> None:
    for group in optimizer.param_groups:
        group["lr"] = (cfg.critic_lr or cfg.lr) if group.get("name") == "critic" else cfg.lr


def load_optimizer(optimizer: torch.optim.Optimizer, state: Dict[str, Any], net: BattleNet, cfg: PPOConfig) -> None:
    """Load a saved optimizer state, also across a change of layout (critic split on or
    off): Adam's moments are moved over parameter by parameter."""
    if len(state["param_groups"]) == len(optimizer.param_groups):
        optimizer.load_state_dict(state)
        return
    saved = make_optimizer(net, cfg, split=len(state["param_groups"]) == 2)
    saved.load_state_dict(state)
    for p, s in saved.state.items():
        optimizer.state[p] = s


def clip_gradients(net: BattleNet, cfg: PPOConfig) -> None:
    groups = _param_groups(net, cfg.split_critic)
    norms = [cfg.max_grad_norm] if len(groups) == 1 else [cfg.max_grad_norm, cfg.critic_max_grad_norm or cfg.max_grad_norm]
    for params, norm in zip(groups, norms):
        torch.nn.utils.clip_grad_norm_(params, norm)


def collate(trajectories: Sequence[Trajectory]) -> Dict[str, np.ndarray]:
    """All steps of `trajectories`, in order, stacked per key, plus episode bookkeeping."""
    steps = [s for t in trajectories for s in t.steps]
    out = {k: np.stack([s[k] for s in steps]) for k in STEP_KEYS}
    lengths = np.array([len(t) for t in trajectories])
    out["lengths"] = lengths
    out["episode_end"] = np.zeros(len(steps), dtype=bool)
    out["episode_end"][np.cumsum(lengths) - 1] = True
    out["final_reward"] = np.repeat(np.array([t.reward for t in trajectories], dtype=np.float32), lengths)
    out["phi"] = hp_potential(out["mon_feats"]).astype(np.float32)
    return out


@torch.no_grad()
def values_of(net: BattleNet, data: Dict[str, np.ndarray], chunk: int = 2048) -> np.ndarray:
    out = []
    n = len(data["a1"])
    for i in range(0, n, chunk):
        part = {k: data[k][i:i + chunk] for k in CRITIC_KEYS}
        out.append(net.value(to_tensors(part, CRITIC_KEYS, torch.device("cpu"))).numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def rewards_of(data: Dict[str, np.ndarray], gamma: float, shaping: float) -> np.ndarray:
    end = data["episode_end"]
    phi = data["phi"]
    next_phi = np.where(end, 0.0, np.roll(phi, -1))
    rewards = np.where(end, data["final_reward"], 0.0)
    if shaping:
        rewards = rewards + shaping * (gamma * next_phi - phi)
    return rewards.astype(np.float32)


def gae(rewards: np.ndarray, values: np.ndarray, episode_end: np.ndarray, gamma: float,
        lam: float) -> np.ndarray:
    """Advantages for concatenated complete episodes (value after an episode's end = 0)."""
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        if episode_end[t]:
            next_value, last = 0.0, 0.0
        else:
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv


def trajectory_batches(lengths: np.ndarray, size: int, rng: np.random.Generator) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Shuffled minibatches of whole trajectories: (step indices, trajectory lengths), each
    about `size` steps (a batch closes once it reaches `size`)."""
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    batches, idx, lens, total = [], [], [], 0
    for t in rng.permutation(len(lengths)):
        idx.append(np.arange(starts[t], starts[t] + lengths[t]))
        lens.append(lengths[t])
        total += lengths[t]
        if total >= size:
            batches.append((np.concatenate(idx), np.array(lens)))
            idx, lens, total = [], [], 0
    if idx:
        batches.append((np.concatenate(idx), np.array(lens)))
    return batches


def ppo_update(net: BattleNet, optimizer: torch.optim.Optimizer, data: Dict[str, np.ndarray],
               advantages: np.ndarray, returns: np.ndarray, cfg: PPOConfig,
               rng: np.random.Generator) -> Dict[str, float]:
    """Clipped PPO over `data` for cfg.epochs epochs of shuffled trajectory minibatches."""
    n = len(advantages)
    lengths = data.get("lengths")
    if lengths is None:  # one trajectory per step: only valid for a memoryless network
        lengths = np.ones(n, dtype=np.int64)
    tensors = {k: torch.from_numpy(np.ascontiguousarray(data[k])) for k in STEP_KEYS}
    tensors["a1"] = tensors["a1"].long()
    tensors["a2"] = tensors["a2"].long()
    adv_all = torch.from_numpy(advantages)
    ret_all = torch.from_numpy(returns)
    stats: Dict[str, List[float]] = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac")}
    epochs_done = 0
    for _ in range(cfg.epochs):
        kls = []
        for idx_np, lens in trajectory_batches(lengths, cfg.minibatch, rng):
            if len(idx_np) < max(cfg.minibatch // 4, 2):
                continue  # a tiny tail batch only adds noise
            idx = torch.from_numpy(idx_np)
            mb = {k: v[idx] for k, v in tensors.items()}
            adv = adv_all[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            logp, entropy = net.evaluate_actions(mb, mb["a1"], mb["a2"], mb["mask1"], mb["mask2"],
                                                 torch.from_numpy(lens))
            value = net.value(mb)
            log_ratio = logp - mb["logp"]
            ratio = log_ratio.exp()
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            value_loss = 0.5 * (value - ret_all[idx]).pow(2).mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_gradients(net, cfg)
            optimizer.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
            kls.append(approx_kl)
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy.mean().item())
            stats["approx_kl"].append(approx_kl)
            stats["clipfrac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
        epochs_done += 1
        if cfg.target_kl and kls and float(np.mean(kls)) > cfg.target_kl:
            break
    # Extra critic-only passes. The critic has its own torso, so the value loss has no
    # gradient into the actor, and Adam skips parameters whose grad is None: the policy
    # (and so the KL the loop above controls) is untouched.
    value_extra: List[float] = []
    for _ in range(cfg.value_epochs):
        value_extra = []  # keep the last epoch's losses
        order = rng.permutation(n)
        for start in range(0, n, cfg.minibatch):
            idx = torch.from_numpy(order[start:start + cfg.minibatch])
            if len(idx) < max(cfg.minibatch // 4, 2):
                continue
            mb = {k: v[idx] for k, v in tensors.items()}
            value_loss = 0.5 * (net.value(mb) - ret_all[idx]).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            (cfg.vf_coef * value_loss).backward()
            clip_gradients(net, cfg)
            optimizer.step()
            value_extra.append(value_loss.item())
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
    out["epochs"] = epochs_done
    if value_extra:
        out["value_loss_extra"] = float(np.mean(value_extra))
    return out


def explained_variance(values: np.ndarray, returns: np.ndarray) -> float:
    var = float(np.var(returns))
    return float("nan") if var == 0 else 1.0 - float(np.var(returns - values)) / var
