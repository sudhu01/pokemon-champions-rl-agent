"""Search distillation (expert iteration): train the battle model to play like the search.

`scripts/gen_search_data.py` plays battles with `SearchPolicy(record=True)` on both sides
and writes shards of whole trajectories (one side's decisions in one battle, in order).
Each step holds the observation (with the critic's rows), the masks, up to C candidate
joint actions with their search scores (`cand_score`: what the search picks by;
`cand_value`: expected value against the opponent model), and the action played.

`scripts/distill.py` trains on them:
  * policy: cross-entropy between the search's target pi = softmax(score / temp) over the
    candidates and the network's joint log-probabilities log P(a1) + log P(a2 | a1) of the
    same candidates. The log-probabilities are over the whole action space, so mass also
    moves off actions the search didn't consider (as AlphaZero's visit counts do);
    `renorm` normalises over the candidates instead;
  * anchor: KL(base || net) on slot 1 and on slot 2 given the played slot-1 action, to the
    network the data came from, so a small dataset doesn't pull the policy far;
  * value: regression to (1 - mix) * outcome + mix * the search's value of the action
    played (outcome only where the search had nothing to choose).
Minibatches are whole trajectories, so the memory replays each battle from the start.
"""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from champions_rl.env.actions import joint_mask2
from champions_rl.rl.network import CRITIC_KEYS, MEMORY_KEYS, NEG, BattleNet, NetConfig

STEP_KEYS = CRITIC_KEYS + MEMORY_KEYS + ("mask1", "mask2_raw", "exclusive", "mask2", "a1", "a2", "cand",
                                        "cand_score", "cand_value", "n_cand", "played", "target", "turn")


# --- student network ---------------------------------------------------------------------


def parse_net_overrides(items: Sequence[str]) -> Dict[str, object]:
    """["d_model=128", "n_layers=4", ...] -> NetConfig field values, typed by the field."""
    types = {f.name: f.type for f in fields(NetConfig)}
    out: Dict[str, object] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or key not in types:
            raise ValueError(f"bad --net override {item!r} (fields: {', '.join(types)})")
        t = types[key] if isinstance(types[key], str) else types[key].__name__
        if t == "bool":
            if raw.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{key} needs true/false, got {raw!r}")
            out[key] = raw.lower() in ("true", "1")
        else:
            out[key] = {"int": int, "float": float}.get(t, str)(raw)
    return out


def make_student(base: BattleNet, vocab, overrides: Dict[str, object]) -> BattleNet:
    """A freshly initialised network with the base's config plus `overrides`, on the same
    vocabulary, with the base's rare-move map copied (the `move_row` buffers), since with
    `shared_rare_moves` that map comes from the training set's move frequencies."""
    cfg = replace(base.cfg, **overrides)
    student = BattleNet(vocab, cfg)
    sd, base_sd = student.state_dict(), base.state_dict()
    for key, value in base_sd.items():
        if key.endswith("move_row") and key in sd and sd[key].shape == value.shape:
            sd[key].copy_(value)
    return student


# --- shards -----------------------------------------------------------------------------


def write_shard(path: Path, trajectories: Sequence[Tuple[List[Dict[str, np.ndarray]], float]],
                meta: Dict) -> None:
    """trajectories: (steps, final reward) per side per battle."""
    steps = [s for t, _ in trajectories for s in t]
    out = {k: np.stack([s[k] for s in steps]) for k in STEP_KEYS}
    out["lengths"] = np.array([len(t) for t, _ in trajectories], dtype=np.int64)
    out["reward"] = np.array([r for _, r in trajectories], dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_shards(paths: Sequence[Path]) -> Dict[str, np.ndarray]:
    parts = [dict(np.load(p)) for p in paths]
    if not parts:
        raise ValueError("no shards")
    # Shards generated with different k have different candidate widths: pad the narrower ones
    # the way the generator fills unused slots (action 0, NaN scores; `n_cand` marks them invalid).
    width = max(p["cand"].shape[1] for p in parts)
    for p in parts:
        pad = width - p["cand"].shape[1]
        if pad:
            p["cand"] = np.pad(p["cand"], ((0, 0), (0, pad), (0, 0)))
            for k in ("cand_score", "cand_value"):
                p[k] = np.pad(p[k], ((0, 0), (0, pad)), constant_values=np.nan)
    data ={k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return data


def select_trajectories(data: Dict[str, np.ndarray], which: np.ndarray) -> Dict[str, np.ndarray]:
    """The trajectories with indices `which`, in that order."""
    lengths = data["lengths"]
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    idx = np.concatenate([np.arange(starts[t], starts[t] + lengths[t]) for t in which])
    out = {k: v[idx] for k, v in data.items() if k not in ("lengths", "reward")}
    out["lengths"], out["reward"] = lengths[which], data["reward"][which]
    return out


def prepare(data: Dict[str, np.ndarray], gamma: float = 0.99) -> Dict[str, np.ndarray]:
    """Adds per-step targets: the candidates' slot-2 masks, discounted outcome, step weights."""
    lengths = data["lengths"]
    n, c = data["cand"].shape[:2]
    a1 = data["cand"][..., 0]
    data["cand_mask2"] = joint_mask2(np.repeat(data["mask2_raw"], c, axis=0), a1.reshape(-1),
                                     np.repeat(data["exclusive"], c)).reshape(n, c, -1)
    valid = np.arange(c)[None, :] < data["n_cand"][:, None]
    valid &= data["target"][:, None] & ~np.isnan(data["cand_score"])
    data["cand_valid"] = valid
    to_end = np.concatenate([np.arange(L - 1, -1, -1) for L in lengths])
    data["outcome"] = (np.repeat(data["reward"], lengths) * gamma ** to_end).astype(np.float32)
    return data


# --- losses -----------------------------------------------------------------------------


def _context(net: BattleNet, mb: Dict[str, torch.Tensor], lengths: torch.Tensor):
    ctx = net.actor_context(mb)
    if net.cfg.memory:
        x = net.memory_input(ctx, mb["prev_a1"], mb["prev_a2"])
        ctx = net.with_memory(ctx, net.sequence_memory(x, lengths))
    return ctx


def _rows(ctx, rows: torch.Tensor):
    from champions_rl.rl.network import ActorContext
    return ActorContext(ctx.tokens[rows], ctx.glob[rows], ctx.move_h[rows], ctx.targets[rows], ctx.action_feats[rows])


def policy_outputs(net: BattleNet, mb: Dict[str, torch.Tensor], lengths: torch.Tensor
                   ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(candidate joint log-probs [B, C], slot-1 log-probs [B, 27], slot-2 log-probs given
    the played a1 [B, 27])."""
    ctx = _context(net, mb, lengths)
    l1, h1 = net.slot_logits(ctx, 0, mb["mask1"])
    lp1 = torch.log_softmax(l1, -1)
    B, C = mb["cand"].shape[:2]
    cand_a1, cand_a2 = mb["cand"][..., 0], mb["cand"][..., 1]
    rows = torch.arange(B, device=mb["cand"].device).repeat_interleave(C)
    m2 = mb["cand_mask2"].reshape(B * C, -1)
    m2 = torch.where(m2.any(-1, keepdim=True), m2, torch.ones_like(m2))  # padding rows: keep finite
    l2, _ = net.slot_logits(_rows(ctx, rows), 1, m2, h1[rows, cand_a1.reshape(-1)])
    lp2 = torch.log_softmax(l2, -1).reshape(B, C, -1)
    cand_logp = lp1.gather(1, cand_a1) + lp2.gather(2, cand_a2.unsqueeze(-1)).squeeze(-1)
    r = torch.arange(B, device=mb["cand"].device)
    l2p, _ = net.slot_logits(ctx, 1, mb["mask2"], h1[r, mb["a1"]])
    return cand_logp, lp1, torch.log_softmax(l2p, -1)


def search_target(score: torch.Tensor, valid: torch.Tensor, temp: float) -> torch.Tensor:
    """softmax(score / temp) over valid candidates ([B, C]; rows with none valid are 0)."""
    s = torch.where(valid, score / max(temp, 1e-6), torch.full_like(score, -1e9))
    p = torch.softmax(s, -1) * valid
    return p / p.sum(-1, keepdim=True).clamp_min(1e-12)


def masked_kl(lp_base: torch.Tensor, lp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(base || net) per row over legal actions."""
    p = lp_base.exp() * mask
    return (p * (lp_base - lp)).masked_fill(~mask, 0.0).sum(-1)


def explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    var = float(np.var(target))
    return float("nan") if var == 0 else 1.0 - float(np.var(target - pred)) / var


TENSOR_KEYS = CRITIC_KEYS + MEMORY_KEYS + ("mask1", "mask2", "a1", "cand", "cand_mask2", "cand_valid",
                                           "cand_score", "cand_value", "played", "target", "outcome")


def to_torch(data: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    out = {k: torch.from_numpy(np.ascontiguousarray(data[k])) for k in TENSOR_KEYS}
    for k in ("a1", "cand", "played"):
        out[k] = out[k].long()
    out["cand_score"] = torch.nan_to_num(out["cand_score"], nan=-10.0)
    return out


def value_target(mb: Dict[str, torch.Tensor], mix: float) -> torch.Tensor:
    played_value = mb["cand_value"].gather(1, mb["played"].unsqueeze(1)).squeeze(1)
    has = mb["target"] & ~torch.isnan(played_value)
    search_v = torch.where(has, played_value, mb["outcome"])
    return (1 - mix) * mb["outcome"] + mix * search_v


def losses(net: BattleNet, base: Optional[BattleNet], mb: Dict[str, torch.Tensor], lengths: torch.Tensor,
           temp: float, renorm: bool, value_mix: float, target: str = "search", min_gap: float = 0.0,
           anchor: bool = True) -> Dict[str, torch.Tensor]:
    """target "search": softmax(score / temp) over the candidates; "prior": the starting
    network's candidate probabilities times exp(score / temp) (where the search's scores
    are near-tied the target stays at the prior's ranking). min_gap > 0 keeps only steps
    whose best candidate beats the second by at least that much."""
    cand_logp, lp1, lp2 = policy_outputs(net, mb, lengths)
    valid = mb["cand_valid"]
    base_out = None
    if base is not None and (anchor or target == "prior"):
        with torch.no_grad():
            base_out = policy_outputs(base, mb, lengths)
    if target == "prior":
        if base_out is None:
            raise ValueError("the prior target needs the starting network")
        logits = base_out[0] + mb["cand_score"] / max(temp, 1e-6)
        pi = torch.softmax(logits.masked_fill(~valid, -1e18), -1) * valid
        pi = pi / pi.sum(-1, keepdim=True).clamp_min(1e-12)
    else:
        pi = search_target(mb["cand_score"], valid, temp)
    logq = cand_logp
    if renorm:
        logq = torch.log_softmax(cand_logp.masked_fill(~valid, NEG), -1)
    has = valid.any(-1)
    if min_gap > 0:
        top2 = mb["cand_score"].masked_fill(~valid, -1e9).topk(2, dim=-1).values
        has = has & (top2[:, 0] - top2[:, 1] >= min_gap)
    ce_rows = -(pi * logq.masked_fill(~valid, 0.0)).sum(-1)
    policy_loss = ce_rows[has].mean() if has.any() else ce_rows.sum() * 0
    out = {"policy_loss": policy_loss}
    # Agreement: the network's most likely candidate vs the search's best one.
    has_any = valid.any(-1)
    best = mb["cand_score"].masked_fill(~valid, -1e9).argmax(-1)
    out["agree"] = (cand_logp.masked_fill(~valid, -1e18).argmax(-1) == best)[has_any].float().mean()
    if base_out is not None:
        _, b1, b2 = base_out
        kl = masked_kl(b1, lp1, mb["mask1"]) + masked_kl(b2, lp2, mb["mask2"])
        out["anchor_kl"] = kl.mean()
    out["entropy"] = -(lp1.exp() * lp1).sum(-1).mean()
    value = net.value(mb)
    out["value_loss"] = 0.5 * (value - value_target(mb, value_mix)).pow(2).mean()
    out["value"] = value.detach()
    return out
