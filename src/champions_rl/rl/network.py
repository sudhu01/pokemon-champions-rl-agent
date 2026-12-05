"""Battle model: a transformer actor with autoregressive slot heads and an asymmetric critic.

Inputs are the arrays from `ObsEncoder.encode_batch` plus the per-action features from
`rl.features`:

    mon_ids [B, 10, 7], mon_feats [B, 10, F], field [B, G]        actor observation
    opp_exact_ids [B, 4, 7], opp_exact_feats [B, 4, F]             critic only
    action_feats [B, 2, 27, A]                                     per (slot, action)
    prev_a1, prev_a2 [B]                                           our previous slot actions

Each Pokémon row becomes one token: species (learned embedding + static base stats and
types), item, ability, its four moves (learned embedding + static move data + PP,
disabled, known), and the row's battle-state features. A field token joins them and a
small transformer mixes everything. Move tokens carry four flags: PP, disabled, revealed,
and the belief's probability that the move is there (see encoder.py).

Actor. Slot 1's 27 logits come from a query built from slot 1's token and the global
token, scored against one vector per action: the move used (its move token), what it
is aimed at (foe in slot a / foe in slot b / our ally, looked up through the slot
features, or the bench Pokémon for a switch), the Mega flag and the action features.
Slot 2 is scored the same way, with slot 1's chosen action added to its query, so the
joint policy is P(a1) P(a2 | a1). The env's `joint_mask2` gives slot 2's mask.

Critic. A separate transformer over the actor's 10 rows plus the opponent's four as
their own request describes them (exact HP, items, moves). It is only used for
training, so seeing hidden information there is fine (asymmetric actor-critic).
`critic_view="actor"` gives it the actor's observation only (for comparison), and
`critic_d_model` / `critic_layers` size it apart from the actor (its feed-forward width
scales with it). The critic's parameters are `critic_parameters()`.

Memory (`cfg.memory` > 0). A GRU runs over one side's decisions in a battle, in order.
Its input at each decision is the actor torso's summary of the current observation
(global token, mean row token) plus embeddings of our two previous slot actions
(`NO_ACTION` at the first decision). Its output is added to the global token the slot
queries read, so the policy can use what happened earlier: who moved first, what a foe
did last turn, what we tried. The output projection starts at zero, so a fresh network
behaves like a memoryless one until the memory proves useful.

Acting steps the GRU one decision at a time (`memory_step`, state kept per battle by
`TorchPolicy`); training replays whole trajectories (`sequence_memory`, `lengths` =
decisions per trajectory, concatenated in order). Both use the same `nn.GRU`, so the
states match. The critic stays memoryless: it sees the exact state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from champions_rl.env.actions import N_MOVE_ACTIONS, N_SLOT_ACTIONS
from champions_rl.env.encoder import (
    ACTOR_ROWS,
    FIELD_FEATURES,
    F_MOVE_DISABLED,
    F_MOVE_KNOWN,
    F_MOVE_PP,
    F_MOVE_PROB,
    F_SLOT,
    ID_COLS,
    MON_FEATURES,
    STATE_ROWS,
)
from champions_rl.env.vocab import MOVE_FEATURES, SPECIES_FEATURES, Vocab, build_static_tables
from champions_rl.rl.features import ACTION_FEATURES

NEG = -1e9  # logit for illegal actions (finite, so masked entropy terms stay 0, not NaN)
NO_ACTION = N_SLOT_ACTIONS  # "previous action" at a trajectory's first decision

# Which move / target vector each of the 27 slot actions uses (see env/actions.py).
#   objects: move slots 0-3, then switch, switch, pass
#   targets: foe a, foe b, ally, bench 1, bench 2, nothing
_ACT_OBJ = torch.tensor([a // 6 for a in range(N_MOVE_ACTIONS)] + [4, 5, 6])
_ACT_TGT = torch.tensor([(a % 6) // 2 for a in range(N_MOVE_ACTIONS)] + [3, 4, 5])
_ACT_MEGA = torch.tensor([float(a % 2) for a in range(N_MOVE_ACTIONS)] + [0.0, 0.0, 0.0])

ACTOR_GROUPS = torch.tensor([0] * 4 + [1] * 6)  # own rows, opponent rows
CRITIC_GROUPS = torch.tensor([0] * 4 + [1] * 6 + [2] * (STATE_ROWS - 4))  # + opponent's exact rows


@dataclass
class NetConfig:
    # Sized for CPU training; scale d_model / d_ff / head_hidden up on a GPU.
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    species_dim: int = 32
    item_dim: int = 16
    ability_dim: int = 16
    move_dim: int = 32
    move_hidden: int = 32
    head_hidden: int = 64
    memory: int = 64  # GRU state size (0: memoryless policy)
    prev_action_dim: int = 16
    shared_rare_moves: bool = False  # rare moves share one learned embedding (see BattleNet.set_rare_moves)
    critic_d_model: int = 0  # critic width (0: d_model)
    critic_layers: int = 0  # critic transformer layers (0: n_layers)
    critic_view: str = "full"  # "full": + the opponent's exact rows; "actor": the actor's observation only

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def critic(self) -> "NetConfig":
        """The config the critic torso is built with."""
        d = self.critic_d_model or self.d_model
        return replace(self, d_model=d, n_layers=self.critic_layers or self.n_layers,
                       d_ff=self.d_ff * d // self.d_model)


class RowEncoder(nn.Module):
    """ids [B, R, 7] + feats [B, R, F] -> tokens [B, R, d] and move tokens [B, R, 4, MH]."""

    def __init__(self, cfg: NetConfig, sizes: Dict[str, int], species_table: Tensor, move_table: Tensor,
                 n_groups: int):
        super().__init__()
        self.register_buffer("species_table", species_table, persistent=False)
        self.register_buffer("move_table", move_table, persistent=False)
        self.species_emb = nn.Embedding(sizes["species"], cfg.species_dim)
        self.species_proj = nn.Linear(SPECIES_FEATURES, cfg.species_dim)
        self.item_emb = nn.Embedding(sizes["items"], cfg.item_dim)
        self.ability_emb = nn.Embedding(sizes["abilities"], cfg.ability_dim)
        self.shared_rare = cfg.shared_rare_moves
        if self.shared_rare:  # row sizes["moves"] is the shared one; set_rare_moves fills the map
            self.register_buffer("move_row", torch.arange(sizes["moves"]))
        self.move_emb = nn.Embedding(sizes["moves"] + int(self.shared_rare), cfg.move_dim)
        self.move_proj = nn.Linear(MOVE_FEATURES, cfg.move_dim)
        self.move_mlp = nn.Sequential(nn.Linear(cfg.move_dim + 4, cfg.move_hidden), nn.ReLU())
        width = cfg.species_dim + cfg.item_dim + cfg.ability_dim + cfg.move_hidden + MON_FEATURES
        self.row_mlp = nn.Sequential(nn.Linear(width, cfg.d_model), nn.ReLU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.group_emb = nn.Embedding(n_groups, cfg.d_model)

    def forward(self, ids: Tensor, feats: Tensor, groups: Tensor) -> Tuple[Tensor, Tensor]:
        ids = ids.long()
        sp = ids[..., 0]
        species = self.species_emb(sp) + self.species_proj(self.species_table[sp])
        item = self.item_emb(ids[..., 1])
        ability = self.ability_emb(ids[..., 2])
        mv = ids[..., 3:ID_COLS]
        mtok = self.move_emb(self.move_row[mv] if self.shared_rare else mv) + self.move_proj(self.move_table[mv])
        mflags = torch.stack((feats[..., F_MOVE_PP:F_MOVE_PP + 4], feats[..., F_MOVE_DISABLED:F_MOVE_DISABLED + 4],
                              feats[..., F_MOVE_KNOWN:F_MOVE_KNOWN + 4], feats[..., F_MOVE_PROB:F_MOVE_PROB + 4]),
                             dim=-1)
        move_h = self.move_mlp(torch.cat((mtok, mflags), dim=-1)) * (mv > 0).unsqueeze(-1).float()
        row = self.row_mlp(torch.cat((species, item, ability, move_h.sum(dim=2), feats), dim=-1))
        return row + self.group_emb(groups.to(ids.device)), move_h


class Torso(nn.Module):
    """Rows + field -> per-row tokens [B, R, d], global token [B, d], move tokens."""

    def __init__(self, cfg: NetConfig, sizes: Dict[str, int], species_table: Tensor, move_table: Tensor,
                 n_groups: int):
        super().__init__()
        self.rows = RowEncoder(cfg, sizes, species_table, move_table, n_groups)
        self.field = nn.Sequential(nn.Linear(FIELD_FEATURES, cfg.d_model), nn.ReLU(),
                                   nn.Linear(cfg.d_model, cfg.d_model))
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, ids: Tensor, feats: Tensor, field: Tensor, groups: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        rows, move_h = self.rows(ids, feats, groups)
        x = torch.cat((rows, self.field(field).unsqueeze(1)), dim=1)
        x = self.norm(self.mixer(x))
        return x[:, :-1], x[:, -1], move_h


@dataclass
class ActorContext:
    tokens: Tensor  # [B, 10, d]
    glob: Tensor  # [B, d]
    move_h: Tensor  # [B, 10, 4, MH]
    targets: Tensor  # [B, 2 slots, 6, d]: foe a, foe b, ally, bench 1, bench 2, zero
    action_feats: Tensor  # [B, 2, 27, A]


class BattleNet(nn.Module):
    def __init__(self, vocab: Vocab, cfg: Optional[NetConfig] = None,
                 static_tables: Optional[Dict[str, np.ndarray]] = None):
        super().__init__()
        self.cfg = cfg = cfg or NetConfig()
        self.vocab_fingerprint = vocab.fingerprint
        tables = static_tables if static_tables is not None else build_static_tables(vocab)
        species_table = torch.from_numpy(tables["species"])
        move_table = torch.from_numpy(tables["moves"])
        sizes = vocab.sizes
        d, h, mh = cfg.d_model, cfg.head_hidden, cfg.move_hidden
        self.actor_torso = Torso(cfg, sizes, species_table, move_table, n_groups=2)
        if cfg.critic_view not in ("full", "actor"):
            raise ValueError(f"critic_view must be 'full' or 'actor', not {cfg.critic_view!r}")
        critic_cfg = cfg.critic()
        self.critic_torso = Torso(critic_cfg, sizes, species_table, move_table, n_groups=3)

        # Actor heads.
        self.slot_emb = nn.Embedding(2, d)
        self.query = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.prev = nn.Linear(h, d)  # slot 1's chosen action -> slot 2's query
        self.special_obj = nn.Parameter(torch.randn(3, mh) * 0.1)  # switch, switch, pass
        self.p_query = nn.Linear(d, h)
        self.p_obj = nn.Linear(mh, h, bias=False)
        self.p_tgt = nn.Linear(d, h, bias=False)
        self.p_feat = nn.Linear(ACTION_FEATURES + 1, h, bias=False)
        self.score = nn.Sequential(nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        nn.init.zeros_(self.score[-1].weight)  # start close to uniform over legal actions
        nn.init.zeros_(self.score[-1].bias)

        # Memory.
        if cfg.memory:
            self.prev_emb = nn.Embedding(2 * (N_SLOT_ACTIONS + 1), cfg.prev_action_dim)
            self.mem_in = nn.Sequential(nn.Linear(2 * d + 2 * cfg.prev_action_dim, d), nn.ReLU())
            self.gru = nn.GRU(d, cfg.memory, batch_first=True)
            self.mem_out = nn.Linear(cfg.memory, d)
            nn.init.zeros_(self.mem_out.weight)
            nn.init.zeros_(self.mem_out.bias)

        # Critic head.
        dc = critic_cfg.d_model
        self.value_head = nn.Sequential(nn.Linear(2 * dc, dc), nn.ReLU(), nn.Linear(dc, 1))

        self.register_buffer("act_obj_onehot", nn.functional.one_hot(_ACT_OBJ, 7).float(), persistent=False)
        self.register_buffer("act_tgt_onehot", nn.functional.one_hot(_ACT_TGT, 6).float(), persistent=False)
        self.register_buffer("act_mega", _ACT_MEGA.clone(), persistent=False)
        self.register_buffer("actor_groups", ACTOR_GROUPS.clone(), persistent=False)
        self.register_buffer("critic_groups", CRITIC_GROUPS.clone(), persistent=False)

    # --- actor ------------------------------------------------------------------------

    def actor_context(self, obs: Dict[str, Tensor]) -> ActorContext:
        tokens, glob, move_h = self.actor_torso(obs["mon_ids"], obs["mon_feats"], obs["field"], self.actor_groups)
        feats = obs["mon_feats"]
        opp = tokens[:, 4:ACTOR_ROWS]
        foe_a = (feats[:, 4:ACTOR_ROWS, F_SLOT].unsqueeze(-1) * opp).sum(dim=1)
        foe_b = (feats[:, 4:ACTOR_ROWS, F_SLOT + 1].unsqueeze(-1) * opp).sum(dim=1)
        zero = torch.zeros_like(foe_a)
        per_slot = []
        for s in range(2):
            per_slot.append(torch.stack((foe_a, foe_b, tokens[:, 1 - s], tokens[:, 2], tokens[:, 3], zero), dim=1))
        return ActorContext(tokens, glob, move_h, torch.stack(per_slot, dim=1), obs["action_feats"])

    # --- memory -----------------------------------------------------------------------

    def memory_input(self, ctx: ActorContext, prev_a1: Tensor, prev_a2: Tensor) -> Tensor:
        prev = torch.cat((self.prev_emb(prev_a1.long()), self.prev_emb(prev_a2.long() + N_SLOT_ACTIONS + 1)), dim=-1)
        return self.mem_in(torch.cat((ctx.glob, ctx.tokens.mean(dim=1), prev), dim=-1))

    def memory_step(self, x: Tensor, h: Tensor) -> Tensor:
        """One decision for B independent battles: x [B, d], h [B, M] -> new state [B, M]."""
        out, _ = self.gru(x.unsqueeze(1), h.unsqueeze(0).contiguous())
        return out[:, 0]

    def sequence_memory(self, x: Tensor, lengths: Tensor) -> Tensor:
        """States [B, M] for trajectories concatenated in x [B, d] (each starting from zero)."""
        lens = lengths.tolist()
        padded = nn.utils.rnn.pad_sequence(torch.split(x, lens), batch_first=True)
        out, _ = self.gru(padded)  # causal: the padding after a trajectory doesn't reach it
        valid = torch.arange(padded.shape[1], device=x.device).unsqueeze(0) < lengths.to(x.device).unsqueeze(1)
        return out[valid]  # row-major, so trajectory by trajectory, in order

    def with_memory(self, ctx: ActorContext, h: Tensor) -> ActorContext:
        return ActorContext(ctx.tokens, ctx.glob + self.mem_out(h), ctx.move_h, ctx.targets, ctx.action_feats)

    def set_rare_moves(self, move_ids: Sequence[int]) -> None:
        """Map these move ids to one shared learned embedding (needs cfg.shared_rare_moves).
        A move seen a handful of times in training has an embedding that is mostly noise;
        sharing one makes the network read a rare move through its static data (type,
        power, accuracy, priority, target, flags) instead. The map is a saved buffer."""
        ids = torch.as_tensor(list(move_ids), dtype=torch.long)
        for module in self.modules():
            if isinstance(module, RowEncoder) and module.shared_rare:
                module.move_row.copy_(torch.arange(len(module.move_row)))
                if len(ids):
                    module.move_row[ids] = len(module.move_row)

    def initial_state(self, n: int, device: Optional[torch.device] = None) -> Tensor:
        return torch.zeros(n, self.cfg.memory, device=device)

    def slot_logits(self, ctx: ActorContext, slot: int, mask: Tensor,
                    prev_hidden: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Masked logits [B, 27] for one slot and the per-action hidden vectors [B, 27, H]."""
        B = ctx.glob.shape[0]
        q = self.query(torch.cat((ctx.tokens[:, slot], ctx.glob), dim=-1)) + self.slot_emb.weight[slot]
        if prev_hidden is not None:
            q = q + self.prev(prev_hidden)
        # Project the 7 objects and 6 targets first, then spread them over the 27 actions.
        objects = torch.cat((ctx.move_h[:, slot], self.special_obj.unsqueeze(0).expand(B, -1, -1)), dim=1)
        obj = torch.einsum("ak,bkh->bah", self.act_obj_onehot, self.p_obj(objects))  # [B, 27, H]
        tgt = torch.einsum("ak,bkh->bah", self.act_tgt_onehot, self.p_tgt(ctx.targets[:, slot]))
        feat = torch.cat((ctx.action_feats[:, slot], self.act_mega.expand(B, -1).unsqueeze(-1)), dim=-1)
        hidden = self.p_query(q).unsqueeze(1) + obj + tgt + self.p_feat(feat)
        logits = self.score(hidden).squeeze(-1)
        return logits.masked_fill(~mask, NEG), hidden

    def evaluate_actions(self, obs: Dict[str, Tensor], a1: Tensor, a2: Tensor, mask1: Tensor,
                         mask2: Tensor, lengths: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """log P(a1, a2) and the entropy of P(a1) plus that of P(. | a1), for stored actions.

        With memory, `obs` must hold whole trajectories in order and `lengths` their sizes."""
        ctx = self.actor_context(obs)
        if self.cfg.memory:
            if lengths is None:
                raise ValueError("a network with memory needs trajectory lengths")
            x = self.memory_input(ctx, obs["prev_a1"], obs["prev_a2"])
            ctx = self.with_memory(ctx, self.sequence_memory(x, lengths))
        l1, h1 = self.slot_logits(ctx, 0, mask1)
        rows = torch.arange(a1.shape[0], device=a1.device)
        l2, _ = self.slot_logits(ctx, 1, mask2, h1[rows, a1])
        lp1, lp2 = torch.log_softmax(l1, -1), torch.log_softmax(l2, -1)
        logp = lp1[rows, a1] + lp2[rows, a2]
        entropy = -(lp1.exp() * lp1).sum(-1) - (lp2.exp() * lp2).sum(-1)
        return logp, entropy

    # --- critic -----------------------------------------------------------------------

    def value(self, obs: Dict[str, Tensor]) -> Tensor:
        if self.cfg.critic_view == "actor":
            ids, feats, groups = obs["mon_ids"], obs["mon_feats"], self.actor_groups
        else:
            ids = torch.cat((obs["mon_ids"], obs["opp_exact_ids"]), dim=1)
            feats = torch.cat((obs["mon_feats"], obs["opp_exact_feats"]), dim=1)
            groups = self.critic_groups
        tokens, glob, _ = self.critic_torso(ids, feats, obs["field"], groups)
        return self.value_head(torch.cat((glob, tokens.mean(dim=1)), dim=-1)).squeeze(-1)

    def critic_parameters(self) -> List[nn.Parameter]:
        """Everything `value` uses; no actor parameter is among them."""
        return list(self.critic_torso.parameters()) + list(self.value_head.parameters())


ACTOR_KEYS = ("mon_ids", "mon_feats", "field", "action_feats")
CRITIC_KEYS = ACTOR_KEYS + ("opp_exact_ids", "opp_exact_feats")
MEMORY_KEYS = ("prev_a1", "prev_a2")
N_ACTIONS = N_SLOT_ACTIONS
