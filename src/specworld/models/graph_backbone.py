"""Cleavage-Aware 8-layer 2D Molecular Graph Transformer backbone g_psi(G)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from specworld.chemistry.graph_features import EDGE_FEAT_DIM, NODE_FEAT_DIM
from specworld.models.layers import (
    FP32LayerNorm,
    RMSNorm,
    SwiGLU,
    WorldModelConfig,
    mask_fill_value,
)


@dataclass(frozen=True)
class GraphBackboneOutput:
    """Outputs emitted per molecule by the 2D Graph Backbone g_psi(G)."""

    v_a: torch.Tensor
    e_ab: torch.Tensor
    z_graph: torch.Tensor


class _GraphTransformerLayer(nn.Module):
    """Graph attention block with SPD+edge bias, QK-Norm, SwiGLU, and sparse bond updates."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1024,
        d_edge: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.d_edge = int(d_edge)

        self.norm1 = FP32LayerNorm(d_model)
        self.norm2 = FP32LayerNorm(d_model)
        self.edge_norm = FP32LayerNorm(d_edge)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.edge_bias_proj = nn.Linear(d_edge, n_heads)

        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

        self.edge_node_norm = FP32LayerNorm(d_model)
        self.edge_node_proj = nn.Linear(d_model, d_edge, bias=False)
        self.edge_prev_proj = nn.Linear(d_edge, d_edge)
        self.edge_out_proj = nn.Linear(d_edge, d_edge)
        self.edge_drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        e_state: torch.Tensor,
        static_pair_bias: torch.Tensor,
        full_mask: torch.Tensor,
        u_idx: torch.Tensor,
        v_idx: torch.Tensor,
        bond_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_cnt, seq_len, _ = h.shape
        v_cnt = seq_len - 1
        e_cnt = e_state.shape[1]

        if e_cnt > 0 and v_cnt > 0:
            b_bias = self.edge_bias_proj(self.edge_norm(e_state))
            b_bias = torch.where(bond_mask.unsqueeze(-1), b_bias, 0.0)
            uv_flat = u_idx * v_cnt + v_idx
            vu_flat = v_idx * v_cnt + u_idx
            flat_pair = b_bias.new_zeros((g_cnt, v_cnt * v_cnt, self.n_heads))
            flat_pair = flat_pair.scatter_add(
                1,
                uv_flat.unsqueeze(-1).expand(-1, -1, self.n_heads),
                b_bias,
            )
            flat_pair = flat_pair.scatter_add(
                1,
                vu_flat.unsqueeze(-1).expand(-1, -1, self.n_heads),
                b_bias,
            )
            dyn_atom_bias = flat_pair.view(g_cnt, v_cnt, v_cnt, self.n_heads)
            cls_row = static_pair_bias[:, :1, :, :]
            cls_col = static_pair_bias[:, 1:, :1, :]
            atom_body = static_pair_bias[:, 1:, 1:, :] + dyn_atom_bias.to(
                dtype=static_pair_bias.dtype
            )
            total_bias = torch.cat([cls_row, torch.cat([cls_col, atom_body], dim=2)], dim=1)
        else:
            total_bias = static_pair_bias

        h_in = self.norm1(h)
        qkv = self.qkv_proj(h_in).view(g_cnt, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + total_bias.permute(0, 3, 1, 2).to(dtype=logits.dtype)
        logits = logits.masked_fill(~full_mask[:, None, None, :], mask_fill_value(logits.dtype))

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            attn = self.attn_drop(F.softmax(logits.float(), dim=-1))

        ctx = torch.matmul(attn.to(dtype=v.dtype), v)
        ctx = ctx.transpose(1, 2).contiguous().view(g_cnt, seq_len, self.d_model)
        h = h + self.res_drop(self.out_proj(ctx))
        h = torch.where(full_mask.unsqueeze(-1), h, 0.0)

        h = h + self.res_drop(self.ffn(self.norm2(h)))
        h = torch.where(full_mask.unsqueeze(-1), h, 0.0)

        if e_cnt > 0 and v_cnt > 0:
            atom_h = self.edge_node_norm(h[:, 1:, :])
            v_u = torch.gather(atom_h, 1, u_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
            v_v = torch.gather(atom_h, 1, v_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
            edge_msg = self.edge_node_proj(v_u + v_v) + self.edge_prev_proj(e_state)
            delta_e = self.edge_out_proj(F.gelu(edge_msg))
            e_next = e_state + self.edge_drop(delta_e)
            e_state = torch.where(bond_mask.unsqueeze(-1), e_next, 0.0)

        return h, e_state


class CleavageGraphBackbone(nn.Module):
    """8-layer Cleavage-Aware 2D Graph Transformer emitting v_a, e_ab, and z_graph."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_heads = int(cfg.n_heads)
        self.spd_max = int(cfg.spd_max)

        self.node_embedder = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)

        self.spd_emb = nn.Embedding(cfg.spd_max + 3, cfg.n_heads)
        self.static_edge_bias = nn.Sequential(
            nn.Linear(EDGE_FEAT_DIM, 64),
            nn.GELU(),
            nn.Linear(64, cfg.n_heads),
        )
        self.bond_init = nn.Sequential(
            nn.Linear(EDGE_FEAT_DIM, cfg.d_edge_graph),
            nn.GELU(),
            nn.Linear(cfg.d_edge_graph, cfg.d_edge_graph),
        )

        self.layers = nn.ModuleList(
            [
                _GraphTransformerLayer(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff_graph,
                    d_edge=cfg.d_edge_graph,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_graph_layers)
            ]
        )

        self.v_norm = FP32LayerNorm(cfg.d_model)
        self.e_out_proj = nn.Linear(cfg.d_edge_graph, cfg.d_model)
        self.e_norm = FP32LayerNorm(cfg.d_model)
        self.cls_norm = FP32LayerNorm(cfg.d_model)
        self.z_graph_proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(
        self,
        node_feats: torch.Tensor,
        node_mask: torch.Tensor,
        edge_feats: torch.Tensor,
        spd_mat: torch.Tensor,
        bond_index: torch.Tensor,
        bond_feats: torch.Tensor,
        bond_mask: torch.Tensor,
    ) -> GraphBackboneOutput:
        """Encode [G, V] molecular graphs strictly masking all padded atoms and bonds."""
        g_cnt, v_cnt, _ = node_feats.shape
        device = node_feats.device
        target_dtype = next(self.node_embedder.parameters()).dtype

        nf_safe = torch.where(
            node_mask.unsqueeze(-1),
            torch.nan_to_num(node_feats.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).to(dtype=target_dtype)
        pair_node_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
        ef_safe = torch.where(
            pair_node_mask.unsqueeze(-1),
            torch.nan_to_num(edge_feats.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).to(dtype=target_dtype)
        spd_safe = torch.where(
            pair_node_mask,
            spd_mat.clamp(0, self.spd_max),
            self.spd_max,
        )
        bf_safe = torch.where(
            bond_mask.unsqueeze(-1),
            torch.nan_to_num(bond_feats.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).to(dtype=target_dtype)
        bi_safe = torch.where(
            bond_mask.unsqueeze(-1),
            bond_index,
            0,
        ).clamp(0, max(v_cnt - 1, 0))
        u_idx = bi_safe[:, :, 0]
        v_idx = bi_safe[:, :, 1]

        h_atoms = torch.where(node_mask.unsqueeze(-1), self.node_embedder(nf_safe), 0.0)
        cls = self.cls_token.expand(g_cnt, 1, -1)
        h = torch.cat([cls, h_atoms], dim=1)
        full_mask = torch.cat(
            [torch.ones((g_cnt, 1), dtype=torch.bool, device=device), node_mask],
            dim=1,
        )

        full_spd = torch.full(
            (g_cnt, v_cnt + 1, v_cnt + 1),
            self.spd_max + 1,
            dtype=torch.int64,
            device=device,
        )
        full_spd[:, 0, 0] = self.spd_max + 2
        if v_cnt > 0:
            full_spd[:, 1:, 1:] = spd_safe
        static_bias = self.spd_emb(full_spd)

        if v_cnt > 0:
            atom_static_edge = torch.where(
                pair_node_mask.unsqueeze(-1),
                self.static_edge_bias(ef_safe),
                0.0,
            )
            zeros_row = atom_static_edge.new_zeros((g_cnt, 1, v_cnt + 1, self.n_heads))
            zeros_col = atom_static_edge.new_zeros((g_cnt, v_cnt, 1, self.n_heads))
            edge_full = torch.cat(
                [zeros_row, torch.cat([zeros_col, atom_static_edge], dim=2)],
                dim=1,
            )
            static_bias = static_bias + edge_full.to(dtype=static_bias.dtype)

        e_state = torch.where(bond_mask.unsqueeze(-1), self.bond_init(bf_safe), 0.0)

        for layer in self.layers:
            h, e_state = layer(
                h=h,
                e_state=e_state,
                static_pair_bias=static_bias,
                full_mask=full_mask,
                u_idx=u_idx,
                v_idx=v_idx,
                bond_mask=bond_mask,
            )

        v_a = torch.where(node_mask.unsqueeze(-1), self.v_norm(h[:, 1:, :]), 0.0)
        e_ab = torch.where(
            bond_mask.unsqueeze(-1),
            self.e_norm(self.e_out_proj(e_state)),
            0.0,
        )
        z_raw = self.z_graph_proj(self.cls_norm(h[:, 0, :]))
        with torch.amp.autocast(device_type=z_raw.device.type, enabled=False):
            z_graph = F.normalize(z_raw.float(), dim=-1)
        return GraphBackboneOutput(v_a=v_a, e_ab=e_ab, z_graph=z_graph)
