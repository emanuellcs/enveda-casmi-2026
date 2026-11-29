"""Inter-Spectrum Set Fusion Transformer, quality pooling, and inverse prediction heads."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from specworld.models.layers import (
    FP32LayerNorm,
    RMSNorm,
    SwiGLU,
    WorldModelConfig,
    mask_fill_value,
)


@dataclass(frozen=True)
class SetFusionOutput:
    """Fused molecule-level latent and inverse prediction heads."""

    h_mol: torch.Tensor
    z_mol: torch.Tensor
    fp_logits: torch.Tensor
    aux_preds: torch.Tensor


class _SetFusionLayer(nn.Module):
    """Pre-LN self-attention layer over bag slots with spectrum-relation bias."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1280,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads

        self.norm1 = FP32LayerNorm(d_model)
        self.norm2 = FP32LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        slot_mask: torch.Tensor,
        rel_bias: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_slots, _ = x.shape
        x_in = self.norm1(x)
        qkv = self.qkv_proj(x_in).view(bsz, n_slots, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + rel_bias.to(dtype=logits.dtype)
        logits = logits.masked_fill(~slot_mask[:, None, None, :], mask_fill_value(logits.dtype))

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            attn = self.attn_drop(F.softmax(logits.float(), dim=-1))

        ctx = torch.matmul(attn.to(dtype=v.dtype), v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, n_slots, self.d_model)
        x = x + self.res_drop(self.out_proj(ctx))
        x = torch.where(slot_mask.unsqueeze(-1), x, 0.0)

        x = x + self.res_drop(self.ffn(self.norm2(x)))
        return torch.where(slot_mask.unsqueeze(-1), x, 0.0)


class InterSpectrumSetFusion(nn.Module):
    """Fuse variable-size spectrum bags into z_mol, 4096b FP logits, aux priors, and xSpec."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_heads = int(cfg.n_heads)
        self.num_slots_kq = int(cfg.num_slots_kq)

        self.rel_mlp = nn.Sequential(
            nn.Linear(7, 64),
            nn.GELU(),
            nn.Linear(64, cfg.n_heads),
        )
        self.layers = nn.ModuleList(
            [
                _SetFusionLayer(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff_set,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_set_layers)
            ]
        )
        self.out_norm = FP32LayerNorm(cfg.d_model)
        self.pool_q = nn.Linear(cfg.d_model, 1, bias=False)
        self.qual_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.GELU(),
            nn.Linear(32, 1, bias=False),
        )

        self.head_norm = FP32LayerNorm(cfg.d_model)
        self.z_mol_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.fp_head = nn.Linear(cfg.d_model, cfg.fp_bits)
        self.aux_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, cfg.aux_dim),
        )
        self.xspec_predictor = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.xspec_hidden),
            nn.GELU(),
            FP32LayerNorm(cfg.xspec_hidden),
            nn.Linear(cfg.xspec_hidden, cfg.d_model),
        )

    def _build_bag_rel_and_qual(
        self,
        bag_spec_indices: torch.Tensor,
        bag_mask: torch.Tensor,
        cond_adduct: torch.Tensor,
        cond_pol: torch.Tensor,
        precursor_mz: torch.Tensor,
        ce_values: torch.Tensor,
        ce_mask: torch.Tensor,
        ce_flags: torch.Tensor,
        base_peak_feats: torch.Tensor,
        peak_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_mol, s_max = bag_mask.shape
        b_spec = cond_adduct.shape[0]
        safe_idx = torch.where(bag_mask, bag_spec_indices, 0).clamp(0, max(b_spec - 1, 0))

        pol_s = torch.where(bag_mask, cond_pol[safe_idx], 0)
        add_s = torch.where(bag_mask, cond_adduct[safe_idx], 0)
        prec_s = torch.where(
            bag_mask,
            torch.nan_to_num(precursor_mz[safe_idx].float(), nan=0.0, posinf=2000.0, neginf=0.0),
            0.0,
        )

        ce_m_s = ce_mask[safe_idx] & bag_mask.unsqueeze(-1)
        ce_v_s = torch.where(
            ce_m_s,
            torch.nan_to_num(ce_values[safe_idx].float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).clamp(min=0.0)
        ce_f_s = torch.where(
            bag_mask.unsqueeze(-1),
            torch.nan_to_num(ce_flags[safe_idx].float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        )
        has_ce_s = bag_mask & ce_m_s.any(dim=-1) & (ce_f_s[..., 1] < 0.5)
        ce_cnt = ce_m_s.sum(dim=-1).clamp(min=1).float()
        mean_ce_s = torch.where(has_ce_s, ce_v_s.sum(dim=-1) / ce_cnt, 0.0)

        pair_s_mask = bag_mask.unsqueeze(2) & bag_mask.unsqueeze(1)
        with torch.amp.autocast(device_type=bag_mask.device.type, enabled=False):
            pol_match = (pol_s.unsqueeze(2) == pol_s.unsqueeze(1)).float()
            pol_opp = (pol_s.unsqueeze(2) != pol_s.unsqueeze(1)).float()
            add_match = (add_s.unsqueeze(2) == add_s.unsqueeze(1)).float()
            d_prec = prec_s.unsqueeze(2) - prec_s.unsqueeze(1)
            signed_log_dp = torch.sign(d_prec) * torch.log1p(d_prec.abs())
            both_ce = (has_ce_s.unsqueeze(2) & has_ce_s.unsqueeze(1)).float()
            ce_diff = torch.where(
                both_ce > 0.5,
                (mean_ce_s.unsqueeze(2) - mean_ce_s.unsqueeze(1)) / 50.0,
                0.0,
            )
            idx = torch.arange(s_max, device=bag_mask.device)
            same_spec = (idx.unsqueeze(1) == idx.unsqueeze(0)).float().unsqueeze(0).expand(
                b_mol, -1, -1
            )
            rel_feats = torch.stack(
                [pol_match, pol_opp, add_match, signed_log_dp, ce_diff, both_ce, same_spec],
                dim=-1,
            )

        rel_dtype = next(self.rel_mlp.parameters()).dtype
        rel_h = self.rel_mlp(rel_feats.to(dtype=rel_dtype))
        rel_h = torch.where(pair_s_mask.unsqueeze(-1), rel_h, 0.0)
        rel_h = (
            rel_h.permute(0, 3, 1, 2)
            .unsqueeze(3)
            .unsqueeze(5)
            .expand(b_mol, self.n_heads, s_max, self.num_slots_kq, s_max, self.num_slots_kq)
            .reshape(b_mol, self.n_heads, s_max * self.num_slots_kq, s_max * self.num_slots_kq)
        )

        bp_s = torch.where(
            bag_mask.unsqueeze(-1),
            torch.nan_to_num(
                base_peak_feats[safe_idx].float(), nan=0.0, posinf=0.0, neginf=0.0
            ),
            0.0,
        )
        n_peaks_s = torch.where(
            bag_mask,
            peak_valid_mask[safe_idx].sum(dim=-1).float(),
            0.0,
        )
        qual_dtype = next(self.qual_mlp.parameters()).dtype
        qual_feats = torch.cat(
            [bp_s, (torch.log1p(n_peaks_s) / 5.0).unsqueeze(-1)],
            dim=-1,
        ).to(dtype=qual_dtype)
        qual_score = torch.where(bag_mask.unsqueeze(-1), self.qual_mlp(qual_feats), 0.0)
        qual_slot = qual_score.unsqueeze(2).expand(b_mol, s_max, self.num_slots_kq, 1).reshape(
            b_mol, s_max * self.num_slots_kq, 1
        )
        return rel_h, qual_slot

    def forward(
        self,
        slots: torch.Tensor,
        bag_spec_indices: torch.Tensor,
        bag_mask: torch.Tensor,
        cond_adduct: torch.Tensor,
        cond_pol: torch.Tensor,
        precursor_mz: torch.Tensor,
        ce_values: torch.Tensor,
        ce_mask: torch.Tensor,
        ce_flags: torch.Tensor,
        base_peak_feats: torch.Tensor,
        peak_valid_mask: torch.Tensor,
    ) -> SetFusionOutput:
        """Fuse spectrum slots into molecule latent z_mol and auxiliary heads."""
        b_mol, s_max = bag_mask.shape
        b_spec = slots.shape[0]
        safe_idx = torch.where(bag_mask, bag_spec_indices, 0).clamp(0, max(b_spec - 1, 0))

        bag_slots = torch.where(
            bag_mask.unsqueeze(-1).unsqueeze(-1),
            slots[safe_idx],
            0.0,
        ).reshape(b_mol, s_max * self.num_slots_kq, self.d_model)
        slot_mask = bag_mask.unsqueeze(-1).expand(b_mol, s_max, self.num_slots_kq).reshape(
            b_mol, s_max * self.num_slots_kq
        )

        rel_bias, qual_slot = self._build_bag_rel_and_qual(
            bag_spec_indices=bag_spec_indices,
            bag_mask=bag_mask,
            cond_adduct=cond_adduct,
            cond_pol=cond_pol,
            precursor_mz=precursor_mz,
            ce_values=ce_values,
            ce_mask=ce_mask,
            ce_flags=ce_flags,
            base_peak_feats=base_peak_feats,
            peak_valid_mask=peak_valid_mask,
        )

        h = bag_slots
        for layer in self.layers:
            h = layer(h, slot_mask, rel_bias)

        h_norm = torch.where(slot_mask.unsqueeze(-1), self.out_norm(h), 0.0)
        pool_logits = (self.pool_q(h_norm) + qual_slot).squeeze(-1)
        pool_logits = pool_logits.masked_fill(~slot_mask, mask_fill_value(pool_logits.dtype))
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            pool_w = F.softmax(pool_logits.float(), dim=-1)
        pool_w = torch.where(slot_mask, pool_w, 0.0)

        h_mol = torch.bmm(pool_w.to(dtype=h_norm.dtype).unsqueeze(1), h_norm).squeeze(1)
        head_in = self.head_norm(h_mol)
        z_raw = self.z_mol_proj(head_in)
        with torch.amp.autocast(device_type=z_raw.device.type, enabled=False):
            z_mol = F.normalize(z_raw.float(), dim=-1)

        return SetFusionOutput(
            h_mol=h_mol,
            z_mol=z_mol,
            fp_logits=self.fp_head(head_in),
            aux_preds=self.aux_head(head_in),
        )

    def predict_cross_spectrum(
        self,
        z_mol_loo: torch.Tensor,
        cond_e_target: torch.Tensor,
    ) -> torch.Tensor:
        """Predict held-out single-spectrum latent z_spec from leave-one-out molecule latent."""
        pred_raw = self.xspec_predictor(torch.cat([z_mol_loo, cond_e_target], dim=-1))
        with torch.amp.autocast(device_type=pred_raw.device.type, enabled=False):
            return F.normalize(pred_raw.float(), dim=-1)
