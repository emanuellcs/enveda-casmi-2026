"""Pairwise Delta-m/z Peak Encoder with 4D scalar pair gate and slot compressor."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from specworld.models.layers import (
    BottleneckAdaLNZero,
    FourierEncoder,
    FP32LayerNorm,
    RMSNorm,
    SwiGLU,
    WorldModelConfig,
    mask_fill_value,
    modulate,
)

_CANONICAL_PAIR_SHIFTS: tuple[float, ...] = (
    1.003355,
    1.9975,
    2.015650,
    14.015650,
    17.026549,
    18.010565,
    27.994915,
    30.010565,
    42.010565,
    43.989829,
)


@dataclass(frozen=True)
class PeakEncoderOutput:
    """Outputs emitted per spectrum by the Inverse Peak Encoder."""

    slots: torch.Tensor
    z_spec: torch.Tensor
    peak_tokens: torch.Tensor


class PeakEmbedder(nn.Module):
    """Per-peak fp32 Fourier m/z, fractional defect, neutral loss, and scalar feature embedder."""

    def __init__(self, d_model: int = 512) -> None:
        super().__init__()
        self.mz_fourier = FourierEncoder(128, 1.0e-3, 2000.0)
        self.def_fourier = FourierEncoder(32, 1.0e-3, 1.0)
        self.nl_fourier = FourierEncoder(64, 1.0e-3, 1000.0)

        in_dim = 256 + 64 + 128 + 7
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        peak_flags: torch.Tensor,
        peak_valid_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
    ) -> torch.Tensor:
        """Encode [B_spec, N] peaks strictly ignoring padded positions."""
        mzs_safe = torch.where(
            peak_valid_mask,
            torch.nan_to_num(mzs.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).clamp(min=0.0)
        ints_safe = torch.where(
            peak_valid_mask,
            torch.nan_to_num(intensities.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).clamp(min=0.0)
        flags_safe = torch.where(
            peak_valid_mask.unsqueeze(-1),
            torch.nan_to_num(peak_flags.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        )
        prec_safe = torch.nan_to_num(
            precursor_mz.float(), nan=0.0, posinf=2000.0, neginf=0.0
        ).clamp(min=0.0)

        nl = (prec_safe.unsqueeze(-1) - mzs_safe).clamp(min=0.0)
        defect = mzs_safe.remainder(1.0)

        score = torch.where(peak_valid_mask, ints_safe, -1.0)
        order = torch.argsort(score, dim=-1, descending=True)
        ranks = torch.empty_like(order, dtype=torch.float32)
        pos_vals = torch.arange(
            mzs.shape[-1], device=mzs.device, dtype=torch.float32
        ).expand_as(order)
        ranks.scatter_(dim=-1, index=order, src=pos_vals)
        n_valid = peak_valid_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(torch.float32)
        rank_norm = torch.where(peak_valid_mask, ranks / n_valid, 0.0)

        scalars = torch.cat(
            [
                ints_safe.unsqueeze(-1),
                torch.sqrt(ints_safe).unsqueeze(-1),
                torch.log1p(100.0 * ints_safe).unsqueeze(-1),
                rank_norm.unsqueeze(-1),
                flags_safe,
            ],
            dim=-1,
        )
        feats_fp32 = torch.cat(
            [
                self.mz_fourier(mzs_safe),
                self.def_fourier(defect),
                self.nl_fourier(nl),
                scalars,
            ],
            dim=-1,
        )
        target_dtype = next(self.mlp.parameters()).dtype
        out = self.mlp(feats_fp32.to(dtype=target_dtype))
        return torch.where(peak_valid_mask.unsqueeze(-1), out, 0.0)


class PairwiseFeatureBuilder(nn.Module):
    """Build directed pairwise Delta-m/z, intensity ratio, and physical shift RBF features."""

    rbf_centers: torch.Tensor

    def __init__(self, d_pair: int = 64) -> None:
        super().__init__()
        self.register_buffer(
            "rbf_centers",
            torch.tensor(_CANONICAL_PAIR_SHIFTS, dtype=torch.float32),
            persistent=False,
        )
        self.delta_fourier = FourierEncoder(16, 1.0e-3, 500.0)
        self.proj = nn.Sequential(
            nn.Linear(48, d_pair),
            nn.GELU(),
            nn.Linear(d_pair, d_pair),
        )
        self.out_norm = FP32LayerNorm(d_pair)

    def forward(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        peak_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pair_feats [B, N, N, d_pair], pair_mask [B, N, N])."""
        bsz, n_peaks = mzs.shape
        mzs_safe = torch.where(
            peak_valid_mask,
            torch.nan_to_num(mzs.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).clamp(min=0.0)
        ints_safe = torch.where(
            peak_valid_mask,
            torch.nan_to_num(intensities.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).clamp(min=0.0)
        pair_mask = peak_valid_mask.unsqueeze(2) & peak_valid_mask.unsqueeze(1)

        with torch.amp.autocast(device_type=mzs.device.type, enabled=False):
            delta = mzs_safe.unsqueeze(2) - mzs_safe.unsqueeze(1)
            abs_delta = delta.abs()
            signed_log = torch.sign(delta) * torch.log1p(abs_delta)
            lin = delta / 500.0
            four = self.delta_fourier(abs_delta)
            log_ratio = torch.log(
                (ints_safe.unsqueeze(2) + 1.0e-4) / (ints_safe.unsqueeze(1) + 1.0e-4)
            ).clamp(-10.0, 10.0)
            rbf = torch.exp(
                -0.5 * ((abs_delta.unsqueeze(-1) - self.rbf_centers.float()) / 0.004) ** 2
            )

            idx = torch.arange(n_peaks, device=mzs.device)
            eye = (idx.unsqueeze(1) == idx.unsqueeze(0)).to(torch.float32)
            row_prec = (idx.unsqueeze(1) == 0).to(torch.float32).expand(n_peaks, n_peaks)
            col_prec = (idx.unsqueeze(0) == 0).to(torch.float32).expand(n_peaks, n_peaks)
            flags = torch.stack([eye, row_prec, col_prec], dim=-1).unsqueeze(0).expand(
                bsz, -1, -1, -1
            )

            feats = torch.cat(
                [
                    signed_log.unsqueeze(-1),
                    lin.unsqueeze(-1),
                    four,
                    log_ratio.unsqueeze(-1),
                    rbf,
                    flags,
                ],
                dim=-1,
            )

        proj_dtype = next(self.proj.parameters()).dtype
        out = self.out_norm(self.proj(feats.to(dtype=proj_dtype)))
        out = torch.where(pair_mask.unsqueeze(-1), out, 0.0)
        return out, pair_mask


class PairwiseTransformerLayer(nn.Module):
    """Transformer block with AdaLN-Zero, QK-Norm, 4D pair bias+gate, and low-rank p update."""

    def __init__(
        self,
        d_model: int = 512,
        d_pair: int = 64,
        n_heads: int = 8,
        d_ff: int = 1280,
        adaln_rank: int = 128,
        dropout: float = 0.1,
        update_pair: bool = False,
        grad_checkpoint_pair: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.d_pair = int(d_pair)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.update_pair = bool(update_pair)
        self.grad_checkpoint_pair = bool(grad_checkpoint_pair)

        self.norm1 = FP32LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = FP32LayerNorm(d_model, elementwise_affine=False)
        self.adaln = BottleneckAdaLNZero(d_model, d_model, rank=adaln_rank)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)

        self.pair_norm = FP32LayerNorm(d_pair)
        self.pair_bias_proj = nn.Linear(d_pair, n_heads)
        self.pair_gate_proj = nn.Linear(d_pair, n_heads)

        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

        if self.update_pair:
            self.pair_h_norm = FP32LayerNorm(d_model)
            self.pair_u = nn.Linear(d_model, d_pair, bias=False)
            self.pair_w = nn.Linear(d_model, d_pair, bias=False)
            self.pair_p1 = nn.Linear(d_pair, d_pair)
            self.pair_p2 = nn.Linear(d_pair, d_pair)
            self.pair_drop = nn.Dropout(dropout)

    def _pair_update(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        h_ln = self.pair_h_norm(h)
        u = self.pair_u(h_ln)
        w = self.pair_w(h_ln)
        prod_uw = u.unsqueeze(2) * w.unsqueeze(1)
        diff_uw = u.unsqueeze(2) - w.unsqueeze(1)
        delta_p = self.pair_p1(prod_uw) + self.pair_p2(diff_uw)
        p_next = p.float() + self.pair_drop(delta_p.float())
        return torch.where(pair_mask.unsqueeze(-1), p_next, 0.0).to(dtype=p.dtype)

    def forward(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        cond_e: torch.Tensor,
        peak_valid_mask: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply pair-modulated attention, SwiGLU FFN, and optional factorized pair update."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln(cond_e)

        h_mod = modulate(self.norm1(h), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
        bsz, n_peaks, _ = h_mod.shape
        qkv = self.qkv_proj(h_mod).view(bsz, n_peaks, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        p_ln = self.pair_norm(p)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + self.pair_bias_proj(p_ln).permute(0, 3, 1, 2).to(dtype=logits.dtype)
        logits = logits.masked_fill(
            ~peak_valid_mask[:, None, None, :],
            mask_fill_value(logits.dtype),
        )

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            probs = F.softmax(logits.float(), dim=-1)
            gate = torch.sigmoid(self.pair_gate_proj(p_ln).float()).permute(0, 3, 1, 2)
            attn = self.attn_drop(probs * gate)

        ctx = torch.matmul(attn.to(dtype=v.dtype), v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, n_peaks, self.d_model)
        attn_out = self.out_proj(ctx)

        h = h + self.res_drop(gate_msa.unsqueeze(1) * attn_out)
        h = torch.where(peak_valid_mask.unsqueeze(-1), h, 0.0)

        ff_in = modulate(self.norm2(h), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
        h = h + self.res_drop(gate_mlp.unsqueeze(1) * self.ffn(ff_in))
        h = torch.where(peak_valid_mask.unsqueeze(-1), h, 0.0)

        if self.update_pair:
            if self.grad_checkpoint_pair and self.training and torch.is_grad_enabled():
                p = checkpoint(
                    self._pair_update,
                    h,
                    p,
                    pair_mask,
                    use_reentrant=False,
                )
            else:
                p = self._pair_update(h, p, pair_mask)
        return h, p


class CrossAttentionSlotCompressor(nn.Module):
    """Cross-attend K_q learned queries over encoded spectrum peak tokens."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        num_slots: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.num_slots = int(num_slots)
        self.head_dim = d_model // n_heads

        self.queries = nn.Parameter(torch.randn(1, num_slots, d_model) * 0.02)
        self.norm_q = FP32LayerNorm(d_model)
        self.norm_kv = FP32LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)

        self.norm_ffn = FP32LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, peak_tokens: torch.Tensor, peak_valid_mask: torch.Tensor) -> torch.Tensor:
        """Compress [B_spec, N, d] peak tokens into [B_spec, K_q, d] latent slots."""
        bsz = peak_tokens.shape[0]
        q_lat = self.queries.expand(bsz, -1, -1)
        q_in = self.norm_q(q_lat)
        kv_in = self.norm_kv(peak_tokens)

        q = self.q_proj(q_in).view(bsz, self.num_slots, self.n_heads, self.head_dim)
        k, v = self.kv_proj(kv_in).view(bsz, -1, 2, self.n_heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(
            ~peak_valid_mask[:, None, None, :],
            mask_fill_value(logits.dtype),
        )
        with torch.amp.autocast(device_type=peak_tokens.device.type, enabled=False):
            attn = self.attn_drop(F.softmax(logits.float(), dim=-1))

        ctx = torch.matmul(attn.to(dtype=v.dtype), v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, self.num_slots, self.d_model)
        slots = q_lat + self.res_drop(self.out_proj(ctx))
        slots = slots + self.res_drop(self.ffn(self.norm_ffn(slots)))
        return slots


class PeakEncoder(nn.Module):
    """Full single-spectrum Inverse Peak Encoder producing latent slots and z_spec."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.embedder = PeakEmbedder(d_model=cfg.d_model)
        self.pair_builder = PairwiseFeatureBuilder(d_pair=cfg.d_pair)

        update_set = set(cfg.pair_update_layers)
        self.layers = nn.ModuleList(
            [
                PairwiseTransformerLayer(
                    d_model=cfg.d_model,
                    d_pair=cfg.d_pair,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff_spec,
                    adaln_rank=cfg.adaln_rank,
                    dropout=cfg.dropout,
                    update_pair=cfg.use_pair_updates and (layer_idx in update_set),
                    grad_checkpoint_pair=cfg.grad_checkpoint_pair,
                )
                for layer_idx in range(cfg.n_spec_layers)
            ]
        )
        self.final_norm = FP32LayerNorm(cfg.d_model)
        self.compressor = CrossAttentionSlotCompressor(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            num_slots=cfg.num_slots_kq,
            d_ff=cfg.d_ff_comp,
            dropout=cfg.dropout,
        )
        self.spec_latent_norm = FP32LayerNorm(cfg.d_model)
        self.spec_latent_proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        peak_flags: torch.Tensor,
        peak_valid_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        cond_e: torch.Tensor,
    ) -> PeakEncoderOutput:
        """Encode [B_spec, N] peaks with condition vector e_s into K_q slots and z_spec."""
        h = self.embedder(mzs, intensities, peak_flags, peak_valid_mask, precursor_mz)
        p, pair_mask = self.pair_builder(mzs, intensities, peak_valid_mask)

        for layer in self.layers:
            h, p = layer(h, p, cond_e, peak_valid_mask, pair_mask)

        h = torch.where(peak_valid_mask.unsqueeze(-1), self.final_norm(h), 0.0)
        slots = self.compressor(h, peak_valid_mask)
        z_raw = self.spec_latent_proj(self.spec_latent_norm(slots.mean(dim=1)))
        with torch.amp.autocast(device_type=z_raw.device.type, enabled=False):
            z_spec = F.normalize(z_raw.float(), dim=-1)
        return PeakEncoderOutput(slots=slots, z_spec=z_spec, peak_tokens=h)
