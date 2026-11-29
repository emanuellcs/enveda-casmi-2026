"""Shared neural building blocks, fp32-safe norms/Fourier encodings, and WorldModel configs."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from specworld.chemistry.adducts import NUM_ADDUCT_EMBEDDINGS
from specworld.config import BaseConfig
from specworld.data.schema import NUM_INSTRUMENT_FAMILIES


class WorldModelLossWeights(BaseModel):
    """Joint multi-task loss weights for the Unified Bidirectional World Model."""

    model_config = ConfigDict(extra="forbid")

    cl: float = 1.0
    fwd: float = 1.5
    fp: float = 1.0
    xspec: float = 0.25
    aux: float = 0.1


class WorldModelConfig(BaseModel):
    """Architecture and forward-physics hyperparameters (~68.2M parameters by default)."""

    model_config = ConfigDict(extra="forbid")

    d_model: int = 512
    n_heads: int = 8
    d_pair: int = 64

    n_spec_layers: int = 6
    d_ff_spec: int = 1280
    pair_update_layers: tuple[int, ...] = (0, 2, 4)
    use_pair_updates: bool = True
    grad_checkpoint_pair: bool = False
    adaln_rank: int = 128

    num_slots_kq: int = 4
    d_ff_comp: int = 1024

    n_set_layers: int = 4
    d_ff_set: int = 1280

    n_graph_layers: int = 8
    d_ff_graph: int = 1024
    d_edge_graph: int = 64
    spd_max: int = 13

    n_fwd_layers: int = 2
    d_ff_fwd: int = 1024
    adaln_rank_fwd: int = 64

    fp_bits: int = 4096
    aux_dim: int = 32
    xspec_hidden: int = 256

    dropout: float = 0.1
    ema_decay: float = 0.996

    logit_scale_init: float = 14.285714
    logit_scale_min: float = 1.0
    logit_scale_max: float = 50.0

    fwd_min_mz: float = 20.0
    fwd_max_mz_margin: float = 2.0
    fwd_match_ppm: float = 15.0
    fwd_match_min_da: float = 0.003
    fwd_cov_gate: float = 0.25
    fwd_eps: float = 1.0e-5

    loss_weights: WorldModelLossWeights = Field(default_factory=WorldModelLossWeights)


class WorldModelTrainConfig(BaseModel):
    """Training, optimization, Stage B replay, and checkpointing configuration."""

    model_config = ConfigDict(extra="forbid")

    stage: Literal["stage_a", "stage_b"] = "stage_a"
    init_from_checkpoint: str | None = None

    epochs: int = 22
    batch_size_mol: int = 128
    grad_accum_steps: int = 1
    num_workers: int = 4

    bucket_min: int = 4
    bucket_max: int = 8
    mass_ppm_tol: float = 15.0

    lr: float = 3.0e-4
    min_lr: float = 1.0e-5
    weight_decay: float = 0.05
    warmup_ratio: float = 0.05
    grad_clip_norm: float = 1.5

    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    compile_model: bool = True
    checkpoint_interval_minutes: float = 30.0
    early_stop_patience: int = 3

    enveda_180_replay_ratio: float | None = None
    inverse_sqrt_adduct_weight: bool = False
    use_biocore_queue: bool = False
    queue_capacity: int = 65536
    queue_max_per_mol: int = 64

    single_spectrum_dropout_p: float = 0.25
    inst_dropout_p: float = 0.25
    base_peak_dropout_p: float = 0.15
    max_bag_shift_ppm: float = 12.0

    s_max: int = 16
    v_max: int = 96
    e_max: int = 160
    k_max: int = 512
    max_steps_per_epoch: int | None = None


class WorldModelTaskConfig(BaseConfig):
    """Top-level World Model training task config merging base, model, and train settings."""

    model_config = ConfigDict(extra="forbid")

    model: WorldModelConfig = Field(default_factory=WorldModelConfig)
    train: WorldModelTrainConfig = Field(default_factory=WorldModelTrainConfig)


def mask_fill_value(dtype: torch.dtype) -> float:
    """Return finite minimum representable value for attention logit masking (fp16-safe)."""
    if dtype.is_floating_point:
        return float(torch.finfo(dtype).min)
    return -1.0e4


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply AdaLN-Zero scale and shift modulation."""
    return x * (1.0 + scale) + shift


class RMSNorm(nn.Module):
    """Root-mean-square normalization executed in fp32 for QK-Norm stability."""

    def __init__(self, dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            out = x_fp32 * rms * self.weight.float()
        return out.to(dtype=x.dtype)


class FP32LayerNorm(nn.Module):
    """LayerNorm executed strictly in fp32 for fp16/bf16 numerical stability."""

    def __init__(
        self,
        dim: int,
        eps: float = 1.0e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.normalized_shape = (int(dim),)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight: nn.Parameter | None = nn.Parameter(
                torch.ones(int(dim), dtype=torch.float32)
            )
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(int(dim), dtype=torch.float32)
            )
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w = self.weight.float() if self.weight is not None else None
            b = self.bias.float() if self.bias is not None else None
            out = F.layer_norm(x.float(), self.normalized_shape, weight=w, bias=b, eps=self.eps)
        return out.to(dtype=x.dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block with fused input projection."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class FourierEncoder(nn.Module):
    """Log-spaced sinusoidal feature encoder computed strictly in fp32."""

    freqs: torch.Tensor

    def __init__(
        self,
        num_freqs: int,
        min_wavelength: float,
        max_wavelength: float,
    ) -> None:
        super().__init__()
        if num_freqs < 1:
            raise ValueError(f"num_freqs must be >= 1, got {num_freqs}")
        if min_wavelength <= 0.0 or max_wavelength <= min_wavelength:
            raise ValueError(
                f"Invalid wavelengths ({min_wavelength}, {max_wavelength})"
            )
        log_min = math.log(min_wavelength)
        log_max = math.log(max_wavelength)
        t = torch.linspace(0.0, 1.0, steps=num_freqs, dtype=torch.float64)
        wavelengths = torch.exp(log_min + (log_max - log_min) * t)
        freqs = (2.0 * math.pi / wavelengths).to(torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            phases = x.float().unsqueeze(-1) * self.freqs.float()
            return torch.cat([torch.sin(phases), torch.cos(phases)], dim=-1)


class BottleneckAdaLNZero(nn.Module):
    """Low-rank AdaLN-Zero parameter generator initialized to identity residual gates."""

    def __init__(self, d_model: int, cond_dim: int, rank: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, rank),
            nn.SiLU(),
            nn.Linear(rank, 6 * d_model),
        )
        last_linear = self.net[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    def forward(
        self, cond: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        chunks = self.net(cond).chunk(6, dim=-1)
        return chunks[0], chunks[1], chunks[2], chunks[3], chunks[4], chunks[5]


class ConditionEncoder(nn.Module):
    """Encodes canonical adduct, polarity, DeepSets CE, instrument family, and base peak."""

    def __init__(self, d_model: int = 512) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(NUM_ADDUCT_EMBEDDINGS, 64)
        self.pol_emb = nn.Embedding(2, 16)
        self.inst_emb = nn.Embedding(NUM_INSTRUMENT_FAMILIES, 64)

        self.ce_mlp = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.ce_missing_emb = nn.Parameter(torch.zeros(256))

        in_dim = 64 + 16 + 64 + 256 + 3 + 2
        self.fuse_mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = FP32LayerNorm(d_model)

    def forward(
        self,
        cond_adduct: torch.Tensor,
        cond_pol: torch.Tensor,
        cond_inst: torch.Tensor,
        ce_values: torch.Tensor,
        ce_mask: torch.Tensor,
        ce_flags: torch.Tensor,
        base_peak_feats: torch.Tensor,
        precursor_mz: torch.Tensor,
    ) -> torch.Tensor:
        """Return condition embedding e_s of shape [..., d_model]."""
        e_add = self.adduct_emb(cond_adduct.clamp(0, NUM_ADDUCT_EMBEDDINGS - 1))
        e_pol = self.pol_emb(cond_pol.clamp(0, 1))
        e_inst = self.inst_emb(cond_inst.clamp(0, NUM_INSTRUMENT_FAMILIES - 1))

        ce_clean = torch.where(
            ce_mask,
            torch.nan_to_num(ce_values.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).clamp(min=0.0)
        prec_clean = torch.nan_to_num(
            precursor_mz.float(), nan=50.0, posinf=2000.0, neginf=50.0
        ).clamp(min=50.0)
        e_feats = torch.stack(
            [
                ce_clean / 100.0,
                torch.log1p(ce_clean),
                ce_clean / prec_clean.unsqueeze(-1),
            ],
            dim=-1,
        ).to(dtype=e_add.dtype)
        ce_hidden = self.ce_mlp(e_feats)

        mask_exp = ce_mask.unsqueeze(-1)
        ce_count = ce_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(dtype=ce_hidden.dtype)
        ce_mean = torch.where(mask_exp, ce_hidden, 0.0).sum(dim=-2) / ce_count

        neg_inf = mask_fill_value(ce_hidden.dtype)
        ce_for_max = torch.where(mask_exp, ce_hidden, ce_hidden.new_full((), neg_inf))
        has_any_ce = ce_mask.any(dim=-1)
        ce_max = torch.where(has_any_ce.unsqueeze(-1), ce_for_max.max(dim=-2).values, 0.0)
        pooled_ce = torch.cat([ce_mean, ce_max], dim=-1)

        flags_clean = torch.nan_to_num(
            ce_flags.float(), nan=0.0, posinf=0.0, neginf=0.0
        ).to(dtype=e_add.dtype)
        bp_clean = torch.nan_to_num(
            base_peak_feats.float(), nan=0.0, posinf=0.0, neginf=0.0
        ).to(dtype=e_add.dtype)

        has_ce = has_any_ce & (flags_clean[..., 1] < 0.5)
        missing_b = self.ce_missing_emb.to(dtype=pooled_ce.dtype)
        ce_vec = torch.where(has_ce.unsqueeze(-1), pooled_ce, missing_b)

        fused = torch.cat([e_add, e_pol, e_inst, ce_vec, flags_clean, bp_clean], dim=-1)
        return self.out_norm(self.fuse_mlp(fused))
