"""~16.2M SAFE Masked Discrete Diffusion DiT, AR fallback, and budget-commit sampler."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from specworld.chemistry.safe_codec import (
    BOS_TOKEN_ID,
    DELTA_TABLE,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    SAFE_VOCAB_SIZE,
    compute_budget_allowed_mask,
    detokenize_safe,
    sequential_budget_commit_sample_from_logits,
    tokenize_safe,
)
from specworld.chemistry.subformula_basis import NUM_HEAVY_ELEMENTS
from specworld.config import BaseConfig
from specworld.models.layers import (
    BottleneckAdaLNZero,
    FourierEncoder,
    FP32LayerNorm,
    RMSNorm,
    mask_fill_value,
    modulate,
)
from specworld.retrieval.analog_generator import SafeSampledCandidate


class SafeDiffusionConfig(BaseModel):
    """Architecture hyperparameters for 6L SAFE DiT / AR decoder (~16.4M params)."""

    model_config = ConfigDict(extra="forbid")

    vocab_size: int = SAFE_VOCAB_SIZE
    max_seq_len: int = 160
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff: int = 1536
    adaln_rank: int = 192
    d_mol: int = 512
    fp_bits: int = 4096
    dropout: float = 0.1


class SafeDiffusionTrainConfig(BaseModel):
    """Pretraining, spectrum alignment, and Pre-P6 exact-formula yield gate config."""

    model_config = ConfigDict(extra="forbid")

    stage: Literal["pretrain", "align"] = "pretrain"
    architecture: Literal["diffusion", "autoregressive"] = "diffusion"
    init_from_checkpoint: str | None = None
    world_model_checkpoint: str | None = None

    epochs: int = 35
    batch_size: int = 512
    lr: float = 3.0e-4
    min_lr: float = 1.0e-5
    weight_decay: float = 0.02
    warmup_ratio: float = 0.05
    grad_clip_norm: float = 1.0
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    checkpoint_interval_minutes: float = 30.0
    early_stop_patience: int = 5

    scaffold_cond_prob: float = 0.5
    fp_noise_std: float = 0.15
    fp_dropout_p: float = 0.10
    sample_steps: int = 32
    pre_p6_yield_gate: float = 0.25
    pre_p6_validity_gate: float = 0.92
    val_eval_molecules: int = 64
    val_samples_per_mol: int = 4
    max_train_molecules: int | None = None
    s_max: int = 16


class SafeDiffusionTaskConfig(BaseConfig):
    """Top-level configuration schema for train-diffusion."""

    model_config = ConfigDict(extra="forbid")

    model: SafeDiffusionConfig = Field(default_factory=SafeDiffusionConfig)
    train: SafeDiffusionTrainConfig = Field(default_factory=SafeDiffusionTrainConfig)


def build_formula_cond_tensor(
    heavy_vecs: np.ndarray | torch.Tensor,
    h_counts: np.ndarray | torch.Tensor,
    rdbes: np.ndarray | torch.Tensor,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build normalized [B, 13] conditioning tensor from heavy counts, H, and RDBE."""
    hv = torch.as_tensor(heavy_vecs, dtype=torch.float32, device=device)
    hc = torch.as_tensor(h_counts, dtype=torch.float32, device=device).unsqueeze(-1)
    rb = torch.as_tensor(rdbes, dtype=torch.float32, device=device).unsqueeze(-1)
    return torch.cat([hv / 20.0, hc / 50.0, rb / 20.0], dim=-1)


class _SafeConditionEmbedder(nn.Module):
    """Fuse diffusion timestep, formula vector, optional z_mol, and fingerprint probs."""

    def __init__(self, cfg: SafeDiffusionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.time_fourier = FourierEncoder(32, 1.0e-3, 1.0)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.formula_mlp = nn.Sequential(
            nn.Linear(NUM_HEAVY_ELEMENTS + 2, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.z_mol_proj = nn.Linear(cfg.d_mol, cfg.d_model)
        self.fp_proj = nn.Linear(cfg.fp_bits, cfg.d_model)
        self.fp_norm = FP32LayerNorm(cfg.d_model)
        self.fuse = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.out_norm = FP32LayerNorm(cfg.d_model)

    def forward(
        self,
        t: torch.Tensor,
        formula_cond: torch.Tensor,
        fp_probs: torch.Tensor | None = None,
        z_mol: torch.Tensor | None = None,
        has_fp: torch.Tensor | None = None,
        has_z_mol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(self.time_fourier(t.float()))
        cond = t_emb + self.formula_mlp(formula_cond.float())

        if fp_probs is not None:
            if has_fp is not None:
                mask_fp = has_fp.bool().unsqueeze(-1)
                safe_fp = torch.where(mask_fp, fp_probs.float(), torch.zeros_like(fp_probs.float()))
                fp_e = self.fp_norm(self.fp_proj(safe_fp))
                cond = cond + torch.where(mask_fp, fp_e, torch.zeros_like(fp_e))
            else:
                cond = cond + self.fp_norm(self.fp_proj(fp_probs.float()))

        if z_mol is not None:
            if has_z_mol is not None:
                mask_z = has_z_mol.bool().unsqueeze(-1)
                safe_z = torch.where(mask_z, z_mol.float(), torch.zeros_like(z_mol.float()))
                z_e = self.z_mol_proj(safe_z)
                cond = cond + torch.where(mask_z, z_e, torch.zeros_like(z_e))
            else:
                cond = cond + self.z_mol_proj(z_mol.float())

        return self.out_norm(cond + self.fuse(cond))


class _SafeDiTBlock(nn.Module):
    """Pre-norm QK-Norm Transformer block modulated by BottleneckAdaLNZero."""

    def __init__(self, cfg: SafeDiffusionConfig, is_causal: bool = False) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} must be divisible by n_heads={cfg.n_heads}")
        self.d_model = int(cfg.d_model)
        self.n_heads = int(cfg.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.is_causal = bool(is_causal)

        self.norm1 = FP32LayerNorm(self.d_model, elementwise_affine=False)
        self.norm2 = FP32LayerNorm(self.d_model, elementwise_affine=False)
        self.adaln = BottleneckAdaLNZero(self.d_model, self.d_model, rank=cfg.adaln_rank)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(cfg.dropout)

        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, self.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln(cond)

        h = modulate(self.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        key_valid = valid_mask[:, None, None, :]
        if self.is_causal:
            causal = torch.tril(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device)
            )[None, None, :, :]
            # Always keep position 0 (<BOS>) unmasked so padded rows avoid all-(-inf) NaNs.
            attn_allow = (key_valid & causal) | (
                torch.arange(seq_len, device=x.device)[None, None, None, :] == 0
            )
        else:
            attn_allow = key_valid | (
                torch.arange(seq_len, device=x.device)[None, None, None, :] == 0
            )

        scores = scores.masked_fill(~attn_allow, mask_fill_value(scores.dtype))
        probs = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        probs = self.attn_drop(probs)
        attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        x = x + gate_msa.unsqueeze(1) * self.out_proj(attn_out)
        x = x * valid_mask.unsqueeze(-1).to(dtype=x.dtype)

        h2 = modulate(self.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x * valid_mask.unsqueeze(-1).to(dtype=x.dtype)


class _SafeBaseTransformer(nn.Module):
    """Shared embedding, conditioning, AdaLN Transformer stack, and sampling adapter."""

    def __init__(self, cfg: SafeDiffusionConfig, is_causal: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_causal = bool(is_causal)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.scaf_emb = nn.Embedding(2, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.cond_embedder = _SafeConditionEmbedder(cfg)
        self.blocks = nn.ModuleList(
            [_SafeDiTBlock(cfg, is_causal=is_causal) for _ in range(cfg.n_layers)]
        )
        self.final_norm = FP32LayerNorm(cfg.d_model, elementwise_affine=False)
        self.final_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.adaln_rank),
            nn.SiLU(),
            nn.Linear(cfg.adaln_rank, 2 * cfg.d_model),
        )
        final_last = self.final_adaln[-1]
        assert isinstance(final_last, nn.Linear)
        nn.init.zeros_(final_last.weight)
        nn.init.zeros_(final_last.bias)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(
        self,
        token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        t: torch.Tensor,
        formula_cond: torch.Tensor,
        fp_probs: torch.Tensor | None = None,
        z_mol: torch.Tensor | None = None,
        scaffold_mask: torch.Tensor | None = None,
        has_fp: torch.Tensor | None = None,
        has_z_mol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute vocabulary logits [B, L, vocab_size] invariant to padded slots."""
        bsz, seq_len = token_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.cfg.max_seq_len}"
            )

        v_mask = valid_mask.bool()
        safe_ids = torch.where(
            v_mask,
            token_ids.long().clamp(0, self.cfg.vocab_size - 1),
            torch.full_like(token_ids.long(), PAD_TOKEN_ID),
        )
        pos_idx = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        x = self.tok_emb(safe_ids) + self.pos_emb(pos_idx).unsqueeze(0).expand(bsz, -1, -1)
        if scaffold_mask is not None:
            sc_flag = torch.where(
                v_mask, scaffold_mask.long().clamp(0, 1), torch.zeros_like(safe_ids)
            )
        else:
            sc_flag = torch.zeros_like(safe_ids)
        x = self.drop(x + self.scaf_emb(sc_flag))
        x = x * v_mask.unsqueeze(-1).to(dtype=x.dtype)

        cond = self.cond_embedder(
            t=t,
            formula_cond=formula_cond,
            fp_probs=fp_probs,
            z_mol=z_mol,
            has_fp=has_fp,
            has_z_mol=has_z_mol,
        )
        for blk in self.blocks:
            x = blk(x, cond, v_mask)

        shift_f, scale_f = self.final_adaln(cond).chunk(2, dim=-1)
        h = modulate(self.final_norm(x), shift_f.unsqueeze(1), scale_f.unsqueeze(1))
        logits = self.lm_head(h)
        return logits * v_mask.unsqueeze(-1).to(dtype=logits.dtype)


class SafeDiffusionDecoder(_SafeBaseTransformer):
    """6L DiT absorbing-state masked discrete diffusion decoder (~16.4M params)."""

    def __init__(self, cfg: SafeDiffusionConfig | None = None) -> None:
        super().__init__(SafeDiffusionConfig() if cfg is None else cfg, is_causal=False)

    def compute_loss(
        self,
        token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        formula_cond: torch.Tensor,
        fp_probs: torch.Tensor | None = None,
        z_mol: torch.Tensor | None = None,
        scaffold_mask: torch.Tensor | None = None,
        has_fp: torch.Tensor | None = None,
        has_z_mol: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute absorbing-state masked diffusion cross-entropy loss in fp32."""
        bsz, seq_len = token_ids.shape
        device = token_ids.device
        v_mask = valid_mask.bool()
        sc_mask = (
            scaffold_mask.bool() & v_mask
            if scaffold_mask is not None
            else torch.zeros_like(v_mask)
        )
        target_mask = v_mask & (token_ids != BOS_TOKEN_ID) & (~sc_mask)

        t = torch.empty((bsz,), device=device, dtype=torch.float32).uniform_(0.05, 1.0)
        rand_u = torch.rand((bsz, seq_len), device=device, dtype=torch.float32)
        corrupted = target_mask & (rand_u < t.unsqueeze(1))

        # Guarantee >= 1 corrupted token for every row with non-empty target_mask.
        for b_i in range(bsz):
            if target_mask[b_i].any() and not corrupted[b_i].any():
                cand_pos = torch.nonzero(target_mask[b_i], as_tuple=False).squeeze(-1)
                pick = cand_pos[int(torch.randint(0, cand_pos.numel(), (1,), device=device).item())]
                corrupted[b_i, pick] = True

        noisy_ids = torch.where(
            corrupted, torch.full_like(token_ids, MASK_TOKEN_ID), token_ids.long()
        )
        logits = self.forward(
            token_ids=noisy_ids,
            valid_mask=v_mask,
            t=t,
            formula_cond=formula_cond,
            fp_probs=fp_probs,
            z_mol=z_mol,
            scaffold_mask=sc_mask,
            has_fp=has_fp,
            has_z_mol=has_z_mol,
        )

        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f32 = logits.float()
            targets = torch.where(v_mask, token_ids.long(), torch.full_like(token_ids, -100))
            targets = torch.where(corrupted, targets, torch.full_like(targets, -100))
            ce = F.cross_entropy(
                logits_f32.view(-1, self.cfg.vocab_size),
                targets.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(bsz, seq_len)
            mask_f = corrupted.float()
            per_row_cnt = mask_f.sum(dim=1).clamp(min=1.0)
            row_weights = 1.0 / t.clamp(min=0.10)
            row_loss = (ce * mask_f).sum(dim=1) / per_row_cnt
            has_any = (mask_f.sum(dim=1) > 0).float()
            loss = (row_loss * row_weights * has_any).sum() / has_any.sum().clamp(min=1.0)

            preds = logits_f32.argmax(dim=-1)
            correct = ((preds == token_ids.long()) & corrupted).float().sum()
            acc = correct / mask_f.sum().clamp(min=1.0)
        return loss, {
            "mask_acc": acc.detach(),
            "mean_t": t.mean().detach(),
            "num_masked": mask_f.sum().detach(),
        }

    def sample_with_budget_commit(
        self,
        target_heavy_vec: np.ndarray,
        h_count: int,
        rdbe: float,
        fp_probs: np.ndarray | None = None,
        z_mol: np.ndarray | None = None,
        scaffold_safe_blocks: Sequence[str] | None = None,
        num_samples: int = 1,
        sample_steps: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        """Sample SAFE strings via sequential budget-commit unmasking (100% heavy exact)."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        rng = np.random.default_rng(seed)

        target_hv = np.asarray(target_heavy_vec, dtype=np.int64)
        f_cond = build_formula_cond_tensor(
            heavy_vecs=target_hv[None, :],
            h_counts=np.array([h_count], dtype=np.float32),
            rdbes=np.array([rdbe], dtype=np.float32),
            device=device,
        )
        fp_t = (
            torch.as_tensor(fp_probs, dtype=torch.float32, device=device).unsqueeze(0)
            if fp_probs is not None
            else None
        )
        z_t = (
            torch.as_tensor(z_mol, dtype=torch.float32, device=device).unsqueeze(0)
            if z_mol is not None
            else None
        )
        has_fp_t = torch.tensor([fp_t is not None], dtype=torch.bool, device=device)
        has_z_t = torch.tensor([z_t is not None], dtype=torch.bool, device=device)

        scaf_token_pool: list[list[int]] = []
        if scaffold_safe_blocks:
            for blk in scaffold_safe_blocks:
                try:
                    tids = tokenize_safe(blk, add_bos_eos=False)
                    if tids:
                        scaf_token_pool.append(tids)
                except ValueError:
                    continue

        results: list[dict[str, Any]] = []
        with torch.no_grad():
            for idx_s in range(max(int(num_samples), 1)):
                scaf_ids = (
                    scaf_token_pool[idx_s % len(scaf_token_pool)]
                    if scaf_token_pool and (idx_s % 2 == 1)
                    else None
                )
                n_scaf = len(scaf_ids) if scaf_ids is not None else 0

                def _logit_fn(
                    cur_ids: np.ndarray,
                    step_idx: int,
                    total_steps: int,
                    _n_scaf: int = n_scaf,
                ) -> np.ndarray:
                    seq_l = int(cur_ids.shape[0])
                    t_val = max(0.05, 1.0 - float(step_idx) / float(max(total_steps, 1)))
                    ids_t = torch.as_tensor(cur_ids, dtype=torch.long, device=device).unsqueeze(0)
                    v_t = torch.ones((1, seq_l), dtype=torch.bool, device=device)
                    sc_t = torch.zeros((1, seq_l), dtype=torch.bool, device=device)
                    if _n_scaf > 0:
                        sc_t[0, 1 : min(1 + _n_scaf, seq_l)] = True
                    t_tens = torch.tensor([t_val], dtype=torch.float32, device=device)
                    out_logits = self.forward(
                        token_ids=ids_t,
                        valid_mask=v_t,
                        t=t_tens,
                        formula_cond=f_cond,
                        fp_probs=fp_t,
                        z_mol=z_t,
                        scaffold_mask=sc_t,
                        has_fp=has_fp_t,
                        has_z_mol=has_z_t,
                    )
                    arr = out_logits[0].detach().cpu().float().numpy()
                    if not np.all(np.isfinite(arr)):
                        arr = np.nan_to_num(arr, nan=0.0, posinf=20.0, neginf=-20.0)
                    return arr

                gen_ids = sequential_budget_commit_sample_from_logits(
                    target_heavy_vec=target_hv,
                    logit_fn=_logit_fn,
                    max_seq_len=self.cfg.max_seq_len,
                    num_steps=sample_steps,
                    scaffold_token_ids=scaf_ids,
                    rng=rng,
                    temperature=temperature,
                    top_k=top_k,
                )
                safe_str = detokenize_safe(gen_ids)
                # Evaluate pseudo-NLL of the completed SAFE sequence at low noise (t=0.1).
                g_t = torch.tensor([gen_ids], dtype=torch.long, device=device)
                gv_t = g_t != PAD_TOKEN_ID
                gs_t = torch.zeros_like(gv_t)
                if n_scaf > 0:
                    gs_t[0, 1 : min(1 + n_scaf, g_t.shape[1])] = True
                score_logits = self.forward(
                    token_ids=g_t,
                    valid_mask=gv_t,
                    t=torch.tensor([0.1], dtype=torch.float32, device=device),
                    formula_cond=f_cond,
                    fp_probs=fp_t,
                    z_mol=z_t,
                    scaffold_mask=gs_t,
                    has_fp=has_fp_t,
                    has_z_mol=has_z_t,
                )
                non_bos = gv_t & (g_t != BOS_TOKEN_ID)
                seq_nll = float(
                    F.cross_entropy(
                        score_logits[0].float(),
                        torch.where(non_bos[0], g_t[0], torch.full_like(g_t[0], -100)),
                        ignore_index=-100,
                    ).item()
                )
                results.append(
                    {
                        "token_ids": gen_ids,
                        "safe_str": safe_str,
                        "nll": seq_nll if math.isfinite(seq_nll) else 0.0,
                        "anchored": bool(scaf_ids is not None),
                    }
                )
        if was_training:
            self.train()
        return results


class SafeAutoregressiveDecoder(_SafeBaseTransformer):
    """Causal Formula/RDBE-constrained SAFE Transformer fallback (shared 128 vocab)."""

    def __init__(self, cfg: SafeDiffusionConfig | None = None) -> None:
        super().__init__(SafeDiffusionConfig() if cfg is None else cfg, is_causal=True)

    def compute_loss(
        self,
        token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        formula_cond: torch.Tensor,
        fp_probs: torch.Tensor | None = None,
        z_mol: torch.Tensor | None = None,
        scaffold_mask: torch.Tensor | None = None,
        has_fp: torch.Tensor | None = None,
        has_z_mol: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute shifted causal cross-entropy loss in fp32."""
        bsz, seq_len = token_ids.shape
        device = token_ids.device
        v_mask = valid_mask.bool()
        sc_mask = (
            scaffold_mask.bool() & v_mask
            if scaffold_mask is not None
            else torch.zeros_like(v_mask)
        )
        t_zero = torch.zeros((bsz,), device=device, dtype=torch.float32)

        logits = self.forward(
            token_ids=token_ids[:, :-1],
            valid_mask=v_mask[:, :-1],
            t=t_zero,
            formula_cond=formula_cond,
            fp_probs=fp_probs,
            z_mol=z_mol,
            scaffold_mask=sc_mask[:, :-1],
            has_fp=has_fp,
            has_z_mol=has_z_mol,
        )

        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f32 = logits.float()
            tgt_valid = v_mask[:, 1:] & (~sc_mask[:, 1:])
            targets = torch.where(
                tgt_valid, token_ids[:, 1:].long(), torch.full_like(token_ids[:, 1:], -100)
            )
            ce = F.cross_entropy(
                logits_f32.reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(bsz, seq_len - 1)
            mask_f = tgt_valid.float()
            loss = (ce * mask_f).sum() / mask_f.sum().clamp(min=1.0)
            preds = logits_f32.argmax(dim=-1)
            n_correct = ((preds == token_ids[:, 1:].long()) & tgt_valid).float().sum()
            acc = n_correct / mask_f.sum().clamp(min=1.0)
        return loss, {"ar_acc": acc.detach(), "num_tokens": mask_f.sum().detach()}

    def sample_with_budget_commit(
        self,
        target_heavy_vec: np.ndarray,
        h_count: int,
        rdbe: float,
        fp_probs: np.ndarray | None = None,
        z_mol: np.ndarray | None = None,
        scaffold_safe_blocks: Sequence[str] | None = None,
        num_samples: int = 1,
        sample_steps: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        """Autoregressively decode tokens under hard sequential atom budget enforcement."""
        _ = sample_steps
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        rng = np.random.default_rng(seed)

        target_hv = np.asarray(target_heavy_vec, dtype=np.int64)
        f_cond = build_formula_cond_tensor(
            heavy_vecs=target_hv[None, :],
            h_counts=np.array([h_count], dtype=np.float32),
            rdbes=np.array([rdbe], dtype=np.float32),
            device=device,
        )
        fp_t = (
            torch.as_tensor(fp_probs, dtype=torch.float32, device=device).unsqueeze(0)
            if fp_probs is not None
            else None
        )
        z_t = (
            torch.as_tensor(z_mol, dtype=torch.float32, device=device).unsqueeze(0)
            if z_mol is not None
            else None
        )
        has_fp_t = torch.tensor([fp_t is not None], dtype=torch.bool, device=device)
        has_z_t = torch.tensor([z_t is not None], dtype=torch.bool, device=device)

        scaf_token_pool: list[list[int]] = []
        if scaffold_safe_blocks:
            for blk in scaffold_safe_blocks:
                try:
                    tids = tokenize_safe(blk, add_bos_eos=False)
                    if tids:
                        scaf_token_pool.append(tids)
                except ValueError:
                    continue

        results: list[dict[str, Any]] = []
        with torch.no_grad():
            for idx_s in range(max(int(num_samples), 1)):
                ids: list[int] = [BOS_TOKEN_ID]
                rem = target_hv.copy()
                n_scaf = 0
                if scaf_token_pool and (idx_s % 2 == 1):
                    cand_sc = scaf_token_pool[idx_s % len(scaf_token_pool)]
                    sc_h = np.zeros((NUM_HEAVY_ELEMENTS,), dtype=np.int64)
                    for tid in cand_sc:
                        sc_h += DELTA_TABLE[tid].astype(np.int64)
                    diff = target_hv - sc_h
                    max_sc_len = len(cand_sc) + int(diff.sum()) + 2
                    if np.all(diff >= 0) and max_sc_len <= self.cfg.max_seq_len:
                        ids.extend(cand_sc)
                        rem = diff
                        n_scaf = len(cand_sc)

                nll_acc = 0.0
                n_pred = 0
                while len(ids) < self.cfg.max_seq_len:
                    rem_slots = self.cfg.max_seq_len - len(ids)
                    allow = compute_budget_allowed_mask(rem, remaining_masks=rem_slots)
                    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
                    v_t = torch.ones_like(ids_t, dtype=torch.bool)
                    sc_t = torch.zeros_like(ids_t, dtype=torch.bool)
                    if n_scaf > 0:
                        sc_t[0, 1 : 1 + n_scaf] = True
                    t_zero = torch.zeros((1,), dtype=torch.float32, device=device)
                    logits_all = self.forward(
                        token_ids=ids_t,
                        valid_mask=v_t,
                        t=t_zero,
                        formula_cond=f_cond,
                        fp_probs=fp_t,
                        z_mol=z_t,
                        scaffold_mask=sc_t,
                        has_fp=has_fp_t,
                        has_z_mol=has_z_t,
                    )
                    next_logits = logits_all[0, -1].detach().cpu().float().numpy()
                    if not np.all(np.isfinite(next_logits)):
                        next_logits = np.nan_to_num(next_logits, nan=0.0, posinf=20.0, neginf=-20.0)

                    masked = np.where(allow, next_logits.astype(np.float64), -1.0e9)
                    if top_k > 0 and int(np.sum(allow)) > top_k:
                        thresh = float(np.partition(masked, -top_k)[-top_k])
                        masked = np.where(masked >= thresh, masked, -1.0e9)
                    scaled = masked / max(float(temperature), 1.0e-4)
                    scaled -= float(np.max(scaled))
                    exp_v = np.where(allow & (masked > -1.0e8), np.exp(scaled), 0.0)
                    probs = exp_v / max(float(np.sum(exp_v)), 1.0e-12)
                    tok = (
                        int(np.argmax(probs))
                        if temperature <= 1.0e-5
                        else int(rng.choice(SAFE_VOCAB_SIZE, p=probs))
                    )
                    nll_acc += -math.log(max(float(probs[tok]), 1.0e-12))
                    n_pred += 1
                    ids.append(tok)
                    rem = rem - DELTA_TABLE[tok].astype(np.int64)
                    if tok in (EOS_TOKEN_ID, PAD_TOKEN_ID):
                        break

                results.append(
                    {
                        "token_ids": ids,
                        "safe_str": detokenize_safe(ids),
                        "nll": float(nll_acc / max(n_pred, 1)),
                        "anchored": bool(n_scaf > 0),
                    }
                )
        if was_training:
            self.train()
        return results


class SafeDiffusionSampler:
    """Adapter wrapping SafeDiffusionDecoder / AR decoder as SafeCandidateSampler."""

    def __init__(
        self,
        model: SafeDiffusionDecoder | SafeAutoregressiveDecoder,
        sample_steps: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        seed: int | None = 42,
    ) -> None:
        self.model = model
        self.sample_steps = int(sample_steps)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.seed = seed

    def sample(
        self,
        target_heavy_vec: np.ndarray,
        h_count: int,
        rdbe: float,
        z_mol: np.ndarray | None,
        fp_probs: np.ndarray,
        num_samples: int,
        scaffold_safe_blocks: Sequence[str] | None = None,
    ) -> list[SafeSampledCandidate]:
        """Generate SAFE candidates implementing the Torch-free retrieval protocol."""
        device = next(self.model.parameters()).device
        use_fp16 = device.type == "cuda"
        try:
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_fp16
            ):
                raw = self.model.sample_with_budget_commit(
                    target_heavy_vec=target_heavy_vec,
                    h_count=h_count,
                    rdbe=rdbe,
                    fp_probs=fp_probs,
                    z_mol=z_mol,
                    scaffold_safe_blocks=scaffold_safe_blocks,
                    num_samples=num_samples,
                    sample_steps=self.sample_steps,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    seed=self.seed,
                )
        except Exception:
            # Explicit fp32 fallback if T4 fp16 autocast encounters numerical instability.
            raw = self.model.sample_with_budget_commit(
                target_heavy_vec=target_heavy_vec,
                h_count=h_count,
                rdbe=rdbe,
                fp_probs=fp_probs,
                z_mol=z_mol,
                scaffold_safe_blocks=scaffold_safe_blocks,
                num_samples=num_samples,
                sample_steps=self.sample_steps,
                temperature=self.temperature,
                top_k=self.top_k,
                seed=self.seed,
            )

        out: list[SafeSampledCandidate] = []
        for item in raw:
            safe_str = str(item["safe_str"])
            if safe_str:
                out.append(
                    SafeSampledCandidate(
                        smiles=safe_str,
                        nll=float(item.get("nll", 0.0)),
                        anchored=bool(item.get("anchored", False)),
                    )
                )
        return out


__all__ = [
    "SafeAutoregressiveDecoder",
    "SafeDiffusionConfig",
    "SafeDiffusionDecoder",
    "SafeDiffusionSampler",
    "SafeDiffusionTaskConfig",
    "SafeDiffusionTrainConfig",
    "build_formula_cond_tensor",
]
