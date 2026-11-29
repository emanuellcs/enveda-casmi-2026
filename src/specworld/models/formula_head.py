"""Stage 1 ~2.5M Formula Cross-Attention Head, halogen gating, calibration, and Top-K."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from specworld.chemistry.adducts import canonicalize_adduct_name, get_adduct_spec, ppm_error
from specworld.chemistry.formula import (
    ALL_FORMULA_ELEMENTS,
    CORE_ELEMENTS,
    FormulaCandidate,
    SpectrumMassObs,
    compute_consensus_neutral_mass,
    compute_rdbe,
    enumerate_formulas,
    exact_neutral_mass_from_formula,
    format_hill_formula,
    parse_formula,
    score_formula_subformula_coverage,
)
from specworld.config import BaseConfig
from specworld.data.datasets import AUX_ELEMENTS
from specworld.models.layers import FP32LayerNorm, RMSNorm, SwiGLU, mask_fill_value

FORMULA_CAND_FEAT_DIM: int = 32
_GATED_EXTRAS: tuple[str, ...] = ("F", "Cl", "Br", "I", "B", "Si")
_HALOGEN_NEUTRAL_LOSSES: tuple[tuple[str, float], ...] = (
    ("F", 20.006228),   # HF
    ("F", 49.996806),   # CF2
    ("F", 68.995209),   # CF3
    ("F", 70.003034),   # CHF3
    ("Cl", 35.976678),  # HCl
    ("Br", 79.926163),  # HBr
    ("I", 127.912297),  # HI
)
_HALOGEN_FRAGMENT_IONS: tuple[tuple[str, float, str | None], ...] = (
    ("F", 68.995209, "positive"),
    ("Cl", 34.969401, "negative"),
    ("Br", 78.918886, "negative"),
    ("I", 126.905020, "negative"),
)


class FormulaHeadConfig(BaseModel):
    """Architecture and Stage 1 enumeration hyperparameters (~2.5M params by default)."""

    model_config = ConfigDict(extra="forbid")

    d_mol: int = 512
    d_aux: int = 32
    cand_feat_dim: int = FORMULA_CAND_FEAT_DIM
    d_head: int = 256
    n_heads: int = 8
    n_layers: int = 2
    d_ff: int = 640
    num_ctx_tokens: int = 4
    dropout: float = 0.1
    temp_min: float = 0.1
    temp_max: float = 10.0
    c_max: int = 256
    halogen_prob_threshold: float = 0.05


class FormulaHeadTrainConfig(BaseModel):
    """Training, calibration, and P3 validation gate configuration."""

    model_config = ConfigDict(extra="forbid")

    world_model_checkpoint: str | None = None
    db_formula_parquet: str | None = None
    epochs: int = 15
    batch_size: int = 64
    lr: float = 5.0e-4
    min_lr: float = 1.0e-5
    weight_decay: float = 0.02
    warmup_ratio: float = 0.05
    grad_clip_norm: float = 1.0
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    early_stop_patience: int = 3
    calibrate_temperature: bool = True
    s_max: int = 16
    max_spectra_per_bag_subformula: int = 4
    val_recall5_gate: float = 0.93
    val_fluorinated_recall5_gate: float = 0.88
    max_train_bags: int | None = None
    max_val_bags: int | None = None


class FormulaHeadTaskConfig(BaseConfig):
    """Top-level configuration schema for Stage 1 FormulaCrossAttentionHead training."""

    model_config = ConfigDict(extra="forbid")

    model: FormulaHeadConfig = Field(default_factory=FormulaHeadConfig)
    train: FormulaHeadTrainConfig = Field(default_factory=FormulaHeadTrainConfig)


@dataclass(frozen=True)
class Stage1SpectrumInput:
    """Single preprocessed spectrum view for Stage 1 consensus and subformula scoring."""

    precursor_mz: float
    adduct: str
    peak_mzs: np.ndarray
    peak_ints: np.ndarray
    iso_flags: np.ndarray | None = None
    iso_p2_flags: np.ndarray | None = None
    base_peak_intensity: float | None = None
    quality_weight: float = 1.0


@dataclass(frozen=True)
class FormulaCandidateBatchItem:
    """Candidate formula table and [C, 32] feature matrix for one molecule bag."""

    molecule_id: str
    metric_ik14: str
    consensus_mass: float
    sigma_ppm: float
    formulas: list[str]
    cand_feats: np.ndarray
    target_idx: int
    true_formula: str | None
    has_fluorine: bool
    gated_elements: tuple[str, ...]
    z_mol: np.ndarray | None = None
    aux_preds: np.ndarray | None = None


@dataclass(frozen=True)
class FormulaHeadOutput:
    """Unnormalized logits, temperature-scaled logits, and posteriors over candidates."""

    raw_scores: torch.Tensor
    calibrated_logits: torch.Tensor
    probs: torch.Tensor
    temperature: torch.Tensor


@dataclass(frozen=True)
class TopKFormulaSelection:
    """Adaptive Top-K_f formula selection and posterior entropy for Stage 2 propagation."""

    formulas: list[str]
    probs: list[float]
    entropy: float
    k_selected: int


def detect_diagnostic_halogen_signals(
    bag_spectra: Sequence[Stage1SpectrumInput],
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.005,
) -> dict[str, bool]:
    """Detect F/Cl/Br/I signatures from +2 isotopes, halogen neutral losses, and halides."""
    detected: dict[str, bool] = {"F": False, "Cl": False, "Br": False, "I": False}
    for sp in bag_spectra:
        mzs = np.asarray(sp.peak_mzs, dtype=np.float64)
        ints = np.asarray(sp.peak_ints, dtype=np.float64)
        if mzs.size == 0 or ints.size != mzs.size:
            continue

        if sp.iso_p2_flags is not None and bool(np.any(np.asarray(sp.iso_p2_flags, dtype=bool))):
            detected["Cl"] = True
            detected["Br"] = True

        spec = get_adduct_spec(sp.adduct)
        ion_mode = spec.ion_mode if spec is not None else None
        canon_add = canonicalize_adduct_name(sp.adduct)

        # Normalize peak intensities relative to max peak for prominent neutral-loss pair screening.
        max_int = float(np.max(ints)) if ints.size > 0 else 0.0
        rel_ints = ints / max(max_int, 1.0e-12)
        prominent_mask = (mzs > 0.0) & (rel_ints >= 0.02)
        prom_mzs = mzs[prominent_mask]

        # Check characteristic fragment halide/CF3+ ions.
        for elem, target_mz, req_mode in _HALOGEN_FRAGMENT_IONS:
            if req_mode is not None and ion_mode is not None and ion_mode != req_mode:
                continue
            if elem == "Cl" and canon_add == "[M+Cl]-":
                continue
            tol = max(min_da_tol, ppm_tol * 1.0e-6 * target_mz)
            if bool(np.any(np.abs(mzs - target_mz) <= tol)):
                detected[elem] = True

        # Check neutral losses from precursor m/z and between prominent peaks.
        prec_losses = float(sp.precursor_mz) - mzs[mzs > 0.0]
        pair_diffs = (
            prom_mzs[:, None] - prom_mzs[None, :]
            if prom_mzs.size >= 2
            else np.zeros((0, 0), dtype=np.float64)
        )
        for elem, nl_mass in _HALOGEN_NEUTRAL_LOSSES:
            prec_tol = max(min_da_tol, ppm_tol * 1.0e-6 * max(float(sp.precursor_mz), nl_mass))
            if bool(np.any(np.abs(prec_losses - nl_mass) <= prec_tol)):
                detected[elem] = True
                continue
            if pair_diffs.size > 0:
                hi_tol = np.maximum(
                    min_da_tol, ppm_tol * 1.0e-6 * np.maximum(prom_mzs[:, None], 1.0)
                )
                if bool(np.any((pair_diffs > 0.0) & (np.abs(pair_diffs - nl_mass) <= hi_tol))):
                    detected[elem] = True
    return detected


def select_gated_elements(
    p_elem_10: Sequence[float] | np.ndarray,
    diagnostic_halogens: Mapping[str, bool] | None = None,
    prob_threshold: float = 0.05,
) -> tuple[str, ...]:
    """Select CORE_ELEMENTS plus gated heteroatoms/halogens from aux probs and MS2 cues."""
    probs = np.asarray(p_elem_10, dtype=np.float64)
    if probs.shape[0] != len(AUX_ELEMENTS):
        raise ValueError(f"Expected length-{len(AUX_ELEMENTS)} element probs, got {probs.shape}")

    diag = {} if diagnostic_halogens is None else diagnostic_halogens
    allowed = list(CORE_ELEMENTS)
    aux_idx = {elem: i for i, elem in enumerate(AUX_ELEMENTS)}
    for elem in _GATED_EXTRAS:
        p_val = float(probs[aux_idx[elem]])
        if p_val >= prob_threshold or bool(diag.get(elem, False)):
            allowed.append(elem)
    return tuple(allowed)


def compute_element_log_likelihood(
    counts: Mapping[str, int],
    p_elem_10: Sequence[float] | np.ndarray,
) -> float:
    """Evaluate Bernoulli log-likelihood of candidate elements under z_mol aux probabilities."""
    probs = np.clip(np.asarray(p_elem_10, dtype=np.float64), 1.0e-4, 1.0 - 1.0e-4)
    ll = 0.0
    for idx, elem in enumerate(AUX_ELEMENTS):
        p = float(probs[idx])
        ll += math.log(p) if counts.get(elem, 0) > 0 else math.log(1.0 - p)
    return float(ll)


def featurize_formula_candidate(
    cand: FormulaCandidate,
    sigma_ppm: float,
    sub_cov: float,
    sub_ppm: float,
    log_pi_bio: float,
    elem_ll: float,
) -> np.ndarray:
    """Build 32-dim numerical feature vector for one formula candidate."""
    vec = np.zeros((FORMULA_CAND_FEAT_DIM,), dtype=np.float32)
    for i, elem in enumerate(ALL_FORMULA_ELEMENTS):
        cnt = int(cand.counts.get(elem, 0))
        vec[i] = float(math.log1p(max(cnt, 0)))
        vec[12 + i] = 1.0 if cnt > 0 else 0.0

    scale_ppm = max(float(sigma_ppm), 10.0)
    vec[24] = float(np.clip(cand.ppm_error / scale_ppm, -5.0, 5.0))
    vec[25] = float(np.clip(abs(cand.ppm_error) / scale_ppm, 0.0, 5.0))
    vec[26] = float(np.clip(sub_cov, 0.0, 1.0))
    vec[27] = float(np.clip(sub_ppm / 20.0, 0.0, 2.0))
    vec[28] = float(np.clip(cand.rdbe / 20.0, -0.2, 3.0))
    vec[29] = float(np.clip(log_pi_bio / 10.0, -3.0, 1.0))
    vec[30] = 1.0 if cand.from_db_union else 0.0
    vec[31] = float(np.clip(elem_ll / 10.0, -5.0, 1.0))
    return vec


def build_stage1_formula_candidates(
    molecule_id: str,
    metric_ik14: str,
    bag_spectra: Sequence[Stage1SpectrumInput],
    aux_preds_32: Sequence[float] | np.ndarray,
    z_mol: np.ndarray | None = None,
    formula_log_priors: Mapping[str, float] | None = None,
    db_formula_set: Sequence[tuple[str, float]] | None = None,
    c_max: int = 256,
    halogen_prob_threshold: float = 0.05,
    max_spectra_subformula: int = 4,
    true_formula: str | None = None,
    inject_true_if_missing: bool = False,
) -> FormulaCandidateBatchItem:
    """Run consensus mass, halogen gating, DB union, pre-prune, and MS2 subformula scoring."""
    if not bag_spectra:
        raise ValueError("bag_spectra must contain at least one spectrum")

    mass_obs = [
        SpectrumMassObs(
            precursor_mz=float(sp.precursor_mz),
            adduct=sp.adduct,
            base_peak_intensity=sp.base_peak_intensity,
        )
        for sp in bag_spectra
    ]
    consensus = compute_consensus_neutral_mass(mass_obs)
    aux_arr = np.asarray(aux_preds_32, dtype=np.float64)
    p_elem_10 = 1.0 / (1.0 + np.exp(-np.clip(aux_arr[:10], -30.0, 30.0)))
    diag_halogens = detect_diagnostic_halogen_signals(bag_spectra)
    allowed_elems = select_gated_elements(
        p_elem_10=p_elem_10,
        diagnostic_halogens=diag_halogens,
        prob_threshold=halogen_prob_threshold,
    )

    observed_adducts = [sp.adduct for sp in bag_spectra]
    enum_ppm = max(15.0, 1.5 * consensus.sigma_ppm)
    targets = [consensus.consensus_mass, *consensus.secondary_masses]

    merged_cands: dict[str, FormulaCandidate] = {}
    for mass_t in targets:
        if mass_t <= 0.0:
            continue
        hits = enumerate_formulas(
            target_mass=mass_t,
            ppm_tol=enum_ppm,
            allowed_elements=allowed_elems,
            observed_adducts=observed_adducts,
            db_formula_set=db_formula_set,
            auto_widen_ppm=25.0,
            max_candidates=max(c_max * 2, 512),
        )
        for cand in hits:
            prev = merged_cands.get(cand.formula)
            if prev is None or abs(cand.ppm_error) < abs(prev.ppm_error):
                merged_cands[cand.formula] = cand

    default_log_pi = -14.0 if formula_log_priors is not None else -10.0

    def _fast_score(cand: FormulaCandidate) -> float:
        lpi = (
            float(formula_log_priors.get(cand.formula, default_log_pi))
            if formula_log_priors is not None
            else default_log_pi
        )
        ell = compute_element_log_likelihood(cand.counts, p_elem_10)
        ppm_term = -0.5 * (cand.ppm_error / max(consensus.sigma_ppm, 10.0)) ** 2
        return float(ppm_term + lpi + ell)

    sorted_cands = sorted(
        merged_cands.values(),
        key=lambda c: (-_fast_score(c), abs(c.ppm_error), c.formula),
    )
    pruned = sorted_cands[: max(c_max, 1)]

    canon_true: str | None = None
    has_f = False
    if true_formula:
        try:
            true_counts = parse_formula(true_formula)
            canon_true = format_hill_formula(true_counts)
            has_f = true_counts.get("F", 0) > 0
            if inject_true_if_missing and canon_true and all(
                c.formula != canon_true for c in pruned
            ):
                exact_m = exact_neutral_mass_from_formula(true_counts)
                inj = FormulaCandidate(
                    formula=canon_true,
                    counts=true_counts,
                    exact_mass=exact_m,
                    ppm_error=ppm_error(consensus.consensus_mass, exact_m),
                    rdbe=compute_rdbe(true_counts),
                    from_db_union=False,
                )
                if len(pruned) >= max(c_max, 1):
                    pruned[-1] = inj
                else:
                    pruned.append(inj)
        except ValueError:
            canon_true = None

    # Order spectra by quality_weight descending and limit expensive subformula search to top K.
    scored_spectra = [
        sp for sp in sorted(bag_spectra, key=lambda s: -float(s.quality_weight))
        if get_adduct_spec(sp.adduct) is not None
    ][: max(max_spectra_subformula, 1)]

    feats_list: list[np.ndarray] = []
    formula_strs: list[str] = []
    target_idx = -1
    for c_i, cand in enumerate(pruned):
        formula_strs.append(cand.formula)
        if canon_true is not None and cand.formula == canon_true:
            target_idx = c_i

        w_sum = 0.0
        cov_sum = 0.0
        ppm_sum = 0.0
        for sp in scored_spectra:
            res = score_formula_subformula_coverage(
                formula_counts=cand.counts,
                peak_mzs=sp.peak_mzs,
                peak_ints=sp.peak_ints,
                adduct=sp.adduct,
                iso_flags=sp.iso_flags,
                ppm_tol=15.0,
                min_da_tol=0.005,
            )
            qw = max(float(sp.quality_weight), 1.0e-3)
            w_sum += qw
            cov_sum += qw * res.explained_intensity_fraction
            ppm_sum += qw * res.weighted_mean_abs_ppm
        sub_cov = cov_sum / w_sum if w_sum > 0.0 else 0.0
        sub_ppm = ppm_sum / w_sum if w_sum > 0.0 else 0.0
        lpi = (
            float(formula_log_priors.get(cand.formula, default_log_pi))
            if formula_log_priors is not None
            else default_log_pi
        )
        ell = compute_element_log_likelihood(cand.counts, p_elem_10)
        feats_list.append(
            featurize_formula_candidate(
                cand=cand,
                sigma_ppm=consensus.sigma_ppm,
                sub_cov=sub_cov,
                sub_ppm=sub_ppm,
                log_pi_bio=lpi,
                elem_ll=ell,
            )
        )

    feat_mat = (
        np.stack(feats_list, axis=0)
        if feats_list
        else np.zeros((0, FORMULA_CAND_FEAT_DIM), dtype=np.float32)
    )
    return FormulaCandidateBatchItem(
        molecule_id=molecule_id,
        metric_ik14=metric_ik14,
        consensus_mass=float(consensus.consensus_mass),
        sigma_ppm=float(consensus.sigma_ppm),
        formulas=formula_strs,
        cand_feats=feat_mat,
        target_idx=target_idx,
        true_formula=canon_true,
        has_fluorine=has_f,
        gated_elements=allowed_elems,
        z_mol=None if z_mol is None else np.asarray(z_mol, dtype=np.float32),
        aux_preds=aux_arr.astype(np.float32),
    )


class _FormulaCrossAttnLayer(nn.Module):
    """Self-attention over candidate formulas + cross-attention onto molecule context."""

    def __init__(
        self,
        d_head: int = 256,
        n_heads: int = 8,
        d_ff: int = 640,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_head % n_heads != 0:
            raise ValueError(f"d_head={d_head} must be divisible by n_heads={n_heads}")
        self.d_head = int(d_head)
        self.n_heads = int(n_heads)
        self.head_dim = d_head // n_heads

        self.norm_sa = FP32LayerNorm(d_head)
        self.sa_qkv = nn.Linear(d_head, 3 * d_head, bias=False)
        self.sa_q_norm = RMSNorm(self.head_dim)
        self.sa_k_norm = RMSNorm(self.head_dim)
        self.sa_out = nn.Linear(d_head, d_head)

        self.norm_ca = FP32LayerNorm(d_head)
        self.norm_ctx = FP32LayerNorm(d_head)
        self.ca_q = nn.Linear(d_head, d_head, bias=False)
        self.ca_kv = nn.Linear(d_head, 2 * d_head, bias=False)
        self.ca_q_norm = RMSNorm(self.head_dim)
        self.ca_k_norm = RMSNorm(self.head_dim)
        self.ca_out = nn.Linear(d_head, d_head)

        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)
        self.norm_ffn = FP32LayerNorm(d_head)
        self.ffn = SwiGLU(d_head, d_ff, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,
        ctx: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_cand, _ = h.shape
        h_sa = self.norm_sa(h)
        qkv = self.sa_qkv(h_sa).view(bsz, n_cand, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.sa_q_norm(q).transpose(1, 2)
        k = self.sa_k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        logits_sa = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits_sa = logits_sa.masked_fill(
            ~cand_mask[:, None, None, :], mask_fill_value(logits_sa.dtype)
        )
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            attn_sa = self.attn_drop(F.softmax(logits_sa.float(), dim=-1))
        ctx_sa = torch.matmul(attn_sa.to(dtype=v.dtype), v)
        ctx_sa = ctx_sa.transpose(1, 2).contiguous().view(bsz, n_cand, self.d_head)
        h = torch.where(cand_mask.unsqueeze(-1), h + self.res_drop(self.sa_out(ctx_sa)), 0.0)

        # Cross-attention onto molecule context tokens [B, K_ctx, d_head].
        n_ctx = ctx.shape[1]
        q_c = self.ca_q(self.norm_ca(h)).view(bsz, n_cand, self.n_heads, self.head_dim)
        kv_c = (
            self.ca_kv(self.norm_ctx(ctx))
            .view(bsz, n_ctx, 2, self.n_heads, self.head_dim)
            .unbind(dim=2)
        )
        k_c, v_c = kv_c[0], kv_c[1]
        q_c = self.ca_q_norm(q_c).transpose(1, 2)
        k_c = self.ca_k_norm(k_c).transpose(1, 2)
        v_c = v_c.transpose(1, 2)

        logits_ca = torch.matmul(q_c, k_c.transpose(-2, -1)) / math.sqrt(self.head_dim)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            attn_ca = self.attn_drop(F.softmax(logits_ca.float(), dim=-1))
        out_ca = torch.matmul(attn_ca.to(dtype=v_c.dtype), v_c)
        out_ca = out_ca.transpose(1, 2).contiguous().view(bsz, n_cand, self.d_head)
        h = torch.where(cand_mask.unsqueeze(-1), h + self.res_drop(self.ca_out(out_ca)), 0.0)

        h = torch.where(cand_mask.unsqueeze(-1), h + self.res_drop(self.ffn(self.norm_ffn(h))), 0.0)
        return h


class FormulaCrossAttentionHead(nn.Module):
    """~2.5M cross-attention ranker over formula candidates conditioned on frozen WorldModel."""

    log_temperature: torch.Tensor

    def __init__(self, cfg: FormulaHeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = FormulaHeadConfig() if cfg is None else cfg
        self.d_head = int(self.cfg.d_head)
        self.num_ctx_tokens = int(self.cfg.num_ctx_tokens)

        self.cand_embedder = nn.Sequential(
            nn.Linear(self.cfg.cand_feat_dim, self.d_head),
            nn.GELU(),
            nn.Linear(self.d_head, self.d_head),
        )
        self.cand_norm = FP32LayerNorm(self.d_head)

        self.mol_ctx_builder = nn.Sequential(
            nn.Linear(self.cfg.d_mol + self.cfg.d_aux, self.d_head),
            nn.GELU(),
            nn.Linear(self.d_head, self.num_ctx_tokens * self.d_head),
        )
        self.ctx_norm = FP32LayerNorm(self.d_head)

        self.layers = nn.ModuleList(
            [
                _FormulaCrossAttnLayer(
                    d_head=self.d_head,
                    n_heads=self.cfg.n_heads,
                    d_ff=self.cfg.d_ff,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.out_norm = FP32LayerNorm(self.d_head)
        self.score_head = nn.Linear(self.d_head, 1, bias=False)
        self.register_buffer("log_temperature", torch.zeros((), dtype=torch.float32))

    def parameter_count(self) -> int:
        """Return exact trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def temperature_value(self) -> float:
        """Return calibrated scalar softmax temperature clamped to [temp_min, temp_max]."""
        val = float(torch.exp(self.log_temperature.detach()).item())
        return float(min(max(val, self.cfg.temp_min), self.cfg.temp_max))

    def forward(
        self,
        z_mol: torch.Tensor,
        aux_preds: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> FormulaHeadOutput:
        """Score [B, C, 32] candidate formulas under frozen [B, d_mol] + [B, 32] context."""
        bsz = z_mol.shape[0]
        target_dtype = next(self.cand_embedder.parameters()).dtype

        zm_safe = torch.nan_to_num(z_mol.float(), nan=0.0, posinf=0.0, neginf=0.0).to(
            dtype=target_dtype
        )
        aux_safe = torch.nan_to_num(aux_preds.float(), nan=0.0, posinf=0.0, neginf=0.0).to(
            dtype=target_dtype
        )
        cand_safe = torch.where(
            cand_mask.unsqueeze(-1),
            torch.nan_to_num(cand_feats.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).to(dtype=target_dtype)

        ctx = self.mol_ctx_builder(torch.cat([zm_safe, aux_safe], dim=-1)).view(
            bsz, self.num_ctx_tokens, self.d_head
        )
        ctx = self.ctx_norm(ctx)

        h = torch.where(cand_mask.unsqueeze(-1), self.cand_norm(self.cand_embedder(cand_safe)), 0.0)
        for layer in self.layers:
            h = layer(h, ctx, cand_mask)

        h_out = torch.where(cand_mask.unsqueeze(-1), self.out_norm(h), 0.0)
        raw_scores = self.score_head(h_out).squeeze(-1).float()
        raw_scores = torch.where(cand_mask, raw_scores, 0.0)

        log_min = math.log(self.cfg.temp_min)
        log_max = math.log(self.cfg.temp_max)
        with torch.amp.autocast(device_type=raw_scores.device.type, enabled=False):
            temp_t = torch.exp(self.log_temperature.float().clamp(log_min, log_max))
            cal_logits = raw_scores / temp_t
            has_any = cand_mask.any(dim=-1, keepdim=True)
            masked_logits = torch.where(cand_mask, cal_logits, float("-inf"))
            safe_logits = torch.where(has_any, masked_logits, 0.0)
            probs = torch.where(has_any & cand_mask, F.softmax(safe_logits, dim=-1), 0.0)

        return FormulaHeadOutput(
            raw_scores=raw_scores,
            calibrated_logits=cal_logits,
            probs=probs,
            temperature=temp_t,
        )


def compute_formula_listwise_loss(
    calibrated_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    target_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute listwise cross-entropy strictly over valid rows whose ground truth is present."""
    valid_rows = (target_idx >= 0) & cand_mask.any(dim=-1)
    if not torch.any(valid_rows):
        return calibrated_logits.float().sum() * 0.0
    logits_sel = calibrated_logits[valid_rows].float()
    mask_sel = cand_mask[valid_rows]
    tgt_sel = target_idx[valid_rows]
    masked = torch.where(mask_sel, logits_sel, float("-inf"))
    return F.cross_entropy(masked, tgt_sel)


def fit_temperature(
    model: FormulaCrossAttentionHead,
    raw_scores: torch.Tensor,
    cand_mask: torch.Tensor,
    target_idx: torch.Tensor,
    steps: int = 150,
    lr: float = 0.05,
) -> tuple[float, float, float]:
    """Post-hoc fit scalar softmax temperature T_f minimizing validation NLL."""
    valid_rows = (target_idx >= 0) & cand_mask.any(dim=-1)
    if not torch.any(valid_rows):
        t_cur = model.temperature_value()
        return t_cur, 0.0, 0.0

    raw_v = raw_scores[valid_rows].detach().float()
    mask_v = cand_mask[valid_rows]
    tgt_v = target_idx[valid_rows]
    log_min = math.log(model.cfg.temp_min)
    log_max = math.log(model.cfg.temp_max)

    with torch.no_grad():
        t_init = torch.exp(model.log_temperature.detach().float().clamp(log_min, log_max))
        nll_before = float(
            F.cross_entropy(torch.where(mask_v, raw_v / t_init, float("-inf")), tgt_v).item()
        )

    log_t = nn.Parameter(
        model.log_temperature.detach().clone().to(device=raw_v.device, dtype=torch.float32)
    )
    opt = torch.optim.Adam([log_t], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        temp_cur = torch.exp(log_t.clamp(log_min, log_max))
        loss = F.cross_entropy(torch.where(mask_v, raw_v / temp_cur, float("-inf")), tgt_v)
        loss.backward()
        opt.step()

    with torch.no_grad():
        clamped_log_t = log_t.detach().clamp(log_min, log_max)
        model.log_temperature.copy_(clamped_log_t.to(device=model.log_temperature.device))
        temp_final = torch.exp(clamped_log_t)
        nll_after = float(
            F.cross_entropy(torch.where(mask_v, raw_v / temp_final, float("-inf")), tgt_v).item()
        )
    return float(temp_final.item()), nll_before, nll_after


def select_top_k_formulas(
    formulas: Sequence[str],
    probs: Sequence[float] | np.ndarray,
    consensus_mass: float,
    small_mass_k_cap: int = 5,
    high_mass_k_cap: int = 8,
    mass_threshold: float = 500.0,
    cum_prob_target: float = 0.995,
    top1_early_stop: float = 0.98,
    min_k: int = 3,
) -> TopKFormulaSelection:
    """Apply Section 2.3 adaptive Top-K_f formula propagation rule."""
    n_cands = len(formulas)
    prob_arr = np.asarray(probs, dtype=np.float64)
    if len(prob_arr) != n_cands:
        raise ValueError("formulas and probs must have equal length")
    if n_cands == 0:
        return TopKFormulaSelection(formulas=[], probs=[], entropy=0.0, k_selected=0)

    order = np.argsort(-prob_arr, kind="mergesort")
    sorted_f = [str(formulas[int(i)]) for i in order]
    sorted_p = np.maximum(prob_arr[order], 0.0)
    p_sum = float(sorted_p.sum())
    norm_p = sorted_p / p_sum if p_sum > 0.0 else np.full_like(sorted_p, 1.0 / float(n_cands))

    pos_p = norm_p[norm_p > 1.0e-12]
    ent = float(-np.sum(pos_p * np.log(pos_p))) if pos_p.size > 0 else 0.0

    k_cap = min(small_mass_k_cap if consensus_mass <= mass_threshold else high_mass_k_cap, n_cands)
    if float(norm_p[0]) > top1_early_stop:
        k_sel = 1
    else:
        eff_min = min(min_k, k_cap)
        cum = 0.0
        k_sel = k_cap
        for k_i in range(k_cap):
            cum += float(norm_p[k_i])
            if (k_i + 1) >= eff_min and cum >= cum_prob_target:
                k_sel = k_i + 1
                break

    return TopKFormulaSelection(
        formulas=sorted_f[:k_sel],
        probs=[float(x) for x in norm_p[:k_sel].tolist()],
        entropy=ent,
        k_selected=k_sel,
    )


def collate_formula_examples(items: Sequence[FormulaCandidateBatchItem]) -> dict[str, Any]:
    """Collate variable-length candidate tables into padded [B, C, 32] tensors + bool mask."""
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty formula example batch")
    first = items[0]
    if first.z_mol is None or first.aux_preds is None:
        raise ValueError("FormulaCandidateBatchItem must carry z_mol and aux_preds for collation")

    d_mol = int(first.z_mol.shape[0])
    d_aux = int(first.aux_preds.shape[0])
    c_pad = max(max(item.cand_feats.shape[0] for item in items), 1)

    z_mol = torch.zeros((bsz, d_mol), dtype=torch.float32)
    aux_preds = torch.zeros((bsz, d_aux), dtype=torch.float32)
    cand_feats = torch.zeros((bsz, c_pad, FORMULA_CAND_FEAT_DIM), dtype=torch.float32)
    cand_mask = torch.zeros((bsz, c_pad), dtype=torch.bool)
    target_idx = torch.full((bsz,), -1, dtype=torch.int64)

    for b_i, item in enumerate(items):
        assert item.z_mol is not None and item.aux_preds is not None
        z_mol[b_i] = torch.from_numpy(item.z_mol)
        aux_preds[b_i] = torch.from_numpy(item.aux_preds)
        nc = int(item.cand_feats.shape[0])
        if nc > 0:
            cand_feats[b_i, :nc] = torch.from_numpy(item.cand_feats)
            cand_mask[b_i, :nc] = True
        target_idx[b_i] = int(item.target_idx)

    return {
        "molecule_ids": [item.molecule_id for item in items],
        "metric_ik14s": [item.metric_ik14 for item in items],
        "z_mol": z_mol,
        "aux_preds": aux_preds,
        "cand_feats": cand_feats,
        "cand_mask": cand_mask,
        "target_idx": target_idx,
        "has_fluorine": [item.has_fluorine for item in items],
    }
