"""Vectorized Stage 2A bitwise LLR + int8 z_graph candidate prescreening for Engine B."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from specworld.chemistry.adducts import ppm_error
from specworld.chemistry.fingerprints import (
    block_weighted_llr_scores,
    calibrate_fp_probs,
    subset_llr_scores,
    unpack_fingerprint,
)
from specworld.retrieval.structure_index import (
    BioCoreRecord,
    EngineBStructureIndex,
    PubChemTailRecord,
    dequantize_z_graph_dot,
)


@dataclass(frozen=True)
class EngineBCandidate:
    """Scored Class 2 structure candidate from Bio-Core+ bypass or PubChem tail shards."""

    metric_ik14: str
    canonical_smiles: str
    formula: str
    exact_mass: float
    ppm_error: float
    cos_zmol_zgraph: float
    fp_llr_blk: float
    log_bio_prior: float
    np_likeness: float
    sa_score: float
    stage2a_score: float
    route_source: str


def _safe_zscore(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return np.zeros_like(arr, dtype=np.float64)
    std = float(np.std(arr))
    if std <= 1.0e-8:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / std


def score_biocore_candidates(
    records: Sequence[BioCoreRecord],
    neutral_mass: float,
    z_mol: np.ndarray | None,
    fp_logits: np.ndarray,
    bit_priors: np.ndarray,
    block_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    fp_temp: float = 1.0,
    fp_clamp_eps: float = 0.01,
    w_cos: float = 1.0,
    w_llr: float = 0.25,
    w_bio: float = 0.1,
) -> list[EngineBCandidate]:
    """Score Bio-Core+ records via vectorized 4096-bit Bayesian LLR + int8 z_graph dot."""
    if not records:
        return []

    packed = np.stack([rec.fp_packed for rec in records], axis=0)
    cand_bits = unpack_fingerprint(packed)
    pred_probs = calibrate_fp_probs(fp_logits, temperatures=fp_temp, clamp_eps=fp_clamp_eps)
    llr_vals = block_weighted_llr_scores(
        cand_bits,
        pred_probs=pred_probs,
        bit_priors=bit_priors,
        block_weights=block_weights,
    )

    if z_mol is not None and records[0].z_graph_int8.size > 0:
        q_int8 = np.stack([rec.z_graph_int8 for rec in records], axis=0)
        scales = np.asarray([rec.z_graph_scale for rec in records], dtype=np.float32)
        cos_vals = dequantize_z_graph_dot(z_mol, q_int8, scales).astype(np.float64)
    else:
        cos_vals = np.zeros((len(records),), dtype=np.float64)

    log_bios = np.asarray([rec.log_bio_prior for rec in records], dtype=np.float64)
    if len(records) >= 2:
        blend = (
            float(w_cos) * _safe_zscore(cos_vals)
            + float(w_llr) * _safe_zscore(llr_vals)
            + float(w_bio) * _safe_zscore(log_bios)
        )
    else:
        blend = float(w_cos) * cos_vals + float(w_llr) * llr_vals + float(w_bio) * log_bios

    out: list[EngineBCandidate] = []
    for rec, cos_v, llr_v, sc_v in zip(records, cos_vals, llr_vals, blend, strict=True):
        err = ppm_error(neutral_mass, rec.exact_mass) if rec.exact_mass > 0.0 else 0.0
        out.append(
            EngineBCandidate(
                metric_ik14=rec.metric_ik14,
                canonical_smiles=rec.canonical_smiles,
                formula=rec.formula,
                exact_mass=rec.exact_mass,
                ppm_error=float(err),
                cos_zmol_zgraph=float(cos_v),
                fp_llr_blk=float(llr_v),
                log_bio_prior=rec.log_bio_prior,
                np_likeness=rec.np_likeness,
                sa_score=rec.sa_score,
                stage2a_score=float(sc_v),
                route_source="biocore_bypass",
            )
        )
    out.sort(key=lambda c: (-c.stage2a_score, abs(c.ppm_error), c.metric_ik14))
    return out


def score_pubchem_tail_candidates(
    records: Sequence[PubChemTailRecord],
    neutral_mass: float,
    fp_logits: np.ndarray,
    bit_priors: np.ndarray,
    top1024_bit_indices: np.ndarray,
    block_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    fp_temp: float = 1.0,
    fp_clamp_eps: float = 0.01,
    w_llr: float = 0.25,
    w_bio: float = 0.1,
    top_k: int = 1000,
) -> list[EngineBCandidate]:
    """Prescreen PubChem tail records directly via packed Top-1024 highest-MI FP bits."""
    if not records:
        return []

    k_mi = int(len(top1024_bit_indices))
    packed = np.stack([rec.top1024_fp_packed for rec in records], axis=0)
    cand_sub = np.unpackbits(packed, axis=-1, bitorder="little")[:, :k_mi]
    pred_probs = calibrate_fp_probs(fp_logits, temperatures=fp_temp, clamp_eps=fp_clamp_eps)
    llr_vals = subset_llr_scores(
        cand_sub,
        pred_probs=pred_probs,
        bit_priors=bit_priors,
        bit_indices=top1024_bit_indices,
        block_weights=block_weights,
    )
    log_bios = np.asarray([rec.log_bio_prior for rec in records], dtype=np.float64)
    if len(records) >= 2:
        blend = float(w_llr) * _safe_zscore(llr_vals) + float(w_bio) * _safe_zscore(log_bios)
    else:
        blend = float(w_llr) * llr_vals + float(w_bio) * log_bios

    out: list[EngineBCandidate] = []
    for rec, llr_v, sc_v in zip(records, llr_vals, blend, strict=True):
        err = ppm_error(neutral_mass, rec.exact_mass) if rec.exact_mass > 0.0 else 0.0
        out.append(
            EngineBCandidate(
                metric_ik14=rec.metric_ik14,
                canonical_smiles=rec.canonical_smiles,
                formula=rec.formula,
                exact_mass=rec.exact_mass,
                ppm_error=float(err),
                cos_zmol_zgraph=-1.0,
                fp_llr_blk=float(llr_v),
                log_bio_prior=rec.log_bio_prior,
                np_likeness=rec.np_likeness,
                sa_score=5.0,
                stage2a_score=float(sc_v),
                route_source="pubchem_tail",
            )
        )
    out.sort(key=lambda c: (-c.stage2a_score, abs(c.ppm_error), c.metric_ik14))
    return out[: max(top_k, 1)]


def retrieve_engine_b_candidates(
    structure_index: EngineBStructureIndex,
    neutral_mass: float,
    top_k_formulas: Sequence[str],
    z_mol: np.ndarray | None,
    fp_logits: np.ndarray,
    bit_priors: np.ndarray | None = None,
    bypass_ppm_tol: float = 25.0,
    top_k_stage2b: int = 200,
    tail_prescreen_k: int = 1000,
    block_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    fp_temp: float = 1.0,
    fp_clamp_eps: float = 0.01,
    w_cos: float = 1.0,
    w_llr: float = 0.25,
    w_bio: float = 0.1,
    exclude_ik14s: set[str] | frozenset[str] | None = None,
) -> list[EngineBCandidate]:
    """Run Bio-Core+ +-25ppm bypass + optional PubChem shards, score, and deduplicate IK14."""
    priors = structure_index.bio_core.bit_priors if bit_priors is None else bit_priors

    bc_records = structure_index.bio_core.query_mass_window(
        neutral_mass=neutral_mass,
        ppm_tol=bypass_ppm_tol,
        exclude_ik14s=exclude_ik14s,
    )
    bc_cands = score_biocore_candidates(
        records=bc_records,
        neutral_mass=neutral_mass,
        z_mol=z_mol,
        fp_logits=fp_logits,
        bit_priors=priors,
        block_weights=block_weights,
        fp_temp=fp_temp,
        fp_clamp_eps=fp_clamp_eps,
        w_cos=w_cos,
        w_llr=w_llr,
        w_bio=w_bio,
    )

    merged: dict[str, EngineBCandidate] = {}
    for cand in bc_cands:
        if cand.metric_ik14 not in merged:
            merged[cand.metric_ik14] = cand

    if structure_index.pubchem_tail is not None and top_k_formulas:
        tail_map = structure_index.pubchem_tail.query_formulas_batched(
            {"query": list(top_k_formulas)},
            exclude_ik14s=exclude_ik14s,
        )
        tail_records = tail_map.get("query", [])
        tail_cands = score_pubchem_tail_candidates(
            records=tail_records,
            neutral_mass=neutral_mass,
            fp_logits=fp_logits,
            bit_priors=priors,
            top1024_bit_indices=structure_index.pubchem_tail.top1024_bit_indices,
            block_weights=block_weights,
            fp_temp=fp_temp,
            fp_clamp_eps=fp_clamp_eps,
            w_llr=w_llr,
            w_bio=w_bio,
            top_k=tail_prescreen_k,
        )
        for cand in tail_cands:
            if cand.metric_ik14 not in merged:
                merged[cand.metric_ik14] = cand

    ranked = sorted(
        merged.values(),
        key=lambda c: (-c.stage2a_score, abs(c.ppm_error), c.metric_ik14),
    )
    return ranked[: max(top_k_stage2b, 1)]
