"""Stage 2B physics forward verification and 28-feature matrix builder for Stage 3."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from specworld.chemistry.analog_transforms import (
    compute_np_likeness_and_bio_prior,
    compute_sa_score,
)
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.fingerprints import (
    FP_PACKED_BYTES,
    block_weighted_llr_scores,
    calibrate_fp_probs,
    unpack_fingerprint,
)
from specworld.chemistry.graph_features import EDGE_FEAT_DIM, NODE_FEAT_DIM
from specworld.chemistry.spectral_metrics import (
    modified_cosine_similarity,
    spectral_entropy_similarity,
    unexplained_intensity_residual,
)
from specworld.chemistry.subformula_basis import (
    DELTA_H_VALUES,
    MAX_REPS_PER_SLOT,
    NUM_HEAVY_ELEMENTS,
    SLOT_META_DIM,
)
from specworld.data.datasets import MoleculeRecord, compute_molecule_record
from specworld.data.schema import CE_MAX_LEN
from specworld.models.world_model import UnifiedWorldModel
from specworld.retrieval.analog_generator import EngineCCandidate
from specworld.retrieval.spectral_library import EngineACandidate
from specworld.retrieval.stage2a_prefilter import EngineBCandidate

SENTINEL_ENGINE_A: float = -1.0
SENTINEL_NON_DB: float = -9.0
SENTINEL_NON_C: float = -1.0
SENTINEL_CYCLE_SKIP: float = -1.0

STAGE3_FEATURE_NAMES: tuple[str, ...] = (
    "route_in_engine_a",
    "route_in_engine_b",
    "route_in_engine_c1",
    "route_in_engine_c2",
    "lib_max_ent",
    "lib_max_modcos",
    "lib_timstof_hit",
    "lib_top1_margin",
    "stage1_formula_prob",
    "stage1_formula_entropy",
    "cos_zmol_zgraph",
    "fp_llr_blk",
    "log_bio_prior",
    "fwd_entropy_agg",
    "fwd_entropy_max",
    "fwd_modcos_agg",
    "fwd_unexplained_res",
    "fwd_peak_recall_1pct",
    "p_unexp_mean",
    "cycle_latent_cos",
    "prec_abs_ppm_err",
    "np_likeness",
    "sa_score",
    "edit_steps",
    "z_cos_pool",
    "z_fwd_ent_pool",
    "margin_fwd_ent_top1",
    "bag_num_spectra",
)
STAGE3_NUM_FEATURES: int = len(STAGE3_FEATURE_NAMES)


@dataclass
class UnifiedCandidate:
    """Merged multi-route candidate keyed by stereo-stripped tautomer InChIKey14."""

    metric_ik14: str
    canonical_smiles: str
    formula: str
    exact_mass: float
    route_in_engine_a: bool = False
    route_in_engine_b: bool = False
    route_in_engine_c1: bool = False
    route_in_engine_c2: bool = False
    lib_max_ent: float = SENTINEL_ENGINE_A
    lib_max_modcos: float = SENTINEL_ENGINE_A
    lib_timstof_hit: float = SENTINEL_ENGINE_A
    lib_top1_margin: float = SENTINEL_ENGINE_A
    stage1_formula_prob: float = 0.0
    cos_zmol_zgraph: float = 0.0
    fp_llr_blk: float = 0.0
    log_bio_prior: float = SENTINEL_NON_DB
    np_likeness: float = 0.0
    sa_score: float = 5.0
    edit_steps: float = SENTINEL_NON_C
    c2_nll: float = 0.0
    prec_abs_ppm_err: float = 0.0
    candidate_origin: str = "engine_b"


@dataclass(frozen=True)
class Stage2BVerificationResult:
    """Physical forward verification and optional cycle metrics for one candidate."""

    metric_ik14: str
    canonical_smiles: str
    fwd_entropy_agg: float
    fwd_entropy_max: float
    fwd_modcos_agg: float
    fwd_unexplained_res: float
    fwd_peak_recall_1pct: float
    p_unexp_mean: float
    cycle_latent_cos: float = SENTINEL_CYCLE_SKIP
    cos_zmol_zgraph: float | None = None
    fp_llr_blk: float | None = None


def _safe_abs_ppm(exact_mass: float, consensus_mass: float) -> float:
    if consensus_mass <= 1.0e-6 or exact_mass <= 1.0e-6:
        return 0.0
    val = abs(exact_mass - consensus_mass) / consensus_mass * 1.0e6
    return float(val) if math.isfinite(val) else 0.0


def _merge_scalar_max(cur: float, new: float, sentinel: float) -> float:
    if cur == sentinel:
        return float(new)
    if new == sentinel:
        return float(cur)
    return float(max(cur, new))


def merge_candidate_routes(
    engine_a_cands: Sequence[EngineACandidate] = (),
    engine_b_cands: Sequence[EngineBCandidate] = (),
    engine_c_cands: Sequence[EngineCCandidate] = (),
    formula_prob_map: Mapping[str, float] | None = None,
    consensus_mass: float = 0.0,
) -> list[UnifiedCandidate]:
    """Union and deduplicate candidates across Engine A, Engine B, and Engine C on ik14."""
    fmap = formula_prob_map or {}
    merged: dict[str, UnifiedCandidate] = {}

    def _get_or_init(
        smiles: str,
        raw_ik14: str,
        formula: str,
        exact_mass: float,
        origin: str,
    ) -> UnifiedCandidate | None:
        canon = canonicalize_mol_2d(smiles)
        if canon is None:
            return None
        ik14 = canon.ik14 if canon.ik14 else raw_ik14
        c_smiles = canon.canonical_smiles
        c_formula = formula or canon.molecular_formula
        c_mass = float(exact_mass) if exact_mass > 0.0 else float(canon.exact_neutral_mass)
        if ik14 in merged:
            return merged[ik14]

        np_like, _ = compute_np_likeness_and_bio_prior(canon.mol)
        sa_val = compute_sa_score(canon.mol)
        item = UnifiedCandidate(
            metric_ik14=ik14,
            canonical_smiles=c_smiles,
            formula=c_formula,
            exact_mass=c_mass,
            stage1_formula_prob=float(fmap.get(c_formula, 0.0)),
            np_likeness=float(np_like),
            sa_score=float(sa_val),
            prec_abs_ppm_err=_safe_abs_ppm(c_mass, consensus_mass),
            candidate_origin=origin,
        )
        merged[ik14] = item
        return item

    for ca in engine_a_cands:
        cand = _get_or_init(
            ca.canonical_smiles, ca.metric_ik14, formula="", exact_mass=0.0, origin="engine_a"
        )
        if cand is None:
            continue
        cand.route_in_engine_a = True
        cand.lib_max_ent = _merge_scalar_max(cand.lib_max_ent, ca.lib_max_ent, SENTINEL_ENGINE_A)
        cand.lib_max_modcos = _merge_scalar_max(
            cand.lib_max_modcos, ca.lib_max_modcos, SENTINEL_ENGINE_A
        )
        t_flag = 1.0 if ca.lib_timstof_hit else 0.0
        cand.lib_timstof_hit = _merge_scalar_max(cand.lib_timstof_hit, t_flag, SENTINEL_ENGINE_A)
        cand.lib_top1_margin = _merge_scalar_max(
            cand.lib_top1_margin, ca.lib_top1_margin, SENTINEL_ENGINE_A
        )
        if ca.lib_latent_cos > cand.cos_zmol_zgraph:
            cand.cos_zmol_zgraph = float(ca.lib_latent_cos)
        cand.candidate_origin = "engine_a"

    for cb in engine_b_cands:
        cand = _get_or_init(
            cb.canonical_smiles,
            cb.metric_ik14,
            formula=cb.formula,
            exact_mass=cb.exact_mass,
            origin="engine_b",
        )
        if cand is None:
            continue
        cand.route_in_engine_b = True
        cand.stage1_formula_prob = max(cand.stage1_formula_prob, float(fmap.get(cb.formula, 0.0)))
        cand.cos_zmol_zgraph = max(cand.cos_zmol_zgraph, float(cb.cos_zmol_zgraph))
        if cb.fp_llr_blk != 0.0:
            cand.fp_llr_blk = (
                float(cb.fp_llr_blk)
                if cand.fp_llr_blk == 0.0
                else max(cand.fp_llr_blk, float(cb.fp_llr_blk))
            )
        cand.log_bio_prior = _merge_scalar_max(
            cand.log_bio_prior, cb.log_bio_prior, SENTINEL_NON_DB
        )
        cand.np_likeness = float(cb.np_likeness)
        cand.sa_score = float(cb.sa_score)
        cand.prec_abs_ppm_err = float(abs(cb.ppm_error))
        if not cand.route_in_engine_a:
            cand.candidate_origin = "engine_b"

    for cc in engine_c_cands:
        is_c2 = cc.route_source.lower().startswith("engine_c2")
        origin = "engine_c2" if is_c2 else "engine_c1"
        cand = _get_or_init(
            cc.canonical_smiles,
            cc.metric_ik14,
            formula=cc.formula,
            exact_mass=cc.exact_mass,
            origin=origin,
        )
        if cand is None:
            continue
        if is_c2:
            cand.route_in_engine_c2 = True
            cand.c2_nll = float(cc.c2_nll)
        else:
            cand.route_in_engine_c1 = True
        cand.stage1_formula_prob = max(cand.stage1_formula_prob, float(fmap.get(cc.formula, 0.0)))
        if cc.fp_llr_blk != 0.0:
            cand.fp_llr_blk = (
                float(cc.fp_llr_blk)
                if cand.fp_llr_blk == 0.0
                else max(cand.fp_llr_blk, float(cc.fp_llr_blk))
            )
        cand.np_likeness = float(cc.np_likeness)
        cand.sa_score = float(cc.sa_score)
        cand.prec_abs_ppm_err = float(abs(cc.ppm_error))
        if cand.edit_steps == SENTINEL_NON_C:
            cand.edit_steps = float(cc.edit_steps)
        else:
            cand.edit_steps = float(min(cand.edit_steps, float(cc.edit_steps)))
        if not cand.route_in_engine_a and not cand.route_in_engine_b:
            cand.candidate_origin = origin

    out = list(merged.values())
    out.sort(key=lambda c: c.metric_ik14)
    return out


def collate_bag_spectra_for_model(
    bag_spectra: Sequence[Mapping[str, Any]],
    device: torch.device,
    max_peaks: int = 128,
) -> dict[str, torch.Tensor]:
    """Collate single-molecule bag spectra dicts into tensors compatible with UnifiedWorldModel."""
    s_cnt = len(bag_spectra)
    if s_cnt == 0:
        raise ValueError("bag_spectra must contain at least one spectrum")

    mzs = torch.zeros((s_cnt, max_peaks), dtype=torch.float32)
    intensities = torch.zeros((s_cnt, max_peaks), dtype=torch.float32)
    peak_flags = torch.zeros((s_cnt, max_peaks, 3), dtype=torch.float32)
    peak_valid_mask = torch.zeros((s_cnt, max_peaks), dtype=torch.bool)

    cond_adduct = torch.zeros((s_cnt,), dtype=torch.int64)
    cond_pol = torch.zeros((s_cnt,), dtype=torch.int64)
    cond_inst = torch.zeros((s_cnt,), dtype=torch.int64)
    ce_values = torch.zeros((s_cnt, CE_MAX_LEN), dtype=torch.float32)
    ce_mask = torch.zeros((s_cnt, CE_MAX_LEN), dtype=torch.bool)
    ce_flags = torch.zeros((s_cnt, 3), dtype=torch.float32)
    base_peak_feats = torch.zeros((s_cnt, 2), dtype=torch.float32)
    precursor_mz = torch.zeros((s_cnt,), dtype=torch.float32)
    quality_weight = torch.zeros((s_cnt,), dtype=torch.float32)

    bag_spec_indices = torch.arange(s_cnt, dtype=torch.int64).unsqueeze(0)
    bag_mask = torch.ones((1, s_cnt), dtype=torch.bool)
    bag_ptr = torch.tensor([0, s_cnt], dtype=torch.int64)

    for s_i, sp in enumerate(bag_spectra):
        sp_mzs = np.asarray(sp["mzs"], dtype=np.float32)
        sp_ints = np.asarray(sp["intensities"], dtype=np.float32)
        sp_flags = np.asarray(sp["peak_flags"], dtype=np.float32)
        n_p = min(int(sp_mzs.shape[0]), max_peaks)
        if n_p > 0:
            mzs[s_i, :n_p] = torch.from_numpy(sp_mzs[:n_p])
            intensities[s_i, :n_p] = torch.from_numpy(sp_ints[:n_p])
            peak_flags[s_i, :n_p] = torch.from_numpy(sp_flags[:n_p])
            peak_valid_mask[s_i, :n_p] = True

        cond_adduct[s_i] = int(sp["cond_adduct"])
        cond_pol[s_i] = int(sp["cond_pol"])
        cond_inst[s_i] = int(sp["cond_inst"])
        ce_values[s_i] = torch.from_numpy(np.asarray(sp["ce_values"], dtype=np.float32))
        ce_mask[s_i] = torch.from_numpy(np.asarray(sp["ce_mask"], dtype=bool))
        ce_flags[s_i] = torch.from_numpy(np.asarray(sp["ce_flags"], dtype=np.float32))
        base_peak_feats[s_i] = torch.from_numpy(
            np.asarray(sp["base_peak_feats"], dtype=np.float32)
        )
        precursor_mz[s_i] = float(sp["precursor_mz"])
        quality_weight[s_i] = float(sp.get("quality_weight", 1.0))

    return {
        "mzs": mzs.to(device=device),
        "intensities": intensities.to(device=device),
        "peak_flags": peak_flags.to(device=device),
        "peak_valid_mask": peak_valid_mask.to(device=device),
        "cond_adduct": cond_adduct.to(device=device),
        "cond_pol": cond_pol.to(device=device),
        "cond_inst": cond_inst.to(device=device),
        "ce_values": ce_values.to(device=device),
        "ce_mask": ce_mask.to(device=device),
        "ce_flags": ce_flags.to(device=device),
        "base_peak_feats": base_peak_feats.to(device=device),
        "precursor_mz": precursor_mz.to(device=device),
        "quality_weight": quality_weight.to(device=device),
        "bag_spec_indices": bag_spec_indices.to(device=device),
        "bag_mask": bag_mask.to(device=device),
        "bag_ptr": bag_ptr.to(device=device),
    }


def _collate_candidate_records(
    recs: Sequence[MoleculeRecord],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    b_mol = len(recs)
    obs_v = max(rec.graph.num_atoms for rec in recs)
    obs_e = max(rec.graph.num_bonds for rec in recs)
    obs_k = max(rec.basis.num_slots for rec in recs)
    v_pad = max(obs_v, 1)
    e_pad = max(obs_e, 1)
    k_pad = max(obs_k, 1)

    node_feats = torch.zeros((b_mol, v_pad, NODE_FEAT_DIM), dtype=torch.float32)
    node_mask = torch.zeros((b_mol, v_pad), dtype=torch.bool)
    edge_feats = torch.zeros((b_mol, v_pad, v_pad, EDGE_FEAT_DIM), dtype=torch.float32)
    spd_mat = torch.zeros((b_mol, v_pad, v_pad), dtype=torch.int64)
    bond_index = torch.zeros((b_mol, e_pad, 2), dtype=torch.int64)
    bond_feats = torch.zeros((b_mol, e_pad, EDGE_FEAT_DIM), dtype=torch.float32)
    bond_mask = torch.zeros((b_mol, e_pad), dtype=torch.bool)

    basis_atom_masks = torch.zeros((b_mol, k_pad, MAX_REPS_PER_SLOT, v_pad), dtype=torch.bool)
    basis_bond_masks = torch.zeros((b_mol, k_pad, MAX_REPS_PER_SLOT, e_pad), dtype=torch.bool)
    basis_rep_valid = torch.zeros((b_mol, k_pad, MAX_REPS_PER_SLOT), dtype=torch.bool)
    basis_heavy_counts = torch.zeros((b_mol, k_pad, NUM_HEAVY_ELEMENTS), dtype=torch.int16)
    basis_h_anchor = torch.zeros((b_mol, k_pad), dtype=torch.int16)
    basis_heavy_mass = torch.zeros((b_mol, k_pad), dtype=torch.float64)
    basis_tier = torch.zeros((b_mol, k_pad), dtype=torch.int8)
    basis_nl_id = torch.zeros((b_mol, k_pad), dtype=torch.int16)
    basis_is_adduct_ion = torch.zeros((b_mol, k_pad), dtype=torch.bool)
    basis_slot_meta = torch.zeros((b_mol, k_pad, SLOT_META_DIM), dtype=torch.float32)
    basis_valid = torch.zeros((b_mol, k_pad), dtype=torch.bool)
    parent_heavy_counts = torch.zeros((b_mol, NUM_HEAVY_ELEMENTS), dtype=torch.int16)
    parent_h_count = torch.zeros((b_mol,), dtype=torch.int16)

    for mol_i, rec in enumerate(recs):
        g = rec.graph
        b = rec.basis
        nv = min(g.num_atoms, v_pad)
        ne = min(g.num_bonds, e_pad)
        nk = min(b.num_slots, k_pad)

        node_feats[mol_i, :nv] = torch.from_numpy(g.node_feats[:nv])
        node_mask[mol_i, :nv] = True
        edge_feats[mol_i, :nv, :nv] = torch.from_numpy(g.edge_feats[:nv, :nv])
        spd_mat[mol_i, :nv, :nv] = torch.from_numpy(g.spd_mat[:nv, :nv])
        if ne > 0:
            bond_index[mol_i, :ne] = torch.from_numpy(g.bond_index[:ne])
            bond_feats[mol_i, :ne] = torch.from_numpy(g.bond_feats[:ne])
            bond_mask[mol_i, :ne] = True
        if nk > 0:
            basis_atom_masks[mol_i, :nk, :, :nv] = torch.from_numpy(
                b.basis_atom_masks[:nk, :, :nv]
            )
            if ne > 0:
                basis_bond_masks[mol_i, :nk, :, :ne] = torch.from_numpy(
                    b.basis_bond_masks[:nk, :, :ne]
                )
            basis_rep_valid[mol_i, :nk] = torch.from_numpy(b.basis_rep_valid[:nk])
            basis_heavy_counts[mol_i, :nk] = torch.from_numpy(b.slot_heavy_counts[:nk])
            basis_h_anchor[mol_i, :nk] = torch.from_numpy(b.slot_h_anchor[:nk])
            basis_heavy_mass[mol_i, :nk] = torch.from_numpy(b.slot_heavy_mass[:nk])
            basis_tier[mol_i, :nk] = torch.from_numpy(b.slot_tier[:nk])
            basis_nl_id[mol_i, :nk] = torch.from_numpy(b.slot_nl_id[:nk])
            basis_is_adduct_ion[mol_i, :nk] = torch.from_numpy(b.slot_is_adduct_ion[:nk])
            basis_slot_meta[mol_i, :nk] = torch.from_numpy(b.basis_slot_meta[:nk])
            basis_valid[mol_i, :nk] = True

        parent_heavy_counts[mol_i] = torch.from_numpy(b.parent_heavy_counts)
        parent_h_count[mol_i] = int(b.parent_h_count)

    return {
        "node_feats": node_feats.to(device=device),
        "node_mask": node_mask.to(device=device),
        "edge_feats": edge_feats.to(device=device),
        "spd_mat": spd_mat.to(device=device),
        "bond_index": bond_index.to(device=device),
        "bond_feats": bond_feats.to(device=device),
        "bond_mask": bond_mask.to(device=device),
        "basis_atom_masks": basis_atom_masks.to(device=device),
        "basis_bond_masks": basis_bond_masks.to(device=device),
        "basis_rep_valid": basis_rep_valid.to(device=device),
        "basis_heavy_counts": basis_heavy_counts.to(device=device),
        "basis_h_anchor": basis_h_anchor.to(device=device),
        "basis_heavy_mass": basis_heavy_mass.to(device=device),
        "basis_tier": basis_tier.to(device=device),
        "basis_nl_id": basis_nl_id.to(device=device),
        "basis_is_adduct_ion": basis_is_adduct_ion.to(device=device),
        "basis_slot_meta": basis_slot_meta.to(device=device),
        "basis_valid": basis_valid.to(device=device),
        "parent_heavy_counts": parent_heavy_counts.to(device=device),
        "parent_h_count": parent_h_count.to(device=device),
    }


def _extract_physical_sim_spectrum(
    p_cell_s: np.ndarray,
    exact_mzs_s: np.ndarray,
    valid_mask_s: np.ndarray,
    delta_h_min: int = -4,
    delta_h_max: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop p_unexp, merge exact-mass cells, renormalize to 1.0, and extract [-4..+4] basis."""
    dh_start = int(np.searchsorted(DELTA_H_VALUES, delta_h_min, side="left"))
    dh_end = int(np.searchsorted(DELTA_H_VALUES, delta_h_max, side="right"))

    phys_dh_mask = valid_mask_s[:, dh_start:dh_end, :]
    phys_dh_mzs = np.asarray(exact_mzs_s[:, dh_start:dh_end, :][phys_dh_mask], dtype=np.float64)
    phys_dh_mzs = phys_dh_mzs[phys_dh_mzs > 0.0]

    flat_mask = valid_mask_s & (exact_mzs_s > 0.0)
    raw_mzs = np.asarray(exact_mzs_s[flat_mask], dtype=np.float64)
    raw_probs = np.maximum(np.asarray(p_cell_s[flat_mask], dtype=np.float64), 0.0)

    if raw_mzs.size == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty, phys_dh_mzs

    # Group degenerate subformula cells at 1e-4 Da resolution before renormalizing.
    keys = np.round(raw_mzs * 1.0e4).astype(np.int64)
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    grouped_probs = np.bincount(inv, weights=raw_probs, minlength=uniq_keys.size)
    grouped_w_mz = np.bincount(inv, weights=raw_mzs * raw_probs, minlength=uniq_keys.size)
    grouped_cnt = np.bincount(inv, minlength=uniq_keys.size)
    grouped_raw_mz = np.bincount(inv, weights=raw_mzs, minlength=uniq_keys.size)
    sim_mzs = np.where(
        grouped_probs > 1.0e-12,
        grouped_w_mz / np.maximum(grouped_probs, 1.0e-12),
        grouped_raw_mz / np.maximum(grouped_cnt, 1),
    )

    p_sum = float(np.sum(grouped_probs))
    if p_sum <= 1.0e-12:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty, phys_dh_mzs

    keep = grouped_probs > 1.0e-9
    if not bool(np.any(keep)):
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty, phys_dh_mzs

    sim_mzs = sim_mzs[keep]
    sim_probs = grouped_probs[keep] / float(np.sum(grouped_probs[keep]))
    return sim_mzs, sim_probs, phys_dh_mzs


def _compute_peak_recall_1pct(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    sim_mzs: np.ndarray,
    sim_probs: np.ndarray,
    ppm_tol: float,
    min_da_tol: float,
) -> float:
    if obs_mzs.size == 0:
        return 0.0
    max_obs = float(np.max(obs_ints))
    if max_obs <= 0.0:
        return 0.0
    rel = obs_ints / max_obs
    sig_mzs = obs_mzs[rel >= 0.01]
    if sig_mzs.size == 0:
        return 1.0
    active_sim = sim_mzs[sim_probs > 1.0e-5]
    if active_sim.size == 0:
        return 0.0
    diff = np.abs(sig_mzs[:, None] - active_sim[None, :])
    tols = np.maximum(min_da_tol, ppm_tol * 1.0e-6 * sig_mzs)[:, None]
    matched = np.any(diff <= tols, axis=1)
    return float(np.mean(matched.astype(np.float64)))


def verify_candidates_stage2b(
    candidates: Sequence[UnifiedCandidate],
    bag_spectra: Sequence[Mapping[str, Any]],
    world_model: UnifiedWorldModel,
    device: torch.device | str = "cpu",
    z_mol: np.ndarray | None = None,
    fp_logits: np.ndarray | None = None,
    bit_priors: np.ndarray | None = None,
    block_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    fp_temp: float = 1.0,
    fp_clamp_eps: float = 0.01,
    batch_size: int = 32,
    k_max: int = 768,
    max_peaks: int = 128,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.005,
    delta_h_min: int = -4,
    delta_h_max: int = 4,
    enable_cycle_consistency: bool = False,
    cycle_min_score_threshold: float = -1.0,
    use_amp_fp16: bool = True,
    molecule_cache: Mapping[str, MoleculeRecord] | None = None,
) -> dict[str, Stage2BVerificationResult]:
    """Verify merged candidates via Stage 2B physics forward simulator and optional cycle check."""
    if not candidates:
        return {}
    if not bag_spectra:
        raise ValueError("bag_spectra must contain at least one spectrum")

    dev = torch.device(device)
    was_training = world_model.training
    world_model.eval()
    results: dict[str, Stage2BVerificationResult] = {}

    amp_ctx: contextlib.AbstractContextManager[Any]
    if dev.type == "cuda" and use_amp_fp16:
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16)
    else:
        amp_ctx = contextlib.nullcontext()

    try:
        with torch.no_grad():
            spec_batch = collate_bag_spectra_for_model(bag_spectra, device=dev, max_peaks=max_peaks)
            with amp_ctx:
                cond_e_s, _peak_out, set_out = world_model.encode_spectra_bag(spec_batch)
            z_mol_t = (
                torch.from_numpy(np.asarray(z_mol, dtype=np.float32)).to(device=dev)
                if z_mol is not None
                else set_out.z_mol.squeeze(0).float()
            )
            z_mol_t = F.normalize(z_mol_t.float(), p=2, dim=-1)

            fp_logits_arr = (
                np.asarray(fp_logits, dtype=np.float64)
                if fp_logits is not None
                else set_out.fp_logits.squeeze(0).float().cpu().numpy().astype(np.float64)
            )
            pred_fp_probs: np.ndarray | None = None
            if bit_priors is not None:
                pred_fp_probs = calibrate_fp_probs(
                    fp_logits_arr, temperatures=fp_temp, clamp_eps=fp_clamp_eps
                )

            obs_targets: list[tuple[np.ndarray, np.ndarray, np.ndarray | None, float, float]] = []
            for sp in bag_spectra:
                if "target_mzs" in sp and "target_probs" in sp and len(sp["target_mzs"]) > 0:
                    o_mz = np.asarray(sp["target_mzs"], dtype=np.float64)
                    o_pr = np.asarray(sp["target_probs"], dtype=np.float64)
                    o_iso = None
                else:
                    o_mz = np.asarray(sp["mzs"], dtype=np.float64)
                    o_pr = np.asarray(sp["intensities"], dtype=np.float64)
                    pf = np.asarray(sp["peak_flags"], dtype=np.float64)
                    o_iso = (pf[:, 1] > 0.5) | (pf[:, 2] > 0.5) if pf.ndim == 2 else None
                w_q = float(sp.get("quality_weight", 1.0))
                obs_targets.append((o_mz, o_pr, o_iso, float(sp["precursor_mz"]), w_q))

            q_weights = np.array([max(item[4], 0.0) for item in obs_targets], dtype=np.float64)
            if float(np.sum(q_weights)) <= 1.0e-12:
                q_weights = np.ones((len(obs_targets),), dtype=np.float64)
            q_weights = q_weights / float(np.sum(q_weights))
            s_cnt = len(bag_spectra)

            for start in range(0, len(candidates), max(batch_size, 1)):
                chunk = candidates[start : start + max(batch_size, 1)]
                valid_cands: list[UnifiedCandidate] = []
                valid_recs: list[MoleculeRecord] = []

                for cand in chunk:
                    rec = molecule_cache.get(cand.metric_ik14) if molecule_cache else None
                    if rec is None:
                        try:
                            rec = compute_molecule_record(cand.canonical_smiles, k_max=k_max)
                        except (ValueError, RuntimeError, TypeError):
                            rec = None
                    if rec is None:
                        results[cand.metric_ik14] = Stage2BVerificationResult(
                            metric_ik14=cand.metric_ik14,
                            canonical_smiles=cand.canonical_smiles,
                            fwd_entropy_agg=0.0,
                            fwd_entropy_max=0.0,
                            fwd_modcos_agg=0.0,
                            fwd_unexplained_res=1.0,
                            fwd_peak_recall_1pct=0.0,
                            p_unexp_mean=1.0,
                        )
                    else:
                        valid_cands.append(cand)
                        valid_recs.append(rec)

                if not valid_recs:
                    continue

                cand_batch = _collate_candidate_records(valid_recs, device=dev)
                with amp_ctx:
                    graph_out = world_model.encode_graphs(cand_batch)
                z_g = F.normalize(graph_out.z_graph.float(), p=2, dim=-1)
                cos_vals = torch.matmul(z_g, z_mol_t).cpu().numpy().astype(np.float64)

                llr_vals: np.ndarray | None = None
                if pred_fp_probs is not None and bit_priors is not None:
                    packed = np.stack(
                        [rec.fp_packed.reshape(FP_PACKED_BYTES) for rec in valid_recs], axis=0
                    )
                    cand_bits = unpack_fingerprint(packed)
                    llr_vals = block_weighted_llr_scores(
                        cand_bits,
                        pred_probs=pred_fp_probs,
                        bit_priors=bit_priors,
                        block_weights=block_weights,
                    )

                m_cnt = len(valid_recs)
                rep_spec_idx = torch.arange(s_cnt, device=dev, dtype=torch.int64).repeat(m_cnt)
                spec_to_mol = (
                    torch.arange(m_cnt, device=dev, dtype=torch.int64)
                    .unsqueeze(1)
                    .expand(m_cnt, s_cnt)
                    .reshape(-1)
                )
                fwd_spec_batch: dict[str, torch.Tensor] = {
                    **cand_batch,
                    "cond_adduct": spec_batch["cond_adduct"][rep_spec_idx],
                    "cond_pol": spec_batch["cond_pol"][rep_spec_idx],
                    "cond_inst": spec_batch["cond_inst"][rep_spec_idx],
                    "ce_values": spec_batch["ce_values"][rep_spec_idx],
                    "ce_mask": spec_batch["ce_mask"][rep_spec_idx],
                    "ce_flags": spec_batch["ce_flags"][rep_spec_idx],
                    "base_peak_feats": spec_batch["base_peak_feats"][rep_spec_idx],
                    "precursor_mz": spec_batch["precursor_mz"][rep_spec_idx],
                }

                with amp_ctx:
                    fwd_out = world_model.forward_simulate(
                        fwd_spec_batch,
                        graph_out=graph_out,
                        cond_e=cond_e_s[rep_spec_idx],
                        spec_to_mol=spec_to_mol,
                        renormalize_physical=True,
                    )

                p_cell_np = fwd_out.p_cell.float().cpu().numpy()
                p_unexp_np = fwd_out.p_unexp.float().squeeze(-1).cpu().numpy()
                exact_mzs_np = fwd_out.ion_grid.exact_mzs.float().cpu().numpy()
                valid_mask_np = fwd_out.ion_grid.valid_mask.cpu().numpy()

                for m_i, cand in enumerate(valid_cands):
                    ent_list: list[float] = []
                    cos_list: list[float] = []
                    res_list: list[float] = []
                    rec_list: list[float] = []
                    pu_list: list[float] = []
                    cyc_list: list[float] = []

                    cos_score = float(cos_vals[m_i])
                    run_cycle = enable_cycle_consistency and (
                        cand.route_in_engine_a or cos_score >= cycle_min_score_threshold
                    )

                    for s_i in range(s_cnt):
                        row = m_i * s_cnt + s_i
                        sim_mzs, sim_probs, phys_dh_mzs = _extract_physical_sim_spectrum(
                            p_cell_s=p_cell_np[row],
                            exact_mzs_s=exact_mzs_np[row],
                            valid_mask_s=valid_mask_np[row],
                            delta_h_min=delta_h_min,
                            delta_h_max=delta_h_max,
                        )
                        o_mz, o_pr, o_iso, prec_mz, _ = obs_targets[s_i]

                        ent_s = spectral_entropy_similarity(
                            o_mz,
                            o_pr,
                            sim_mzs,
                            sim_probs,
                            ppm_tol=ppm_tol,
                            min_da_tol=min_da_tol,
                            apply_power_weight=True,
                        )
                        modc_s, _ = modified_cosine_similarity(
                            o_mz,
                            o_pr,
                            prec_mz,
                            sim_mzs,
                            sim_probs,
                            prec_mz,
                            ppm_tol=ppm_tol,
                            min_da_tol=min_da_tol,
                            intensity_power=0.5,
                        )
                        unexp_s = unexplained_intensity_residual(
                            o_mz,
                            o_pr,
                            phys_dh_mzs,
                            iso_flags=o_iso,
                            ppm_tol=ppm_tol,
                            min_da_tol=min_da_tol,
                        )
                        rec1_s = _compute_peak_recall_1pct(
                            o_mz,
                            o_pr,
                            sim_mzs,
                            sim_probs,
                            ppm_tol=ppm_tol,
                            min_da_tol=min_da_tol,
                        )
                        ent_list.append(float(ent_s))
                        cos_list.append(float(modc_s))
                        res_list.append(float(unexp_s))
                        rec_list.append(float(rec1_s))
                        pu_list.append(float(p_unexp_np[row]))

                        if run_cycle and sim_mzs.size > 0:
                            top_idx = np.argsort(-sim_probs, kind="mergesort")[: max_peaks - 1]
                            n_sim = int(top_idx.size)
                            cyc_mzs = torch.zeros((1, max_peaks), dtype=torch.float32, device=dev)
                            cyc_ints = torch.zeros((1, max_peaks), dtype=torch.float32, device=dev)
                            cyc_flags = torch.zeros(
                                (1, max_peaks, 3), dtype=torch.float32, device=dev
                            )
                            cyc_valid = torch.zeros((1, max_peaks), dtype=torch.bool, device=dev)
                            cyc_mzs[0, 0] = float(prec_mz)
                            cyc_flags[0, 0, 0] = 1.0
                            cyc_valid[0, 0] = True
                            cyc_mzs[0, 1 : 1 + n_sim] = torch.from_numpy(
                                sim_mzs[top_idx].astype(np.float32)
                            ).to(dev)
                            sim_rel = sim_probs[top_idx] / max(float(np.max(sim_probs)), 1.0e-12)
                            cyc_ints[0, 1 : 1 + n_sim] = torch.from_numpy(
                                sim_rel.astype(np.float32)
                            ).to(dev)
                            cyc_valid[0, 1 : 1 + n_sim] = True

                            with amp_ctx:
                                cyc_peak_out = world_model.peak_encoder(
                                    mzs=cyc_mzs,
                                    intensities=cyc_ints,
                                    peak_flags=cyc_flags,
                                    peak_valid_mask=cyc_valid,
                                    precursor_mz=spec_batch["precursor_mz"][s_i : s_i + 1],
                                    cond_e=cond_e_s[s_i : s_i + 1],
                                )
                            z_spec_hat = F.normalize(cyc_peak_out.z_spec.squeeze(0).float(), dim=-1)
                            cyc_cos = float(torch.dot(z_spec_hat, z_g[m_i]).item())
                            cyc_list.append(cyc_cos)

                    ent_arr = np.asarray(ent_list, dtype=np.float64)
                    results[cand.metric_ik14] = Stage2BVerificationResult(
                        metric_ik14=cand.metric_ik14,
                        canonical_smiles=cand.canonical_smiles,
                        fwd_entropy_agg=float(np.sum(q_weights * ent_arr)),
                        fwd_entropy_max=float(np.max(ent_arr)) if ent_arr.size > 0 else 0.0,
                        fwd_modcos_agg=float(np.sum(q_weights * np.asarray(cos_list))),
                        fwd_unexplained_res=float(np.sum(q_weights * np.asarray(res_list))),
                        fwd_peak_recall_1pct=float(np.sum(q_weights * np.asarray(rec_list))),
                        p_unexp_mean=float(np.sum(q_weights * np.asarray(pu_list))),
                        cycle_latent_cos=(
                            float(np.sum(q_weights[: len(cyc_list)] * np.asarray(cyc_list)))
                            if len(cyc_list) == s_cnt
                            else SENTINEL_CYCLE_SKIP
                        ),
                        cos_zmol_zgraph=cos_score,
                        fp_llr_blk=float(llr_vals[m_i]) if llr_vals is not None else None,
                    )
    finally:
        if was_training:
            world_model.train()

    return results


def _pool_zscore(vals: np.ndarray) -> np.ndarray:
    if vals.size < 2:
        return np.zeros_like(vals, dtype=np.float64)
    std = float(np.std(vals))
    if std <= 1.0e-8:
        return np.zeros_like(vals, dtype=np.float64)
    return (vals - float(np.mean(vals))) / std


def build_stage3_feature_matrix(
    candidates: Sequence[UnifiedCandidate],
    verifications: Mapping[str, Stage2BVerificationResult],
    stage1_formula_entropy: float = 0.0,
    bag_num_spectra: int = 1,
) -> np.ndarray:
    """Build exact (N, 28) float32 feature matrix preserving Stage 3 sentinels and pool z-scores."""
    n = len(candidates)
    mat = np.zeros((n, STAGE3_NUM_FEATURES), dtype=np.float32)
    if n == 0:
        return mat

    cos_arr = np.zeros((n,), dtype=np.float64)
    ent_arr = np.zeros((n,), dtype=np.float64)

    for idx, cand in enumerate(candidates):
        ver = verifications.get(cand.metric_ik14)
        cos_val = (
            float(ver.cos_zmol_zgraph)
            if (ver is not None and ver.cos_zmol_zgraph is not None)
            else float(cand.cos_zmol_zgraph)
        )
        llr_val = (
            float(ver.fp_llr_blk)
            if (ver is not None and ver.fp_llr_blk is not None)
            else float(cand.fp_llr_blk)
        )
        fwd_ent = float(ver.fwd_entropy_agg) if ver is not None else 0.0
        fwd_ent_max = float(ver.fwd_entropy_max) if ver is not None else 0.0
        fwd_modc = float(ver.fwd_modcos_agg) if ver is not None else 0.0
        fwd_res = float(ver.fwd_unexplained_res) if ver is not None else 1.0
        fwd_rec1 = float(ver.fwd_peak_recall_1pct) if ver is not None else 0.0
        p_unexp = float(ver.p_unexp_mean) if ver is not None else 1.0
        cyc_cos = float(ver.cycle_latent_cos) if ver is not None else SENTINEL_CYCLE_SKIP

        lib_ent = float(cand.lib_max_ent) if cand.route_in_engine_a else SENTINEL_ENGINE_A
        lib_mc = float(cand.lib_max_modcos) if cand.route_in_engine_a else SENTINEL_ENGINE_A
        lib_tt = float(cand.lib_timstof_hit) if cand.route_in_engine_a else SENTINEL_ENGINE_A
        lib_mgn = float(cand.lib_top1_margin) if cand.route_in_engine_a else SENTINEL_ENGINE_A
        log_bio = float(cand.log_bio_prior) if cand.route_in_engine_b else SENTINEL_NON_DB
        e_steps = (
            float(cand.edit_steps)
            if (cand.route_in_engine_c1 or cand.route_in_engine_c2)
            else SENTINEL_NON_C
        )

        cos_arr[idx] = cos_val
        ent_arr[idx] = fwd_ent

        row = np.array(
            [
                1.0 if cand.route_in_engine_a else 0.0,
                1.0 if cand.route_in_engine_b else 0.0,
                1.0 if cand.route_in_engine_c1 else 0.0,
                1.0 if cand.route_in_engine_c2 else 0.0,
                lib_ent,
                lib_mc,
                lib_tt,
                lib_mgn,
                float(cand.stage1_formula_prob),
                float(stage1_formula_entropy),
                cos_val,
                llr_val,
                log_bio,
                fwd_ent,
                fwd_ent_max,
                fwd_modc,
                fwd_res,
                fwd_rec1,
                p_unexp,
                cyc_cos,
                float(cand.prec_abs_ppm_err),
                float(cand.np_likeness),
                float(cand.sa_score),
                e_steps,
                0.0,
                0.0,
                0.0,
                float(bag_num_spectra),
            ],
            dtype=np.float32,
        )
        mat[idx] = row

    z_cos = _pool_zscore(cos_arr)
    z_ent = _pool_zscore(ent_arr)
    max_ent = float(np.max(ent_arr)) if ent_arr.size > 0 else 0.0
    mat[:, 24] = z_cos.astype(np.float32)
    mat[:, 25] = z_ent.astype(np.float32)
    mat[:, 26] = (max_ent - ent_arr).astype(np.float32)
    return np.nan_to_num(mat, nan=0.0, posinf=1.0e6, neginf=-1.0e6).astype(np.float32)
