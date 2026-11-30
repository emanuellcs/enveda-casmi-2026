"""Phase-separated dual-T4 Kaggle inference pipeline (CPU/MMAP -> GPU shards -> submission)."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import pickle
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file

from specworld.chemistry.adducts import get_adduct_id
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.formula import SpectrumMassObs, compute_consensus_neutral_mass
from specworld.chemistry.safe_codec import encode_safe, extract_safe_core_span
from specworld.chemistry.submission import format_submission_df, validate_submission_df
from specworld.config import BaseConfig, PathsConfig, seed_everything
from specworld.data.preprocess import preprocess_spectrum
from specworld.data.schema import (
    CurationConfig,
    audit_parquet_schema,
    encode_base_peak_feats,
    normalize_instrument_family,
    normalize_polarity,
    parse_collision_energy,
)
from specworld.models.formula_head import (
    FormulaCrossAttentionHead,
    FormulaHeadConfig,
    Stage1SpectrumInput,
    build_stage1_formula_candidates,
    collate_formula_examples,
    select_top_k_formulas,
)
from specworld.models.layers import WorldModelConfig
from specworld.models.safe_diffusion import (
    SafeAutoregressiveDecoder,
    SafeDiffusionConfig,
    SafeDiffusionDecoder,
    SafeDiffusionSampler,
)
from specworld.models.world_model import UnifiedWorldModel
from specworld.ranking.features import (
    Stage2BVerificationResult,
    UnifiedCandidate,
    build_stage3_feature_matrix,
    collate_bag_spectra_for_model,
    merge_candidate_routes,
    verify_candidates_stage2b,
)
from specworld.ranking.reranker import SlotAllocatorConfig, Stage3MetaReranker
from specworld.ranking.slot_allocator import (
    AllocatedCandidate,
    allocate_top25_slots,
    apply_fallback_ladder,
)
from specworld.retrieval.analog_generator import (
    AnalogEditsConfig,
    EngineCCandidate,
    EngineCGenerator,
    SafeCandidateSampler,
)
from specworld.retrieval.spectral_library import QuerySpectrum, SpectralLibraryStore
from specworld.retrieval.stage2a_prefilter import EngineBCandidate, retrieve_engine_b_candidates
from specworld.retrieval.structure_index import EngineBStructureIndex


class KaggleInferenceConfig(BaseModel):
    """Configuration for Phase I/II/III memory-separated dual-T4 inference."""

    model_config = ConfigDict(extra="forbid")

    max_peaks: int = 128
    s_max: int = 16
    top_k_formulas: int = 5
    high_mass_top_k_formulas: int = 8
    high_mass_threshold: float = 500.0
    engine_a_topk: int = 40
    engine_a_analog_seeds: int = 20
    engine_b_biocore_prefilter: int = 120
    engine_b_pubchem_prefilter: int = 80
    engine_b_topk: int = 80
    engine_c_seeds: int = 30
    stage2b_verify_top_m: int = 60
    stage2b_batch_size: int = 32
    c2_batch_size: int = 32
    c2_samples_per_formula: int = 32
    c2_sample_steps: int = 24
    num_gpu_workers: int = 2
    omp_num_threads: int = 2
    phase1_batch_size: int = 64
    watchdog_max_seconds: float = 18000.0
    shard_timeout_seconds: float = 18000.0
    use_fp16_gpu: bool = True
    fallback_smiles: str = "CCO"
    default_adduct_weight_timstof: bool = True


class KaggleInferenceTaskConfig(BaseConfig):
    """Top-level configuration wrapper matching configs/inference/kaggle_dual_t4.yaml."""

    model_config = ConfigDict(extra="forbid")

    inference: KaggleInferenceConfig = Field(default_factory=KaggleInferenceConfig)


def _strip_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        clean = k[7:] if k.startswith("module.") else k
        out[clean] = v
    return out


def load_world_model_checkpoint(
    ckpt_path: str | Path | None,
    device: torch.device,
    wm_cfg: WorldModelConfig | None = None,
) -> UnifiedWorldModel:
    """Load UnifiedWorldModel weights from .pt or .safetensors checkpoint."""
    resolved_cfg = WorldModelConfig() if wm_cfg is None else wm_cfg
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"WorldModel checkpoint not found: {p}")
        if p.suffix == ".safetensors":
            state = _strip_module_prefix(load_file(str(p), device=str(device)))
            model = UnifiedWorldModel(resolved_cfg).to(device)
            model.load_state_dict(state, strict=True)
        else:
            raw = torch.load(p, map_location=device, weights_only=False)
            if wm_cfg is None and isinstance(raw, Mapping) and "model_config" in raw:
                resolved_cfg = WorldModelConfig.model_validate(raw["model_config"])
            model = UnifiedWorldModel(resolved_cfg).to(device)
            state_raw = raw.get("model_state_dict", raw) if isinstance(raw, Mapping) else raw
            model.load_state_dict(_strip_module_prefix(state_raw), strict=True)
    else:
        model = UnifiedWorldModel(resolved_cfg).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def load_formula_head_checkpoint(
    ckpt_path: str | Path | None,
    device: torch.device,
    head_cfg: FormulaHeadConfig | None = None,
) -> FormulaCrossAttentionHead:
    """Load Stage 1 FormulaCrossAttentionHead from .pt or .safetensors checkpoint."""
    resolved_cfg = FormulaHeadConfig() if head_cfg is None else head_cfg
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"FormulaHead checkpoint not found: {p}")
        if p.suffix == ".safetensors":
            state = _strip_module_prefix(load_file(str(p), device=str(device)))
            head = FormulaCrossAttentionHead(resolved_cfg).to(device)
            head.load_state_dict(state, strict=True)
        else:
            raw = torch.load(p, map_location=device, weights_only=False)
            if head_cfg is None and isinstance(raw, Mapping) and "model_config" in raw:
                resolved_cfg = FormulaHeadConfig.model_validate(raw["model_config"])
            head = FormulaCrossAttentionHead(resolved_cfg).to(device)
            state_raw = raw.get("model_state_dict", raw) if isinstance(raw, Mapping) else raw
            head.load_state_dict(_strip_module_prefix(state_raw), strict=True)
    else:
        head = FormulaCrossAttentionHead(resolved_cfg).to(device)
    head.eval()
    for param in head.parameters():
        param.requires_grad_(False)
    return head


def load_safe_sampler_checkpoint(
    ckpt_path: str | Path | None,
    device: torch.device,
    sample_steps: int = 24,
    seed: int = 42,
) -> SafeDiffusionSampler | None:
    """Load Route C2 SafeDiffusionDecoder or SafeAutoregressiveDecoder sampler if provided."""
    if ckpt_path is None:
        return None
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"SafeDiffusion checkpoint not found: {p}")
    raw = torch.load(p, map_location=device, weights_only=False)
    m_cfg = (
        SafeDiffusionConfig.model_validate(raw["model_config"])
        if isinstance(raw, Mapping) and "model_config" in raw
        else SafeDiffusionConfig()
    )
    t_cfg = raw.get("train_config", {}) if isinstance(raw, Mapping) else {}
    arch = (
        str(t_cfg.get("architecture", "diffusion"))
        if isinstance(t_cfg, Mapping)
        else "diffusion"
    )
    decoder: SafeDiffusionDecoder | SafeAutoregressiveDecoder
    if arch == "ar":
        decoder = SafeAutoregressiveDecoder(m_cfg).to(device)
    else:
        decoder = SafeDiffusionDecoder(m_cfg).to(device)
    state_raw = raw.get("model_state_dict", raw) if isinstance(raw, Mapping) else raw
    decoder.load_state_dict(_strip_module_prefix(state_raw), strict=True)
    decoder.eval()
    for param in decoder.parameters():
        param.requires_grad_(False)
    return SafeDiffusionSampler(decoder, sample_steps=sample_steps, seed=seed)


def prepare_bag_inputs_from_rows(
    rows_df: pd.DataFrame,
    curation_cfg: CurationConfig | None = None,
    s_max: int = 16,
    sort_by_timstof_quality: bool = True,
) -> tuple[list[dict[str, Any]], list[Stage1SpectrumInput], list[QuerySpectrum], tuple[str, ...]]:
    """Build preprocessed tensors, Stage 1 inputs, and Engine A queries from DataFrame rows."""
    conf = CurationConfig() if curation_cfg is None else curation_cfg
    if rows_df.empty:
        return [], [], [], ()

    indices = list(range(len(rows_df)))
    raw_mzs = rows_df["ms2_mzs"].tolist()
    raw_ints = rows_df["ms2_normalized_intensities"].tolist()
    prec_mzs = rows_df["precursor_mz"].astype(np.float64).tolist()
    adducts = rows_df["adduct"].astype(str).tolist()
    pols = rows_df["ionization_mode"].tolist()
    insts = rows_df["instrument_type"].tolist()
    base_peaks = rows_df["base_peak_intensity"].tolist()
    ce_evs = rows_df["collision_energy_ev"].tolist()
    ce_origs = rows_df["collision_energy_orig"].tolist()
    ce_units = rows_df["collision_energy_orig_units"].tolist()
    ppm_errs = (
        rows_df["precursor_error_ppm"].tolist()
        if "precursor_error_ppm" in rows_df.columns
        else [None] * len(rows_df)
    )

    if sort_by_timstof_quality and len(indices) > s_max:
        def _rank_row(i: int) -> tuple[int, float, int]:
            inst_id = normalize_instrument_family(None if insts[i] is None else str(insts[i]))
            is_tims = 0 if inst_id == 0 else 1
            bp_raw = base_peaks[i]
            bp_val = (
                float(bp_raw)
                if bp_raw is not None and isinstance(bp_raw, (int, float, np.number))
                and math.isfinite(float(bp_raw))
                else 0.0
            )
            return (is_tims, -bp_val, i)

        indices = sorted(indices, key=_rank_row)[:s_max]
    else:
        indices = indices[:s_max]

    bag_spectra: list[dict[str, Any]] = []
    stage1_inputs: list[Stage1SpectrumInput] = []
    query_specs: list[QuerySpectrum] = []
    used_adducts: list[str] = []

    for ri in indices:
        prec_mz = float(prec_mzs[ri])
        raw_err = ppm_errs[ri]
        ppm_err = (
            None
            if raw_err is None or (isinstance(raw_err, float) and math.isnan(raw_err))
            else float(raw_err)
        )
        proc = preprocess_spectrum(
            raw_mzs[ri],
            raw_ints[ri],
            precursor_mz=prec_mz,
            precursor_error_ppm=ppm_err,
            cfg=conf,
            is_training=False,
        )
        add_str = str(adducts[ri])
        add_id = get_adduct_id(add_str)
        pol_id = normalize_polarity(pols[ri], adduct=add_str)
        raw_inst = insts[ri]
        inst_id = normalize_instrument_family(None if raw_inst is None else str(raw_inst))
        raw_bp = base_peaks[ri]
        bp_val = (
            None
            if raw_bp is None or (isinstance(raw_bp, float) and math.isnan(raw_bp))
            else float(raw_bp)
        )
        bp_feats = encode_base_peak_feats(bp_val)
        raw_units = ce_units[ri]
        ce_parsed = parse_collision_energy(
            ce_evs[ri],
            ce_origs[ri],
            None if raw_units is None else str(raw_units),
            precursor_mz=proc.precursor_mz,
        )
        bag_spectra.append(
            {
                "mzs": proc.mzs,
                "intensities": proc.intensities,
                "peak_flags": proc.peak_flags,
                "target_mzs": proc.target_mzs,
                "target_probs": proc.target_probs,
                "cond_adduct": add_id,
                "cond_pol": pol_id,
                "cond_inst": inst_id,
                "ce_values": ce_parsed.ce_values,
                "ce_mask": ce_parsed.ce_mask,
                "ce_flags": ce_parsed.ce_flags,
                "base_peak_feats": bp_feats,
                "precursor_mz": float(proc.precursor_mz),
                "quality_weight": float(proc.quality_weight),
            }
        )
        iso_flags = (proc.peak_flags[:, 1] > 0.5) | (proc.peak_flags[:, 2] > 0.5)
        iso_p2 = proc.peak_flags[:, 2] > 0.5
        stage1_inputs.append(
            Stage1SpectrumInput(
                precursor_mz=float(proc.precursor_mz),
                adduct=add_str,
                peak_mzs=proc.mzs,
                peak_ints=proc.intensities,
                iso_flags=iso_flags,
                iso_p2_flags=iso_p2,
                base_peak_intensity=bp_val,
                quality_weight=float(proc.quality_weight),
            )
        )
        q_mz = proc.target_mzs if proc.target_mzs.size > 0 else proc.mzs
        q_pr = proc.target_probs if proc.target_probs.size > 0 else proc.intensities
        query_specs.append(
            QuerySpectrum(
                mzs=q_mz,
                probs=q_pr,
                precursor_mz=float(proc.precursor_mz),
                adduct=add_str,
                polarity=pol_id,
                quality_weight=float(proc.quality_weight),
            )
        )
        used_adducts.append(add_str)

    return bag_spectra, stage1_inputs, query_specs, tuple(sorted(set(used_adducts)))


def extract_stage1_and_routes(
    molecule_id: str,
    metric_ik14: str,
    bag_spectra: Sequence[dict[str, Any]],
    stage1_inputs: Sequence[Stage1SpectrumInput],
    query_specs: Sequence[QuerySpectrum],
    world_model: UnifiedWorldModel,
    formula_head: FormulaCrossAttentionHead,
    device: torch.device,
    spectral_lib: SpectralLibraryStore | None = None,
    structure_index: EngineBStructureIndex | None = None,
    engine_c: EngineCGenerator | None = None,
    formula_log_priors: Mapping[str, float] | None = None,
    db_formula_table: Sequence[tuple[str, float]] | None = None,
    inf_cfg: KaggleInferenceConfig | None = None,
    exclude_ik14s: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Run Stage 0 encoding, Stage 1 formula head, and CPU Engine A/B/C1 candidate union."""
    cfg = KaggleInferenceConfig() if inf_cfg is None else inf_cfg

    with torch.no_grad():
        spec_batch = collate_bag_spectra_for_model(
            bag_spectra, device=device, max_peaks=cfg.max_peaks
        )
        _cond_e, peak_out, set_out = world_model.encode_spectra_bag(spec_batch)
        z_mol = set_out.z_mol.squeeze(0).float().cpu().numpy()
        fp_logits = set_out.fp_logits.squeeze(0).float().cpu().numpy()
        aux_preds = set_out.aux_preds.squeeze(0).float().cpu().numpy()
        z_specs = peak_out.z_spec.float().cpu().numpy()

    query_specs_lat = [
        QuerySpectrum(
            mzs=q.mzs,
            probs=q.probs,
            precursor_mz=q.precursor_mz,
            adduct=q.adduct,
            polarity=q.polarity,
            quality_weight=q.quality_weight,
            z_spec=z_specs[i],
        )
        for i, q in enumerate(query_specs)
    ]

    mass_obs = [
        SpectrumMassObs(
            precursor_mz=sp.precursor_mz,
            adduct=sp.adduct,
            base_peak_intensity=sp.base_peak_intensity,
        )
        for sp in stage1_inputs
    ]
    consensus = compute_consensus_neutral_mass(mass_obs)
    f_item = build_stage1_formula_candidates(
        molecule_id=molecule_id,
        metric_ik14=metric_ik14,
        bag_spectra=stage1_inputs,
        aux_preds_32=aux_preds,
        z_mol=z_mol,
        formula_log_priors=formula_log_priors,
        db_formula_set=db_formula_table,
        c_max=formula_head.cfg.c_max,
        halogen_prob_threshold=formula_head.cfg.halogen_prob_threshold,
    )

    with torch.no_grad():
        f_batch = collate_formula_examples([f_item])
        f_out = formula_head(
            z_mol=f_batch["z_mol"].to(device),
            aux_preds=f_batch["aux_preds"].to(device),
            cand_feats=f_batch["cand_feats"].to(device),
            cand_mask=f_batch["cand_mask"].to(device),
        )
        f_probs = f_out.probs.squeeze(0).float().cpu().numpy()[: len(f_item.formulas)]

    f_sel = select_top_k_formulas(
        formulas=f_item.formulas,
        probs=f_probs,
        consensus_mass=consensus.consensus_mass,
        small_mass_k_cap=cfg.top_k_formulas,
        high_mass_k_cap=cfg.high_mass_top_k_formulas,
        mass_threshold=cfg.high_mass_threshold,
    )
    formula_prob_map = {
        f: float(p) for f, p in zip(f_item.formulas, f_probs.tolist(), strict=True)
    }

    ea_cands = []
    analog_seeds = []
    if spectral_lib is not None:
        ea_cands = spectral_lib.query_bag(
            query_specs_lat,
            exclude_ik14s=exclude_ik14s,
            top_k=cfg.engine_a_topk,
        )
        mean_z_spec = np.mean(z_specs, axis=0)
        analog_seeds.extend(
            spectral_lib.search_analogs(
                mean_z_spec,
                top_k=cfg.engine_a_analog_seeds,
                exclude_ik14s=exclude_ik14s,
            )
        )

    eb_cands: list[EngineBCandidate] = []
    if structure_index is not None:
        eb_cands = retrieve_engine_b_candidates(
            structure_index=structure_index,
            neutral_mass=consensus.consensus_mass,
            top_k_formulas=f_sel.formulas,
            z_mol=z_mol,
            fp_logits=fp_logits,
            top_k_stage2b=cfg.engine_b_topk,
            tail_prescreen_k=cfg.engine_b_pubchem_prefilter,
            exclude_ik14s=exclude_ik14s,
        )
        analog_seeds.extend(
            structure_index.bio_core.search_analogs(
                z_mol,
                top_k=cfg.engine_c_seeds,
                exclude_ik14s=exclude_ik14s,
            )
        )

    ec1_cands: list[EngineCCandidate] = []
    if engine_c is not None and analog_seeds:
        ec1_cands = engine_c.generate_c1_candidates(
            seeds=analog_seeds[: cfg.engine_c_seeds],
            target_formulas=f_sel.formulas,
            neutral_mass=consensus.consensus_mass,
            fp_logits=fp_logits,
            exclude_ik14s=exclude_ik14s,
        )

    scaffold_blocks: list[str] = []
    for seed in analog_seeds[:8]:
        canon = canonicalize_mol_2d(seed.canonical_smiles)
        if canon is None:
            continue
        try:
            safe_s = encode_safe(canon.mol)
            core_blk, _ = extract_safe_core_span(safe_s)
            if core_blk:
                scaffold_blocks.append(core_blk)
        except ValueError:
            continue

    merged = merge_candidate_routes(
        engine_a_cands=ea_cands,
        engine_b_cands=eb_cands,
        engine_c_cands=ec1_cands,
        formula_prob_map=formula_prob_map,
        consensus_mass=consensus.consensus_mass,
    )
    extra_smiles = [s.canonical_smiles for s in analog_seeds[:16]]
    return {
        "molecule_id": molecule_id,
        "consensus_mass": float(consensus.consensus_mass),
        "has_fluorine": bool(f_item.has_fluorine),
        "bag_spectra": list(bag_spectra),
        "formula_formulas": list(f_sel.formulas),
        "formula_probs": dict(formula_prob_map),
        "formula_entropy": float(f_sel.entropy),
        "z_mol": np.asarray(z_mol, dtype=np.float32),
        "fp_logits": np.asarray(fp_logits, dtype=np.float32),
        "scaffold_safe_blocks": scaffold_blocks,
        "candidates": merged,
        "extra_smiles": extra_smiles,
    }


def _prelim_rank_candidates(candidates: Sequence[UnifiedCandidate]) -> list[UnifiedCandidate]:
    def _key(c: UnifiedCandidate) -> tuple[float, float, str]:
        if c.route_in_engine_a:
            sc = 100.0 + float(c.lib_max_ent) + 0.25 * float(c.lib_timstof_hit)
        else:
            sc = 2.0 * float(c.cos_zmol_zgraph) + 0.1 * float(c.fp_llr_blk)
        return (-sc, abs(c.prec_abs_ppm_err), c.metric_ik14)

    return sorted(candidates, key=_key)


def run_infer_phase1(
    test_parquet: str | Path,
    work_dir: str | Path,
    task_cfg: KaggleInferenceTaskConfig | None = None,
    world_model_ckpt: str | Path | None = None,
    world_model_cfg: WorldModelConfig | None = None,
    formula_head_ckpt: str | Path | None = None,
    formula_head_cfg: FormulaHeadConfig | None = None,
    index_dir: str | Path | None = None,
    mmp_bank_path: str | Path | None = None,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Phase I: Audit test.parquet, run CPU/MMAP Engine A/B/C1 retrieval, write shards."""
    t0 = time.perf_counter()
    cfg = (
        KaggleInferenceTaskConfig(
            paths=PathsConfig(
                data_dir=Path(test_parquet).parent,
                out_dir=Path(work_dir),
                cache_dir=Path(work_dir) / "cache",
            )
        )
        if task_cfg is None
        else task_cfg
    )
    inf_cfg = cfg.inference
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)

    audit = audit_parquet_schema(test_parquet, split="test")
    test_df = pd.read_parquet(test_parquet)
    curation_cfg = CurationConfig()
    dev = torch.device(device_str)

    world_model = load_world_model_checkpoint(world_model_ckpt, device=dev, wm_cfg=world_model_cfg)
    formula_head = load_formula_head_checkpoint(
        formula_head_ckpt, device=dev, head_cfg=formula_head_cfg
    )

    idx_root = Path(index_dir) if index_dir is not None else None
    spectral_lib: SpectralLibraryStore | None = None
    structure_index: EngineBStructureIndex | None = None
    bit_priors: np.ndarray | None = None

    if idx_root is not None:
        spec_dir = idx_root / "spectral_lib"
        if (spec_dir / "manifest.json").is_file():
            spectral_lib = SpectralLibraryStore(spec_dir)
        bio_dir = idx_root / "bio_core"
        tail_dir = idx_root / "pubchem_tail"
        if (bio_dir / "manifest.json").is_file():
            structure_index = EngineBStructureIndex.open(
                bio_core_dir=bio_dir,
                pubchem_tail_dir=tail_dir if (tail_dir / "manifest.json").is_file() else None,
            )
            bit_priors = np.asarray(structure_index.bio_core.bit_priors, dtype=np.float32)

    analog_cfg = AnalogEditsConfig(
        mmp_bank_path=str(mmp_bank_path) if mmp_bank_path is not None else None
    )
    engine_c = EngineCGenerator(cfg=analog_cfg, bit_priors=bit_priors)

    mol_order: list[str] = []
    mol_groups: dict[str, pd.DataFrame] = {}
    for mid_raw, grp in test_df.groupby("molecule_id", sort=False):
        mid = str(mid_raw)
        mol_order.append(mid)
        mol_groups[mid] = grp.reset_index(drop=True)

    n_workers = max(int(inf_cfg.num_gpu_workers), 1)
    shard_bins: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]

    for m_idx, mid in enumerate(mol_order):
        bag_spectra, st1_inputs, q_specs, _ = prepare_bag_inputs_from_rows(
            mol_groups[mid],
            curation_cfg=curation_cfg,
            s_max=inf_cfg.s_max,
            sort_by_timstof_quality=inf_cfg.default_adduct_weight_timstof,
        )
        extracted = extract_stage1_and_routes(
            molecule_id=mid,
            metric_ik14=mid,
            bag_spectra=bag_spectra,
            stage1_inputs=st1_inputs,
            query_specs=q_specs,
            world_model=world_model,
            formula_head=formula_head,
            device=dev,
            spectral_lib=spectral_lib,
            structure_index=structure_index,
            engine_c=engine_c,
            inf_cfg=inf_cfg,
        )
        shard_bins[m_idx % n_workers].append(extracted)

    if bit_priors is not None:
        np.save(work_path / "bit_priors.npy", bit_priors)

    shard_paths: list[str] = []
    for w_i, items in enumerate(shard_bins):
        sp = work_path / f"phase1_shard_{w_i}.pkl"
        tmp_sp = sp.with_suffix(".pkl.tmp")
        with tmp_sp.open("wb") as fh:
            pickle.dump(items, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_sp, sp)
        shard_paths.append(str(sp))

    if structure_index is not None:
        structure_index.close()
    del world_model, formula_head, spectral_lib, structure_index, engine_c
    gc.collect()

    manifest = {
        "test_parquet": str(test_parquet),
        "schema_columns": list(audit.column_names),
        "num_molecules": len(mol_order),
        "molecule_ids": mol_order,
        "num_workers": n_workers,
        "shard_paths": shard_paths,
        "has_bit_priors": bit_priors is not None,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (work_path / "phase1_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _run_c2_for_bag(
    item: Mapping[str, Any],
    sampler: SafeDiffusionSampler | None,
    bit_priors: np.ndarray | None,
    inf_cfg: KaggleInferenceConfig,
) -> list[EngineCCandidate]:
    if sampler is None or not item["formula_formulas"]:
        return []
    engine_c = EngineCGenerator(
        cfg=AnalogEditsConfig(
            use_enzymatic_smarts=False,
            c2_samples_per_formula=int(inf_cfg.c2_samples_per_formula),
        ),
        bit_priors=bit_priors,
    )
    formulas: list[str] = list(item["formula_formulas"])[:2]
    consensus_mass = float(item["consensus_mass"])
    return engine_c.generate_c2_candidates(
        seeds=list(item.get("extra_smiles", []))[:6],
        target_formulas=formulas,
        neutral_mass=consensus_mass,
        z_mol=item["z_mol"],
        fp_logits=item["fp_logits"],
        c2_sampler=sampler,
    )


def _merge_c2_into_candidates(
    existing: Sequence[UnifiedCandidate],
    c2_cands: Sequence[EngineCCandidate],
    formula_prob_map: Mapping[str, float],
    consensus_mass: float,
) -> list[UnifiedCandidate]:
    if not c2_cands:
        return list(existing)
    by_ik: dict[str, UnifiedCandidate] = {c.metric_ik14: c for c in existing}
    extra_merged = merge_candidate_routes(
        engine_c_cands=c2_cands,
        formula_prob_map=formula_prob_map,
        consensus_mass=consensus_mass,
    )
    for nc in extra_merged:
        if nc.metric_ik14 in by_ik:
            cur = by_ik[nc.metric_ik14]
            cur.route_in_engine_c2 = cur.route_in_engine_c2 or nc.route_in_engine_c2
            cur.c2_nll = nc.c2_nll if cur.c2_nll == 0.0 else min(cur.c2_nll, nc.c2_nll)
            if cur.edit_steps < 0:
                cur.edit_steps = nc.edit_steps
        else:
            by_ik[nc.metric_ik14] = nc
    return list(by_ik.values())


def run_infer_shard(
    shard_path: str | Path,
    out_parquet: str | Path,
    task_cfg: KaggleInferenceTaskConfig | None = None,
    world_model_ckpt: str | Path | None = None,
    world_model_cfg: WorldModelConfig | None = None,
    diffusion_ckpt: str | Path | None = None,
    reranker_dir: str | Path | None = None,
    allocator_config_path: str | Path | None = None,
    bit_priors_path: str | Path | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Phase II: Execute one isolated GPU worker shard with adaptive time watchdog."""
    t0 = time.perf_counter()
    mono_start = time.monotonic()
    cfg: KaggleInferenceTaskConfig
    if task_cfg is not None:
        cfg = task_cfg
    else:
        saved_task_cfg = Path(shard_path).parent / "inference_task_config.json"
        if saved_task_cfg.is_file():
            cfg = KaggleInferenceTaskConfig.model_validate(
                json.loads(saved_task_cfg.read_text(encoding="utf-8"))
            )
        else:
            cfg = KaggleInferenceTaskConfig(
                paths=PathsConfig(
                    data_dir=Path(shard_path).parent,
                    out_dir=Path(out_parquet).parent,
                    cache_dir=Path(out_parquet).parent / "cache",
                )
            )
    inf_cfg = cfg.inference

    eff_wm_cfg = world_model_cfg
    if eff_wm_cfg is None:
        saved_wm_cfg = Path(shard_path).parent / "world_model_config.json"
        if saved_wm_cfg.is_file():
            eff_wm_cfg = WorldModelConfig.model_validate(
                json.loads(saved_wm_cfg.read_text(encoding="utf-8"))
            )

    dev = (
        torch.device(device_str)
        if device_str is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    world_model = load_world_model_checkpoint(world_model_ckpt, device=dev, wm_cfg=eff_wm_cfg)
    sampler: SafeCandidateSampler | None = load_safe_sampler_checkpoint(
        diffusion_ckpt,
        device=dev,
        sample_steps=inf_cfg.c2_sample_steps,
        seed=cfg.repro.seed,
    )

    reranker: Stage3MetaReranker | None = None
    if reranker_dir is not None and (Path(reranker_dir) / "reranker_meta.json").is_file():
        reranker = Stage3MetaReranker.load(reranker_dir, omp_num_threads=inf_cfg.omp_num_threads)

    alloc_cfg = SlotAllocatorConfig(fallback_smiles=inf_cfg.fallback_smiles)
    if allocator_config_path is not None and Path(allocator_config_path).is_file():
        alloc_cfg = SlotAllocatorConfig.model_validate(
            json.loads(Path(allocator_config_path).read_text(encoding="utf-8"))
        )

    bp_path = (
        Path(bit_priors_path)
        if bit_priors_path is not None
        else Path(shard_path).parent / "bit_priors.npy"
    )
    bit_priors = np.load(bp_path) if bp_path.is_file() else None

    with Path(shard_path).open("rb") as fh:
        shard_items: list[dict[str, Any]] = pickle.load(fh)

    rows: list[dict[str, Any]] = []
    watchdog_tripped = False

    for item in shard_items:
        mid = str(item["molecule_id"])
        elapsed = time.monotonic() - mono_start
        cands: list[UnifiedCandidate] = list(item["candidates"])

        if elapsed >= float(inf_cfg.watchdog_max_seconds):
            watchdog_tripped = True
            ranked = _prelim_rank_candidates(cands)[:25]
            fallback_alloc = [
                AllocatedCandidate(
                    rank=i + 1,
                    metric_ik14=c.metric_ik14,
                    canonical_smiles=c.canonical_smiles,
                    formula=c.formula,
                    posterior_prob=1.0 / float(i + 1),
                    raw_reranker_prob=1.0 / float(i + 1),
                    route_origin=f"{c.candidate_origin}_watchdog",
                )
                for i, c in enumerate(ranked)
            ]
            final_slots = apply_fallback_ladder(
                selected=fallback_alloc,
                extra_candidates=cands,
                extra_smiles=item.get("extra_smiles", ()),
                max_slots=25,
                fallback_smiles=inf_cfg.fallback_smiles,
            )
        else:
            if isinstance(sampler, SafeDiffusionSampler):
                c2_cands = _run_c2_for_bag(
                    item, sampler=sampler, bit_priors=bit_priors, inf_cfg=inf_cfg
                )
                cands = _merge_c2_into_candidates(
                    cands,
                    c2_cands=c2_cands,
                    formula_prob_map=item["formula_probs"],
                    consensus_mass=float(item["consensus_mass"]),
                )

            cands_top = _prelim_rank_candidates(cands)[: max(int(inf_cfg.stage2b_verify_top_m), 1)]
            enable_cyc = reranker.cfg.enable_cycle_consistency if reranker else True
            verifs: dict[str, Stage2BVerificationResult] = verify_candidates_stage2b(
                candidates=cands_top,
                bag_spectra=item["bag_spectra"],
                world_model=world_model,
                device=dev,
                z_mol=item["z_mol"],
                fp_logits=item["fp_logits"],
                bit_priors=bit_priors,
                batch_size=inf_cfg.stage2b_batch_size,
                max_peaks=inf_cfg.max_peaks,
                enable_cycle_consistency=enable_cyc,
                use_amp_fp16=inf_cfg.use_fp16_gpu,
            )

            x_mat = build_stage3_feature_matrix(
                candidates=cands_top,
                verifications=verifs,
                stage1_formula_entropy=float(item["formula_entropy"]),
                bag_num_spectra=len(item["bag_spectra"]),
            )

            if reranker is not None and cands_top:
                probs, _raw, p_none = reranker.predict_bag(x_mat, molecule_id=mid)
            elif cands_top:
                # Physics-first heuristic score when no trained reranker is attached.
                raw_h = np.array(
                    [
                        (
                            2.0 * verifs[c.metric_ik14].fwd_entropy_agg
                            if c.metric_ik14 in verifs
                            else 0.0
                        )
                        + (3.0 * c.lib_max_ent if c.route_in_engine_a else c.cos_zmol_zgraph)
                        for c in cands_top
                    ],
                    dtype=np.float64,
                )
                exp_h = np.exp(np.clip(raw_h - np.max(raw_h), -20.0, 20.0))
                probs = exp_h / np.sum(exp_h)
                p_none = 0.2
            else:
                probs = np.zeros((0,), dtype=np.float64)
                p_none = 1.0

            final_slots = allocate_top25_slots(
                candidates=cands_top,
                reranker_probs=probs,
                cfg=alloc_cfg,
                formula_probs=item["formula_probs"],
                p_none_listnet=p_none,
                extra_smiles=item.get("extra_smiles", ()),
            )

        smiles_list = [s.canonical_smiles for s in final_slots[:25]]
        rows.append(
            {
                "molecule_id": mid,
                "smiles_joined": ";".join(smiles_list),
                "top1_origin": final_slots[0].route_origin if final_slots else "fallback",
                "watchdog_fallback": watchdog_tripped,
            }
        )

    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = out_path.with_suffix(".parquet.tmp")
    pd.DataFrame(rows).to_parquet(tmp_pq, index=False)
    os.replace(tmp_pq, out_path)

    return {
        "shard_path": str(shard_path),
        "out_parquet": str(out_path),
        "num_molecules": len(rows),
        "watchdog_tripped": watchdog_tripped,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run_infer_merge(
    manifest_path: str | Path,
    shard_parquets: Sequence[str | Path],
    out_submission: str | Path,
    fallback_smiles: str = "CCO",
) -> dict[str, Any]:
    """Phase III: Gather Phase II shards, enforce fallback completeness, validate submission."""
    t0 = time.perf_counter()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected_ids: list[str] = [str(x) for x in manifest["molecule_ids"]]

    predictions: dict[str, list[str]] = {}
    watchdog_count = 0
    for pq_path in shard_parquets:
        p = Path(pq_path)
        if not p.is_file():
            continue
        df = pd.read_parquet(p)
        for row in df.itertuples(index=False):
            mid = str(row.molecule_id)
            joined = str(row.smiles_joined)
            predictions[mid] = [tok for tok in joined.split(";") if tok]
            if bool(getattr(row, "watchdog_fallback", False)):
                watchdog_count += 1

    # Guarantee every test molecule receives a full valid 25-entry fallback list.
    missing_ids = [mid for mid in expected_ids if mid not in predictions or not predictions[mid]]
    for mid in missing_ids:
        padded = apply_fallback_ladder(selected=[], max_slots=25, fallback_smiles=fallback_smiles)
        predictions[mid] = [s.canonical_smiles for s in padded]

    sub_df = format_submission_df(
        predictions=predictions,
        molecule_ids=expected_ids,
        max_rank=25,
        fallback_smiles=fallback_smiles,
    )
    validate_submission_df(sub_df, expected_molecule_ids=expected_ids, max_rank=25)

    out_path = Path(out_submission)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_sub = out_path.with_name(f"{out_path.name}.tmp")
    if out_path.suffix.lower() == ".csv":
        sub_df.to_csv(tmp_sub, index=False)
    else:
        sub_df.to_parquet(tmp_sub, index=False)
    os.replace(tmp_sub, out_path)

    report = {
        "out_submission": str(out_path),
        "num_molecules": len(expected_ids),
        "missing_before_fallback": len(missing_ids),
        "watchdog_fallback_molecules": watchdog_count,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    report_path = out_path.with_name("inference_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_infer_kaggle(
    test_parquet: str | Path,
    out_submission: str | Path,
    work_dir: str | Path | None = None,
    task_cfg: KaggleInferenceTaskConfig | None = None,
    config_path: str | Path | None = None,
    world_model_ckpt: str | Path | None = None,
    world_model_cfg: WorldModelConfig | None = None,
    formula_head_ckpt: str | Path | None = None,
    formula_head_cfg: FormulaHeadConfig | None = None,
    diffusion_ckpt: str | Path | None = None,
    reranker_dir: str | Path | None = None,
    allocator_config_path: str | Path | None = None,
    index_dir: str | Path | None = None,
    mmp_bank_path: str | Path | None = None,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Orchestrate Phase I -> isolated Dual-GPU Phase II subprocesses -> Phase III merge."""
    t0 = time.perf_counter()
    sub_path = Path(out_submission)
    work_path = Path(work_dir) if work_dir is not None else sub_path.parent / "infer_work"
    work_path.mkdir(parents=True, exist_ok=True)

    cfg = (
        KaggleInferenceTaskConfig(
            paths=PathsConfig(
                data_dir=Path(test_parquet).parent,
                out_dir=sub_path.parent,
                cache_dir=work_path / "cache",
            )
        )
        if task_cfg is None
        else task_cfg
    )
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    inf_cfg = cfg.inference

    (work_path / "inference_task_config.json").write_text(
        json.dumps(cfg.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    if world_model_cfg is not None:
        (work_path / "world_model_config.json").write_text(
            json.dumps(world_model_cfg.model_dump(mode="json"), indent=2), encoding="utf-8"
        )

    phase1_dev = "cuda:0" if (device_str == "auto" and torch.cuda.is_available()) else (
        "cpu" if device_str == "auto" else device_str
    )
    phase1_manifest = run_infer_phase1(
        test_parquet=test_parquet,
        work_dir=work_path,
        task_cfg=cfg,
        world_model_ckpt=world_model_ckpt,
        world_model_cfg=world_model_cfg,
        formula_head_ckpt=formula_head_ckpt,
        formula_head_cfg=formula_head_cfg,
        index_dir=index_dir,
        mmp_bank_path=mmp_bank_path,
        device_str=phase1_dev,
    )

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    shard_paths = [Path(p) for p in phase1_manifest["shard_paths"]]
    shard_parquets: list[Path] = []
    procs: list[tuple[int, subprocess.Popen[str], Path]] = []

    for w_i, sp in enumerate(shard_paths):
        pq_out = work_path / f"phase2_shard_{w_i}.parquet"
        shard_parquets.append(pq_out)
        cmd = [
            sys.executable,
            "-m",
            "specworld.pipelines.cli",
            "infer-shard",
            "--shard-path",
            str(sp),
            "--out-parquet",
            str(pq_out),
            "--watchdog-seconds",
            str(inf_cfg.watchdog_max_seconds),
        ]
        if config_path is not None:
            cmd.extend(["--config", str(config_path)])
        if world_model_ckpt is not None:
            cmd.extend(["--world-model-ckpt", str(world_model_ckpt)])
        if diffusion_ckpt is not None:
            cmd.extend(["--diffusion-ckpt", str(diffusion_ckpt)])
        if reranker_dir is not None:
            cmd.extend(["--reranker-dir", str(reranker_dir)])
        if allocator_config_path is not None:
            cmd.extend(["--allocator-config", str(allocator_config_path)])

        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(inf_cfg.omp_num_threads)
        env["MKL_NUM_THREADS"] = str(inf_cfg.omp_num_threads)
        if device_str == "cpu":
            cmd.extend(["--device", "cpu"])
        elif n_gpus >= 1:
            gpu_id = w_i % n_gpus
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            cmd.extend(["--device", "cuda:0"])
        else:
            cmd.extend(["--device", "cpu"])

        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        procs.append((w_i, proc, pq_out))

    worker_failures: list[dict[str, Any]] = []
    for w_i, proc, _pq_out in procs:
        try:
            _stdout, stderr = proc.communicate(timeout=float(inf_cfg.shard_timeout_seconds))
            if proc.returncode != 0:
                worker_failures.append(
                    {"worker": w_i, "returncode": proc.returncode, "stderr": stderr[-800:]}
                )
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            worker_failures.append({"worker": w_i, "timeout": True})

    if worker_failures:
        # Phase III still executes cleanly with fallback ladder if a worker died or timed out.
        with contextlib.suppress(Exception):
            (work_path / "worker_warnings.json").write_text(
                json.dumps(worker_failures, indent=2), encoding="utf-8"
            )

    merge_report = run_infer_merge(
        manifest_path=work_path / "phase1_manifest.json",
        shard_parquets=shard_parquets,
        out_submission=sub_path,
        fallback_smiles=inf_cfg.fallback_smiles,
    )
    return {
        "phase1": {k: v for k, v in phase1_manifest.items() if k != "molecule_ids"},
        "merge": merge_report,
        "worker_failures": worker_failures,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
