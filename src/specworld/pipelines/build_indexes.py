"""Build Engine A spectral store and Engine B Bio-Core+ / PubChem tail offline indexes."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from specworld.chemistry.adducts import get_adduct_id
from specworld.chemistry.canonicalize import canonicalize_mol_2d, standardize_external_smiles
from specworld.chemistry.fingerprints import compute_fingerprint_4096_from_mol, select_top_mi_bits
from specworld.chemistry.graph_features import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    featurize_molecular_graph,
)
from specworld.config import BaseConfig, PathsConfig, seed_everything
from specworld.data.preprocess import preprocess_spectrum
from specworld.data.schema import (
    CE_MAX_LEN,
    CurationConfig,
    encode_base_peak_feats,
    normalize_instrument_family,
    normalize_polarity,
    parse_collision_energy,
)
from specworld.retrieval.spectral_library import SpectralLibraryStore
from specworld.retrieval.structure_index import (
    BioCoreIndex,
    PubChemShardStore,
    _has_allowed_elements_only,
)


class SpectralLibBuildConfig(BaseModel):
    """Engine A spectral index build and query hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    ppm_tol: float = 15.0
    min_da_tol: float = 0.005
    mass_ppm_tol: float = 25.0
    build_faiss: bool = True
    faiss_ivf_threshold: int = 4096
    faiss_nlist: int = 64


class BioCoreBuildConfig(BaseModel):
    """Engine B Bio-Core+ LMDB & FAISS build hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    min_mass_da: float = 140.0
    max_mass_da: float = 1200.0
    max_heavy_atoms: int = 112
    compact_lmdb: bool = True
    lmdb_map_size_mb: int = 128
    build_faiss: bool = True
    faiss_ivf_threshold: int = 4096
    faiss_nlist: int = 64
    faiss_pq_m: int = 32
    faiss_pq_nbits: int = 8


class PubChemTailBuildConfig(BaseModel):
    """Pluggable 256-shard blake2b Zstd PubChem long-tail configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    num_shards: int = 256
    top_mi_bits: int = 1024


class Stage2APrefilterConfig(BaseModel):
    """Vectorized Stage 2A prescreening weights and caps."""

    model_config = ConfigDict(extra="forbid")

    bypass_ppm_tol: float = 25.0
    top_k_stage2b: int = 200
    tail_prescreen_k: int = 1000
    block_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    fp_temp: float = 1.0
    fp_clamp_eps: float = 0.01
    w_cos: float = 1.0
    w_llr: float = 0.25
    w_bio: float = 0.1


class IndexBuildTaskConfig(BaseConfig):
    """Top-level configuration schema for build-indexes."""

    model_config = ConfigDict(extra="forbid")

    spectral_lib: SpectralLibBuildConfig = Field(default_factory=SpectralLibBuildConfig)
    bio_core: BioCoreBuildConfig = Field(default_factory=BioCoreBuildConfig)
    pubchem_tail: PubChemTailBuildConfig = Field(default_factory=PubChemTailBuildConfig)
    stage2a: Stage2APrefilterConfig = Field(default_factory=Stage2APrefilterConfig)


def _encode_latents_with_world_model(
    ref_spectra_df: pd.DataFrame,
    biocore_smiles: list[str],
    world_model_cfg: Any,
    world_model_ckpt: str | Path,
    device_str: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from safetensors.torch import load_file

    from specworld.models.layers import WorldModelConfig
    from specworld.models.world_model import UnifiedWorldModel

    wm_cfg = WorldModelConfig() if world_model_cfg is None else world_model_cfg
    device = (
        torch.device(device_str)
        if device_str is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = UnifiedWorldModel(wm_cfg).to(device)
    p = Path(world_model_ckpt)
    if p.suffix == ".safetensors":
        state = load_file(str(p), device=str(device))
    else:
        raw = torch.load(p, map_location=device, weights_only=False)
        state = raw.get("model_state_dict", raw)
    model.load_state_dict(state, strict=True)
    model.eval()

    c_cfg = CurationConfig()
    n_ref = len(ref_spectra_df)
    spec_latents = np.zeros((n_ref, wm_cfg.d_model), dtype=np.float16)

    raw_mzs = ref_spectra_df["ms2_mzs"].tolist()
    raw_ints = ref_spectra_df["ms2_normalized_intensities"].tolist()
    prec_list = ref_spectra_df["precursor_mz"].astype(np.float64).tolist()
    add_list = ref_spectra_df["adduct"].astype(str).tolist()
    pol_list = ref_spectra_df["ionization_mode"].tolist()
    inst_list = (
        ref_spectra_df["instrument_type"].tolist()
        if "instrument_type" in ref_spectra_df.columns
        else [None] * n_ref
    )
    bp_list = (
        ref_spectra_df["base_peak_intensity"].tolist()
        if "base_peak_intensity" in ref_spectra_df.columns
        else [None] * n_ref
    )
    ce_ev_list = (
        ref_spectra_df["collision_energy_ev"].tolist()
        if "collision_energy_ev" in ref_spectra_df.columns
        else [None] * n_ref
    )
    ce_orig_list = (
        ref_spectra_df["collision_energy_orig"].tolist()
        if "collision_energy_orig" in ref_spectra_df.columns
        else [None] * n_ref
    )
    ce_units_list = (
        ref_spectra_df["collision_energy_orig_units"].tolist()
        if "collision_energy_orig_units" in ref_spectra_df.columns
        else [None] * n_ref
    )

    batch_sz = 64
    with torch.no_grad():
        for start in range(0, n_ref, batch_sz):
            end = min(start + batch_sz, n_ref)
            b_n = end - start
            mzs_t = torch.zeros((b_n, 128), dtype=torch.float32, device=device)
            ints_t = torch.zeros((b_n, 128), dtype=torch.float32, device=device)
            flags_t = torch.zeros((b_n, 128, 3), dtype=torch.float32, device=device)
            mask_t = torch.zeros((b_n, 128), dtype=torch.bool, device=device)
            add_t = torch.zeros((b_n,), dtype=torch.int64, device=device)
            pol_t = torch.zeros((b_n,), dtype=torch.int64, device=device)
            inst_t = torch.zeros((b_n,), dtype=torch.int64, device=device)
            ce_val_t = torch.zeros((b_n, CE_MAX_LEN), dtype=torch.float32, device=device)
            ce_m_t = torch.zeros((b_n, CE_MAX_LEN), dtype=torch.bool, device=device)
            ce_f_t = torch.zeros((b_n, 3), dtype=torch.float32, device=device)
            bp_t = torch.zeros((b_n, 2), dtype=torch.float32, device=device)
            prec_t = torch.zeros((b_n,), dtype=torch.float32, device=device)

            for loc_i, r_i in enumerate(range(start, end)):
                pmz = float(prec_list[r_i])
                proc = preprocess_spectrum(
                    raw_mzs[r_i], raw_ints[r_i], precursor_mz=pmz, cfg=c_cfg, is_training=False
                )
                n_p = min(int(proc.mzs.shape[0]), 128)
                mzs_t[loc_i, :n_p] = torch.from_numpy(proc.mzs[:n_p]).to(device)
                ints_t[loc_i, :n_p] = torch.from_numpy(proc.intensities[:n_p]).to(device)
                flags_t[loc_i, :n_p] = torch.from_numpy(proc.peak_flags[:n_p]).to(device)
                mask_t[loc_i, :n_p] = True
                add_str = add_list[r_i]
                add_t[loc_i] = get_adduct_id(add_str)
                pol_t[loc_i] = normalize_polarity(pol_list[r_i], adduct=add_str)
                raw_inst = inst_list[r_i]
                inst_t[loc_i] = normalize_instrument_family(
                    None if raw_inst is None else str(raw_inst)
                )
                raw_bp = bp_list[r_i]
                bp_v = (
                    None
                    if raw_bp is None or (isinstance(raw_bp, float) and math.isnan(raw_bp))
                    else float(raw_bp)
                )
                bp_t[loc_i] = torch.from_numpy(encode_base_peak_feats(bp_v)).to(device)
                raw_u = ce_units_list[r_i]
                ce_p = parse_collision_energy(
                    ce_ev_list[r_i],
                    ce_orig_list[r_i],
                    None if raw_u is None else str(raw_u),
                    precursor_mz=pmz,
                )
                ce_val_t[loc_i] = torch.from_numpy(ce_p.ce_values).to(device)
                ce_m_t[loc_i] = torch.from_numpy(ce_p.ce_mask).to(device)
                ce_f_t[loc_i] = torch.from_numpy(ce_p.ce_flags).to(device)
                prec_t[loc_i] = pmz

            cond_e = model.condition_encoder(
                cond_adduct=add_t,
                cond_pol=pol_t,
                cond_inst=inst_t,
                ce_values=ce_val_t,
                ce_mask=ce_m_t,
                ce_flags=ce_f_t,
                base_peak_feats=bp_t,
                precursor_mz=prec_t,
            )
            p_out = model.peak_encoder(
                mzs=mzs_t,
                intensities=ints_t,
                peak_flags=flags_t,
                peak_valid_mask=mask_t,
                precursor_mz=prec_t,
                cond_e=cond_e,
            )
            spec_latents[start:end] = p_out.z_spec.detach().cpu().numpy().astype(np.float16)

    n_bio = len(biocore_smiles)
    z_graphs = np.zeros((n_bio, wm_cfg.d_model), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_bio, batch_sz):
            end = min(start + batch_sz, n_bio)
            feats_chunk = [
                featurize_molecular_graph(smi, canonicalize=False)
                for smi in biocore_smiles[start:end]
            ]
            b_n = len(feats_chunk)
            v_pad = max(max(f.num_atoms for f in feats_chunk), 1)
            e_pad = max(max(f.num_bonds for f in feats_chunk), 1)
            nf = torch.zeros((b_n, v_pad, NODE_FEAT_DIM), dtype=torch.float32, device=device)
            nm = torch.zeros((b_n, v_pad), dtype=torch.bool, device=device)
            ef = torch.zeros((b_n, v_pad, v_pad, EDGE_FEAT_DIM), dtype=torch.float32, device=device)
            spd = torch.zeros((b_n, v_pad, v_pad), dtype=torch.int64, device=device)
            bi = torch.zeros((b_n, e_pad, 2), dtype=torch.int64, device=device)
            bf = torch.zeros((b_n, e_pad, EDGE_FEAT_DIM), dtype=torch.float32, device=device)
            bm = torch.zeros((b_n, e_pad), dtype=torch.bool, device=device)
            for idx_g, g in enumerate(feats_chunk):
                nv, ne = g.num_atoms, g.num_bonds
                nf[idx_g, :nv] = torch.from_numpy(g.node_feats).to(device)
                nm[idx_g, :nv] = True
                ef[idx_g, :nv, :nv] = torch.from_numpy(g.edge_feats).to(device)
                spd[idx_g, :nv, :nv] = torch.from_numpy(g.spd_mat).to(device)
                if ne > 0:
                    bi[idx_g, :ne] = torch.from_numpy(g.bond_index).to(device)
                    bf[idx_g, :ne] = torch.from_numpy(g.bond_feats).to(device)
                    bm[idx_g, :ne] = True
            g_out = model.graph_backbone(nf, nm, ef, spd, bi, bf, bm)
            z_graphs[start:end] = g_out.z_graph.detach().cpu().numpy().astype(np.float32)

    return spec_latents, z_graphs


def run_build_indexes(
    prepared_dir: str | Path,
    out_dir: str | Path,
    task_cfg: IndexBuildTaskConfig | None = None,
    biocore_input: str | Path | None = None,
    pubchem_input: str | Path | None = None,
    world_model_cfg: Any = None,
    world_model_ckpt: str | Path | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Build Engine A SpectralLibraryStore and Engine B Bio-Core+ / PubChem shards."""
    t0 = time.perf_counter()
    cfg = (
        IndexBuildTaskConfig(
            paths=PathsConfig(
                data_dir=Path(prepared_dir),
                out_dir=Path(out_dir),
                cache_dir=Path(out_dir) / "cache",
            )
        )
        if task_cfg is None
        else task_cfg
    )
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)

    prep_path = Path(prepared_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    spectra_df = pd.read_parquet(prep_path / "curated_spectra.parquet")
    molecules_df = pd.read_parquet(prep_path / "molecules.parquet")

    if "in_engine_a_ref" in spectra_df.columns:
        ref_spectra_df = spectra_df[spectra_df["in_engine_a_ref"].astype(bool)].reset_index(
            drop=True
        )
    else:
        ref_spectra_df = spectra_df

    biocore_df = (
        pd.read_parquet(biocore_input)
        if biocore_input is not None
        else molecules_df.copy()
    )

    spec_latents: np.ndarray | None = None
    z_graphs: np.ndarray | None = None
    if world_model_ckpt is not None:
        smi_col = "canonical_smiles" if "canonical_smiles" in biocore_df.columns else "smiles"
        bc_smiles = biocore_df[smi_col].astype(str).tolist()
        spec_latents, z_graphs = _encode_latents_with_world_model(
            ref_spectra_df=ref_spectra_df,
            biocore_smiles=bc_smiles,
            world_model_cfg=world_model_cfg,
            world_model_ckpt=world_model_ckpt,
            device_str=device_str,
        )

    spec_dir = out_path / "spectral_lib"
    SpectralLibraryStore.build_from_curated(
        spectra_df=ref_spectra_df,
        molecules_df=molecules_df,
        out_dir=spec_dir,
        latents_fp16=spec_latents,
        build_faiss=cfg.spectral_lib.build_faiss,
        faiss_ivf_threshold=cfg.spectral_lib.faiss_ivf_threshold,
        faiss_nlist=cfg.spectral_lib.faiss_nlist,
    )

    bc_cfg = cfg.bio_core
    bio_dir = out_path / "bio_core"
    bio_manifest = BioCoreIndex.build(
        records_df=biocore_df,
        out_dir=bio_dir,
        z_graphs=z_graphs,
        min_mass_da=bc_cfg.min_mass_da,
        max_mass_da=bc_cfg.max_mass_da,
        max_heavy_atoms=bc_cfg.max_heavy_atoms,
        compact_lmdb=bc_cfg.compact_lmdb,
        map_size_bytes=bc_cfg.lmdb_map_size_mb * (1 << 20),
        build_faiss=bc_cfg.build_faiss,
        faiss_ivf_threshold=bc_cfg.faiss_ivf_threshold,
        faiss_nlist=bc_cfg.faiss_nlist,
        faiss_pq_m=bc_cfg.faiss_pq_m,
        faiss_pq_nbits=bc_cfg.faiss_pq_nbits,
        use_external_std=(biocore_input is not None),
    )

    pubchem_manifest: dict[str, Any] | None = None
    tail_dir = out_path / "pubchem_tail"
    if pubchem_input is not None or cfg.pubchem_tail.enabled:
        tail_df = pd.read_parquet(pubchem_input) if pubchem_input is not None else biocore_df
        smi_col_b = "canonical_smiles" if "canonical_smiles" in biocore_df.columns else "smiles"
        fp_rows: list[np.ndarray] = []
        for raw_smi in biocore_df[smi_col_b].astype(str).tolist():
            canon = (
                standardize_external_smiles(raw_smi)
                if biocore_input is not None
                else canonicalize_mol_2d(raw_smi)
            )
            if (
                canon is not None
                and bc_cfg.min_mass_da <= canon.exact_neutral_mass <= bc_cfg.max_mass_da
                and canon.mol.GetNumHeavyAtoms() <= bc_cfg.max_heavy_atoms
                and _has_allowed_elements_only(canon.mol)
            ):
                fp_rows.append(compute_fingerprint_4096_from_mol(canon.mol))
        if fp_rows:
            fp_mat = np.stack(fp_rows, axis=0)
            top_mi = select_top_mi_bits(fp_mat, k=cfg.pubchem_tail.top_mi_bits)
        else:
            top_mi = np.arange(cfg.pubchem_tail.top_mi_bits, dtype=np.int64)

        pubchem_manifest = PubChemShardStore.build(
            records_df=tail_df,
            out_dir=tail_dir,
            top_mi_bit_indices=top_mi,
            num_shards=cfg.pubchem_tail.num_shards,
            min_mass_da=bc_cfg.min_mass_da,
            max_mass_da=bc_cfg.max_mass_da,
            max_heavy_atoms=bc_cfg.max_heavy_atoms,
            use_external_std=(pubchem_input is not None),
        )

    summary: dict[str, Any] = {
        "spectral_lib": json.loads((spec_dir / "manifest.json").read_text(encoding="utf-8")),
        "bio_core": bio_manifest,
        "pubchem_tail": pubchem_manifest,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "artifacts": {
            "spectral_lib_dir": str(spec_dir),
            "bio_core_dir": str(bio_dir),
            "pubchem_tail_dir": str(tail_dir) if pubchem_manifest is not None else None,
        },
    }
    (out_path / "index_build_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
