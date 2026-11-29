"""End-to-end ETL pipeline: audit train.parquet, preprocess, split, and build H(G) LMDB."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

from specworld.chemistry.adducts import get_adduct_spec
from specworld.chemistry.subformula_basis import (
    DEFAULT_K_MAX_TRAIN,
    MAX_ATOMS_BITSET,
    compute_basis_spectrum_coverage,
)
from specworld.data.datasets import (
    MoleculeCacheLMDB,
    MoleculeRecord,
    compute_molecule_record,
)
from specworld.data.preprocess import preprocess_spectrum
from specworld.data.schema import (
    ENVEDA_NP_LIB,
    CurationConfig,
    Splits3TierConfig,
    audit_parquet_schema,
)
from specworld.data.splits import build_three_tier_splits


def run_prepare_data(
    input_parquet: str | Path,
    out_dir: str | Path,
    curation_cfg: CurationConfig | None = None,
    splits_cfg: Splits3TierConfig | None = None,
    seed: int = 42,
    build_lmdb: bool = True,
    k_max: int = DEFAULT_K_MAX_TRAIN,
    map_size_bytes: int = 1 << 30,
) -> dict[str, Any]:
    """Execute deterministic curation, 3-tier + Lockbox splitting, and H(G) LMDB cache build."""
    t0 = time.perf_counter()
    c_cfg = CurationConfig() if curation_cfg is None else curation_cfg
    s_cfg = Splits3TierConfig() if splits_cfg is None else splits_cfg
    in_path = Path(input_parquet)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    schema_audit = audit_parquet_schema(in_path, split="train")
    raw_df = pd.read_parquet(in_path)

    quality_weights: list[float] = []
    clean_frag_counts: list[int] = []
    keep_flags: list[bool] = []
    target_mzs_col: list[list[float]] = []
    target_probs_col: list[list[float]] = []

    raw_mzs_list = raw_df["ms2_mzs"].tolist()
    raw_ints_list = raw_df["ms2_normalized_intensities"].tolist()
    prec_mzs_list = raw_df["precursor_mz"].astype(np.float64).tolist()
    ppm_errs_list = raw_df["precursor_error_ppm"].tolist()

    for mzs, ints, pmz, perr in zip(
        raw_mzs_list, raw_ints_list, prec_mzs_list, ppm_errs_list, strict=True
    ):
        err_val = (
            None
            if perr is None or (isinstance(perr, float) and math.isnan(perr))
            else float(perr)
        )
        proc = preprocess_spectrum(
            mzs,
            ints,
            precursor_mz=float(pmz),
            precursor_error_ppm=err_val,
            cfg=c_cfg,
            is_training=True,
        )
        quality_weights.append(proc.quality_weight)
        clean_frag_counts.append(proc.num_fragments)
        keep_flags.append(proc.keep_for_training)
        target_mzs_col.append(proc.target_mzs.tolist())
        target_probs_col.append(proc.target_probs.tolist())

    work_df = raw_df.copy()
    work_df["quality_weight"] = quality_weights
    work_df["num_clean_fragments"] = clean_frag_counts
    work_df["keep_for_training"] = keep_flags
    work_df["clean_target_mzs"] = target_mzs_col
    work_df["clean_target_probs"] = target_probs_col

    curated_df = work_df[work_df["keep_for_training"]].copy()
    if curated_df.empty:
        raise ValueError("Zero spectra survived curation quality filtering")

    molecules_df, annotated_df, split_report = build_three_tier_splits(
        curated_df,
        cfg=s_cfg,
        seed=seed,
    )

    records_by_ik: dict[str, MoleculeRecord] = {}
    skipped_over_limit = 0
    for smi in molecules_df["canonical_smiles"].astype(str).tolist():
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() > MAX_ATOMS_BITSET:
            skipped_over_limit += 1
            continue
        try:
            rec = compute_molecule_record(smi, k_max=k_max)
            records_by_ik[rec.metric_ik14] = rec
        except ValueError:
            skipped_over_limit += 1

    lmdb_path = out_path / "molecule_cache.lmdb"
    if build_lmdb and records_by_ik:
        MoleculeCacheLMDB.write_records(
            lmdb_path,
            list(records_by_ik.values()),
            map_size_bytes=map_size_bytes,
        )

    # Evaluate P0 H(G) intensity coverage gate on enveda-np-examples spectra.
    enp_covs: list[float] = []
    enp_mask = annotated_df["ingest_lib"].astype(str) == ENVEDA_NP_LIB
    enp_rows = annotated_df[enp_mask]
    for ik, add_str, tmzs, tprobs in zip(
        enp_rows["metric_ik14"].astype(str).tolist(),
        enp_rows["adduct"].astype(str).tolist(),
        enp_rows["clean_target_mzs"].tolist(),
        enp_rows["clean_target_probs"].tolist(),
        strict=True,
    ):
        mol_rec = records_by_ik.get(ik)
        if mol_rec is None or get_adduct_spec(add_str) is None:
            continue
        cov, _, _, _ = compute_basis_spectrum_coverage(
            mol_rec.basis,
            adduct=add_str,
            mzs=np.asarray(tmzs, dtype=np.float64),
            intensities=np.asarray(tprobs, dtype=np.float64),
            ppm_tol=15.0,
            min_da_tol=0.003,
        )
        enp_covs.append(cov)

    median_cov: float | None = float(np.median(enp_covs)) if enp_covs else None
    cov_gate_passed = (
        True if median_cov is None else (median_cov >= s_cfg.min_enveda_np_coverage_gate)
    )

    curated_parquet = out_path / "curated_spectra.parquet"
    molecules_parquet = out_path / "molecules.parquet"
    splits_parquet = out_path / "splits.parquet"
    report_json = out_path / "prepare_report.json"

    annotated_df.to_parquet(curated_parquet, index=False)
    molecules_df.to_parquet(molecules_parquet, index=False)
    molecules_df[
        [
            "metric_ik14",
            "canonical_smiles",
            "cluster_id",
            "split",
            "stage3_fold",
            "val_class1b_query_lib",
        ]
    ].to_parquet(splits_parquet, index=False)

    report: dict[str, Any] = {
        "input_parquet": str(in_path),
        "num_input_columns": schema_audit.num_columns,
        "num_raw_spectra": int(len(raw_df)),
        "num_curated_spectra": int(len(annotated_df)),
        "num_molecules": split_report.num_molecules,
        "counts_by_split": split_report.counts_by_split,
        "spectra_by_eval_role": split_report.spectra_by_eval_role,
        "max_tanimoto_val_lockbox_vs_train": split_report.max_tanimoto_val_lockbox_vs_train,
        "num_quarantined_near_val": split_report.num_quarantined_near_val,
        "overlap_checks_passed": split_report.overlap_checks_passed,
        "num_lmdb_records": len(records_by_ik) if build_lmdb else 0,
        "skipped_molecules": skipped_over_limit,
        "num_enveda_np_eval_spectra": len(enp_covs),
        "median_enveda_np_coverage": median_cov,
        "min_enveda_np_coverage_gate": s_cfg.min_enveda_np_coverage_gate,
        "enveda_np_coverage_gate_passed": cov_gate_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "artifacts": {
            "curated_spectra_parquet": str(curated_parquet),
            "molecules_parquet": str(molecules_parquet),
            "splits_parquet": str(splits_parquet),
            "molecule_cache_lmdb": str(lmdb_path) if build_lmdb else None,
        },
    }
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
