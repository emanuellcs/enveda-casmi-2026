"""End-to-end tests for Phase I/II/III dual-worker inference, watchdog, and CLI commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from specworld.chemistry.adducts import neutral_mass_to_precursor_mz
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.submission import validate_submission_df
from specworld.config import PathsConfig
from specworld.data.schema import audit_parquet_schema
from specworld.models.formula_head import FormulaCrossAttentionHead, FormulaHeadConfig
from specworld.models.layers import WorldModelConfig
from specworld.models.world_model import UnifiedWorldModel
from specworld.pipelines.cli import build_parser
from specworld.pipelines.infer_kaggle import (
    KaggleInferenceConfig,
    KaggleInferenceTaskConfig,
    run_infer_kaggle,
    run_infer_merge,
    run_infer_phase1,
    run_infer_shard,
)
from specworld.ranking.features import STAGE3_NUM_FEATURES
from specworld.ranking.reranker import (
    MetaRerankerConfig,
    RerankerBagSample,
    SlotAllocatorConfig,
    Stage3MetaReranker,
)
from specworld.retrieval.spectral_library import SpectralLibraryStore
from specworld.retrieval.structure_index import BioCoreIndex


def _build_synthetic_e2e_workspace(tmp_path: Path) -> dict[str, Path | object]:
    torch.manual_seed(11)
    wm_cfg = WorldModelConfig(
        d_model=64,
        n_heads=4,
        d_pair=16,
        n_spec_layers=2,
        d_ff_spec=128,
        pair_update_layers=(0,),
        adaln_rank=32,
        d_ff_comp=128,
        n_set_layers=1,
        d_ff_set=128,
        n_graph_layers=2,
        d_ff_graph=128,
        d_edge_graph=16,
        n_fwd_layers=1,
        d_ff_fwd=128,
        adaln_rank_fwd=32,
        fp_bits=4096,
        aux_dim=32,
        xspec_hidden=64,
        dropout=0.0,
    )
    fh_cfg = FormulaHeadConfig(
        d_mol=64,
        d_aux=32,
        d_head=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        c_max=32,
        dropout=0.0,
    )
    wm = UnifiedWorldModel(wm_cfg)
    fh = FormulaCrossAttentionHead(fh_cfg)

    wm_ckpt = tmp_path / "world_model.pt"
    fh_ckpt = tmp_path / "formula_head.pt"
    torch.save({"model_state_dict": wm.state_dict(), "model_config": wm_cfg.model_dump()}, wm_ckpt)
    torch.save({"model_state_dict": fh.state_dict(), "model_config": fh_cfg.model_dump()}, fh_ckpt)

    # Create test.parquet conforming strictly to TEST_REQUIRED_COLUMNS.
    test_specs = [
        ("MOL_PHENOL", "Oc1ccccc1", "[M+H]+", "positive"),
        ("MOL_ASPIRIN", "CC(=O)Oc1ccccc1C(=O)O", "[M-H]-", "negative"),
        ("MOL_ASPIRIN", "CC(=O)Oc1ccccc1C(=O)O", "[M-H]-", "negative"),
        ("MOL_PYRIDINE", "c1ccncc1", "[M+NH4]+", "positive"),
        ("MOL_ANISALDEHYDE", "COc1ccc(C=O)cc1", "[M+Na]+", "positive"),
    ]
    rows: list[dict[str, object]] = []
    for i, (mid, smi, adduct, pol) in enumerate(test_specs):
        canon = canonicalize_mol_2d(smi)
        assert canon is not None
        pmz = neutral_mass_to_precursor_mz(canon.exact_neutral_mass, adduct)
        frags = [pmz - 18.0106 if pmz > 30.0 else pmz * 0.5, pmz - 2.0, pmz]
        ints = [0.6, 0.3, 1.0]
        rows.append(
            {
                "molecule_id": mid,
                "spectrum_id": f"SPEC_{i:02d}",
                "ms2_mzs": frags,
                "ms2_normalized_intensities": ints,
                "base_peak_intensity": 2.5e5,
                "adduct": adduct,
                "ionization_mode": pol,
                "instrument_type": "Bruker timsTOF",
                "precursor_mz": float(pmz),
                "collision_energy_ev": [20.0 + 5.0 * i],
                "collision_energy_orig": f"{20 + 5 * i} eV",
                "collision_energy_orig_units": "eV",
            }
        )
    test_parquet = tmp_path / "test.parquet"
    pd.DataFrame(rows).to_parquet(test_parquet, index=False)
    audit_parquet_schema(test_parquet, split="test")

    # Build tiny Engine A spectral library + Engine B Bio-Core+ index.
    idx_dir = tmp_path / "indexes"
    phenol = canonicalize_mol_2d("Oc1ccccc1")
    aspirin = canonicalize_mol_2d("CC(=O)Oc1ccccc1C(=O)O")
    benzoate = canonicalize_mol_2d("O=C(O)c1ccccc1")
    assert phenol is not None and aspirin is not None and benzoate is not None

    ref_mols_df = pd.DataFrame(
        [
            {
                "metric_ik14": phenol.ik14,
                "canonical_smiles": phenol.canonical_smiles,
                "molecular_formula": phenol.molecular_formula,
                "exact_neutral_mass": phenol.exact_neutral_mass,
                "log_bio_prior": -1.5,
            },
            {
                "metric_ik14": aspirin.ik14,
                "canonical_smiles": aspirin.canonical_smiles,
                "molecular_formula": aspirin.molecular_formula,
                "exact_neutral_mass": aspirin.exact_neutral_mass,
                "log_bio_prior": -2.0,
            },
            {
                "metric_ik14": benzoate.ik14,
                "canonical_smiles": benzoate.canonical_smiles,
                "molecular_formula": benzoate.molecular_formula,
                "exact_neutral_mass": benzoate.exact_neutral_mass,
                "log_bio_prior": -2.2,
            },
        ]
    )
    pmz_ph = neutral_mass_to_precursor_mz(phenol.exact_neutral_mass, "[M+H]+")
    ref_spec_df = pd.DataFrame(
        [
            {
                "molecule_id": "REF_PHENOL",
                "metric_ik14": phenol.ik14,
                "canonical_smiles": phenol.canonical_smiles,
                "ms2_mzs": [pmz_ph - 18.0106, pmz_ph - 2.0, pmz_ph],
                "ms2_normalized_intensities": [0.6, 0.3, 1.0],
                "precursor_mz": float(pmz_ph),
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Bruker timsTOF",
                "in_engine_a_ref": True,
            }
        ]
    )
    SpectralLibraryStore.build_from_curated(
        spectra_df=ref_spec_df,
        molecules_df=ref_mols_df,
        out_dir=idx_dir / "spectral_lib",
        build_faiss=False,
    )
    BioCoreIndex.build(
        records_df=ref_mols_df,
        out_dir=idx_dir / "bio_core",
        z_graphs=np.ones((3, 64), dtype=np.float32) * 0.1,
        min_mass_da=50.0,
        max_mass_da=1000.0,
        build_faiss=True,
        use_external_std=False,
    )

    # Fit and save tiny Stage3MetaReranker.
    rng = np.random.default_rng(19)
    bags: list[RerankerBagSample] = []
    for k in range(8):
        feats = rng.normal(0.0, 0.2, size=(4, STAGE3_NUM_FEATURES)).astype(np.float32)
        labels = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        feats[0, 0] = 1.0
        feats[0, 4] = 0.9
        feats[0, 13] = 0.8
        bags.append(
            RerankerBagSample(
                molecule_id=f"CV_{k}",
                metric_ik14=f"CV_IK_{k}",
                split="val_class1a_dev",
                candidate_ik14s=[f"CV_IK_{k}", f"D1_{k}", f"D2_{k}", f"D3_{k}"],
                candidate_smiles=["Oc1ccccc1", "CCO", "CC(=O)O", "c1ccncc1"],
                features=feats,
                labels=labels,
                cluster_id=f"C_{k}",
            )
        )
    reranker = Stage3MetaReranker(
        cfg=MetaRerankerConfig(
            n_folds=2, lgb_n_estimators=10, catboost_iterations=10, mlp_epochs=3, mlp_batch_bags=4
        )
    )
    reranker.fit(bags)
    rr_dir = tmp_path / "reranker"
    reranker.save(rr_dir)
    alloc_path = tmp_path / "allocator_config.json"
    alloc_path.write_text(
        json.dumps(SlotAllocatorConfig().model_dump(mode="json")), encoding="utf-8"
    )

    return {
        "wm_cfg": wm_cfg,
        "fh_cfg": fh_cfg,
        "wm_ckpt": wm_ckpt,
        "fh_ckpt": fh_ckpt,
        "test_parquet": test_parquet,
        "idx_dir": idx_dir,
        "rr_dir": rr_dir,
        "alloc_path": alloc_path,
        "phenol_ik14": phenol.ik14,
    }


def test_full_e2e_dual_worker_submission_pipeline(tmp_path: Path) -> None:
    env_assets = _build_synthetic_e2e_workspace(tmp_path)
    out_sub = tmp_path / "submission.parquet"
    work_dir = tmp_path / "infer_work"

    task_cfg = KaggleInferenceTaskConfig(
        paths=PathsConfig(data_dir=tmp_path, out_dir=tmp_path, cache_dir=tmp_path / "cache"),
        inference=KaggleInferenceConfig(
            num_gpu_workers=2,
            omp_num_threads=2,
            stage2b_verify_top_m=8,
            watchdog_max_seconds=600.0,
            use_fp16_gpu=False,
        ),
    )

    report = run_infer_kaggle(
        test_parquet=env_assets["test_parquet"],  # type: ignore[arg-type]
        out_submission=out_sub,
        work_dir=work_dir,
        task_cfg=task_cfg,
        world_model_ckpt=env_assets["wm_ckpt"],  # type: ignore[arg-type]
        world_model_cfg=env_assets["wm_cfg"],  # type: ignore[arg-type]
        formula_head_ckpt=env_assets["fh_ckpt"],  # type: ignore[arg-type]
        formula_head_cfg=env_assets["fh_cfg"],  # type: ignore[arg-type]
        reranker_dir=env_assets["rr_dir"],  # type: ignore[arg-type]
        allocator_config_path=env_assets["alloc_path"],  # type: ignore[arg-type]
        index_dir=env_assets["idx_dir"],  # type: ignore[arg-type]
        device_str="cpu",
    )

    assert report["worker_failures"] == []
    assert out_sub.is_file()
    assert (out_sub.with_name("inference_report.json")).is_file()
    assert (work_dir / "phase1_shard_0.pkl").is_file()
    assert (work_dir / "phase1_shard_1.pkl").is_file()
    assert (work_dir / "phase2_shard_0.parquet").is_file()
    assert (work_dir / "phase2_shard_1.parquet").is_file()

    sub_df = pd.read_parquet(out_sub)
    expected_ids = ["MOL_PHENOL", "MOL_ASPIRIN", "MOL_PYRIDINE", "MOL_ANISALDEHYDE"]
    parsed = validate_submission_df(sub_df, expected_molecule_ids=expected_ids, max_rank=25)
    for mid in expected_ids:
        assert len(parsed[mid]) == 25

    # Phenol matches Engine A timsTOF reference cleanly at slot #1.
    ph_top1_ik = canonicalize_mol_2d(parsed["MOL_PHENOL"][0])
    assert ph_top1_ik is not None and ph_top1_ik.ik14 == env_assets["phenol_ik14"]


def test_infer_shard_watchdog_graceful_fallback(tmp_path: Path) -> None:
    env_assets = _build_synthetic_e2e_workspace(tmp_path)
    work_dir = tmp_path / "wd_work"
    task_cfg = KaggleInferenceTaskConfig(
        paths=PathsConfig(data_dir=tmp_path, out_dir=work_dir, cache_dir=work_dir / "cache"),
        inference=KaggleInferenceConfig(
            num_gpu_workers=1,
            watchdog_max_seconds=-1.0,
            use_fp16_gpu=False,
        ),
    )
    manifest = run_infer_phase1(
        test_parquet=env_assets["test_parquet"],  # type: ignore[arg-type]
        work_dir=work_dir,
        task_cfg=task_cfg,
        world_model_ckpt=env_assets["wm_ckpt"],  # type: ignore[arg-type]
        world_model_cfg=env_assets["wm_cfg"],  # type: ignore[arg-type]
        formula_head_ckpt=env_assets["fh_ckpt"],  # type: ignore[arg-type]
        formula_head_cfg=env_assets["fh_cfg"],  # type: ignore[arg-type]
        index_dir=env_assets["idx_dir"],  # type: ignore[arg-type]
        device_str="cpu",
    )
    shard_pq = work_dir / "phase2_shard_0.parquet"
    shard_rep = run_infer_shard(
        shard_path=manifest["shard_paths"][0],
        out_parquet=shard_pq,
        task_cfg=task_cfg,
        world_model_ckpt=env_assets["wm_ckpt"],  # type: ignore[arg-type]
        world_model_cfg=env_assets["wm_cfg"],  # type: ignore[arg-type]
        reranker_dir=env_assets["rr_dir"],  # type: ignore[arg-type]
        device_str="cpu",
    )
    assert shard_rep["watchdog_tripped"] is True

    sub_out = tmp_path / "watchdog_sub.parquet"
    run_infer_merge(
        manifest_path=work_dir / "phase1_manifest.json",
        shard_parquets=[shard_pq],
        out_submission=sub_out,
    )
    sub_df = pd.read_parquet(sub_out)
    parsed = validate_submission_df(
        sub_df,
        expected_molecule_ids=["MOL_PHENOL", "MOL_ASPIRIN", "MOL_PYRIDINE", "MOL_ANISALDEHYDE"],
        max_rank=25,
    )
    assert all(len(v) == 25 for v in parsed.values())

    csv_out = tmp_path / "submission.csv"
    run_infer_merge(
        manifest_path=work_dir / "phase1_manifest.json",
        shard_parquets=[shard_pq],
        out_submission=csv_out,
    )
    assert csv_out.is_file()
    csv_df = pd.read_csv(csv_out)
    parsed_csv = validate_submission_df(
        csv_df,
        expected_molecule_ids=["MOL_PHENOL", "MOL_ASPIRIN", "MOL_PYRIDINE", "MOL_ANISALDEHYDE"],
        max_rank=25,
    )
    assert all(len(v) == 25 for v in parsed_csv.values())


def test_cli_exposes_pr09_subcommands(tmp_path: Path) -> None:
    parser = build_parser()
    for subcmd in (
        "train-reranker",
        "evaluate-3tier",
        "infer-phase1",
        "infer-shard",
        "infer-merge",
        "infer-kaggle",
    ):
        assert any(
            subcmd in str(act.choices.keys())
            for act in parser._actions
            if hasattr(act, "choices") and isinstance(act.choices, dict)
        )

    proc = subprocess.run(
        [sys.executable, "-m", "specworld.pipelines.cli", "--help"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    assert "infer-kaggle" in proc.stdout
    assert "train-reranker" in proc.stdout
    assert "evaluate-3tier" in proc.stdout
    _ = tmp_path
