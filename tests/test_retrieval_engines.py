"""Tests for Engine A spectral library, Engine B Bio-Core+/PubChem shards, and Stage 2A."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from specworld.chemistry.adducts import get_adduct_id, precursor_mz_to_neutral_mass
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.fingerprints import compute_fingerprint_4096_from_mol, select_top_mi_bits
from specworld.config import PathsConfig
from specworld.pipelines.build_indexes import IndexBuildTaskConfig, run_build_indexes
from specworld.pipelines.cli import main as cli_main
from specworld.retrieval import (
    BioCoreIndex,
    EngineBStructureIndex,
    PubChemShardStore,
    QuerySpectrum,
    SpectralLibraryStore,
    dequantize_z_graph_dot,
    formula_to_shard_id,
    load_purged_formula_table,
    quantize_z_graph_int8,
    retrieve_engine_b_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CFG_PATH = REPO_ROOT / "configs" / "base.yaml"
IDX_CFG_PATH = REPO_ROOT / "configs" / "retrieval" / "index_build.yaml"

CHRYSIN_SMILES = "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12"
DAIDZEIN_SMILES = "O=c1c(-c2ccc(O)cc2)coc2cc(O)ccc12"
APIGENIN_SMILES = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
BAICALEIN_SMILES = "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"
QUERCETIN_SMILES = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
RESVERATROL_SMILES = "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1"
CAFFEINE_SMILES = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
COUMARIN_SMILES = "O=c1ccc2ccccc2o1"
PALMITIC_SMILES = "CCCCCCCCCCCCCCCC(=O)O"
TESTOSTERONE_SMILES = "C[C@]12CC[C@H]3[C@@H](CC[C@@H]4CC(=O)CC[C@]34C)[C@@H]1CC[C@@H]2O"

PROTON_MASS = 1.007276467
WATER_MASS = 18.010564684
HYDROGEN_LOSS_NEG = 1.007276467


def _unit_vec(seed: int, dim: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=(dim,)).astype(np.float32)
    vec /= max(float(np.linalg.norm(vec)), 1.0e-12)
    return vec


def test_retrieval_has_zero_torch_imports() -> None:
    """Ensure Engine A/B retrieval package never imports Torch, Lightning, or CUDA stacks."""
    forbidden_roots = {"torch", "pytorch_lightning", "lightning", "cuda", "triton"}
    retrieval_dir = REPO_ROOT / "src" / "specworld" / "retrieval"
    py_files = sorted(retrieval_dir.glob("*.py"))
    assert py_files, "Expected retrieval source modules under src/specworld/retrieval"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, (
                        f"Forbidden import {alias.name} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, (
                    f"Forbidden import {node.module} in {py_file}"
                )
                assert not node.module.startswith("specworld.models"), (
                    f"Retrieval must stay decoupled from specworld.models: {py_file}"
                )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, specworld.retrieval; assert 'torch' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_blake2b_cross_process_shard_hashing() -> None:
    """Verify deterministic blake2b shard routing regardless of PYTHONHASHSEED."""
    code = (
        "from specworld.retrieval import formula_to_shard_id;"
        "print(formula_to_shard_id('C15H10O4'), formula_to_shard_id('O4C15H10'),"
        "formula_to_shard_id('C16H32O2', num_shards=16))"
    )
    out_a = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONHASHSEED": "17"},
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    out_b = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONHASHSEED": "999999"},
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    assert out_a == out_b
    parts = [int(x) for x in out_a.split()]
    assert len(parts) == 3
    assert parts[0] == parts[1]
    assert 0 <= parts[0] < 256
    assert 0 <= parts[2] < 16

    with pytest.raises(ValueError):
        formula_to_shard_id("C15H10O4", num_shards=0)


def test_engine_a_neutral_mass_cross_adduct_and_analogs(tmp_path: Path) -> None:
    """Verify neutral-mass search, cross-adduct ModCos, leakage guard, and FAISS analogs."""
    chrysin = canonicalize_mol_2d(CHRYSIN_SMILES)
    apigenin = canonicalize_mol_2d(APIGENIN_SMILES)
    quercetin = canonicalize_mol_2d(QUERCETIN_SMILES)
    caffeine = canonicalize_mol_2d(CAFFEINE_SMILES)
    assert chrysin and apigenin and quercetin and caffeine

    chrysin_mh = chrysin.exact_neutral_mass + PROTON_MASS
    chrysin_neg = chrysin.exact_neutral_mass - HYDROGEN_LOSS_NEG
    apigenin_mh = apigenin.exact_neutral_mass + PROTON_MASS
    quercetin_mh = quercetin.exact_neutral_mass + PROTON_MASS
    caffeine_mh = caffeine.exact_neutral_mass + PROTON_MASS

    frag_mzs = np.array([153.0182, 209.0600, 227.0703, 255.0652], dtype=np.float32)
    frag_probs = np.array([0.45, 0.25, 0.15, 0.15], dtype=np.float32)

    molecules_df = pd.DataFrame(
        [
            {"metric_ik14": chrysin.ik14, "canonical_smiles": chrysin.canonical_smiles},
            {"metric_ik14": apigenin.ik14, "canonical_smiles": apigenin.canonical_smiles},
            {"metric_ik14": quercetin.ik14, "canonical_smiles": quercetin.canonical_smiles},
            {"metric_ik14": caffeine.ik14, "canonical_smiles": caffeine.canonical_smiles},
        ]
    )

    spectra_df = pd.DataFrame(
        [
            {
                "metric_ik14": chrysin.ik14,
                "canonical_smiles": chrysin.canonical_smiles,
                "precursor_mz": chrysin_mh,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Bruker timsTOF",
                "clean_target_mzs": frag_mzs,
                "clean_target_probs": frag_probs,
                "in_engine_a_ref": True,
            },
            {
                "metric_ik14": chrysin.ik14,
                "canonical_smiles": chrysin.canonical_smiles,
                "precursor_mz": chrysin_neg,
                "adduct": "[M-H]-",
                "ionization_mode": "negative",
                "instrument_type": "Orbitrap",
                "clean_target_mzs": np.array([151.0031, 207.0446, 253.0506], dtype=np.float32),
                "clean_target_probs": np.array([0.50, 0.25, 0.25], dtype=np.float32),
                "in_engine_a_ref": True,
            },
            {
                "metric_ik14": apigenin.ik14,
                "canonical_smiles": apigenin.canonical_smiles,
                "precursor_mz": apigenin_mh,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Orbitrap",
                "clean_target_mzs": np.array([153.0182, 241.0500, 271.0601], dtype=np.float32),
                "clean_target_probs": np.array([0.40, 0.30, 0.30], dtype=np.float32),
                "in_engine_a_ref": True,
            },
            {
                "metric_ik14": quercetin.ik14,
                "canonical_smiles": quercetin.canonical_smiles,
                "precursor_mz": quercetin_mh,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Bruker timsTOF",
                "clean_target_mzs": np.array([153.0182, 303.0500], dtype=np.float32),
                "clean_target_probs": np.array([0.50, 0.50], dtype=np.float32),
                "in_engine_a_ref": False,
            },
            {
                "metric_ik14": caffeine.ik14,
                "canonical_smiles": caffeine.canonical_smiles,
                "precursor_mz": caffeine_mh,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "QTOF",
                "clean_target_mzs": np.array([138.0662, 195.0877], dtype=np.float32),
                "clean_target_probs": np.array([0.60, 0.40], dtype=np.float32),
                "in_engine_a_ref": True,
            },
        ]
    )

    z_chrysin = _unit_vec(101)
    z_apigenin = _unit_vec(102)
    z_quercetin = _unit_vec(103)
    z_caffeine = _unit_vec(104)
    latents = np.stack([z_chrysin, z_chrysin, z_apigenin, z_quercetin, z_caffeine]).astype(
        np.float16
    )

    store_dir = tmp_path / "spectral_lib"
    SpectralLibraryStore.build_from_curated(
        spectra_df=spectra_df,
        molecules_df=molecules_df,
        out_dir=store_dir,
        latents_fp16=latents,
        build_faiss=True,
    )

    store = SpectralLibraryStore(store_dir)
    assert store.num_spectra == 4
    assert store.num_molecules == 3

    chrysin_mh2o = chrysin.exact_neutral_mass - WATER_MASS + PROTON_MASS
    recovered_nm = precursor_mz_to_neutral_mass(chrysin_mh2o, "[M-H2O+H]+")
    assert abs(recovered_nm - chrysin.exact_neutral_mass) < 1e-4

    shifted_mzs = frag_mzs.copy()
    shifted_mzs[-1] = np.float32(chrysin_mh2o)
    bag = [
        QuerySpectrum(
            mzs=shifted_mzs,
            probs=frag_probs,
            precursor_mz=chrysin_mh2o,
            adduct="[M-H2O+H]+",
            polarity=0,
            quality_weight=1.0,
            z_spec=z_chrysin,
        )
    ]

    hits = store.query_bag(bag, exclude_ik14s=None, top_k=10)
    assert len(hits) == 1
    top = hits[0]
    assert top.metric_ik14 == chrysin.ik14
    assert top.lib_timstof_hit is True
    assert top.lib_max_ent > 0.70
    assert top.lib_max_modcos > 0.70
    assert top.lib_latent_cos > 0.95
    assert top.lib_top1_margin > 0.50

    leaked = store.query_bag(bag, exclude_ik14s={chrysin.ik14}, top_k=10)
    assert all(h.metric_ik14 != chrysin.ik14 for h in leaked)

    analogs = store.search_analogs(z_chrysin, top_k=5)
    assert analogs and analogs[0].metric_ik14 == chrysin.ik14
    assert analogs[0].source == "engine_a"

    analogs_excl = store.search_analogs(z_chrysin, top_k=5, exclude_ik14s={chrysin.ik14})
    assert all(a.metric_ik14 != chrysin.ik14 for a in analogs_excl)


def test_engine_b_compacted_lmdb_mmap_faiss_bypass_and_class3_purge(tmp_path: Path) -> None:
    """Verify compacted LMDB, MMAP FAISS analog retrieval, mass bypass, and Class 3 purge."""
    chrysin = canonicalize_mol_2d(CHRYSIN_SMILES)
    apigenin = canonicalize_mol_2d(APIGENIN_SMILES)
    baicalein = canonicalize_mol_2d(BAICALEIN_SMILES)
    resveratrol = canonicalize_mol_2d(RESVERATROL_SMILES)
    caffeine = canonicalize_mol_2d(CAFFEINE_SMILES)
    coumarin = canonicalize_mol_2d(COUMARIN_SMILES)
    palmitic = canonicalize_mol_2d(PALMITIC_SMILES)
    assert chrysin and apigenin and baicalein and resveratrol and caffeine and coumarin and palmitic

    # Note: Apigenin and Baicalein share C15H10O5 -> count == 2 for formula purge test.
    assert apigenin.molecular_formula == "C15H10O5"
    assert baicalein.molecular_formula == "C15H10O5"

    records = [
        {"smiles": CHRYSIN_SMILES},
        {"smiles": "Oc1cc(O)c2c(=O)cc(-c3ccccc3)oc2c1"},  # non-canonical duplicate of Chrysin
        {"smiles": APIGENIN_SMILES},
        {"smiles": BAICALEIN_SMILES},
        {"smiles": RESVERATROL_SMILES},
        {"smiles": CAFFEINE_SMILES},
        {"smiles": COUMARIN_SMILES},
        {"smiles": PALMITIC_SMILES},
        {"smiles": "CCO"},  # filtered out (< 140 Da)
        {"smiles": "N[Pt](N)(Cl)Cl"},  # filtered out (disallowed element Pt)
    ]
    z_graphs = np.stack([_unit_vec(200 + i, dim=16) for i in range(len(records))], axis=0)

    bio_dir = tmp_path / "bio_core"
    manifest = BioCoreIndex.build(
        records_df=pd.DataFrame(records),
        out_dir=bio_dir,
        z_graphs=z_graphs,
        min_mass_da=140.0,
        max_mass_da=1200.0,
        compact_lmdb=True,
        build_faiss=True,
        use_external_std=True,
    )
    assert manifest["num_entries"] == 7
    assert (bio_dir / "bio_core.lmdb").exists()
    assert not (bio_dir / "bio_core.lmdb.raw").exists()
    assert (bio_dir / "analogs.faiss").is_file()
    assert (bio_dir / "bio_pubchem_formulas.parquet").is_file()

    # Class 3 formula table purge test.
    purged_df, db_pairs, log_priors = load_purged_formula_table(
        bio_dir / "bio_pubchem_formulas.parquet",
        exclude_formula_counts={"C15H10O4": 1, "C15H10O5": 1},
    )
    purged_counts = dict(zip(purged_df["formula"], purged_df["count"], strict=True))
    assert "C15H10O4" not in purged_counts
    assert "C15H10O4" not in log_priors
    assert all(f != "C15H10O4" for f, _ in db_pairs)
    assert purged_counts["C15H10O5"] == 1
    assert "C15H10O5" in log_priors

    with BioCoreIndex(bio_dir) as bio_idx:
        # Formula-free +-25ppm bypass finds Chrysin cleanly.
        bypass_hits = bio_idx.query_mass_window(
            neutral_mass=chrysin.exact_neutral_mass, ppm_tol=25.0
        )
        assert any(rec.metric_ik14 == chrysin.ik14 for rec in bypass_hits)

        # Exact formula lookup finds both Apigenin and Baicalein across neighboring bins.
        form_hits = bio_idx.query_formulas([("C15H10O5", apigenin.exact_neutral_mass)])
        assert {rec.metric_ik14 for rec in form_hits} == {apigenin.ik14, baicalein.ik14}

        # MMAP FAISS analog retrieval returns Chrysin top-1 and respects exclude_ik14s.
        analogs = bio_idx.search_analogs(z_graphs[0], top_k=5)
        assert analogs and analogs[0].metric_ik14 == chrysin.ik14
        assert analogs[0].source == "engine_b"
        excl_analogs = bio_idx.search_analogs(
            z_graphs[0], top_k=5, exclude_ik14s={chrysin.ik14}
        )
        assert all(a.metric_ik14 != chrysin.ik14 for a in excl_analogs)


def test_stage2a_vectorized_llr_int8_zgraph_and_pubchem_tail_shards(tmp_path: Path) -> None:
    """Verify int8 z_graph dot fidelity, IK14 dedup, Stage 2A ranking, and single-pass shards."""
    z_f32 = np.stack([_unit_vec(300 + i, dim=32) for i in range(6)], axis=0)
    q_int8, scales = quantize_z_graph_int8(z_f32)
    approx = dequantize_z_graph_dot(z_f32[0], q_int8, scales)
    exact = z_f32 @ z_f32[0]
    assert float(np.max(np.abs(approx - exact))) < 0.03

    chrysin = canonicalize_mol_2d(CHRYSIN_SMILES)
    daidzein = canonicalize_mol_2d(DAIDZEIN_SMILES)
    resveratrol = canonicalize_mol_2d(RESVERATROL_SMILES)
    palmitic = canonicalize_mol_2d(PALMITIC_SMILES)
    caffeine = canonicalize_mol_2d(CAFFEINE_SMILES)
    testosterone = canonicalize_mol_2d(TESTOSTERONE_SMILES)
    assert chrysin and daidzein and resveratrol and palmitic and caffeine and testosterone

    bio_records = pd.DataFrame(
        [
            {"smiles": CHRYSIN_SMILES},
            {"smiles": RESVERATROL_SMILES},
            {"smiles": CAFFEINE_SMILES},
            {"smiles": TESTOSTERONE_SMILES},
        ]
    )
    bio_z = z_f32[:4]
    bio_dir = tmp_path / "bio_core"
    BioCoreIndex.build(
        records_df=bio_records,
        out_dir=bio_dir,
        z_graphs=bio_z,
        build_faiss=True,
    )

    bio_fps = np.stack(
        [
            compute_fingerprint_4096_from_mol(m.mol)
            for m in (chrysin, resveratrol, caffeine, testosterone)
        ],
        axis=0,
    )
    top_mi_bits = select_top_mi_bits(bio_fps, k=1024)

    tail_records = pd.DataFrame(
        [
            {"smiles": DAIDZEIN_SMILES},  # isomer C15H10O4, PubChem-only
            {"smiles": CHRYSIN_SMILES},  # duplicate IK14 (must dedup to biocore_bypass)
            {"smiles": PALMITIC_SMILES},  # C16H32O2
        ]
    )
    tail_dir = tmp_path / "pubchem_tail"
    PubChemShardStore.build(
        records_df=tail_records,
        out_dir=tail_dir,
        top_mi_bit_indices=top_mi_bits,
        num_shards=8,
    )

    with EngineBStructureIndex.open(bio_dir, tail_dir) as idx:
        assert idx.pubchem_tail is not None
        # Repeated C15H10O4 across multiple query keys reads its shard at most once.
        batched = idx.pubchem_tail.query_formulas_batched(
            {"q1": ["C15H10O4", "C16H32O2"], "q2": ["C15H10O4"]}
        )
        assert {r.metric_ik14 for r in batched["q1"]} >= {daidzein.ik14, palmitic.ik14}
        touched_shards = {
            formula_to_shard_id("C15H10O4", num_shards=8),
            formula_to_shard_id("C16H32O2", num_shards=8),
        }
        assert idx.pubchem_tail.last_query_shards_read == len(touched_shards)

        # Logits aligned with Chrysin true 4096-bit fingerprint.
        chrysin_fp = bio_fps[0].astype(np.float32)
        fp_logits = np.where(chrysin_fp > 0.5, 4.0, -4.0).astype(np.float32)

        cands = retrieve_engine_b_candidates(
            structure_index=idx,
            neutral_mass=chrysin.exact_neutral_mass,
            top_k_formulas=["C15H10O4", "C16H32O2"],
            z_mol=bio_z[0],
            fp_logits=fp_logits,
            bypass_ppm_tol=25.0,
            top_k_stage2b=20,
        )

    assert len(cands) >= 2
    iks = [c.metric_ik14 for c in cands]
    assert len(iks) == len(set(iks)), "Duplicate metric_ik14 must be deduplicated"
    assert cands[0].metric_ik14 == chrysin.ik14
    assert cands[0].route_source == "biocore_bypass"
    sources_by_ik = {c.metric_ik14: c.route_source for c in cands}
    assert sources_by_ik[daidzein.ik14] == "pubchem_tail"


def test_build_indexes_pipeline_and_cli_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_build_indexes orchestrator and build-indexes CLI entrypoint end-to-end."""
    mols = [
        canonicalize_mol_2d(CHRYSIN_SMILES),
        canonicalize_mol_2d(APIGENIN_SMILES),
        canonicalize_mol_2d(CAFFEINE_SMILES),
        canonicalize_mol_2d(TESTOSTERONE_SMILES),
    ]
    assert all(m is not None for m in mols)
    valid_mols = [m for m in mols if m is not None]

    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir(parents=True, exist_ok=True)
    molecules_df = pd.DataFrame(
        [
            {"metric_ik14": m.ik14, "canonical_smiles": m.canonical_smiles}
            for m in valid_mols
        ]
    )
    spectra_rows = []
    for i, m in enumerate(valid_mols):
        spectra_rows.append(
            {
                "metric_ik14": m.ik14,
                "canonical_smiles": m.canonical_smiles,
                "precursor_mz": m.exact_neutral_mass + PROTON_MASS,
                "adduct": "[M+H]+",
                "adduct_id": get_adduct_id("[M+H]+"),
                "ionization_mode": "positive",
                "instrument_type": "Bruker timsTOF" if i == 0 else "Orbitrap",
                "clean_target_mzs": np.array(
                    [120.0 + i * 10.0, m.exact_neutral_mass + PROTON_MASS], dtype=np.float32
                ),
                "clean_target_probs": np.array([0.7, 0.3], dtype=np.float32),
                "in_engine_a_ref": i < 3,
            }
        )

    molecules_df.to_parquet(prep_dir / "molecules.parquet", index=False)
    pd.DataFrame(spectra_rows).to_parquet(prep_dir / "curated_spectra.parquet", index=False)

    pubchem_pq = tmp_path / "pubchem_input.parquet"
    pd.DataFrame([{"smiles": DAIDZEIN_SMILES}, {"smiles": PALMITIC_SMILES}]).to_parquet(
        pubchem_pq, index=False
    )

    out_direct = tmp_path / "indexes_direct"
    cfg_direct = IndexBuildTaskConfig(
        paths=PathsConfig(
            data_dir=prep_dir,
            out_dir=out_direct,
            cache_dir=out_direct / "cache",
        )
    )
    summary_direct = run_build_indexes(
        prepared_dir=prep_dir,
        out_dir=out_direct,
        task_cfg=cfg_direct,
        pubchem_input=pubchem_pq,
    )
    assert summary_direct["spectral_lib"]["num_spectra"] == 3
    assert summary_direct["bio_core"]["num_entries"] == 4
    assert summary_direct["pubchem_tail"] is not None

    out_cli = tmp_path / "indexes_cli"
    monkeypatch.setenv("SPECWORLD_DATA_DIR", str(prep_dir))
    monkeypatch.setenv("SPECWORLD_OUT_DIR", str(out_cli))
    exit_code = cli_main(
        [
            "build-indexes",
            "--base-config",
            str(BASE_CFG_PATH),
            "--config",
            str(IDX_CFG_PATH),
            "--prepared-dir",
            str(prep_dir),
            "--out",
            str(out_cli),
            "--pubchem-input",
            str(pubchem_pq),
            "--override",
            "pubchem_tail.enabled=true",
            "pubchem_tail.num_shards=8",
            "pubchem_tail.top_mi_bits=256",
        ]
    )
    assert exit_code == 0
    cli_summary = json.loads((out_cli / "index_build_summary.json").read_text(encoding="utf-8"))
    assert cli_summary["spectral_lib"]["num_spectra"] == 3
    assert cli_summary["pubchem_tail"]["num_shards"] == 8

    store = SpectralLibraryStore(out_cli / "spectral_lib")
    assert store.num_spectra == 3
    with EngineBStructureIndex.open(out_cli / "bio_core", out_cli / "pubchem_tail") as idx:
        assert idx.pubchem_tail is not None
        assert len(idx.pubchem_tail.top1024_bit_indices) == 256
