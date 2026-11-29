"""Tests for schema audit, preprocessing, 3-tier splits, samplers, LMDB, and ETL CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from specworld.chemistry.adducts import neutral_mass_to_precursor_mz
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.data.bags import (
    MoleculeBagSpec,
    apply_bag_ppm_shift_augmentation,
    compute_inverse_sqrt_adduct_weights,
    sample_bag_indices,
)
from specworld.data.datasets import (
    AUX_TARGET_DIM,
    MoleculeCacheLMDB,
    SpectrumBagDataset,
    collate_molecule_bags,
    compute_aux_targets_32,
    compute_molecule_record,
)
from specworld.data.hard_negatives import (
    BioCoreIsomerQueue,
    MassBucketBatchSampler,
    hash_ik14_int64,
)
from specworld.data.preprocess import (
    compute_quality_weight,
    preprocess_spectrum,
)
from specworld.data.schema import (
    CE_MAX_LEN,
    ENVEDA_NP_LIB,
    TEST_REQUIRED_COLUMNS,
    TRAIN_CORE_EXTRA_COLUMNS,
    TRAIN_OPTIONAL_EXTRA_COLUMNS,
    UNKNOWN_INSTRUMENT_ID,
    audit_parquet_schema,
    encode_base_peak_feats,
    normalize_instrument_family,
    normalize_polarity,
    parse_collision_energy,
)
from specworld.data.splits import (
    LOCKBOX_NP_SPLIT,
    LOCKBOX_TIMSTOF_SPLIT,
    TRAIN_SPLIT,
    VAL_CLASS1A_SPLIT,
    VAL_CLASS1B_SPLIT,
    VAL_CLASS2_3_SPLIT,
    SplitLeakageError,
    build_three_tier_splits,
    verify_split_isolation,
)
from specworld.pipelines.cli import main as cli_main

CHRYSIN_SMILES = "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12"


def _make_base_row(
    mol_id: str,
    spec_id: str,
    smiles: str,
    lib: str,
    adduct: str = "[M+H]+",
    ce_ev: list[float] | None = None,
    base_peak_intensity: float | None = 5.0e4,
    mzs: list[float] | None = None,
    ints: list[float] | None = None,
    ppm_err: float | None = 1.5,
) -> dict[str, object]:
    cs = canonicalize_mol_2d(smiles)
    assert cs is not None
    pol = "negative" if adduct.endswith("-") else "positive"
    pmz = neutral_mass_to_precursor_mz(cs.exact_neutral_mass, adduct)
    return {
        "molecule_id": mol_id,
        "spectrum_id": spec_id,
        "ms2_mzs": [77.04, 119.05, 143.05, pmz] if mzs is None else mzs,
        "ms2_normalized_intensities": [0.4, 1.0, 0.7, 0.2] if ints is None else ints,
        "base_peak_intensity": base_peak_intensity,
        "adduct": adduct,
        "ionization_mode": pol,
        "instrument_type": "Bruker timsTOF Pro" if "enveda" in lib else "Orbitrap HCD",
        "precursor_mz": pmz,
        "collision_energy_ev": [20.0] if ce_ev is None else ce_ev,
        "collision_energy_orig": "20",
        "collision_energy_orig_units": "eV",
        "normalized_smiles": smiles,
        "ingest_lib": lib,
        "precursor_error_ppm": ppm_err,
        "inchikey": cs.ik14 + "-UHFFFAOYSA-N",
        "inchikey14": cs.ik14,
        "molecular_formula": cs.molecular_formula,
        "adduct_orig": adduct,
        "num_peaks": 4 if mzs is None else len(mzs),
    }


def test_schema_audit_and_metadata_parsers(tmp_path: Path) -> None:
    """Verify dynamic 12/20-column schema check and metadata normalizers."""
    row = _make_base_row("M1", "S1", CHRYSIN_SMILES, ENVEDA_NP_LIB, "[M-H]-")
    train_df = pd.DataFrame([row])
    assert len(train_df.columns) == 20
    train_pq = tmp_path / "train.parquet"
    train_df.to_parquet(train_pq, index=False)

    audit_train = audit_parquet_schema(train_pq, split="train")
    assert audit_train.num_columns == 20
    assert set(TRAIN_CORE_EXTRA_COLUMNS).issubset(set(audit_train.column_names))
    assert set(TRAIN_OPTIONAL_EXTRA_COLUMNS).issubset(set(audit_train.column_names))

    test_df = train_df[list(TEST_REQUIRED_COLUMNS)]
    test_pq = tmp_path / "test.parquet"
    test_df.to_parquet(test_pq, index=False)
    audit_test = audit_parquet_schema(test_pq, split="test")
    assert audit_test.num_columns == 12

    bad_pq = tmp_path / "bad.parquet"
    test_df.drop(columns=["precursor_mz"]).to_parquet(bad_pq, index=False)
    with pytest.raises(ValueError, match="Missing required test columns"):
        audit_parquet_schema(bad_pq, split="test")

    assert normalize_instrument_family("Bruker timsTOF Pro") == 0
    assert normalize_instrument_family("TripleTOF 6600 Q-TOF") == 1
    assert normalize_instrument_family("Orbitrap Fusion HCD") == 2
    assert normalize_instrument_family("Orbitrap Velos CID") == 3
    assert normalize_instrument_family("Q Exactive HF") == 4
    assert normalize_instrument_family("LTQ Ion Trap") == 5
    assert normalize_instrument_family("FT-ICR") == 6
    assert normalize_instrument_family(None) == UNKNOWN_INSTRUMENT_ID

    assert normalize_polarity("positive") == 0
    assert normalize_polarity("negative") == 1
    assert normalize_polarity(None, adduct="[M+CH2O2-H]-") == 1

    # Single, merged, NCE fallback, and missing collision energy cases.
    single = parse_collision_energy([20.0], "20", "eV", 300.0)
    assert single.ce_values.shape == (CE_MAX_LEN,)
    assert int(single.ce_mask.sum()) == 1
    assert tuple(single.ce_flags.tolist()) == (0.0, 0.0, 0.0)

    merged = parse_collision_energy([10, 20, 40, 60], "[10 20 40 60]", "eV", 300.0)
    assert int(merged.ce_mask.sum()) == 4
    assert merged.ce_flags[0] == 1.0

    nce_fb = parse_collision_energy(None, "35HCD", "NCE", 250.0)
    assert bool(nce_fb.ce_mask[0])
    assert nce_fb.ce_values[0] == pytest.approx(35.0 * 250.0 / 500.0)
    assert nce_fb.ce_flags[2] == 1.0

    missing_ce = parse_collision_energy(None, "unknown", "unknown", 250.0)
    assert not bool(np.any(missing_ce.ce_mask))
    assert missing_ce.ce_flags[1] == 1.0

    bp_ok = encode_base_peak_feats(1.0e5)
    assert bp_ok[0] == pytest.approx(5.0 / 7.0)
    assert bp_ok[1] == 1.0
    bp_null = encode_base_peak_feats(None)
    assert np.array_equal(bp_null, np.array([0.0, 0.0], dtype=np.float32))


def test_preprocessing_precursor_first_doublet_noise_isotope_and_windows() -> None:
    """Verify 6-step preprocessing order, doublet/isotope rules, and precursor targets."""
    # Precursor at 300.0; CO/N2 11.2 mDa doublet at 100.0000 & 100.0112; centroid merge at 150;
    # +1 isotope at 151.0034 (<0.8*I); +1.0078 Da radical doublet at 151.0078 (not flagged!);
    # low-CE 99%-precursor relative to weak fragments; above-precursor peak clipped at 302.5.
    raw_mzs = np.array(
        [
            90.0,
            100.0000,
            100.0112,
            150.0000,
            150.0004,
            151.0034,
            151.0078,
            300.0001,
            301.0035,
            302.5,
        ]
    )
    raw_ints = np.array([0.0001, 0.008, 0.007, 0.006, 0.004, 0.003, 0.005, 1.0, 0.15, 0.5])
    proc = preprocess_spectrum(raw_mzs, raw_ints, precursor_mz=300.0, precursor_error_ppm=2.0)

    assert proc.has_prec_peak
    assert float(proc.mzs[0]) == pytest.approx(300.0)
    # Precursor token intensity dominates relative to fragment base peak (~1 / (1 + 0.01)).
    assert float(proc.intensities[0]) > 0.98
    # Out-of-range peak 302.5 > 302.0 clipped; 11.2 mDa doublet survives; weak 90.0 peak survives.
    assert np.all(proc.mzs <= 302.0)
    frag_mzs = proc.mzs[1:]
    assert np.any(np.isclose(frag_mzs, 90.0, atol=1e-4))
    assert np.any(np.isclose(frag_mzs, 100.0000, atol=1e-4))
    assert np.any(np.isclose(frag_mzs, 100.0112, atol=1e-4))

    # Fragment at ~151.0034 is flagged +1; radical doublet at 151.0078 is NOT flagged +1.
    iso_151_34 = proc.peak_flags[1:][np.argmin(np.abs(frag_mzs - 151.0034)), 1]
    iso_151_78 = proc.peak_flags[1:][np.argmin(np.abs(frag_mzs - 151.0078)), 1]
    assert iso_151_34 == 1.0
    assert iso_151_78 == 0.0

    # Precursor M+1 isotope at 301.0035 flagged +1 relative to precursor; intact 300.0 retained.
    assert np.any(np.isclose(proc.target_mzs, 300.0, atol=1e-4))
    assert not np.any(np.isclose(proc.target_mzs, 301.0035, atol=1e-3))
    assert not np.any(np.isclose(proc.target_mzs, 151.0034, atol=1e-3))
    assert float(proc.target_probs.sum()) == pytest.approx(1.0, abs=1e-6)

    # Windowed top-6 retention preserves weak diagnostic peak at m/z 55.0 amidst 199 intense peaks.
    dense_mzs = np.concatenate([[55.0], np.linspace(310.0, 880.0, 199)])
    dense_ints = np.concatenate([[0.01], np.linspace(0.50, 1.00, 199)])
    proc_dense = preprocess_spectrum(dense_mzs, dense_ints, precursor_mz=900.0)
    assert proc_dense.mzs.shape == (128,)
    assert np.any(np.isclose(proc_dense.mzs, 55.0, atol=1e-4))
    assert np.all(proc_dense.mzs[1:-1] <= proc_dense.mzs[2:])

    w_flat, ok_flat = compute_quality_weight(3.0)
    w_decay, ok_decay = compute_quality_weight(20.0)
    w_bad, ok_bad = compute_quality_weight(60.0)
    assert ok_flat and w_flat == pytest.approx(1.0)
    assert ok_decay and w_decay == pytest.approx(math.exp(-1.0))
    assert not ok_bad and w_bad == 0.0


def test_three_tier_splits_isolation_and_leakage_gate() -> None:
    """Verify leak-free 3-tier + Lockbox splits, near-analog quarantine, and negative check."""
    # Construct diverse scaffolds across NP libraries, enveda-np-examples, and enveda-180.
    base_nps = [
        CHRYSIN_SMILES,
        "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
        "COc1cc(C=CC(=O)O)ccc1O",
        "CC(=O)Nc1ccc(O)cc1",
        "O=c1ccc2ccc(O)cc2o1",
        "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
        "CC1(C)C2CCC1(C)C(=O)C2",
        "O=C(O)c1ccccc1O",
        "CCCCCCCCCCCCCCCCCC(=O)O",
        "c1ccc2c(c1)ccc1ccccc21",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "COc1ccccc1C=O",
        "O=C(O)CCC(=O)O",
        "Nc1ccc(S(=O)(=O)N)cc1",
        "CC(N)Cc1ccccc1",
        "O=C1CCCN1",
        "Cc1ncc(CO)c(CO)c1O",
        "O=c1[nH]cnc2[nH]ncc12",
        "COc1ccc2c(c1)OCO2",
        "CCCCCCCC(=O)OCC",
        "Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O",
        "O=C(O)c1ccncc1",
        "Fc1ccc(-c2cn[nH]c2)cc1",
    ]
    rows: list[dict[str, object]] = []
    spec_counter = 0

    def _add(mid: str, smi: str, lib: str, add: str = "[M+H]+") -> None:
        nonlocal spec_counter
        spec_counter += 1
        rows.append(_make_base_row(mid, f"S{spec_counter}", smi, lib, add))

    # First 5 molecules appear in both enveda-np-examples and gnps/massbank -> Tier 1A / Lockbox.
    for idx, smi in enumerate(base_nps[:5]):
        _add(f"ENP_{idx}", smi, ENVEDA_NP_LIB, "[M-H]-")
        _add(f"ENP_{idx}_ref", smi, "gnps", "[M+H]+")
        _add(f"ENP_{idx}_mb", smi, "massbank", "[M+H]+")

    # Next 14 molecules span multi-library NPs (available for Val-1B, Val-2/3, Lockbox-NP, Train).
    for idx, smi in enumerate(base_nps[5:19], start=5):
        _add(f"NP_{idx}_r", smi, "riken", "[M+H]+")
        _add(f"NP_{idx}_g", smi, "gnps", "[M+Na]+")
        _add(f"NP_{idx}_m", smi, "mona", "[M-H]-")

    # Remaining molecules + enveda-180 screening analogs (including close analog of NP_5/NP_6).
    for idx, smi in enumerate(base_nps[19:], start=19):
        _add(f"E180_{idx}", smi, "enveda-180", "[M+H]+")
    # Plant close analog of Chrysin/Apigenin inside enveda-180 to verify scaffold quarantine.
    _add("E180_flav_analog", "COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1", "enveda-180", "[M+H]+")
    _add("E180_ster_analog", "CC(C)CCCC(C)C1CCC2C1(CCC3C2CCC4C3(CCC(C4)OC)C)C", "enveda-180")

    df = pd.DataFrame(rows)
    mol_df, spec_df, report = build_three_tier_splits(df, seed=123)

    assert report.overlap_checks_passed
    assert report.max_tanimoto_val_lockbox_vs_train < 0.70
    assert VAL_CLASS1A_SPLIT in report.counts_by_split
    assert LOCKBOX_TIMSTOF_SPLIT in report.counts_by_split
    assert VAL_CLASS2_3_SPLIT in report.counts_by_split
    assert LOCKBOX_NP_SPLIT in report.counts_by_split
    assert VAL_CLASS1B_SPLIT in report.counts_by_split
    assert TRAIN_SPLIT in report.counts_by_split

    # Lockbox and Train must keep stage3_fold == -1; all Val-* dev splits get folds 0..4.
    assert int(mol_df.loc[mol_df["split"] == LOCKBOX_NP_SPLIT, "stage3_fold"].max()) == -1
    assert int(mol_df.loc[mol_df["split"] == VAL_CLASS2_3_SPLIT, "stage3_fold"].min()) >= 0

    # Negative test: injecting a Val-Class 2/3 molecule into Engine A raises leakage error.
    bad_spec_df = spec_df.copy()
    bad_idx = bad_spec_df.index[bad_spec_df["mol_split"] == VAL_CLASS2_3_SPLIT][0]
    bad_spec_df.loc[bad_idx, "in_engine_a_ref"] = True
    with pytest.raises(SplitLeakageError):
        verify_split_isolation(mol_df, bad_spec_df)


def test_bags_hard_negatives_and_biocore_queue() -> None:
    """Verify bag dropout, coherent ppm drift, unique-ik14 buckets, and Bio-Core queue."""
    weights = compute_inverse_sqrt_adduct_weights({0: 1000, 4: 100, 5: 1})
    assert weights[0] == pytest.approx(1.0)
    assert weights[4] == pytest.approx(math.sqrt(10.0))
    assert weights[5] == pytest.approx(10.0)

    bag = MoleculeBagSpec(
        molecule_id="M1",
        metric_ik14="IK000000000001",
        spectrum_indices=tuple(range(10)),
        quality_weights=(1.0,) * 10,
        adduct_ids=(0, 0, 0, 1, 4, 5, 6, 7, 8, 9),
    )
    rng = np.random.default_rng(7)
    single_hits = sum(
        1 for _ in range(400) if len(sample_bag_indices(bag, is_training=True, rng=rng)) == 1
    )
    assert 0.17 <= (single_hits / 400.0) <= 0.33

    eval_idxs = sample_bag_indices(bag, s_max=6, is_training=False)
    assert len(eval_idxs) == 6
    assert len(set(eval_idxs)) == 6

    mzs = np.array([100.0, 200.0, 0.0], dtype=np.float32)
    mask = np.array([True, True, False])
    shifted, new_prec = apply_bag_ppm_shift_augmentation(mzs, 250.0, mask, rng=rng)
    assert float(shifted[2]) == 0.0
    assert (float(shifted[0]) / 100.0) == pytest.approx(new_prec / 250.0, rel=1e-6)

    # MassBucketBatchSampler: 32 molecules including structural isomers and duplicate ik14.
    iks = [f"IK_{i:04d}" for i in range(32)]
    iks[31] = iks[0]  # Intentional duplicate to verify deduplication inside batches.
    forms = ["C15H10O4"] * 10 + ["C10H14N2"] * 8 + [f"C{i}H{2*i}O2" for i in range(6, 20)]
    masses = [254.0579] * 10 + [162.1157] * 8 + [200.0 + 1e-4 * i for i in range(14)]
    sampler = MassBucketBatchSampler(
        iks, forms, masses, batch_size=8, bucket_min=4, bucket_max=6, drop_last=False
    )
    batches = list(sampler)
    assert len(batches) == len(sampler)
    seen_all: list[int] = []
    for batch in batches:
        batch_iks = [iks[i] for i in batch]
        assert len(batch_iks) == len(set(batch_iks))
        seen_all.extend(batch)
    assert len(seen_all) == 31

    queue = BioCoreIsomerQueue(capacity=64, embed_dim=8)
    z = torch.eye(8, dtype=torch.float32)[:3]
    queue.enqueue(z, [254.0579, 254.0585, 310.1234], ["IK_SAME", "IK_ISO1", "IK_FAR"])
    neg_z, neg_mask = queue.query_hard_negatives(
        torch.tensor([254.0580]), ["IK_SAME"], ppm_tol=15.0, max_per_mol=4
    )
    assert neg_z.shape == (1, 4, 8)
    assert int(neg_mask.sum()) == 1
    assert torch.allclose(neg_z[0, 0], z[1])
    assert hash_ik14_int64("IK_SAME") != hash_ik14_int64("IK_ISO1")


def test_lmdb_cache_dataset_collator_and_prepare_data_cli(tmp_path: Path) -> None:
    """Verify LMDB round-trip, SpectrumBagDataset, collator masks, and prepare-data CLI."""
    aux = compute_aux_targets_32(CHRYSIN_SMILES)
    assert aux.shape == (AUX_TARGET_DIM,)
    assert np.all(np.isfinite(aux))

    rec = compute_molecule_record(CHRYSIN_SMILES, k_max=256)
    lmdb_dir = tmp_path / "cache.lmdb"
    MoleculeCacheLMDB.write_records(lmdb_dir, [rec], map_size_bytes=64 * 1024 * 1024)
    with MoleculeCacheLMDB(lmdb_dir) as reader:
        assert len(reader) == 1
        assert rec.metric_ik14 in reader
        loaded = reader.get(rec.metric_ik14)
        assert loaded is not None
        assert np.array_equal(loaded.fp_packed, rec.fp_packed)
        assert np.allclose(loaded.basis.basis_slot_meta, rec.basis.basis_slot_meta)

    # Dataset + collator check covering merged CE, missing CE, null base peak, and S_u=1 & 16.
    rows: list[dict[str, object]] = []
    for s_i in range(18):
        r = _make_base_row(
            "M_BAG",
            f"SB_{s_i}",
            CHRYSIN_SMILES,
            "gnps",
            adduct="[M-H]-",
            ce_ev=None if s_i == 0 else [10.0, 20.0, 40.0],
            base_peak_intensity=None if s_i == 0 else 1.0e5,
        )
        if s_i == 0:
            r["collision_energy_orig"] = "unknown"
            r["collision_energy_orig_units"] = "unknown"
        rows.append(r)
    rows.append(_make_base_row("M_SINGLE", "SS_0", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "riken"))
    df = pd.DataFrame(rows)

    ds = SpectrumBagDataset(df, is_training=False, s_max=16, max_bag_shift_ppm=0.0)
    batch = collate_molecule_bags([ds[0], ds[1]], max_peaks=128, s_max=16, k_max=256)
    assert batch["mzs"].shape == (batch["bag_ptr"][-1].item(), 128)
    assert batch["peak_valid_mask"].dtype == torch.bool
    assert batch["bag_mask"].dtype == torch.bool
    assert int(batch["bag_mask"].sum(dim=1).max().item()) <= 16
    assert bool(torch.all(~batch["mzs"][~batch["peak_valid_mask"]].bool()))
    assert batch["node_mask"].dtype == torch.bool
    assert batch["basis_valid"].dtype == torch.bool
    assert batch["fp_bits"].shape[1] == 4096

    # End-to-end prepare-data CLI execution including Chrysin Fig 1 peaks inside enveda-np.
    fig1_mzs = [77.0402, 101.0400, 119.0495, 143.0493, 165.0696, 253.0499]
    fig1_ints = [0.26, 0.62, 1.00, 0.99, 0.19, 0.06]
    cli_rows = [
        _make_base_row(
            "CHRY_ENP",
            "CE_1",
            CHRYSIN_SMILES,
            ENVEDA_NP_LIB,
            adduct="[M-H]-",
            mzs=fig1_mzs,
            ints=fig1_ints,
        ),
        _make_base_row("CHRY_REF", "CR_1", CHRYSIN_SMILES, "gnps", adduct="[M-H]-"),
        _make_base_row("NP_1A", "N1_1", "COc1cc(C=CC(=O)O)ccc1O", "riken"),
        _make_base_row("NP_1B", "N1_2", "COc1cc(C=CC(=O)O)ccc1O", "gnps"),
        _make_base_row("NP_2A", "N2_1", "O=c1ccc2ccc(O)cc2o1", "riken"),
        _make_base_row("NP_2B", "N2_2", "O=c1ccc2ccc(O)cc2o1", "massbank"),
        _make_base_row("NP_3", "N3_1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "mona"),
        _make_base_row("E_1", "E1_1", "Cc1ncc(CO)c(CO)c1O", "enveda-180"),
        _make_base_row("E_2", "E2_1", "O=C(O)c1ccncc1", "enveda-180"),
    ]
    in_pq = tmp_path / "raw_train.parquet"
    out_dir = tmp_path / "prepared"
    pd.DataFrame(cli_rows).to_parquet(in_pq, index=False)

    rc = cli_main(["prepare-data", "--input", str(in_pq), "--out", str(out_dir)])
    assert rc == 0
    report = json.loads((out_dir / "prepare_report.json").read_text(encoding="utf-8"))
    assert report["overlap_checks_passed"] is True
    assert report["enveda_np_coverage_gate_passed"] is True
    assert report["median_enveda_np_coverage"] == pytest.approx(1.0)
    assert (out_dir / "curated_spectra.parquet").is_file()
    assert (out_dir / "molecules.parquet").is_file()
    assert (out_dir / "splits.parquet").is_file()
    assert (out_dir / "molecule_cache.lmdb").is_dir()
