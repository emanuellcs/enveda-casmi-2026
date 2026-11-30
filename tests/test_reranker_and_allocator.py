"""Unit and integration tests for Stage 2B verification, Stage 3 reranker, and allocator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from specworld.chemistry.adducts import get_adduct_id, neutral_mass_to_precursor_mz
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.formula import parse_formula
from specworld.chemistry.subformula_basis import DELTA_H_VALUES
from specworld.data.preprocess import preprocess_spectrum
from specworld.data.schema import CurationConfig, encode_base_peak_feats, parse_collision_energy
from specworld.data.splits import SplitLeakageError
from specworld.models.layers import WorldModelConfig
from specworld.models.world_model import UnifiedWorldModel
from specworld.pipelines.evaluate_3tier import run_evaluate_3tier
from specworld.pipelines.train_reranker import (
    load_reranker_bags,
    run_train_reranker,
    save_reranker_bags,
)
from specworld.ranking.features import (
    SENTINEL_ENGINE_A,
    SENTINEL_NON_C,
    SENTINEL_NON_DB,
    STAGE3_FEATURE_NAMES,
    STAGE3_NUM_FEATURES,
    UnifiedCandidate,
    _extract_physical_sim_spectrum,
    build_stage3_feature_matrix,
    merge_candidate_routes,
    verify_candidates_stage2b,
)
from specworld.ranking.reranker import (
    ListNetNoneMLP,
    MetaRerankerConfig,
    MetaRerankerTaskConfig,
    RerankerBagSample,
    SlotAllocatorConfig,
    Stage3MetaReranker,
)
from specworld.ranking.slot_allocator import (
    PRIOR_MIXES_5,
    allocate_top25_slots,
    apply_fallback_ladder,
    optimize_tail_hedging_minimax,
)
from specworld.retrieval.analog_generator import EngineCCandidate
from specworld.retrieval.spectral_library import EngineACandidate
from specworld.retrieval.stage2a_prefilter import EngineBCandidate


def _mini_wm_config() -> WorldModelConfig:
    return WorldModelConfig(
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


def _make_bag_dict(smiles: str, adduct: str = "[M+H]+") -> tuple[dict[str, object], float]:
    canon = canonicalize_mol_2d(smiles)
    assert canon is not None
    prec_mz = neutral_mass_to_precursor_mz(canon.exact_neutral_mass, adduct)
    mzs = np.array([prec_mz - 42.0106, prec_mz - 18.0106, prec_mz], dtype=np.float64)
    ints = np.array([0.4, 0.7, 1.0], dtype=np.float64)
    proc = preprocess_spectrum(mzs, ints, precursor_mz=prec_mz, cfg=CurationConfig())
    ce_parsed = parse_collision_energy([20.0], "20 eV", "eV", precursor_mz=proc.precursor_mz)
    sp_dict: dict[str, object] = {
        "mzs": proc.mzs,
        "intensities": proc.intensities,
        "peak_flags": proc.peak_flags,
        "target_mzs": proc.target_mzs,
        "target_probs": proc.target_probs,
        "cond_adduct": get_adduct_id(adduct),
        "cond_pol": 0,
        "cond_inst": 0,
        "ce_values": ce_parsed.ce_values,
        "ce_mask": ce_parsed.ce_mask,
        "ce_flags": ce_parsed.ce_flags,
        "base_peak_feats": encode_base_peak_feats(1.0e5),
        "precursor_mz": float(proc.precursor_mz),
        "quality_weight": float(proc.quality_weight),
    }
    return sp_dict, float(canon.exact_neutral_mass)


def test_stage3_feature_matrix_sentinels_and_zscores() -> None:
    aspirin = canonicalize_mol_2d("CC(=O)Oc1ccccc1C(=O)O")
    phenol = canonicalize_mol_2d("Oc1ccccc1")
    acetone_enol = canonicalize_mol_2d("CC(O)=C")
    assert aspirin is not None and phenol is not None and acetone_enol is not None

    c_a = EngineACandidate(
        metric_ik14=aspirin.ik14,
        canonical_smiles="CC(=O)Oc1ccccc1C(=O)O",
        lib_max_ent=0.91,
        lib_max_modcos=0.88,
        lib_latent_cos=0.77,
        lib_timstof_hit=True,
        lib_top1_margin=0.22,
        matched_spectra_count=3,
    )
    c_b = EngineBCandidate(
        metric_ik14=phenol.ik14,
        canonical_smiles=phenol.canonical_smiles,
        formula=phenol.molecular_formula,
        exact_mass=phenol.exact_neutral_mass,
        ppm_error=1.2,
        cos_zmol_zgraph=0.65,
        fp_llr_blk=14.2,
        log_bio_prior=-2.4,
        np_likeness=0.45,
        sa_score=1.8,
        stage2a_score=1.5,
        route_source="bio_core",
    )
    c_c1 = EngineCCandidate(
        metric_ik14=acetone_enol.ik14,
        canonical_smiles="CC(O)=C",
        formula=acetone_enol.molecular_formula,
        exact_mass=acetone_enol.exact_neutral_mass,
        ppm_error=0.5,
        fp_llr_blk=8.1,
        log_bio_prior=-4.0,
        np_likeness=0.2,
        sa_score=1.5,
        edit_steps=1,
        c2_nll=0.0,
        route_source="engine_c1",
        rule_trace=("hydroxylation",),
    )

    merged = merge_candidate_routes(
        engine_a_cands=[c_a],
        engine_b_cands=[c_b],
        engine_c_cands=[c_c1],
        formula_prob_map={aspirin.molecular_formula: 0.7, phenol.molecular_formula: 0.2},
        consensus_mass=aspirin.exact_neutral_mass,
    )
    assert len(merged) == 3

    mat = build_stage3_feature_matrix(
        candidates=merged,
        verifications={},
        stage1_formula_entropy=0.42,
        bag_num_spectra=3,
    )
    assert mat.shape == (3, STAGE3_NUM_FEATURES)
    assert STAGE3_NUM_FEATURES == len(STAGE3_FEATURE_NAMES) == 28
    assert np.all(np.isfinite(mat))

    idx_by_ik = {c.metric_ik14: i for i, c in enumerate(merged)}
    ia = idx_by_ik[aspirin.ik14]
    ib = idx_by_ik[phenol.ik14]
    ic = idx_by_ik[acetone_enol.ik14]

    # Absent Engine A scores on Engine B/C rows must use SENTINEL_ENGINE_A (-1.0).
    assert mat[ia, 4] == pytest.approx(0.91)
    assert mat[ib, 4] == pytest.approx(SENTINEL_ENGINE_A)
    assert mat[ic, 6] == pytest.approx(SENTINEL_ENGINE_A)

    # Non-DB biological prior must use SENTINEL_NON_DB (-9.0).
    assert mat[ib, 12] == pytest.approx(-2.4)
    assert mat[ia, 12] == pytest.approx(SENTINEL_NON_DB)
    assert mat[ic, 12] == pytest.approx(SENTINEL_NON_DB)

    # Non-Engine-C edit steps must use SENTINEL_NON_C (-1.0).
    assert mat[ia, 23] == pytest.approx(SENTINEL_NON_C)
    assert mat[ic, 23] == pytest.approx(1.0)

    # Pool z-scores for cos_zmol_zgraph should have zero mean.
    assert float(np.mean(mat[:, 24])) == pytest.approx(0.0, abs=1e-5)
    assert mat[ia, 27] == pytest.approx(3.0)


def test_stage2b_verify_drops_p_unexp_delta_h_and_cycle() -> None:
    torch.manual_seed(7)
    wm = UnifiedWorldModel(_mini_wm_config())
    wm.eval()

    sp_dict, mass_asp = _make_bag_dict("CC(=O)Oc1ccccc1C(=O)O")
    sp_dict_ph, _ = _make_bag_dict("Oc1ccccc1")
    assert sp_dict_ph is not None

    asp = canonicalize_mol_2d("CC(=O)Oc1ccccc1C(=O)O")
    ph = canonicalize_mol_2d("Oc1ccccc1")
    assert asp is not None and ph is not None

    cands = [
        UnifiedCandidate(
            metric_ik14=asp.ik14,
            canonical_smiles=asp.canonical_smiles,
            formula=asp.molecular_formula,
            exact_mass=mass_asp,
            route_in_engine_b=True,
        ),
        UnifiedCandidate(
            metric_ik14=ph.ik14,
            canonical_smiles=ph.canonical_smiles,
            formula=ph.molecular_formula,
            exact_mass=ph.exact_neutral_mass,
            route_in_engine_c1=True,
            edit_steps=1,
        ),
    ]
    verifs = verify_candidates_stage2b(
        candidates=cands,
        bag_spectra=[sp_dict],
        world_model=wm,
        device="cpu",
        bit_priors=np.full((4096,), 0.1, dtype=np.float64),
        batch_size=2,
        enable_cycle_consistency=True,
        cycle_min_score_threshold=-2.0,
        use_amp_fp16=False,
    )
    assert set(verifs.keys()) == {asp.ik14, ph.ik14}
    for v in verifs.values():
        assert 0.0 <= v.fwd_entropy_agg <= 1.0
        assert 0.0 <= v.fwd_modcos_agg <= 1.0
        assert 0.0 <= v.fwd_unexplained_res <= 1.0
        assert 0.0 <= v.fwd_peak_recall_1pct <= 1.0
        assert -1.0 <= v.cycle_latent_cos <= 1.0
        assert v.cos_zmol_zgraph is not None
        assert v.fp_llr_blk is not None

    # Verify _extract_physical_sim_spectrum drops p_unexp, renormalizes to 1.0,
    # and strictly slices delta_H in [-4, +4].
    n_dh = int(DELTA_H_VALUES.size)
    p_cell = np.zeros((4, n_dh, 2), dtype=np.float32)
    mzs = np.zeros((4, n_dh, 2), dtype=np.float64)
    vmask = np.zeros((4, n_dh, 2), dtype=bool)
    idx_neg5 = int(np.where(DELTA_H_VALUES == -5)[0][0])
    idx_0 = int(np.where(DELTA_H_VALUES == 0)[0][0])
    idx_pos5 = int(np.where(DELTA_H_VALUES == 5)[0][0])

    # Put mass on delta_H=0 and delta_H=-5/+5: sim_probs must sum to 1.0,
    # while phys_dh_mzs must exclude delta_H=-5/+5 outside [-4, +4].
    mzs[0, idx_0, 0] = 181.05
    p_cell[0, idx_0, 0] = 0.25
    vmask[0, idx_0, 0] = True
    mzs[1, idx_0, 0] = 181.05001  # Collapses into 181.05 bin
    p_cell[1, idx_0, 0] = 0.15
    vmask[1, idx_0, 0] = True
    mzs[2, idx_neg5, 0] = 120.01
    p_cell[2, idx_neg5, 0] = 0.10
    vmask[2, idx_neg5, 0] = True
    mzs[3, idx_pos5, 0] = 150.02
    p_cell[3, idx_pos5, 0] = 0.10
    vmask[3, idx_pos5, 0] = True

    sim_mzs, sim_probs, phys_dh_mzs = _extract_physical_sim_spectrum(
        p_cell_s=p_cell, exact_mzs_s=mzs, valid_mask_s=vmask, delta_h_min=-4, delta_h_max=4
    )
    assert float(np.sum(sim_probs)) == pytest.approx(1.0, abs=1e-6)
    assert sim_mzs.size == 3  # 181.0500 merged + 120.01 + 150.02
    assert 120.01 not in phys_dh_mzs.tolist()
    assert 150.02 not in phys_dh_mzs.tolist()


def _build_synthetic_cv_bags(n_bags: int = 24) -> list[RerankerBagSample]:
    rng = np.random.default_rng(123)
    pool_smiles = [
        "CCO",
        "CC(=O)O",
        "c1ccccc1O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "COc1ccc(C=O)cc1",
        "c1ccncc1",
        "Fc1ccccc1C(=O)O",
        "O=C(O)c1ccccc1",
        "Fc1ccc(O)cc1",
        "FC(F)(F)c1ccccc1",
        "CC(C)CC(=O)O",
        "CCc1ccccc1",
        "COc1ccccc1",
        "Nc1ccccc1",
        "CC1CCC(C)CC1",
        "c1ccc2ccccc2c1",
        "O=C1CCCC1",
        "O=C1CCCCC1",
        "CC(=O)N",
        "CCCC(=O)O",
        "CC1CCCCC1",
        "Cc1ccc(O)cc1",
        "CC(=O)c1ccccc1",
        "Oc1ccc2ccccc2c1",
    ]
    canons = [canonicalize_mol_2d(s) for s in pool_smiles]
    assert all(c is not None for c in canons)

    bags: list[RerankerBagSample] = []
    adduct_choices = ("[M+H]+", "[M+NH4]+", "[M-H]-", "[M+Na]+")
    for b_i in range(n_bags):
        true_idx = b_i % len(canons)
        t_c = canons[true_idx]
        assert t_c is not None
        nov_cls = (b_i % 3) + 1
        split_name = (
            "val_class1a_dev"
            if nov_cls == 1
            else ("val_class2_3" if nov_cls == 3 else "val_class1b")
        )
        # Ensure cluster isolation tests work across multiple unique groups.
        n_cands = 12
        feats = rng.normal(0.0, 0.35, size=(n_cands, STAGE3_NUM_FEATURES)).astype(np.float32)
        labels = np.zeros((n_cands,), dtype=np.float32)
        pos_slot = (b_i * 3 + 1) % n_cands
        labels[pos_slot] = 1.0

        # Positive candidate gets genuinely stronger Stage 2A / Stage 2B signals.
        feats[:, 0] = 1.0 if nov_cls == 1 else 0.0
        feats[:, 1] = 1.0 if nov_cls == 2 else 0.0
        feats[:, 2] = 1.0 if nov_cls == 3 else 0.0
        feats[:, 3] = 0.0
        feats[pos_slot, 10] += 1.6
        feats[pos_slot, 13] += 0.45
        feats[pos_slot, 14] += 0.45
        feats[pos_slot, 15] += 0.40
        feats[pos_slot, 16] -= 0.45
        feats[pos_slot, 24] = 2.1
        feats[pos_slot, 25] = 2.0

        cik14s: list[str] = []
        csmis: list[str] = []
        for j in range(n_cands):
            c_ref = t_c if j == pos_slot else canons[(true_idx + j + 1) % len(canons)]
            assert c_ref is not None
            # Keep distinct non-true IK14s for distractors by perturbing suffix if repeated.
            ik = c_ref.ik14 if j == pos_slot else f"DISTR_{b_i:02d}_{j:02d}"
            cik14s.append(ik)
            csmis.append(c_ref.canonical_smiles)

        counts = parse_formula(t_c.molecular_formula)
        bags.append(
            RerankerBagSample(
                molecule_id=f"MOL_{b_i:03d}",
                metric_ik14=t_c.ik14,
                split=split_name,
                candidate_ik14s=cik14s,
                candidate_smiles=csmis,
                features=feats,
                labels=labels,
                cluster_id=f"CLUST_{b_i:03d}",
                true_formula=t_c.molecular_formula,
                in_biocore=(nov_cls != 3),
                is_timstof=(b_i % 2 == 0),
                has_fluorine=counts.get("F", 0) > 0,
                adducts=(adduct_choices[b_i % len(adduct_choices)],),
                novelty_class=nov_cls,
            )
        )
    return bags


def test_reranker_anti_leakage_fit_save_load_and_listnet_none(tmp_path: Path) -> None:
    bags = _build_synthetic_cv_bags(18)

    # Anti-leakage lockbox & quarantine check.
    for forbidden in ("lockbox_timstof", "lockbox_np", "quarantined_near_val"):
        bad_bag = RerankerBagSample(
            molecule_id="BAD",
            metric_ik14="BAD_IK",
            split=forbidden,
            candidate_ik14s=["A", "B"],
            candidate_smiles=["CCO", "CC(=O)O"],
            features=np.zeros((2, STAGE3_NUM_FEATURES), dtype=np.float32),
            labels=np.array([1.0, 0.0], dtype=np.float32),
        )
        rr = Stage3MetaReranker(MetaRerankerConfig(n_folds=3, lgb_n_estimators=10, mlp_epochs=2))
        with pytest.raises(SplitLeakageError):
            rr.fit([*bags, bad_bag])

    # Conflicting cluster_id on identical metric_ik14 across folds must raise SplitLeakageError.
    dup_ik_bag = RerankerBagSample(
        molecule_id="DUP_MOL",
        metric_ik14=bags[0].metric_ik14,
        split="val_class1a_dev",
        candidate_ik14s=bags[0].candidate_ik14s,
        candidate_smiles=bags[0].candidate_smiles,
        features=bags[0].features,
        labels=bags[0].labels,
        cluster_id="CONFLICTING_CLUSTER",
    )
    # With 3 unique groups and n_folds=3, GroupKFold separates bags[0] and dup_ik_bag across folds.
    rr_dup = Stage3MetaReranker(MetaRerankerConfig(n_folds=3, lgb_n_estimators=10, mlp_epochs=2))
    with pytest.raises(SplitLeakageError):
        rr_dup.fit([bags[0], bags[1], dup_ik_bag])

    cfg = MetaRerankerConfig(
        n_folds=3,
        lgb_n_estimators=20,
        catboost_iterations=25,
        mlp_epochs=6,
        mlp_batch_bags=6,
        calibration_steps=50,
    )
    reranker = Stage3MetaReranker(cfg=cfg, omp_num_threads=2)
    summary = reranker.fit(bags)
    assert summary["n_folds"] == 3
    assert summary["oof_mrr25"] > 0.6

    save_dir = reranker.save(tmp_path / "rr_ckpt")
    loaded = Stage3MetaReranker.load(save_dir, omp_num_threads=2)
    p1, r1, n1 = reranker.predict_bag(bags[0].features, molecule_id=bags[0].molecule_id)
    p2, r2, n2 = loaded.predict_bag(bags[0].features, molecule_id=bags[0].molecule_id)
    assert np.allclose(p1, p2, atol=1e-5)
    assert np.allclose(r1, r2, atol=1e-5)
    assert n1 == pytest.approx(n2, abs=1e-5)

    # ListNet-NONE sanity check: absent logit head returns valid probabilities summing <= 1.
    mlp = ListNetNoneMLP(in_dim=STAGE3_NUM_FEATURES, hidden_dims=(32,), dropout=0.0)
    probs, p_none = mlp.predict_bag_probs(torch.from_numpy(bags[0].features))
    assert probs.shape == (bags[0].features.shape[0],)
    assert float(np.sum(probs) + p_none) == pytest.approx(1.0, abs=1e-5)


def test_slot_allocator_dedup_tail_hedge_ladder_and_minimax() -> None:
    # 1. RDKit tautomer ik14 deduplication + 25-slot padding ladder.
    cands_taut = [
        UnifiedCandidate(
            metric_ik14="TAUT_A",
            canonical_smiles="CC(=O)C",
            formula="C3H6O",
            exact_mass=58.0419,
            route_in_engine_b=True,
        ),
        UnifiedCandidate(
            metric_ik14="TAUT_B",
            canonical_smiles="CC(O)=C",
            formula="C3H6O",
            exact_mass=58.0419,
            route_in_engine_c1=True,
        ),
    ]
    slots = allocate_top25_slots(
        cands_taut,
        reranker_probs=np.array([0.8, 0.6]),
        cfg=SlotAllocatorConfig(max_slots=25),
    )
    assert len(slots) == 25
    assert len({s.metric_ik14 for s in slots}) == 25
    # Fallback ladder keeps 25 unique slots even when given zero inputs.
    assert len(apply_fallback_ladder([], max_slots=25)) == 25

    # 2. Mild tail-hedging check:
    #    - 25 Engine B candidates fill slots 1..25 by posterior
    #    - 1 strong Class 3 candidate sits at #26 in reserve_pool with prob=0.12
    #    -> slot allocator must surface the Class 3 tail candidate into top-25
    #       while preserving top-23 slots untouched.
    pool: list[UnifiedCandidate] = []
    probs_list: list[float] = []
    for i in range(25):
        smi = [
            "CCO",
            "CC(=O)O",
            "c1ccccc1",
            "CC(=O)N",
            "CCCC(=O)O",
            "c1ccncc1",
            "CC1CCCCC1",
            "Cc1ccc(O)cc1",
            "CC(=O)c1ccccc1",
            "O=C(O)c1ccccc1",
            "CCc1ccccc1",
            "COc1ccccc1",
            "Nc1ccccc1",
            "CC1CCC(C)CC1",
            "c1ccc2ccccc2c1",
            "O=C1CCCC1",
            "O=C1CCCCC1",
            "CC(C)CC(=O)O",
            "CC1=CC(=O)CCC1",
            "Oc1ccc2ccccc2c1",
            "COc1ccc(C=O)cc1",
            "O=C(O)CCc1ccccc1",
            "CC(=O)Oc1ccccc1C(=O)O",
            "COc1ccc(O)c(OC)c1",
            "O=c1oc2ccccc2cc1O",
        ][i]
        cn = canonicalize_mol_2d(smi)
        assert cn is not None
        pool.append(
            UnifiedCandidate(
                metric_ik14=cn.ik14,
                canonical_smiles=cn.canonical_smiles,
                formula=cn.molecular_formula,
                exact_mass=cn.exact_neutral_mass,
                route_in_engine_b=True,
                stage1_formula_prob=1.0,
            )
        )
        probs_list.append(0.95 - 0.02 * i)

    c3_tail = canonicalize_mol_2d("Fc1ccccc1C(=O)O")
    assert c3_tail is not None
    pool.append(
        UnifiedCandidate(
            metric_ik14=c3_tail.ik14,
            canonical_smiles=c3_tail.canonical_smiles,
            formula=c3_tail.molecular_formula,
            exact_mass=c3_tail.exact_neutral_mass,
            route_in_engine_c2=True,
            stage1_formula_prob=1.0,
        )
    )
    probs_list.append(0.20)

    hedged_slots = allocate_top25_slots(
        pool,
        reranker_probs=np.array(probs_list, dtype=np.float64),
        cfg=SlotAllocatorConfig(max_slots=25, other_tail_floor_slots=2, mild_tail_floor_other=0.02),
        novelty_priors=(0.05, 0.85, 0.10),
    )
    hedged_iks = [s.metric_ik14 for s in hedged_slots]
    assert c3_tail.ik14 in hedged_iks
    assert hedged_slots[0].metric_ik14 == pool[0].metric_ik14

    # 3. Minimax tail-hedge optimization across PRIOR_MIXES_5.
    bags = _build_synthetic_cv_bags(12)
    cands_by_bag = [
        [
            UnifiedCandidate(
                metric_ik14=ik,
                canonical_smiles=smi,
                formula=b.true_formula or "",
                exact_mass=180.0,
                route_in_engine_a=bool(b.features[i, 0] > 0.5),
                route_in_engine_b=bool(b.features[i, 1] > 0.5),
                route_in_engine_c1=bool(b.features[i, 2] > 0.5),
            )
            for i, (ik, smi) in enumerate(zip(b.candidate_ik14s, b.candidate_smiles, strict=True))
        ]
        for b in bags
    ]
    probs_by_bag = [np.asarray(b.labels + 0.1, dtype=np.float64) for b in bags]
    tuned_cfg, mix_scores = optimize_tail_hedging_minimax(bags, cands_by_bag, probs_by_bag)
    assert isinstance(tuned_cfg, SlotAllocatorConfig)
    assert set(mix_scores.keys()) == set(PRIOR_MIXES_5.keys())


def test_train_and_evaluate_3tier_pipelines_and_lockbox_guard(tmp_path: Path) -> None:
    bags = _build_synthetic_cv_bags(18)
    bags_path = save_reranker_bags(bags, tmp_path / "bags.pkl")
    loaded_bags = load_reranker_bags(bags_path)
    assert len(loaded_bags) == len(bags)

    task_cfg = MetaRerankerTaskConfig(
        paths={"data_dir": tmp_path, "out_dir": tmp_path / "out", "cache_dir": tmp_path / "cache"},
        reranker=MetaRerankerConfig(
            n_folds=3,
            lgb_n_estimators=15,
            catboost_iterations=15,
            mlp_epochs=4,
            mlp_batch_bags=6,
        ),
    )
    train_rep = run_train_reranker(
        data_dir=tmp_path,
        out_dir=tmp_path / "train_out",
        task_cfg=task_cfg,
        bags_input=bags_path,
    )
    assert Path(train_rep["reranker_dir"]).is_dir()
    assert Path(train_rep["allocator_config_path"]).is_file()

    # Lockbox guard must block lockbox_timstof and lockbox_np when allow_lockbox=False.
    with pytest.raises(SplitLeakageError):
        run_evaluate_3tier(
            data_dir=tmp_path,
            reranker_dir=train_rep["reranker_dir"],
            out_dir=tmp_path / "eval_blocked",
            task_cfg=task_cfg,
            bags_input=bags_path,
            splits=["lockbox_timstof"],
            allow_lockbox=False,
        )

    eval_rep = run_evaluate_3tier(
        data_dir=tmp_path,
        reranker_dir=train_rep["reranker_dir"],
        out_dir=tmp_path / "eval_ok",
        task_cfg=task_cfg,
        bags_input=bags_path,
        allow_lockbox=False,
    )
    assert (tmp_path / "eval_ok" / "eval_3tier_report.json").is_file()
    assert (tmp_path / "eval_ok" / "eval_predictions.parquet").is_file()
    assert eval_rep["overall"]["mrr25"] > 0.5
    assert eval_rep["overall"]["metric_fn_mrr25_positive_pool"] == pytest.approx(
        eval_rep["overall"]["mrr25"], abs=1e-6
    )
    assert set(eval_rep["prior_mixes_5"].keys()) == set(PRIOR_MIXES_5.keys())
    assert eval_rep["fluorinated"]["count"] > 0
    assert len(eval_rep["per_adduct"]) >= 3
