"""CPU shape, parameter, physics-mask, pad-poisoning, gradient, and trainer tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import CONFIGS_DIR

from specworld.chemistry.adducts import TEST_ADDUCT_SPECS, neutral_mass_to_precursor_mz
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.fingerprints import FP_TOTAL_BITS, compute_fingerprint_4096_from_mol
from specworld.chemistry.safe_codec import (
    DELTA_TABLE,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    SAFE_VOCAB_SIZE,
    formula_to_heavy_vec,
    tokenize_safe,
)
from specworld.chemistry.spectral_metrics import spectral_entropy_similarity_vectors
from specworld.chemistry.subformula_basis import (
    NUM_DELTA_H,
    compute_ion_grid_and_mask,
)
from specworld.config import load_config
from specworld.data.datasets import (
    SpectrumBagDataset,
    collate_molecule_bags,
    compute_molecule_record,
)
from specworld.data.hard_negatives import BioCoreIsomerQueue
from specworld.data.schema import CurationConfig, Splits3TierConfig
from specworld.models import (
    FORMULA_CAND_FEAT_DIM,
    BatchedIonGrid,
    FormulaCrossAttentionHead,
    FormulaHeadConfig,
    FormulaHeadTaskConfig,
    SafeAutoregressiveDecoder,
    SafeDiffusionConfig,
    SafeDiffusionDecoder,
    SafeDiffusionSampler,
    SafeDiffusionTaskConfig,
    Stage1SpectrumInput,
    UnifiedWorldModel,
    WorldModelConfig,
    WorldModelTaskConfig,
    build_formula_cond_tensor,
    build_stage1_formula_candidates,
    compute_batched_ion_grid,
    compute_formula_listwise_loss,
    compute_forward_loss,
    detect_diagnostic_halogen_signals,
    fit_temperature,
    renormalize_physical_probs,
    select_top_k_formulas,
)
from specworld.pipelines import cli
from specworld.pipelines.prepare_data import run_prepare_data
from specworld.pipelines.train_diffusion import purge_diffusion_structures
from specworld.pipelines.train_world_model import run_train_world_model
from specworld.retrieval import AnalogEditsConfig, EngineCGenerator

CHRYSIN_SMILES = "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12"
PALMITIC_ACID_SMILES = "CCCCCCCCCCCCCCCC(=O)O"
METHOXY_RESORCINOL_SMILES = "COc1cc(O)ccc1O"


def _small_wm_config(use_pair_updates: bool = True, grad_ckpt: bool = False) -> WorldModelConfig:
    return WorldModelConfig(
        d_model=64,
        n_heads=4,
        d_pair=16,
        n_spec_layers=2,
        d_ff_spec=128,
        pair_update_layers=(0,),
        use_pair_updates=use_pair_updates,
        grad_checkpoint_pair=grad_ckpt,
        adaln_rank=16,
        num_slots_kq=2,
        d_ff_comp=128,
        n_set_layers=2,
        d_ff_set=128,
        n_graph_layers=2,
        d_ff_graph=128,
        d_edge_graph=16,
        n_fwd_layers=2,
        d_ff_fwd=128,
        adaln_rank_fwd=16,
        xspec_hidden=64,
        dropout=0.0,
    )


def _synthetic_bag_batch() -> dict[str, Any]:
    rows = [
        {
            "molecule_id": "m_chrysin",
            "spectrum_id": "s1",
            "ms2_mzs": [119.0495, 143.0493, 151.0034, 253.0506],
            "ms2_normalized_intensities": [0.40, 0.70, 0.08, 1.0],
            "base_peak_intensity": 25000.0,
            "adduct": "[M-H]-",
            "ionization_mode": "negative",
            "instrument_type": "timsTOF",
            "precursor_mz": 253.0506,
            "collision_energy_ev": [20.0],
            "collision_energy_orig": "20",
            "collision_energy_orig_units": "eV",
            "normalized_smiles": CHRYSIN_SMILES,
        },
        {
            "molecule_id": "m_chrysin",
            "spectrum_id": "s2",
            "ms2_mzs": [101.0400, 119.0495, 143.0493, 253.0506],
            "ms2_normalized_intensities": [0.35, 0.55, 0.95, 1.0],
            "base_peak_intensity": 18000.0,
            "adduct": "[M+CH2O2-H]-",
            "ionization_mode": "negative",
            "instrument_type": "QTOF",
            "precursor_mz": 299.0561,
            "collision_energy_ev": [10.0, 20.0, 30.0, 40.0, 55.0],
            "collision_energy_orig": "10,20,30,40,55",
            "collision_energy_orig_units": "eV",
            "normalized_smiles": CHRYSIN_SMILES,
        },
        {
            "molecule_id": "m_chrysin",
            "spectrum_id": "s3",
            "ms2_mzs": [119.0495, 153.0182, 255.0652],
            "ms2_normalized_intensities": [0.25, 0.80, 1.0],
            "base_peak_intensity": None,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": None,
            "precursor_mz": 255.0652,
            "collision_energy_ev": None,
            "collision_energy_orig": None,
            "collision_energy_orig_units": None,
            "normalized_smiles": CHRYSIN_SMILES,
        },
        {
            "molecule_id": "m_palmitic",
            "spectrum_id": "s4",
            "ms2_mzs": [185.1536, 257.2475, 279.2294],
            "ms2_normalized_intensities": [0.30, 0.65, 1.0],
            "base_peak_intensity": 5000.0,
            "adduct": "[M+Na]+",
            "ionization_mode": "positive",
            "instrument_type": "Orbitrap HCD",
            "precursor_mz": 279.2294,
            "collision_energy_ev": [25.0],
            "collision_energy_orig": "35",
            "collision_energy_orig_units": "NCE",
            "normalized_smiles": PALMITIC_ACID_SMILES,
        },
        {
            "molecule_id": "m_methoxy",
            "spectrum_id": "s5",
            "ms2_mzs": [109.0284, 125.0233, 141.0546],
            "ms2_normalized_intensities": [0.55, 0.90, 1.0],
            "base_peak_intensity": 12000.0,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "timsTOF",
            "precursor_mz": 141.0546,
            "collision_energy_ev": [15.0, 35.0],
            "collision_energy_orig": "15,35",
            "collision_energy_orig_units": "eV",
            "normalized_smiles": METHOXY_RESORCINOL_SMILES,
        },
    ]
    df = pd.DataFrame(rows)
    ds = SpectrumBagDataset(
        spectra_df=df,
        is_training=False,
        single_spectrum_dropout_p=0.0,
        inst_dropout_p=0.0,
        base_peak_dropout_p=0.0,
        max_bag_shift_ppm=0.0,
        include_molecules=True,
        k_max=256,
        seed=42,
    )
    items = [ds[i] for i in range(len(ds))]
    return collate_molecule_bags(
        items,
        max_peaks=32,
        s_max=4,
        v_max=24,
        e_max=32,
        k_max=256,
        pad_to_max=True,
    )


def test_world_model_default_param_count_and_configs() -> None:
    """Verify Stage A/B configs load cleanly and default WorldModel has ~68.2M trainable params."""
    cfg_a = load_config(
        task_config_path=CONFIGS_DIR / "models" / "world_model_stage_a.yaml",
        base_config_path=CONFIGS_DIR / "base.yaml",
        config_cls=WorldModelTaskConfig,
    )
    cfg_b = load_config(
        task_config_path=CONFIGS_DIR / "models" / "world_model_stage_b.yaml",
        base_config_path=CONFIGS_DIR / "base.yaml",
        config_cls=WorldModelTaskConfig,
    )
    assert cfg_a.train.stage == "stage_a"
    assert cfg_a.train.epochs == 22
    assert cfg_b.train.stage == "stage_b"
    assert cfg_b.train.enveda_180_replay_ratio == pytest.approx(0.25)
    assert cfg_b.train.use_biocore_queue
    assert cfg_b.train.inverse_sqrt_adduct_weight

    with torch.device("meta"):
        model = UnifiedWorldModel(cfg_a.model)

    breakdown = model.parameter_breakdown()
    total_m = breakdown["total"] / 1.0e6
    assert 65_000_000 <= breakdown["total"] <= 72_000_000, (
        f"Unexpected param count {total_m:.2f}M"
    )
    assert all(not p.requires_grad for p in model.ema_condition_encoder.parameters())
    assert all(not p.requires_grad for p in model.ema_peak_encoder.parameters())


def test_world_model_physics_mask_exact_parity_all_10_adducts() -> None:
    """Verify batched PyTorch IonGrid matches chemistry.subformula_basis across all 10 adducts."""
    molecules = [CHRYSIN_SMILES, PALMITIC_ACID_SMILES, METHOXY_RESORCINOL_SMILES]
    recs = [compute_molecule_record(s, k_max=256) for s in molecules]

    max_k = max(r.basis.num_slots for r in recs)
    n_elems = recs[0].basis.parent_heavy_counts.shape[0]
    c_cnt = len(recs) * len(TEST_ADDUCT_SPECS)

    parent_heavy = torch.zeros((c_cnt, n_elems), dtype=torch.int16)
    parent_h = torch.zeros((c_cnt,), dtype=torch.int16)
    b_heavy = torch.zeros((c_cnt, max_k, n_elems), dtype=torch.int16)
    b_h_anchor = torch.zeros((c_cnt, max_k), dtype=torch.int16)
    b_heavy_mass = torch.zeros((c_cnt, max_k), dtype=torch.float64)
    b_tier = torch.zeros((c_cnt, max_k), dtype=torch.int8)
    b_nl = torch.zeros((c_cnt, max_k), dtype=torch.int16)
    b_is_add = torch.zeros((c_cnt, max_k), dtype=torch.bool)
    b_valid = torch.zeros((c_cnt, max_k), dtype=torch.bool)
    cond_add = torch.zeros((c_cnt,), dtype=torch.int64)
    cond_pol = torch.zeros((c_cnt,), dtype=torch.int64)
    prec_mz = torch.zeros((c_cnt,), dtype=torch.float64)

    ref_grids = []
    idx = 0
    for rec in recs:
        b = rec.basis
        nk = b.num_slots
        for spec in TEST_ADDUCT_SPECS:
            ref = compute_ion_grid_and_mask(b, adduct=spec.competition_name)
            ref_grids.append((rec, spec, ref))
            parent_heavy[idx] = torch.from_numpy(b.parent_heavy_counts)
            parent_h[idx] = int(b.parent_h_count)
            b_heavy[idx, :nk] = torch.from_numpy(b.slot_heavy_counts)
            b_h_anchor[idx, :nk] = torch.from_numpy(b.slot_h_anchor)
            b_heavy_mass[idx, :nk] = torch.from_numpy(b.slot_heavy_mass)
            b_tier[idx, :nk] = torch.from_numpy(b.slot_tier)
            b_nl[idx, :nk] = torch.from_numpy(b.slot_nl_id)
            b_is_add[idx, :nk] = torch.from_numpy(b.slot_is_adduct_ion)
            b_valid[idx, :nk] = True
            cond_add[idx] = spec.adduct_id
            cond_pol[idx] = 0 if spec.ion_mode == "positive" else 1
            prec_mz[idx] = float(ref.precursor_mz)
            idx += 1

    batched = compute_batched_ion_grid(
        parent_heavy_counts=parent_heavy,
        parent_h_count=parent_h,
        basis_heavy_counts=b_heavy,
        basis_h_anchor=b_h_anchor,
        basis_heavy_mass=b_heavy_mass,
        basis_tier=b_tier,
        basis_nl_id=b_nl,
        basis_is_adduct_ion=b_is_add,
        basis_valid=b_valid,
        cond_adduct=cond_add,
        cond_pol=cond_pol,
        precursor_mz=prec_mz,
    )

    palmitic_canon = canonicalize_mol_2d(PALMITIC_ACID_SMILES)
    assert palmitic_canon is not None
    lipid_carrier_hits = 0
    for row_i, (rec, spec, ref) in enumerate(ref_grids):
        nk = rec.basis.num_slots
        got_mask = batched.valid_mask[row_i, :nk].numpy()
        assert np.array_equal(got_mask, ref.valid_mask), (
            f"Mask mismatch for {rec.canonical_smiles} adduct={spec.competition_name}"
        )
        got_mzs = batched.exact_mzs[row_i, :nk].numpy()[got_mask]
        ref_mzs = ref.exact_mzs[ref.valid_mask]
        assert np.allclose(got_mzs, ref_mzs, atol=1.0e-9)
        assert not np.any(batched.valid_mask[row_i, nk:].numpy()), (
            "Padded slots must remain strictly masked"
        )

        if rec.canonical_smiles == palmitic_canon.canonical_smiles and spec.competition_name in (
            "[M+Na]+",
            "[M+K]+",
            "[M+NH4]+",
        ):
            assert int(got_mask.sum()) >= 5
            lipid_carrier_hits += 1

    assert lipid_carrier_hits == 3


def test_world_model_forward_loss_scatter_sum_entropy_and_inference_renorm() -> None:
    """Verify exact-formula scatter-sum invariance, JSD entropy parity, zero-grad, and renorm."""
    # Construct 2 slots with IDENTICAL total ion formula (colliding exact-mass channels).
    exact_mzs = torch.tensor(
        [
            [
                [[100.0, 0.0]] + [[0.0, 0.0]] * (NUM_DELTA_H - 1),
                [[100.0, 0.0]] + [[0.0, 0.0]] * (NUM_DELTA_H - 1),
                [[150.0, 0.0]] + [[0.0, 0.0]] * (NUM_DELTA_H - 1),
            ]
        ],
        dtype=torch.float64,
    )
    valid_mask = torch.zeros((1, 3, NUM_DELTA_H, 2), dtype=torch.bool)
    valid_mask[0, :, 0, 0] = True

    ion_counts = torch.zeros((1, 3, NUM_DELTA_H, 2, 14), dtype=torch.int16)
    ion_counts[0, 0, 0, 0, 0] = 6
    ion_counts[0, 0, 0, 0, 11] = 5
    ion_counts[0, 1, 0, 0, 0] = 6
    ion_counts[0, 1, 0, 0, 11] = 5  # Identical elemental ion formula to slot 0!
    ion_counts[0, 2, 0, 0, 0] = 8
    ion_counts[0, 2, 0, 0, 11] = 7

    grid = BatchedIonGrid(exact_mzs=exact_mzs, valid_mask=valid_mask, ion_counts=ion_counts)
    target_mzs = torch.tensor([[100.0, 150.0]], dtype=torch.float32)
    target_probs = torch.tensor([[0.60, 0.40]], dtype=torch.float32)
    target_valid = torch.tensor([[True, True]])
    q_w = torch.tensor([1.0], dtype=torch.float32)

    # Split 0.60 across slots 0 & 1 (0.25 + 0.35) vs (0.10 + 0.50); marginal loss must match.
    p_init_a = torch.zeros((1, 3, NUM_DELTA_H, 2), dtype=torch.float32)
    p_init_a[0, 0, 0, 0] = 0.25
    p_init_a[0, 1, 0, 0] = 0.35
    p_init_a[0, 2, 0, 0] = 0.40
    p_a_in = p_init_a.clone().detach().requires_grad_(True)
    p_unexp_zero = torch.tensor([[1.0e-8]], dtype=torch.float32, requires_grad=True)
    beta_a = torch.full((1, 3, NUM_DELTA_H, 2), 2.0, dtype=torch.float32, requires_grad=True)

    loss_a, metrics_a = compute_forward_loss(
        p_a_in, p_unexp_zero, beta_a, grid, target_mzs, target_probs, target_valid, q_w
    )
    loss_a.backward()
    assert torch.isfinite(loss_a)
    assert p_a_in.grad is not None and torch.all(torch.isfinite(p_a_in.grad))
    assert float(metrics_a["fwd_ent"].item()) < 1.0e-3
    assert float(metrics_a["fwd_cos"].item()) < 1.0e-3

    p_init_b = torch.zeros_like(p_init_a)
    p_init_b[0, 0, 0, 0] = 0.10
    p_init_b[0, 1, 0, 0] = 0.50
    p_init_b[0, 2, 0, 0] = 0.40
    loss_b, _ = compute_forward_loss(
        p_init_b,
        p_unexp_zero.detach(),
        beta_a.detach(),
        grid,
        target_mzs,
        target_probs,
        target_valid,
        q_w,
    )
    assert float(loss_b.item()) == pytest.approx(float(loss_a.item()), abs=1.0e-6)

    # Check exact JSD parity using shared observed-spectrum entropy power w_obs and zero-cell grad.
    p_miss_case = torch.zeros_like(p_init_a)
    p_miss_case[0, 0, 0, 0] = 0.0  # Zero mass on slot 0 -> finite gradient via eps=1e-5!
    p_miss_case[0, 1, 0, 0] = 0.20
    p_miss_case[0, 2, 0, 0] = 0.70
    p_miss_case.requires_grad_(True)
    p_un_case = torch.tensor([[0.10]], dtype=torch.float32, requires_grad=True)
    loss_m, metrics_m = compute_forward_loss(
        p_miss_case,
        p_un_case,
        beta_a.detach(),
        grid,
        target_mzs,
        target_probs,
        target_valid,
        q_w,
    )
    loss_m.backward()
    assert p_miss_case.grad is not None and torch.all(torch.isfinite(p_miss_case.grad))

    y_obs_np = np.array([0.60, 0.40], dtype=np.float64)
    w_obs = max(0.25, min(1.0, 0.25 + 0.25 * float(-np.sum(y_obs_np * np.log(y_obs_np)))))
    q_raw = np.array([0.20, 0.70, 0.0, 0.10], dtype=np.float64)
    y_raw = np.array([0.60, 0.40, 0.0, 0.0], dtype=np.float64)
    q_shift = np.power(q_raw + 1.0e-5, w_obs) - (1.0e-5**w_obs)
    y_shift = np.power(y_raw + 1.0e-5, w_obs) - (1.0e-5**w_obs)
    expected_sim = spectral_entropy_similarity_vectors(
        q_shift / q_shift.sum(),
        y_shift / y_shift.sum(),
        apply_power_weight=False,
    )
    assert float(metrics_m["fwd_ent"].item()) == pytest.approx(1.0 - expected_sim, abs=1.0e-5)

    # Check Stage 2B physical slot renormalization after dropping p_unexp.
    renorm = renormalize_physical_probs(p_miss_case.detach())
    assert float(renorm.sum().item()) == pytest.approx(1.0, abs=1.0e-6)


def test_world_model_pad_poisoning_invariance() -> None:
    """Poisoning padded peaks, CEs, atoms, bonds, basis slots, and bags leaves outputs exact."""
    batch_clean = _synthetic_bag_batch()
    model = UnifiedWorldModel(_small_wm_config())
    model.eval()

    batch_poison = {
        k: (v.clone() if isinstance(v, torch.Tensor) else list(v))
        for k, v in batch_clean.items()
    }
    nan_val = float("nan")
    batch_poison["mzs"][~batch_poison["peak_valid_mask"]] = nan_val
    batch_poison["intensities"][~batch_poison["peak_valid_mask"]] = 1.0e9
    batch_poison["peak_flags"][~batch_poison["peak_valid_mask"]] = nan_val
    batch_poison["ce_values"][~batch_poison["ce_mask"]] = nan_val
    batch_poison["target_mzs"][~batch_poison["target_valid_mask"]] = nan_val
    batch_poison["target_probs"][~batch_poison["target_valid_mask"]] = 1.0e9
    batch_poison["bag_spec_indices"][~batch_poison["bag_mask"]] = 999

    pair_atom_mask = batch_poison["node_mask"].unsqueeze(2) & batch_poison["node_mask"].unsqueeze(1)
    batch_poison["node_feats"][~batch_poison["node_mask"]] = nan_val
    batch_poison["edge_feats"][~pair_atom_mask] = nan_val
    batch_poison["spd_mat"][~pair_atom_mask] = 999
    batch_poison["bond_index"][~batch_poison["bond_mask"]] = 999
    batch_poison["bond_feats"][~batch_poison["bond_mask"]] = nan_val

    batch_poison["basis_slot_meta"][~batch_poison["basis_valid"]] = nan_val
    batch_poison["basis_heavy_mass"][~batch_poison["basis_valid"]] = nan_val
    batch_poison["basis_atom_masks"][~batch_poison["basis_valid"]] = True
    batch_poison["basis_bond_masks"][~batch_poison["basis_valid"]] = True

    torch.manual_seed(123)
    out_clean = model.compute_losses(batch_clean)
    torch.manual_seed(123)
    out_poison = model.compute_losses(batch_poison)

    assert torch.isfinite(out_poison.total_loss)
    assert float(out_poison.total_loss.item()) == pytest.approx(
        float(out_clean.total_loss.item()), abs=1.0e-5
    )
    assert torch.allclose(out_clean.z_mol, out_poison.z_mol, atol=1.0e-5)
    assert torch.allclose(out_clean.z_graph, out_poison.z_graph, atol=1.0e-5)
    assert torch.allclose(out_clean.fwd_out.p_cell, out_poison.fwd_out.p_cell, atol=1.0e-5)
    assert torch.allclose(out_clean.fwd_out.p_unexp, out_poison.fwd_out.p_unexp, atol=1.0e-5)

    out_poison.total_loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient in {name}"


def test_world_model_merged_ce_xspec_queue_and_all_trainable_grads() -> None:
    """Verify merged CE mixing, L_xspec, BioCore queue, static ablation, and non-zero grads."""
    batch = _synthetic_bag_batch()
    model = UnifiedWorldModel(_small_wm_config(use_pair_updates=True, grad_ckpt=True))

    # Build a non-empty BioCore isomer queue strictly excluding same-ik14 hits.
    queue = BioCoreIsomerQueue(capacity=64, embed_dim=64, device="cpu")
    other_z = torch.nn.functional.normalize(torch.randn(4, 64), dim=-1)
    queue.enqueue(
        other_z,
        neutral_masses=batch["neutral_mass"].tolist() + [254.058],
        ik14s=["QUEUEFAKE00001", "QUEUEFAKE00002", "QUEUEFAKE00003", "QUEUEFAKE00004"],
    )
    q_z, q_mask = queue.query_hard_negatives(
        batch["neutral_mass"], batch["metric_ik14"], ppm_tol=15.0, max_per_mol=8
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.0e-3)
    model.train()
    opt.zero_grad()
    out0 = model.compute_losses(batch, queue_z=q_z, queue_mask=q_mask)
    assert float(out0.loss_xspec.item()) > 0.0
    assert torch.all(out0.fwd_out.p_cell[~out0.fwd_out.ion_grid.valid_mask] == 0.0)
    sums = out0.fwd_out.p_cell.sum(dim=(1, 2, 3)) + out0.fwd_out.p_unexp.squeeze(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1.0e-5)

    out0.total_loss.backward()
    opt.step()

    ema_before = [p.clone() for p in model.ema_peak_encoder.parameters()]
    model.update_ema(decay=0.5)
    assert any(
        not torch.allclose(old, new)
        for old, new in zip(ema_before, model.ema_peak_encoder.parameters(), strict=True)
    )
    assert all(not p.requires_grad for p in model.ema_peak_encoder.parameters())

    # Step 2 (after updating zero-init AdaLN-Zero / merged-CE heads) verifies zero dead params.
    opt.zero_grad()
    out1 = model.compute_losses(batch, queue_z=q_z, queue_mask=q_mask)
    out1.total_loss.backward()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient on {name}"
        if ".weight" in name and any(
            emb_key in name for emb_key in ("adduct_emb", "pol_emb", "inst_emb", "spd_emb")
        ):
            assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad on lookup {name}"
        else:
            assert float(param.grad.abs().max().item()) > 0.0, f"Dead parameter {name}"

    # Verify S_u == 1 single-spectrum bags keep L_xspec == 0 cleanly and static pair mode runs.
    single_mask = batch["bag_mask"].clone()
    single_mask[:, 1:] = False
    single_batch = dict(batch, bag_mask=single_mask)
    static_model = UnifiedWorldModel(_small_wm_config(use_pair_updates=False))
    static_out = static_model.compute_losses(single_batch)
    assert float(static_out.loss_xspec.item()) == pytest.approx(0.0, abs=1.0e-9)
    static_out.total_loss.backward()


def test_world_model_trainer_and_atomic_checkpoint_resume(tmp_path: Path) -> None:
    """Verify Stage A training, --resume auto recovery, Stage B init+replay+queue, and CLI."""
    # Diverse scaffold-disjoint molecules across enveda-np-examples, enveda-180, and riken.
    mols = [
        CHRYSIN_SMILES,
        "O=C(O)c1ccco1",
        "O=C(O)c1cccs1",
        "O=C(O)c1cccnc1",
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
        "O=c1ccc2ccc(O)cc2o1",
        "Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1",
        "O=C(O)Cc1c[nH]c2ccccc12",
        "CC12CCC(=O)C=C1CCC3C2CCC4(C)C(O)CCC34",
        "O=C1c2ccccc2C(=O)c2c1ccc(O)c2O",
        "O=C(O)c1ccnc2ccccc12",
        "CC(C)=CCCC(C)=CCO",
    ]
    rows: list[dict[str, Any]] = []
    for i, smi in enumerate(mols):
        canon = canonicalize_mol_2d(smi)
        assert canon is not None
        prec = float(canon.exact_neutral_mass + 1.00727645)
        eff_prec = prec if i % 2 == 0 else float(canon.exact_neutral_mass + 22.98922)
        lib = "enveda-np-examples" if i == 0 else ("enveda-180" if i <= 3 else "riken")
        for rep in range(2 if i < 6 else 1):
            rows.append(
                {
                    "molecule_id": f"mol_{i}",
                    "spectrum_id": f"spec_{i}_{rep}",
                    "ms2_mzs": [max(60.0, eff_prec * 0.4), max(80.0, eff_prec * 0.7), eff_prec],
                    "ms2_normalized_intensities": [0.4, 0.7, 1.0],
                    "base_peak_intensity": 10000.0,
                    "adduct": "[M+H]+" if i % 2 == 0 else "[M+Na]+",
                    "ionization_mode": "positive",
                    "instrument_type": "timsTOF",
                    "precursor_mz": eff_prec,
                    "collision_energy_ev": [20.0 * (rep + 1)],
                    "collision_energy_orig": str(20 * (rep + 1)),
                    "collision_energy_orig_units": "eV",
                    "normalized_smiles": smi,
                    "ingest_lib": lib,
                    "precursor_error_ppm": 2.0,
                }
            )
    raw_parquet = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(raw_parquet, index=False)

    prep_dir = tmp_path / "prepared"
    run_prepare_data(
        input_parquet=raw_parquet,
        out_dir=prep_dir,
        curation_cfg=CurationConfig(),
        splits_cfg=Splits3TierConfig(val_class2_target=2, lockbox_np_target=1),
        seed=42,
        build_lmdb=True,
        k_max=128,
    )

    stage_a_dir = tmp_path / "stage_a"
    cfg_a = load_config(
        task_config_path=CONFIGS_DIR / "models" / "world_model_stage_a.yaml",
        base_config_path=CONFIGS_DIR / "base.yaml",
        overrides=[
            "model.d_model=64",
            "model.n_heads=4",
            "model.d_pair=16",
            "model.n_spec_layers=2",
            "model.d_ff_spec=128",
            "model.pair_update_layers=[0]",
            "model.adaln_rank=16",
            "model.num_slots_kq=2",
            "model.d_ff_comp=128",
            "model.n_set_layers=2",
            "model.d_ff_set=128",
            "model.n_graph_layers=2",
            "model.d_ff_graph=128",
            "model.d_edge_graph=16",
            "model.n_fwd_layers=2",
            "model.d_ff_fwd=128",
            "model.adaln_rank_fwd=16",
            "model.xspec_hidden=64",
            "train.epochs=1",
            "train.batch_size_mol=4",
            "train.precision=fp32",
            "train.compile_model=false",
            "train.k_max=128",
            "train.v_max=32",
            "train.e_max=64",
        ],
        config_cls=WorldModelTaskConfig,
    )
    sum1 = run_train_world_model(
        prep_dir, stage_a_dir, task_cfg=cfg_a, resume="auto", device_str="cpu"
    )
    assert sum1["epochs_completed"] == 1
    assert (stage_a_dir / "latest.pt").is_file()
    assert (stage_a_dir / "best.pt").is_file()
    assert (stage_a_dir / "world_model_best.safetensors").is_file()
    assert (stage_a_dir / "train_summary.json").is_file()

    # Resume same run to epoch 2 and confirm global_step increases monotonically.
    cfg_a2 = cfg_a.model_copy(deep=True)
    cfg_a2.train.epochs = 2
    sum2 = run_train_world_model(
        prep_dir, stage_a_dir, task_cfg=cfg_a2, resume="auto", device_str="cpu"
    )
    assert sum2["epochs_completed"] == 2
    assert sum2["global_step"] > sum1["global_step"]

    # Stage B via CLI entrypoint loading Stage A checkpoint with replay + BioCore queue.
    stage_b_dir = tmp_path / "stage_b"
    rc = cli.main(
        [
            "train-world-model",
            "--config",
            str(CONFIGS_DIR / "models" / "world_model_stage_b.yaml"),
            "--data-dir",
            str(prep_dir),
            "--out",
            str(stage_b_dir),
            "--resume",
            "none",
            "--init-ckpt",
            str(stage_a_dir / "best.pt"),
            "--device",
            "cpu",
            "--override",
            "model.d_model=64",
            "model.n_heads=4",
            "model.d_pair=16",
            "model.n_spec_layers=2",
            "model.d_ff_spec=128",
            "model.pair_update_layers=[0]",
            "model.adaln_rank=16",
            "model.num_slots_kq=2",
            "model.d_ff_comp=128",
            "model.n_set_layers=2",
            "model.d_ff_set=128",
            "model.n_graph_layers=2",
            "model.d_ff_graph=128",
            "model.d_edge_graph=16",
            "model.n_fwd_layers=2",
            "model.d_ff_fwd=128",
            "model.adaln_rank_fwd=16",
            "model.xspec_hidden=64",
            "train.epochs=1",
            "train.batch_size_mol=4",
            "train.precision=fp32",
            "train.compile_model=false",
            "train.k_max=128",
            "train.v_max=32",
            "train.e_max=64",
        ]
    )
    assert rc == 0
    assert (stage_b_dir / "world_model_best.safetensors").is_file()


def test_formula_head_param_count_and_config() -> None:
    """Verify configs/models/formula_head.yaml loads and default head has ~2.5M parameters."""
    cfg = load_config(
        task_config_path=CONFIGS_DIR / "models" / "formula_head.yaml",
        base_config_path=CONFIGS_DIR / "base.yaml",
        config_cls=FormulaHeadTaskConfig,
    )
    assert cfg.model.c_max == 256
    assert cfg.train.val_recall5_gate == pytest.approx(0.93)
    assert cfg.train.val_fluorinated_recall5_gate == pytest.approx(0.88)

    with torch.device("meta"):
        head = FormulaCrossAttentionHead(cfg.model)

    n_params = head.parameter_count()
    assert 2_200_000 <= n_params <= 2_800_000, f"Unexpected formula head params: {n_params}"


def test_formula_head_pad_poisoning_mask_invariance_and_grads() -> None:
    """Poisoning padded candidate slots leaves logits/probs exact and all grads non-zero."""
    cfg = FormulaHeadConfig(
        d_mol=32,
        d_aux=8,
        cand_feat_dim=FORMULA_CAND_FEAT_DIM,
        d_head=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        num_ctx_tokens=4,
        dropout=0.0,
    )
    head = FormulaCrossAttentionHead(cfg)
    head.train()

    torch.manual_seed(7)
    z_mol = torch.nn.functional.normalize(torch.randn(3, 32), dim=-1)
    aux = torch.randn(3, 8)
    cand_feats = torch.randn(3, 6, FORMULA_CAND_FEAT_DIM)
    cand_mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, True, False],
            [True, True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    target_idx = torch.tensor([1, 3, -1], dtype=torch.int64)

    poison_feats = cand_feats.clone()
    poison_feats[~cand_mask] = float("nan")
    poison_feats[0, 4, 0] = 1.0e9

    out_clean = head(z_mol, aux, cand_feats, cand_mask)
    out_poison = head(z_mol, aux, poison_feats, cand_mask)

    assert torch.allclose(out_clean.raw_scores, out_poison.raw_scores, atol=1.0e-5)
    assert torch.allclose(out_clean.probs, out_poison.probs, atol=1.0e-5)
    assert torch.all(out_poison.probs[~cand_mask] == 0.0)
    assert torch.allclose(out_poison.probs.sum(dim=-1), torch.ones(3), atol=1.0e-5)

    loss = compute_formula_listwise_loss(out_poison.calibrated_logits, cand_mask, target_idx)
    assert torch.isfinite(loss)
    loss.backward()

    for name, param in head.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient in {name}"
        assert float(param.grad.abs().max().item()) > 0.0, f"Dead parameter {name}"


def test_formula_head_halogen_gating_fluorinated_and_adaptive_topk() -> None:
    """Verify diagnostic/prob halogen gating recovers C7H5FO2 and Top-K_f rules hold."""
    fluor_smi = "O=C(O)c1ccc(F)cc1"
    canon = canonicalize_mol_2d(fluor_smi)
    assert canon is not None
    assert canon.molecular_formula == "C7H5FO2"

    prec_neg = float(canon.exact_neutral_mass - 1.00727645)
    frag_hf_loss = prec_neg - 20.006228
    sp_hf = Stage1SpectrumInput(
        precursor_mz=prec_neg,
        adduct="[M-H]-",
        peak_mzs=np.array([95.0302, frag_hf_loss, prec_neg], dtype=np.float64),
        peak_ints=np.array([0.30, 0.70, 1.0], dtype=np.float64),
        iso_flags=np.array([False, False, False], dtype=bool),
        iso_p2_flags=np.array([False, False, False], dtype=bool),
        base_peak_intensity=15000.0,
        quality_weight=1.0,
    )
    diag = detect_diagnostic_halogen_signals([sp_hf])
    assert diag["F"] is True

    # Even with very low z_mol F probability, diagnostic HF neutral loss unlocks fluorine.
    low_aux = np.full((32,), -10.0, dtype=np.float32)
    item_diag = build_stage1_formula_candidates(
        molecule_id="m_fl_diag",
        metric_ik14=canon.ik14,
        bag_spectra=[sp_hf],
        aux_preds_32=low_aux,
        c_max=256,
        true_formula=canon.molecular_formula,
        inject_true_if_missing=False,
    )
    assert "F" in item_diag.gated_elements
    assert item_diag.has_fluorine
    assert item_diag.target_idx >= 0
    assert "C7H5FO2" in item_diag.formulas

    # Without HF loss, aux p(F) >= 0.05 (index 4 in AUX_ELEMENTS) also unlocks fluorine.
    sp_no_hf = Stage1SpectrumInput(
        precursor_mz=prec_neg,
        adduct="[M-H]-",
        peak_mzs=np.array([95.0302, prec_neg], dtype=np.float64),
        peak_ints=np.array([0.40, 1.0], dtype=np.float64),
        iso_flags=np.array([False, False], dtype=bool),
        iso_p2_flags=np.array([False, False], dtype=bool),
        base_peak_intensity=15000.0,
        quality_weight=1.0,
    )
    fl_aux = np.full((32,), -10.0, dtype=np.float32)
    fl_aux[4] = 0.0  # sigmoid(0.0) = 0.50 >= 0.05 for F
    item_prob = build_stage1_formula_candidates(
        molecule_id="m_fl_prob",
        metric_ik14=canon.ik14,
        bag_spectra=[sp_no_hf],
        aux_preds_32=fl_aux,
        c_max=256,
        true_formula=canon.molecular_formula,
        inject_true_if_missing=False,
    )
    assert "F" in item_prob.gated_elements
    assert item_prob.target_idx >= 0

    # Adaptive Top-K_f rules: >0.98 stops at 1; <=500 capped at 5; >500 capped at 8.
    formulas_10 = [f"F{i}" for i in range(10)]
    sel_confident = select_top_k_formulas(
        formulas_10,
        [0.985] + [0.015 / 9.0] * 9,
        consensus_mass=320.0,
    )
    assert sel_confident.k_selected == 1
    assert sel_confident.formulas == ["F0"]

    sel_mid = select_top_k_formulas(
        formulas_10,
        [0.50, 0.30, 0.196, 0.002, 0.001] + [0.0002] * 5,
        consensus_mass=350.0,
    )
    assert sel_mid.k_selected == 3

    sel_heavy = select_top_k_formulas(
        formulas_10,
        [0.12] * 8 + [0.02, 0.02],
        consensus_mass=650.0,
    )
    assert sel_heavy.k_selected == 8


def test_formula_head_temperature_calibration_improves_nll() -> None:
    """Verify fit_temperature softens overconfident logits and reduces validation NLL."""
    cfg = FormulaHeadConfig(
        d_mol=16, d_aux=8, cand_feat_dim=FORMULA_CAND_FEAT_DIM, d_head=32, n_heads=2, d_ff=64
    )
    head = FormulaCrossAttentionHead(cfg)

    rng = np.random.default_rng(19)
    n_rows = 40
    n_cands = 8
    raw = torch.zeros((n_rows, n_cands), dtype=torch.float32)
    tgt = torch.zeros((n_rows,), dtype=torch.int64)
    mask = torch.ones((n_rows, n_cands), dtype=torch.bool)
    for r in range(n_rows):
        true_c = r % n_cands
        scores = rng.normal(0.0, 0.5, size=(n_cands,))
        if r % 4 == 0:
            # Make some hard cases overconfident on a rival isomer so T > 1 lowers NLL.
            scores[(true_c + 1) % n_cands] += 4.0
        else:
            scores[true_c] += 4.5
        raw[r] = torch.from_numpy(scores.astype(np.float32))
        tgt[r] = true_c

    temp, nll_before, nll_after = fit_temperature(head, raw, mask, tgt, steps=200, lr=0.05)
    assert nll_after < nll_before
    assert temp > 1.3
    assert head.temperature_value() == pytest.approx(temp, abs=1.0e-5)


def test_formula_head_trainer_frozen_zmol_and_cli(tmp_path: Path) -> None:
    """Verify train-formula-head trains over frozen WorldModel ckpt and reports F recall."""
    fluor_smi = "O=C(O)c1ccc(F)cc1"
    # Give testosterone highest richness (goes to Lockbox-NP) so fluorobenzoic enters Val-C2/3.
    testosterone = "CC12CCC(=O)C=C1CCC3C2CCC4(C)C(O)CCC34"
    mols_specs = [
        (CHRYSIN_SMILES, "enveda-np-examples", 2, ["[M+H]+", "[M-H]-"]),
        ("O=C(O)c1ccco1", "enveda-180", 2, ["[M+H]+"]),
        ("O=C(O)c1cccs1", "enveda-180", 2, ["[M+H]+"]),
        ("O=C(O)c1cccnc1", "enveda-180", 2, ["[M+H]+"]),
        (testosterone, "riken", 4, ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+"]),
        (fluor_smi, "riken", 3, ["[M-H]-", "[M+H]+", "[M+CH2O2-H]-"]),
        ("Cn1c(=O)c2c(ncn2C)n(C)c1=O", "riken", 2, ["[M+H]+"]),
        ("O=c1ccc2ccc(O)cc2o1", "riken", 1, ["[M+H]+"]),
        ("Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1", "riken", 1, ["[M+H]+"]),
        ("O=C(O)Cc1c[nH]c2ccccc12", "riken", 1, ["[M+H]+"]),
        ("O=C1c2ccccc2C(=O)c2c1ccc(O)c2O", "riken", 1, ["[M+H]+"]),
        ("CC(C)=CCCC(C)=CCO", "riken", 1, ["[M+H]+"]),
    ]

    add_deltas = {
        "[M+H]+": (1.00727645, "positive"),
        "[M+Na]+": (22.98922070, "positive"),
        "[M+NH4]+": (18.03382555, "positive"),
        "[M-H2O+H]+": (-17.00328823, "positive"),
        "[M-H]-": (-1.00727645, "negative"),
        "[M+CH2O2-H]-": (44.99820285, "negative"),
    }
    rows: list[dict[str, Any]] = []
    for m_i, (smi, lib, n_spec, adducts) in enumerate(mols_specs):
        canon = canonicalize_mol_2d(smi)
        assert canon is not None
        for r_i in range(n_spec):
            add = adducts[r_i % len(adducts)]
            delta_m, mode = add_deltas[add]
            prec = float(canon.exact_neutral_mass + delta_m)
            if smi == fluor_smi and add == "[M-H]-":
                mzs = [95.0302, prec - 20.006228, prec]
                ints = [0.35, 0.70, 1.0]
            else:
                mzs = [max(40.0, prec * 0.4), max(60.0, prec * 0.75), prec]
                ints = [0.35, 0.70, 1.0]
            rows.append(
                {
                    "molecule_id": f"m_{m_i}",
                    "spectrum_id": f"sp_{m_i}_{r_i}",
                    "ms2_mzs": mzs,
                    "ms2_normalized_intensities": ints,
                    "base_peak_intensity": 12000.0,
                    "adduct": add,
                    "ionization_mode": mode,
                    "instrument_type": "timsTOF",
                    "precursor_mz": prec,
                    "collision_energy_ev": [20.0],
                    "collision_energy_orig": "20",
                    "collision_energy_orig_units": "eV",
                    "normalized_smiles": smi,
                    "ingest_lib": lib,
                    "precursor_error_ppm": 2.0,
                }
            )
    raw_parquet = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(raw_parquet, index=False)

    prep_dir = tmp_path / "prepared"
    run_prepare_data(
        input_parquet=raw_parquet,
        out_dir=prep_dir,
        curation_cfg=CurationConfig(),
        splits_cfg=Splits3TierConfig(val_class2_target=2, lockbox_np_target=1),
        seed=42,
        build_lmdb=True,
        k_max=128,
    )

    wm_dir = tmp_path / "wm_stage_a"
    wm_cfg = load_config(
        task_config_path=CONFIGS_DIR / "models" / "world_model_stage_a.yaml",
        base_config_path=CONFIGS_DIR / "base.yaml",
        overrides=[
            "model.d_model=64",
            "model.n_heads=4",
            "model.d_pair=16",
            "model.n_spec_layers=2",
            "model.d_ff_spec=128",
            "model.pair_update_layers=[0]",
            "model.adaln_rank=16",
            "model.num_slots_kq=2",
            "model.d_ff_comp=128",
            "model.n_set_layers=2",
            "model.d_ff_set=128",
            "model.n_graph_layers=2",
            "model.d_ff_graph=128",
            "model.d_edge_graph=16",
            "model.n_fwd_layers=2",
            "model.d_ff_fwd=128",
            "model.adaln_rank_fwd=16",
            "model.xspec_hidden=64",
            "train.epochs=1",
            "train.batch_size_mol=4",
            "train.precision=fp32",
            "train.compile_model=false",
            "train.k_max=128",
            "train.v_max=32",
            "train.e_max=64",
        ],
        config_cls=WorldModelTaskConfig,
    )
    run_train_world_model(prep_dir, wm_dir, task_cfg=wm_cfg, resume="none", device_str="cpu")
    wm_ckpt = wm_dir / "best.pt"
    wm_sha_before = hashlib.sha256(wm_ckpt.read_bytes()).hexdigest()

    fh_dir = tmp_path / "formula_head"
    rc = cli.main(
        [
            "train-formula-head",
            "--config",
            str(CONFIGS_DIR / "models" / "formula_head.yaml"),
            "--world-model-config",
            str(CONFIGS_DIR / "models" / "world_model_stage_a.yaml"),
            "--world-model-ckpt",
            str(wm_ckpt),
            "--world-model-override",
            "model.d_model=64",
            "model.n_heads=4",
            "model.d_pair=16",
            "model.n_spec_layers=2",
            "model.d_ff_spec=128",
            "model.pair_update_layers=[0]",
            "model.adaln_rank=16",
            "model.num_slots_kq=2",
            "model.d_ff_comp=128",
            "model.n_set_layers=2",
            "model.d_ff_set=128",
            "model.n_graph_layers=2",
            "model.d_ff_graph=128",
            "model.d_edge_graph=16",
            "model.n_fwd_layers=2",
            "model.d_ff_fwd=128",
            "model.adaln_rank_fwd=16",
            "model.xspec_hidden=64",
            "--data-dir",
            str(prep_dir),
            "--out",
            str(fh_dir),
            "--resume",
            "none",
            "--device",
            "cpu",
            "--override",
            "model.d_mol=64",
            "model.d_head=32",
            "model.n_heads=4",
            "model.d_ff=64",
            "model.c_max=64",
            "train.epochs=2",
            "train.batch_size=4",
            "train.precision=fp32",
        ]
    )
    assert rc == 0
    assert hashlib.sha256(wm_ckpt.read_bytes()).hexdigest() == wm_sha_before
    assert (fh_dir / "best.pt").is_file()
    assert (fh_dir / "formula_head_best.safetensors").is_file()
    summary = json.loads((fh_dir / "formula_head_summary.json").read_text(encoding="utf-8"))
    assert summary["epochs_completed"] == 2
    assert summary["val_fluorinated_count"] >= 1
    assert summary["val_enum_recall"] > 0.0
    assert 0.1 <= summary["temperature"] <= 10.0


def test_safe_diffusion_param_budget_16p2m() -> None:
    """Verify default 6L SAFE DiT architecture matches the ~16.2M parameter budget."""
    cfg = load_config(
        task_config_path=CONFIGS_DIR / "models" / "safe_diffusion_pretrain.yaml",
        base_config_path=CONFIGS_DIR / "base.yaml",
        config_cls=SafeDiffusionTaskConfig,
    )
    model = SafeDiffusionDecoder(cfg.model)
    n_params = sum(p.numel() for p in model.parameters())
    assert 15_500_000 <= n_params <= 17_000_000, f"Unexpected SAFE DiT params: {n_params:,}"


def test_safe_diffusion_and_ar_shapes_grads_pad_poisoning_and_sampling() -> None:
    """Check pad poisoning, finite non-zero grads, and exact heavy-atom sampling for DiT & AR."""
    small_cfg = SafeDiffusionConfig(
        max_seq_len=64,
        d_model=48,
        n_heads=4,
        n_layers=2,
        d_ff=96,
        adaln_rank=24,
        d_mol=32,
        fp_bits=FP_TOTAL_BITS,
        dropout=0.0,
    )
    torch.manual_seed(7)

    ids_1 = tokenize_safe("c1ccc(O)cc1", add_bos_eos=True)
    ids_2 = tokenize_safe("CC(=O)Oc1ccccc1", add_bos_eos=True)
    max_l = max(len(ids_1), len(ids_2)) + 4
    tok_clean = torch.full((2, max_l), PAD_TOKEN_ID, dtype=torch.long)
    val_mask = torch.zeros((2, max_l), dtype=torch.bool)
    scaf_clean = torch.zeros((2, max_l), dtype=torch.bool)
    for idx_r, seq in enumerate((ids_1, ids_2)):
        tok_clean[idx_r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        val_mask[idx_r, : len(seq)] = True
        scaf_clean[idx_r, 1:4] = True

    tok_poison = tok_clean.clone()
    scaf_poison = scaf_clean.clone()
    tok_poison[~val_mask] = 999
    scaf_poison[~val_mask] = True

    c_1 = canonicalize_mol_2d("c1ccc(O)cc1")
    c_2 = canonicalize_mol_2d("CC(=O)Oc1ccccc1")
    assert c_1 and c_2
    hv_1, hc_1, r_1 = formula_to_heavy_vec("C6H6O")
    hv_2, hc_2, r_2 = formula_to_heavy_vec("C8H8O2")
    f_cond = build_formula_cond_tensor(
        heavy_vecs=np.stack([hv_1, hv_2], axis=0),
        h_counts=np.array([hc_1, hc_2], dtype=np.float32),
        rdbes=np.array([r_1, r_2], dtype=np.float32),
    )
    fp_probs = torch.stack(
        [
            torch.from_numpy(compute_fingerprint_4096_from_mol(c_1.mol).astype(np.float32)),
            torch.from_numpy(compute_fingerprint_4096_from_mol(c_2.mol).astype(np.float32)),
        ],
        dim=0,
    )
    z_mol = torch.full((2, small_cfg.d_mol), float("nan"))
    has_fp = torch.tensor([True, True], dtype=torch.bool)
    has_z = torch.tensor([False, False], dtype=torch.bool)
    t_vec = torch.tensor([0.5, 0.25], dtype=torch.float32)

    for model_cls in (SafeDiffusionDecoder, SafeAutoregressiveDecoder):
        model: SafeDiffusionDecoder | SafeAutoregressiveDecoder = model_cls(small_cfg)
        model.eval()
        logits_c = model(
            tok_clean,
            val_mask,
            t_vec,
            f_cond,
            fp_probs=fp_probs,
            z_mol=z_mol,
            scaffold_mask=scaf_clean,
            has_fp=has_fp,
            has_z_mol=has_z,
        )
        logits_p = model(
            tok_poison,
            val_mask,
            t_vec,
            f_cond,
            fp_probs=fp_probs,
            z_mol=z_mol,
            scaffold_mask=scaf_poison,
            has_fp=has_fp,
            has_z_mol=has_z,
        )
        assert torch.all(torch.isfinite(logits_p))
        assert torch.allclose(logits_c, logits_p, atol=1.0e-5)

        model.train()
        z_clean = torch.randn((2, small_cfg.d_mol), dtype=torch.float32)
        has_z_true = torch.tensor([True, True], dtype=torch.bool)
        loss, metrics = model.compute_loss(
            tok_clean,
            val_mask,
            f_cond,
            fp_probs=fp_probs,
            z_mol=z_clean,
            scaffold_mask=scaf_clean,
            has_fp=has_fp,
            has_z_mol=has_z_true,
        )
        assert torch.isfinite(loss)
        assert bool(metrics)
        loss.backward()
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.all(torch.isfinite(param.grad)), f"Non-finite grad on {name}"

        sampled = model.sample_with_budget_commit(
            target_heavy_vec=hv_1,
            h_count=hc_1,
            rdbe=r_1,
            fp_probs=fp_probs[0].numpy(),
            z_mol=z_clean[0].numpy(),
            scaffold_safe_blocks=["c1ccccc1"],
            num_samples=2,
            sample_steps=8,
            temperature=1.0,
            seed=42,
        )
        assert len(sampled) == 2
        for entry in sampled:
            tids = entry["token_ids"]
            assert MASK_TOKEN_ID not in tids
            summed = DELTA_TABLE[np.asarray(tids, dtype=np.int64)].sum(axis=0)
            assert np.array_equal(summed, hv_1)
            assert int(logits_c.shape[-1]) == SAFE_VOCAB_SIZE


def test_train_diffusion_pretrain_align_cli_and_tanimoto_purge_e2e(tmp_path: Path) -> None:
    """Verify Tanimoto >= 0.70 purge, pretrain->align CLI over frozen WorldModel, & sampler."""
    # Purge check: 4'-methylchrysin is >= 0.70 Tanimoto to chrysin; palmitic acid is < 0.70.
    raw_df = pd.DataFrame(
        [
            {"smiles": CHRYSIN_SMILES},
            {"smiles": "Cc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1"},  # >= 0.70 neighbor to Chrysin
            {"smiles": PALMITIC_ACID_SMILES},
            {"smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O"},  # caffeine
        ]
    )
    chrysin_c = canonicalize_mol_2d(CHRYSIN_SMILES)
    assert chrysin_c is not None
    purged = purge_diffusion_structures(
        raw_df,
        exclude_ik14s={chrysin_c.ik14},
        exclude_smiles=[CHRYSIN_SMILES],
        max_tanimoto=0.70,
    )
    purged_iks = set(purged["metric_ik14"].tolist())
    assert chrysin_c.ik14 not in purged_iks
    assert len(purged_iks) == 2

    # Tiny prepared dataset + frozen WorldModel training.
    mols_specs = [
        (CHRYSIN_SMILES, "enveda-np-examples", 2, "[M+H]+"),
        ("O=C(O)c1ccco1", "enveda-180", 2, "[M+H]+"),
        ("O=C(O)c1cccs1", "enveda-180", 2, "[M+H]+"),
        ("O=C(O)c1cccnc1", "enveda-180", 2, "[M+H]+"),
        ("Cn1c(=O)c2c(ncn2C)n(C)c1=O", "riken", 3, "[M+H]+"),
        (PALMITIC_ACID_SMILES, "riken", 2, "[M+H]+"),
        ("O=c1ccc2ccc(O)cc2o1", "riken", 1, "[M+H]+"),
        ("Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1", "riken", 1, "[M+H]+"),
        ("O=C(O)Cc1c[nH]c2ccccc12", "riken", 1, "[M+H]+"),
        ("O=C1c2ccccc2C(=O)c2c1ccc(O)c2O", "riken", 1, "[M+H]+"),
    ]
    rows: list[dict[str, Any]] = []
    for m_i, (smi, lib, n_spec, add) in enumerate(mols_specs):
        canon = canonicalize_mol_2d(smi)
        assert canon is not None
        prec = float(neutral_mass_to_precursor_mz(canon.exact_neutral_mass, add))
        for r_i in range(n_spec):
            rows.append(
                {
                    "molecule_id": f"m_{m_i}",
                    "spectrum_id": f"s_{m_i}_{r_i}",
                    "ms2_mzs": [110.0, 153.02, prec],
                    "ms2_normalized_intensities": [0.3, 0.5, 0.2],
                    "base_peak_intensity": 5000.0,
                    "adduct": add,
                    "ionization_mode": "positive",
                    "instrument_type": "Bruker timsTOF",
                    "precursor_mz": prec,
                    "collision_energy_ev": [20.0],
                    "collision_energy_orig": "20",
                    "collision_energy_orig_units": "eV",
                    "normalized_smiles": smi,
                    "ingest_lib": lib,
                    "precursor_error_ppm": 2.0,
                }
            )
    raw_pq = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(raw_pq, index=False)

    prep_dir = tmp_path / "prepared"
    run_prepare_data(
        input_parquet=raw_pq,
        out_dir=prep_dir,
        curation_cfg=CurationConfig(),
        splits_cfg=Splits3TierConfig(val_class2_target=2, lockbox_np_target=1),
        seed=42,
        build_lmdb=True,
        k_max=128,
    )

    wm_dir = tmp_path / "wm_stage_a"
    wm_cfg = load_config(
        task_config_path=CONFIGS_DIR / "models" / "world_model_stage_a.yaml",
        base_config_path=CONFIGS_DIR / "base.yaml",
        overrides=[
            "model.d_model=64",
            "model.n_heads=4",
            "model.d_pair=16",
            "model.n_spec_layers=2",
            "model.d_ff_spec=128",
            "model.pair_update_layers=[0]",
            "model.adaln_rank=16",
            "model.num_slots_kq=2",
            "model.d_ff_comp=128",
            "model.n_set_layers=2",
            "model.d_ff_set=128",
            "model.n_graph_layers=2",
            "model.d_ff_graph=128",
            "model.d_edge_graph=16",
            "model.n_fwd_layers=2",
            "model.d_ff_fwd=128",
            "model.adaln_rank_fwd=16",
            "model.xspec_hidden=64",
            "train.epochs=1",
            "train.batch_size_mol=4",
            "train.precision=fp32",
            "train.compile_model=false",
            "train.k_max=128",
            "train.v_max=32",
            "train.e_max=64",
        ],
        config_cls=WorldModelTaskConfig,
    )
    run_train_world_model(prep_dir, wm_dir, task_cfg=wm_cfg, resume="none", device_str="cpu")
    wm_ckpt = wm_dir / "best.pt"
    wm_sha_before = hashlib.sha256(wm_ckpt.read_bytes()).hexdigest()

    diff_pre_dir = tmp_path / "diff_pretrain"
    rc_pre = cli.main(
        [
            "train-diffusion",
            "--config",
            str(CONFIGS_DIR / "models" / "safe_diffusion_pretrain.yaml"),
            "--data-dir",
            str(prep_dir),
            "--out",
            str(diff_pre_dir),
            "--resume",
            "none",
            "--device",
            "cpu",
            "--override",
            "model.d_model=48",
            "model.n_heads=4",
            "model.n_layers=2",
            "model.d_ff=96",
            "model.adaln_rank=24",
            "model.d_mol=64",
            "model.max_seq_len=96",
            "train.epochs=1",
            "train.batch_size=4",
            "train.precision=fp32",
            "train.sample_steps=4",
            "train.val_eval_molecules=2",
            "train.val_samples_per_mol=1",
        ]
    )
    assert rc_pre == 0
    assert (diff_pre_dir / "best.pt").is_file()
    assert (diff_pre_dir / "safe_vocab.json").is_file()

    diff_align_dir = tmp_path / "diff_align"
    rc_align = cli.main(
        [
            "train-diffusion",
            "--config",
            str(CONFIGS_DIR / "models" / "safe_diffusion_align.yaml"),
            "--world-model-config",
            str(CONFIGS_DIR / "models" / "world_model_stage_a.yaml"),
            "--world-model-ckpt",
            str(wm_ckpt),
            "--world-model-override",
            "model.d_model=64",
            "model.n_heads=4",
            "model.d_pair=16",
            "model.n_spec_layers=2",
            "model.d_ff_spec=128",
            "model.pair_update_layers=[0]",
            "model.adaln_rank=16",
            "model.num_slots_kq=2",
            "model.d_ff_comp=128",
            "model.n_set_layers=2",
            "model.d_ff_set=128",
            "model.n_graph_layers=2",
            "model.d_ff_graph=128",
            "model.d_edge_graph=16",
            "model.n_fwd_layers=2",
            "model.d_ff_fwd=128",
            "model.adaln_rank_fwd=16",
            "model.xspec_hidden=64",
            "--data-dir",
            str(prep_dir),
            "--out",
            str(diff_align_dir),
            "--init-ckpt",
            str(diff_pre_dir / "best.pt"),
            "--resume",
            "none",
            "--device",
            "cpu",
            "--override",
            "model.d_model=48",
            "model.n_heads=4",
            "model.n_layers=2",
            "model.d_ff=96",
            "model.adaln_rank=24",
            "model.d_mol=64",
            "model.max_seq_len=96",
            "train.epochs=1",
            "train.batch_size=4",
            "train.precision=fp32",
            "train.sample_steps=4",
            "train.val_eval_molecules=2",
            "train.val_samples_per_mol=1",
        ]
    )
    assert rc_align == 0
    assert hashlib.sha256(wm_ckpt.read_bytes()).hexdigest() == wm_sha_before
    assert (diff_align_dir / "best.pt").is_file()
    assert (diff_align_dir / "safe_diffusion_best.safetensors").is_file()
    summary_raw = (diff_align_dir / "diffusion_summary.json").read_text(encoding="utf-8")
    diff_summary = json.loads(summary_raw)
    assert diff_summary["stage"] == "align"
    assert diff_summary["epochs_completed"] == 1
    assert "yield_gate" in diff_summary

    # Verify SafeDiffusionSampler integrates into Torch-free EngineCGenerator.
    loaded_cfg = SafeDiffusionConfig.model_validate(
        torch.load(diff_align_dir / "best.pt", map_location="cpu", weights_only=False)[
            "model_config"
        ]
    )
    dec = SafeDiffusionDecoder(loaded_cfg)
    dec.load_state_dict(
        torch.load(diff_align_dir / "best.pt", map_location="cpu", weights_only=False)[
            "model_state_dict"
        ],
        strict=True,
    )
    sampler = SafeDiffusionSampler(dec, sample_steps=4)
    gen = EngineCGenerator(AnalogEditsConfig(c2_samples_per_formula=2))
    cands = gen.generate_candidates(
        seeds=[CHRYSIN_SMILES],
        target_formulas=["C15H10O5"],
        neutral_mass=270.0528,
        z_mol=np.zeros((64,), dtype=np.float32),
        fp_logits=np.zeros((FP_TOTAL_BITS,), dtype=np.float32),
        c2_sampler=sampler,
    )
    assert any(c.route_source == "engine_c1" for c in cands)


