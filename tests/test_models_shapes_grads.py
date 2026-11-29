"""CPU shape, parameter, physics-mask, pad-poisoning, gradient, and trainer tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import CONFIGS_DIR

from specworld.chemistry.adducts import TEST_ADDUCT_SPECS
from specworld.chemistry.canonicalize import canonicalize_mol_2d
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
    BatchedIonGrid,
    UnifiedWorldModel,
    WorldModelConfig,
    WorldModelTaskConfig,
    compute_batched_ion_grid,
    compute_forward_loss,
    renormalize_physical_probs,
)
from specworld.pipelines import cli
from specworld.pipelines.prepare_data import run_prepare_data
from specworld.pipelines.train_world_model import run_train_world_model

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
