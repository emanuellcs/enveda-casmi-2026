"""Tests for Numba bitset subformula basis H(G), physics masks, coverage, and latency."""

from __future__ import annotations

import time

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rdkit import Chem

from specworld.chemistry.adducts import ATOMIC_MASSES, TEST_ADDUCT_SPECS, get_adduct_spec
from specworld.chemistry.graph_features import canonicalize_mol_ordered
from specworld.chemistry.subformula_basis import (
    DELTA_H_VALUES,
    HEAVY_ELEMENTS,
    MAX_REPS_PER_SLOT,
    NUM_DELTA_H,
    NUM_HEAVY_ELEMENTS,
    SLOT_META_DIM,
    build_subformula_basis,
    compute_basis_spectrum_coverage,
    compute_ion_grid_and_mask,
    compute_rdbe_neutral,
)

CHRYSIN_SMILES = "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12"
RUTIN_SMILES = (
    "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
)
ADAMANTANE_SMILES = "C1C2CC3CC1CC(C2)C3"
CHOLESTEROL_SMILES = "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C"
CAFFEINE_SMILES = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"

# 83-heavy-atom diacetylated glycosylated saponin testing upper uint64 half (atoms 64..82).
SAPONIN_84_SMILES = (
    "CC1(C)CCC2(C(=O)OC3OC(CO)C(OC4OC(COC(=O)C)C(O)C(O)C4O)C(O)C3O)CCC3(C)C(CCC4C3(C)"
    "CCC3C4(C)CCC(OC4OC(CO)C(O)C(O)C4OC4OC(COC(=O)C)C(O)C(O)C4O)C3(C)C)C2C1"
)

OCTADECANOL_SMILES = "CCCCCCCCCCCCCCCCCCO"
STEARIC_ACID_SMILES = "CCCCCCCCCCCCCCCCCC(=O)O"
CETYL_PALMITATE_SMILES = "CCCCCCCCCCCCCCCC(=O)OCCCCCCCCCCCCCCCC"

SAMPLE_NP_SMILES: tuple[str, ...] = (
    CHRYSIN_SMILES,
    RUTIN_SMILES,
    CHOLESTEROL_SMILES,
    CAFFEINE_SMILES,
    OCTADECANOL_SMILES,
    STEARIC_ACID_SMILES,
    CETYL_PALMITATE_SMILES,
    "O=C(O)c1ccccc1OC(=O)C",
    "COc1cc(C=CC(=O)O)ccc1O",
    "CC(=O)Nc1ccc(O)cc1",
    "O=C1OC2C(O)C(O)OC2C1",
    "CC1(C)C2CCC1(C)C(=O)C2",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "Nc1ncnc2c1ncn2C1OC(COP(=O)(O)O)C(O)C1O",
    "O=c1ccc2ccc(O)cc2o1",
    "COc1ccc(-c2coc3cc(O)cc(O)c3c2=O)cc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)CC(N)C(=O)O",
    "c1ccc2c(c1)ccc1ccccc21",
    "O=C(OCC1OC(Oc2ccc(O)cc2)C(O)C(O)C1O)c1ccc(O)cc1",
)


def _grid_elem_counts_for_cell(
    basis_heavy: np.ndarray,
    h_val: int,
    adduct_name: str,
    q: int,
) -> np.ndarray:
    spec = get_adduct_spec(adduct_name)
    assert spec is not None
    vec = np.zeros((14,), dtype=np.int32)
    vec[:NUM_HEAVY_ELEMENTS] = basis_heavy
    vec[11] = h_val
    if q == 0:
        vec[11] += 1 if spec.charge > 0 else -1
    else:
        for elem, cnt in spec.q1_element_delta.items():
            if elem == "H":
                vec[11] += cnt
            elif elem == "Na":
                vec[12] += cnt
            elif elem == "K":
                vec[13] += cnt
            else:
                vec[HEAVY_ELEMENTS.index(elem)] += cnt
    return vec


@given(
    mol_idx=st.integers(min_value=0, max_value=5),
    adduct_idx=st.integers(min_value=0, max_value=len(TEST_ADDUCT_SPECS) - 1),
)
@settings(max_examples=25, deadline=None)
def test_property_element_conservation_and_mass_bounds(
    mol_idx: int,
    adduct_idx: int,
) -> None:
    """Property check: 0 <= E_ion <= E_prec, m/z bounds, and M+delta_H(+1) masking."""
    smiles = SAMPLE_NP_SMILES[mol_idx]
    spec = TEST_ADDUCT_SPECS[adduct_idx]
    basis = build_subformula_basis(smiles)
    grid = compute_ion_grid_and_mask(basis, adduct=spec.canonical_name)

    assert grid.exact_mzs.shape == (basis.num_slots, NUM_DELTA_H, 2)
    assert grid.valid_mask.shape == (basis.num_slots, NUM_DELTA_H, 2)
    assert grid.ion_formula_ids.shape == (basis.num_slots, NUM_DELTA_H, 2)

    parent_vec = np.zeros((14,), dtype=np.int32)
    parent_vec[:NUM_HEAVY_ELEMENTS] = basis.parent_heavy_counts
    parent_vec[11] = basis.parent_h_count
    prec_vec = parent_vec.copy()
    for elem, cnt in spec.precursor_element_delta.items():
        if elem == "H":
            prec_vec[11] += cnt
        elif elem == "Na":
            prec_vec[12] += cnt
        elif elem == "K":
            prec_vec[13] += cnt
        else:
            prec_vec[HEAVY_ELEMENTS.index(elem)] += cnt

    if np.any(prec_vec < 0):
        assert not np.any(grid.valid_mask)
        return

    # Intact parent with delta_H == +1 at q == 0 must always violate H <= H_prec.
    dh_p1_idx = int(np.where(DELTA_H_VALUES == 1)[0][0])
    intact_mask = (
        (basis.slot_tier == 0) & (basis.slot_nl_id == 0) & (~basis.slot_is_adduct_ion)
    )
    assert int(intact_mask.sum()) == 1
    intact_slot = int(np.where(intact_mask)[0][0])
    assert not grid.valid_mask[intact_slot, dh_p1_idx, 0]

    heavy_mass_arr = np.array([ATOMIC_MASSES[e] for e in HEAVY_ELEMENTS], dtype=np.float64)
    m_h = ATOMIC_MASSES["H"]
    m_na = ATOMIC_MASSES["Na"]
    m_k = ATOMIC_MASSES["K"]
    e_mass = 0.000548579909065

    valid_coords = np.argwhere(grid.valid_mask)
    for k, d_i, q in valid_coords:
        h_frag = int(basis.slot_h_anchor[k]) + int(DELTA_H_VALUES[d_i])
        ion_vec = _grid_elem_counts_for_cell(
            basis.slot_heavy_counts[k], h_frag, spec.canonical_name, int(q)
        )
        assert np.all(ion_vec >= 0)
        assert np.all(ion_vec <= prec_vec)
        calc_mass = (
            float(ion_vec[:NUM_HEAVY_ELEMENTS].astype(np.float64) @ heavy_mass_arr)
            + float(ion_vec[11]) * m_h
            + float(ion_vec[12]) * m_na
            + float(ion_vec[13]) * m_k
            + (-e_mass if spec.charge > 0 else e_mass)
        )
        assert grid.exact_mzs[k, d_i, q] == pytest.approx(calc_mass, abs=1e-6)
        assert 20.0 <= grid.exact_mzs[k, d_i, q] <= grid.precursor_mz + 2.0


def test_polycyclic_glycoside_saponin_and_chrysin_coverage() -> None:
    """Verify Chrysin <3 mDa Fig 1 peaks, Rutin Tier 2C, Adamantane, Cholesterol, >=80 atoms."""
    chrysin = build_subformula_basis(CHRYSIN_SMILES)
    fig1_mzs = np.array([77.0402, 101.0400, 119.0495, 143.0493, 165.0696, 253.0499])
    fig1_ints = np.array([0.26, 0.62, 1.00, 0.99, 0.19, 0.06])
    cov, matched, total, errs = compute_basis_spectrum_coverage(
        chrysin, "[M-H]-", fig1_mzs, fig1_ints, ppm_tol=15.0, min_da_tol=0.003
    )
    assert total == 6
    assert matched == 6
    assert cov == pytest.approx(1.0)
    assert float(errs.max()) < 0.003

    # Rutin must engage hierarchical Tier 2C (tier == 4) aglycone/cross-ring cuts.
    rutin = build_subformula_basis(RUTIN_SMILES)
    assert rutin.basis_slot_meta.shape == (rutin.num_slots, SLOT_META_DIM)
    assert np.all(np.isfinite(rutin.basis_slot_meta))
    assert np.any(rutin.slot_tier == 4)

    # Adamantane has 0 bridges and every Tier 2A cut cleanly separates a 2-bond boundary.
    adam = build_subformula_basis(ADAMANTANE_SMILES)
    assert not np.any(adam.slot_tier == 1)
    tier2a_slots = np.where(adam.slot_tier == 2)[0]
    assert tier2a_slots.size > 0
    for k in tier2a_slots:
        assert adam.basis_rep_valid[k, 0]
        assert 0 < int(adam.basis_atom_masks[k, 0].sum()) < adam.num_atoms
        assert int(adam.basis_bond_masks[k, 0].sum()) == 2

    # Cholesterol dehydrated adduct passes [M-H2O+H]+ and fails [M-2H2O+H]+; checks collision ID.
    chol = build_subformula_basis(CHOLESTEROL_SMILES)
    grid_1h2o = compute_ion_grid_and_mask(chol, "[M-H2O+H]+")
    zero_dh = int(np.where(DELTA_H_VALUES == 0)[0][0])
    intact_idx = int(
        np.where((chol.slot_tier == 0) & (chol.slot_nl_id == 0) & (~chol.slot_is_adduct_ion))[0][0]
    )
    nl_h2o_idx = int(np.where((chol.slot_tier == 0) & (chol.slot_nl_id == 1))[0][0])
    assert grid_1h2o.valid_mask[intact_idx, zero_dh, 1]
    assert grid_1h2o.valid_mask[nl_h2o_idx, zero_dh, 0]
    assert not grid_1h2o.valid_mask[intact_idx, zero_dh, 0]
    assert (
        grid_1h2o.ion_formula_ids[intact_idx, zero_dh, 1]
        == grid_1h2o.ion_formula_ids[nl_h2o_idx, zero_dh, 0]
        >= 0
    )

    grid_2h2o = compute_ion_grid_and_mask(chol, "[M-2H2O+H]+")
    assert grid_2h2o.num_unique_ion_formulas == 0

    # >= 80-atom saponin tests upper uint64 bitset word (atom indices >= 64).
    saponin = build_subformula_basis(SAPONIN_84_SMILES)
    assert saponin.num_atoms >= 80
    assert saponin.basis_atom_masks.shape == (
        saponin.num_slots,
        MAX_REPS_PER_SLOT,
        saponin.num_atoms,
    )
    assert np.any(saponin.basis_atom_masks[:, :, 64:])


def test_saturated_lipids_and_carrier_ion_slots() -> None:
    """Verify saturated lipids on [M+Na]+/[M+K]+/[M+NH4]+ and adduct-ion slots."""
    lipids = (OCTADECANOL_SMILES, STEARIC_ACID_SMILES, CETYL_PALMITATE_SMILES)
    zero_dh = int(np.where(DELTA_H_VALUES == 0)[0][0])

    for smi in lipids:
        basis = build_subformula_basis(smi)
        intact_idx = int(
            np.where(
                (basis.slot_tier == 0) & (basis.slot_nl_id == 0) & (~basis.slot_is_adduct_ion)
            )[0][0]
        )
        adduct_slot_idx = int(np.where(basis.slot_is_adduct_ion)[0][0])

        for adduct_name in ("[M+Na]+", "[M+K]+", "[M+NH4]+"):
            grid = compute_ion_grid_and_mask(basis, adduct_name)
            assert grid.valid_mask[intact_idx, zero_dh, 1], f"{smi} failed {adduct_name}"
            # Verify cleaved alkyl/acyl slots pass neutral-composition RDBE >= -1.0 mask.
            cleaved_valid = grid.valid_mask[basis.slot_tier > 0]
            assert bool(np.any(cleaved_valid))
            if adduct_name in ("[M+Na]+", "[M+K]+"):
                assert grid.valid_mask[adduct_slot_idx, zero_dh, 1]

    # Verify negative carrier adduct-ion slots HCOO- (44.9982) and Cl- (34.9694).
    chrysin = build_subformula_basis(CHRYSIN_SMILES)
    adduct_idx = int(np.where(chrysin.slot_is_adduct_ion)[0][0])
    grid_fa = compute_ion_grid_and_mask(chrysin, "[M+CH2O2-H]-")
    assert grid_fa.valid_mask[adduct_idx, zero_dh, 1]
    assert grid_fa.exact_mzs[adduct_idx, zero_dh, 1] == pytest.approx(44.99820285, abs=1e-6)

    grid_cl = compute_ion_grid_and_mask(chrysin, "[M+Cl]-")
    assert grid_cl.valid_mask[adduct_idx, zero_dh, 1]
    assert grid_cl.exact_mzs[adduct_idx, zero_dh, 1] == pytest.approx(34.96940126, abs=1e-6)

    # Sanity check compute_rdbe_neutral directly on saturated alcohol C18H38O == 0.0.
    octa_basis = build_subformula_basis(OCTADECANOL_SMILES)
    assert float(
        compute_rdbe_neutral(octa_basis.parent_heavy_counts, octa_basis.parent_h_count)
    ) == pytest.approx(0.0)


def test_smiles_permutation_invariance_and_numba_latency() -> None:
    """Verify exact atom-permutation invariance and < 1.5 ms/mol CPU latency."""
    for smi in (CHRYSIN_SMILES, RUTIN_SMILES, CHOLESTEROL_SMILES):
        ref = build_subformula_basis(smi)
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        for _ in range(5):
            rand_smi = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
            alt = build_subformula_basis(rand_smi)
            assert np.array_equal(ref.slot_heavy_counts, alt.slot_heavy_counts)
            assert np.array_equal(ref.slot_h_anchor, alt.slot_h_anchor)
            assert np.array_equal(ref.slot_tier, alt.slot_tier)
            assert np.array_equal(ref.slot_num_cuts, alt.slot_num_cuts)
            assert np.array_equal(ref.slot_nl_id, alt.slot_nl_id)
            assert np.array_equal(ref.basis_atom_masks, alt.basis_atom_masks)
            assert np.array_equal(ref.basis_bond_masks, alt.basis_bond_masks)
            assert np.array_equal(ref.basis_slot_meta, alt.basis_slot_meta)

    # Atom index renumbering with canonicalize=False must still preserve slot table order.
    _, ordered_chrysin = canonicalize_mol_ordered(CHRYSIN_SMILES)
    rng = np.random.default_rng(7)
    perm = rng.permutation(ordered_chrysin.GetNumAtoms()).tolist()
    renum_mol = Chem.RenumberAtoms(ordered_chrysin, perm)
    b_canon = build_subformula_basis(ordered_chrysin, canonicalize=False)
    b_renum = build_subformula_basis(renum_mol, canonicalize=False)
    assert np.array_equal(b_canon.slot_heavy_counts, b_renum.slot_heavy_counts)
    assert np.array_equal(b_canon.slot_h_anchor, b_renum.slot_h_anchor)
    assert np.array_equal(b_canon.slot_tier, b_renum.slot_tier)
    assert np.array_equal(b_canon.slot_nl_id, b_renum.slot_nl_id)

    # Pre-parse 20 diverse canonical natural-product Mols and benchmark after 1 warmup call.
    mols = [canonicalize_mol_ordered(s)[1] for s in SAMPLE_NP_SMILES]
    _ = build_subformula_basis(mols[0], canonicalize=False)

    times_ms: list[float] = []
    for _ in range(3):
        for m in mols:
            t0 = time.perf_counter()
            _ = build_subformula_basis(m, canonicalize=False)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(times_ms))
    mean_ms = float(np.mean(times_ms))
    assert median_ms < 1.5, f"Median latency too slow: {median_ms:.3f} ms"
    assert mean_ms < 1.5, f"Mean latency too slow: {mean_ms:.3f} ms"
