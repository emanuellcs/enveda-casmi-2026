"""Tests for 4096-bit block fingerprints, Bayesian LLR, and 2D molecular graph features."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from specworld.chemistry.fingerprints import (
    FP_BLOCKS,
    FP_PACKED_BYTES,
    FP_TOTAL_BITS,
    MACCS_SLICE,
    MORGAN_R2_SLICE,
    MORGAN_R3_SLICE,
    RDKIT_PATH_SLICE,
    block_weighted_llr_scores,
    calibrate_fp_probs,
    compute_fingerprint_4096,
    compute_morgan_2048_bits,
    pack_fingerprint,
    select_top_mi_bits,
    subset_llr_scores,
    tanimoto_similarity_bits,
    unpack_fingerprint,
)
from specworld.chemistry.graph_features import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    SPD_MAX,
    canonicalize_mol_ordered,
    featurize_molecular_graph,
)

CHRYSIN_SMILES = "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12"
RUTIN_SMILES = (
    "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
)


def test_fingerprint_4096_layout_packing_and_invariance() -> None:
    """Verify exact 4096-bit slice layout, 512-byte packing, and canonical invariance."""
    assert MORGAN_R2_SLICE == slice(0, 1024)
    assert MORGAN_R3_SLICE == slice(1024, 3072)
    assert MACCS_SLICE == slice(3072, 3239)
    assert RDKIT_PATH_SLICE == slice(3239, 4096)
    assert sum(slc.stop - slc.start for _, slc in FP_BLOCKS) == FP_TOTAL_BITS

    fp1 = compute_fingerprint_4096(CHRYSIN_SMILES)
    assert fp1.shape == (FP_TOTAL_BITS,)
    assert fp1.dtype == np.uint8
    assert np.all((fp1 == 0) | (fp1 == 1))
    # All four blocks should have active bits on Chrysin.
    for name, slc in FP_BLOCKS:
        assert int(fp1[slc].sum()) > 0, f"Empty block {name}"

    # Official stereo/tautomer regression pair must yield bit-for-bit identical fingerprints.
    fp_a = compute_fingerprint_4096("C=C(C)C1CCC2CCC(=O)C=C2C1")
    fp_b = compute_fingerprint_4096("C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1")
    assert np.array_equal(fp_a, fp_b)

    # Atom-order permutation invariance from alternative SMILES string.
    mol_chrysin = Chem.MolFromSmiles(CHRYSIN_SMILES)
    assert mol_chrysin is not None
    alt_chrysin = Chem.MolToSmiles(mol_chrysin, doRandom=True, canonical=False)
    assert np.array_equal(fp1, compute_fingerprint_4096(alt_chrysin))

    packed_1d = pack_fingerprint(fp1)
    assert packed_1d.shape == (FP_PACKED_BYTES,)
    assert packed_1d.dtype == np.uint8
    assert np.array_equal(unpack_fingerprint(packed_1d), fp1)

    batch = np.stack([fp1, fp_a], axis=0)
    packed_2d = pack_fingerprint(batch)
    assert packed_2d.shape == (2, FP_PACKED_BYTES)
    assert np.array_equal(unpack_fingerprint(packed_2d), batch)


def test_llr_calibration_mi_selection_and_tanimoto() -> None:
    """Verify calibration clamping, block LLR math, top-k MI selection, and Tanimoto."""
    raw_logits = np.array([-100.0, 0.0, 100.0], dtype=np.float32)
    cal = calibrate_fp_probs(raw_logits, temperatures=2.0, clamp_eps=0.01)
    assert cal.dtype == np.float32
    assert cal[0] == pytest.approx(0.01, abs=1e-6)
    assert cal[1] == pytest.approx(0.50, abs=1e-6)
    assert cal[2] == pytest.approx(0.99, abs=1e-6)

    rng = np.random.default_rng(2026)
    cand = (rng.random((3, FP_TOTAL_BITS)) > 0.7).astype(np.uint8)
    probs = rng.uniform(0.05, 0.95, size=(FP_TOTAL_BITS,))
    priors = rng.uniform(0.05, 0.95, size=(FP_TOTAL_BITS,))
    bw = (1.2, 0.8, 1.5, 0.9)

    vec_scores = block_weighted_llr_scores(cand, probs, priors, block_weights=bw)
    assert vec_scores.shape == (3,)
    for row_idx in range(3):
        naive = 0.0
        for (_, slc), w in zip(FP_BLOCKS, bw, strict=True):
            for bit_idx in range(slc.start, slc.stop):
                if cand[row_idx, bit_idx]:
                    naive += w * np.log(probs[bit_idx] / priors[bit_idx])
                else:
                    naive += w * np.log((1.0 - probs[bit_idx]) / (1.0 - priors[bit_idx]))
        assert vec_scores[row_idx] == pytest.approx(naive, abs=1e-9)

    # Single 1D input parity.
    one_score = block_weighted_llr_scores(cand[0], probs, priors, block_weights=bw)
    assert float(one_score) == pytest.approx(vec_scores[0], abs=1e-9)

    # Top-MI selector must recover planted informative bits when given labels.
    synth_fp = (rng.random((64, FP_TOTAL_BITS)) > 0.5).astype(np.uint8)
    labels = np.arange(64) % 2
    planted = np.array([10, 1500, 3100, 3900], dtype=np.int64)
    for idx in planted:
        synth_fp[:, idx] = labels.astype(np.uint8)
    top_bits = select_top_mi_bits(synth_fp, k=16, labels=labels)
    assert top_bits.shape == (16,)
    assert np.all(top_bits[:-1] < top_bits[1:])
    assert set(planted.tolist()).issubset(set(top_bits.tolist()))

    # Subset LLR over all 4096 bits must match full block-weighted LLR exactly.
    all_idx = np.arange(FP_TOTAL_BITS, dtype=np.int64)
    sub_all = subset_llr_scores(cand, probs, priors, bit_indices=all_idx, block_weights=bw)
    assert np.allclose(sub_all, vec_scores, atol=1e-9)

    m_chrysin = compute_morgan_2048_bits(CHRYSIN_SMILES)
    m_rutin = compute_morgan_2048_bits(RUTIN_SMILES)
    assert m_chrysin.shape == (2048,)
    assert float(tanimoto_similarity_bits(m_chrysin, m_chrysin)) == pytest.approx(1.0)
    sim_cr = float(tanimoto_similarity_bits(m_chrysin, m_rutin))
    assert 0.0 < sim_cr < 1.0
    zeros = np.zeros((2048,), dtype=np.uint8)
    assert float(tanimoto_similarity_bits(zeros, zeros)) == 0.0


def test_graph_features_shapes_symmetry_and_permutation_invariance() -> None:
    """Verify [V,64] / [V,V,16] / [V,V] shapes, cleavage flags, and SMILES order invariance."""
    canon, ordered = canonicalize_mol_ordered(CHRYSIN_SMILES)
    gf = featurize_molecular_graph(CHRYSIN_SMILES)
    assert gf.num_atoms == ordered.GetNumAtoms() == 19
    assert gf.num_bonds == ordered.GetNumBonds() == 21
    assert gf.canonical_smiles == canon.canonical_smiles
    assert gf.ik14 == canon.ik14
    assert gf.node_feats.shape == (19, NODE_FEAT_DIM)
    assert gf.node_feats.dtype == np.float32
    assert np.all(np.isfinite(gf.node_feats))
    assert gf.edge_feats.shape == (19, 19, EDGE_FEAT_DIM)
    assert gf.edge_feats.dtype == np.float32
    assert np.array_equal(gf.edge_feats, np.transpose(gf.edge_feats, (1, 0, 2)))
    assert np.all(np.diagonal(gf.edge_feats, axis1=0, axis2=1) == 0.0)
    assert gf.spd_mat.shape == (19, 19)
    assert gf.spd_mat.dtype == np.int64
    assert np.all(np.diag(gf.spd_mat) == 0)
    assert int(gf.spd_mat.min()) >= 0
    assert int(gf.spd_mat.max()) <= SPD_MAX
    assert gf.bond_index.shape == (21, 2)
    assert gf.bond_feats.shape == (21, EDGE_FEAT_DIM)
    for b_idx in range(gf.num_bonds):
        u, v = int(gf.bond_index[b_idx, 0]), int(gf.bond_index[b_idx, 1])
        assert np.array_equal(gf.edge_feats[u, v], gf.bond_feats[b_idx])
    # Four non-ring bonds: 1 inter-ring phenyl-chromone + 1 carbonyl C=O + 2 phenolic C-OH.
    assert int(np.sum(gf.bond_feats[:, 7] > 0.5)) == 4
    assert int(np.sum(gf.bond_feats[:, 13] > 0.5)) == 0

    # 5 random non-canonical SMILES permutations on Rutin must give identical arrays.
    rutin_ref = featurize_molecular_graph(RUTIN_SMILES)
    rutin_mol = Chem.MolFromSmiles(RUTIN_SMILES)
    assert rutin_mol is not None
    for _ in range(5):
        rand_smi = Chem.MolToSmiles(rutin_mol, doRandom=True, canonical=False)
        rutin_alt = featurize_molecular_graph(rand_smi)
        assert np.array_equal(rutin_ref.node_feats, rutin_alt.node_feats)
        assert np.array_equal(rutin_ref.edge_feats, rutin_alt.edge_feats)
        assert np.array_equal(rutin_ref.spd_mat, rutin_alt.spd_mat)
        assert np.array_equal(rutin_ref.bond_index, rutin_alt.bond_index)

    # Rutin must flag glycosidic cleavage bonds (idx 13), and Aspirin must flag ester (idx 14).
    assert int(np.sum(rutin_ref.bond_feats[:, 13] > 0.5)) >= 2
    aspirin_gf = featurize_molecular_graph("CC(=O)Oc1ccccc1C(=O)O")
    assert int(np.sum(aspirin_gf.bond_feats[:, 14] > 0.5)) >= 1

    # Single-atom edge case must succeed with zero bonds and all-finite tensors.
    methane_gf = featurize_molecular_graph("C")
    assert methane_gf.num_atoms == 1
    assert methane_gf.num_bonds == 0
    assert methane_gf.bond_index.shape == (0, 2)
    assert methane_gf.bond_feats.shape == (0, EDGE_FEAT_DIM)
    assert np.all(np.isfinite(methane_gf.node_feats))
