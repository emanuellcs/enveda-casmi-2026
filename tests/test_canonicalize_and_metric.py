"""Tests for RDKit 2026.03.3 canonicalization, tautomer regression, and MRR@25 scoring."""

from __future__ import annotations

import pandas as pd
import pytest
import rdkit

from specworld.chemistry.canonicalize import (
    canonicalize_mol_2d,
    canonicalize_smiles_to_ik14,
    deduplicate_candidates_by_ik14,
    heavy_atom_composition,
    standardize_external_smiles,
)
from specworld.chemistry.submission import (
    SolutionValidationError,
    SubmissionValidationError,
    format_submission_df,
    score_mrr_at_k,
    validate_submission_df,
)


def test_rdkit_exact_version() -> None:
    """Confirm canonicalizer runs against pinned RDKit 2026.03.3."""
    assert rdkit.__version__ == "2026.03.3"


def test_official_stereo_tautomer_regression_case() -> None:
    """Verify stereochemistry is stripped before tautomer canonicalization."""
    achiral = "C=C(C)C1CCC2CCC(=O)C=C2C1"
    chiral = "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"

    ik_achiral = canonicalize_smiles_to_ik14(achiral)
    ik_chiral = canonicalize_smiles_to_ik14(chiral)
    assert ik_achiral is not None
    assert ik_achiral == ik_chiral == "UMCVTKGFWFSNGJ"

    sol = pd.DataFrame({"molecule_id": ["m_1"], "smiles": [achiral]})
    sub = pd.DataFrame({"molecule_id": ["m_1"], "smiles": [chiral]})
    assert score_mrr_at_k(sol, sub) == pytest.approx(1.0)


def test_glucose_stereoisomer_invariance() -> None:
    """Verify glucose stereoisomers reduce to identical InChIKey14."""
    chiral_glucose = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
    flat_glucose = "OCC1OC(O)C(O)C(O)C1O"
    assert canonicalize_smiles_to_ik14(chiral_glucose) == "WQZGKKKJIJFFOK"
    assert canonicalize_smiles_to_ik14(flat_glucose) == "WQZGKKKJIJFFOK"


def test_zwitterion_and_neutral_protomer_gate_match() -> None:
    """Verify heavy-atom gate allows zwitterions and neutral protomers to match."""
    zwitterion = "C[C@H]([NH3+])C(=O)[O-]"
    neutral = "CC(N)C(=O)O"
    assert heavy_atom_composition(zwitterion) == heavy_atom_composition(neutral)
    assert canonicalize_smiles_to_ik14(zwitterion) == canonicalize_smiles_to_ik14(neutral)

    sol = pd.DataFrame({"molecule_id": ["m_ala"], "smiles": [zwitterion]})
    sub = pd.DataFrame({"molecule_id": ["m_ala"], "smiles": [neutral]})
    assert score_mrr_at_k(sol, sub) == pytest.approx(1.0)


def test_canonicalize_mol_2d_and_external_standardizer() -> None:
    """Verify salt stripping and quaternary nitrogen preservation."""
    salted = standardize_external_smiles("CCO.[Na+].[Cl-]")
    assert salted is not None
    assert salted.canonical_smiles == "CCO"
    assert salted.molecular_formula == "C2H6O"
    assert salted.exact_neutral_mass == pytest.approx(46.0418648, abs=1e-6)

    betaine = standardize_external_smiles("C[N+](C)(C)CC(=O)[O-]")
    assert betaine is not None
    assert "[N+]" in betaine.canonical_smiles

    canon = canonicalize_mol_2d("INVALID_SMILES")
    assert canon is None
    assert canonicalize_smiles_to_ik14("not a molecule") is None


def test_deduplicate_candidates_by_ik14() -> None:
    """Verify InChIKey14 deduplication retains highest-scoring unique skeletons."""
    cands = [
        ("C[C@H](N)C(=O)O", 0.9),
        ("BAD_SMILES", 0.95),
        ("CC(N)C(=O)O", 0.8),
        ("CCO", 0.5),
    ]
    dedup = deduplicate_candidates_by_ik14(cands, max_items=25)
    assert len(dedup) == 2
    assert dedup[0][0] == "C[C@H](N)C(=O)O"
    assert dedup[0][2] == pytest.approx(0.9)
    assert dedup[1][0] == "CCO"


def test_score_mrr_at_k_and_validation_errors() -> None:
    """Verify MRR@25 math, repeated guess behavior, and error conditions."""
    solution = pd.DataFrame(
        {
            "molecule_id": ["m_1", "m_2", "m_3"],
            "smiles": ["CCO", "c1ccccc1", "CC(=O)O,CC(=O)[O-]"],
        }
    )
    submission = pd.DataFrame(
        {
            "molecule_id": ["m_1", "m_2", "m_3"],
            "smiles": ["CCO;CC(=O)O", "CC(=O)O;c1ccccc1;c1ccccc1", "CCC;CC(=O)O"],
        }
    )
    assert score_mrr_at_k(solution, submission) == pytest.approx((1.0 + 0.5 + 0.5) / 3.0)

    with pytest.raises(SubmissionValidationError):
        validate_submission_df(pd.DataFrame({"molecule_id": ["m_1"]}))

    with pytest.raises(SubmissionValidationError):
        validate_submission_df(pd.DataFrame({"molecule_id": [], "smiles": []}))

    with pytest.raises(SubmissionValidationError):
        validate_submission_df(
            pd.DataFrame({"molecule_id": ["m_1", "m_1"], "smiles": ["CCO", "CCO"]})
        )

    with pytest.raises(SubmissionValidationError):
        validate_submission_df(
            pd.DataFrame({"molecule_id": ["m_1"], "smiles": [None]})
        )

    with pytest.raises(SubmissionValidationError):
        validate_submission_df(
            pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["CCO;CCC;c1ccccc1"]}),
            max_rank=2,
        )

    with pytest.raises(SolutionValidationError):
        score_mrr_at_k(
            pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["not_a_mol"]}),
            pd.DataFrame({"molecule_id": ["m_1"], "smiles": ["CCO"]}),
        )


def test_format_submission_df_dedup_and_fallback() -> None:
    """Verify submission formatting deduplicates skeletons and falls back safely."""
    df = format_submission_df(
        predictions={
            "m_1": ["BAD", "C[C@H](N)C(=O)O", "CC(N)C(=O)O", "c1ccccc1"],
            "m_2": ["INVALID_ONLY", "CCO;CCC"],
        },
        molecule_ids=["m_1", "m_2"],
        max_rank=25,
        fallback_smiles="CCO",
    )
    assert list(df["molecule_id"]) == ["m_1", "m_2"]
    assert df.loc[0, "smiles"] == "C[C@H](N)C(=O)O;c1ccccc1"
    assert df.loc[1, "smiles"] == "CCO"
