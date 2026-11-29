"""Official MRR@25 evaluation metric and Kaggle submission schema validator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from specworld.chemistry.canonicalize import (
    canonicalize_smiles_to_ik14,
    heavy_atom_composition,
)


class SubmissionValidationError(Exception):
    """Raised when a submission DataFrame violates Kaggle format constraints."""


class SolutionValidationError(Exception):
    """Raised when a ground-truth solution DataFrame contains invalid SMILES."""


def validate_submission_df(
    submission: pd.DataFrame,
    expected_molecule_ids: Sequence[str] | None = None,
    max_rank: int = 25,
) -> dict[str, list[str]]:
    """Validate submission format and return parsed candidate lists per molecule_id."""
    if not isinstance(max_rank, (int, np.integer)) or int(max_rank) < 1:
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")

    required = ["molecule_id", "smiles"]
    if not all(col in submission.columns for col in required):
        raise SubmissionValidationError(f"Missing required columns: {required}")
    if len(submission) == 0:
        raise SubmissionValidationError("Submission is empty")
    if submission[required].isna().any().any():
        raise SubmissionValidationError("NaN in required columns")
    if submission["molecule_id"].duplicated().any():
        raise SubmissionValidationError("Each molecule_id must appear exactly once")

    if expected_molecule_ids is not None:
        expected_set = set(expected_molecule_ids)
        actual_ids = [str(m) for m in submission["molecule_id"]]
        if len(actual_ids) != len(expected_molecule_ids) or set(actual_ids) != expected_set:
            raise SubmissionValidationError(
                "Submission molecule_id set does not match expected molecule IDs"
            )

    guesses_by_molecule: dict[str, list[str]] = {}
    for molecule_id, raw_guesses in zip(
        submission["molecule_id"], submission["smiles"], strict=True
    ):
        mol_key = str(molecule_id)
        parsed = [candidate.strip() for candidate in str(raw_guesses).split(";")]
        parsed = [candidate for candidate in parsed if candidate]
        if not parsed:
            raise SubmissionValidationError(f"No guesses for molecule_id {mol_key}")
        if len(parsed) > int(max_rank):
            raise SubmissionValidationError(
                f"At most {int(max_rank)} semicolon-separated guesses per molecule_id, "
                f"got {len(parsed)} for {mol_key}"
            )
        guesses_by_molecule[mol_key] = parsed
    return guesses_by_molecule


def score_mrr_at_k(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    max_rank: int = 25,
) -> float:
    """Compute Mean Reciprocal Rank at max_rank matching the competition scorer."""
    guesses_by_molecule = validate_submission_df(submission, max_rank=max_rank)
    if "molecule_id" not in solution.columns or "smiles" not in solution.columns:
        raise SolutionValidationError("Solution missing required columns: molecule_id, smiles")

    gate_keys = {
        smiles: heavy_atom_composition(smiles)
        for guesses in guesses_by_molecule.values()
        for smiles in guesses
    }

    sol_dict: dict[str, tuple[set[str], set[tuple[tuple[str, int], ...]]]] = {}
    for _, row in solution.iterrows():
        mol_id = str(row["molecule_id"])
        raw_accept = row["smiles"] if isinstance(row["smiles"], str) else ""
        candidates = [s.strip() for s in raw_accept.split(",") if s.strip()]
        if not candidates:
            raise SolutionValidationError(f"Solution has no answer SMILES for molecule_id {mol_id}")
        accept_ik14s = {
            k for k in (canonicalize_smiles_to_ik14(cand) for cand in candidates) if k is not None
        }
        accept_keys = {
            k for k in (heavy_atom_composition(cand) for cand in candidates) if k is not None
        }
        if not accept_ik14s or not accept_keys:
            raise SolutionValidationError(
                f"Solution SMILES for molecule_id {mol_id} could not be parsed: {raw_accept!r}"
            )
        sol_dict[mol_id] = (accept_ik14s, accept_keys)

    canon_cache: dict[str, str | None] = {}

    def _canon(smiles: str) -> str | None:
        if smiles not in canon_cache:
            canon_cache[smiles] = canonicalize_smiles_to_ik14(smiles)
        return canon_cache[smiles]

    scores: list[float] = []
    for mol_id, (acceptable, accept_keys) in sol_dict.items():
        ap = 0.0
        for rank, guess in enumerate(guesses_by_molecule.get(mol_id, []), 1):
            if gate_keys.get(guess) not in accept_keys:
                continue
            if _canon(guess) in acceptable:
                ap = 1.0 / rank
                break
        scores.append(ap)

    return float(np.mean(scores)) if scores else 0.0


def format_submission_df(
    predictions: Mapping[str, Sequence[str]],
    molecule_ids: Sequence[str],
    max_rank: int = 25,
    fallback_smiles: str = "CCO",
) -> pd.DataFrame:
    """Deduplicate ranked SMILES per molecule on InChIKey14 and validate output."""
    if canonicalize_smiles_to_ik14(fallback_smiles) is None:
        raise ValueError(f"Invalid fallback_smiles: {fallback_smiles!r}")

    formatted_rows: list[str] = []
    for mol_id in molecule_ids:
        seen_ik14: set[str] = set()
        valid_guesses: list[str] = []
        for raw in predictions.get(mol_id, ()):
            if not isinstance(raw, str):
                continue
            cleaned = raw.strip()
            if not cleaned or ";" in cleaned:
                continue
            ik14 = canonicalize_smiles_to_ik14(cleaned)
            if ik14 is None or ik14 in seen_ik14:
                continue
            seen_ik14.add(ik14)
            valid_guesses.append(cleaned)
            if len(valid_guesses) >= max_rank:
                break
        if not valid_guesses:
            valid_guesses = [fallback_smiles]
        formatted_rows.append(";".join(valid_guesses))

    df = pd.DataFrame({"molecule_id": list(molecule_ids), "smiles": formatted_rows})
    validate_submission_df(df, expected_molecule_ids=molecule_ids, max_rank=max_rank)
    return df
