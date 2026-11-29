"""4096-bit block molecular fingerprints, bit packing, and Bayesian LLR scoring."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from specworld.chemistry.canonicalize import canonicalize_mol_2d

FP_TOTAL_BITS: int = 4096
FP_PACKED_BYTES: int = 512
FP_BITORDER: str = "little"

MORGAN_R2_SLICE: slice = slice(0, 1024)
MORGAN_R3_SLICE: slice = slice(1024, 3072)
MACCS_SLICE: slice = slice(3072, 3239)
RDKIT_PATH_SLICE: slice = slice(3239, 4096)

FP_BLOCKS: tuple[tuple[str, slice], ...] = (
    ("morgan_r2", MORGAN_R2_SLICE),
    ("morgan_r3", MORGAN_R3_SLICE),
    ("maccs", MACCS_SLICE),
    ("rdkit_path", RDKIT_PATH_SLICE),
)

_MORGAN_R2_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=1024,
    includeChirality=False,
)
_MORGAN_R3_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=3,
    fpSize=2048,
    includeChirality=False,
)
_MORGAN_2048_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
    includeChirality=False,
)
_RDKIT_PATH_GEN = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=857)


def _resolve_mol(mol_or_smiles: Chem.Mol | str, canonicalize: bool) -> Chem.Mol:
    if isinstance(mol_or_smiles, str):
        if canonicalize:
            canon = canonicalize_mol_2d(mol_or_smiles)
            if canon is None:
                raise ValueError(f"Invalid SMILES for fingerprint calculation: {mol_or_smiles!r}")
            return canon.mol
        mol = Chem.MolFromSmiles(mol_or_smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for fingerprint calculation: {mol_or_smiles!r}")
        return mol
    if isinstance(mol_or_smiles, Chem.Mol):
        if not canonicalize:
            return mol_or_smiles
        raw_smiles = Chem.MolToSmiles(mol_or_smiles, isomericSmiles=False, canonical=True)
        canon = canonicalize_mol_2d(raw_smiles)
        if canon is None:
            raise ValueError("Failed to canonicalize RDKit Mol for fingerprint calculation")
        return canon.mol
    raise TypeError(f"Expected Chem.Mol or str, got {type(mol_or_smiles).__name__}")


def compute_fingerprint_4096_from_mol(mol: Chem.Mol) -> np.ndarray:
    """Compute exact 4096-bit block vector [Mr2_1024 | Mr3_2048 | MACCS_167 | RDKit_857]."""
    out = np.empty((FP_TOTAL_BITS,), dtype=np.uint8)
    out[MORGAN_R2_SLICE] = _MORGAN_R2_GEN.GetFingerprintAsNumPy(mol)
    out[MORGAN_R3_SLICE] = _MORGAN_R3_GEN.GetFingerprintAsNumPy(mol)

    maccs_buf = np.zeros((167,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs_buf)
    out[MACCS_SLICE] = maccs_buf

    out[RDKIT_PATH_SLICE] = _RDKIT_PATH_GEN.GetFingerprintAsNumPy(mol)
    return out


def compute_fingerprint_4096(
    mol_or_smiles: Chem.Mol | str,
    canonicalize: bool = True,
) -> np.ndarray:
    """Compute 4096-bit block fingerprint with optional 2D tautomer canonicalization."""
    mol = _resolve_mol(mol_or_smiles, canonicalize=canonicalize)
    return compute_fingerprint_4096_from_mol(mol)


def compute_morgan_2048_bits(
    mol_or_smiles: Chem.Mol | str,
    canonicalize: bool = True,
) -> np.ndarray:
    """Compute 2048-bit radius-2 Morgan fingerprint for scaffold/Tanimoto clustering."""
    mol = _resolve_mol(mol_or_smiles, canonicalize=canonicalize)
    bits: np.ndarray = _MORGAN_2048_GEN.GetFingerprintAsNumPy(mol)
    return np.asarray(bits, dtype=np.uint8)


def pack_fingerprint(fp_bits: np.ndarray) -> np.ndarray:
    """Pack 4096-bit fingerprint array into 512 little-endian bytes per row."""
    arr = np.asarray(fp_bits)
    if arr.ndim not in (1, 2) or arr.shape[-1] != FP_TOTAL_BITS:
        raise ValueError(
            f"Expected shape ({FP_TOTAL_BITS},) or (N, {FP_TOTAL_BITS}), got {arr.shape}"
        )
    binary = (arr > 0).astype(np.uint8, copy=False)
    return np.packbits(binary, axis=-1, bitorder="little")


def unpack_fingerprint(packed: np.ndarray) -> np.ndarray:
    """Unpack 512-byte little-endian packed array back into 4096 uint8 bits."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim not in (1, 2) or arr.shape[-1] != FP_PACKED_BYTES:
        raise ValueError(
            f"Expected shape ({FP_PACKED_BYTES},) or (N, {FP_PACKED_BYTES}), got {arr.shape}"
        )
    return np.unpackbits(arr, axis=-1, bitorder="little").astype(np.uint8, copy=False)


def calibrate_fp_probs(
    logits: np.ndarray,
    temperatures: np.ndarray | float = 1.0,
    clamp_eps: float = 0.01,
) -> np.ndarray:
    """Apply temperature scaling, numerically stable sigmoid, and probability clamping."""
    if not (0.0 < clamp_eps < 0.5):
        raise ValueError(f"clamp_eps must lie in (0, 0.5), got {clamp_eps}")
    temp_arr = np.asarray(temperatures, dtype=np.float64)
    if np.any(temp_arr <= 0.0):
        raise ValueError("temperatures must be strictly positive")
    scaled = np.clip(np.asarray(logits, dtype=np.float64) / temp_arr, -60.0, 60.0)
    probs = 1.0 / (1.0 + np.exp(-scaled))
    clamped = np.clip(probs, clamp_eps, 1.0 - clamp_eps)
    return clamped.astype(np.float32)


def _build_block_weight_vector(block_weights: Sequence[float]) -> np.ndarray:
    if len(block_weights) != len(FP_BLOCKS):
        raise ValueError(
            f"Expected {len(FP_BLOCKS)} block weights, got {len(block_weights)}"
        )
    weights = np.empty((FP_TOTAL_BITS,), dtype=np.float64)
    for (_, slc), bw in zip(FP_BLOCKS, block_weights, strict=True):
        weights[slc] = float(bw)
    return weights


def _llr_weights_and_bias(
    pred_probs: np.ndarray,
    bit_priors: np.ndarray,
    weights: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, float]:
    p = np.clip(np.asarray(pred_probs, dtype=np.float64), eps, 1.0 - eps)
    pi = np.clip(np.asarray(bit_priors, dtype=np.float64), eps, 1.0 - eps)
    log_pos = np.log(p) - np.log(pi)
    log_neg = np.log(1.0 - p) - np.log(1.0 - pi)
    bit_coeff = weights * (log_pos - log_neg)
    const_offset = float(np.sum(weights * log_neg))
    return bit_coeff, const_offset


def block_weighted_llr_scores(
    candidate_bits: np.ndarray,
    pred_probs: np.ndarray,
    bit_priors: np.ndarray,
    block_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    eps: float = 1.0e-4,
) -> np.ndarray:
    """Compute exact block-weighted Bayesian log-likelihood ratio over 4096-bit predictions."""
    p_arr = np.asarray(pred_probs, dtype=np.float64)
    pi_arr = np.asarray(bit_priors, dtype=np.float64)
    if p_arr.shape != (FP_TOTAL_BITS,) or pi_arr.shape != (FP_TOTAL_BITS,):
        raise ValueError(
            f"pred_probs and bit_priors must have shape ({FP_TOTAL_BITS},), "
            f"got {p_arr.shape} and {pi_arr.shape}"
        )
    cand = np.asarray(candidate_bits)
    if cand.ndim not in (1, 2) or cand.shape[-1] != FP_TOTAL_BITS:
        raise ValueError(
            f"Expected candidate_bits shape ({FP_TOTAL_BITS},) or (N, {FP_TOTAL_BITS}), "
            f"got {cand.shape}"
        )

    weights = _build_block_weight_vector(block_weights)
    bit_coeff, const_offset = _llr_weights_and_bias(p_arr, pi_arr, weights, eps=eps)
    cand_f = (cand > 0).astype(np.float64, copy=False)
    if cand.ndim == 1:
        return np.asarray(float(cand_f @ bit_coeff + const_offset), dtype=np.float64)
    return np.asarray(cand_f @ bit_coeff + const_offset, dtype=np.float64)


def select_top_mi_bits(
    fp_matrix: np.ndarray,
    k: int = 1024,
    labels: np.ndarray | None = None,
) -> np.ndarray:
    """Select sorted top-k bit indices by mutual information with labels or bit entropy."""
    mat = np.asarray(fp_matrix)
    if mat.ndim != 2 or mat.shape[1] != FP_TOTAL_BITS:
        raise ValueError(
            f"Expected fp_matrix of shape (N, {FP_TOTAL_BITS}), got {mat.shape}"
        )
    n_rows = mat.shape[0]
    if n_rows == 0:
        raise ValueError("fp_matrix must contain at least one row")
    if k < 1 or k > FP_TOTAL_BITS:
        raise ValueError(f"k must satisfy 1 <= k <= {FP_TOTAL_BITS}, got {k}")

    bits = (mat > 0).astype(np.float64, copy=False)
    p1 = np.mean(bits, axis=0)
    p0 = 1.0 - p1

    if labels is None:
        h1 = np.where(p1 > 0.0, p1 * np.log2(np.maximum(p1, 1.0e-30)), 0.0)
        h0 = np.where(p0 > 0.0, p0 * np.log2(np.maximum(p0, 1.0e-30)), 0.0)
        scores = -(h1 + h0)
    else:
        lbl = np.asarray(labels)
        if lbl.ndim != 1 or lbl.shape[0] != n_rows:
            raise ValueError(f"labels must have shape ({n_rows},), got {lbl.shape}")
        _, inv = np.unique(lbl, return_inverse=True)
        n_classes = int(inv.max()) + 1
        one_hot = np.zeros((n_rows, n_classes), dtype=np.float64)
        one_hot[np.arange(n_rows), inv] = 1.0

        p_y = np.sum(one_hot, axis=0) / float(n_rows)
        n1_y = bits.T @ one_hot
        n_y = np.sum(one_hot, axis=0, keepdims=True)
        n0_y = n_y - n1_y

        p1_y = n1_y / float(n_rows)
        p0_y = n0_y / float(n_rows)

        denom1 = np.outer(p1, p_y)
        denom0 = np.outer(p0, p_y)
        mi1 = np.where(
            (p1_y > 0.0) & (denom1 > 0.0),
            p1_y * np.log2(np.maximum(p1_y, 1.0e-30) / np.maximum(denom1, 1.0e-30)),
            0.0,
        )
        mi0 = np.where(
            (p0_y > 0.0) & (denom0 > 0.0),
            p0_y * np.log2(np.maximum(p0_y, 1.0e-30) / np.maximum(denom0, 1.0e-30)),
            0.0,
        )
        scores = np.sum(mi1 + mi0, axis=1)

    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    return np.sort(top_idx.astype(np.int64))


def subset_llr_scores(
    candidate_subset_bits: np.ndarray,
    pred_probs: np.ndarray,
    bit_priors: np.ndarray,
    bit_indices: np.ndarray,
    block_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    eps: float = 1.0e-4,
) -> np.ndarray:
    """Compute block-weighted Bayesian LLR scores restricted to selected bit indices."""
    idx = np.asarray(bit_indices, dtype=np.int64)
    if idx.ndim != 1 or idx.size == 0:
        raise ValueError("bit_indices must be a non-empty 1D integer array")
    if np.any(idx < 0) or np.any(idx >= FP_TOTAL_BITS):
        raise ValueError(f"bit_indices must lie in [0, {FP_TOTAL_BITS - 1}]")

    p_arr = np.asarray(pred_probs, dtype=np.float64)
    pi_arr = np.asarray(bit_priors, dtype=np.float64)
    if p_arr.shape != (FP_TOTAL_BITS,) or pi_arr.shape != (FP_TOTAL_BITS,):
        raise ValueError(f"pred_probs and bit_priors must have shape ({FP_TOTAL_BITS},)")

    cand = np.asarray(candidate_subset_bits)
    k = int(idx.size)
    if cand.ndim not in (1, 2) or cand.shape[-1] != k:
        raise ValueError(f"Expected candidate_subset_bits trailing dim {k}, got {cand.shape}")

    full_weights = _build_block_weight_vector(block_weights)
    bit_coeff, const_offset = _llr_weights_and_bias(
        p_arr[idx],
        pi_arr[idx],
        full_weights[idx],
        eps=eps,
    )
    cand_f = (cand > 0).astype(np.float64, copy=False)
    if cand.ndim == 1:
        return np.asarray(float(cand_f @ bit_coeff + const_offset), dtype=np.float64)
    return np.asarray(cand_f @ bit_coeff + const_offset, dtype=np.float64)


def tanimoto_similarity_bits(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray:
    """Compute exact vectorized Tanimoto similarity between 1D/2D binary bit vectors."""
    a = (np.asarray(a_bits) > 0).astype(np.float64, copy=False)
    b = (np.asarray(b_bits) > 0).astype(np.float64, copy=False)
    if a.ndim not in (1, 2) or b.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D inputs, got {a.ndim}D and {b.ndim}D")
    if a.shape[-1] != b.shape[-1]:
        raise ValueError(f"Bit width mismatch: {a.shape[-1]} vs {b.shape[-1]}")

    a_2d = a[None, :] if a.ndim == 1 else a
    b_2d = b[None, :] if b.ndim == 1 else b

    inter = a_2d @ b_2d.T
    sum_a = np.sum(a_2d, axis=1, keepdims=True)
    sum_b = np.sum(b_2d, axis=1, keepdims=True).T
    union = sum_a + sum_b - inter
    sim = np.where(union > 0.0, inter / np.maximum(union, 1.0), 0.0)

    if a.ndim == 1 and b.ndim == 1:
        return np.asarray(float(sim[0, 0]), dtype=np.float64)
    if a.ndim == 1:
        return sim[0, :]
    if b.ndim == 1:
        return sim[:, 0]
    return sim
