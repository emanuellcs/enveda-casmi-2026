"""Flash-style Spectral Entropy, Modified Cosine, and unexplained intensity metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def shannon_entropy(probs: np.ndarray) -> float:
    """Compute natural-log Shannon entropy H(p) over strictly positive entries."""
    arr = np.asarray(probs, dtype=np.float64)
    pos = arr[arr > 0.0]
    if pos.size == 0:
        return 0.0
    return float(-np.sum(pos * np.log(pos)))


def apply_entropy_weight(
    intensities: Sequence[float] | np.ndarray,
    eps: float = 0.0,
) -> np.ndarray:
    """Apply Li et al. (2021) entropy power weighting with optional zero-preserving shift."""
    arr = np.maximum(np.asarray(intensities, dtype=np.float64), 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    probs = arr / total
    ent = shannon_entropy(probs)
    if ent < 3.0:
        w = max(0.25, min(1.0, 0.25 + 0.25 * ent))
        if eps > 0.0:
            # Shifted transform keeps zero bins exactly at 0.0 while bounding gradient near 0.
            weighted = np.power(probs + eps, w) - (eps**w)
            weighted = np.maximum(weighted, 0.0)
        else:
            weighted = np.power(probs, w)
        w_sum = float(np.sum(weighted))
        if w_sum <= 0.0:
            return np.zeros_like(probs, dtype=np.float64)
        return np.asarray(weighted / w_sum, dtype=np.float64)
    return probs


def spectral_entropy_similarity_vectors(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    apply_power_weight: bool = True,
    eps: float = 0.0,
) -> float:
    """Compute spectral entropy similarity 1 - JSD(p, q) / ln(2) in [0, 1]."""
    p_arr = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    q_arr = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
    if p_arr.ndim != 1 or q_arr.ndim != 1 or p_arr.shape != q_arr.shape:
        raise ValueError("p and q must be 1D arrays of identical shape")
    if p_arr.size == 0 or float(np.sum(p_arr)) <= 0.0 or float(np.sum(q_arr)) <= 0.0:
        return 0.0

    if apply_power_weight:
        p_norm = apply_entropy_weight(p_arr, eps=eps)
        q_norm = apply_entropy_weight(q_arr, eps=eps)
    else:
        p_norm = p_arr / float(np.sum(p_arr))
        q_norm = q_arr / float(np.sum(q_arr))

    mix = 0.5 * (p_norm + q_norm)
    jsd_2 = 2.0 * shannon_entropy(mix) - shannon_entropy(p_norm) - shannon_entropy(q_norm)
    sim = 1.0 - jsd_2 / math.log(4.0)
    return float(np.clip(sim, 0.0, 1.0))


def _greedy_assign_candidates(
    mzs_a: np.ndarray,
    weights_a: np.ndarray,
    mzs_b: np.ndarray,
    weights_b: np.ndarray,
    ppm_tol: float,
    min_da_tol: float,
    shifts: Sequence[float],
) -> list[tuple[int, int]]:
    order_a = np.argsort(mzs_a, kind="mergesort")
    order_b = np.argsort(mzs_b, kind="mergesort")
    sorted_mzs_a = mzs_a[order_a]
    sorted_mzs_b = mzs_b[order_b]

    pair_best: dict[tuple[int, int], tuple[float, float]] = {}
    for shift in shifts:
        j_start = 0
        for pos_a, idx_a_np in enumerate(order_a):
            idx_a = int(idx_a_np)
            mz_a = float(sorted_mzs_a[pos_a])
            target_b = mz_a - float(shift)
            if target_b <= 0.0:
                continue
            tol_a = max(min_da_tol, ppm_tol * 1.0e-6 * max(mz_a, target_b))
            lo = target_b - tol_a
            hi = target_b + tol_a
            while j_start < len(sorted_mzs_b) and float(sorted_mzs_b[j_start]) < lo:
                j_start += 1
            j_pos = j_start
            while j_pos < len(sorted_mzs_b) and float(sorted_mzs_b[j_pos]) <= hi:
                mz_b = float(sorted_mzs_b[j_pos])
                tol_pair = max(min_da_tol, ppm_tol * 1.0e-6 * max(mz_a, mz_b))
                err = abs(mz_b - target_b)
                if err <= tol_pair:
                    idx_b = int(order_b[j_pos])
                    prod = float(weights_a[idx_a] * weights_b[idx_b])
                    key = (idx_a, idx_b)
                    prev = pair_best.get(key)
                    if prev is None or prod > prev[0] or (prod == prev[0] and err < prev[1]):
                        pair_best[key] = (prod, err)
                j_pos += 1

    if not pair_best:
        return []

    ranked = sorted(
        pair_best.items(),
        key=lambda kv: (-kv[1][0], kv[1][1], kv[0][0], kv[0][1]),
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    matches: list[tuple[int, int]] = []
    for (idx_a, idx_b), _ in ranked:
        if idx_a in used_a or idx_b in used_b:
            continue
        used_a.add(idx_a)
        used_b.add(idx_b)
        matches.append((idx_a, idx_b))
    return matches


def match_peaks_greedy(
    mzs_a: Sequence[float] | np.ndarray,
    ints_a: Sequence[float] | np.ndarray,
    mzs_b: Sequence[float] | np.ndarray,
    ints_b: Sequence[float] | np.ndarray,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.005,
    mz_shift: float = 0.0,
) -> list[tuple[int, int]]:
    """Find 1-to-1 greedy peak matches maximizing intensity products within tolerance."""
    mz_a = np.asarray(mzs_a, dtype=np.float64)
    w_a = np.asarray(ints_a, dtype=np.float64)
    mz_b = np.asarray(mzs_b, dtype=np.float64)
    w_b = np.asarray(ints_b, dtype=np.float64)
    if len(mz_a) != len(w_a) or len(mz_b) != len(w_b):
        raise ValueError("m/z and intensity arrays must have equal lengths")
    if len(mz_a) == 0 or len(mz_b) == 0:
        return []
    return _greedy_assign_candidates(
        mzs_a=mz_a,
        weights_a=np.maximum(w_a, 0.0),
        mzs_b=mz_b,
        weights_b=np.maximum(w_b, 0.0),
        ppm_tol=ppm_tol,
        min_da_tol=min_da_tol,
        shifts=(mz_shift,),
    )


def _filter_positive_peaks(
    mzs: Sequence[float] | np.ndarray,
    ints: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mz_arr = np.asarray(mzs, dtype=np.float64)
    int_arr = np.asarray(ints, dtype=np.float64)
    if len(mz_arr) != len(int_arr):
        raise ValueError("mzs and ints must have equal length")
    valid = (mz_arr > 0.0) & (int_arr > 0.0)
    return mz_arr[valid], int_arr[valid]


def spectral_entropy_similarity(
    mzs_a: Sequence[float] | np.ndarray,
    ints_a: Sequence[float] | np.ndarray,
    mzs_b: Sequence[float] | np.ndarray,
    ints_b: Sequence[float] | np.ndarray,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.005,
    apply_power_weight: bool = True,
) -> float:
    """Compute Flash-style spectral entropy similarity between two peak lists."""
    mz_a, int_a = _filter_positive_peaks(mzs_a, ints_a)
    mz_b, int_b = _filter_positive_peaks(mzs_b, ints_b)
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0

    p = apply_entropy_weight(int_a) if apply_power_weight else (int_a / float(np.sum(int_a)))
    q = apply_entropy_weight(int_b) if apply_power_weight else (int_b / float(np.sum(int_b)))

    matches = _greedy_assign_candidates(
        mzs_a=mz_a,
        weights_a=p,
        mzs_b=mz_b,
        weights_b=q,
        ppm_tol=ppm_tol,
        min_da_tol=min_da_tol,
        shifts=(0.0,),
    )
    if not matches:
        return 0.0

    sim_contrib = 0.0
    for idx_a, idx_b in matches:
        pa = float(p[idx_a])
        qb = float(q[idx_b])
        if pa > 0.0 and qb > 0.0:
            sim_contrib += (pa + qb) * math.log(pa + qb) - pa * math.log(pa) - qb * math.log(qb)
    return float(np.clip(sim_contrib / math.log(4.0), 0.0, 1.0))


def modified_cosine_similarity(
    mzs_a: Sequence[float] | np.ndarray,
    ints_a: Sequence[float] | np.ndarray,
    prec_mz_a: float,
    mzs_b: Sequence[float] | np.ndarray,
    ints_b: Sequence[float] | np.ndarray,
    prec_mz_b: float,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.005,
    intensity_power: float = 0.5,
) -> tuple[float, int]:
    """Compute 1-to-1 greedy Modified Cosine similarity across unshifted and shifted peaks."""
    mz_a, int_a = _filter_positive_peaks(mzs_a, ints_a)
    mz_b, int_b = _filter_positive_peaks(mzs_b, ints_b)
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0, 0

    w_a = np.power(int_a, intensity_power)
    w_b = np.power(int_b, intensity_power)
    norm_a = float(np.linalg.norm(w_a))
    norm_b = float(np.linalg.norm(w_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0, 0
    u_a = w_a / norm_a
    u_b = w_b / norm_b

    delta_prec = float(prec_mz_a) - float(prec_mz_b)
    shifts = (0.0,) if abs(delta_prec) <= min_da_tol else (0.0, delta_prec)
    matches = _greedy_assign_candidates(
        mzs_a=mz_a,
        weights_a=u_a,
        mzs_b=mz_b,
        weights_b=u_b,
        ppm_tol=ppm_tol,
        min_da_tol=min_da_tol,
        shifts=shifts,
    )
    if not matches:
        return 0.0, 0
    score = sum(float(u_a[idx_a] * u_b[idx_b]) for idx_a, idx_b in matches)
    return float(np.clip(score, 0.0, 1.0)), len(matches)


def unexplained_intensity_residual(
    obs_mzs: Sequence[float] | np.ndarray,
    obs_ints: Sequence[float] | np.ndarray,
    basis_mzs: Sequence[float] | np.ndarray,
    iso_flags: Sequence[bool] | np.ndarray | None = None,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.005,
) -> float:
    """Compute fraction of non-isotope observed intensity unmatched by basis_mzs."""
    mzs = np.asarray(obs_mzs, dtype=np.float64)
    ints = np.asarray(obs_ints, dtype=np.float64)
    if len(mzs) != len(ints):
        raise ValueError("obs_mzs and obs_ints must have equal length")

    if iso_flags is None:
        non_iso = np.ones(len(mzs), dtype=bool)
    else:
        non_iso = ~np.asarray(iso_flags, dtype=bool)

    valid = non_iso & (mzs > 0.0) & (ints > 0.0)
    if not np.any(valid):
        return 0.0

    eval_mzs = mzs[valid]
    eval_ints = ints[valid]
    total_int = float(np.sum(eval_ints))
    if total_int <= 0.0:
        return 0.0

    basis = np.sort(np.asarray(basis_mzs, dtype=np.float64))
    basis = basis[basis > 0.0]
    if len(basis) == 0:
        return 1.0

    pos = np.searchsorted(basis, eval_mzs)
    right_idx = np.minimum(pos, len(basis) - 1)
    left_idx = np.maximum(pos - 1, 0)
    min_err = np.minimum(np.abs(eval_mzs - basis[right_idx]), np.abs(eval_mzs - basis[left_idx]))
    tols = np.maximum(min_da_tol, ppm_tol * 1.0e-6 * eval_mzs)
    unmatched = min_err > tols
    return float(np.sum(eval_ints[unmatched]) / total_int)
