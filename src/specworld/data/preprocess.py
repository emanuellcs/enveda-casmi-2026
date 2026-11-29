"""Deterministic 6-step spectral preprocessing, isotope flagging, and quality weighting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from specworld.data.schema import CurationConfig

_ISO_P1_MASS = 1.003355
_ISO_P1_TOL = 0.002
_ISO_P2_LO = 1.9950
_ISO_P2_HI = 2.0005


@dataclass(frozen=True)
class ProcessedSpectrum:
    """Preprocessed single MS/MS spectrum and precursor-retained forward target."""

    mzs: np.ndarray
    intensities: np.ndarray
    peak_flags: np.ndarray
    target_mzs: np.ndarray
    target_probs: np.ndarray
    precursor_mz: float
    has_prec_peak: bool
    num_fragments: int
    quality_weight: float
    keep_for_training: bool


def compute_quality_weight(
    precursor_error_ppm: float | None,
    max_abs_ppm: float = 50.0,
    flat_ppm: float = 5.0,
    decay_ppm: float = 15.0,
) -> tuple[float, bool]:
    """Compute precursor-mass label-quality weight and training admission flag."""
    if precursor_error_ppm is None:
        return 1.0, True
    ppm_val = float(precursor_error_ppm)
    if not math.isfinite(ppm_val):
        return 1.0, True
    abs_ppm = abs(ppm_val)
    if abs_ppm > max_abs_ppm:
        return 0.0, False
    weight = math.exp(-max(0.0, abs_ppm - flat_ppm) / decay_ppm)
    return float(weight), True


def merge_close_centroids(
    mzs: np.ndarray,
    intensities: np.ndarray,
    min_da: float = 0.002,
    ppm: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge peaks within max(min_da, ppm * 1e-6 * anchor_mz) by intensity-weighted average."""
    n = int(mzs.size)
    if n == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    order = np.argsort(mzs, kind="mergesort")
    s_mz = mzs[order]
    s_int = intensities[order]

    out_mz: list[float] = []
    out_int: list[float] = []
    i = 0
    while i < n:
        anchor = float(s_mz[i])
        tol = max(min_da, ppm * 1.0e-6 * anchor)
        w_sum = float(s_int[i])
        wmz_sum = anchor * w_sum
        j = i + 1
        while j < n and float(s_mz[j]) - anchor <= tol:
            inten = float(s_int[j])
            w_sum += inten
            wmz_sum += float(s_mz[j]) * inten
            j += 1
        out_mz.append(wmz_sum / w_sum if w_sum > 0.0 else anchor)
        out_int.append(w_sum)
        i = j

    return np.asarray(out_mz, dtype=np.float64), np.asarray(out_int, dtype=np.float64)


def flag_isotopes(
    frag_mzs: np.ndarray,
    frag_raw_ints: np.ndarray,
    precursor_mz: float | None = None,
    raw_prec_int: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-destructively flag +1 (13C) and +2 (37Cl/34S/81Br) fragment isotope peaks."""
    n = int(frag_mzs.size)
    iso_p1 = np.zeros((n,), dtype=bool)
    iso_p2 = np.zeros((n,), dtype=bool)
    if n == 0:
        return iso_p1, iso_p2

    p1_lo = _ISO_P1_MASS - _ISO_P1_TOL
    p1_hi = _ISO_P1_MASS + _ISO_P1_TOL

    for i in range(n):
        mz_i = float(frag_mzs[i])
        int_i = float(frag_raw_ints[i])
        for j in range(i):
            dm = mz_i - float(frag_mzs[j])
            if p1_lo <= dm <= p1_hi and int_i < 0.80 * float(frag_raw_ints[j]):
                iso_p1[i] = True
            elif _ISO_P2_LO <= dm <= _ISO_P2_HI and int_i < 1.05 * float(frag_raw_ints[j]):
                iso_p2[i] = True

        if precursor_mz is not None and raw_prec_int > 0.0:
            dm_prec = mz_i - float(precursor_mz)
            if p1_lo <= dm_prec <= p1_hi and int_i < 0.80 * raw_prec_int:
                iso_p1[i] = True
            elif _ISO_P2_LO <= dm_prec <= _ISO_P2_HI and int_i < 1.05 * raw_prec_int:
                iso_p2[i] = True

    return iso_p1, iso_p2


def _select_windowed_peaks(
    mzs: np.ndarray,
    intensities: np.ndarray,
    max_fragments: int,
    window_width_da: float,
    top_per_window: int,
) -> np.ndarray:
    """Retain up to top_per_window peaks per 50 Da bin, then backfill by global intensity."""
    n = int(mzs.size)
    if n <= max_fragments:
        return np.arange(n, dtype=np.int64)

    bins = np.floor(mzs / window_width_da).astype(np.int64)
    selected_mask = np.zeros((n,), dtype=bool)
    for b_val in np.unique(bins):
        in_bin = np.flatnonzero(bins == b_val)
        if in_bin.size <= top_per_window:
            selected_mask[in_bin] = True
        else:
            top_local = np.argsort(-intensities[in_bin], kind="mergesort")[:top_per_window]
            selected_mask[in_bin[top_local]] = True

    chosen = np.flatnonzero(selected_mask)
    if chosen.size > max_fragments:
        top_global = np.argsort(-intensities[chosen], kind="mergesort")[:max_fragments]
        chosen = chosen[top_global]
    elif chosen.size < max_fragments:
        need = max_fragments - int(chosen.size)
        remaining = np.flatnonzero(~selected_mask)
        if remaining.size > 0:
            fill_order = np.argsort(-intensities[remaining], kind="mergesort")[:need]
            chosen = np.concatenate([chosen, remaining[fill_order]])

    return chosen[np.argsort(mzs[chosen], kind="mergesort")]


def preprocess_spectrum(
    raw_mzs: Sequence[float] | np.ndarray,
    raw_intensities: Sequence[float] | np.ndarray,
    precursor_mz: float,
    precursor_error_ppm: float | None = None,
    cfg: CurationConfig | None = None,
    is_training: bool = False,
) -> ProcessedSpectrum:
    """Execute deterministic 6-step preprocessing preserving token-0 precursor alignment."""
    conf = CurationConfig() if cfg is None else cfg
    prec_mz = float(precursor_mz)
    if not math.isfinite(prec_mz) or prec_mz <= 0.0:
        raise ValueError(f"precursor_mz must be positive and finite, got {precursor_mz}")

    mzs_raw = np.asarray(raw_mzs, dtype=np.float64)
    ints_raw = np.asarray(raw_intensities, dtype=np.float64)
    if mzs_raw.ndim != 1 or ints_raw.shape != mzs_raw.shape:
        raise ValueError("raw_mzs and raw_intensities must be matching 1D arrays")

    w_qual, ppm_ok = compute_quality_weight(
        precursor_error_ppm,
        max_abs_ppm=conf.max_train_abs_ppm,
        flat_ppm=conf.quality_flat_ppm,
        decay_ppm=conf.quality_decay_ppm,
    )

    # Step 1: Filter positive finite peaks up to precursor_mz + max_precursor_margin_da.
    valid = (
        np.isfinite(mzs_raw)
        & np.isfinite(ints_raw)
        & (mzs_raw > 0.0)
        & (ints_raw > 0.0)
        & (mzs_raw <= prec_mz + conf.max_precursor_margin_da)
    )
    mzs_clip = mzs_raw[valid]
    ints_clip = ints_raw[valid]

    # Merge duplicate centroids within max(2 mDa, 10 ppm).
    mzs_merged, ints_merged = merge_close_centroids(
        mzs_clip,
        ints_clip,
        min_da=conf.merge_min_da,
        ppm=conf.merge_ppm,
    )

    # Step 2: Precursor extraction first within max(0.02 Da, 25 ppm).
    prec_tol = max(conf.prec_extract_min_da, conf.prec_extract_ppm * 1.0e-6 * prec_mz)
    prec_mask = np.abs(mzs_merged - prec_mz) <= prec_tol
    raw_prec_int = float(np.sum(ints_merged[prec_mask])) if np.any(prec_mask) else 0.0
    has_prec_peak = raw_prec_int > 0.0

    frag_mzs = mzs_merged[~prec_mask]
    frag_ints = ints_merged[~prec_mask]

    # Step 3: Fragment-relative noise floor filtering with adaptive relaxation if < 6 survive.
    # Anchor frag_max to sub-precursor fragments so co-isolated M+1 isotopes do not skew I_0.
    if frag_mzs.size > 0:
        sub_prec = frag_mzs < prec_mz
        ref_ints = frag_ints[sub_prec] if np.any(sub_prec) else frag_ints
        frag_max = float(np.max(ref_ints))
        frag_rel = frag_ints / frag_max
        keep_mask = frag_rel >= conf.noise_floor_primary
        if int(np.sum(keep_mask)) < conf.min_fragments_before_relax:
            keep_mask = frag_rel >= conf.noise_floor_relaxed
        surv_mzs = frag_mzs[keep_mask]
        surv_raw_ints = frag_ints[keep_mask]
        surv_frag_norm = np.minimum(surv_raw_ints / frag_max, 1.0)
    else:
        frag_max = 0.0
        surv_mzs = np.zeros((0,), dtype=np.float64)
        surv_raw_ints = np.zeros((0,), dtype=np.float64)
        surv_frag_norm = np.zeros((0,), dtype=np.float64)

    # Token 0 intensity encodes precursor share relative to intact + base fragment.
    i_prec_tok = raw_prec_int / (raw_prec_int + frag_max + 1.0e-8) if has_prec_peak else 0.0

    # Step 4: Non-destructive +1 and +2 isotope flagging (including precursor isotopes).
    iso_p1, iso_p2 = flag_isotopes(
        surv_mzs,
        surv_raw_ints,
        precursor_mz=prec_mz,
        raw_prec_int=raw_prec_int,
    )

    # Step 5: Windowed peak retention (top-6 per 50 Da window + backfill to 127 fragments).
    max_frags = max(conf.max_peaks_total - 1, 0)
    ret_idx = _select_windowed_peaks(
        surv_mzs,
        surv_frag_norm,
        max_fragments=max_frags,
        window_width_da=conf.window_width_da,
        top_per_window=conf.top_per_window,
    )
    ret_mzs = surv_mzs[ret_idx]
    ret_frag_norm = surv_frag_norm[ret_idx]
    ret_raw_ints = surv_raw_ints[ret_idx]
    ret_p1 = iso_p1[ret_idx]
    ret_p2 = iso_p2[ret_idx]

    n_frags = int(ret_mzs.size)
    seq_len = 1 + n_frags
    out_mzs = np.empty((seq_len,), dtype=np.float32)
    out_ints = np.empty((seq_len,), dtype=np.float32)
    out_flags = np.zeros((seq_len, 3), dtype=np.float32)

    out_mzs[0] = np.float32(prec_mz)
    out_ints[0] = np.float32(i_prec_tok)
    out_flags[0, 0] = 1.0
    if n_frags > 0:
        out_mzs[1:] = ret_mzs.astype(np.float32)
        out_ints[1:] = ret_frag_norm.astype(np.float32)
        out_flags[1:, 1] = ret_p1.astype(np.float32)
        out_flags[1:, 2] = ret_p2.astype(np.float32)

    # Forward target y_s retains non-isotope fragments + intact precursor aligned to h_M.
    non_iso = ~(ret_p1 | ret_p2)
    t_mzs = ret_mzs[non_iso]
    t_raw = ret_raw_ints[non_iso]
    if has_prec_peak:
        t_mzs = np.concatenate([t_mzs, np.array([prec_mz], dtype=np.float64)])
        t_raw = np.concatenate([t_raw, np.array([raw_prec_int], dtype=np.float64)])
    if t_mzs.size > 0:
        t_order = np.argsort(t_mzs, kind="mergesort")
        t_mzs = t_mzs[t_order]
        t_raw = t_raw[t_order]
        t_sum = float(np.sum(t_raw))
        target_mzs = t_mzs.astype(np.float32)
        target_probs = (t_raw / t_sum if t_sum > 0.0 else t_raw).astype(np.float32)
    else:
        target_mzs = np.zeros((0,), dtype=np.float32)
        target_probs = np.zeros((0,), dtype=np.float32)

    # Step 6: Training quality admission (precursor ppm gate and min fragments).
    keep_for_train = bool(ppm_ok and (n_frags >= conf.min_train_fragments))
    _ = is_training

    return ProcessedSpectrum(
        mzs=out_mzs,
        intensities=out_ints,
        peak_flags=out_flags,
        target_mzs=target_mzs,
        target_probs=target_probs,
        precursor_mz=prec_mz,
        has_prec_peak=has_prec_peak,
        num_fragments=n_frags,
        quality_weight=w_qual,
        keep_for_training=keep_for_train,
    )
