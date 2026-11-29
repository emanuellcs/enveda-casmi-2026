"""Molecule bag sampling, inverse-sqrt adduct weighting, and coherent ppm augmentation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

MAX_BAG_SIZE: int = 16


@dataclass(frozen=True)
class MoleculeBagSpec:
    """Collection of spectrum indices and quality metadata belonging to one molecule."""

    molecule_id: str
    metric_ik14: str
    spectrum_indices: tuple[int, ...]
    quality_weights: tuple[float, ...]
    adduct_ids: tuple[int, ...]
    is_np_lib: bool = True


def compute_inverse_sqrt_adduct_weights(
    adduct_counts: Mapping[int, int],
    power: float = 0.5,
    max_ratio: float = 10.0,
) -> dict[int, float]:
    """Compute bounded inverse-power sampling weights to mitigate minority-adduct drop."""
    if not adduct_counts:
        return {}
    max_cnt = max(max(int(cnt), 1) for cnt in adduct_counts.values())
    weights: dict[int, float] = {}
    for add_id, cnt in adduct_counts.items():
        raw = (float(max_cnt) / float(max(int(cnt), 1))) ** float(power)
        weights[int(add_id)] = min(max(raw, 1.0), float(max_ratio))
    return weights


def sample_bag_indices(
    bag: MoleculeBagSpec,
    s_max: int = MAX_BAG_SIZE,
    is_training: bool = True,
    single_spectrum_dropout_p: float = 0.25,
    adduct_weights: Mapping[int, float] | None = None,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Sample 1..s_max spectrum indices per molecule with 25% S_u=1 calibration dropout."""
    n_avail = len(bag.spectrum_indices)
    if n_avail == 0:
        raise ValueError(f"MoleculeBagSpec {bag.molecule_id!r} has zero spectra")
    if s_max < 1:
        raise ValueError(f"s_max must be >= 1, got {s_max}")

    if not is_training:
        # Deterministically prioritize one highest-quality spectrum per adduct first.
        ranked = sorted(
            zip(bag.spectrum_indices, bag.quality_weights, bag.adduct_ids, strict=True),
            key=lambda item: (-float(item[1]), int(item[0])),
        )
        selected: list[int] = []
        seen_adducts: set[int] = set()
        leftovers: list[int] = []
        for s_idx, _, add_id in ranked:
            if add_id not in seen_adducts and len(selected) < s_max:
                selected.append(int(s_idx))
                seen_adducts.add(int(add_id))
            else:
                leftovers.append(int(s_idx))
        for s_idx in leftovers:
            if len(selected) >= s_max:
                break
            selected.append(s_idx)
        return selected

    gen = np.random.default_rng() if rng is None else rng
    if n_avail == 1:
        return [int(bag.spectrum_indices[0])]

    weights = np.array(
        [
            max(float(qw), 1.0e-3)
            * (float(adduct_weights.get(aid, 1.0)) if adduct_weights else 1.0)
            for qw, aid in zip(bag.quality_weights, bag.adduct_ids, strict=True)
        ],
        dtype=np.float64,
    )
    probs = weights / np.sum(weights)

    if float(gen.random()) < float(single_spectrum_dropout_p):
        choice = int(gen.choice(n_avail, p=probs))
        return [int(bag.spectrum_indices[choice])]

    k_cap = min(s_max, n_avail)
    k = 2 if k_cap == 2 else int(gen.integers(2, k_cap + 1))
    chosen_pos = gen.choice(n_avail, size=k, replace=False, p=probs)
    return [int(bag.spectrum_indices[int(pos)]) for pos in np.sort(chosen_pos)]


def apply_bag_ppm_shift_augmentation(
    mzs: np.ndarray,
    precursor_mz: float,
    valid_mask: np.ndarray,
    rng: np.random.Generator,
    max_shift_ppm: float = 12.0,
) -> tuple[np.ndarray, float]:
    """Apply coherent bag-level systematic mass calibration drift in [-max, +max] ppm."""
    if max_shift_ppm <= 0.0:
        return mzs, float(precursor_mz)
    shift_ppm = float(rng.uniform(-max_shift_ppm, max_shift_ppm))
    factor = 1.0 + shift_ppm * 1.0e-6
    shifted = np.where(valid_mask, np.asarray(mzs, dtype=np.float32) * factor, 0.0)
    return shifted.astype(np.float32, copy=False), float(precursor_mz) * factor
