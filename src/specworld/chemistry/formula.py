"""Multi-spectrum consensus neutral mass estimation and molecular formula engine."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from specworld.chemistry.adducts import (
    ATOMIC_MASSES,
    ELECTRON_MASS,
    AdductSpec,
    canonicalize_adduct_name,
    get_adduct_spec,
    ppm_error,
    precursor_mz_to_neutral_mass,
)

CORE_ELEMENTS: tuple[str, ...] = ("C", "H", "N", "O", "P", "S")
ALL_FORMULA_ELEMENTS: tuple[str, ...] = (
    "C",
    "H",
    "N",
    "O",
    "P",
    "S",
    "F",
    "Cl",
    "Br",
    "I",
    "B",
    "Si",
)

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_DEFAULT_MAX_COUNTS: dict[str, int] = {
    "P": 3,
    "S": 3,
    "F": 12,
    "Cl": 4,
    "Br": 2,
    "I": 2,
    "B": 2,
    "Si": 2,
}


@dataclass(frozen=True)
class SpectrumMassObs:
    """Single-spectrum precursor observation contributing to bag mass consensus."""

    precursor_mz: float
    adduct: str
    base_peak_intensity: float | None = None


@dataclass(frozen=True)
class ConsensusMassResult:
    """Intensity-weighted consensus neutral mass and multi-mode diagnostics."""

    consensus_mass: float
    sigma_ppm: float
    inlier_indices: tuple[int, ...]
    outlier_indices: tuple[int, ...]
    secondary_masses: tuple[float, ...]
    per_spectrum_masses: tuple[float, ...]


@dataclass(frozen=True)
class FormulaCandidate:
    """Candidate neutral molecular formula matching bag consensus mass."""

    formula: str
    counts: dict[str, int]
    exact_mass: float
    ppm_error: float
    rdbe: float
    from_db_union: bool = False


@dataclass(frozen=True)
class SubformulaCoverageResult:
    """Subformula decomposition coverage metrics for one spectrum against a formula."""

    explained_intensity_fraction: float
    explained_peaks: int
    total_non_iso_peaks: int
    weighted_mean_abs_ppm: float


def parse_formula(formula: str) -> dict[str, int]:
    """Parse a neutral elemental formula string into element counts."""
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError(f"Empty formula: {formula!r}")
    stripped = formula.strip()
    counts: dict[str, int] = {}
    pos = 0
    for match in _FORMULA_TOKEN_RE.finditer(stripped):
        if match.start() != pos:
            raise ValueError(f"Invalid syntax in formula {formula!r}")
        elem, raw_cnt = match.groups()
        if elem not in ATOMIC_MASSES:
            raise ValueError(f"Unsupported element {elem!r} in formula {formula!r}")
        cnt = int(raw_cnt) if raw_cnt else 1
        if cnt < 0:
            raise ValueError(f"Negative count in formula {formula!r}")
        if cnt > 0:
            counts[elem] = counts.get(elem, 0) + cnt
        pos = match.end()
    if pos != len(stripped):
        raise ValueError(f"Trailing characters in formula {formula!r}")
    return counts


def format_hill_formula(counts: Mapping[str, int]) -> str:
    """Format element counts into canonical Hill notation."""
    filtered = {k: int(v) for k, v in counts.items() if int(v) > 0}
    if not filtered:
        return ""
    parts: list[str] = []
    if "C" in filtered:
        c_val = filtered["C"]
        parts.append("C" if c_val == 1 else f"C{c_val}")
        if "H" in filtered:
            h_val = filtered["H"]
            parts.append("H" if h_val == 1 else f"H{h_val}")
        order = sorted(k for k in filtered if k not in {"C", "H"})
    else:
        order = sorted(filtered.keys())
    for elem in order:
        cnt = filtered[elem]
        parts.append(elem if cnt == 1 else f"{elem}{cnt}")
    return "".join(parts)


def exact_neutral_mass_from_formula(counts: Mapping[str, int]) -> float:
    """Compute exact monoisotopic neutral mass in Da from element counts."""
    total = 0.0
    for elem, cnt in counts.items():
        if cnt < 0:
            raise ValueError(f"Negative element count for {elem}: {cnt}")
        if cnt > 0:
            total += float(cnt) * ATOMIC_MASSES[elem]
    return float(total)


def compute_rdbe(counts: Mapping[str, int]) -> float:
    """Compute Rings plus Double Bonds Equivalents with monovalent Na/K/Cl valence."""
    c = counts.get("C", 0) + counts.get("Si", 0)
    mono = (
        counts.get("H", 0)
        + counts.get("F", 0)
        + counts.get("Cl", 0)
        + counts.get("Br", 0)
        + counts.get("I", 0)
        + counts.get("Na", 0)
        + counts.get("K", 0)
    )
    tri = counts.get("N", 0) + counts.get("P", 0) + counts.get("B", 0)
    return float(c - 0.5 * mono + 0.5 * tri + 1.0)


def satisfies_golden_rules(counts: Mapping[str, int], relaxed_np: bool = True) -> bool:
    """Check valence parity, non-negative RDBE, and natural-product element ratios."""
    c_cnt = counts.get("C", 0)
    if c_cnt < 1:
        return False
    h_cnt = counts.get("H", 0)
    if h_cnt < 0:
        return False

    rdbe = compute_rdbe(counts)
    if rdbe < -1e-6 or abs(rdbe - round(rdbe)) > 1e-6:
        return False

    n_cnt = counts.get("N", 0)
    o_cnt = counts.get("O", 0)
    p_cnt = counts.get("P", 0)
    s_cnt = counts.get("S", 0)
    h_c = h_cnt / float(c_cnt)
    n_c = n_cnt / float(c_cnt)
    o_c = o_cnt / float(c_cnt)
    if relaxed_np:
        if h_c < 0.1 or h_c > 3.2 or n_c > 2.0 or o_c > 2.0:
            return False
    else:
        if h_c < 0.2 or h_c > 3.1 or n_c > 1.3 or o_c > 1.2:
            return False

    # Fiehn Seven Golden Rules #6 multi-heteroatom NOPS probability bounds.
    if (
        n_cnt > 1
        and o_cnt > 1
        and p_cnt > 1
        and s_cnt > 1
        and not (n_cnt < 10 and o_cnt < 20 and p_cnt < 4 and s_cnt < 3)
    ):
        return False
    if n_cnt > 3 and o_cnt > 3 and p_cnt > 3 and not (n_cnt < 11 and o_cnt < 22 and p_cnt < 6):
        return False
    if o_cnt > 1 and p_cnt > 1 and s_cnt > 1 and not (o_cnt < 14 and p_cnt < 3 and s_cnt < 3):
        return False
    if p_cnt > 1 and s_cnt > 1 and n_cnt > 1 and not (p_cnt < 3 and s_cnt < 3 and n_cnt < 4):
        return False
    if n_cnt > 6 and o_cnt > 6 and s_cnt > 6 and not (n_cnt < 19 and o_cnt < 14 and s_cnt < 8):
        return False

    return all(counts.get(elem, 0) <= cap for elem, cap in _DEFAULT_MAX_COUNTS.items())


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    sorted_vals = values[order]
    sorted_w = weights[order]
    cum_w = np.cumsum(sorted_w)
    cutoff = 0.5 * float(cum_w[-1])
    idx = int(np.searchsorted(cum_w, cutoff, side="left"))
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])


def compute_consensus_neutral_mass(
    observations: Sequence[SpectrumMassObs],
    outlier_ppm: float = 25.0,
) -> ConsensusMassResult:
    """Estimate Huber-refined consensus neutral mass across a molecule's spectra."""
    if not observations:
        raise ValueError("At least one spectrum mass observation is required")

    masses: list[float] = []
    weights: list[float] = []
    for obs in observations:
        mass = precursor_mz_to_neutral_mass(obs.precursor_mz, obs.adduct)
        masses.append(mass)
        base_int = 1.0e4 if obs.base_peak_intensity is None else max(obs.base_peak_intensity, 1.0e3)
        adduct_factor = 0.5 if canonicalize_adduct_name(obs.adduct) == "[M+H-2H2O]+" else 1.0
        weights.append(math.log10(base_int) * adduct_factor)

    mass_arr = np.asarray(masses, dtype=np.float64)
    weight_arr = np.asarray(weights, dtype=np.float64)
    w_med = _weighted_median(mass_arr, weight_arr)

    rel_ppm = np.abs(mass_arr - w_med) / max(w_med, 1.0) * 1.0e6
    inlier_mask = rel_ppm <= outlier_ppm

    if not np.any(inlier_mask):
        best_idx = int(np.argmax(weight_arr))
        inlier_mask[best_idx] = True

    inlier_masses = mass_arr[inlier_mask]
    inlier_weights = weight_arr[inlier_mask]
    center = float(np.sum(inlier_weights * inlier_masses) / np.sum(inlier_weights))

    # One-step Huber refinement around the weighted mean using 5 ppm scale.
    huber_scale_da = max(1.0e-3, 5.0e-6 * center)
    for _ in range(3):
        residuals = np.abs(inlier_masses - center)
        huber_w = inlier_weights * np.minimum(1.0, huber_scale_da / np.maximum(residuals, 1.0e-12))
        center = float(np.sum(huber_w * inlier_masses) / np.sum(huber_w))

    inlier_ppm = np.abs(inlier_masses - center) / max(center, 1.0) * 1.0e6
    mad_ppm = float(np.median(inlier_ppm)) if len(inlier_ppm) > 0 else 0.0
    sigma_ppm = max(10.0, 2.5 * mad_ppm + 5.0)

    inlier_indices = tuple(int(i) for i in np.flatnonzero(inlier_mask))
    outlier_indices = tuple(int(i) for i in np.flatnonzero(~inlier_mask))

    secondary: list[float] = []
    if outlier_indices:
        out_masses = mass_arr[~inlier_mask]
        out_weights = weight_arr[~inlier_mask]
        out_med = _weighted_median(out_masses, out_weights)
        out_rel_ppm = np.abs(out_masses - out_med) / max(out_med, 1.0) * 1.0e6
        cluster_mask = out_rel_ppm <= 15.0
        if int(np.sum(cluster_mask)) >= 2 or float(np.sum(out_weights[cluster_mask])) > (
            0.30 * float(np.sum(weight_arr))
        ):
            c_masses = out_masses[cluster_mask]
            c_weights = out_weights[cluster_mask]
            secondary.append(float(np.sum(c_weights * c_masses) / np.sum(c_weights)))

    return ConsensusMassResult(
        consensus_mass=center,
        sigma_ppm=float(sigma_ppm),
        inlier_indices=inlier_indices,
        outlier_indices=outlier_indices,
        secondary_masses=tuple(secondary),
        per_spectrum_masses=tuple(float(m) for m in mass_arr),
    )


def _merge_min_atoms(adducts: Sequence[str]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for raw in adducts:
        spec = get_adduct_spec(raw)
        if spec is None:
            continue
        for elem, req in spec.required_neutral_min_atoms.items():
            if req > merged.get(elem, 0):
                merged[elem] = req
    return merged


def _enumerate_single_mass(
    target_mass: float,
    ppm_tol: float,
    allowed_elements: Sequence[str],
    min_atoms: Mapping[str, int],
    max_counts: Mapping[str, int],
    relaxed_np: bool,
) -> list[tuple[str, dict[str, int], float, float]]:
    tol_da = max(0.002, float(ppm_tol) * 1.0e-6 * target_mass)
    mass_lo = target_mass - tol_da
    mass_hi = target_mass + tol_da

    m_c = ATOMIC_MASSES["C"]
    m_h = ATOMIC_MASSES["H"]
    m_n = ATOMIC_MASSES["N"]
    m_o = ATOMIC_MASSES["O"]
    m_p = ATOMIC_MASSES["P"]
    m_s = ATOMIC_MASSES["S"]

    elem_set = set(allowed_elements)
    min_c = max(1, min_atoms.get("C", 0))
    min_h = max(0, min_atoms.get("H", 0))
    min_n = max(0, min_atoms.get("N", 0))
    min_o = max(0, min_atoms.get("O", 0))
    min_p = max(0, min_atoms.get("P", 0))
    min_s = max(0, min_atoms.get("S", 0))

    max_p = min(max_counts.get("P", 3), int(mass_hi // m_p)) if "P" in elem_set else 0
    max_s = min(max_counts.get("S", 3), int(mass_hi // m_s)) if "S" in elem_set else 0

    halogens = [e for e in ("F", "Cl", "Br", "I", "B", "Si") if e in elem_set]
    halo_combos: list[tuple[dict[str, int], float]] = [({}, 0.0)]
    for h_elem in halogens:
        h_mass = ATOMIC_MASSES[h_elem]
        h_min = min_atoms.get(h_elem, 0)
        h_cap = min(max_counts.get(h_elem, _DEFAULT_MAX_COUNTS[h_elem]), int(mass_hi // h_mass))
        next_combos: list[tuple[dict[str, int], float]] = []
        for counts_d, base_m in halo_combos:
            for cnt in range(h_min, h_cap + 1):
                new_m = base_m + cnt * h_mass
                if new_m <= mass_hi:
                    new_d = dict(counts_d)
                    if cnt > 0:
                        new_d[h_elem] = cnt
                    next_combos.append((new_d, new_m))
        halo_combos = next_combos

    results: list[tuple[str, dict[str, int], float, float]] = []
    # For fixed non-(C, H) heavy atoms, analytical H/C and valence bounds tighten [c_lo, c_hi].
    for halo_d, halo_m in halo_combos:
        x_halogens = sum(halo_d.get(e, 0) for e in ("F", "Cl", "Br", "I"))
        si_cnt = halo_d.get("Si", 0)
        b_cnt = halo_d.get("B", 0)
        for p_cnt in range(min_p, max_p + 1):
            m_after_p = halo_m + p_cnt * m_p
            if m_after_p > mass_hi:
                break
            for s_cnt in range(min_s, max_s + 1):
                m_after_s = m_after_p + s_cnt * m_s
                if m_after_s > mass_hi:
                    break
                n_cap = (
                    min(max_counts.get("N", 30), int((mass_hi - m_after_s) // m_n))
                    if "N" in elem_set
                    else 0
                )
                for n_cnt in range(min_n, n_cap + 1):
                    m_after_n = m_after_s + n_cnt * m_n
                    if m_after_n > mass_hi:
                        break
                    o_cap = (
                        min(max_counts.get("O", 50), int((mass_hi - m_after_n) // m_o))
                        if "O" in elem_set
                        else 0
                    )
                    c_floor_ratio = max(
                        min_c,
                        math.ceil(n_cnt / 2.0),
                    )
                    for o_cnt in range(min_o, o_cap + 1):
                        rest_m = m_after_n + o_cnt * m_o
                        if rest_m > mass_hi:
                            break
                        c_min_bound = max(c_floor_ratio, math.ceil(o_cnt / 2.0))
                        # Upper H bound from RDBE >= 0: H <= 2*C + 2*Si - X + N + P + B + 2.
                        h_bias = 2 * si_cnt - x_halogens + n_cnt + p_cnt + b_cnt + 2
                        denom_max_h = m_c + 2.0 * m_h
                        c_from_mass_lo = math.ceil(
                            (mass_lo - rest_m - h_bias * m_h) / denom_max_h
                        )
                        c_lo = max(c_min_bound, c_from_mass_lo)
                        c_hi = int((mass_hi - rest_m) // (m_c + 0.1 * m_h))
                        if c_lo > c_hi:
                            continue
                        for c_cnt in range(c_lo, c_hi + 1):
                            heavy_m = rest_m + c_cnt * m_c
                            h_lo = max(min_h, math.ceil((mass_lo - heavy_m) / m_h))
                            h_hi = math.floor((mass_hi - heavy_m) / m_h)
                            if h_lo > h_hi:
                                continue
                            for h_cnt in range(h_lo, h_hi + 1):
                                counts: dict[str, int] = dict(halo_d)
                                counts["C"] = c_cnt
                                if h_cnt > 0:
                                    counts["H"] = h_cnt
                                if n_cnt > 0:
                                    counts["N"] = n_cnt
                                if o_cnt > 0:
                                    counts["O"] = o_cnt
                                if p_cnt > 0:
                                    counts["P"] = p_cnt
                                if s_cnt > 0:
                                    counts["S"] = s_cnt
                                if not satisfies_golden_rules(counts, relaxed_np=relaxed_np):
                                    continue
                                exact_m = heavy_m + h_cnt * m_h
                                err_ppm = ppm_error(target_mass, exact_m)
                                results.append(
                                    (format_hill_formula(counts), counts, exact_m, err_ppm)
                                )
    return results


def _formula_rank_cost(cand: FormulaCandidate, sigma_ppm: float) -> float:
    """Compute Bayesian-style ranking cost combining mass error and NP element priors."""
    counts = cand.counts
    c_cnt = counts.get("C", 0)
    h_cnt = counts.get("H", 0)
    n_cnt = counts.get("N", 0)
    o_cnt = counts.get("O", 0)
    p_cnt = counts.get("P", 0)
    s_cnt = counts.get("S", 0)
    b_cnt = counts.get("B", 0)
    si_cnt = counts.get("Si", 0)
    halo_cnt = (
        counts.get("F", 0)
        + counts.get("Cl", 0)
        + counts.get("Br", 0)
        + counts.get("I", 0)
    )

    mass_term = 0.5 * (cand.ppm_error / sigma_ppm) ** 2
    prior = 0.25 * n_cnt + 0.8 * (p_cnt + s_cnt + b_cnt + si_cnt) + 0.35 * halo_cnt
    denom_c = float(max(c_cnt, 1))
    h_c = h_cnt / denom_c
    if h_c > 2.2:
        prior += 2.0 * (h_c - 2.2)
    elif h_c < 0.5:
        prior += 2.0 * (0.5 - h_c)
    hetero_ratio = (n_cnt + o_cnt + p_cnt + s_cnt) / denom_c
    if hetero_ratio > 1.0:
        prior += 3.0 * (hetero_ratio - 1.0)
    if cand.from_db_union:
        prior -= 0.5
    return float(mass_term + prior)


def enumerate_formulas(
    target_mass: float,
    ppm_tol: float = 15.0,
    allowed_elements: Sequence[str] = CORE_ELEMENTS,
    observed_adducts: Sequence[str] = (),
    db_formula_set: Sequence[tuple[str, float]] | None = None,
    max_counts: Mapping[str, int] | None = None,
    relaxed_np: bool = True,
    auto_widen_ppm: float = 25.0,
    max_candidates: int = 512,
) -> list[FormulaCandidate]:
    """Enumerate valid neutral formulas within mass tolerance plus optional DB union."""
    if target_mass <= 0.0:
        raise ValueError(f"target_mass must be positive, got {target_mass}")
    if ppm_tol <= 0.0:
        raise ValueError(f"ppm_tol must be positive, got {ppm_tol}")

    min_atoms = _merge_min_atoms(observed_adducts)
    caps = dict(_DEFAULT_MAX_COUNTS)
    if max_counts is not None:
        caps.update(max_counts)

    raw_hits = _enumerate_single_mass(
        target_mass=target_mass,
        ppm_tol=ppm_tol,
        allowed_elements=allowed_elements,
        min_atoms=min_atoms,
        max_counts=caps,
        relaxed_np=relaxed_np,
    )
    effective_ppm = float(ppm_tol)
    if not raw_hits and auto_widen_ppm > ppm_tol:
        effective_ppm = float(auto_widen_ppm)
        raw_hits = _enumerate_single_mass(
            target_mass=target_mass,
            ppm_tol=effective_ppm,
            allowed_elements=allowed_elements,
            min_atoms=min_atoms,
            max_counts=caps,
            relaxed_np=relaxed_np,
        )

    by_formula: dict[str, FormulaCandidate] = {}
    for f_str, counts, exact_m, err_ppm in raw_hits:
        by_formula[f_str] = FormulaCandidate(
            formula=f_str,
            counts=counts,
            exact_mass=exact_m,
            ppm_error=err_ppm,
            rdbe=compute_rdbe(counts),
            from_db_union=False,
        )

    if db_formula_set:
        db_tol_da = max(0.002, max(effective_ppm, auto_widen_ppm) * 1.0e-6 * target_mass)
        for db_formula, db_mass in db_formula_set:
            if abs(db_mass - target_mass) > db_tol_da:
                continue
            try:
                counts = parse_formula(db_formula)
            except ValueError:
                continue
            if any(counts.get(elem, 0) < req for elem, req in min_atoms.items()):
                continue
            canon_f = format_hill_formula(counts)
            if not canon_f or canon_f in by_formula:
                continue
            exact_m = exact_neutral_mass_from_formula(counts)
            by_formula[canon_f] = FormulaCandidate(
                formula=canon_f,
                counts=counts,
                exact_mass=exact_m,
                ppm_error=ppm_error(target_mass, exact_m),
                rdbe=compute_rdbe(counts),
                from_db_union=True,
            )

    sigma_ppm = max(5.0, effective_ppm / 3.0)
    ranked = sorted(
        by_formula.values(),
        key=lambda cand: (_formula_rank_cost(cand, sigma_ppm), abs(cand.ppm_error), cand.formula),
    )
    return ranked[:max_candidates]


def _best_subformula_abs_ppm(
    target_neutral_mass: float,
    obs_ion_mz: float,
    electron_corr: float,
    pool_counts: Mapping[str, int],
    tol_da: float,
    check_rdbe: bool = True,
) -> float | None:
    """Return smallest abs ppm error if any 0 <= sub <= pool_counts matches within tol_da."""
    max_pool_mass = exact_neutral_mass_from_formula(pool_counts)
    if target_neutral_mass < -tol_da or target_neutral_mass > max_pool_mass + tol_da:
        return None

    elems = [e for e, cnt in pool_counts.items() if cnt > 0 and e != "H"]
    h_pool = pool_counts.get("H", 0)
    m_h = ATOMIC_MASSES["H"]

    # Search the lighter complement when target exceeds half of the parent pool.
    search_loss = target_neutral_mass > 0.5 * max_pool_mass
    goal_mass = (max_pool_mass - target_neutral_mass) if search_loss else target_neutral_mass
    goal_lo = goal_mass - tol_da
    goal_hi = goal_mass + tol_da
    if goal_hi < -1e-9:
        return None

    elems.sort(key=lambda e: ATOMIC_MASSES[e], reverse=True)
    n_elems = len(elems)
    elem_masses = [ATOMIC_MASSES[e] for e in elems]
    elem_caps = [pool_counts[e] for e in elems]

    suffix_max = [0.0] * (n_elems + 1)
    for idx in range(n_elems - 1, -1, -1):
        suffix_max[idx] = suffix_max[idx + 1] + elem_caps[idx] * elem_masses[idx]
    max_h_mass = h_pool * m_h

    chosen = [0] * n_elems
    best_abs_ppm: float | None = None

    def _dfs(idx: int, curr_m: float) -> None:
        nonlocal best_abs_ppm
        if curr_m > goal_hi:
            return
        if curr_m + suffix_max[idx] + max_h_mass < goal_lo:
            return
        if idx == n_elems:
            h_lo = max(0, math.ceil((goal_lo - curr_m) / m_h))
            h_hi = min(h_pool, math.floor((goal_hi - curr_m) / m_h))
            if h_lo > h_hi:
                return
            for h_val in range(h_lo, h_hi + 1):
                sub_counts = {
                    elems[i]: (pool_counts[elems[i]] - chosen[i] if search_loss else chosen[i])
                    for i in range(n_elems)
                }
                sub_counts["H"] = (h_pool - h_val) if search_loss else h_val
                if sum(sub_counts.values()) == 0:
                    continue
                if check_rdbe and compute_rdbe(sub_counts) < -1.0:
                    continue
                cand_neutral_mass = (
                    max_pool_mass - (curr_m + h_val * m_h)
                    if search_loss
                    else (curr_m + h_val * m_h)
                )
                cand_mz = cand_neutral_mass - electron_corr
                if cand_mz <= 0.0:
                    continue
                abs_ppm = abs(ppm_error(obs_ion_mz, cand_mz))
                if best_abs_ppm is None or abs_ppm < best_abs_ppm:
                    best_abs_ppm = abs_ppm
            return

        e_mass = elem_masses[idx]
        cap = min(elem_caps[idx], int((goal_hi - curr_m) // e_mass))
        for cnt in range(cap, -1, -1):
            chosen[idx] = cnt
            _dfs(idx + 1, curr_m + cnt * e_mass)
            if best_abs_ppm is not None and best_abs_ppm < 2.0:
                break
        chosen[idx] = 0

    _dfs(0, 0.0)
    return best_abs_ppm


def _channel_pool_counts(
    formula_counts: Mapping[str, int],
    spec: AdductSpec,
) -> list[dict[str, int]]:
    pools: list[dict[str, int]] = []
    # Base de-adducted carrier pool (+H in positive mode, -H in negative mode).
    q0_pool = dict(formula_counts)
    if spec.ion_mode == "positive":
        if spec.canonical_name == "[M]+":
            pass
        else:
            q0_pool["H"] = q0_pool.get("H", 0) + 1
    else:
        if spec.canonical_name != "[M]-":
            q0_pool["H"] = max(0, q0_pool.get("H", 0) - 1)
    if any(spec.precursor_element_delta.get(k, 0) < 0 for k in ("O", "H")):
        adjusted = dict(formula_counts)
        for elem, delta in spec.precursor_element_delta.items():
            adjusted[elem] = adjusted.get(elem, 0) + delta
        if all(v >= 0 for v in adjusted.values()):
            pools.append(adjusted)
        else:
            pools.append(q0_pool)
    else:
        pools.append(q0_pool)

    if spec.has_carrier_channel and spec.q1_element_delta:
        q1_pool = dict(formula_counts)
        for elem, delta in spec.q1_element_delta.items():
            q1_pool[elem] = q1_pool.get(elem, 0) + delta
        if all(v >= 0 for v in q1_pool.values()):
            pools.append(q1_pool)
    return pools


def score_formula_subformula_coverage(
    formula_counts: Mapping[str, int],
    peak_mzs: Sequence[float] | np.ndarray,
    peak_ints: Sequence[float] | np.ndarray,
    adduct: str,
    iso_flags: Sequence[bool] | np.ndarray | None = None,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.005,
) -> SubformulaCoverageResult:
    """Measure non-isotope MS2 intensity explained by valid subformulas under adduct."""
    spec = get_adduct_spec(adduct)
    if spec is None:
        raise ValueError(f"Unsupported adduct for subformula scoring: {adduct!r}")

    mzs = np.asarray(peak_mzs, dtype=np.float64)
    ints = np.asarray(peak_ints, dtype=np.float64)
    if len(mzs) != len(ints):
        raise ValueError("peak_mzs and peak_ints must have equal length")

    if iso_flags is None:
        non_iso = np.ones(len(mzs), dtype=bool)
    else:
        non_iso = ~np.asarray(iso_flags, dtype=bool)

    valid_mask = non_iso & (mzs > 0.0) & (ints > 0.0)
    if not np.any(valid_mask):
        return SubformulaCoverageResult(0.0, 0, 0, 0.0)

    eval_mzs = mzs[valid_mask]
    eval_ints = ints[valid_mask]
    total_int = float(np.sum(eval_ints))
    pools = _channel_pool_counts(formula_counts, spec)
    electron_corr = float(spec.charge) * ELECTRON_MASS

    explained_int = 0.0
    explained_count = 0
    weighted_ppm_sum = 0.0

    for mz_val, int_val in zip(eval_mzs, eval_ints, strict=True):
        tol_da = max(min_da_tol, ppm_tol * 1.0e-6 * float(mz_val))
        matched = False
        best_abs_ppm = ppm_tol

        for _, slot_mz in spec.adduct_ion_slots:
            if abs(float(mz_val) - slot_mz) <= tol_da:
                matched = True
                best_abs_ppm = min(best_abs_ppm, abs(ppm_error(float(mz_val), slot_mz)))

        if not matched:
            neutral_target = float(mz_val) + electron_corr
            for pool in pools:
                err_ppm = _best_subformula_abs_ppm(
                    target_neutral_mass=neutral_target,
                    obs_ion_mz=float(mz_val),
                    electron_corr=electron_corr,
                    pool_counts=pool,
                    tol_da=tol_da,
                    check_rdbe=True,
                )
                if err_ppm is not None:
                    matched = True
                    best_abs_ppm = min(best_abs_ppm, err_ppm)

        if matched:
            explained_int += float(int_val)
            explained_count += 1
            weighted_ppm_sum += float(int_val) * best_abs_ppm

    frac = float(explained_int / total_int) if total_int > 0.0 else 0.0
    mean_ppm = float(weighted_ppm_sum / explained_int) if explained_int > 0.0 else 0.0
    return SubformulaCoverageResult(
        explained_intensity_fraction=frac,
        explained_peaks=explained_count,
        total_non_iso_peaks=len(eval_mzs),
        weighted_mean_abs_ppm=mean_ppm,
    )
