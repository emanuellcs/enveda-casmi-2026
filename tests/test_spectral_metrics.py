"""Tests for Flash Spectral Entropy, Modified Cosine, and residual metrics."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon

from specworld.chemistry.spectral_metrics import (
    apply_entropy_weight,
    match_peaks_greedy,
    modified_cosine_similarity,
    shannon_entropy,
    spectral_entropy_similarity,
    spectral_entropy_similarity_vectors,
    unexplained_intensity_residual,
)


def test_spectral_entropy_jsd_equivalence_and_bounds() -> None:
    """Verify 1 - sim equals base-2 JSD^2 and satisfies [0, 1], symmetry, and identity."""
    rng = np.random.default_rng(42)
    for _ in range(10):
        p = rng.dirichlet(np.ones(16))
        q = rng.dirichlet(np.ones(16))
        sim_pq = spectral_entropy_similarity_vectors(p, q, apply_power_weight=False)
        sim_qp = spectral_entropy_similarity_vectors(q, p, apply_power_weight=False)
        expected_jsd = float(jensenshannon(p, q, base=2.0) ** 2)
        assert sim_pq == pytest.approx(1.0 - expected_jsd, abs=1.0e-6)
        assert sim_pq == pytest.approx(sim_qp, abs=1.0e-12)
        assert 0.0 <= sim_pq <= 1.0

    p_self = np.array([0.5, 0.3, 0.2])
    assert spectral_entropy_similarity_vectors(p_self, p_self) == pytest.approx(1.0)
    assert spectral_entropy_similarity_vectors(
        np.array([1.0, 0.0]), np.array([0.0, 1.0])
    ) == pytest.approx(0.0)


def test_zero_preserving_shifted_entropy_weight() -> None:
    """Verify shifted power transform preserves exact zeros and triggers below S < 3."""
    sparse_vec = np.array([0.9, 0.1, 0.0, 0.0])
    assert shannon_entropy(sparse_vec) < 3.0
    weighted = apply_entropy_weight(sparse_vec, eps=1.0e-5)
    assert weighted[2] == 0.0
    assert weighted[3] == 0.0
    assert float(np.sum(weighted)) == pytest.approx(1.0)
    assert weighted[1] > sparse_vec[1]

    flat_vec = np.ones(30, dtype=np.float64) / 30.0
    assert shannon_entropy(flat_vec) > 3.0
    assert np.allclose(apply_entropy_weight(flat_vec, eps=1.0e-5), flat_vec)


def test_peak_list_spectral_entropy_with_ppm_jitter_and_precursor() -> None:
    """Verify peak-list Flash entropy retains precursor peaks and tolerates ppm jitter."""
    mzs_a = np.array([77.0402, 101.0400, 119.0495, 143.0493, 165.0696, 253.0499])
    ints_a = np.array([0.26, 0.62, 1.00, 0.99, 0.19, 0.06])
    mzs_b = mzs_a * (1.0 + 5.0e-6)
    sim = spectral_entropy_similarity(mzs_a, ints_a, mzs_b, ints_a, ppm_tol=15.0)
    assert sim == pytest.approx(1.0, abs=1.0e-6)

    # Disjoint spectra yield zero similarity.
    assert spectral_entropy_similarity(
        mzs_a, ints_a, np.array([300.1, 310.2]), np.array([0.5, 0.5])
    ) == pytest.approx(0.0)

    matches = match_peaks_greedy(mzs_a, ints_a, mzs_b, ints_a, ppm_tol=15.0)
    assert len(matches) == len(mzs_a)


def test_modified_cosine_similarity_for_methylated_analog() -> None:
    """Verify Modified Cosine aligns both unshifted and +CH2 precursor-shifted peaks."""
    mzs_parent = np.array([100.0500, 150.0700, 255.0652])
    ints_parent = np.array([0.4, 1.0, 0.2])
    prec_parent = 255.0652

    ch2_shift = 14.01565
    mzs_methyl = np.array([100.0500, 150.0700 + ch2_shift, 255.0652 + ch2_shift])
    ints_methyl = np.array([0.4, 1.0, 0.2])
    prec_methyl = prec_parent + ch2_shift

    score, n_matched = modified_cosine_similarity(
        mzs_parent,
        ints_parent,
        prec_parent,
        mzs_methyl,
        ints_methyl,
        prec_methyl,
        ppm_tol=15.0,
    )
    assert n_matched == 3
    assert score == pytest.approx(1.0, abs=1.0e-6)


def test_unexplained_intensity_residual_ignores_isotopes() -> None:
    """Verify residual R(G) excludes isotope peaks and detects unexplained intensity."""
    obs_mzs = np.array([119.0495, 120.0529, 143.0493, 199.9999])
    obs_ints = np.array([1.0, 0.10, 0.5, 0.5])
    iso_flags = np.array([False, True, False, False])
    basis_mzs = np.array([119.0502, 143.0502])

    # Non-isotope intensities: 1.0 + 0.5 + 0.5 = 2.0; unexplained 199.9999 = 0.5 -> R(G) = 0.25.
    res = unexplained_intensity_residual(obs_mzs, obs_ints, basis_mzs, iso_flags=iso_flags)
    assert res == pytest.approx(0.25)

    # All non-isotope peaks explained -> R(G) == 0.0.
    res_clean = unexplained_intensity_residual(
        obs_mzs[:3], obs_ints[:3], basis_mzs, iso_flags=iso_flags[:3]
    )
    assert res_clean == pytest.approx(0.0)
