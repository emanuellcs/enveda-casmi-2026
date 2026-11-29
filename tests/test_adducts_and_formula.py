"""Tests for CODATA-2018 adduct arithmetic, consensus mass, and formula engine."""

from __future__ import annotations

import time

import numpy as np
import pytest

from specworld.chemistry.adducts import (
    OTHER_ADDUCT_ID,
    TEST_ADDUCT_SPECS,
    canonicalize_adduct_name,
    compatible_cross_adducts,
    get_adduct_id,
    is_test_adduct,
    neutral_mass_to_precursor_mz,
    precursor_mz_to_neutral_mass,
)
from specworld.chemistry.formula import (
    SpectrumMassObs,
    compute_consensus_neutral_mass,
    compute_rdbe,
    enumerate_formulas,
    exact_neutral_mass_from_formula,
    parse_formula,
    satisfies_golden_rules,
    score_formula_subformula_coverage,
)

# Ground-truth Chrysin (C15H10O4, mass 254.0579088 Da) verified via adduct-mass skill.
CHRYSIN_NEUTRAL_MASS = 254.0579088
PLUGIN_VERIFIED_DELTAS: dict[str, tuple[str, int, float, float]] = {
    "[M+H]+": ("[M+H]+", 1, 1.00727645, 255.065185),
    "[M+NH4]+": ("[M+NH4]+", 1, 18.03382555, 272.091734),
    "[M-H2O+H]+": ("[M+H-H2O]+", 1, -17.00328823, 237.054621),
    "[M-2H2O+H]+": ("[M+H-2H2O]+", 1, -35.01385292, 219.044056),
    "[M+Na]+": ("[M+Na]+", 1, 22.98922070, 277.047130),
    "[M+K]+": ("[M+K]+", 1, 38.96315791, 293.021067),
    "[M-H]-": ("[M-H]-", -1, -1.00727645, 253.050632),
    "[M-H2O-H]-": ("[M-H2O-H]-", -1, -19.01784114, 235.040068),
    "[M+CH2O2-H]-": ("[M+FA-H]-", -1, 44.99820285, 299.056112),
    "[M+Cl]-": ("[M+Cl]-", -1, 34.96940126, 289.027310),
}


def test_all_10_test_adducts_match_codata2018_plugin() -> None:
    """Verify exact deltas, aliases, and round-trip mass conversion for all 10 test adducts."""
    assert len(TEST_ADDUCT_SPECS) == 10
    for comp_name, (canon_name, charge, delta, expected_mz) in PLUGIN_VERIFIED_DELTAS.items():
        assert canonicalize_adduct_name(comp_name) == canon_name
        assert is_test_adduct(comp_name)
        assert 0 <= get_adduct_id(comp_name) < OTHER_ADDUCT_ID

        mz = neutral_mass_to_precursor_mz(CHRYSIN_NEUTRAL_MASS, comp_name)
        assert mz == pytest.approx(expected_mz, abs=1.0e-6)
        recovered = precursor_mz_to_neutral_mass(mz, comp_name)
        assert recovered == pytest.approx(CHRYSIN_NEUTRAL_MASS, abs=1.0e-8)
        assert mz * abs(charge) - recovered == pytest.approx(delta, abs=1.0e-7)

    assert canonicalize_adduct_name("[M+HCOO]-") == "[M+FA-H]-"
    assert canonicalize_adduct_name("[M+OAc]-") == "[M+Hac-H]-"
    assert get_adduct_id("[M+Hac-H]-") == OTHER_ADDUCT_ID
    assert not is_test_adduct("[M+Hac-H]-")
    assert "[M-H]-" in compatible_cross_adducts("[M+CH2O2-H]-")
    assert "[M+H]+" in compatible_cross_adducts("[M+NH4]+")


def test_rdbe_with_monovalent_carriers_and_saturated_lipids() -> None:
    """Verify RDBE calculation on saturated alkanes/lipids and monovalent Na/K/Cl."""
    palmitic = parse_formula("C16H32O2")
    assert compute_rdbe(palmitic) == pytest.approx(1.0)
    assert satisfies_golden_rules(palmitic)

    hexadecane = parse_formula("C16H34")
    assert compute_rdbe(hexadecane) == pytest.approx(0.0)
    assert satisfies_golden_rules(hexadecane)

    sodiated_hexadecane = {"C": 16, "H": 34, "Na": 1}
    assert compute_rdbe(sodiated_hexadecane) == pytest.approx(-0.5)


def test_consensus_neutral_mass_outlier_rejection_and_clusters() -> None:
    """Verify consensus mass resists high-ppm outliers and detects bimodal clusters."""
    obs = [
        SpectrumMassObs(
            neutral_mass_to_precursor_mz(CHRYSIN_NEUTRAL_MASS, "[M+H]+") * (1.0 + 3.0e-6),
            "[M+H]+",
            base_peak_intensity=1.5e5,
        ),
        SpectrumMassObs(
            neutral_mass_to_precursor_mz(CHRYSIN_NEUTRAL_MASS, "[M+CH2O2-H]-") * (1.0 - 2.0e-6),
            "[M+CH2O2-H]-",
            base_peak_intensity=8.0e4,
        ),
        SpectrumMassObs(
            neutral_mass_to_precursor_mz(CHRYSIN_NEUTRAL_MASS, "[M+Na]+") * (1.0 + 80.0e-6),
            "[M+Na]+",
            base_peak_intensity=5.0e3,
        ),
    ]
    res = compute_consensus_neutral_mass(obs, outlier_ppm=25.0)
    assert res.inlier_indices == (0, 1)
    assert res.outlier_indices == (2,)
    assert abs(res.consensus_mass - CHRYSIN_NEUTRAL_MASS) / CHRYSIN_NEUTRAL_MASS * 1.0e6 < 3.5

    bimodal = [
        SpectrumMassObs(255.0652, "[M+H]+", base_peak_intensity=5.0e4),
        SpectrumMassObs(255.0653, "[M+H]+", base_peak_intensity=5.0e4),
        SpectrumMassObs(280.1000, "[M+H]+", base_peak_intensity=2.0e4),
        SpectrumMassObs(280.1002, "[M+H]+", base_peak_intensity=2.0e4),
    ]
    res_bi = compute_consensus_neutral_mass(bimodal, outlier_ppm=25.0)
    assert len(res_bi.secondary_masses) == 1


@pytest.mark.parametrize(
    ("formula", "elements", "adducts"),
    [
        ("C15H10O4", ("C", "H", "N", "O", "P", "S"), ("[M-H]-",)),
        ("C8H10N4O2", ("C", "H", "N", "O", "P", "S"), ("[M+H]+",)),
        ("C6H12O6", ("C", "H", "N", "O", "P", "S"), ("[M+Na]+", "[M-H2O+H]+")),
        ("C27H30O16", ("C", "H", "N", "O", "P", "S"), ("[M+H]+",)),
        ("C27H46O", ("C", "H", "N", "O", "P", "S"), ("[M-H2O+H]+", "[M-2H2O+H]+")),
        ("C37H67NO13", ("C", "H", "N", "O", "P", "S"), ("[M+H]+",)),
        ("C56H92O28", ("C", "H", "N", "O", "P", "S"), ("[M+Na]+",)),
        ("C17H16F3NO3", ("C", "H", "N", "O", "P", "S", "F"), ("[M+H]+",)),
        ("C14H15ClO4S", ("C", "H", "N", "O", "P", "S", "Cl"), ("[M-H]-",)),
        ("C10H14N5O7P", ("C", "H", "N", "O", "P", "S"), ("[M-H]-",)),
    ],
)
def test_formula_enumeration_natural_product_range(
    formula: str,
    elements: tuple[str, ...],
    adducts: tuple[str, ...],
) -> None:
    """Verify exact formula recovery across 157-1159 Da natural products and latency."""
    counts = parse_formula(formula)
    exact_m = exact_neutral_mass_from_formula(counts)
    obs_m = exact_m * (1.0 + 4.0e-6)
    t0 = time.perf_counter()
    cands = enumerate_formulas(
        target_mass=obs_m,
        ppm_tol=15.0,
        allowed_elements=elements,
        observed_adducts=adducts,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0
    found = {c.formula for c in cands}
    if formula == "C27H46O":
        # Cholesterol has only 1 oxygen, so [M-2H2O+H]+ requires O >= 2 and filters it out.
        assert formula not in found
    else:
        assert formula in found


def test_formula_db_union_and_chrysin_subformula_coverage() -> None:
    """Verify DB union hook and Chrysin Figure 1 subformula intensity coverage."""
    exotic_formula = "C12H22O11"
    exotic_mass = exact_neutral_mass_from_formula(parse_formula(exotic_formula))
    cands = enumerate_formulas(
        target_mass=exotic_mass,
        ppm_tol=10.0,
        allowed_elements=("C", "H", "N"),
        db_formula_set=[(exotic_formula, exotic_mass)],
    )
    assert any(c.formula == exotic_formula and c.from_db_union for c in cands)

    chrysin_counts = parse_formula("C15H10O4")
    fig1_mzs = np.array([77.0402, 101.0400, 119.0495, 143.0493, 165.0696, 253.0499])
    fig1_ints = np.array([0.26, 0.62, 1.00, 0.99, 0.19, 0.06])
    cov = score_formula_subformula_coverage(
        chrysin_counts,
        fig1_mzs,
        fig1_ints,
        adduct="[M-H]-",
        ppm_tol=15.0,
    )
    assert cov.explained_peaks == 6
    assert cov.explained_intensity_fraction == pytest.approx(1.0)


def test_formula_nops_filtering_and_prior_ranking() -> None:
    """Verify Fiehn NOPS filtering and chemical-prior ranking at high mass (~1212 Da)."""
    assert not satisfies_golden_rules(parse_formula("C27H85N30O18P2S2"))
    assert satisfies_golden_rules(parse_formula("C10H16N5O13P3"))
    assert satisfies_golden_rules(parse_formula("C56H92O28"))

    target = exact_neutral_mass_from_formula(parse_formula("C56H92O28")) * (1.0 + 4.0e-6)
    cands = enumerate_formulas(
        target_mass=target,
        ppm_tol=15.0,
        allowed_elements=("C", "H", "N", "O", "P", "S"),
        observed_adducts=("[M+Na]+",),
    )
    top_50 = [c.formula for c in cands[:50]]
    assert "C56H92O28" in top_50
