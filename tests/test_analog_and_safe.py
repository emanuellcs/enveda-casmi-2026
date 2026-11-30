"""Tests for Delta-F enzymatic/MMP editing, anti-Bredt filter, 128 SAFE codec, and Engine C."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

from specworld.chemistry.analog_transforms import (
    ENZYMATIC_TRANSFORMS,
    AnalogTransformBank,
    MMPTransformBank,
    apply_transform_rule,
    compute_formula_delta,
    compute_sa_score,
    generate_regioisomer_shifts,
    has_anti_bredt_strain,
    mine_single_cut_mmps,
    mol_formula_counts,
)
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.fingerprints import FP_TOTAL_BITS
from specworld.chemistry.safe_codec import (
    BOS_TOKEN_ID,
    DELTA_TABLE,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    SAFE_VOCAB,
    SAFE_VOCAB_SIZE,
    TOKEN_IS_ATOM,
    decode_safe,
    detokenize_safe,
    encode_safe,
    export_vocab_json,
    extract_safe_core_span,
    formula_to_heavy_vec,
    load_vocab_json,
    sequential_budget_commit_sample_from_logits,
    tokenize_safe,
)
from specworld.chemistry.subformula_basis import HEAVY_ELEMENTS
from specworld.retrieval import (
    AnalogEditsConfig,
    AnalogSeed,
    EngineCGenerator,
    SafeSampledCandidate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

CHRYSIN_SMILES = "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12"
APIGENIN_SMILES = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"


def test_analog_and_safe_have_zero_torch_imports() -> None:
    """Verify chemistry analog/SAFE and Engine C modules never import Torch."""
    forbidden = {"torch", "pytorch_lightning", "lightning", "cuda", "triton"}
    paths = [
        REPO_ROOT / "src" / "specworld" / "chemistry" / "analog_transforms.py",
        REPO_ROOT / "src" / "specworld" / "chemistry" / "safe_codec.py",
        REPO_ROOT / "src" / "specworld" / "retrieval" / "analog_generator.py",
    ]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden
                assert not node.module.startswith("specworld.models")

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, specworld.retrieval.analog_generator, "
                "specworld.chemistry.analog_transforms, specworld.chemistry.safe_codec; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        check=True,
    )


def test_all_enzymatic_smarts_exact_stoichiometry_and_anti_bredt() -> None:
    """Validate every single-reactant SMARTS delta and Bredt bridgehead strain filter."""
    substrates = [
        CHRYSIN_SMILES,
        "CC(C)CCC(O)CC(C)C(=O)O",
        "Cc1c[nH]c2cc(O)c(N)c(F)c21",
        "Cn1cc(NC(=O)C)c2cc(Cl)ccc21",
        "COc1cc(CC=C(C)C)cc(C=O)c1OCC",
        "O=C(C)Oc1ccc(OC2OC(CO)C(O)C(O)C2O)cc1",
        "O=S(=O)(O)Oc1ccc(OP(=O)(O)O)cc1",
        "CCCCCCCC(=O)CC(=O)C",
        "CCCC(O)CC(=O)O",
        "c1cc(CC=C(C)C)[nH]c1",
        "CN(C)Cc1ccccc1",
        "CNCc1ccccc1",
        "OCC1=CC=CC=C1",
    ]
    sub_mols = [canonicalize_mol_2d(s).mol for s in substrates]  # type: ignore[union-attr]

    assert len(ENZYMATIC_TRANSFORMS) >= 45
    unmatched: list[str] = []
    for rule in ENZYMATIC_TRANSFORMS:
        rxn = rule.compile()
        assert rxn.GetNumReactantTemplates() == 1
        assert rxn.GetNumProductTemplates() == 1
        fired = False
        for smol in sub_mols:
            src_counts = mol_formula_counts(smol)
            prods = apply_transform_rule(smol, rule, max_products=8)
            for prod in prods:
                fired = True
                assert (
                    compute_formula_delta(src_counts, mol_formula_counts(prod.mol)) == rule.delta
                )
        if not fired:
            unmatched.append(rule.name)
    assert not unmatched, f"Enzymatic SMARTS rules failed to match any substrate: {unmatched}"

    # Bredt strain cases (bridgehead alkenes S <= 6 rejected; S >= 7 / non-bridgehead allowed).
    norborn_1_ene = Chem.MolFromSmiles("C12=CCC(C1)CC2")
    bicyclo222_1_ene = Chem.MolFromSmiles("C12=CCC(CC1)CC2")
    cycloheptyne = Chem.MolFromSmiles("C1#CCCCCC1")
    norborn_2_ene = Chem.MolFromSmiles("C1=CC2CCC1C2")
    bicyclo331_1_ene = Chem.MolFromSmiles("C12=CCCC(CCC1)C2")
    camphor = Chem.MolFromSmiles("CC1(C)C2CCC1(C)C(=O)C2")
    adamantane = Chem.MolFromSmiles("C1C2CC3CC1CC(C2)C3")
    chrysin_m = Chem.MolFromSmiles(CHRYSIN_SMILES)
    assert norborn_1_ene and bicyclo222_1_ene and cycloheptyne and norborn_2_ene
    assert bicyclo331_1_ene and camphor and adamantane and chrysin_m

    assert has_anti_bredt_strain(norborn_1_ene) is True
    assert has_anti_bredt_strain(bicyclo222_1_ene) is True
    assert has_anti_bredt_strain(cycloheptyne) is True
    assert has_anti_bredt_strain(norborn_2_ene) is False
    assert has_anti_bredt_strain(bicyclo331_1_ene) is False
    assert has_anti_bredt_strain(camphor) is False
    assert has_anti_bredt_strain(adamantane) is False
    assert has_anti_bredt_strain(chrysin_m) is False
    assert 1.0 <= compute_sa_score(chrysin_m) <= 7.5


def test_mmp_mining_regioisomer_two_step_beam_and_engine_c(tmp_path: Path) -> None:
    """Verify MMP DeltaF mining, regioisomer shifts, 2-step beam edits, and EngineCGenerator."""
    # Flavone & benzamide cores sharing R-group pairs with >= 2 support.
    train_series = [
        "O=c1cc(-c2ccc(O)cc2)oc2ccccc12",
        "O=c1cc(-c2ccc(OC)cc2)oc2ccccc12",
        "O=c1cc(-c2ccc(F)cc2)oc2ccccc12",
        "O=C(O)c1ccc(O)cc1",
        "O=C(O)c1ccc(OC)cc1",
        "O=C(O)c1ccc(F)cc1",
        "O=c1cc(-c2ccc(O)c(O)c2)oc2ccccc12",
        "COc1ccc(C(=O)N)cc1",  # extra scaffold
    ]
    heldout = canonicalize_mol_2d("O=c1cc(-c2ccc(OC)c(O)c2)oc2ccccc12")
    assert heldout is not None
    # Note: heldout shares another core or could be in train_series if unpurged.
    mmp_bank = mine_single_cut_mmps(
        train_series + [heldout.canonical_smiles],
        exclude_ik14s={heldout.ik14},
        max_rules=500,
        min_support=2,
        max_rgroup_heavy=10,
    )
    assert len(mmp_bank.rules) >= 2
    mmp_json = tmp_path / "mmps.json"
    mmp_bank.save_json(mmp_json)
    reloaded = MMPTransformBank.load_json(mmp_json)
    assert len(reloaded.rules) == len(mmp_bank.rules)

    # Apply MMP O-methylation (+CH2) cleanly onto Apigenin.
    apigenin = canonicalize_mol_2d(APIGENIN_SMILES)
    assert apigenin is not None
    methylated = reloaded.apply_for_delta(apigenin.mol, target_delta=(("C", 1), ("H", 2)))
    assert methylated
    assert all(m.molecular_formula == "C16H12O5" for m in methylated)

    # Regioisomer shifts preserve exact formula (DeltaF == 0) with new IK14.
    chrysin = canonicalize_mol_2d(CHRYSIN_SMILES)
    assert chrysin is not None
    regios = generate_regioisomer_shifts(chrysin.mol, max_variants=8)
    assert regios
    assert all(r.molecular_formula == "C15H10O4" and r.ik14 != chrysin.ik14 for r in regios)

    # 2-step meet-in-the-middle beam search: Chrysin (C15H10O4) -> C16H12O5 (+O then +CH2).
    bank = AnalogTransformBank(mmp_bank=reloaded)
    beam_hits = bank.beam_search_two_step(
        seeds=[chrysin],
        target_counts={"C": 16, "H": 12, "O": 5},
        score_fn=lambda st: float(len(st.canonical_smiles)),
        beam_width=16,
        max_outputs=20,
    )
    assert any(p.edit_steps == 2 and p.structure.molecular_formula == "C16H12O5" for p in beam_hits)

    # Full EngineCGenerator integrating C1 + mock C2 sampler + validation filters.
    acacetin = canonicalize_mol_2d("COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1")
    assert acacetin is not None

    class _MockSampler:
        def sample(
            self,
            target_heavy_vec: np.ndarray,
            h_count: int,
            rdbe: float,
            z_mol: np.ndarray | None,
            fp_probs: np.ndarray,
            num_samples: int,
            scaffold_safe_blocks: list[str] | tuple[str, ...] | None = None,
        ) -> list[SafeSampledCandidate]:
            _ = (
                target_heavy_vec,
                h_count,
                rdbe,
                z_mol,
                fp_probs,
                num_samples,
                scaffold_safe_blocks,
            )
            return [
                SafeSampledCandidate(smiles=acacetin.canonical_smiles, nll=0.4, anchored=True),
                SafeSampledCandidate(smiles="C12=CCC(C1)CC2", nll=0.1, anchored=False),  # Bredt
                SafeSampledCandidate(smiles="CCO", nll=0.2, anchored=False),  # Wrong formula
                SafeSampledCandidate(smiles=heldout.canonical_smiles, nll=0.1, anchored=False),
            ]

    gen = EngineCGenerator(cfg=AnalogEditsConfig(max_c1_candidates=20), mmp_bank=reloaded)
    fp_logits = np.zeros((FP_TOTAL_BITS,), dtype=np.float32)
    seeds = [
        AnalogSeed(
            metric_ik14=chrysin.ik14,
            canonical_smiles=chrysin.canonical_smiles,
            formula=chrysin.molecular_formula,
            exact_mass=chrysin.exact_neutral_mass,
            analog_score=0.95,
            source="engine_a",
        )
    ]
    cands = gen.generate_candidates(
        seeds=seeds,
        target_formulas=["C16H12O5"],
        neutral_mass=acacetin.exact_neutral_mass,
        z_mol=None,
        fp_logits=fp_logits,
        c2_sampler=_MockSampler(),
        exclude_ik14s={heldout.ik14},
    )
    iks = {c.metric_ik14 for c in cands}
    assert heldout.ik14 not in iks
    assert acacetin.ik14 in iks
    assert any(c.route_source == "engine_c1" for c in cands)
    assert any(c.route_source == "engine_c2" for c in cands)


def _generate_500_diverse_molecules() -> list[str]:
    cores = [
        "O=c1cc({r1})oc2c(O)c({r2})cc({r3})c12",
        "O=c1ccc2c({r1})cc({r2})c({r3})c2o1",
        "O=C({r1})c1ccc({r2})c({r3})c1",
        "c1ccc({r1})c({r2})c1CC({r3})",
        "c1cc2c(cc1{r1})[nH]c({r2})c2CC{r3}",
        "CC1CCC2C(CCC3C2CCC3{r1})C1{r2}",
    ]
    r_groups_1 = ["C", "CC", "O", "OC", "N", "NC(=O)C", "F", "Cl", "Br", "c1ccccc1", "C(=O)O"]
    r_groups_2 = ["H", "C", "O", "OC", "F", "Cl", "C#N", "S(=O)(=O)N", "CC=C(C)C"]
    r_groups_3 = ["H", "O", "OC", "F", "C(=O)C", "N", "CCC", "[Si](C)(C)C", "OP(=O)(O)O"]

    seen_iks: set[str] = set()
    smiles_list: list[str] = []
    # Explicit heterocyclic / organophosphorus / organoboron / iodinated test structures first.
    extras = [
        CHRYSIN_SMILES,
        APIGENIN_SMILES,
        "CN1CCN(C(=O)c2ccc(C(F)(F)F)cc2)CC1",
        "OB(O)c1ccc(OCc2ccccn2)cc1",
        "Ic1ccc(NC(=O)c2ccc(S(C)(=O)=O)cc2)cc1",
        "O=C(O)C(N)Cc1c[nH]c2ccccc12",
        "O=C1CCC2C3CCC4=CC(=O)CCC4(C)C3CCC12C",
        "OC1OC(CO)C(O)C(O)C1Oc1cc(O)c2c(=O)cc(-c3ccccc3)oc2c1",
    ]
    for smi in extras:
        canon = canonicalize_mol_2d(smi)
        if canon is not None and canon.ik14 not in seen_iks:
            seen_iks.add(canon.ik14)
            smiles_list.append(canon.canonical_smiles)

    for tmpl in cores:
        for r1 in r_groups_1:
            for r2 in r_groups_2:
                for r3 in r_groups_3:
                    cand_smi = tmpl.format(
                        r1=r1,
                        r2="" if r2 == "H" else r2,
                        r3="" if r3 == "H" else r3,
                    ).replace("()", "")
                    canon = canonicalize_mol_2d(cand_smi)
                    if canon is not None and canon.ik14 not in seen_iks:
                        seen_iks.add(canon.ik14)
                        smiles_list.append(canon.canonical_smiles)
                        if len(smiles_list) >= 500:
                            return smiles_list
    return smiles_list


def test_safe_128_vocab_and_500_molecule_roundtrip(tmp_path: Path) -> None:
    """Verify exact 128-token SAFE vocab, DELTA_TABLE, and 500-molecule lossless roundtrip."""
    assert SAFE_VOCAB_SIZE == 128
    assert len(SAFE_VOCAB) == 128
    assert DELTA_TABLE.shape == (128, len(HEAVY_ELEMENTS))
    row_sums = DELTA_TABLE.sum(axis=1)
    assert np.all(row_sums[:39] == 0)
    assert np.all(row_sums[39:] == 1)
    assert not np.any(TOKEN_IS_ATOM[:39])
    assert np.all(TOKEN_IS_ATOM[39:])

    vocab_path = tmp_path / "safe_vocab.json"
    export_vocab_json(vocab_path)
    assert tuple(load_vocab_json(vocab_path)) == SAFE_VOCAB

    molecules = _generate_500_diverse_molecules()
    assert len(molecules) == 500

    for smi in molecules:
        canon_orig = canonicalize_mol_2d(smi)
        assert canon_orig is not None
        safe_str = encode_safe(canon_orig.mol)
        tok_ids = tokenize_safe(safe_str, add_bos_eos=True)
        assert tok_ids[0] == BOS_TOKEN_ID and tok_ids[-1] == EOS_TOKEN_ID
        assert all(0 <= t < 128 for t in tok_ids)
        assert PAD_TOKEN_ID not in tok_ids and MASK_TOKEN_ID not in tok_ids

        detok = detokenize_safe(tok_ids)
        assert detok == safe_str
        decoded = decode_safe(tok_ids)
        assert decoded is not None and decoded.ik14 == canon_orig.ik14

        core_blk, core_ids = extract_safe_core_span(safe_str)
        assert core_blk and core_ids
        assert all(0 <= t < 128 for t in core_ids)


def test_sequential_budget_commit_500_random_formulas_and_logits() -> None:
    """Assert 100% heavy-atom exactness and 0 deadlocks on 500 random formula/logit rolls."""
    rng = np.random.default_rng(2026)

    for trial_i in range(500):
        c_cnt = int(rng.integers(4, 24))
        n_cnt = int(rng.integers(0, 5))
        o_cnt = int(rng.integers(1, 8))
        s_cnt = int(rng.integers(0, 2))
        p_cnt = int(rng.integers(0, 2))
        f_cnt = int(rng.integers(0, 4))
        cl_cnt = int(rng.integers(0, 2))
        counts: dict[str, int] = {"C": c_cnt, "H": 2 * c_cnt + 2 + n_cnt - f_cnt - cl_cnt}
        for sym, v in (
            ("N", n_cnt),
            ("O", o_cnt),
            ("S", s_cnt),
            ("P", p_cnt),
            ("F", f_cnt),
            ("Cl", cl_cnt),
        ):
            if v > 0:
                counts[sym] = v

        heavy_vec, _hc, _rdbe = formula_to_heavy_vec(counts)
        scaf_ids = (
            tokenize_safe("c1ccccc1", add_bos_eos=False)
            if trial_i % 2 == 1 and c_cnt >= 6
            else None
        )

        def _rand_logits(cur_ids: np.ndarray, step: int, total: int) -> np.ndarray:
            _ = (step, total)
            return rng.normal(loc=0.0, scale=2.0, size=(cur_ids.shape[0], 128)).astype(np.float32)

        gen_ids = sequential_budget_commit_sample_from_logits(
            target_heavy_vec=heavy_vec,
            logit_fn=_rand_logits,
            max_seq_len=160,
            num_steps=16,
            scaffold_token_ids=scaf_ids,
            rng=rng,
            temperature=1.0,
        )
        assert MASK_TOKEN_ID not in gen_ids
        summed = DELTA_TABLE[np.asarray(gen_ids, dtype=np.int64)].sum(axis=0)
        assert np.array_equal(summed, heavy_vec), f"Trial {trial_i} failed budget match"
        # Ensure detokenization before EOS/PAD still retains 100% of heavy atoms.
        detok_ids = tokenize_safe(detokenize_safe(gen_ids), add_bos_eos=False)
        detok_summed = DELTA_TABLE[np.asarray(detok_ids, dtype=np.int64)].sum(axis=0)
        assert np.array_equal(detok_summed, heavy_vec)
