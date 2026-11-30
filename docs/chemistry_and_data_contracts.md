# Cheminformatics Representations and Data Contracts

This reference specifies the low-level data structures, Parquet schemas, collision-energy parsers, molecular graph encodings, 4096-bit fingerprint contracts, cleavage-basis constraints, enzymatic/MMP transformation rules, SAFE vocabulary tables, and Kaggle submission validation invariants implemented in `specworld`. For high-level neural architecture and loss derivations, see [Architecture Monograph](architecture.md). For benchmark results and stop gates, see [Evaluation Report](evaluation_report.md).

---

## 1. Competition Parquet Schema and Metadata Normalization

Raw spectra arrive via heterogeneous public and proprietary tables validated dynamically using `pyarrow.parquet.read_schema` in [schema.py](../src/specworld/data/schema.py) (`audit_parquet_schema`). Dynamic schema inspection replaces brittle fixed column-count checks because upstream metadata documentation inconsistently enumerates optional fields across training libraries.

### 1.1 Required and Optional Parquet Columns

| Group | Exact Column Name | Logical Semantics & Handling Rules |
| :--- | :--- | :--- |
| `TEST_REQUIRED_COLUMNS` (12 fields) | `molecule_id` | Query molecule group identifier (aggregating $`1 \le S_u \le 16`$ spectra) |
| | `spectrum_id` | Unique spectrum record identifier within bag |
| | `ms2_mzs` | Array of centroided fragment and precursor $`m/z`$ values (float list) |
| | `ms2_normalized_intensities` | Intensity array normalized upstream (re-normalized during curation) |
| | `base_peak_intensity` | Raw base-peak counts (nullable in pre-normalized training libraries) |
| | `adduct` | String adduct descriptor mapped via alias table (`0..10`) |
| | `ionization_mode` | Positive (`0`) or negative (`1`) inferred with adduct fallback |
| | `instrument_type` | Free-text spectrometer description normalized to 8 canonical families |
| | `precursor_mz` | Measured precursor ion $`m/z`$ (`> 0.0`, finite float) |
| | `collision_energy_ev` | Best-effort eV list (`[E_1]` single or `[E_1, ..., E_M]` merged) |
| | `collision_energy_orig` | Raw instrument collision energy string/numeric value |
| | `collision_energy_orig_units` | Unit annotation (`eV`, `V`, `%`, `NCE`, or null) |
| `TRAIN_CORE_EXTRA_COLUMNS` (3 fields) | `normalized_smiles` | Training 2D structure canonicalized to `metric_ik14` |
| | `ingest_lib` | Source spectral library identifier (`11` libraries supported) |
| | `precursor_error_ppm` | Uncleaned mass deviation used for quality admission and weighting |
| `TRAIN_OPTIONAL_EXTRA_COLUMNS` (5 fields) | `inchikey`, `inchikey14`, `molecular_formula`, `adduct_orig`, `num_peaks` | Optional upstream annotations ignored during leak-free canon recomputation |

### 1.2 Instrument Taxonomy, Base Peak Features, and DeepSets Collision Energy

Free-text `instrument_type` strings are normalized deterministically into `NUM_INSTRUMENT_FAMILIES = 8` indices:

| ID | Family Token | Matching Rules in `normalize_instrument_family` |
| :-: | :--- | :--- |
| `0` | `timsTOF` | Case-insensitive substring `"tims"` (test instrument family) |
| `1` | `QTOF` | Substrings `"qtof"`, `"q-tof"`, `"microtof"`, `"tripletof"`, `"tof"` |
| `2` | `Orbitrap_HCD` | Orbitrap/Lumos/Eclipse/Fusion/Velos/Elite without `"cid"`, or `"hcd"` |
| `3` | `Orbitrap_CID` | Orbitrap series strings paired with `"cid"` |
| `4` | `Q_Exactive` | Substrings `"q exactive"`, `"q-exactive"`, `"qexactive"`, `"exploris"` |
| `5` | `IonTrap` | Substrings `"ion trap"`, `"iontrap"`, `"ltq"`, `"itms"`, `"it-ms"`, `"lcq"`, or standalone `"cid"` |
| `6` | `FTICR` | Substrings `"fticr"`, `"ft-icr"`, `"ftms"`, `"ft icr"` |
| `7` | `Unknown` | Missing, null, `"na"`, or unrecognized text (also training modality-dropout target) |

Raw `base_peak_intensity` (`encode_base_peak_feats`) yields a `float32[2]` vector:

```math
b_s = \begin{bmatrix} \operatorname{clip}\!\left(\frac{\log_{10}(\max(I_{\text{base}, s}, 1.0))}{7.0},\, 0.0,\, 2.0\right), & \mathbb{I}[I_{\text{base}, s} \text{ valid}] \end{bmatrix}
```

Collision energies (`parse_collision_energy`, `CE_MAX_LEN = 8`) prefer `collision_energy_ev` and fall back to parsing `collision_energy_orig`. When `collision_energy_orig_units` specifies normalized collision energy (`NCE`), values are converted to laboratory-frame eV using Orbitrap NCE scaling (`from_nce = 1.0`):

```math
E_{\text{lab}} = E_{\text{NCE}} \cdot \frac{m_{\text{prec}}}{500.0}
```

If merged spectra exceed 8 collision energies, sorted values are uniformly subsampled onto `[0, 1, ..., 7]` preserving extrema, accompanied by boolean mask `ce_mask` (`bool[8]`) and indicator vector `ce_flags = [is_merged, ce_is_missing, from_nce]`.

---

## 2. Canonicalization, CODATA-2018 Masses, and Submission Contract

### 2.1 RDKit `2026.03.3` Canonicalization and Metric Equivalence

Implemented in [canonicalize.py](../src/specworld/chemistry/canonicalize.py) and [submission.py](../src/specworld/chemistry/submission.py):
1. Candidate SMILES $`S`$ is parsed into an RDKit `Chem.Mol`. Invalid or multi-component empty strings return `None`.
2. External DB standardization (`standardize_external_smiles`, applied to `Bio-Core+` and optional `PubChemShardStore` ingestion) executes `rdMolStandardize.Cleanup(mol)`, `LargestFragmentChooser(preferOrganic=True)`, `Normalizer().normalize()`, and `Uncharger().uncharge()` while preserving permanent quaternary cations.
3. Official metric canonicalization (`canonicalize_smiles_to_ik14` / `canonicalize_mol_2d`) executes `Chem.RemoveStereochemistry(mol)` strictly prior to `rdMolStandardize.TautomerEnumerator().Canonicalize(mol)`, preventing chiral centers from locking enol/keto double bonds cleanly (verified on `C=C(C)C1CCC2CCC(=O)C=C2C1` vs `C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1`).
4. Both evaluation (`score_mrr_at_k`) and candidate deduplication enforce `heavy_atom_composition(smiles)` equivalence (sorted tuple of `(element_symbol, count)` excluding `'H'` and formal charge) as a strict pre-gate before InChIKey14 matching.

### 2.2 Submission Validation Invariants (`validate_submission_df`)

Every Kaggle submission exported via `format_submission_df` or `run_infer_merge` (`.csv` or `.parquet`) enforces all competition constraints before disk commit:
- Exact columns `molecule_id,smiles`, zero NaN/null values in either column, and exact 1-to-1 bijection with expected query `molecule_id` entries.
- Semicolon-delimited ranked string per row containing between `1` and `25` non-empty, syntactically valid SMILES predictions.
- Every predicted molecule inside `[rank 1 .. rank 25]` is deduplicated strictly by RDKit `2026.03.3` `metric_ik14`; any candidate pool shortfall is filled deterministically through `apply_fallback_ladder` ([slot_allocator.py](../src/specworld/ranking/slot_allocator.py)).

---

## 3. 2D Graph Featurization Contract (`graph_features.py`)

In [graph_features.py](../src/specworld/chemistry/graph_features.py), `canonicalize_mol_ordered` places the tautomer-canonicalized molecule into RDKit canonical atom order (`canonicalize=True`) prior to building `MolecularGraphFeatures`:

### 3.1 Node Feature Vector Layout (`node_feats`: `float32[V, 64]`)

| Dimensions | Group Description | Exact Encoding Specification |
| :---: | :--- | :--- |
| `0..12` | Heavy-Atom Element (13) | One-hot over `C, N, O, F, P, S, Cl, Br, I, B, Si, Na, Other` |
| `13..19` | Formal Charge (7) | One-hot over `-2, -1, 0, +1, +2, +3, Other` |
| `20..26` | Heavy Degree (7) | One-hot over degree `0, 1, 2, 3, 4, 5, >= 6` |
| `27..32` | Total Hydrogens (6) | One-hot over `0, 1, 2, 3, 4, >= 5` |
| `33..39` | Hybridization (7) | One-hot over `S, SP, SP2, SP3, SP3D, SP3D2, Other` |
| `40..48` | Ring & Aromatic Topology (9) | `is_aromatic`, `is_in_ring`, ring sizes `3..8` binary flags, `ring_size >= 9` |
| `49..56` | Atomic Physics & Polarity (8) | `exact_mass / 127.0`, `valence / 8.0`, `radicals / 4.0`, degree centrality, H-bond donor (`N/O/S` with H), H-bond acceptor, heteroatom indicator, halogen indicator |
| `57..63` | Labile SMARTS & Bridges (7) | Carbonyl `C`, carbonyl `O`, ester/ether `O`, amide `N`, anomeric `C`, acyclic bridge bond incidence, ring-bond fraction per atom |

### 3.2 Edge Feature Tensor Layout (`edge_feats`: `float32[V, V, 16]` & `bond_feats`: `float32[E, 16]`)

| Dimensions | Feature Group | Exact Encoding Specification |
| :---: | :--- | :--- |
| `0..4` | Bond Order (5) | One-hot over `SINGLE, DOUBLE, TRIPLE, AROMATIC, Other` |
| `5..7` | Conjugation & Cleavage Flag (3) | `is_conjugated`, `is_in_ring`, `not is_in_ring` (bridge cleavage indicator) |
| `8..12` | Heteroatom Pair Class (5) | `C-O`, `C-N`, `C-S`, `C-P`, `O-P/O-S` indicators |
| `13..15` | Biochemical Cleavage SMARTS (3) | Glycosidic bond (`C_anomeric-O`), ester acyl/alkyl bond, amide/ether bond |

Pairwise shortest-path distance matrix `spd_mat` (`int64[V, V]`) is clipped to `SPD_MAX = 13` with zero diagonal (`np.fill_diagonal(spd_mat, 0)`). Training caps graphs at `V_max = 96`, `E_max = 160`; Stage 2B verification expands bounds to `V_max = 128`, `K_max = 768`.

---

## 4. 4096-Bit Block Fingerprint Layout and Bayesian LLR Scoring

Defined in [fingerprints.py](../src/specworld/chemistry/fingerprints.py), each molecule is deterministically bit-packed (`np.packbits(..., bitorder="little")`) into `FP_PACKED_BYTES = 512` bytes representing four complementary structural bit spaces:

| Block Index | Bit Slice (`0..4095`) | Bit Width | RDKit Generator Configuration |
| :-: | :--- | :---: | :--- |
| `0` | `MORGAN_R2_SLICE` (`0:1024`) | `1024` | `GetMorganGenerator(radius=2, fpSize=1024, includeChirality=False)` |
| `1` | `MORGAN_R3_SLICE` (`1024:3072`) | `2048` | `GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False)` |
| `2` | `MACCS_SLICE` (`3072:3239`) | `167` | `MACCSkeys.GenMACCSKeys(mol)[1:]` (standard 167 MACCS keys) |
| `3` | `RDKIT_PATH_SLICE` (`3239:4096`) | `857` | `GetRDKitFPGenerator(fpSize=857)` |

Using calibrated bit posteriors $`\hat{p}_{u, d}`$ (clamped to $`[0.01, 0.99]`$) and database empirical bit frequencies $`\pi_d`$, candidate score contributions decompose linearly via `block_weighted_llr_scores`:

```math
\text{LLR}_{\text{blk}}(\mathbf{b}_c \mid \hat{\mathbf{p}}_u) = \sum_{b=1}^{4} \lambda_b \sum_{d \in \mathcal{D}_b} \left[ b_{c,d} \log\frac{\hat{p}_{u,d}}{\pi_d} + (1 - b_{c,d}) \log\frac{1 - \hat{p}_{u,d}}{1 - \pi_d} \right]
```

To support extended `PubChemShardStore` tail screening in `stage2a_prefilter.py` without 4096-bit folding collisions, the `top1024_bit_indices` subset selects the highest mutual-information (or Bernoulli entropy) indices directly from the same 4096-bit head.

---

## 5. Subformula Basis Neutral Losses, Enzymatic SMARTS, and SAFE Vocabulary

### 5.1 Curated Closed-Shell Neutral Losses (`NEUTRAL_LOSSES`, 21 Entries)

In [subformula_basis.py](../src/specworld/chemistry/subformula_basis.py), Tier 0 parent losses cover all `21` curated closed-shell stoichiometries (`0 = NONE`, plus `20` chemical losses across oxygenates, amines, sulfates, phosphates, and halides):
- **Primary NP / Lipid / Organic Losses (`tier3_enabled = True`)**: `H2O`, `2H2O`, `3H2O`, `NH3`, `CO`, `CO2`, `C2H2O` (ketene).
- **Extended Heteroatom & Inorganic Conjugates (`tier3_enabled = False`)**: `2CO2`, `CH2O`, `CH4O`, `C2H4`, `SO3`, `HPO3`, `H3PO4`, `H2SO4`, `HCl`, `HF`, `HBr`, `CH2O2`, `C2H4O2`.

### 5.2 Enzymatic SMARTS and MMP Constraints (`analog_transforms.py`)

Implemented in [analog_transforms.py](../src/specworld/chemistry/analog_transforms.py) and tested in [test_analog_and_safe.py](../tests/test_analog_and_safe.py):
- `ENZYMATIC_TRANSFORMS` contains `51` bidirectional metabolic and biosynthetic reaction rules (hydroxylation, oxidation/reduction, O-/N-methylation & demethylation, acetylation/deacetylation, sulfation, phosphorylation, halogenation/dehalogenation, ring-opening hydration, decarboxylation, and conjugation transfers) indexed by exact stoichiometry delta $`\Delta F = (\Delta \mathbf{h}, \Delta H)`$.
- Intramolecular bifunctional transforms use outer tuple parentheses inside reactant templates, undergo explicit `UpdatePropertyCache(strict=False)` before ring perception, normalize dipolar nitrogen oxides/nitros, reject Bredt-violating small-ring bridgehead olefins/alkynes (`has_anti_bredt_strain`), and filter excessive synthetic complexity ($`\text{SA} > 7.5`$).
- Single-cut natural-product matched molecular pairs (`mine_single_cut_mmps`, default cap `max_mmp_rules = 2500`, `min_mmp_support = 2`, `max_rgroup_heavy = 12`) are mined strictly excluding held-out Val-Class 2/3 and Lockbox molecules and combined in 1-step, $`\Delta F = 0`$ regioisomer-shift, and 2-step beam edits.

### 5.3 Atom-Explicit 128-Token SAFE Vocabulary (`safe_codec.py`)

Implemented in [safe_codec.py](../src/specworld/chemistry/safe_codec.py), `SAFE_VOCAB` has exact size `SAFE_VOCAB_SIZE = 128`:

| Token Group | Count | Exact Contents & Heavy-Atom Delta $`\Delta[v]`$ |
| :--- | :---: | :--- |
| Special Control | `4` | `<PAD>` (`0`), `<BOS>` (`1`), `<EOS>` (`2`), `<MASK>` (`3`); $`\Delta[v] = \mathbf{0}`$ |
| Syntax & Branches | `6` | `(`, `)`, `.`, `=`, `#`, `:`; $`\Delta[v] = \mathbf{0}`$ |
| Ring Closures | `29` | `1..9` and `%10..%29`; $`\Delta[v] = \mathbf{0}`$ |
| Unbracketed Organic | `15` | `C, c, N, n, O, o, P, p, S, s, F, Cl, Br, I, B`; exact unit heavy-atom increment |
| Bracketed Charged/H | `74` | Explicit H/charge/aromatic variants over `C (11), N (14), O (9), S (12), P (7), Cl/Br/I (8), B (7), Si (6)`; exact unit heavy-atom increment |

Because every non-control token adds either `0` or exactly `1` heavy atom (`DELTA_TABLE`), the sequential budget-commit sampler in [safe_diffusion.py](../src/specworld/models/safe_diffusion.py) preserves 100% target heavy-atom formula exactness without deadlocks.
