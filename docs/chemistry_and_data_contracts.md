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

### 3.3 32-Dim Auxiliary Element and Descriptor Targets (`datasets.py`)

Implemented in `compute_aux_targets_32` inside [datasets.py](../src/specworld/data/datasets.py) (`AUX_TARGET_DIM = 32`), the inverse World Model auxiliary head predicts 32 finite continuous/binary molecular descriptors over `AUX_ELEMENTS = ("N", "O", "P", "S", "F", "Cl", "Br", "I", "B", "Si")`:

| Dimensions | Feature Block | Exact Formula in `compute_aux_targets_32` |
| :---: | :--- | :--- |
| `0..9` | Element Presence (`10`) | Binary indicator $`\mathbb{I}[c_e > 0]`$ for each $`e \in \text{AUX\_ELEMENTS}`$ |
| `10..19` | Log Element Counts (`10`) | Scaled multiplicity $`\log(1 + c_e)`$ across `AUX_ELEMENTS` |
| `20..25` | Size & Ring Topology (`6`) | `n_heavy / 50.0`, `n_rings / 10.0`, `n_arom / 6.0`, `n_hbd / 10.0`, `n_hba / 15.0`, `n_rot / 15.0` |
| `26..29` | Physicochemical Descriptors (`4`) | `tpsa / 200.0`, `fsp3` (`CalcFractionCSP3`), `rdbe / 20.0`, `qed_val` (`QED.qed(mol)`, fallback `0.5`) |
| `30` | Normalized `sa_proxy` (`1`) | $`\operatorname{clip}((1.0 + 0.4\, n_{\text{rings}} + 0.1\, n_{\text{rot}} + \text{chiral\_proxy}) / 10.0,\, 0.0,\, 1.0)`$ |
| `31` | Normalized `np_proxy` (`1`) | $`\operatorname{clip}(0.5 + 0.8\,(n_{\text{O}}/n_{\text{heavy}}) + 0.4\,f_{\text{sp}^3} - 0.5\,(n_{\text{N}}/n_{\text{heavy}}),\, 0.0,\, 1.0)`$ |

where `chiral_proxy` $`= 0.05\, n_{\text{rings}} + 0.04\, (n_{\text{heavy}} / \max(n_{\text{rings}} + 1.0,\, 1.0))`$. Dimensions `0..9` pass directly into `FormulaCrossAttentionHead` halogen gating and Bernoulli element log-likelihood scoring.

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

In [subformula_basis.py](../src/specworld/chemistry/subformula_basis.py), Tier 0 parent losses span all `21` curated closed-shell neutral loss entries (`nl_id` `0` through `20`), whereas Tier 3 secondary neutral losses operate over the subset marked `tier3_enabled = True`:

| `nl_id` | Loss Symbol | Heavy-Atom Delta (`heavy_delta`) | Hydrogen Delta (`h_delta`) | Tier 3 Secondary Enabled (`tier3_enabled`) |
| :---: | :--- | :--- | :---: | :---: |
| `0` | `NONE` | None | `0` | `False` |
| `1` | `H2O` | `O:1` | `2` | `True` |
| `2` | `2H2O` | `O:2` | `4` | `True` |
| `3` | `3H2O` | `O:3` | `6` | `True` |
| `4` | `NH3` | `N:1` | `3` | `True` |
| `5` | `CO` | `C:1, O:1` | `0` | `True` |
| `6` | `CO2` | `C:1, O:2` | `0` | `True` |
| `7` | `2CO2` | `C:2, O:4` | `0` | `False` |
| `8` | `C2H2O` | `C:2, O:1` | `2` | `True` |
| `9` | `CH2O` | `C:1, O:1` | `2` | `False` |
| `10` | `CH4O` | `C:1, O:1` | `4` | `False` |
| `11` | `C2H4` | `C:2` | `4` | `False` |
| `12` | `SO3` | `O:3, S:1` | `0` | `False` |
| `13` | `HPO3` | `O:3, P:1` | `1` | `False` |
| `14` | `H3PO4` | `O:4, P:1` | `3` | `False` |
| `15` | `H2SO4` | `O:4, S:1` | `2` | `False` |
| `16` | `HCl` | `Cl:1` | `1` | `False` |
| `17` | `HF` | `F:1` | `1` | `False` |
| `18` | `HBr` | `Br:1` | `1` | `False` |
| `19` | `CH2O2` | `C:1, O:2` | `2` | `False` |
| `20` | `C2H4O2` | `C:2, O:2` | `4` | `False` |

### 5.2 Enzymatic SMARTS, Synthetic Accessibility, and MMP Constraints (`analog_transforms.py`)

Implemented in [analog_transforms.py](../src/specworld/chemistry/analog_transforms.py) and tested in [test_analog_and_safe.py](../tests/test_analog_and_safe.py):
- `ENZYMATIC_TRANSFORMS` contains `51` bidirectional metabolic and biosynthetic reaction rules (hydroxylation, oxidation/reduction, O-/N-methylation & demethylation, acetylation/deacetylation, sulfation, phosphorylation, halogenation/dehalogenation, ring-opening hydration, decarboxylation, and conjugation transfers) indexed by exact stoichiometry delta $`\Delta F = (\Delta \mathbf{h}, \Delta H)`$.
- Intramolecular bifunctional transforms use outer tuple parentheses inside reactant templates, undergo explicit `UpdatePropertyCache(strict=False)` before ring perception, normalize dipolar nitrogen oxides/nitros, and filter impossible strain via `has_anti_bredt_strain` (rejecting bridgehead alkenes on rings of size $`S \le 6`$ alongside triple or cumulated double bonds inside small/medium rings of size $`\le 7`$).
- Deterministic complexity and natural-product priors (`compute_sa_score`, `compute_np_likeness_and_bio_prior`, default gate $`\text{SA} \le 7.5`$) satisfy:

```math
\text{SA}(G) = \operatorname{clip}\!\left(1.0 + 0.45\, n_{\text{rings}} + 0.1\, n_{\text{rot}} + 0.04 \frac{n_{\text{heavy}}}{\max(n_{\text{rings}} + 1,\, 1)} + 0.5\,(n_{\text{spiro}} + n_{\text{bridge}}) + 0.6\, n_{\text{macro}},\, 1.0,\, 10.0\right)
```

```math
\text{NP}(G) = \operatorname{clip}\!\left(0.5 + 0.8\,\frac{n_{\text{O}}}{n_{\text{heavy}}} + 0.4\,f_{\text{sp}^3} - 0.5\,\frac{n_{\text{N}}}{n_{\text{heavy}}},\, 0.0,\, 1.0\right), \qquad \log \pi_{\text{bio}}(G) = \text{NP}(G) - 0.5
```

where $`n_{\text{macro}}`$ counts rings exceeding `8` atoms.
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

---

## 6. Spectral Similarity and Residual Physics Metrics (`spectral_metrics.py`)

Implemented in `float64` precision inside [spectral_metrics.py](../src/specworld/chemistry/spectral_metrics.py), Engine A retrieval and Stage 2B forward scoring share identical deterministic definitions:

1. **Entropy Power Weighting (`shannon_entropy`, `apply_entropy_weight`)**: Given positive normalized intensities $`\mathbf{p}`$ with Shannon entropy $`H(\mathbf{p}) = -\sum_{p_i > 0} p_i \ln p_i`$, spectra with $`H(\mathbf{p}) < 3.0`$ undergo power weighting with exponent $`w = \operatorname{clip}(0.25 + 0.25\, H(\mathbf{p}),\, 0.25,\, 1.0)`$ (otherwise $`\mathbf{p}`$ passes unchanged). When $`\epsilon > 0`$, the zero-preserving shifted transform keeps empty bins strictly at `0.0` while keeping derivatives finite near zero:

```math
\tilde{p}_i = \frac{\max\!\left((p_i + \epsilon)^w - \epsilon^w,\, 0.0\right)}{\sum_j \max\!\left((p_j + \epsilon)^w - \epsilon^w,\, 0.0\right)}
```

2. **Flash Spectral Entropy Similarity (`spectral_entropy_similarity`)**: Filters strictly positive peaks, applies `apply_entropy_weight`, and executes 1-to-1 greedy assignment `_greedy_assign_candidates` maximizing $`p_a q_b`$ (tie-breaking on smallest $`|m_b - m_a|`$) within tolerance $`\tau_{ab} = \max(\text{da}_{\min}, \text{ppm}_{\text{tol}} \cdot 10^{-6} \max(m_a, m_b))`$ (default `ppm_tol = 15.0`, `min_da_tol = 0.005`):

```math
S_{\text{ent}}(\mathbf{p}, \mathbf{q}) = \operatorname{clip}\!\left(\frac{1}{\ln 4} \sum_{(a, b) \in \mathcal{M}} \left[ (p_a + q_b) \ln(p_a + q_b) - p_a \ln p_a - q_b \ln q_b \right],\, 0.0,\, 1.0\right)
```

3. **Shifted Modified Cosine (`modified_cosine_similarity`)**: L2-normalizes square-root intensities $`u_a \propto I_a^{0.5}`$ (`intensity_power = 0.5`), computes precursor shift $`\Delta_{\text{prec}} = m_{\text{prec},a} - m_{\text{prec},b}`$, searches shifts $`\{0.0\}`$ (if $`|\Delta_{\text{prec}}| \le \text{da}_{\min}`$) or $`\{0.0, \Delta_{\text{prec}}\}`$ via 1-to-1 greedy assignment, and returns $`\left(\operatorname{clip}\!\left(\sum_{(a,b) \in \mathcal{M}} u_a v_b,\, 0.0,\, 1.0\right),\, |\mathcal{M}|\right)`$.

4. **Isotope-Excluded Unexplained Residual $`R(G)`$ (`unexplained_intensity_residual`)**: Filtering out isotope-flagged ions (`~iso_flags`), queries sorted `basis_mzs` (`> 0.0`) via binary search (`np.searchsorted`) and returns the total observed non-isotope intensity fraction lying strictly outside $`\max(\text{da}_{\min}, \text{ppm}_{\text{tol}} \cdot 10^{-6} m_i)`$ (`0.0` if no valid observed peaks remain, `1.0` if `basis_mzs` is empty).
