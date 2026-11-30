# SpecWorld System Architecture and Mathematical Specification

`specworld` is an original, physics-grounded machine learning framework for 2D small-molecule structure elucidation from high-resolution LC-MS/MS spectra, developed for the **Enveda CASMI 2026** challenge. The architecture integrates a **68.82M-parameter Unified Bidirectional World Model** with three complementary candidate synthesis and retrieval engines (cross-adduct spectral library search, open-licensed `Bio-Core+` database retrieval with pluggable PubChem shards, and formula-delta-directed enzymatic/MMP analog editing coupled with formula-constrained SAFE-SMILES discrete diffusion), unified through physical subformula forward verification, cluster-disjoint meta-reranking, and minimax-hedged Top-25 slot allocation.

For companion specifications covering schema contracts, graph/fingerprint encodings, CLI workflows, and empirical benchmarks, consult:
- [Cheminformatics Representations and Data Contracts](chemistry_and_data_contracts.md)
- [Workflows, Declarative Configuration, and Offline Deployment](workflows_and_configuration.md)
- [Evaluation Report and Verification Protocol](evaluation_report.md)

---

## 1. Problem Formulation and End-to-End Architecture

Given an unknown natural-product-like small molecule $`u`$ represented by an unordered bag of $`1 \le S_u \le 16`$ high-resolution Bruker timsTOF MS/MS spectra $`\mathcal{B}_u = \{s_1, \dots, s_{S_u}\}`$ across one or more ionization adducts and collision energies, the objective is to output up to $`25`$ ranked candidate SMILES maximizing expected **Mean Reciprocal Rank at 25** (`MRR@25`):

```math
\text{MRR@25} = \frac{1}{U} \sum_{u=1}^{U} \frac{1}{\text{rank}_u}
```

where $`\text{rank}_u \in \{1, \dots, 25\}`$ denotes the position of the first guess matching the ground truth under **RDKit `2026.03.3`** stereo-stripped tautomer canonical InChIKey14 (`metric_ik14`), contributing $`0`$ if absent. Test molecules span three unobserved novelty regimes:
1. **Class 1**: Known reference structures present in training spectral libraries (recovered primarily by cross-adduct Engine A matching).
2. **Class 2**: Known structures absent from MS/MS libraries yet cataloged in public chemical databases (recovered via Stage 1 formula reasoning and Engine B `Bio-Core+` bypass / PubChem formula shards).
3. **Class 3**: Novel natural products and natural-product analogs absent from public compound databases (synthesized via Engine C1 metabolic/MMP analog edits and Engine C2 formula-constrained SAFE generation).

```mermaid
flowchart TD
    IN["Molecule Bag: S_u = 1..16 Spectra on Bruker timsTOF"] --> PREP["Deterministic Preprocessing: Precursor Extract, 10 ppm Merge, Windowed Top-128"]
    PREP --> ENC["Inverse Encoder: Pairwise Delta-m/z Transformer and Set Fusion -> z_mol, fp_logits, aux"]
    PREP --> ST1["Stage 1: Huber Consensus Mass, Halogen Gating, and 2.52M Formula Cross-Attention"]
    ENC --> ST1

    ST1 --> EA["Engine A Class 1: Neutral-Mass and Prec-m/z Flash Entropy, ModCos, Latent Search"]
    ST1 --> EB["Engine B Class 2: Bio-Core+ +-25 ppm Bypass and blake2b PubChem Formula Shards"]
    ST1 --> EC["Engine C Class 3: C1 Delta-F SMARTS/MMPs and C2 16.38M Formula-Constrained SAFE"]

    ENC --> EA
    ENC --> EB
    ENC --> EC
    EA -.->|Mass-Unconstrained Analogs| EC
    EB -.->|Bio-Core+ Analog Seeds| EC

    EA --> POOL["Unified Candidate Pool Deduplicated on RDKit 2026.03.3 metric_ik14"]
    EB --> POOL
    EC --> POOL

    POOL --> FWD["Stage 2B: Cleavage-Aware 2D Graph Backbone and Subformula Forward Simulator"]
    PREP --> FWD
    ENC --> FWD

    FWD --> META["Stage 3: Cluster/IK14-OOF Meta-Reranker (LGBM, CatBoost, ListNet-NONE, Platt)"]
    META --> ALLOC["Hierarchical Posterior MRR@25 Slot Allocator and 5-Mix Minimax Hedge"]
    ALLOC --> SUB["Validated submission.csv (1..25 Unique metric_ik14 Guesses per Molecule)"]
```

### 1.1 Acyclic Package Boundary Discipline

To guarantee lightweight, fast CPU deployment of all cheminformatics primitives and offline retrieval indexes without GPU/PyTorch overhead, `specworld` enforces strict acyclic module layering. Pure RDKit/NumPy/Numba routines in `src/specworld/chemistry/` and MMAP/LMDB/FAISS indexers in `src/specworld/retrieval/` maintain zero imports from PyTorch, Lightning, or CUDA (verified automatically via AST inspection in [test_dependency_boundary.py](../tests/test_dependency_boundary.py) and [test_retrieval_engines.py](../tests/test_retrieval_engines.py)):

```mermaid
flowchart LR
    CHEM["chemistry/ (Python, RDKit, NumPy, Numba: Zero PyTorch)"] --> DATA["data/ (PyArrow, Pandas, Preprocessing, Splits)"]
    CHEM --> RET["retrieval/ (MMAP LMDB, FAISS, PyArrow: Zero PyTorch)"]
    CHEM --> MOD["models/ (PyTorch, AMP, Physics Forward Loss)"]
    DATA --> MOD
    DATA --> PIPE["pipelines/ (YAML Config and CLI Orchestration)"]
    RET --> PIPE
    MOD --> PIPE
    MOD --> RANK["ranking/ (Stage 2B, GBDT, ListNet-NONE, Allocator)"]
    RET --> RANK
    RANK --> PIPE
```

---

## 2. Tandem Mass Spectrometry Physics, Adducts, and Signal Hygiene

### 2.1 Competition Scoring Canonicalization (`metric_ik14`)

Implemented in [canonicalize.py](../src/specworld/chemistry/canonicalize.py), official CASMI 2026 evaluation matches 2D connectivity rather than 3D stereocenters or tautomeric bond placements under exact pinned **`rdkit==2026.03.3`**:
1. Parse SMILES into a sanitized `Chem.Mol`.
2. Pre-gate equality on heavy-atom elemental composition (`heavy_atom_composition(smiles)`), preserving zwitterion and protonation equivalence while rejecting heavy-atom mismatches.
3. Execute `Chem.RemoveStereochemistry(mol)` strictly **before** `rdMolStandardize.TautomerEnumerator().Canonicalize(mol)` with unmodified default parameters. Stripping stereocenters prior to tautomer enumeration prevents chiral centers from pinning double bonds in cyclic enones (e.g., `C=C(C)C1CCC2CCC(=O)C=C2C1` vs `C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1`), which otherwise diverge between `UMCVTKGFWFSNGJ` and `PUSIBJUZNMNGHT`.
4. Extract `Chem.MolToInchiKey(canonical_mol)[:14]` as `metric_ik14`.

### 2.2 Competition Adduct Masses and Carrier-Ion Channels

Competition metadata notes 10 distinct test adducts across positive and negative modes. All calculations in [adducts.py](../src/specworld/chemistry/adducts.py) use CODATA-2018 / AME2012 monoisotopic atomic masses corrected for the electron mass $`m_e = 0.000548579909065\text{ Da}`$. Crucially, the test string `[M+CH2O2-H]-` is explicitly aliased to canonical `[M+FA-H]-` ($`\Delta m = +44.99820285\text{ Da}`$), avoiding lookup rejections common in standard metabolomics adduct tables, and dehydrated adducts (`[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`) enforce `required_neutral_min_atoms`.

To overcome a structural limitation of conventional de-adducting fragmentation tools (such as MAGMa, which maps all fragments exclusively to protonated/deprotonated compositions), our forward simulator models an explicit binary carrier channel $`q \in \{0, 1\}`$, distinguishing de-adducted fragments ($`q = 0`$) from metal/adduct-retaining ions ($`q = 1`$, e.g., $`\text{Na}^+`$, $`\text{K}^+`$, $`\text{NH}_4^+`$, $`\text{HCOO}^-`$, $`\text{Cl}^-`$):

| Competition Adduct | Canonical Alias | $`z`$ | Exact $`\Delta m`$ (Da) | Neutral Min Atoms | Channel $`q=0`$ (De-Adducted) | Channel $`q=1`$ (Carrier-Retained) |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `[M+H]+` | `[M+H]+` | $`+1`$ | $`+1.00727645`$ | None | $`[F + \text{H} + \delta_H \text{H}]^+`$ | Masked |
| `[M+NH4]+` | `[M+NH4]+` | $`+1`$ | $`+18.03382555`$ | None | $`[F + \text{H} + \delta_H \text{H}]^+`$ | $`[F + \text{NH}_4 + \delta_H \text{H}]^+`$ |
| `[M-H2O+H]+` | `[M+H-H2O]+` | $`+1`$ | $`-17.00328823`$ | $`\text{H} \ge 2, \text{O} \ge 1`$ | $`[F + \text{H} + \delta_H \text{H}]^+`$ | $`[F - \text{H}_2\text{O} + \text{H} + \delta_H \text{H}]^+`$ |
| `[M-2H2O+H]+` | `[M+H-2H2O]+` | $`+1`$ | $`-35.01385292`$ | $`\text{H} \ge 4, \text{O} \ge 2`$ | $`[F + \text{H} + \delta_H \text{H}]^+`$ | $`[F - 2\text{H}_2\text{O} + \text{H} + \delta_H \text{H}]^+`$ |
| `[M+Na]+` | `[M+Na]+` | $`+1`$ | $`+22.98922070`$ | None | $`[F + \text{H} + \delta_H \text{H}]^+`$ | $`[F + \text{Na} + \delta_H \text{H}]^+`$ |
| `[M+K]+` | `[M+K]+` | $`+1`$ | $`+38.96315791`$ | None | $`[F + \text{H} + \delta_H \text{H}]^+`$ | $`[F + \text{K} + \delta_H \text{H}]^+`$ |
| `[M-H]-` | `[M-H]-` | $`-1`$ | $`-1.00727645`$ | None | $`[F - \text{H} + \delta_H \text{H}]^-`$ | Masked |
| `[M-H2O-H]-` | `[M-H2O-H]-` | $`-1`$ | $`-19.01784114`$ | $`\text{H} \ge 2, \text{O} \ge 1`$ | $`[F - \text{H} + \delta_H \text{H}]^-`$ | $`[F - \text{H}_2\text{O} - \text{H} + \delta_H \text{H}]^-`$ |
| `[M+CH2O2-H]-` | `[M+FA-H]-` | $`-1`$ | $`+44.99820285`$ | None | $`[F - \text{H} + \delta_H \text{H}]^-`$ | $`[F + \text{CHOO} + \delta_H \text{H}]^-`$ |
| `[M+Cl]-` | `[M+Cl]-` | $`-1`$ | $`+34.96940126`$ | None | $`[F - \text{H} + \delta_H \text{H}]^-`$ | $`[F + \text{Cl} + \delta_H \text{H}]^-`$ |

### 2.3 Mechanistic Verification on Chrysin Figure 1 (`H(G)` Basis Grounding)

![Chrysin negative-mode timsTOF MS/MS spectrum showing base peak, precursor peak, and fragmentation pathways](assets/msmsspectrum.png)

*Figure 1: Competition reference timsTOF MS/MS spectrum of Chrysin (`C15H10O4`, `[M-H]-`). Source: Enveda CASMI 2026 Overview.*

Evaluating our topological subformula basis generator (`build_subformula_basis` at `k_max = 768` in [subformula_basis.py](../src/specworld/chemistry/subformula_basis.py)) on Chrysin yields **`195` topological heavy-atom slots** and **`1,710` physics-valid ion grid cells** across $`\delta_H \in [-6, +6]`$. Every labeled Figure 1 fragment is recovered analytically within `1.4 mDa`:

| Observed $`m/z`$ | Computed $`\mathcal{H}(G)`$ $`m/z`$ | Error (mDa) | Error (ppm) | Basis Tier | Neutral Loss | $`\delta_H`$ | Mechanistic Fragment Assignment |
| :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- |
| `77.0402` | `77.039674` | `-0.526` | `-6.83` | Tier 1 (1-cut bridge) | `NONE` | `+1` | Exocyclic phenyl anion (`C6H5-`) |
| `101.0400` | `101.039674` | `-0.326` | `-3.23` | Tier 2 (2-cut ring) | `NONE` | `0` | Cleaved C-ring skeleton (`C8H5-`) |
| `119.0495` | `119.050238` | `+0.738` | `+6.20` | Tier 2 (2-cut RDA) | `NONE` | `+2` | Retro-Diels-Alder B-ring + 2C (`C8H7O-`) |
| `143.0493` | `143.050238` | `+0.938` | `+6.56` | Tier 3/5 (2-cut + NL) | `C2H2O` | `+3` | Ketene loss following C-ring cleavage (`C10H7O-`) |
| `165.0696` | `165.070974` | `+1.374` | `+8.32` | Tier 0 (parent NL) | `2CO2` | `0` | Concerted di-decarboxylation (`C13H9-`) |
| `253.0499` | `253.050632` | `+0.732` | `+2.89` | Tier 0 (intact parent) | `NONE` | `0` | Intact precursor `[M-H]-` (`C15H9O4-`) |

Crucially, ions such as `119.0495` and `101.0400` arise from 2-edge cuts within the cyclic chromone/flavone core, followed by ketene (`C2H2O`) neutral loss to form `143.0493`. This empirically motivates including verified same-biconnected-block 2-edge cuts and secondary neutral losses inside $`\mathcal{H}(G)`$.

### 2.4 Deterministic Signal Hygiene and Precursor-Retained Targets

Every spectrum is processed deterministically in [preprocess.py](../src/specworld/data/preprocess.py) prior to encoding or retrieval:
1. **Upper Clip and Centroid Merge**: Remove non-positive peaks and peaks above $`m_{\text{prec}} + 2.0\text{ Da}`$. Merge duplicates within $`\max(0.002\text{ Da},\, 10\text{ ppm} \cdot m_i)`$ by intensity-weighted $`m/z`$ averaging and summed intensity (preserving $`11.2\text{ mDa}`$ $`\text{CO}/\text{N}_2`$ doublets while collapsing merged-CE TOF duplicates).
2. **Precursor-First Extraction**: Collect all peaks within $`\max(0.02\text{ Da},\, 25\text{ ppm} \cdot m_{\text{prec}})`$ of $`m_{\text{prec}}`$, sum their intensity into $`I_{\text{prec}}^{\text{raw}}`$, and construct sequence token 0 at $`m_0 = m_{\text{prec}}`$ carrying normalized ratio:

```math
I_0 = \frac{I_{\text{prec}}^{\text{raw}}}{I_{\text{prec}}^{\text{raw}} + I_{\text{frag,max}} + 10^{-8}}
```

3. **Fragment-Relative Noise Gating and Intact Target Alignment**: Compute fragment-relative intensity $`I_j / I_{\text{frag,max}}`$ solely to filter noise fragments (primary threshold $`\tau = 0.002`$, relaxed to $`0.0005`$ if fewer than 6 fragments survive), ensuring low-collision-energy spectra dominated by an intense unfragmented precursor retain genuine fragments. Both the Stage 2B forward target vector `target_probs` ($`\mathbf{y}_s`$) and Engine A Flash Entropy queries explicitly retain the intact precursor intensity aligned with Tier 0 intact parent $`\mathbf{h}_M`$, normalized over surviving non-isotope ions to sum to `1.0`.
4. **Non-Destructive Isotope Flagging**: Flag fragment $`i`$ as `+1` ($`^{13}\text{C}`$) when peak $`j`$ satisfies $`m_i - m_j \in [1.001355, 1.005355]\text{ Da}`$ with $`I_i < 0.80 I_j`$ (avoiding $`+1.0078\text{ Da}`$ proton/H doublets), and as `+2` ($`^{37}\text{Cl}/^{34}\text{S}/^{81}\text{Br}`$) when $`m_i - m_j \in [1.9950, 2.0005]\text{ Da}`$ with $`I_i < 1.05 I_j`$. Flags enter peak embeddings (`peak_flags`) while isotope peaks are excluded from residual $`R(G)`$.
5. **50 Da Windowed Retention (`N_max = 128`)**: Partition $`[0, m_{\text{prec}} + 2]`$ into `50 Da` windows, selecting up to top-6 peaks per window with global-intensity truncation or backfill to retain up to `127` fragments plus precursor token 0.
6. **Training Quality Admission**: Exclude training acquisitions where `|precursor_error_ppm| > 50 ppm` or fewer than `2` fragments survive, and weight remaining spectra by:

```math
w_{\text{qual}}(s) = \exp\!\left(-\frac{\max(0,\, |\text{ppm}_s| - 5.0)}{15.0}\right)
```

---

## 3. Stage 1 Consensus Mass and Cross-Attention Formula Engine

Implemented in [formula.py](../src/specworld/chemistry/formula.py) and [formula_head.py](../src/specworld/models/formula_head.py):

1. **Huber Multi-Spectrum Consensus Mass**: For each spectrum $`s \in \mathcal{B}_u`$, infer neutral mass $`\hat{M}_s = |z_s|\, m_{\text{prec}, s} - \Delta m_{a_s}`$, weighted by $`\alpha_s = \log_{10}(\max(I_{\text{base}, s}, 10^3))`$ (downweighted by $`0.5`$ on doubly dehydrated `[M-2H2O+H]+`, defaulting null base-peak intensities to $`10^4`$). After weighted-median initialization and $`> 25\text{ ppm}`$ outlier pruning, Huber re-weighting produces consensus $`\hat{M}_u`$ and dispersion:

```math
\sigma_{\text{ppm}, u} = \max\!\left(10.0,\, 2.5\,\text{MAD}_{\text{ppm}}(\mathcal{I}_u) + 5.0\right)
```

Secondary mass clusters disagreeing by $`> 25\text{ ppm}`$ are retained as fallback enumeration targets.

2. **Halogen-Gated Closed-Shell Enumeration and Database Union**: Formula enumeration starts over core alphabet `CORE_ELEMENTS = {C, H, N, O, P, S}` and expands over `_GATED_EXTRAS = {F, Cl, Br, I, B, Si}` (`select_gated_elements`) strictly when either the World Model auxiliary element head predicts $`p(e \mid \mathcal{B}_u) \ge 0.05`$ or `detect_diagnostic_halogen_signals` observes `+2` isotope flags or diagnostic MS2 cues:

   | Halogen | Diagnostic Neutral Losses (`_HALOGEN_NEUTRAL_LOSSES`, Da) | Diagnostic Fragment Ions (`_HALOGEN_FRAGMENT_IONS`, Da / Mode) |
   | :---: | :--- | :--- |
   | `F` | `HF` (`20.006228`), `CF2` (`49.996806`), `CF3` (`68.995209`), `CHF3` (`70.003034`) | `CF3+` (`68.995209`, `positive`) |
   | `Cl` | `HCl` (`35.976678`) | `Cl-` (`34.969401`, `negative`) |
   | `Br` | `HBr` (`79.926163`) | `Br-` (`78.918886`, `negative`) |
   | `I` | `HI` (`127.912297`) | `I-` (`126.905020`, `negative`) |

   Candidates enforce `required_neutral_min_atoms`, integer Kind & Fiehn (2007) RDBE $`\ge 0`$, natural-product element ratios, tolerance $`\pm \max(15\text{ ppm}, 1.5\sigma_{\text{ppm}, u})`$ (auto-widening to $`\pm 25\text{ ppm}`$ if empty), and union with a standalone database formula table (`C_max = 256` pre-pruning).

3. **Formula Cross-Attention Head (`2,518,784` Params) and `Bio-Core+` Bypass**: Conditioning on frozen `z_mol` (`512`-dim) and `aux_preds` (`32`-dim), `FormulaCrossAttentionHead` (`d_head = 256`, `n_heads = 8`, `n_layers = 2`, `d_ff = 640`, `num_ctx_tokens = 4`, `dropout = 0.1`, temperature clamped to `[0.1, 10.0]`) cross-attends `4` learned context tokens against `32`-dim per-candidate formula feature vectors (`FORMULA_CAND_FEAT_DIM = 32` in `featurize_formula_candidate`):
   - **Dimensions `0..11`**: $`\log(1 + c_e)`$ across `ALL_FORMULA_ELEMENTS` (`C, H, N, O, P, S, F, Cl, Br, I, B, Si`).
   - **Dimensions `12..23`**: binary element presence indicators $`\mathbb{I}[c_e > 0]`$.
   - **Dimensions `24..31`**: scaled signed mass residual $`\operatorname{clip}(\text{ppm} / \max(\sigma_{\text{ppm}}, 10), -5, 5)`$, unsigned $`|\text{ppm}|`$ ratio, MS2 intensity-weighted subformula coverage (`[0, 1]`), scaled subformula $`\text{ppm} / 20`$, normalized $`\text{RDBE} / 20`$, biological prior $`\log \pi_{\text{bio}} / 10`$, binary DB-union flag `from_db_union`, and Bernoulli element log-likelihood $`\ell_{\text{elem}} / 10`$ computed over `AUX_ELEMENTS` with probabilities clipped to `[1e-4, 1 - 1e-4]`:

```math
P(f_c \mid \mathcal{B}_u) = \frac{\exp(s_c / T_f)}{\sum_{j} \exp(s_j / T_f)}, \qquad \ell_{\text{elem}}(f_c) = \sum_{e \in \text{AUX}} \left[ y_{c,e} \log p_e + (1 - y_{c,e}) \log(1 - p_e) \right]
```

Adaptive propagation (`select_top_k_formulas`) selects $`K_f = 5`$ formulas for $`\hat{M}_u \le 500\text{ Da}`$ and $`K_f = 8`$ above $`500\text{ Da}`$ until cumulative posterior reaches `0.995` (minimum `3`, unless top-1 confidence exceeds `0.98`). Independently, Engine B performs an unconstrained `+-25 ppm` `Bio-Core+` bypass query eliminating high-mass Stage 1 formula misses.

---

## 4. Unified Bidirectional World Model (`68,820,934` Params)

```mermaid
flowchart LR
    subgraph INV ["Inverse Encoder Path (39.99M)"]
        direction TB
        PE["Peak Embedder: fp32 Fourier, Defect, NL, and 7 Flags"]
        CE["Condition Encoder e_s: Adduct, DeepSets CE, Inst, Base Peak (0.49M)"]
        PT["Pairwise Delta-m/z Transformer: 6L, d=512, d_p=64, 4D Gate (24.51M PeakEnc)"]
        SET["Slot Compressor K_q=4, 4L Set Fusion, z_mol, FP, Aux, xSpec (14.98M)"]
        PE --> PT --> SET
        CE --> PT
    end

    subgraph GRAPH ["2D Molecular Graph Backbone (21.96M)"]
        direction TB
        GF["RDKit 2026.03.3 Tautomer Graph: 64d Nodes, 16d Edges, SPD 0..13"]
        GT["8L Cleavage-Aware Graph Transformer g_psi(G): QK-Norm and Edge Updates"]
        GF --> GT
    end

    subgraph FWD ["Subformula Forward Simulator (6.88M)"]
        direction TB
        HG["Numba Bitset Basis H(G): <=512 Train or <=768 Infer Slots"]
        FT["2L AdaLN-Zero Forward Transformer and Merged-CE Superposition"]
        OUT["Factorized Head: delta_H [-6..+6] x q {0,1} and p_unexp -> Exact m/z"]
        HG --> FT --> OUT
    end

    GT --> HG
    CE --> FT
    SET <-->|Symmetric Mass-Bucket InfoNCE| GT
```

### 4.1 Tensor Contracts and Mask Polarity Invariants

Repo-wide masking strictly enforces `valid_mask: torch.bool` where `True` indicates valid tokens and `False` indicates zero-padded positions. All masked self-/cross-attention logits fill invalid positions with `torch.finfo(logits.dtype).min` (safe under T4 `float16`, prohibiting unstable constants such as `-1e9`). Verified by explicit NaN/`1e9` pad-poisoning tests in [test_models_shapes_grads.py](../tests/test_models_shapes_grads.py):

| Tensor Name | Tensor Shape | Precision (Train / Infer) | Semantics and Padding Contract |
| :--- | :--- | :--- | :--- |
| `mzs`, `intensities` | `[B_spec, 128]` | `float32` / `float32` | Precursor at index 0; zero-padded beyond valid peaks (`peak_valid_mask`) |
| `peak_flags` | `[B_spec, 128, 3]` | `float32` | `[is_precursor, is_iso_p1, is_iso_p2]` indicator triplet |
| `cond_adduct`, `cond_pol`, `cond_inst` | `[B_spec]` | `int64` | Adduct ID `0..10`, polarity `0..1`, instrument family `0..7` |
| `ce_values`, `ce_mask`, `ce_flags` | `[B_spec, 8]`, `bool[B_spec, 8]`, `[B_spec, 3]` | `float32`, `bool`, `float32` | Lab-frame eV list (`NCE * m_prec / 500`); `[is_merged, ce_is_missing, from_nce]` |
| `base_peak_feats` | `[B_spec, 2]` | `float32` | `[log10(I_base)/7, has_base_peak]` with modality dropout in training |
| `bag_spec_indices`, `bag_mask` | `[B_mol, 16]` | `int64`, `bool` | Ragged spectrum bag pointers (`S_u in 1..16`) |
| `node_feats`, `node_mask` | `[G, V_max, 64]`, `bool[G, V_max]` | `float32`, `bool` | Heavy atoms in canonical atom order (`V_max=96` train, `128` infer) |
| `edge_feats`, `spd_mat` | `[G, V_max, V_max, 16]`, `int64[G, V_max, V_max]` | `float32`, `int64` | Cleavage-aware bond tensors and topological shortest-path matrix (`0..13`) |
| `basis_atom_masks`, `basis_bond_masks` | `[G, K_max, 4, V_max]`, `[G, K_max, 4, E_max]` | `bool` | Up to 4 minimum-cut representative subgraphs per `(heavy_formula, H_anchor)` slot |
| `basis_slot_meta`, `basis_valid` | `[G, K_max, 24]`, `bool[G, K_max]` | `float32`, `bool` | `K_max=512` train, `768` infer; elemental counts, `H_anchor`, tier, cuts, multiplicity |
| `p_cell`, `p_unexp`, `exact_mzs` | `[C, K_max, 13, 2]`, `[C, 1]`, `[C, K_max, 13, 2]` | `float32` / `float64` | Normalized ion probabilities, unexplained sink, analytical monoisotopic grid |

### 4.2 Inverse Path: Fourier Peak Embedder, 4D Scalar Pair-Gate, and Set Fusion

Implemented in [layers.py](../src/specworld/models/layers.py), [peak_encoder.py](../src/specworld/models/peak_encoder.py), and [set_fusion.py](../src/specworld/models/set_fusion.py):
- **Sub-mDa `fp32` Fourier Parameterization**: Each peak concatenates 128 log-spaced Fourier wavelengths $`[10^{-3}, 2\times 10^3]\text{ Da}`$ ($`\mathbb{R}^{256}`$), fractional mass defect $`m_i \bmod 1`$ over 32 wavelengths ($`\mathbb{R}^{64}`$), neutral loss $`\max(0, m_{\text{prec}} - m_i)`$ over 64 wavelengths ($`\mathbb{R}^{128}`$), and 7 scalar/indicator features $`[I_i, \sqrt{I_i}, \log(1+100 I_i), r_i/N, \mathbb{I}[i=0], \mathbb{I}[\text{iso}_{+1}], \mathbb{I}[\text{iso}_{+2}]]`$, projecting $`\mathbb{R}^{455} \to \mathbb{R}^{512}`$. Sub-mDa wavelengths resolve fine isobaric doublets such as $`\text{SO}_3`$ (`79.956815 Da`) vs $`\text{HPO}_3`$ (`79.966331 Da`, $`\Delta = 9.5\text{ mDa}`$) and $`\text{C}_3`$ vs $`\text{SH}_4`$ ($`\Delta = 3.4\text{ mDa}`$).
- **Condition Vector $`\mathbf{e}_s \in \mathbb{R}^{512}`$**: Fuses `Embedding(11, 64)` canonical adduct, `Embedding(2, 16)` polarity, DeepSets collision-energy pooling over $`[E_m/100, \log(1+E_m), E_m/\max(m_{\text{prec}}, 50)]`$ (with `ce_missing` fallback embedding), `Embedding(8, 64)` instrument family ($`p=0.25`$ dropout to `Unknown`), and `base_peak_feats` ($`p=0.15`$ dropout for pre-normalized library transfer).
- **Directed Pairwise $`\Delta m/z`$ Transformer**: Directed edge features $`P^{(0)} \in \mathbb{R}^{N \times N \times 64}`$ encode signed/Fourier mass differences $`m_i - m_j`$, log-intensity ratios, and 10 narrow Gaussian RBF shift indicators ($`\sigma = 0.004\text{ Da}`$ for $`^{13}\text{C}`$, $`^{37}\text{Cl}/^{81}\text{Br}`$, $`\text{H}_2`$, $`\text{CH}_2`$, $`\text{NH}_3`$, $`\text{H}_2\text{O}`$, $`\text{CO}`$, $`\text{CH}_2\text{O}`$, $`\text{C}_2\text{H}_2\text{O}`$, $`\text{CO}_2`$). Rather than allocating 5D $`[B_{\text{spec}}, H, N, N, d_h]`$ tensors, each of the 6 layers uses **4D scalar per-head pair gates** with QK-Norm and SwiGLU (`d_ff = 1280`):

```math
\text{Attn}_{ij}^{(h)} = \text{softmax}_j\!\left(\frac{\hat{q}_i^{(h)\top} \hat{k}_j^{(h)}}{\sqrt{d_h}} + W_b^{(h)}\,\text{LN}(p_{ij}) + m_j^{\text{pad}}\right) \odot \sigma\!\left(W_g^{(h)}\,\text{LN}(p_{ij})\right), \qquad o_i^{(h)} = \sum_j \text{Attn}_{ij}^{(h)} v_j^{(h)}
```

On layers $`\ell \in \{0, 2, 4\}`$, low-rank $`O(N^2 d_p)`$ factorized updates evolve pairwise representations cleanly in `fp32`:

```math
p_{ij}^{(\ell+1)} = p_{ij}^{(\ell)} + \text{Dropout}\!\left(W_{p1}(u_i \odot w_j) + W_{p2}(u_i - w_j)\right), \qquad u_i = W_u h_i,\; w_j = W_w h_j \in \mathbb{R}^{64}
```

- **Slot Compression & Set Fusion**: $`K_q = 4`$ cross-attention queries summarize each spectrum; across $`S_u`$ spectra, `4` Set Fusion Transformer layers apply spectrum-relation biases (polarity match/opposite, adduct equality, $`\Delta m_{\text{prec}}`$, energy delta, and same-spectrum indicator), pooling via quality-aware attention into $`\mathbf{z}_{\text{mol}} \in \mathbb{S}^{511}`$, `fp_logits` ($`\mathbb{R}^{4096}`$), `aux_preds` ($`\mathbb{R}^{32}`$), and an EMA cross-spectrum prediction head.

### 4.3 Cleavage-Aware 2D Graph Backbone (`g_psi`, `21.96M` Params)

Implemented in [graph_backbone.py](../src/specworld/models/graph_backbone.py), 8 Graph Transformer layers ($`d=512, H=8, d_{\text{ff}}=1024`$, QK-Norm, bonded edge updates, virtual `[CLS]` node) process `node_feats[64]`, `edge_feats[16]`, and `spd_mat[0..13]` on tautomer-canonical 2D molecular graphs, emitting atom states $`\{\mathbf{v}_a\}`$, boundary bond states $`\{\mathbf{e}_{ab}\}`$, and $`L_2`$-normalized $`\mathbf{z}_{\text{graph}}`$. Full feature dimensions are documented in [Cheminformatics Contracts](chemistry_and_data_contracts.md).

### 4.4 Hierarchical Bitset `H(G)` and Physics-Masked Forward Simulator (`6.88M` Params)

Instead of slow combinatorial bond breaking, [subformula_basis.py](../src/specworld/chemistry/subformula_basis.py) constructs an exact topological basis $`\mathcal{H}(G)`$ in Numba using `uint64[2]` atom bitsets (supporting up to 128 heavy atoms, executing in **`1.351 ms/mol`** median on single CPU core across 20 NPs):
- **Tier 0**: Intact parent $`\mathbf{h}_M`$, 21 curated closed-shell neutral losses (`NEUTRAL_LOSSES`), and adduct-carrier ion slots (`HCOO-`, `Cl-`, `Na+`).
- **Tier 1 (`O(|V|)` Tarjan Bridges)**: Single DFS traversal yields exact left/right atom bitmasks for all acyclic bridge bonds.
- **Tier 2A (Verified Same-Block 2-Edge Cuts)**: Enumerates bond pairs within each biconnected block and retains disconnecting pairs via cycle-basis XOR / BFS verification (capturing all RDA, glycoside cross-ring, and macrocycle cleavages).
- **Tier 2B (2-Bridge XOR Internal Chains)**: Constant-time integer XOR $`\text{mask}(b_1) \oplus \text{mask}(b_2)`$ isolates internal peptide/glycoside spans between ancestor-descendant bridges.
- **Tier 2C (3-Cut Glycoside / Core Extension)**: Performs ring 2-cuts inside core aglycone blocks unlocked by labile glycosidic/ester bridge cleavages plus 3-bridge hub XOR cuts (`83`-heavy-atom saponins scale cleanly to `768` slots in `12.203 ms`).
- **Tier 3 (Secondary Neutral Losses)**: Applies compatible `1`-step neutral losses (`H2O`, `CO`, `CO2`, `NH3`, `C2H2O`) to Tier 1/2 fragments.

Each `(heavy_formula, H_anchor)` slot pools retained atom embeddings and cleaved boundary bond embeddings into a 2-layer AdaLN-Zero Forward Transformer (`forward_simulator.py`), predicting logits $`\alpha_{k,\delta,q}`$, presence logits $`\beta_{k,\delta,q}`$, and an unexplained-TIC sink logit $`\alpha_{\text{unexp}}`$ across $`\delta_H \in [-6, +6]`$ ($`13`$ H-shift bins) and $`q \in \{0, 1\}`$. Merged collision energies are modeled as a learned convex superposition $`\hat{p}_{\text{merged}} = \sum_m \omega_m \hat{p}^{(m)}`$. Exact monoisotopic cell masses satisfy:

```math
\hat{m}_{k, \delta, q} = M_{\text{heavy}}(\mathbf{h}_k) + (H_{\text{anchor}, k} + \delta_H)\, m_{\text{H}} + \Delta m_{\text{ion}}(a_s, q)
```

Hard elemental physics masking forces invalid cells to $`-\infty`$ whenever:
1. $`q = 1`$ is unsupported for adduct $`a_s`$.
2. Any element violates $`0 \le E_{\text{ion}}[e] \le E_{\text{prec}}[e]`$ (enforcing $`\text{O} \ge 0`$ on dehydrated adducts and $`H_{\text{ion}} \le H_{\text{prec}}`$ so parent + H cannot alias $`^{13}\text{C}`$ $`M+1`$).
3. $`\hat{m}_{k, \delta, q} \notin [20.0,\ m_{\text{prec}} + 2.0]\text{ Da}`$.
4. Neutral fragment composition violates $`\text{RDBE}_{\text{neutral}}(\mathbf{h}_k, H_{\text{anchor}, k} + \delta_H) \ge -1.0`$, assigning monovalent valence to carriers (`Na`, `K`, `Cl`) so saturated lipids ionized as `[M+Na]+`, `[M+K]+`, or `[M+NH4]+` are never falsely masked.

### 4.5 Exact Measured Parameter Breakdown (`world_model_stage_a.yaml`)

| Component | Measured Parameters | Functional Role |
| :--- | :---: | :--- |
| `condition_encoder` | `490,080` | Adduct, polarity, DeepSets CE, instrument, base-peak encoding |
| `peak_encoder` | `24,511,584` | `fp32` Fourier tokens + 6L pairwise $`\Delta m/z`$ transformer with 4D gate |
| `set_fusion` | `14,983,368` | `K_q=4` slot compressor + 4L set fusion + `z_mol`/`FP`/`Aux`/`xSpec` heads |
| `graph_backbone` | `21,958,024` | 8L Cleavage-Aware 2D Graph Transformer |
| `forward_simulator` | `6,877,877` | Rep-anchored slot fusion + 2L AdaLN-Zero + merged-CE forward head |
| `log_logit_scale` (`other`) | `1` | Learnable inverse temperature clamped to `[1.0, 50.0]` |
| **Unified World Model Total** | **`68,820,934`** | **End-to-end bidirectional encoder and simulator** |
| *FormulaCrossAttentionHead* | *`2,518,784`* | Stage 1 listwise formula reranker on frozen `z_mol` |
| *SafeDiffusionDecoder / AR* | *`16,378,304`* | Route C2 `128`-token SAFE generative decoder (and AR fallback) |

### 4.6 Composite Losses and Stage 2B Renormalization

Implemented in [forward_simulator.py](../src/specworld/models/forward_simulator.py) and [world_model.py](../src/specworld/models/world_model.py), training minimizes a five-term multi-task objective strictly computed in `fp32`:

```math
\mathcal{L}_{\text{total}} = 1.0\,\mathcal{L}_{\text{CL}} + 1.5\,\mathcal{L}_{\text{fwd}} + 1.0\,\mathcal{L}_{\text{fp}} + 0.25\,\mathcal{L}_{\text{xspec}} + 0.1\,\mathcal{L}_{\text{aux}}
```

1. **Forward Physics Simulation Loss ($`\mathcal{L}_{\text{fwd}}`$)**: Probabilities from cells sharing the same total elemental ion formula are scatter-summed before peak matching, eliminating exact-mass formula contradictions. Peak-matched intensities yield an $`(N_{\text{obs}} + 2)`$-bin distribution explicitly decoupling unmatched false-positive predicted mass $`\hat{p}_{\text{miss}}`$ ($`y_{\text{miss}} = 0`$) from the unexplained TIC sink $`\hat{p}_{\text{unexp}}`$ ($`y_{\text{unexp}} = 1 - \rho_{\text{cov}}(s)`$):

```math
\hat{\mathbf{q}} = \left[\hat{p}_1^{\text{obs}}, \dots, \hat{p}_{N_{\text{obs}}}^{\text{obs}},\, \hat{p}_{\text{miss}},\, \hat{p}_{\text{unexp}}\right], \qquad \mathbf{y} = \left[y_1^{\text{obs}}, \dots, y_{N_{\text{obs}}}^{\text{obs}},\, 0,\, 1 - \rho_{\text{cov}}(s)\right]
```

Applying stop-gradient Li et al. (2021) entropy exponent $`w_{\text{obs}} = \operatorname{clip}(0.25 + 0.25 S(\mathbf{y}_{\text{obs}}), 0.25, 1.0)`$ and the **zero-preserving shifted power transform** ($`\epsilon = 10^{-5}`$):

```math
\tilde{q}_i = \frac{(\hat{q}_i + \epsilon)^{w_{\text{obs}}} - \epsilon^{w_{\text{obs}}}}{\sum_j \left[(\hat{q}_j + \epsilon)^{w_{\text{obs}}} - \epsilon^{w_{\text{obs}}}\right]}
```

eliminates empty-bin normalization dilution while keeping gradients finite when $`\hat{q}_i \to 0`$. The forward term combines JSD Spectral Entropy ($`\mathcal{L}_{\text{ent}} = \text{JSD}(\tilde{\mathbf{q}} \,\|\, \tilde{\mathbf{y}}) / \ln 2`$), square-root Cosine ($`\mathcal{L}_{\text{cos}}`$), and FocalBCE ($`\gamma = 2.0, \alpha_{\text{pos}} = 0.75`$) presence loss gated by coverage $`\rho_{\text{cov}}(s) \ge 0.25`$:

```math
\mathcal{L}_{\text{fwd}} = w_{\text{qual}}(s)\, \mathbb{I}[\rho_{\text{cov}}(s) \ge 0.25] \left(1.0\,\mathcal{L}_{\text{ent}} + 0.5\,\mathcal{L}_{\text{cos}} + 0.2\,\mathcal{L}_{\text{pres}}\right)
```

At **Stage 2B inference** ([features.py](../src/specworld/ranking/features.py)), `p_unexp` is explicitly dropped and physical ion cells are renormalized to sum to `1.0` (`renormalize_physical=True`) prior to computing Forward Spectral Entropy and Modified Cosine, while unexplained residual $`R(G)`$ evaluates strictly inside $`\delta_H \in [-4, +4]`$ excluding `+1`/`+2` isotopes.

2. **Symmetric Mass-Bucketed InfoNCE ($`\mathcal{L}_{\text{CL}}`$)**: Minibatches pack $`4\text{ to }8`$ structural isomers per formula/$`\pm 15\text{ ppm}`$ mass bucket (`hard_negatives.py`), computing bidirectional contrastive loss between $`\mathbf{z}_{\text{mol}}`$ and $`\mathbf{z}_{\text{graph}}`$ (augmented with an optional stop-grad `Bio-Core+` queue in Stage B and `0.1` single-spectrum alignment).
3. **Weighted 4096-Bit Fingerprint Loss ($`\mathcal{L}_{\text{fp}}`$)**: Bit-weighted BCE with $`w_d = \min(5.0, \sqrt{(1 - \pi_d)/(\pi_d + 10^{-4})})`$.
4. **EMA Cross-Spectrum Prediction ($`\mathcal{L}_{\text{xspec}}`$) & Auxiliary Loss ($`\mathcal{L}_{\text{aux}}`$)**: Predicts held-out EMA single-spectrum latents ($`\beta_{\text{EMA}} = 0.996`$) on $`S_u \ge 2`$ bags alongside 32-dim element/descriptor targets.

---

## 5. Three Candidate Engines and Safe Generative Synthesis

### 5.1 Engine A (`spectral_library.py`) & Engine B (`structure_index.py`, `stage2a_prefilter.py`)

- **Engine A**: Searches MMAP `peaks_mz`, `peaks_prob`, `sorted_prec`, and `sorted_neutral` across compatible cross-adduct pairs, combining Flash Entropy, Modified Cosine, `lib_timstof_hit`, library top-1 margin, and optional FAISS latent cosine, while supplying mass-unconstrained structural analogs to Engine C.
- **Engine B**: Queries compacted open-licensed **`Bio-Core+`** LMDB (`readonly=True, lock=False, readahead=False`; excluding proprietary resources such as DrugBank) within a $`\pm 25\text{ ppm}`$ bypass window, ranking candidates via vectorized 4096-bit block-weighted Bayesian LLR (`fp_llr_blk`), `int8`-quantized $`\mathbf{z}_{\text{graph}}`$ dot products, and `log_bio_prior`, with an extensible 256-shard `blake2b` Parquet interface (`PubChemShardStore`).

### 5.2 Engine C: Formula-Delta Analog Edits & Deadlock-Free SAFE Diffusion

- **Route C1 (`analog_transforms.py`, `analog_generator.py`)**: Computes exact sparse signed formula deltas from Engine A/B seed analogs toward Stage 1 target formulas (`compute_formula_delta`, `subtract_formula_deltas`, `invert_formula_delta`):

```math
\Delta F_{\text{tot}} = (\mathbf{h}_{\text{tgt}}, H_{\text{tgt}}) - (\mathbf{h}_{\text{src}}, H_{\text{src}}), \qquad \Delta F_{\text{rem}} = \Delta F_{\text{tot}} - \Delta F_1
```

Applying `51` curated bidirectional enzymatic SMARTS transformations plus up to `2,500` $`\Delta F`$-indexed single-cut MMPs, Route C1 executes exact 1-step transformation lookups, $`\Delta F = 0`$ regioisomer shifts, and meet-in-the-middle 2-step beam search (`beam_width = 24`, `max_step1_per_seed = 16`, `max_c1_candidates = 60`), enforcing strict valence sanitization, anti-Bredt checks, `max_sa_score = 7.5`, and exact full-formula verification.
- **Route C2 (`safe_codec.py`, `safe_diffusion.py`)**: `16,378,304`-parameter 6-layer DiT masked discrete diffusion decoder (`d_model = 384`, `n_heads = 6`, `n_layers = 6`, `d_ff = 1536`, `adaln_rank = 192`, `max_seq_len = 160`, `d_mol = 512`, `fp_bits = 4096`, `dropout = 0.1`, with architectural parity `SafeAutoregressiveDecoder` fallback) operating over an explicit `128`-token BRICS SAFE vocabulary (`DELTA_TABLE`). During denoising, candidate unmasking commits tokens sequentially while decrementing remaining heavy-atom vector $`\mathbf{R} = \mathbf{h}_{\text{target}} - \sum \Delta[v]`$ and mask count $`m`$:
  - Masks any token $`v`$ exceeding remaining element budget $`\mathbf{R}`$.
  - Whenever $`m = \sum_e R_e`$, masks all zero-atom syntax/ring tokens.
  - Whenever $`\sum_e R_e = 0`$, masks all heavy-atom tokens and permits termination.
  This guarantees **100% heavy-atom stoichiometry exactness and zero deadlocks** across arbitrary random target formulas (`test_analog_and_safe.py`).

---

## 6. Stage 3 Meta-Reranker (`28` Features) and Hierarchical Top-25 Allocator

Merged candidates deduplicated on `metric_ik14` are scored across **28 orthogonal features** (`STAGE3_FEATURE_NAMES` in [features.py](../src/specworld/ranking/features.py)), preserving missing-route domain sentinels (`SENTINEL_ENGINE_A = -1.0`, `SENTINEL_NON_DB = -9.0`, `SENTINEL_NON_C = -1.0`, `SENTINEL_CYCLE_SKIP = -1.0`):

| Group (Count) | Exact Feature Names in `STAGE3_FEATURE_NAMES` | Physical Role and Sentinel Convention |
| :--- | :--- | :--- |
| Provenance (`4`) | `route_in_engine_a`, `route_in_engine_b`, `route_in_engine_c1`, `route_in_engine_c2` | Binary route membership indicators |
| Engine A Class 1 (`4`) | `lib_max_ent`, `lib_max_modcos`, `lib_timstof_hit`, `lib_top1_margin` | Quality-weighted library match & top-1 margin (`-1.0` if non-Engine A) |
| Stage 1 & 2A (`5`) | `stage1_formula_prob`, `stage1_formula_entropy`, `cos_zmol_zgraph`, `fp_llr_blk`, `log_bio_prior` | Formula posterior, latent cosine, 4096-bit LLR, bio prior (`-9.0` if non-DB) |
| Stage 2B Physics (`7`) | `fwd_entropy_agg`, `fwd_entropy_max`, `fwd_modcos_agg`, `fwd_unexplained_res`, `fwd_peak_recall_1pct`, `p_unexp_mean`, `cycle_latent_cos` | Forward simulator similarity (with `p_unexp` dropped), `[-4, +4]` residual `R(G)`, recall at 1%, and optional cycle cosine (`-1.0` if skipped) |
| Structural Meta (`4`) | `prec_abs_ppm_err`, `np_likeness`, `sa_score`, `edit_steps` | Mass error, NP-likeness, SA penalty, C1/C2 edit distance (`-1.0` if non-C) |
| Pool & Bag Context (`4`) | `z_cos_pool`, `z_fwd_ent_pool`, `margin_fwd_ent_top1`, `bag_num_spectra` | Within-candidate-pool z-scores, margin vs pool leader, and bag size $`S_u`$ |

In [reranker.py](../src/specworld/ranking/reranker.py), `Stage3MetaReranker` enforces an automated `SplitLeakageError` barrier rejecting any lockbox or quarantined molecules, groups folds strictly by `cluster_id` / `metric_ik14`, fits a 4-model ensemble blended with fixed weights `(0.35, 0.25, 0.25, 0.15)` (`LGBMClassifier`, `LGBMRanker` `lambdarank`, `CatBoostClassifier`, and `ListNetNoneMLP`), and calibrates ensemble outputs via regularized 1D `PlattCalibrator` (persisted natively without insecure pickle code in `.txt`, `.cbm`, and `.pt`).

Within `ListNetNoneMLP` (`hidden_dims = (128, 64)`, LayerNorm, SiLU, `dropout = 0.15`), standardized candidate feature vectors yield hidden states $`\mathbf{h}_i = f_{\text{enc}}(\mathbf{x}_i)`$, pooled bag statistics $`\mathbf{z}_{\text{pool}} = [\bar{\mathbf{h}},\, \max_i \mathbf{h}_i]`$, candidate logits $`\ell_i = \mathbf{w}_c^\top \mathbf{h}_i + b_c`$, and a pool-conditioned absence logit $`\ell_{\text{NONE}} = f_{\text{NONE}}(\mathbf{z}_{\text{pool}})`$ normalized jointly over $`N + 1`$ outcomes (`predict_bag_probs`):

```math
P(\text{cand}_i \mid \mathcal{P}_u) = \frac{\exp(\ell_i)}{\exp(\ell_{\text{NONE}}) + \sum_{j=1}^{N} \exp(\ell_j)}, \qquad P(\text{NONE} \mid \mathcal{P}_u) = \frac{\exp(\ell_{\text{NONE}})}{\exp(\ell_{\text{NONE}}) + \sum_{j=1}^{N} \exp(\ell_j)}
```

Blended ensemble logits $`s_i`$ are calibrated on out-of-fold validation predictions using `PlattCalibrator` (`calibration_lr = 0.05`, `calibration_steps = 200`), minimizing binary cross-entropy with $`10^{-3}(w^2 + b^2)`$ L2 regularization ($`w \ge 10^{-3}`$):

```math
p_{\text{cal}}(s_i) = \sigma\!\left(w \cdot \operatorname{clip}\!\left(\frac{s_i - \mu}{\max(\sigma_s, 10^{-8})},\, -15,\, 15\right) + b\right)
```

Finally, [slot_allocator.py](../src/specworld/ranking/slot_allocator.py) modulates base novelty class priors $`(p_1, p_2, p_3)`$ dynamically per bag using strongest Engine A Flash Entropy $`S_{\text{ent}} = \max_{c \in \text{EngA}} \text{ent}(c)`$ (`lib_max_ent`) and $`a_{\text{abs}} = \operatorname{clip}(P(\text{NONE} \mid \mathcal{P}_u), 0, 1)`$. Letting $`a_{\text{boost}} = \sigma(7.0\,(S_{\text{ent}} - 0.65))`$ when Engine A candidates exist (else `0.05`):

```math
\tilde{w}_1 = \max\!\left(p_1 (0.2 + 2.5\,a_{\text{boost}})(1.1 - 0.5\,a_{\text{abs}}),\, 10^{-3}\right), \quad \tilde{w}_2 = \max\!\left(p_2 (1.0 + 0.3\,a_{\text{abs}}),\, 10^{-3}\right), \quad \tilde{w}_3 = \max\!\left(p_3 (0.9 + 0.6\,a_{\text{abs}}),\, 10^{-3}\right)
```

After normalizing $`(w_1, w_2, w_3)`$ and applying a $`1.25\times`$ weight boost for verified Engine A timsTOF hits (`lib_timstof_hit > 0.5`), hierarchical candidate posteriors combine formula, route, and Stage 3 score:

```math
P(G_c \mid \mathcal{B}_u) \propto P(F(G_c) \mid \mathcal{B}_u)\, P(\text{route}(G_c) \mid \mathcal{B}_u, F)\, P(G_c \mid \mathcal{B}_u, F, \text{route})
```

applies RDKit `2026.03.3` `metric_ik14` deduplication, enforces mild tail hedging optimized via minimax MRR@25 across five prior mixes (`PRIOR_MIXES_5`), and fills any shortfalls deterministically using `apply_fallback_ladder`.

---

## 7. Phase-Separated Dual-T4 Offline Kaggle Inference

To execute comfortably within Kaggle's ~29 GB CPU RAM ceiling and 9-hour runtime cap with internet disabled ([infer_kaggle.py](../src/specworld/pipelines/infer_kaggle.py)):

```mermaid
sequenceDiagram
    participant NB as kaggle_submission.ipynb
    participant PH1 as Phase I CPU and MMAP Retrieval
    participant W0 as Phase II Worker 0 GPU 0
    participant W1 as Phase II Worker 1 GPU 1
    participant PH3 as Phase III Merge and Validate

    NB->>NB: Offline --no-index install pinned to rdkit==2026.03.3
    NB->>PH1: Audit test.parquet, run Stage 1 Consensus and Engines A/B/C1
    PH1-->>NB: Write phase1_shard_0.pkl and phase1_shard_1.pkl, free CPU indexes via gc.collect
    par Strided Dual-T4 Worker 0 (mol_idx mod 2 == 0)
        NB->>W0: Spawn specworld infer-shard on CUDA_VISIBLE_DEVICES=0 with 5h watchdog
        W0->>W0: Run Route C2, Stage 2B fp16/fp32, and Stage 3 Allocation
        W0-->>NB: Atomic write phase2_shard_0.parquet
    and Strided Dual-T4 Worker 1 (mol_idx mod 2 == 1)
        NB->>W1: Spawn specworld infer-shard on CUDA_VISIBLE_DEVICES=1 with 5h watchdog
        W1->>W1: Run Route C2, Stage 2B fp16/fp32, and Stage 3 Allocation
        W1-->>NB: Atomic write phase2_shard_1.parquet
    end
    NB->>PH3: Gather shards, apply fallback ladder, run validate_submission_df
    PH3-->>NB: Atomic export validated /kaggle/working/submission.csv
```

- **Turing `sm_75` (`fp16`) Safeguards**: CUDA inference runs inside `torch.amp.autocast("cuda", dtype=torch.float16)` with explicit `float32` Fourier/softmax/entropy math and automatic `fp32` fallback inside `SafeDiffusionSampler` if numerical instability occurs.
- **5-Hour Watchdog & Guaranteed Completeness**: If wall time exceeds `watchdog_max_seconds` (`18000s`), shards transition remaining molecules gracefully to deterministic Stage 2A / Engine A ordering and `apply_fallback_ladder`, ensuring `100%` valid `25`-slot rows in `/kaggle/working/submission.csv`.

---

## 8. Scientific Literature Grounding

1. **Li, Y., Kind, T., Folz, J., Vaniya, A., Mehta, S. S., & Fiehn, O. (2021)**. Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification. *Nature Methods*, 18, 1524-1531.
2. **Li, Y., & Fiehn, O. (2023)**. Flash entropy search to query all mass spectral libraries in real time. *Nature Methods*, 20, 1475-1478.
3. **Kind, T., & Fiehn, O. (2007)**. Seven Golden Rules for heuristic filtering of molecular formulas obtained by accurate mass spectrometry. *BMC Bioinformatics*, 8, 105.
4. **Goldman, S., Wohlwend, J., Stražar, M., Haroush, G., Xavier, R. J., & Coley, C. W. (2023)**. Annotating metabolite mass spectra with domain-inspired chemical formula transformers (MIST / MIST-CF). *Nature Machine Intelligence*, 5, 965-979.
5. **Bushuiev, R., Bushuiev, A., de Jonge, N. F., Young, A., Kretschmer, F., Samusevich, R., et al. (2024)**. MassSpecGym: A benchmark for the discovery and identification of molecules. *Advances in Neural Information Processing Systems (NeurIPS)*, 37.
6. **Bushuiev, R., Bushuiev, A., Samusevich, R., Brungs, C., Kerssemakers, J., van der Hooft, J. J. J., & Pluskal, T. (2025)**. Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS. *Nature Biotechnology*.
7. **Young, A., Wang, B., & Rost, H. L. (2025)**. FraGNNet: A deep probabilistic model for mass spectrum prediction over fragmented subformula DAGs. *Transactions on Machine Learning Research (TMLR)*.
8. **Nowatzky, Y., Russo, F. F., et al. (2025)**. FIORA: Local neighborhood-aware graph neural networks for MS/MS bond-cleavage probability prediction. *Nature Communications*.
9. **Noutahi, E., Gabellini, C., Craig, M., Lim, J. S., & Tossou, P. (2024)**. Gotta be SAFE: a new framework for molecular design. *Digital Discovery*, 3, 796-804.
10. **Bohde, M., et al. (2025)**. DiffMS: Diffusion generation of molecules conditioned on atomic formulas from mass spectra. *International Conference on Machine Learning (ICML)*.
11. **Wang, Y., et al. (2025)**. MADGEN: Scaffold-guided masked autoregressive/diffusion generation for de novo MS/MS elucidation. *International Conference on Learning Representations (ICLR)*.
12. **Chandrasekhar, V., Rajan, K., Kanakam, S. R. S., et al. (2025)**. COCONUT 2.0: A comprehensive overhaul and curation of the collection of open natural products database. *Nucleic Acids Research*, 53(D1).
