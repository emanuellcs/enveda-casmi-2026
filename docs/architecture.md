# SpecWorld System Architecture and Mathematical Specification

`specworld` is an original, physics-grounded machine learning system for 2D small-molecule structure elucidation from high-resolution LC-MS/MS spectra built for the **Enveda CASMI 2026** benchmark. It pairs a **68.82M-parameter Unified Bidirectional World Model** with three complementary candidate generation routes (cross-adduct spectral library search, Bio-Core+ database retrieval with optional PubChem formula shards, and formula-delta-directed analog editing plus formula-constrained SAFE-SMILES generation), unified under physical subformula forward verification and calibrated Mean Reciprocal Rank at 25 (`MRR@25`) slot allocation.

---

## 1. End-to-End System Architecture

```mermaid
flowchart TD
    IN["Molecule Bag: S_u = 1..16 Spectra on Bruker timsTOF"] --> PREP["Deterministic Preprocessing: Precursor-First Extract, 10 ppm Merge, Windowed Top-128"]
    PREP --> ENC["Inverse Encoder: Pairwise Delta-m/z Transformer + Set Fusion -> z_mol, p_fp, p_elem"]
    PREP --> ST1["Stage 1: Huber Consensus Mass + Halogen Gating + 2.52M Formula Cross-Attention"]
    ENC --> ST1

    ST1 --> EA["Engine A (Class 1): Neutral-Mass & Prec-m/z Flash Entropy + ModCos + Latent Search"]
    ST1 --> EB["Engine B (Class 2): Bio-Core+ +-25 ppm Bypass & blake2b PubChem Formula Shards"]
    ST1 --> EC["Engine C (Class 3): C1 Delta-F SMARTS/MMPs + C2 16.38M Formula-Constrained SAFE"]

    ENC --> EA
    ENC --> EB
    ENC --> EC
    EA -. "Top Mass-Unconstrained Analogs" .-> EC
    EB -. "Bio-Core+ Analog Seeds" .-> EC

    EA --> POOL["Unified Candidate Pool Deduplicated on RDKit 2026.03.3 metric_ik14"]
    EB --> POOL
    EC --> POOL

    POOL --> FWD["Stage 2B: Cleavage-Aware 2D Graph Backbone + Subformula Forward Simulator"]
    PREP --> FWD
    ENC --> FWD

    FWD --> META["Stage 3: Cluster/IK14-OOF Calibrated Meta-Reranker (LGBM + CatBoost + ListNet-NONE)"]
    META --> ALLOC["Hierarchical Posterior MRR@25 Slot Allocator + 5-Mix Minimax Hedge"]
    ALLOC --> SUB["submission.csv (Validated 1..25 Distinct InChIKey14 Guesses)"]
```

### 1.1 Package Boundary and Module Layout

Strict acyclic dependencies enforce clean separation between pure RDKit/Numba chemistry and PyTorch/GBDT modeling:

```mermaid
flowchart LR
    CHEM["chemistry/ (Python + RDKit + NumPy + Numba: ZERO PyTorch)"] --> DATA["data/ (PyArrow + Pandas + Preprocessing + Splits)"]
    CHEM --> RET["retrieval/ (MMAP LMDB + FAISS + PyArrow: ZERO PyTorch)"]
    CHEM --> MOD["models/ (PyTorch + AMP + Physics Forward Loss)"]
    DATA --> MOD
    DATA --> PIPE["pipelines/ (YAML Config + CLI Orchestration)"]
    RET --> PIPE
    MOD --> PIPE
    MOD --> RANK["ranking/ (Stage 2B + GBDT + ListNet-NONE + Allocator)"]
    RET --> RANK
    RANK --> PIPE
```

The zero-PyTorch boundary on `src/specworld/chemistry/` is continuously verified by an AST test in [test_dependency_boundary.py](../tests/test_dependency_boundary.py), and retrieval's PyTorch isolation is checked in [test_retrieval_engines.py](../tests/test_retrieval_engines.py).

---

## 2. Mass Spectrometry Physics, Adducts, and Preprocessing

### 2.1 Canonical Competition Metric Alignment

Official CASMI 2026 scoring compares each ranked SMILES against ground truth using **RDKit `2026.03.3`**:
1. Parse SMILES with `Chem.MolFromSmiles` (via [canonicalize.py](../src/specworld/chemistry/canonicalize.py)).
2. Pre-gate on `heavy_atom_composition(smiles)` (sorted non-H element counts ignoring formal charge, preserving protomer and zwitterion equivalence while rejecting composition mismatches).
3. Call `Chem.RemoveStereochemistry(mol)` strictly **before** `rdMolStandardize.TautomerEnumerator().Canonicalize(mol)` with default tautomer enumerator settings.
4. Truncate `Chem.MolToInchiKey(canonical_mol)[:14]` to `metric_ik14`.

Omitting step 3 causes stereo-pinned enones (for example `C=C(C)C1CCC2CCC(=O)C=C2C1` vs `C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1`) to diverge (`UMCVTKGFWFSNGJ` vs `PUSIBJUZNMNGHT`); our canonicalizer matches official scoring (`1.0`).

### 2.2 Competition Adduct Chemistry and Carrier Channels

All 10 test adducts plus unknown training adducts are modeled in [adducts.py](../src/specworld/chemistry/adducts.py) using CODATA-2018 atomic masses and electron-mass corrections ($m_e = 0.0005485799\text{ Da}$). Specifically, `[M+CH2O2-H]-` is explicitly aliased to `[M+FA-H]-` ($\Delta m = +44.99820285\text{ Da}$), and dehydrated adducts enforce `required_neutral_min_atoms`. Forward ion simulation explicitly separates de-adducted fragments ($q = 0$) from intact carrier-retained ions ($q = 1$, such as $\text{Na}^+$, $\text{K}^+$, $\text{NH}_4^+$, $\text{HCOO}^-$, $\text{Cl}^-$):

| Test Adduct | Canonical Alias | $z$ | Exact $\Delta m$ (Da) | Neutral Min Atoms | Channel $q=0$ | Channel $q=1$ (Carrier) |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `[M+H]+` | `[M+H]+` | $+1$ | $+1.00727645$ | None | $[F + \text{H} + \delta_H \text{H}]^+$ | Masked |
| `[M+NH4]+` | `[M+NH4]+` | $+1$ | $+18.03382555$ | None | $[F + \text{H} + \delta_H \text{H}]^+$ | $[F + \text{NH}_4 + \delta_H \text{H}]^+$ |
| `[M-H2O+H]+` | `[M+H-H2O]+` | $+1$ | $-17.00328823$ | $\text{H} \ge 2, \text{O} \ge 1$ | $[F + \text{H} + \delta_H \text{H}]^+$ | $[F - \text{H}_2\text{O} + \text{H} + \delta_H \text{H}]^+$ |
| `[M-2H2O+H]+` | `[M+H-2H2O]+` | $+1$ | $-35.01385292$ | $\text{H} \ge 4, \text{O} \ge 2$ | $[F + \text{H} + \delta_H \text{H}]^+$ | $[F - 2\text{H}_2\text{O} + \text{H} + \delta_H \text{H}]^+$ |
| `[M+Na]+` | `[M+Na]+` | $+1$ | $+22.98922070$ | None | $[F + \text{H} + \delta_H \text{H}]^+$ | $[F + \text{Na} + \delta_H \text{H}]^+$ |
| `[M+K]+` | `[M+K]+` | $+1$ | $+38.96315791$ | None | $[F + \text{H} + \delta_H \text{H}]^+$ | $[F + \text{K} + \delta_H \text{H}]^+$ |
| `[M-H]-` | `[M-H]-` | $-1$ | $-1.00727645$ | None | $[F - \text{H} + \delta_H \text{H}]^-$ | Masked |
| `[M-H2O-H]-` | `[M-H2O-H]-` | $-1$ | $-19.01784114$ | $\text{H} \ge 2, \text{O} \ge 1$ | $[F - \text{H} + \delta_H \text{H}]^-$ | $[F - \text{H}_2\text{O} - \text{H} + \delta_H \text{H}]^-$ |
| `[M+CH2O2-H]-` | `[M+FA-H]-` | $-1$ | $+44.99820285$ | None | $[F - \text{H} + \delta_H \text{H}]^-$ | $[F + \text{CHOO} + \delta_H \text{H}]^-$ |
| `[M+Cl]-` | `[M+Cl]-` | $-1$ | $+34.96940126$ | None | $[F - \text{H} + \delta_H \text{H}]^-$ | $[F + \text{Cl} + \delta_H \text{H}]^-$ |

### 2.3 Chrysin Reference Spectrum Verification (`H(G)` Grounding)

![Chrysin negative-mode timsTOF MS/MS spectrum showing base peak, precursor peak, and fragmentation pathways](assets/msmsspectrum.png)

*Figure 1: Competition reference timsTOF MS/MS spectrum of Chrysin (`C15H10O4`, `[M-H]-`). Source: Enveda CASMI 2026 Overview.*

Running our Numba subformula basis generator (`build_subformula_basis` at `k_max=768`, implemented in [subformula_basis.py](../src/specworld/chemistry/subformula_basis.py)) on Chrysin yields `195` topological heavy-atom slots (`1,710` valid cells across $\delta_H \in [-6, +6]$) and explains all 6 labeled Figure 1 peaks within `1.4 mDa`:

| Observed $m/z$ | Theoretical $\mathcal{H}(G)$ $m/z$ | Error (mDa) | Error (ppm) | Slot Tier / Cleavage | Neutral Loss | $\delta_H$ | Physical Interpretation |
| :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- |
| `77.0402` | `77.039674` | `-0.526` | `-6.83` | Tier 1 (1 cut) | `NONE` | `+1` | B-ring phenyl anion (`C6H5-`) |
| `101.0400` | `101.039674` | `-0.326` | `-3.23` | Tier 2 (2-cut ring) | `NONE` | `0` | Cleaved C-ring fragment (`C8H5-`) |
| `119.0495` | `119.050238` | `+0.738` | `+6.20` | Tier 2 (2-cut RDA) | `NONE` | `+2` | Retro-Diels-Alder B-ring + 2C (`C8H7O-`) |
| `143.0493` | `143.050238` | `+0.938` | `+6.56` | Tier 3/5 (2-cut + NL) | `C2H2O` | `+3` | Sequential ketene loss from RDA scaffold |
| `165.0696` | `165.070974` | `+1.374` | `+8.32` | Tier 0 (parent NL) | `2CO2` | `0` | Concerted `2 CO2` loss (`C13H9-`) |
| `253.0499` | `253.050632` | `+0.732` | `+2.89` | Tier 0 (intact parent) | `NONE` | `0` | Intact precursor `[M-H]-` (`C15H9O4-`) |

### 2.4 Signal Hygiene and Precursor-Retained Targets

In [preprocess.py](../src/specworld/data/preprocess.py), every raw spectrum undergoes six deterministic steps:
1. Drop peaks with $m_i \le 0$, $I_i \le 0$, or $m_i > m_{\text{prec}} + 2.0\text{ Da}$, then merge centroids within $\max(0.002\text{ Da}, 10\text{ ppm} \cdot m_i)$ by intensity-weighted $m/z$ averaging and summed intensity.
2. Extract precursor peaks within $\max(0.02\text{ Da}, 25\text{ ppm} \cdot m_{\text{prec}})$ into token 0 ($m_0 = m_{\text{prec}}$, intensity ratio $I_{\text{prec}} / (I_{\text{prec}} + I_{\text{frag,max}} + 10^{-8})$).
3. Gate fragment noise filtering strictly using fragment-relative intensity $I_j / I_{\text{frag,max}}$ ($\tau = 0.002$, relaxing to $0.0005$ if fewer than 6 fragments survive) so high-precursor low-CE spectra preserve fragment ions. Forward target `target_probs` ($y_s$) and Engine A library spectra retain intact precursor intensity alongside non-isotope fragments normalized to sum to `1.0`.
4. Flag `+1` ($^{13}\text{C}$, $+1.003355 \pm 0.002\text{ Da}$, $I_i < 0.80 I_j$) and `+2` ($^{37}\text{Cl}/^{34}\text{S}/^{81}\text{Br}$, $[1.9950, 2.0005]\text{ Da}$, $I_i < 1.05 I_j$) isotope peaks in `peak_flags` while excluding them from `y_s` and residual $R(G)$.
5. Apply 50 Da windowed retention (top-6 per window, backfill up to 127 fragments + token 0 = `N_max = 128`).
6. Gate training spectra at $|\text{precursor\_error\_ppm}| \le 50\text{ ppm}$ with weight $w_{\text{qual}}(s) = \exp(-\max(0, |\text{ppm}_s| - 5) / 15)$.

---

## 3. Stage 1 Formula Engine and Unified World Model

### 3.1 Multi-Spectrum Consensus and Stage 1 Formula Cross-Attention (2.52M Params)

Implemented in [formula.py](../src/specworld/chemistry/formula.py) and [formula_head.py](../src/specworld/models/formula_head.py):
- **Huber Consensus Mass**: Combines adduct-adjusted neutral mass estimates across all $S_u$ bag spectra, downweighting `[M-2H2O+H]+` by $0.5$, rejecting $> 25\text{ ppm}$ outliers, and estimating dispersion $\sigma_{\text{ppm}, u} = \max(10.0, 2.5\,\text{MAD}_{\text{ppm}} + 5.0)$ (retaining secondary clusters on disagreement).
- **Halogen Gating & Standalone DB Union**: Enables `{F, Cl, Br, I}` only if the World Model element head predicts $p(e \mid \mathcal{B}_u) \ge 0.05$ or diagnostic `+2` isotope/halide/neutral-loss signals appear, then merges exact-mass closed-shell formulas (Kind & Fiehn RDBE $\ge 0$) with a decoupled database formula table within $\pm 25\text{ ppm}$, pre-pruning to $C_{\max} = 256$.
- **Cross-Attention Ranking & Bio-Core+ Bypass**: The `2,518,784`-parameter `FormulaCrossAttentionHead` scores each candidate formula using `z_mol`, 32-dim auxiliary predictions, mass residual, subformula coverage, RDBE, and biological log-prior with temperature scaling (`fit_temperature`). Meanwhile, Engine B independently bypasses Stage 1 formula filtering over a $\pm 25\text{ ppm}$ mass window inside `Bio-Core+`.

### 3.2 Unified Bidirectional World Model (68.82M Params)

```mermaid
flowchart LR
    subgraph INV["Inverse Encoder Path (39.99M)"]
        direction TB
        PE["Peak Embedder: fp32 Fourier + Defect + NL + 7 Flags"]
        CE["Condition Encoder e_s: Adduct + DeepSets CE + Inst + I_base (0.49M)"]
        PT["Pairwise Delta-m/z Transformer: 6L, d=512, d_p=64, 4D Gate (24.51M total PeakEnc)"]
        SET["Slot Compressor (K_q=4) + 4L Set Fusion + z_mol/FP/Aux/xSpec Heads (14.98M)"]
        PE --> PT --> SET
        CE --> PT
    end

    subgraph GRAPH["2D Molecular Graph Backbone (21.96M)"]
        direction TB
        GF["RDKit 2026.03.3 Tautomer-Canonical Graph: 64d Nodes + 16d Edges + SPD 0..13"]
        GT["8L Cleavage-Aware Graph Transformer g_psi(G): QK-Norm + Edge Updates"]
        GF --> GT
    end

    subgraph FWD["Subformula Forward Simulator (6.88M)"]
        direction TB
        HG["Numba Bitset Basis H(G): <=512 Train / <=768 Infer Slots"]
        FT["2L AdaLN-Zero Forward Transformer + Merged-CE Superposition"]
        OUT["Factorized Head: delta_H [-6..+6] x q {0,1} + p_unexp -> Exact m/z"]
        HG --> FT --> OUT
    end

    GT --> HG
    CE --> FT
    SET -. "Symmetric Mass-Bucket InfoNCE" .- GT
```

Measured parameter counts on default [world_model_stage_a.yaml](../configs/models/world_model_stage_a.yaml) via `UnifiedWorldModel.parameter_breakdown()`:

| Submodule / Component | Measured Parameters | Architectural Details |
| :--- | :---: | :--- |
| `condition_encoder` | `490,080` | Adduct (`11 x 64`), polarity (`2 x 16`), DeepSets CE (`M_ce <= 8`), instrument (`8 x 64`), `base_peak_feats` |
| `peak_encoder` | `24,511,584` | `fp32` Fourier embeddings + 6L pairwise $\Delta m/z$ transformer (`d=512, d_p=64, H=8`, 4D scalar gate, factorized pair updates at layers 0, 2, 4) |
| `set_fusion` | `14,983,368` | `K_q=4` slot compressor + 4L spectrum-relation transformer + `z_mol (512)`, `4096`-bit FP, `32`-dim aux, and xSpec predictor |
| `graph_backbone` | `21,958,024` | 8L cleavage-aware 2D Graph Transformer (`d=512, H=8, d_ff=1024`) over canonical tautomer graphs |
| `forward_simulator` | `6,877,877` | Rep-anchored slot fusion + 2L AdaLN-Zero transformer + merged-CE superposition + `(13 x 2)` intensity/presence heads + `p_unexp` |
| `other` (`log_logit_scale`) | `1` | Learnable inverse temperature clamped to `[1.0, 50.0]` |
| **Total Unified World Model** | **`68,820,934`** | **Shared `d=512` bidirectional latent & physics simulator** |
| *FormulaCrossAttentionHead* | *`2,518,784`* | Stage 1 2L cross-attention head over `z_mol` and `32`-dim formula features |
| *SafeDiffusionDecoder / AR* | *`16,378,304`* | Route C2 6L DiT (`d=384, H=6, d_ff=1536`, `128`-token SAFE vocab) / exact AR fallback |

### 3.3 Physics Forward Simulator Loss and Stage 2B Renormalization

Implemented in [forward_simulator.py](../src/specworld/models/forward_simulator.py) and [world_model.py](../src/specworld/models/world_model.py):
- **Hierarchical Bitset Basis $\mathcal{H}(G)$**: Combines Tier 0 intact parent + 21 curated neutral losses (`NEUTRAL_LOSSES`), Tier 1 Tarjan bridges, Tier 2A same-block 2-edge cuts, Tier 2B XOR 2-bridge internal chains, Tier 2C 3-cut glycoside/aglycone fragments, and Tier 3 secondary neutral losses, grouped by `(heavy_formula, H_anchor)` up to 4 subgraph representatives per slot.
- **Neutral-Composition RDBE Mask**: Forwards analytical masses $\hat{m}_{k, \delta, q}$ with strict physics masking ($0 \le E_{\text{ion}}[e] \le E_{\text{prec}}[e]$, valid $\hat{m} \in [20, m_{\text{prec}} + 2]$, carrier channel validity, and neutral fragment composition $\text{RDBE}_{\text{neutral}} \ge -1.0$ so saturated lipids as `[M+Na]+`, `[M+K]+`, or `[M+NH4]+` are never falsely masked).
- **Zero-Preserving `(N_obs + 2)`-Bin Entropy Loss ($\mathcal{L}_{\text{fwd}}$ in `fp32`)**: Probabilities across duplicate total ion formulas are scatter-summed before peak matching, separating unmatched false-positive predicted mass $\hat{p}_{\text{miss}}$ ($y_{\text{miss}} = 0$) from the unexplained sink $\hat{p}_{\text{unexp}}$ ($y_{\text{unexp}} = 1 - \rho_{\text{cov}}(s)$):
  $$\hat{\mathbf{q}} = \left[\hat{p}_1^{\text{obs}}, \dots, \hat{p}_{N_{\text{obs}}}^{\text{obs}},\, \hat{p}_{\text{miss}},\, \hat{p}_{\text{unexp}}\right], \qquad \mathbf{y} = \left[y_1^{\text{obs}}, \dots, y_{N_{\text{obs}}}^{\text{obs}},\, 0,\, 1 - \rho_{\text{cov}}(s)\right]$$
  Using stop-gradient Li et al. (2021) exponent $w_{\text{obs}} = \text{clip}(0.25 + 0.25 S(\mathbf{y}_{\text{obs}}), 0.25, 1.0)$, the shifted zero-preserving power transform:
  $$\tilde{q}_i \propto \left(\hat{q}_i + \epsilon\right)^{w_{\text{obs}}} - \epsilon^{w_{\text{obs}}} \qquad (\epsilon = 10^{-5},\ \text{fp32})$$
  prevents empty-bin normalization dilution while keeping gradients finite everywhere. Combined training loss: $\mathcal{L}_{\text{total}} = 1.0\,\mathcal{L}_{\text{CL}} + 1.5\,\mathcal{L}_{\text{fwd}} + 1.0\,\mathcal{L}_{\text{fp}} + 0.25\,\mathcal{L}_{\text{xspec}} + 0.1\,\mathcal{L}_{\text{aux}}$.
- **Stage 2B Inference Renormalization (`features.py`)**: During candidate verification (`verify_candidates_stage2b`), `p_unexp` is explicitly dropped and physical ion slots are renormalized to sum to `1.0` (`renormalize_physical=True`) prior to computing Forward Spectral Entropy and Forward Modified Cosine, while unexplained residual $R(G)$ is evaluated strictly over physical bounds $\delta_H \in [-4, +4]$ excluding `+1`/`+2` isotopes.

---

## 4. Three Parallel Candidate Engines, Stage 3 Reranking, and Top-25 Allocation

1. **Engine A ([spectral_library.py](../src/specworld/retrieval/spectral_library.py))**: Dual-sorted MMAP arrays (`sorted_prec`, `sorted_neutral`) + optional MMAP FAISS index over training spectra, computing quality-weighted Flash Entropy, Modified Cosine, cross-adduct shifted matching, and mass-unconstrained analog seeds.
2. **Engine B ([structure_index.py](../src/specworld/retrieval/structure_index.py), [stage2a_prefilter.py](../src/specworld/retrieval/stage2a_prefilter.py))**: Strictly open-licensed `Bio-Core+` MMAP LMDB (COCONUT 2.0, LOTUS, ChEBI, NPAtlas, HMDB, ChEMBL, PubChemLite, annotated PubChem; DrugBank explicitly excluded) scanned within $\pm 25\text{ ppm}$ via 4096-bit block-weighted Bayesian LLR (`fp_llr_blk`) and `int8`-quantized $z_{\text{graph}}$ dot products, plus a pluggable 256-shard `blake2b` Zstd Parquet extension (`PubChemShardStore`).
3. **Engine C ([analog_transforms.py](../src/specworld/chemistry/analog_transforms.py), [safe_codec.py](../src/specworld/chemistry/safe_codec.py), [safe_diffusion.py](../src/specworld/models/safe_diffusion.py), [analog_generator.py](../src/specworld/retrieval/analog_generator.py))**:
   - **Route C1**: `51` bidirectional enzymatic SMARTS transformations plus $\Delta F$-indexed single-cut natural-product MMPs generating exact target-formula 1-step edits, $\Delta F = 0$ regioisomer shifts, and 2-step beam edits.
   - **Route C2**: `16,378,304`-parameter `SafeDiffusionDecoder` (and `SafeAutoregressiveDecoder` fallback) over a fixed `128`-token atom-explicit SAFE vocabulary with sequential heavy-atom budget commitment (`0` deadlocks, `100%` heavy-atom count exactness).

4. **Stage 3 Reranker & Top-25 Slot Allocator ([reranker.py](../src/specworld/ranking/reranker.py), [slot_allocator.py](../src/specworld/ranking/slot_allocator.py))**:
   - Extracts all **28 orthogonal features** (`STAGE3_FEATURE_NAMES`) covering route provenance (`route_in_engine_{a,b,c1,c2}`), Class 1 library scores/margins (`-1.0` sentinel when absent), Stage 1 formula confidence, Stage 2A `cos_zmol_zgraph`/`fp_llr_blk`/`log_bio_prior` (`-9.0` sentinel when non-DB), Stage 2B physical forward verification (`fwd_entropy_{agg,max}`, `fwd_modcos_agg`, `fwd_unexplained_res`, `fwd_peak_recall_1pct`, `p_unexp_mean`, `cycle_latent_cos`), structural metadata (`prec_abs_ppm_err`, `np_likeness`, `sa_score`, `edit_steps`), and within-pool z-scores/margins.
   - Fits a **cluster/IK14-isolated CV ensemble** (LightGBM Binary Classifier, LightGBM `lambdarank`, CatBoost Classifier, and `ListNetNoneMLP` with explicit pool-conditioned `NONE` absent logit) followed by 1D `PlattCalibrator`, enforcing `SplitLeakageError` against Lockbox/quarantined data.
   - Ranks unique `metric_ik14` structures via hierarchical posterior $P(F \mid \mathcal{B}_u) \cdot P(\text{route} \mid \mathcal{B}_u, F) \cdot P(G \mid \mathcal{B}_u, F, \text{route})$ with mild minimax-optimized tail hedging across 5 novelty priors (`PRIOR_MIXES_5`: `spectrum_heavy`, `balanced`, `novelty_heavy`, `database_heavy`, `class3_extreme`) and a deterministic RDKit-validated fallback padding ladder guaranteeing 25 unique valid guesses per molecule.

---

## 5. Phase-Separated Dual-T4 Offline Kaggle Inference

To execute cleanly inside Kaggle's ~29 GB CPU RAM and 9-hour runtime budget with `internet=False`:

```mermaid
sequenceDiagram
    participant NB as "kaggle_submission.ipynb"
    participant PH1 as "Phase I: CPU/MMAP Retrieval"
    participant W0 as "Phase II Worker 0 (GPU 0)"
    participant W1 as "Phase II Worker 1 (GPU 1)"
    participant PH3 as "Phase III: Merge & Validate"

    NB->>NB: "Offline --no-index install (rdkit==2026.03.3 pinned)"
    NB->>PH1: "Audit test.parquet -> Stage 1 + Engines A/B/C1"
    PH1-->>NB: "Write phase1_shard_{0,1}.pkl; free CPU indexes (gc.collect)"
    par "Strided Subprocesses (mol_idx % 2 == worker_id, OMP_NUM_THREADS=2)"
        NB->>W0: "specworld infer-shard (CUDA_VISIBLE_DEVICES=0, 5h watchdog)"
        W0->>W0: "Route C2 + Stage 2B fp16/fp32 + Stage 3 Rank -> Top-25"
        W0-->>NB: "Atomic phase2_shard_0.parquet"
    and
        NB->>W1: "specworld infer-shard (CUDA_VISIBLE_DEVICES=1, 5h watchdog)"
        W1->>W1: "Route C2 + Stage 2B fp16/fp32 + Stage 3 Rank -> Top-25"
        W1-->>NB: "Atomic phase2_shard_1.parquet"
    end
    NB->>PH3: "Gather shards + fallback ladder + validate_submission_df"
    PH3-->>NB: "Write validated /kaggle/working/submission.csv"
```

---

## 6. Scientific Literature Grounding

- **Spectral Entropy & Flash Entropy Search**: Li et al. (*Nature Methods*, 2021); Li & Fiehn (*Nature Methods*, 2023).
- **Cluster-Disjoint Spectral Benchmarking**: Bushuiev et al. (*NeurIPS*, 2024, MassSpecGym).
- **Contrastive Spectrum Representations & Formula Inference**: Goldman et al. (*Nature Machine Intelligence*, 2023, MIST / MIST-CF); Bushuiev et al. (*Nature Biotechnology*, 2025, DreaMS); Kalia et al. (2024/2025, JESTR).
- **Graph-Cut & Subformula Forward Fragmentation**: Goldman et al. (ICEBERG); Young et al. (*TMLR*, 2025, FraGNNet); Nowatzky et al. (*Nature Communications*, 2025, FIORA).
- **Formula-Constrained & Scaffold-Guided Generation**: Noutahi et al. (*Digital Discovery*, 2024, SAFE); Bohde et al. (*ICML*, 2025, DiffMS); Wang et al. (*ICLR*, 2025, MADGEN).
- **Natural-Product Chemical Space**: Chandrasekhar et al. (*Nucleic Acids Research*, 2025, COCONUT 2.0).
