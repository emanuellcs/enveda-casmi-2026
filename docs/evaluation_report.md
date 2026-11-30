# SpecWorld Evaluation Report, Verification Matrix, and Risk Register

This technical report documents all empirical software/physics benchmarks measured directly inside `docker/Dockerfile.dev` (`Python 3.12.13`, `rdkit==2026.03.3`) separately from full-corpus GPU training, controlled ablations, and untouched Lockbox runs queued for Google Colab (G4/L4) and Kaggle (2x T4). No full-corpus or Lockbox scores are fabricated or extrapolated prior to training completion.

---

## 1. Verified Local CPU Benchmarks and Automated Audits (Measured)

### 1.1 Exact Parameter Inventory (`configs/models/*.yaml`)

Measured directly on default YAML configurations via `UnifiedWorldModel.parameter_breakdown()` and parameter counting in `specworld:dev`:

| Model / Component | YAML Config | Measured Parameters | Architecture Role |
| :--- | :--- | :---: | :--- |
| `UnifiedWorldModel` (Total) | `world_model_stage_a.yaml` | `68,820,934` | Shared $`d=512`$ bidirectional inverse encoder, 2D graph backbone, and forward simulator |
| `condition_encoder` | `world_model_stage_a.yaml` | `490,080` | Adduct (`11`), polarity (`2`), DeepSets CE (`M <= 8`), instrument (`8`), base-peak encoder |
| `peak_encoder` | `world_model_stage_a.yaml` | `24,511,584` | Sub-mDa `fp32` Fourier tokens + 6L pairwise $`\Delta m/z`$ transformer (`d_p=64`, 4D scalar gate) |
| `set_fusion` | `world_model_stage_a.yaml` | `14,983,368` | $`K_q=4`$ slot compressor + 4L set fusion + `z_mol`/`FP`/`Aux`/`xSpec` heads |
| `graph_backbone` | `world_model_stage_a.yaml` | `21,958,024` | 8L Cleavage-Aware 2D Graph Transformer (`d=512, H=8, d_ff=1024`) |
| `forward_simulator` | `world_model_stage_a.yaml` | `6,877,877` | Rep-anchored slot fusion + 2L AdaLN-Zero forward head + `(13 x 2)` grid + `p_unexp` |
| `log_logit_scale` (`other`) | `world_model_stage_a.yaml` | `1` | Learnable inverse contrastive temperature clamped to `[1.0, 50.0]` |
| `FormulaCrossAttentionHead` | `formula_head.yaml` | `2,518,784` | Stage 1 2L cross-attention ranker over `z_mol`, `aux_preds`, and 32-dim formula vectors |
| `SafeDiffusionDecoder` | `safe_diffusion_pretrain.yaml` | `16,378,304` | Route C2 6L DiT (`d=384, H=6, d_ff=1536`, `128`-token SAFE vocabulary) |
| `SafeAutoregressiveDecoder` | `safe_diffusion_pretrain.yaml` | `16,378,304` | Architectural-parity AR fallback over identical `128`-token SAFE vocabulary |

### 1.2 Single-Core CPU Subformula Basis (`H(G)`) Latency and Chrysin Fidelity

Measured inside `specworld:dev` with `OMP_NUM_THREADS=1` via [subformula_basis.py](../src/specworld/chemistry/subformula_basis.py):
- **20 Diverse Natural Products (`SAMPLE_NP_SMILES`, `k_max = 512`)**: warmed single-core median build time = **`1.351 ms/mol`**, p95 = **`16.390 ms/mol`**.
- **83-Heavy-Atom Glycosylated Saponin (`SAPONIN_84_SMILES`, `k_max = 768`)**: builds all **`768`** topological slots across upper `uint64[2]` bitmask indices (`>= 64` atoms) in **`12.203 ms`** on one CPU thread.
- **Chrysin `[M-H]-` Reference Verification (Figure 1)**: generates **`195`** heavy-atom slots (`1,710` valid cells across $`\delta_H \in [-6, +6]`$), matching all 6 labeled MS/MS peaks (`77.0402, 101.0400, 119.0495, 143.0493, 165.0696, 253.0499`) within **`-0.526` to `+1.374 mDa`** (`|ppm| <= 8.32`).

### 1.3 Continuous CPU Verification Suite (`tests/`, `81 passed`, `0` skips)

All 13 CPU test modules run offline inside `docker/Dockerfile.dev` via `pytest -v --strict-markers`, `ruff check src tests`, and `mypy src` (`48` strict-typed source files):

| Test Module | Count | Verified Invariants |
| :--- | :---: | :--- |
| [test_adducts_and_formula.py](../tests/test_adducts_and_formula.py) | `15` | All 10 test adducts + `[M+CH2O2-H]-` -> `[M+FA-H]-` within $`10^{-7}\text{ Da}`$, Huber outlier pruning, halogen gating, DB union |
| [test_models_shapes_grads.py](../tests/test_models_shapes_grads.py) | `14` | Exact `68.82M` / `2.52M` / `16.38M` parameter assertions, `NaN`/`1e9` pad-poisoning tests, physics mask parity across all 10 adducts, fluorinated formula gate, finite gradients |
| [test_canonicalize_and_metric.py](../tests/test_canonicalize_and_metric.py) | `8` | `rdkit==2026.03.3` version pin, stereo-strip before tautomer canon, glucose `WQZGKKKJIJFFOK`, zwitterion heavy-atom gate, all `ParticipantVisibleError` checks |
| [test_config_and_env.py](../tests/test_config_and_env.py) | `6` | YAML override hierarchy, strict Pydantic `extra="forbid"`, deterministic seeding, Python `3.12` CLI assertions |
| [test_retrieval_engines.py](../tests/test_retrieval_engines.py) | `6` | Zero-PyTorch boundary on `retrieval/`, compacted LMDB + MMAP FAISS recall, `blake2b` 256-shard determinism, Engine A shifted match + Bio-Core+ `+-25 ppm` bypass |
| [test_analog_and_safe.py](../tests/test_analog_and_safe.py) | `5` | All `51` enzymatic SMARTS stoichiometry & sanitization, anti-Bredt checks, `128`-token SAFE round-trip, `100%` heavy-atom / `0`-deadlock budget sampler |
| [test_data_pipeline.py](../tests/test_data_pipeline.py) | `5` | Precursor-first extraction, `10 ppm` merge, frag-rel noise gate, `+1`/`+2` isotope flags, `S_u=1..16` ragged collation, `max_tanimoto < 0.70` split verification |
| [test_spectral_metrics.py](../tests/test_spectral_metrics.py) | `5` | Shifted zero-preserving `(p+eps)^w - eps^w` JSD gradient safety, exact scatter-sum invariance, ModCos, isotope-excluded `delta_H in [-4, +4]` residual `R(G)` |
| [test_reranker_and_allocator.py](../tests/test_reranker_and_allocator.py) | `5` | 28-feature sentinels (`-1.0`, `-9.0`), Stage 2B `p_unexp` drop & renormalization, `SplitLeakageError` lockbox & cross-fold cluster guards, GBDT + ListNet-NONE parity, 5-mix minimax |
| [test_subformula_basis.py](../tests/test_subformula_basis.py) | `4` | Hypothesis bitset conservation, saturated lipid `[M+Na]+`/`[M+K]+`/`[M+NH4]+` neutral RDBE tolerance (`>= -1.0`), Chrysin `< 3 mDa`, SMILES order permutation invariance, CPU latency |
| [test_submission_e2e.py](../tests/test_submission_e2e.py) | `3` | Full Phase I -> 2 isolated `infer-shard` subprocesses -> Phase III `.parquet` & `.csv` validation, watchdog fallback completeness, CLI exposure |
| [test_fingerprints_and_graph.py](../tests/test_fingerprints_and_graph.py) | `3` | 4096-bit block packing (`MORGAN_R2`, `MORGAN_R3`, `MACCS`, `RDKIT_PATH`), Top-1024 MI selection, canonical graph & SPD matrix symmetry |
| [test_dependency_boundary.py](../tests/test_dependency_boundary.py) | `2` | AST audit proving zero `torch`, `lightning`, or `cuda` imports inside `src/specworld/chemistry/` |

---

## 2. Formal Evaluation Metrics and Leak-Free Validation Protocol

### 2.1 Primary Metric and Minimax Sensitivity Formulation

Submissions are graded by **Mean Reciprocal Rank at 25** (`MRR@25`) under exact RDKit `2026.03.3` `metric_ik14` matching, paired with **Recall@K** ($`K \in \{1, 5, 25\}`$):

```math
\text{MRR@25} = \frac{1}{U} \sum_{u=1}^{U} \frac{1}{\text{rank}_u}, \qquad \text{Recall@}K = \frac{1}{U} \sum_{u=1}^{U} \mathbb{I}[\text{rank}_u \le K]
```

Because hidden test proportions across novelty classes $`\mathbf{w}^{(m)} = (w_1^{(m)}, w_2^{(m)}, w_3^{(m)})`$ are undisclosed, Stage 3 slot hedging selects tail parameters maximizing the worst-case expected `MRR@25` across five reference prior mixes (`PRIOR_MIXES_5` in [slot_allocator.py](../src/specworld/ranking/slot_allocator.py)):

```math
\max_{\theta_{\text{hedge}}} \min_{m \in \{1..5\}} \sum_{c=1}^{3} w_c^{(m)} \cdot \text{MRR@25}_c(\theta_{\text{hedge}})
```

### 2.2 Three-Tier and Lockbox Isolation Matrix

Enforced programmatically in [splits.py](../src/specworld/data/splits.py), [prepare_data.py](../src/specworld/pipelines/prepare_data.py), [train_diffusion.py](../src/specworld/pipelines/train_diffusion.py), [reranker.py](../src/specworld/ranking/reranker.py), and [evaluate_3tier.py](../src/specworld/pipelines/evaluate_3tier.py):

| Split Partition | Molecule & Spectrum Composition | World Model | Engine A | Engine B | Engine C | Stage 3 CV | Lockbox Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `train` | ~268k `metric_ik14` across 11 libs | Included | Included | Included | Included | **Excluded** | N/A |
| `val_class1a_dev` | ~160 `enveda-np-examples` timsTOF NPs | **Excluded (all libs)** | Other libs | Included | Excluded | Cluster-grouped | Allowed |
| `val_class1b` | Multi-lib NPs (held-out lib bag) | **Excluded** | Other libs | Included | Excluded | Cluster-grouped | Allowed |
| `val_class2_3` (Class 2) | Cluster-disjoint NPs (`Tanimoto < 0.70`) | **Excluded** | **Excluded** | Included | **Purged (< 0.70)** | Same fold as C3 | Allowed |
| `val_class2_3` (Class 3) | Identical bags with `ik14` purged from DB | **Excluded** | **Excluded** | **Purged** | **Purged (< 0.70)** | Same fold as C2 | Allowed |
| `lockbox_timstof` | Untouched ~90 `enveda-np-examples` NPs | **Excluded (all libs)** | Other libs | Included | Excluded | **Blocked (`SplitLeakageError`)** | `--allow-lockbox` |
| `lockbox_np` | Untouched cluster-disjoint NPs | **Excluded** | **Excluded** | C2 in / C3 out | **Purged (< 0.70)** | **Blocked (`SplitLeakageError`)** | `--allow-lockbox` |

### 2.3 Programmatic Anti-Leakage Enforcement and CV Protocol

Leak-free separation is enforced in code rather than by convention alone:
1. **Hard Split Barriers (`assert_no_split_leakage`)**: In [reranker.py](../src/specworld/ranking/reranker.py), `FORBIDDEN_TRAIN_SPLITS = {"lockbox_timstof", "lockbox_np", "quarantined"}` is checked before any Stage 3 model fitting; any violation immediately raises `SplitLeakageError`.
2. **Cluster-Disjoint Cross-Validation (`_group_keys_for_bags`)**: Stage 3 out-of-fold validation executes `GroupKFold(n_splits=5)` keyed strictly by structural `cluster_id` (falling back to canonical `metric_ik14` if missing), preventing close Tanimoto (`>= 0.70`) analogs from appearing in both calibration training and OOF folds.
3. **Purged External Priors & Generative Seeds**: Validation Class 2/3 evaluation explicitly excludes true held-out `metric_ik14` targets from Engine A, removes Class 3 structures from Engine B, purges structural analogs (`Tanimoto >= 0.70`) from MMP rule mining, and trains Route C2 SAFE diffusion strictly on purged molecular pools.
4. **Lockbox CLI Guard (`--allow-lockbox`)**: Both `lockbox_timstof` and `lockbox_np` remain skipped by `evaluate-3tier` unless `--allow-lockbox` is explicitly supplied during final P7 evaluation.

---

## 3. Full-Corpus Training, Lockbox, and Subgroup Scoreboards (Pending P1-P7)

Reproducible execution sequence:
1. `specworld prepare-data --config configs/data/splits_3tier.yaml`
2. `specworld train-world-model --config configs/models/world_model_stage_a.yaml` -> `world_model_stage_b.yaml`
3. `specworld train-formula-head --config configs/models/formula_head.yaml`
4. `specworld build-indexes --config configs/retrieval/index_build.yaml`
5. `specworld train-diffusion --config configs/models/safe_diffusion_pretrain.yaml` -> `safe_diffusion_align.yaml`
6. `specworld train-reranker --config configs/ranking/meta_reranker.yaml`
7. `specworld evaluate-3tier --config configs/ranking/meta_reranker.yaml` (and `--allow-lockbox` strictly at P7 final evaluation)

### 3.1 Quantitative Stage Stop and Promotion Gates

| Stage Gate | Target Metric & Validation Split | Promotion Threshold | Fallback / Action on Gate Failure |
| :--- | :--- | :---: | :--- |
| **P0 Basis Gate** | `Val-Class 1A-Dev` median non-noise `H(G)` coverage | `>= 88%` | Expand Tier 2C / 3-step NL slots; raise inference `k_max` to `1024` |
| **P3 Formula Gate** | `Val-Class 2` Top-5 formula recall (Overall / Fluorinated) | `>= 93%` / `>= 88%` | Lower halogen probability gate or extend Stage 1 calibration epochs |
| **P3 Bypass Gate** | `Bio-Core+` $`\pm 25\text{ ppm}`$ mass-window recall | `>= 98%` | Audit consensus dispersion (`sigma_ppm`) and adduct mass tables |
| **Pre-P6 SAFE Gate** | `Val-Class 3` RDKit validity & exact full-formula yield | `>= 92%` / `>= 25%` | Switch Route C2 cleanly to `SafeAutoregressiveDecoder` (`train.architecture=ar`) |
| **P7 T4 `fp16` Gate** | CUDA T4 `fp16` vs `fp32` forward output cosine drift & NaNs | `< 1.0e-3` / `0 NaNs` | Retain per-batch automatic `fp32` fallback inside `infer_kaggle.py` |
| **P7 Runtime Gate** | 400-molecule Dual-T4 dry run elapsed time & Peak RSS | `<= 4.5 hrs` / `< 15 GB` | Tune `stage2b_verify_top_m`; verify `5h` watchdog triggers cleanly |

### 3.2 3-Tier Generalization and Untouched Lockbox Scoreboard

| Evaluation Split / Subset | Route Regime | Molecules | MRR@25 | Recall@1 | Recall@5 | Recall@25 | Execution Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `val_class1a_dev` (`enveda-np-examples`) | Cross-instrument Class 1 | Pending | TBD | TBD | TBD | TBD | Pending P7 |
| `val_class1b` | Multi-library Class 1 | Pending | TBD | TBD | TBD | TBD | Pending P7 |
| `val_class2_3` (Class 2 DB view) | Open `Bio-Core+` Class 2 | Pending | TBD | TBD | TBD | TBD | Pending P7 |
| `val_class2_3` (Class 3 purged view) | Engine C1 + Engine C2 | Pending | TBD | TBD | TBD | TBD | Pending P7 |
| `val_class2_3` Fluorinated Subset | Fluorine halogen check (`F >= 1`) | Pending | TBD | TBD | TBD | TBD | Pending P3/P7 |
| `lockbox_timstof` (Untouched) | Final Class 1 NP benchmark | Pending | TBD | TBD | TBD | TBD | Locked until P7 |
| `lockbox_np` (Untouched, Class 2/3) | Final Class 2/3 NP benchmark | Pending | TBD | TBD | TBD | TBD | Locked until P7 |

### 3.3 Five-Mix Novelty Sensitivity (`PRIOR_MIXES_5`) and 10-Adduct Breakdown

| Reference Novelty Mix | Class Prior Weights `(Class 1, Class 2, Class 3)` | Val-OOF MRR@25 | Lockbox MRR@25 |
| :--- | :---: | :---: | :---: |
| `spectrum_heavy` | `(0.60, 0.25, 0.15)` | TBD | TBD |
| `balanced` | `(0.35, 0.40, 0.25)` | TBD | TBD |
| `novelty_heavy` | `(0.15, 0.40, 0.45)` | TBD | TBD |
| `database_heavy` | `(0.20, 0.60, 0.20)` | TBD | TBD |
| `class3_extreme` | `(0.10, 0.30, 0.60)` | TBD | TBD |
| **Worst-Case Minimax Objective** | `min_m MRR@25(mix m)` | TBD | TBD |

Per-adduct `MRR@25` and `Recall@25` will be logged automatically by `evaluate-3tier` across all 10 `TEST_CANONICAL_ADDUCTS`: `[M+H]+`, `[M+NH4]+`, `[M+H-H2O]+`, `[M+H-2H2O]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+FA-H]-` (alias of `[M+CH2O2-H]-`), and `[M+Cl]-`, enforcing the Risk R-10 monitor (`|gap vs [M+H]+| <= 0.15 MRR`).

---

## 4. Controlled P4 Ablations and Diagnostic Protocols

### 4.1 P4 Stratified 20% Subset Ablation Design

Executed for `5` epochs per variant on a fixed `20%` stratified training molecule subset:

| Ablation Axis | Baseline Configuration | Experimental Configuration | Decision Criteria |
| :--- | :--- | :--- | :--- |
| **Pairwise Updates** | Static pair bias (`pair_update_layers=()`) | 3-layer low-rank updates (`(0, 2, 4)`) | Retain factorized updates if `Val-Class 2` & `1A-Dev` lift holds |
| **Physics Stage 2B** | Stage 2A `cos_zmol_zgraph` + `fp_llr_blk` only | Full Stage 2B `F_phi` entropy, ModCos, and `R(G)` | Quantifies forward simulator ranking lift |
| **Multi-Spectrum Fusion** | Single-spectrum bag pooling (`S_u=1`) | 4L Set Fusion across `K_q=4` slots (`S_u=1..16`) | Quantifies multi-CE and multi-adduct fusion gains |
| **Cycle Consistency** | `enable_cycle_consistency=false` | `cos(z_spec_hat, z_graph)` enabled | Include in Stage 3 iff `MRR@25` gain $`\ge +0.005`$ on `Val-Class 2` |

### 4.2 Mirror-Plot and Pairwise $`\Delta m/z`$ Attention Diagnostics

After Stage B convergence, inspect `eval_predictions.parquet` on `val_class1a_dev` (`enveda-np-examples`) to audit:
1. Observed target spectra vs Stage 2B simulated spectra (confirming `p_unexp` drop + renormalization fidelity, `delta_H in [-4, +4]` unexplained intensity residuals `R(G)`, and `q=1` adduct-carrier predictions on `[M+Na]+`/`[M+FA-H]-`).
2. Learned pairwise sigmoid gates $`\sigma(W_g^{(h)} \text{LN}(p_{ij}))`$ across diagnostic neutral-loss differences (`18.0106 Da` $`\text{H}_2\text{O}`$, `27.9949 Da` $`\text{CO}`$, `42.0106 Da` $`\text{C}_2\text{H}_2\text{O}`$, `43.9898 Da` $`\text{CO}_2`$) and `+1`/`+2` isotope splittings.

---

## 5. Compute Schedule and Technical Risk Register

### 5.1 200 Compute-Unit Allocation and L4 Fallback Schedule

Primary training targets **Google Colab G4** (RTX PRO 6000 Blackwell, 96 GB VRAM, `torch >= 2.7.0` `sm_120`, ~10.05 CU/hr) paired with **Colab L4** (~2.25 CU/hr) and free Kaggle CPU / 2x T4:

| Phase | Workload Description | Hardware Target | Est. Time | Planned CU | Fallback Schedule (No G4) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **P0** | Curation, 3-tier splits, `H(G)` LMDB, indexes, 2,500 MMPs | Kaggle CPU / T4 | ~8.0 hrs | `0.0 CU` | Split index builds cleanly |
| **P1** | World Model Stage A (`68.82M`, `bf16`, 22 epochs) | Colab G4 (96 GB) | ~6.5 hrs | `65.3 CU` | Colab L4: `B_mol=32`, `grad_accum=4`, pair ckpt (~16h / ~36 CU) |
| **P2** | World Model Stage B (NP fine-tuning + 25% `enveda-180`, 10 ep) | Colab G4 (96 GB) | ~2.5 hrs | `25.1 CU` | Colab L4 fallback (~4.5 hrs) |
| **P3** | Stage 1 Formula Head (`2.52M`) + `Bio-Core+` `z_graph` FAISS | Colab L4 | ~1.7 hrs | `3.8 CU` | Same L4 configuration |
| **P4** | Controlled 4-axis ablations (20% stratified subset) | Colab L4 | ~8.5 hrs | `19.1 CU` | Run prioritized Stage 2B + Cycle gates |
| **P5-P6** | Route C2 SAFE Pretrain (`16.38M`) + Spectrum Alignment | Colab G4 (96 GB) | ~2.6 hrs | `26.1 CU` | AR SAFE fallback (`architecture=ar`) on L4 if yield `< 25%` |
| **P7** | Stage 3 5-fold CV, T4 `fp16` parity check, Lockbox eval | Kaggle 2x T4 + opt. L4 | ~5.5 hrs | `3.4 CU` | Pure Kaggle 2x T4 (`0.0 CU`) |
| **Reserve** | Preemption recovery / 2nd-seed ensemble / minor tuning | G4 / L4 | ~4.6 hrs G4 eq. | `57.2 CU` | Released only after dev error analysis |

### 5.2 Technical Risk Register and Implemented Mitigations

| Risk ID | Failure Mode | Subsystem | Severity | Concrete Implemented Mitigation & Trigger Condition |
| :--- | :--- | :--- | :---: | :--- |
| **R-01** | Basis coverage gap on heavy/rearranging NPs (600-1,159 Da glycosides, saponins) | `subformula_basis.py` | High | Tier 2C hierarchical aglycone 2-cuts + 3-bridge XOR cuts; `(heavy_formula, H_anchor)` slot split; `p_unexp` sink; `k_max = 768` at inference (raise to `1024` if P0 `< 88%`) |
| **R-02** | Systematic timsTOF mass calibration drift (`+-8` to `18 ppm`) | `formula.py` / `stage2a_prefilter.py` | High | Huber consensus mass across $`S_u`$ spectra; adaptive tolerance $`\max(15\text{ ppm}, 1.5\sigma_{\text{ppm}})`$; `Bio-Core+` `+-25 ppm` bypass; `U[-12, +12]` ppm training bag shift |
| **R-03** | Kaggle T4 `fp16` overflow, `sm_75` attention issues, or NaNs | `models/` / `infer_kaggle.py` | High | QK-Norm; `torch.finfo(dtype).min` masks; strict `fp32` Fourier/LayerNorm/softmax/entropy/cosine; automatic `fp32` fallback on batch instability |
| **R-04** | Forward loss gradient spike or exact-mass cell contradictions | `forward_simulator.py` | High | Stop-grad $`w_{\text{obs}}`$; zero-preserving shifted transform $`\epsilon = 10^{-5}`$ in `fp32`; total-ion-formula scatter-sum; decoupled `p_miss` vs `p_unexp` |
| **R-05** | SAFE diffusion low exact-H yield or structural hallucination | `safe_diffusion.py` | High | Sequential priority budget-commit masking (100% heavy-atom exactness, 0 deadlocks); purged training; `SA <= 7.5` & anti-Bredt checks; Pre-P6 `< 25%` gate triggers AR fallback |
| **R-06** | Kaggle 29 GB CPU RAM OOM or 9-hour runtime cap breach | `infer_kaggle.py` | High | Phase I frees Engine A/B indexes (`gc.collect`) before spawning isolated Dual-T4 subprocesses (`OMP_NUM_THREADS=2`), MMAP LMDB/FAISS, and `5h` (`18000s`) wall-clock watchdog |
| **R-07** | Silent Validation / Stage 3 OOF leakage | `splits.py` / `reranker.py` | High | RDKit `2026.03.3` canonicalization prior to splitting; Tanimoto `< 0.70` clusters; purged `Bio-Core+`/MMPs/C2; automated `SplitLeakageError` gates across pipeline boundaries |
| **R-08** | Stage 1 combinatorial explosion at 800-1,159 Da | `formula.py` / `formula_head.py` | Medium | World Model element-presence halogen gating + diagnostic ion detector; `C_max = 256` fast pre-prune; decoupled standalone `bio_pubchem_formulas` union |
| **R-09** | Colab G4 unavailability or session preemption | `colab_launcher.ipynb` | Medium | Atomic 30-min + per-epoch Drive checkpoints (`--resume auto`) saving model, EMA, optimizer, scheduler, and RNG state; Section 5.1 L4 fallback + `57.2 CU` reserve |
| **R-10** | Minority adduct performance drop (`[M+K]+`, `[M+Cl]-`, `[M+FA-H]-`) | `adducts.py` / `train_world_model.py` | Medium | Explicit $`q \in \{0, 1\}`$ carrier-ion channels; cross-adduct neutral-mass Engine A search; Stage B inverse-square-root adduct weighting; per-adduct `evaluate-3tier` monitoring |
