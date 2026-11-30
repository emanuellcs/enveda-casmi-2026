# SpecWorld Evaluation Report and Verification Protocol

This report separates **measured local CPU benchmarks and automated invariant checks** (executed inside `docker/Dockerfile.dev`) from **full-corpus training, P4 scientific ablations, and untouched Lockbox evaluations** queued for Google Colab G4 / L4 and Kaggle 2x T4 execution. No full-corpus or Lockbox scores are fabricated prior to training completion.

---

## 1. Verified Local CPU Benchmarks and Automated Audits (Measured)

All local CPU measurements below were executed inside `specworld:dev` (`Python 3.12.13`, `rdkit==2026.03.3`, single-thread `OMP_NUM_THREADS=1`).

### 1.1 Exact Parameter Inventory

| Model / Module | YAML Configuration | Measured Parameters | Architecture Summary |
| :--- | :--- | :---: | :--- |
| `UnifiedWorldModel` (Total) | `configs/models/world_model_stage_a.yaml` | `68,820,934` | Bidirectional shared `d=512` latent + physics simulator |
| - `condition_encoder` | `world_model_stage_a.yaml` | `490,080` | Adduct, polarity, DeepSets CE (`<=8`), inst, base peak |
| - `peak_encoder` | `world_model_stage_a.yaml` | `24,511,584` | `fp32` Fourier + 6L pairwise $\Delta m/z$ transformer (`d_p=64`) |
| - `set_fusion` | `world_model_stage_a.yaml` | `14,983,368` | `K_q=4` slot compressor + 4L set fusion + `z_mol`/`FP`/`Aux`/`xSpec` |
| - `graph_backbone` | `world_model_stage_a.yaml` | `21,958,024` | 8L cleavage-aware 2D Graph Transformer (`d=512`) |
| - `forward_simulator` | `world_model_stage_a.yaml` | `6,877,877` | 2L AdaLN-Zero forward head + `(13 x 2)` grid + `p_unexp` |
| - `log_logit_scale` (`other`) | `world_model_stage_a.yaml` | `1` | Learnable inverse InfoNCE temperature |
| `FormulaCrossAttentionHead` | `configs/models/formula_head.yaml` | `2,518,784` | Stage 1 listwise candidate formula ranker over `z_mol` |
| `SafeDiffusionDecoder` | `configs/models/safe_diffusion_pretrain.yaml` | `16,378,304` | Route C2 6L DiT (`128`-token SAFE vocab, sequential budget-commit) |
| `SafeAutoregressiveDecoder` | `configs/models/safe_diffusion_pretrain.yaml` | `16,378,304` | Parity AR fallback over identical `128`-token SAFE vocab |

### 1.2 Subformula Basis `H(G)` Physics and Single-Core CPU Latency

Measured via `build_subformula_basis` and `compute_ion_grid_and_mask` ([subformula_basis.py](../src/specworld/chemistry/subformula_basis.py)):
- **20 Natural Products (`SAMPLE_NP_SMILES`, `k_max=512`)**: single-core CPU median = **`1.351 ms/mol`**, p95 = **`16.390 ms/mol`**.
- **83-Heavy-Atom Glycosylated Saponin (`SAPONIN_84_SMILES`, `k_max=768`)**: `768` deterministic slots built in **`12.203 ms`** on single CPU core (exercising upper `uint64[2]` bitmask atoms `>= 64`).
- **Chrysin `[M-H]-` Reference Verification (Figure 1)**: `195` slots / `1,710` valid cells; all 6 labeled fragments (`77.0402`, `101.0400`, `119.0495`, `143.0493`, `165.0696`, `253.0499`) matched within **`-0.526` to `+1.374 mDa`** (`|ppm| <= 8.32`).

### 1.3 Automated Verification Matrix (`tests/`)

All 12 CPU test modules run offline via `pytest -v --strict-markers` inside `specworld:dev`:

| Test Module | Key Verified Properties |
| :--- | :--- |
| [test_dependency_boundary.py](../tests/test_dependency_boundary.py) | AST check confirming zero `torch`, `lightning`, or `cuda` imports in `src/specworld/chemistry/` |
| [test_canonicalize_and_metric.py](../tests/test_canonicalize_and_metric.py) | Exact `rdkit==2026.03.3` `metric_ik14` parity, stereo-strip before tautomer canon, zwitterion heavy-atom gate |
| [test_adducts_and_formula.py](../tests/test_adducts_and_formula.py) | All 10 test adducts + `[M+CH2O2-H]-` -> `[M+FA-H]-` to `1e-7 Da`, Huber outlier rejection, halogen-gated DB union |
| [test_subformula_basis.py](../tests/test_subformula_basis.py) | Hypothesis bitset conservation, saturated lipid `[M+Na]+`/`[M+K]+`/`[M+NH4]+` RDBE neutrality, Chrysin `< 3 mDa`, SMILES order invariance |
| [test_spectral_metrics.py](../tests/test_spectral_metrics.py) | Shifted `(p+eps)^w - eps^w` entropy gradient safety, ModCos exactness, `delta_H in [-4, +4]` residual `R(G)` excluding isotopes |
| [test_analog_and_safe.py](../tests/test_analog_and_safe.py) | `51` enzymatic SMARTS stoichiometry & sanitization, `128`-token SAFE round-trip, `100%` exact heavy-atom / `0`-deadlock budget sampler |
| [test_data_pipeline.py](../tests/test_data_pipeline.py) | Precursor-first extraction, frag-rel noise gate, `+1`/`+2` isotope flags, `S_u=1..16` collation, `max_tanimoto < 0.70` split guard |
| [test_models_shapes_grads.py](../tests/test_models_shapes_grads.py) | `68.82M` / `2.52M` / `16.38M` param budgets, `NaN`/`1e9` pad-poisoning invariance, finite non-zero gradients, fluorinated formula recall check |
| [test_retrieval_engines.py](../tests/test_retrieval_engines.py) | Torch-free retrieval boundary, compacted LMDB + MMAP FAISS, `blake2b` 256-shard stability, Engine A cross-adduct & Bio-Core+ bypass |
| [test_reranker_and_allocator.py](../tests/test_reranker_and_allocator.py) | 28-feature sentinels (`-1.0`, `-9.0`), Stage 2B `p_unexp` drop & renormalization, `SplitLeakageError` lockbox/fold guards, 5-mix minimax |
| [test_submission_e2e.py](../tests/test_submission_e2e.py) | Full Phase I -> 2 isolated `infer-shard` subprocesses -> Phase III `.parquet`/`.csv` merge + watchdog timeout graceful fallback |
| [test_config_and_env.py](../tests/test_config_and_env.py) | YAML config override precedence, `extra="forbid"` strictness, Python `3.12` + `rdkit==2026.03.3` assertions |

---

## 2. Leak-Free 3-Tier and Lockbox Isolation Matrix

Implemented in [splits.py](../src/specworld/data/splits.py), [prepare_data.py](../src/specworld/pipelines/prepare_data.py), [train_diffusion.py](../src/specworld/pipelines/train_diffusion.py), [reranker.py](../src/specworld/ranking/reranker.py), and [evaluate_3tier.py](../src/specworld/pipelines/evaluate_3tier.py):

| Split Name | Source & Composition | World Model Train | Engine A Ref | Engine B Index | Engine C1/C2 | Stage 3 CV | Lockbox Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `train` | ~268k unique `ik14` across libraries | Included | Included | Included | Included | **Excluded** | N/A |
| `val_class1a_dev` | ~160 `enveda-np-examples` timsTOF NPs | **Excluded (all libs)** | Other-lib specs | Included | Excluded | Included (cluster-grouped) | Allowed |
| `val_class1b` | Held-out multi-lib NPs (cross-lib bag) | **Excluded** | Other-lib specs | Included | Excluded | Included (cluster-grouped) | Allowed |
| `val_class2_3` (Class 2 view) | Cluster-disjoint NPs (`max Tanimoto < 0.70`) | **Excluded** | **Excluded** | Included | **Purged (< 0.70)** | Included (same fold) | Allowed |
| `val_class2_3` (Class 3 view) | Same bags with `ik14` purged from Bio-Core+ | **Excluded** | **Excluded** | **Deleted at eval** | **Purged (< 0.70)** | Same fold as C2 | Allowed |
| `lockbox_timstof` | Untouched ~90 `enveda-np-examples` NPs | **Excluded (all libs)** | Other-lib specs | Included | Excluded | **Blocked (`SplitLeakageError`)** | `--allow-lockbox` |
| `lockbox_np` | Untouched cluster-disjoint NPs | **Excluded** | **Excluded** | C2 in / C3 out | **Purged (< 0.70)** | **Blocked (`SplitLeakageError`)** | `--allow-lockbox` |

Automated anti-leakage checks fail fast via `SplitLeakageError` if any lockbox/quarantined molecule enters Stage 3 fitting, if any cross-fold `metric_ik14` or `cluster_id` intersection occurs, or if `evaluate-3tier` targets `lockbox_timstof` / `lockbox_np` without `--allow-lockbox`.

---

## 3. Full-Corpus Validation, Lockbox, and 5-Mix Template (Pending P1-P7)

Execution proceeds through `specworld prepare-data -> train-world-model -> train-formula-head -> build-indexes -> train-diffusion -> train-reranker -> evaluate-3tier`.

### 3.1 Quantitative Stage Stop / Promotion Gates

| Stage Gate | Target Metric & Split | Pass Threshold | Automated Action on Miss |
| :--- | :--- | :---: | :--- |
| **P0 Basis Gate** | `Val-Class 1A-Dev` median non-noise `H(G)` coverage | `>= 88%` | Expand Tier 2C / 3-step NL slots; raise infer `k_max` to `1024` |
| **P3 Formula Gate** | `Val-Class 2` Top-5 formula recall (Overall / Fluorinated) | `>= 93%` / `>= 88%` | Widen halogen gating / increase formula-head epochs |
| **P3 Bypass Gate** | `Bio-Core+` `+-25 ppm` mass-window recall | `>= 98%` | Audit mass drift (`sigma_ppm`) and ADDUCT tables |
| **Pre-P6 SAFE Gate** | `Val-Class 3` RDKit validity & exact full-formula yield | `>= 92%` / `>= 25%` | Switch Route C2 to `SafeAutoregressiveDecoder` (`train.architecture=ar`) |
| **P7 T4 `fp16` Parity Gate** | CUDA T4 `fp16` vs `fp32` forward output cosine drift & NaNs | `< 1.0e-3` / `0 NaNs` | Keep per-batch automatic `fp32` fallback active in `infer_kaggle.py` |
| **P7 E2E Resource Gate** | 400-mol dual-T4 dry run wall time & Peak RSS | `<= 4.5 hrs` / `< 15 GB` | Tune `stage2b_verify_top_m` / enable `5h` watchdog cap |

### 3.2 3-Tier and Untouched Lockbox Scoreboard

| Split / Subgroup | Route Regime | Count | MRR@25 | Recall@1 | Recall@5 | Recall@25 | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `val_class1a_dev` (`enveda-np-examples`) | Cross-instrument Class 1 | TBD | TBD | TBD | TBD | TBD | Pending P7 |
| `val_class1b` | Multi-library Class 1 | TBD | TBD | TBD | TBD | TBD | Pending P7 |
| `val_class2_3` (Class 2 DB view) | Open `Bio-Core+` Class 2 | TBD | TBD | TBD | TBD | TBD | Pending P7 |
| `val_class2_3` (Class 3 purged view) | Purged Engine C1 + C2 Class 3 | TBD | TBD | TBD | TBD | TBD | Pending P7 |
| `val_class2_3` Fluorinated Subset | Halogen gating check (`F >= 1`) | TBD | TBD | TBD | TBD | TBD | Pending P3/P7 |
| `lockbox_timstof` (Untouched) | Final Class 1 NP evaluation | TBD | TBD | TBD | TBD | TBD | Locked until P7 |
| `lockbox_np` (Untouched, Class 2/3) | Final Class 2/3 NP evaluation | TBD | TBD | TBD | TBD | TBD | Locked until P7 |

### 3.3 5-Mix Novelty Sensitivity (`PRIOR_MIXES_5`)

Evaluated automatically by [evaluate_3tier.py](../src/specworld/pipelines/evaluate_3tier.py) and optimized by `optimize_tail_hedging_minimax`:

| Mix Name | Class Weights `(Class 1, Class 2, Class 3)` | Weighted Val MRR@25 | Weighted Lockbox MRR@25 |
| :--- | :---: | :---: | :---: |
| `spectrum_heavy` | `(0.60, 0.25, 0.15)` | TBD | TBD |
| `balanced` | `(0.35, 0.40, 0.25)` | TBD | TBD |
| `novelty_heavy` | `(0.15, 0.40, 0.45)` | TBD | TBD |
| `database_heavy` | `(0.20, 0.60, 0.20)` | TBD | TBD |
| `class3_extreme` | `(0.10, 0.30, 0.60)` | TBD | TBD |
| **Worst-Case Minimax Objective** | `min_m MRR@25(mix m)` | TBD | TBD |

### 3.4 Per-Adduct Breakdown (`TEST_CANONICAL_ADDUCTS`)

Tracked by `evaluate-3tier` to verify Risk R-10 (`|gap vs [M+H]+| <= 0.15 MRR` target):
`[M+H]+`, `[M+NH4]+`, `[M+H-H2O]+`, `[M+H-2H2O]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+FA-H]-` (alias for `[M+CH2O2-H]-`), and `[M+Cl]-` -> all pending P7 full evaluation.

---

## 4. Controlled P4 Ablation and Diagnostic Protocols

### 4.1 P4 Stratified 20% Corpus Ablation Matrix

| Ablation Axis | Baseline Variant | Experimental Variant | Primary Evaluation Slice | Acceptance Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Pair Updates** | Static pair bias (`pair_update_layers=()`) | 3-layer low-rank pair updates (`(0, 2, 4)`) | `Val-Class 2` & `Val-Class 1A-Dev` | Retain updates if `MRR@25` improves |
| **Forward Verification** | Stage 2A `cos_zmol_zgraph + LLR` only | Full Stage 2B `F_phi` entropy/ModCos/`R(G)` | `Val-Class 2` & `Val-Class 3` | Core Stage 2B lift check |
| **Multi-Spectrum Fusion** | Single-spectrum mean pooling (`S_u=1`) | 4L Set Fusion over `K_q=4` slots (`S_u=1..16`) | Multi-CE / dual-polarity bags | Retain fusion on positive delta |
| **Cycle Consistency** | `enable_cycle_consistency=false` | Cycle cosine `cos(z_spec_hat, z_graph)` | `Val-Class 2` | Include iff `>= +0.005 MRR@25` |

### 4.2 Mirror-Plot and Pairwise $\Delta m/z$ Attention Diagnostics

Once Stage B training completes on Colab G4/L4, run `specworld evaluate-3tier` with `eval_predictions.parquet` inspection on `val_class1a_dev` (`enveda-np-examples`) to audit:
1. Observed vs Stage 2B simulated mirror spectra (verifying `p_unexp` drop, `delta_H in [-4, +4]` residual `R(G)`, and `q=1` adduct-carrier ion fidelity on `[M+Na]+`/`[M+FA-H]-`).
2. Learned pairwise attention gates $\sigma(W_g^{(h)} \text{LN}(p_{ij}))$ across canonical neutral-loss shifts (`18.0106 Da` $\text{H}_2\text{O}$, `27.9949 Da` $\text{CO}$, `42.0106 Da` $\text{C}_2\text{H}_2\text{O}$, `43.9898 Da` $\text{CO}_2$) and `+1`/`+2` isotope shifts.

---

## 5. Compute Budget and Resumable Execution Schedule

Designed around **200 Colab Compute Units** (`G4` Blackwell ~10.05 CU/hr, `L4` ~2.25 CU/hr) plus free Kaggle CPU / 2x T4:

| Phase | Workload | Hardware | Est. Time | Planned CU | Fallback Option |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **P0** | Data curation, 3-tier splits, `H(G)` LMDB, indexes, MMPs | Free Kaggle CPU / T4 | ~8.0 hrs | `0.0 CU` | Split index shards if RAM constrained |
| **P1** | World Model Stage A (68.82M, `bf16`, 22 epochs) | Colab G4 (96 GB) | ~6.5 hrs | `65.3 CU` | Colab L4: `B_mol=32`, `grad_accum=4`, pair ckpt |
| **P2** | World Model Stage B (NP fine-tune + 25% `enveda-180`, 10 epochs) | Colab G4 (96 GB) | ~2.5 hrs | `25.1 CU` | Colab L4 fallback (`~4-5 hrs`) |
| **P3** | Formula Head (2.52M) + `Bio-Core+` `z_graph` FAISS encoding | Colab L4 | ~1.7 hrs | `3.8 CU` | Single L4 session |
| **P4** | Controlled 4-axis ablations (20% stratified subset) | Colab L4 | ~8.5 hrs | `19.1 CU` | Prioritize Cycle + Stage 2B gates |
| **P5-P6** | Route C2 SAFE Pretrain (16.38M) + Spectrum Alignment | Colab G4 (96 GB) | ~2.6 hrs | `26.1 CU` | AR decoder fallback on L4/G4 if yield `< 25%` |
| **P7** | Stage 3 5-fold CV, T4 `fp16` parity check, Lockbox eval | Kaggle 2x T4 + opt. L4 | ~5.5 hrs | `3.4 CU` | Pure Kaggle 2x T4 (`0.0 CU`) |
| **Reserve** | Preemption recovery / 2nd-seed ensemble / minor tuning | G4 / L4 | ~4.6 hrs G4 eq. | `57.2 CU` | Held until dev metrics reviewed |

All training jobs support atomic Drive checkpointing every 30 minutes and every epoch via `--resume auto` (`notebooks/colab_launcher.ipynb`).
