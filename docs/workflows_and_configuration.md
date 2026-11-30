# Workflows, Declarative Configuration, and Offline Deployment

This document details the YAML configuration hierarchy, all 12 `specworld` CLI commands, open-licensed database indexing workflows, stage hyperparameter tables, native artifact serialization contracts, and cross-environment deployment instructions across local CPU Docker, Google Colab (Blackwell G4 / L4 fallback), and Kaggle's offline dual-T4 runtime.

---

## 0. End-to-End Training and Evaluation Lifecycle (P0 to P7)

```mermaid
flowchart TD
    P0["P0: Curation, 3-Tier Splits, H(G) LMDB, MMP Mining, and Indexes"] --> P1["P1: World Model Stage A (68.82M, bf16, 22 Epochs)"]
    P1 --> P2["P2: World Model Stage B (NP Tuning, 25% Enveda-180, Bio-Core Queue)"]
    P2 --> P3["P3: Stage 1 Formula Head (2.52M) and Bio-Core+ z_graph FAISS"]
    P2 --> P4["P4: Controlled 4-Axis Ablations on 20% Stratified Subset"]
    P3 --> P5["P5-P6: SAFE Diffusion Pretrain (16.38M) and Spectrum Alignment"]
    P5 -->|Yield >= 25% and Valid >= 92%| P7["P7: 5-Fold Stage 3 OOF CV, Platt Calibration, and Lockbox Eval"]
    P5 -->|Below Pre-P6 Gate| AR["Fallback: Switch Route C2 to SafeAutoregressiveDecoder"]
    AR --> P7
    P4 --> P7
    P7 --> KAG["Offline Kaggle Dual-T4 Inference: Phase I -> Shards -> submission.csv"]
```

---

## 1. Declarative YAML Configuration Hierarchy

All task configurations load through [config.py](../src/specworld/config.py) (`load_config`) and are strictly validated by Pydantic v2 schemas configured with `ConfigDict(extra="forbid")` to catch typos immediately. Configuration overrides apply cleanly in fixed precedence order:

```text
configs/base.yaml  --->  task-specific YAML (e.g., world_model_stage_a.yaml)  --->  CLI --override key.path=value
```

Environment tokens `${SPECWORLD_DATA_DIR}` and `${SPECWORLD_OUT_DIR}` expand automatically with deterministic fallback defaults (`./data` and `./artifacts`). Before starting any training, indexing, ranking, or inference run, `cli.py` calls `seed_everything` and `assert_rdkit_version("2026.03.3")`.

### 1.1 Complete Repository Configuration Inventory (`configs/`)

| Config Path | Top-Level Keys | Governing Schema (`src/specworld/`) | Primary Role |
| :--- | :--- | :--- | :--- |
| [base.yaml](../configs/base.yaml) | `repro`, `runtime`, `paths` | `BaseConfig` (`config.py`) | Global seed (`42`), RDKit `2026.03.3` pin, `OMP_NUM_THREADS=2` |
| [curation.yaml](../configs/data/curation.yaml) | `curation` | `CurationTaskConfig` (`data/schema.py`) | `10 ppm` merge, frag-rel `0.002` floor, `50 Da` window top-6, `N=128` |
| [splits_3tier.yaml](../configs/data/splits_3tier.yaml) | `splits` | `SplitsTaskConfig` (`data/schema.py`) | Tanimoto `< 0.70` clustering, 3-tier + Lockbox sizing, `>= 0.88` NP gate |
| [world_model_stage_a.yaml](../configs/models/world_model_stage_a.yaml) | `model`, `train` | `WorldModelTaskConfig` (`models/layers.py`) | `68.82M` Stage A pretrain (`bf16`, 22 epochs, `lr=3e-4`) |
| [world_model_stage_b.yaml](../configs/models/world_model_stage_b.yaml) | `model`, `train` | `WorldModelTaskConfig` (`models/layers.py`) | NP domain tuning + 25% `enveda-180` replay + Bio-Core queue (`10` epochs) |
| [formula_head.yaml](../configs/models/formula_head.yaml) | `model`, `train` | `FormulaHeadTaskConfig` (`models/formula_head.py`) | `2.52M` Stage 1 head (`15` epochs, P3 `0.93` / fluorinated `0.88` gates) |
| [safe_diffusion_pretrain.yaml](../configs/models/safe_diffusion_pretrain.yaml) | `model`, `train` | `SafeDiffusionTaskConfig` (`models/safe_diffusion.py`) | `16.38M` SAFE DiT structure pretrain (`35` epochs, purged structures) |
| [safe_diffusion_align.yaml](../configs/models/safe_diffusion_align.yaml) | `model`, `train` | `SafeDiffusionTaskConfig` (`models/safe_diffusion.py`) | Spectrum-conditioned alignment (`12` epochs, `pre_p6_yield_gate=0.25`) |
| [index_build.yaml](../configs/retrieval/index_build.yaml) | `spectral_lib`, `bio_core`, `pubchem_tail`, `stage2a` | `IndexBuildTaskConfig` (`pipelines/build_indexes.py`) | Engine A MMAP store, `Bio-Core+` compacted LMDB/FAISS, optional shards |
| [analog_edits.yaml](../configs/retrieval/analog_edits.yaml) | `analog_edits` | `AnalogEditsTaskConfig` (`retrieval/analog_generator.py`) | `51` enzymatic SMARTS, `2,500` MMPs, regioisomers, C1/C2 merge caps |
| [meta_reranker.yaml](../configs/ranking/meta_reranker.yaml) | `reranker`, `allocator` | `MetaRerankerTaskConfig` (`ranking/reranker.py`) | 5-fold CV GBDT + ListNet-NONE + Platt calibration + minimax allocator |
| [kaggle_dual_t4.yaml](../configs/inference/kaggle_dual_t4.yaml) | `inference` | `KaggleInferenceTaskConfig` (`pipelines/infer_kaggle.py`) | 2 GPU workers, `OMP_NUM_THREADS=2`, `18000s` (5h) watchdog, `fp16` GPU |

### 1.2 Stage Hyperparameter Reference Tables

#### Unified World Model Stage A vs Stage B (`world_model_stage_a.yaml` / `world_model_stage_b.yaml`)

| Hyperparameter Group | Stage A Default | Stage B Default | Operational Purpose |
| :--- | :---: | :---: | :--- |
| Optimization (`epochs`, `lr`, `min_lr`) | `22`, `3.0e-4`, `1.0e-5` | `10`, `8.0e-5`, `5.0e-6` | Cosine schedule with `warmup_ratio=0.05`, `weight_decay=0.05`, `grad_clip_norm=1.5` |
| Batch & Bucketing (`B_mol`, `accum`, `bucket`) | `128`, `1`, `4..8` | `128`, `1`, `4..8` | Hard-negative $`\pm 15\text{ ppm}`$ isomer buckets with `ema_decay=0.996` |
| Early Stop & Replay (`patience`, `enveda_180`) | `3`, `null` | `2`, `0.25` | NP domain replay and `inverse_sqrt_adduct_weight` in Stage B |
| Contrastive Queue (`use_biocore_queue`) | `false` | `true` (`cap=65536`, `64/mol`) | Stop-gradient negative chemical bank from `Bio-Core+` |
| Bag & Modality Dropout | `0.25 / 0.25 / 0.15` | `0.25 / 0.25 / 0.15` | Single-spectrum, instrument, and base-peak dropout plus $`\pm 12\text{ ppm}`$ jitter |
| Precision & Tensor Bounds | `bf16`, `V=96, E=160, K=512` | `bf16`, `V=96, E=160, K=512` | Compiled graph + subformula training (`S_max=16`) |

#### Stage 1 Formula Head, Route C1/C2 Synthesis, Stage 3 Reranker, and Dual-T4 Inference

| Subsystem & Config | Verified Key Parameters |
| :--- | :--- |
| **Stage 1 Formula Head** (`formula_head.yaml`) | `d_head=256`, `n_heads=8`, `n_layers=2`, `d_ff=640`, `num_ctx_tokens=4`, `c_max=256`, `halogen_prob_threshold=0.05`; `epochs=15`, `batch_size=64`, `lr=5.0e-4`, `val_recall5_gate=0.93`, `val_fluorinated_recall5_gate=0.88` |
| **Route C1 Analog Edits** (`analog_edits.yaml`) | `use_enzymatic_smarts=true`, `max_mmp_rules=2500`, `min_mmp_support=2`, `max_rgroup_heavy=12`, `max_seed_analogs=30`, `beam_width=24`, `max_step1_per_seed=16`, `max_c1_candidates=60`, `max_c2_candidates=40`, `max_sa_score=7.5`, `max_ppm_error=15.0`, `reject_anti_bredt=true` |
| **Route C2 SAFE Diffusion** (`safe_diffusion_pretrain.yaml`) | `architecture=diffusion`, `vocab_size=128`, `max_seq_len=160`, `d_model=384`, `n_heads=6`, `n_layers=6`, `d_ff=1536`, `adaln_rank=192`; pretrain `35` epochs, `batch_size=512`, `lr=3.0e-4`, `scaffold_cond_prob=0.5`, `fp_noise_std=0.15`, `fp_dropout_p=0.10`, `sample_steps=32`, `pre_p6_yield_gate=0.25`, `pre_p6_validity_gate=0.92` |
| **Stage 3 Reranker & Allocator** (`meta_reranker.yaml`) | `n_folds=5`, `top_k_stage2a=120`, `top_k_stage2b=40`, `stage2b_ppm_tol=15.0`, `stage2b_delta_h=-4..4`, `lgb_num_leaves=31`, `lgb_n_estimators=400`, `catboost_depth=6`, `catboost_iterations=400`, `mlp_hidden_dims=[128, 64]`, `blend_weights=[0.35, 0.25, 0.25, 0.15]`, `max_slots=25`, `mild_tail_floor_class1_low=0.03`, `mild_tail_floor_other=0.02`, `enable_minimax_hedge=true` |
| **Dual-T4 Inference** (`kaggle_dual_t4.yaml`) | `engine_a_topk=40`, `engine_b_biocore_prefilter=120`, `engine_b_pubchem_prefilter=80`, `engine_b_topk=80`, `stage2b_verify_top_m=60`, `c2_samples_per_formula=32`, `c2_sample_steps=24`, `num_gpu_workers=2`, `omp_num_threads=2`, `watchdog_max_seconds=18000.0`, `use_fp16_gpu=true` |

---

## 2. Unified `specworld` CLI Reference (All 12 Subcommands)

All orchestration entrypoints execute through [cli.py](../src/specworld/pipelines/cli.py) (`specworld <command> ...`):

| Subcommand | Implementation Module | Primary Inputs | Persisted Artifacts |
| :--- | :--- | :--- | :--- |
| `check-env` | `cli.py` | `--config` | JSON report asserting Python `3.12`, RDKit `2026.03.3`, PyTorch / CUDA status |
| `prepare-data` | [prepare_data.py](../src/specworld/pipelines/prepare_data.py) | `--raw-parquet`, `--out` | `curated_spectra.parquet`, `molecules.parquet`, precomputed `H(G)` LMDB, split summary |
| `train-world-model` | [train_world_model.py](../src/specworld/pipelines/train_world_model.py) | `--data-dir`, `--out`, `--resume` | `world_model_best.pt`, `.safetensors`, atomic 30-min/epoch `latest` ckpts |
| `train-formula-head` | [train_formula_head.py](../src/specworld/pipelines/train_formula_head.py) | `--world-model-ckpt`, `--data-dir` | `formula_head_best.pt`, `.safetensors`, P3 recall & fluorinated gate summary |
| `build-indexes` | [build_indexes.py](../src/specworld/pipelines/build_indexes.py) | `--prepared-dir`, optional DB inputs | `spectral_lib/`, `bio_core/` LMDB + FAISS, optional `pubchem_tail/` 256 shards |
| `train-diffusion` | [train_diffusion.py](../src/specworld/pipelines/train_diffusion.py) | `--structures-input` or `--world-model-ckpt` | `safe_diffusion_best.pt` (`model_config` + `train_config`), pre-P6 gate report |
| `train-reranker` | [train_reranker.py](../src/specworld/pipelines/train_reranker.py) | `--data-dir` or `--bags-input` | `reranker/folds/` (`.txt`, `.cbm`, `.pt`), `reranker_meta.json`, `allocator_config.json` |
| `evaluate-3tier` | [evaluate_3tier.py](../src/specworld/pipelines/evaluate_3tier.py) | `--reranker-dir`, optional `--allow-lockbox` | `eval_3tier_report.json` (3-tier, 5-mix, 10-adduct), `eval_predictions.parquet` |
| `infer-phase1` | [infer_kaggle.py](../src/specworld/pipelines/infer_kaggle.py) | `--test-parquet`, `--index-dir`, Stage 0/1 ckpts | `phase1_manifest.json`, `phase1_shard_{i}.pkl`, `bit_priors.npy` |
| `infer-shard` | `infer_kaggle.py` | `--shard-path`, `--out-parquet`, `--watchdog-seconds` | Isolated worker `phase2_shard_{i}.parquet` (`fp16`/watchdog safe) |
| `infer-merge` | `infer_kaggle.py` | `--manifest`, `--shard-parquets`, `--out` | `submission.csv` (or `.parquet`) + `inference_report.json` |
| `infer-kaggle` | `infer_kaggle.py` | `--test-parquet`, `--out`, all ckpts & indexes | Complete Phase I -> dual-worker subprocess Phase II -> Phase III orchestration |

### 2.1 Artifact Persistence Formats and `--override` Examples

All persistent outputs eschew unsafe arbitrary `pickle` deserialization for model parameters, storing weights and calibrated rankers in native or structured binary formats alongside JSON provenance:
- **Neural Checkpoints (`.safetensors`, `.pt`)**: PyTorch parameter tensors alongside explicit Pydantic `model_config` and `train_config` dictionaries (plus EMA state, optimizer state, scheduler state, and RNG states in atomic 30-minute rolling checkpoints).
- **Stage 3 Ensemble Artifacts (`.txt`, `.cbm`, `.pt`, `.json`)**: LightGBM models serialize via Booster text files (`.txt`), CatBoost models via native `.cbm` binary format, `ListNetNoneMLP` via `.pt` state dictionaries, and feature means/stds, `PlattCalibrator` constants, `blend_weights`, and allocator rules in `reranker_meta.json` and `allocator_config.json`.
- **Tabular Scientific Tables (`.parquet`, `.csv`)**: Intermediate molecule/spectrum stores, shard handoffs, evaluation predictions, and final CASMI competition submissions serialized atomically via temporary file write + rename.

Dot-delimited CLI overrides enable rapid fallback switching or single-run hyperparameter sweeps without duplicating YAML templates:

```bash
# L4 GPU fallback for World Model Stage A (matching Section 5 compute plan)
specworld train-world-model --config configs/models/world_model_stage_a.yaml \
  --override train.batch_size_mol=32 train.grad_accum_steps=4 model.grad_checkpoint_pair=true \
  --resume auto --data-dir "$SPECWORLD_DATA_DIR/prepared" --out "$SPECWORLD_OUT_DIR/wm_a"

# Pre-P6 autoregressive fallback if SAFE diffusion exact-H yield falls below 0.25
specworld train-diffusion --config configs/models/safe_diffusion_pretrain.yaml \
  --override train.architecture=ar \
  --structures-input "$SPECWORLD_DATA_DIR/prepared/molecules.parquet" --out "$SPECWORLD_OUT_DIR/safe_ar"
```

---

## 3. Open-Licensed Offline Database Assembly

Milestone 1 constructs **`Bio-Core+`** strictly from open public chemical collections (COCONUT 2.0, LOTUS, ChEBI, NPAtlas, HMDB, ChEMBL, PubChemLite, and annotated PubChem). Non-public licensed resources (such as DrugBank) are excluded by policy.

1. **Standardization Filter**: Keep single-component organic structures after `standardize_external_smiles` in mass range $`[140, 1200]\text{ Da}`$, heavy-atom count $`|V| \le 112`$, and allowed alphabet `ALLOWED_ORGANIC_ELEMENTS = {C, H, N, O, P, S, F, Cl, Br, I, B, Si}`.
2. **Compacted MMAP Storage (`BioCoreIndex`)**: Pack each unique `metric_ik14` into LMDB keyed by `(mass_bin_0p01Da, formula, metric_ik14)` storing canonical SMILES, `log_bio_prior`, `np_likeness`, 512-byte packed 4096-bit fingerprint, and `int8`-quantized $`z_{\text{graph}}`$, then compact via `mdb_copy -c` (`readonly=True, lock=False, readahead=False`) alongside an MMAP FAISS analog index (`IO_FLAG_MMAP | IO_FLAG_READ_ONLY`).
3. **Decoupled Formula Table & Optional PubChem Tail (`PubChemShardStore`)**: `bio_pubchem_formulas.parquet` provides Stage 1 formula union candidates (`< 10 MB`), while [structure_index.py](../src/specworld/retrieval/structure_index.py) defines a stable 256-shard interface keyed deterministically by `hashlib.blake2b(formula, digest_size=1)` (`top1024_bit_indices`) so expanded PubChem coverage attaches without code changes.

---

## 4. Environment Deployment Guides

### 4.1 Local CPU Container (`docker/Dockerfile.dev`)

The development image uses `python:3.12.13-slim-bookworm` (`--platform linux/amd64`), installs CPU PyTorch (`torch>=2.7.0`), editable `specworld[retrieval,ranking,dev]`, and asserts `rdkit.__version__ == '2026.03.3'` at image build time:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.dev -t specworld:dev .
docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev pytest -v --strict-markers
```

### 4.2 Google Colab (Blackwell G4 Primary & L4 Fallback)

Execute [colab_launcher.ipynb](../notebooks/colab_launcher.ipynb) end-to-end without pasting source code into notebook cells:
- Mounts Google Drive for atomic 30-minute rolling and per-epoch checkpoints (`--resume auto`).
- Checks GPU compute capability on Cell 2: on Blackwell G4 (`cc >= 12.0`), verifies `torch >= 2.7.0` and `"sm_120"` kernel support; on L4 (`cc < 12.0`), prints fallback diagnostics and runs with Section 5 schedule overrides (`train.batch_size_mol=32 train.grad_accum_steps=4 model.grad_checkpoint_pair=true`).

### 4.3 Kaggle Offline Wheelhouse & Dual-T4 Execution (`--network=none`)

1. Build verified Linux x86_64 wheels cleanly outside the repo tree via [build_wheelhouse.sh](../docker/build_wheelhouse.sh) and [requirements-kaggle.txt](../docker/requirements-kaggle.txt):

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD:/workspace" \
  -v "/tmp/specworld-wheels:/tmp/wheelhouse" \
  specworld:dev bash docker/build_wheelhouse.sh /tmp/wheelhouse
```

2. Validate zero-network installation parity prior to uploading `/tmp/specworld-wheels` (`SHA256SUMS` included) to Kaggle Datasets:

```bash
docker run --rm --platform linux/amd64 --network=none \
  -v "/tmp/specworld-wheels:/wheels:ro" \
  python:3.12.13-slim-bookworm bash -c \
  "pip install --no-index --find-links=/wheels rdkit==2026.03.3 specworld && python -c 'import rdkit, specworld; assert rdkit.__version__ == \"2026.03.3\"'"
```

3. Run [kaggle_submission.ipynb](../notebooks/kaggle_submission.ipynb) with Internet Disabled (`OMP_NUM_THREADS=2`, `/kaggle/input/datasets/metric/rdkit-2026-3-3-wheel` RDKit fallback check enabled). The notebook runs `specworld infer-kaggle` across `test.parquet` under the 5-hour shard watchdog and verifies `/kaggle/working/submission.csv` with `validate_submission_df`.
