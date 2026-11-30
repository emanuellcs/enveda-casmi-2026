# Workflows, Declarative Configuration, and Offline Deployment

This document details the YAML configuration hierarchy, all 12 `specworld` CLI commands, open-licensed database indexing workflows, and cross-environment deployment instructions across local CPU Docker, Google Colab (Blackwell G4 / L4 fallback), and Kaggle's offline dual-T4 runtime.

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
