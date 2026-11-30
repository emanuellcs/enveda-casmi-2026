# specworld: Bidirectional World Model for Enveda CASMI 2026

`specworld` is an original, physics-grounded Python 3.12 scientific machine learning package for 2D small-molecule structure elucidation from high-resolution LC-MS/MS spectra, engineered from first principles for the **Enveda CASMI 2026** challenge.

For full mathematical equations, verified Chrysin (`[M-H]-`) `H(G)` peak assignments, and Mermaid diagrams, see [docs/architecture.md](docs/architecture.md). For measured local CPU benchmarks, automated audit coverage, and the 3-tier / Lockbox evaluation protocol, see [docs/evaluation_report.md](docs/evaluation_report.md).

## System Overview

```mermaid
flowchart LR
    SPEC["MS/MS Bag (S_u = 1..16)"] --> PREP["Preprocessing & Stage 1 Consensus Formula Engine"]
    PREP --> INV["Inverse World Model: z_mol, 4096b FP Logits, Aux/Halogen Priors"]
    PREP --> ENG["Engines A / B / C (Library + Bio-Core+ / PubChem + Analog/SAFE)"]
    INV --> ENG
    ENG --> FWD["Stage 2B: Graph Backbone g_psi + H(G) Subformula Forward Simulator"]
    FWD --> RANK["Stage 3: Cluster-OOF Meta-Reranker & MRR@25 Slot Allocator"]
    RANK --> OUT["Validated submission.csv (1..25 Unique InChIKey14s)"]
```

### Measured Component Budgets

| Component | Configuration | Exact Parameters |
| :--- | :--- | :---: |
| `UnifiedWorldModel` (Inverse + Graph + Forward `H(G)`) | [world_model_stage_a.yaml](configs/models/world_model_stage_a.yaml) | `68,820,934` |
| `FormulaCrossAttentionHead` (Stage 1 Formula Ranking) | [formula_head.yaml](configs/models/formula_head.yaml) | `2,518,784` |
| `SafeDiffusionDecoder` / `SafeAutoregressiveDecoder` (Route C2) | [safe_diffusion_pretrain.yaml](configs/models/safe_diffusion_pretrain.yaml) | `16,378,304` |
| `Stage3MetaReranker` (`LGBM Cls + LambdaRank + CatBoost + ListNet-NONE`) | [meta_reranker.yaml](configs/ranking/meta_reranker.yaml) | `28` features, `5` mixes |

## Repository Structure

```text
enveda-casmi-2026/
|-- pyproject.toml                       # PEP 621 config, extras [retrieval,ranking,train,infer], ruff/mypy pins
|-- uv.lock                              # Cross-platform cp312 Linux locked dependency manifest
|-- LICENSE                              # Apache-2.0
|-- README.md
|-- docker/
|   |-- Dockerfile.dev                   # python:3.12.13-slim-bookworm CPU env + rdkit==2026.03.3
|   |-- requirements-kaggle.txt          # Exact cp312 manylinux_x86_64 wheel pins
|   \-- build_wheelhouse.sh              # Builds offline wheels + verifies --network=none install
|-- configs/
|   |-- base.yaml                        # Seed, rdkit==2026.03.3 check, path placeholders
|   |-- data/{curation,splits_3tier}.yaml
|   |-- models/{world_model_stage_a,world_model_stage_b,formula_head,safe_diffusion_pretrain,safe_diffusion_align}.yaml
|   |-- retrieval/{index_build,analog_edits}.yaml
|   |-- ranking/meta_reranker.yaml
|   \-- inference/kaggle_dual_t4.yaml
|-- src/specworld/
|   |-- config.py                        # Pydantic v2 YAML loader (extra="forbid") + seeding + RDKit pin
|   |-- chemistry/                       # Pure Python + RDKit + NumPy/Numba (zero PyTorch boundary)
|   |   |-- {canonicalize,adducts,formula,fingerprints,graph_features,subformula_basis,spectral_metrics}.py
|   |   \-- {analog_transforms,safe_codec,submission}.py
|   |-- data/                            # schema, preprocess, splits, bags, hard_negatives, datasets
|   |-- models/                          # layers, peak_encoder, set_fusion, graph_backbone, forward_simulator,
|   |                                    # world_model, formula_head, safe_diffusion
|   |-- retrieval/                       # spectral_library, structure_index, stage2a_prefilter, analog_generator
|   |-- ranking/                         # features, reranker, slot_allocator
|   \-- pipelines/                       # cli, prepare_data, build_indexes, train_world_model,
|                                        # train_formula_head, train_diffusion, train_reranker,
|                                        # evaluate_3tier, infer_kaggle
|-- notebooks/
|   |-- colab_launcher.ipynb             # Stateless Colab G4 (sm_120) / L4 fallback CLI training runner
|   \-- kaggle_submission.ipynb          # Offline dual-T4 Kaggle submission CLI runner
|-- tests/                               # 12 CPU verification modules (81 tests passing inside Docker)
\-- docs/
    |-- architecture.md
    |-- evaluation_report.md
    \-- assets/msmsspectrum.png
```

## Local CPU Docker Development and Verification

All unit and end-to-end tests execute locally inside a `Python 3.12.13` (`linux/amd64`) container pinned to `rdkit==2026.03.3`:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.dev -t specworld:dev .

docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev \
  pytest -v --strict-markers

docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev \
  ruff check src tests

docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev \
  mypy src

docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev \
  specworld check-env --config configs/base.yaml
```

Verified container test suite status: `81 passed` (`0` failures, `0` skips across all 12 test modules), `ruff check src tests` clean, and `mypy src` clean (`48` source files).

## Offline Kaggle Wheelhouse Export

Build `cp312 manylinux_x86_64` wheels outside the repository tree and test zero-network installation:

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD:/workspace" \
  -v "/tmp/specworld-wheels:/tmp/wheelhouse" \
  specworld:dev bash docker/build_wheelhouse.sh /tmp/wheelhouse

docker run --rm --platform linux/amd64 --network=none \
  -v "/tmp/specworld-wheels:/wheels:ro" \
  python:3.12.13-slim-bookworm bash -c \
  "pip install --no-index --find-links=/wheels rdkit==2026.03.3 specworld && python -c 'import rdkit, specworld; assert rdkit.__version__ == \"2026.03.3\"'"
```

## CLI Workflow Reference

`specworld` exposes 12 declarative CLI subcommands (`specworld --help`):

1. **Data Curation & Leak-Free 3-Tier Splits**: `specworld prepare-data --config configs/data/splits_3tier.yaml --raw-parquet ... --out ...`
2. **World Model Training (Stage A -> Stage B)**: `specworld train-world-model --config configs/models/world_model_stage_a.yaml ... --resume auto`
3. **Stage 1 Formula Cross-Attention Head**: `specworld train-formula-head --config configs/models/formula_head.yaml ...`
4. **Offline Engine A & Engine B Index Build**: `specworld build-indexes --config configs/retrieval/index_build.yaml ...`
5. **Route C2 SAFE Decoder (Pretrain -> Align)**: `specworld train-diffusion --config configs/models/safe_diffusion_pretrain.yaml ...`
6. **Stage 3 CV Meta-Reranker & 5-Mix Minimax Tuning**: `specworld train-reranker --config configs/ranking/meta_reranker.yaml ...`
7. **3-Tier & Lockbox Evaluation (`SplitLeakageError`-Guarded)**: `specworld evaluate-3tier ...` (pass `--allow-lockbox` only for final untouched evaluation)
8. **Phase-Separated Offline Dual-T4 Inference**:
   - Unified orchestrator: `specworld infer-kaggle --config configs/inference/kaggle_dual_t4.yaml --test-parquet ... --out submission.csv`
   - Standalone phase entrypoints: `infer-phase1`, `infer-shard`, `infer-merge`, plus `check-env`

Use [notebooks/colab_launcher.ipynb](notebooks/colab_launcher.ipynb) for Drive-backed resumable training on Colab G4 (`torch>=2.7.0` with `sm_120` support, or L4 fallback) and [notebooks/kaggle_submission.ipynb](notebooks/kaggle_submission.ipynb) for offline dual-T4 Kaggle submission generation (`OMP_NUM_THREADS=2`, `/kaggle/input/datasets/metric/rdkit-2026-3-3-wheel` RDKit pin fallback).

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
