# specworld: Bidirectional World Model for Enveda CASMI 2026

## Abstract

`specworld` is an original, physics-grounded Python 3.12 scientific machine learning framework for 2D small-molecule structure elucidation from high-resolution LC-MS/MS spectra, engineered from first principles for the **Enveda CASMI 2026** challenge. The architecture integrates a **`68,820,934`-parameter Unified Bidirectional World Model** (combining a sub-mDa pairwise $`\Delta m/z`$ peak transformer, multi-spectrum set fusion transformer, cleavage-aware 2D molecular graph backbone, and Numba-accelerated hierarchical subformula-basis forward fragmentation simulator) with three complementary candidate retrieval and generative synthesis routes: cross-adduct spectral library search (**Engine A**), open-licensed `Bio-Core+` database retrieval with extensible PubChem shards (**Engine B**), and formula-delta-directed enzymatic/MMP analog editing coupled with deadlock-free formula-constrained SAFE discrete diffusion (**Engine C**). Unified candidates undergo physical forward spectrum simulation (`Stage 2B`), out-of-fold cluster-disjoint meta-reranking with an explicit `NONE` absence logit (`Stage 3`), and minimax-hedged Top-25 slot allocation maximizing Mean Reciprocal Rank at 25 (`MRR@25`).

## Background: Enveda CASMI 2026

The **Critical Assessment of Small Molecule Identification (CASMI)** benchmark evaluates automated computational methods for elucidating unknown chemical structures directly from tandem mass spectrometry (MS/MS) measurements. Sponsored by Enveda, **Enveda CASMI 2026** specifically targets blind **2D small-molecule structure elucidation** from high-resolution **Bruker timsTOF** LC-MS/MS spectra of natural-product-like metabolites and bioactive compounds, addressing three structural bottlenecks that defeat single-paradigm library matching:

- **Multi-Spectrum Query Bags Across Ionization Conditions**: Each unknown test compound $`u`$ is presented as an unordered bag of $`1 \le S_u \le 16`$ MS/MS spectra acquired across varying single or merged collision energies and `10` distinct positive and negative adduct species (`[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, and `[M+Cl]-`).
- **Three Unobserved Molecular Novelty Regimes**: Evaluation spans known reference molecules appearing in spectral libraries (**Class 1**), known natural products cataloged in public chemical databases yet absent from reference MS/MS libraries (**Class 2**), and uncataloged natural products or biosynthetic analogs absent from both spectral libraries and structure databases (**Class 3**).
- **Deterministic 2D Scoring and Offline Submission Constraints**: Methods submit up to `25` ranked SMILES guesses per unknown molecule, graded by **Mean Reciprocal Rank at 25** (`MRR@25`) against ground truth using exact **`rdkit==2026.03.3`** stereo-stripped canonical tautomer InChIKey14 (`metric_ik14`) equality. Full end-to-end inference must execute deterministically inside Kaggle's `2x T4` runtime with internet access disabled (`internet=False`).

## System Overview

```mermaid
flowchart LR
    SPEC["MS/MS Bag (S_u = 1..16)"] --> PREP["Preprocessing and Stage 1 Consensus Formula Engine"]
    PREP --> INV["Inverse World Model: z_mol, 4096b FP Logits, Aux/Halogen Priors"]
    PREP --> ENG["Engines A / B / C (Library, Bio-Core+, and Analog/SAFE)"]
    INV --> ENG
    ENG --> FWD["Stage 2B: Graph Backbone g_psi and H(G) Subformula Forward Simulator"]
    FWD --> RANK["Stage 3: Cluster-OOF Meta-Reranker and MRR@25 Slot Allocator"]
    RANK --> OUT["Validated submission.csv (1..25 Unique metric_ik14s)"]
```

### Core Methodological Innovations

1. **Exact RDKit `2026.03.3` Metric Alignment & CODATA-2018 Adduct Physics**: Strips stereochemistry prior to canonical tautomer selection (`metric_ik14`), models all 10 test adducts (including explicit `[M+CH2O2-H]-` -> `[M+FA-H]-` aliasing), and separates de-adducted fragments ($`q = 0`$) from intact carrier-retained ions ($`q = 1`$, e.g., $`\text{Na}^+`$, $`\text{K}^+`$, $`\text{NH}_4^+`$, $`\text{HCOO}^-`$, $`\text{Cl}^-`$).
2. **MAGMa-Free Topological Subformula Basis $`\mathcal{H}(G)`$ (`1.351 ms/mol` Single-Core CPU)**: Numba `uint64[2]` bitset decomposition combining Tarjan bridges, verified same-block 2-edge ring cuts, 2-bridge XOR internal chains, 3-cut glycoside cores, and 21 curated neutral losses (`195` slots explaining all 6 labeled Chrysin Figure 1 `[M-H]-` peaks within `1.4 mDa`).
3. **Zero-Preserving `(N_obs + 2)`-Bin Forward Entropy Loss & Stage 2B Renormalization**: Decouples unmatched false-positive predicted intensity (`p_miss`) from the unexplained spectral TIC sink (`p_unexp`), uses `(p + eps)^w - eps^w` in `fp32`, and explicitly drops `p_unexp` with physical renormalization prior to Stage 2B Spectral Entropy and Modified Cosine scoring.
4. **Deadlock-Free Sequential Budget-Commit SAFE Generation**: Enforces hard elemental formula conservation across a fixed `128`-token atom-explicit SAFE vocabulary, achieving 100% heavy-atom exactness and zero deadlocks on de novo synthesis alongside `51` bidirectional enzymatic SMARTS rules and single-cut MMPs.
5. **Anti-Leakage 3-Tier Validation & Phase-Separated Dual-T4 Orchestration**: Enforces automated `SplitLeakageError` gates across cluster-disjoint CV and untouched Lockbox splits, and separates Phase I CPU/MMAP retrieval from isolated Dual-T4 GPU subprocess workers (`OMP_NUM_THREADS=2`, 5h watchdog, atomic `.csv`/`.parquet` export).

## Documentation Index

| Document | Scope and Technical Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Complete mathematical derivations, Chrysin Figure 1 `H(G)` peak table, 4D scalar pair-gate attention, loss equations, 28 Stage 3 features, Mermaid architecture/sequence diagrams, and literature citations |
| [docs/chemistry_and_data_contracts.md](docs/chemistry_and_data_contracts.md) | Parquet schema contracts (`pyarrow`), DeepSets CE scaling, 64-dim node / 16-dim edge graph features, 4096-bit fingerprint slices, 21 neutral losses, `51` enzymatic SMARTS rules, `128`-token SAFE vocabulary, and CSV validator |
| [docs/workflows_and_configuration.md](docs/workflows_and_configuration.md) | YAML precedence across all 12 config files, full 12-command CLI reference, open-licensed `Bio-Core+` indexing, Docker setup, Colab G4 (`sm_120`) / L4 guide, and offline Kaggle `--network=none` wheelhouse parity |
| [docs/evaluation_report.md](docs/evaluation_report.md) | Measured CPU benchmarks, 81-test automated invariant matrix, 3-tier & Lockbox isolation table, quantitative stage promotion gates, P4 controlled ablations, 200 CU budget, and Risk Register (`R-01`..`R-10`) |
| [CITATION.cff](CITATION.cff) | Machine-readable Citation File Format (`1.2.0`) metadata |

## Measured Model Parameter Budgets (`configs/models/`)

| Component | YAML Configuration | Exact Parameters |
| :--- | :--- | :---: |
| `UnifiedWorldModel` (Inverse + 2D Graph + Forward `H(G)`) | [world_model_stage_a.yaml](configs/models/world_model_stage_a.yaml) | `68,820,934` |
| `FormulaCrossAttentionHead` (Stage 1 Formula Ranking) | [formula_head.yaml](configs/models/formula_head.yaml) | `2,518,784` |
| `SafeDiffusionDecoder` / `SafeAutoregressiveDecoder` (Route C2) | [safe_diffusion_pretrain.yaml](configs/models/safe_diffusion_pretrain.yaml) | `16,378,304` |
| `Stage3MetaReranker` (`LGBM Cls + LambdaRank + CatBoost + ListNet-NONE`) | [meta_reranker.yaml](configs/ranking/meta_reranker.yaml) | `28` features, `5` mixes |

## Repository Structure

```text
specworld/
|-- pyproject.toml                       # PEP 621 package metadata, optional extras, ruff/mypy pins
|-- uv.lock                              # Cross-platform cp312 Linux dependency lockfile
|-- CITATION.cff                         # Citation File Format 1.2.0 metadata
|-- LICENSE                              # Apache-2.0 License
|-- README.md
|-- docker/
|   |-- Dockerfile.dev                   # python:3.12.13-slim-bookworm CPU env + rdkit==2026.03.3
|   |-- requirements-kaggle.txt          # Pinned cp312 manylinux_x86_64 Kaggle dependencies
|   \-- build_wheelhouse.sh              # Offline wheel builder and SHA256SUMS generator
|-- configs/
|   |-- base.yaml                        # Seed, rdkit==2026.03.3 check, path placeholders
|   |-- data/{curation,splits_3tier}.yaml
|   |-- models/{world_model_stage_a,world_model_stage_b,formula_head,safe_diffusion_pretrain,safe_diffusion_align}.yaml
|   |-- retrieval/{index_build,analog_edits}.yaml
|   |-- ranking/meta_reranker.yaml
|   \-- inference/kaggle_dual_t4.yaml
|-- src/specworld/
|   |-- __init__.py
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
|   |-- colab_launcher.ipynb             # Stateless Colab G4 (sm_120) / L4 fallback CLI launcher
|   \-- kaggle_submission.ipynb          # Offline dual-T4 Kaggle submission CLI runner
|-- tests/                               # 13 CPU test files covering invariants and E2E inference
\-- docs/
    |-- architecture.md
    |-- chemistry_and_data_contracts.md
    |-- evaluation_report.md
    |-- workflows_and_configuration.md
    \-- assets/msmsspectrum.png
```

## Quickstart and Verification

### 1. Local CPU Docker Development (`Python 3.12.13` + `rdkit==2026.03.3`)

```bash
git clone https://github.com/emanuellcs/specworld.git
cd specworld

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

Local container verification status: **`81 passed`** (`0` failures, `0` skips across all 13 test files), `ruff check src tests` clean, and `mypy src` clean (`48` source files).

### 2. Offline Kaggle Wheelhouse Export and Parity Test (`--network=none`)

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

### 3. CLI Training, Evaluation, and Dual-T4 Submission Workflow

1. **Curate Data & 3-Tier Splits**: `specworld prepare-data --config configs/data/splits_3tier.yaml --raw-parquet ... --out ...`
2. **Train Bidirectional World Model**: `specworld train-world-model --config configs/models/world_model_stage_a.yaml ... --resume auto` (followed by `world_model_stage_b.yaml`)
3. **Train Stage 1 Formula Head**: `specworld train-formula-head --config configs/models/formula_head.yaml ...`
4. **Build Offline Retrieval Indexes**: `specworld build-indexes --config configs/retrieval/index_build.yaml ...`
5. **Train Route C2 SAFE Decoder**: `specworld train-diffusion --config configs/models/safe_diffusion_pretrain.yaml ...` (followed by `safe_diffusion_align.yaml`)
6. **Train & Calibrate Stage 3 Reranker**: `specworld train-reranker --config configs/ranking/meta_reranker.yaml ...`
7. **Evaluate 3-Tier & Lockbox Generalization**: `specworld evaluate-3tier --config configs/ranking/meta_reranker.yaml ...` (use `--allow-lockbox` strictly on final evaluation)
8. **Run Phase-Separated Dual-T4 Submission**: `specworld infer-kaggle --config configs/inference/kaggle_dual_t4.yaml --test-parquet ... --out submission.csv` (or invoke `infer-phase1`, `infer-shard`, and `infer-merge` individually)

Stateless notebooks in [notebooks/colab_launcher.ipynb](notebooks/colab_launcher.ipynb) and [notebooks/kaggle_submission.ipynb](notebooks/kaggle_submission.ipynb) wrap these CLI commands for Google Colab (Blackwell G4 `sm_120` with `torch>=2.7.0` or L4 fallback) and Kaggle 2x T4 (`OMP_NUM_THREADS=2`, `/kaggle/input/datasets/metric/rdkit-2026-3-3-wheel` RDKit pin fallback).

## Scientific Governance and Reproducibility

- **Deterministic Metric Canonicalization (`rdkit==2026.03.3`)**: Both `Dockerfile.dev` and `cli.py` enforce `assert_rdkit_version("2026.03.3")` paired with `seed_everything` (`42`), eliminating cross-version InChI/tautomer canonicalization drift between local training and Kaggle scoring.
- **Strict Declarative Configuration**: All YAML configs validate against Pydantic v2 schemas configured with `ConfigDict(extra="forbid")` (`src/specworld/config.py`) before execution starts.
- **Open-Licensed Chemical Priors (`Bio-Core+`)**: Reference databases incorporate open public resources (COCONUT 2.0, LOTUS, ChEBI, NPAtlas, HMDB, ChEMBL, PubChemLite, and annotated PubChem) while excluding proprietary datasets such as DrugBank by policy.
- **Anti-Leakage Isolation & Safe Persistence**: Stage 3 models serialize natively without insecure pickle code (`.txt`, `.cbm`, `.pt`, `.safetensors`, `.json`) and enforce automated `SplitLeakageError` gates across cluster-disjoint CV and locked evaluation partitions (`--allow-lockbox`).

## Citation

Machine-readable metadata is provided in [CITATION.cff](CITATION.cff) (also accessible via GitHub's built-in "Cite this repository" panel). Please cite this software using whichever standard academic format suits your manuscript:

### BibTeX

```bibtex
@software{silva_2026_specworld,
  author       = {Silva, Emanuel Lázaro Custódio},
  title        = {{specworld}: Physics-Grounded Bidirectional World Model and Hybrid Small-Molecule Structure Identification for LC-MS/MS},
  month        = nov,
  year         = {2026},
  version      = {0.1.0},
  license      = {Apache-2.0},
  url          = {https://github.com/emanuellcs/specworld}
}
```

### APA (7th Edition)

Silva, E. L. C. (2026). *specworld: Physics-Grounded Bidirectional World Model and Hybrid Small-Molecule Structure Identification for LC-MS/MS* (Version 0.1.0) [Computer software]. GitHub. https://github.com/emanuellcs/specworld

### IEEE

E. L. C. Silva, "specworld: Physics-Grounded Bidirectional World Model and Hybrid Small-Molecule Structure Identification for LC-MS/MS," version 0.1.0, Nov. 2026. [Online]. Available: https://github.com/emanuellcs/specworld

### MLA (9th Edition)

Silva, Emanuel Lázaro Custódio. *specworld: Physics-Grounded Bidirectional World Model and Hybrid Small-Molecule Structure Identification for LC-MS/MS*. Version 0.1.0, GitHub, Nov. 2026, https://github.com/emanuellcs/specworld.

### Chicago (17th Edition)

Silva, Emanuel Lázaro Custódio. 2026. *specworld: Physics-Grounded Bidirectional World Model and Hybrid Small-Molecule Structure Identification for LC-MS/MS* (version 0.1.0). GitHub. https://github.com/emanuellcs/specworld.

### RIS

```text
TY  - COMP
TI  - specworld: Physics-Grounded Bidirectional World Model and Hybrid Small-Molecule Structure Identification for LC-MS/MS
AU  - Silva, Emanuel Lázaro Custódio
PY  - 2026
DA  - 2026/11/30
VL  - 0.1.0
UR  - https://github.com/emanuellcs/specworld
ER  -
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
