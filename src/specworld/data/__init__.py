"""Spectral curation, 3-tier + Lockbox splits, bag/hard-negative samplers, and datasets."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from specworld.data.bags import (
    MAX_BAG_SIZE,
    MoleculeBagSpec,
    apply_bag_ppm_shift_augmentation,
    compute_inverse_sqrt_adduct_weights,
    sample_bag_indices,
)
from specworld.data.preprocess import (
    ProcessedSpectrum,
    compute_quality_weight,
    flag_isotopes,
    merge_close_centroids,
    preprocess_spectrum,
)
from specworld.data.schema import (
    CE_MAX_LEN,
    ENVEDA_180_LIB,
    ENVEDA_NP_LIB,
    INSTRUMENT_FAMILIES,
    NATURAL_PRODUCT_LIBS,
    NUM_INSTRUMENT_FAMILIES,
    TEST_REQUIRED_COLUMNS,
    TRAIN_CORE_EXTRA_COLUMNS,
    TRAIN_OPTIONAL_EXTRA_COLUMNS,
    UNKNOWN_INSTRUMENT_ID,
    CurationConfig,
    CurationTaskConfig,
    ParquetSchemaAudit,
    ParsedCollisionEnergy,
    PrepareDataTaskConfig,
    Splits3TierConfig,
    SplitsTaskConfig,
    audit_parquet_schema,
    encode_base_peak_feats,
    normalize_instrument_family,
    normalize_polarity,
    parse_collision_energy,
)
from specworld.data.splits import (
    LOCKBOX_NP_SPLIT,
    LOCKBOX_TIMSTOF_SPLIT,
    QUARANTINED_SPLIT,
    TRAIN_SPLIT,
    VAL_CLASS1A_SPLIT,
    VAL_CLASS1B_SPLIT,
    VAL_CLASS2_3_SPLIT,
    MoleculeSplitRecord,
    SplitAuditReport,
    SplitLeakageError,
    build_three_tier_splits,
    cluster_molecules_scaffold_and_tanimoto,
    compute_generic_murcko_scaffold,
    verify_split_isolation,
)

if TYPE_CHECKING:
    from specworld.data.datasets import (
        AUX_ELEMENTS,
        AUX_TARGET_DIM,
        MoleculeCacheLMDB,
        MoleculeRecord,
        SpectrumBagDataset,
        collate_molecule_bags,
        compute_aux_targets_32,
        compute_molecule_record,
    )
    from specworld.data.hard_negatives import (
        BioCoreIsomerQueue,
        MassBucketBatchSampler,
        hash_ik14_int64,
    )

_LAZY_TORCH_EXPORTS: dict[str, str] = {
    "AUX_ELEMENTS": "specworld.data.datasets",
    "AUX_TARGET_DIM": "specworld.data.datasets",
    "MoleculeCacheLMDB": "specworld.data.datasets",
    "MoleculeRecord": "specworld.data.datasets",
    "SpectrumBagDataset": "specworld.data.datasets",
    "collate_molecule_bags": "specworld.data.datasets",
    "compute_aux_targets_32": "specworld.data.datasets",
    "compute_molecule_record": "specworld.data.datasets",
    "BioCoreIsomerQueue": "specworld.data.hard_negatives",
    "MassBucketBatchSampler": "specworld.data.hard_negatives",
    "hash_ik14_int64": "specworld.data.hard_negatives",
}


def __getattr__(name: str) -> Any:
    """Lazy-load Torch-dependent dataset and sampler symbols only on explicit access."""
    module_name = _LAZY_TORCH_EXPORTS.get(name)
    if module_name is not None:
        mod = importlib.import_module(module_name)
        return getattr(mod, name)
    raise AttributeError(f"module 'specworld.data' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)

__all__ = [
    "AUX_ELEMENTS",
    "AUX_TARGET_DIM",
    "CE_MAX_LEN",
    "ENVEDA_180_LIB",
    "ENVEDA_NP_LIB",
    "INSTRUMENT_FAMILIES",
    "LOCKBOX_NP_SPLIT",
    "LOCKBOX_TIMSTOF_SPLIT",
    "MAX_BAG_SIZE",
    "NATURAL_PRODUCT_LIBS",
    "NUM_INSTRUMENT_FAMILIES",
    "QUARANTINED_SPLIT",
    "TEST_REQUIRED_COLUMNS",
    "TRAIN_CORE_EXTRA_COLUMNS",
    "TRAIN_OPTIONAL_EXTRA_COLUMNS",
    "TRAIN_SPLIT",
    "UNKNOWN_INSTRUMENT_ID",
    "VAL_CLASS1A_SPLIT",
    "VAL_CLASS1B_SPLIT",
    "VAL_CLASS2_3_SPLIT",
    "BioCoreIsomerQueue",
    "CurationConfig",
    "CurationTaskConfig",
    "MassBucketBatchSampler",
    "MoleculeBagSpec",
    "MoleculeCacheLMDB",
    "MoleculeRecord",
    "MoleculeSplitRecord",
    "ParquetSchemaAudit",
    "ParsedCollisionEnergy",
    "PrepareDataTaskConfig",
    "ProcessedSpectrum",
    "SpectrumBagDataset",
    "SplitAuditReport",
    "SplitLeakageError",
    "Splits3TierConfig",
    "SplitsTaskConfig",
    "apply_bag_ppm_shift_augmentation",
    "audit_parquet_schema",
    "build_three_tier_splits",
    "cluster_molecules_scaffold_and_tanimoto",
    "collate_molecule_bags",
    "compute_aux_targets_32",
    "compute_generic_murcko_scaffold",
    "compute_inverse_sqrt_adduct_weights",
    "compute_molecule_record",
    "compute_quality_weight",
    "encode_base_peak_feats",
    "flag_isotopes",
    "hash_ik14_int64",
    "merge_close_centroids",
    "normalize_instrument_family",
    "normalize_polarity",
    "parse_collision_energy",
    "preprocess_spectrum",
    "sample_bag_indices",
    "verify_split_isolation",
]
