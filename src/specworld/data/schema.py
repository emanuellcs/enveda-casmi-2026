"""Dynamic Parquet schema validation and acquisition metadata parsers."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from specworld.chemistry.adducts import get_adduct_spec
from specworld.config import BaseConfig

TEST_REQUIRED_COLUMNS: tuple[str, ...] = (
    "molecule_id",
    "spectrum_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_ev",
    "collision_energy_orig",
    "collision_energy_orig_units",
)
TRAIN_CORE_EXTRA_COLUMNS: tuple[str, ...] = (
    "normalized_smiles",
    "ingest_lib",
    "precursor_error_ppm",
)
TRAIN_OPTIONAL_EXTRA_COLUMNS: tuple[str, ...] = (
    "inchikey",
    "inchikey14",
    "molecular_formula",
    "adduct_orig",
    "num_peaks",
)

INSTRUMENT_FAMILIES: tuple[str, ...] = (
    "timsTOF",
    "QTOF",
    "Orbitrap_HCD",
    "Orbitrap_CID",
    "Q_Exactive",
    "IonTrap",
    "FTICR",
    "Unknown",
)
NUM_INSTRUMENT_FAMILIES: int = len(INSTRUMENT_FAMILIES)
UNKNOWN_INSTRUMENT_ID: int = 7
CE_MAX_LEN: int = 8

ENVEDA_NP_LIB: str = "enveda-np-examples"
ENVEDA_180_LIB: str = "enveda-180"
NATURAL_PRODUCT_LIBS: tuple[str, ...] = (
    "riken",
    "gnps",
    "massbank",
    "mona",
    "spectraverse",
    "msdial",
    "pluskal_ms2",
    "drug_plus",
    "masaryk",
)

_NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


class CurationConfig(BaseModel):
    """Deterministic spectral preprocessing and quality filtering parameters."""

    model_config = ConfigDict(extra="forbid")

    max_precursor_margin_da: float = 2.0
    merge_min_da: float = 0.002
    merge_ppm: float = 10.0
    prec_extract_min_da: float = 0.02
    prec_extract_ppm: float = 25.0
    noise_floor_primary: float = 0.002
    noise_floor_relaxed: float = 0.0005
    min_fragments_before_relax: int = 6
    window_width_da: float = 50.0
    top_per_window: int = 6
    max_peaks_total: int = 128
    min_train_fragments: int = 2
    max_train_abs_ppm: float = 50.0
    quality_flat_ppm: float = 5.0
    quality_decay_ppm: float = 15.0


class Splits3TierConfig(BaseModel):
    """Leak-free 3-tier validation and Lockbox partitioning settings."""

    model_config = ConfigDict(extra="forbid")

    tanimoto_threshold: float = 0.70
    val_class1a_frac: float = 0.64
    val_class1b_target: int = 500
    val_class2_target: int = 1200
    lockbox_np_target: int = 300
    stage3_num_folds: int = 5
    min_enveda_np_coverage_gate: float = 0.88


class CurationTaskConfig(BaseConfig):
    """Task configuration wrapping curation YAML alongside base settings."""

    model_config = ConfigDict(extra="forbid")

    curation: CurationConfig = Field(default_factory=CurationConfig)


class SplitsTaskConfig(BaseConfig):
    """Task configuration wrapping splits_3tier YAML alongside base settings."""

    model_config = ConfigDict(extra="forbid")

    splits: Splits3TierConfig = Field(default_factory=Splits3TierConfig)


class PrepareDataTaskConfig(BaseConfig):
    """Combined ETL task configuration merging curation and 3-tier split settings."""

    model_config = ConfigDict(extra="forbid")

    curation: CurationConfig = Field(default_factory=CurationConfig)
    splits: Splits3TierConfig = Field(default_factory=Splits3TierConfig)


@dataclass(frozen=True)
class ParquetSchemaAudit:
    """Dynamic Arrow schema inspection summary for train or test Parquet inputs."""

    path: str
    split: Literal["train", "test"]
    num_columns: int
    column_names: tuple[str, ...]
    missing_required: tuple[str, ...]
    present_optional: tuple[str, ...]
    dtypes: dict[str, str]


@dataclass(frozen=True)
class ParsedCollisionEnergy:
    """Standardized DeepSets collision-energy tensor representation."""

    ce_values: np.ndarray
    ce_mask: np.ndarray
    ce_flags: np.ndarray


def audit_parquet_schema(
    path: str | Path,
    split: Literal["train", "test"] = "train",
) -> ParquetSchemaAudit:
    """Read Parquet schema dynamically and verify all required competition columns."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Parquet file not found: {resolved}")

    schema = pq.read_schema(resolved)
    col_names = tuple(schema.names)
    col_set = set(col_names)
    dtypes = {field.name: str(field.type) for field in schema}

    required = list(TEST_REQUIRED_COLUMNS)
    if split == "train":
        required.extend(TRAIN_CORE_EXTRA_COLUMNS)
    missing = tuple(col for col in required if col not in col_set)
    if missing:
        raise ValueError(f"Missing required {split} columns in {resolved}: {missing}")

    optional_present = tuple(col for col in TRAIN_OPTIONAL_EXTRA_COLUMNS if col in col_set)
    return ParquetSchemaAudit(
        path=str(resolved),
        split=split,
        num_columns=len(col_names),
        column_names=col_names,
        missing_required=missing,
        present_optional=optional_present,
        dtypes=dtypes,
    )


def normalize_instrument_family(raw_instrument: str | None) -> int:
    """Map free-text instrument descriptions into canonical IDs 0..7."""
    if raw_instrument is None or not isinstance(raw_instrument, str):
        return UNKNOWN_INSTRUMENT_ID
    text = raw_instrument.strip().lower()
    if not text or text in {"none", "nan", "null", "unknown", "na"}:
        return UNKNOWN_INSTRUMENT_ID

    if "tims" in text:
        return 0
    if "q exactive" in text or "q-exactive" in text or "qexactive" in text or "exploris" in text:
        return 4
    if any(tok in text for tok in ("orbitrap", "lumos", "eclipse", "fusion", "velos", "elite")):
        return 3 if "cid" in text else 2
    if any(tok in text for tok in ("fticr", "ft-icr", "ftms", "ft icr")):
        return 6
    if any(tok in text for tok in ("qtof", "q-tof", "microtof", "tripletof", "tof")):
        return 1
    if any(tok in text for tok in ("ion trap", "iontrap", "ltq", "itms", "it-ms", "lcq")):
        return 5
    if "hcd" in text:
        return 2
    if "cid" in text:
        return 5
    return UNKNOWN_INSTRUMENT_ID


def normalize_polarity(raw_mode: str | int | None, adduct: str | None = None) -> int:
    """Normalize ionization mode to 0 (positive) or 1 (negative)."""
    if isinstance(raw_mode, (int, np.integer)) and not isinstance(raw_mode, bool):
        if int(raw_mode) > 0:
            return 0
        if int(raw_mode) < 0:
            return 1
    if isinstance(raw_mode, str):
        text = raw_mode.strip().lower()
        if text in {"positive", "pos", "+", "p", "+1", "1"}:
            return 0
        if text in {"negative", "neg", "-", "n", "-1"}:
            return 1

    if adduct is not None:
        spec = get_adduct_spec(adduct)
        if spec is not None:
            return 0 if spec.ion_mode == "positive" else 1
        stripped = adduct.strip()
        if stripped.endswith("+"):
            return 0
        if stripped.endswith("-"):
            return 1
    raise ValueError(
        f"Cannot resolve ionization polarity from mode={raw_mode!r}, adduct={adduct!r}"
    )


def _extract_numeric_list(val: Any) -> list[float]:
    if val is None:
        return []
    if isinstance(val, float) and math.isnan(val):
        return []
    if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        fval = float(val)
        return [fval] if math.isfinite(fval) and fval >= 0.0 else []
    if isinstance(val, (list, tuple, np.ndarray)):
        out: list[float] = []
        for elem in val:
            out.extend(_extract_numeric_list(elem))
        return out
    if hasattr(val, "as_py"):
        return _extract_numeric_list(val.as_py())
    if isinstance(val, str):
        text = val.strip()
        if not text or text.lower() in {"none", "nan", "null", "unknown", "na"}:
            return []
        nums: list[float] = []
        for match in _NUMBER_RE.findall(text):
            fval = float(match)
            if math.isfinite(fval) and fval >= 0.0:
                nums.append(fval)
        return nums
    return []


def parse_collision_energy(
    ce_ev: Any,
    ce_orig: Any,
    ce_orig_units: str | None,
    precursor_mz: float,
    max_len: int = CE_MAX_LEN,
) -> ParsedCollisionEnergy:
    """Parse collision_energy_ev (with NCE fallback) into fixed [max_len] arrays + 3 flags."""
    units = ce_orig_units.strip().lower() if isinstance(ce_orig_units, str) else ""
    from_nce = units == "nce"

    ev_vals = _extract_numeric_list(ce_ev)
    if not ev_vals:
        if units == "nce":
            raw_vals = _extract_numeric_list(ce_orig)
            scale = max(float(precursor_mz), 50.0) / 500.0
            ev_vals = [val * scale for val in raw_vals]
        elif units == "ev":
            ev_vals = _extract_numeric_list(ce_orig)

    ce_values = np.zeros((max_len,), dtype=np.float32)
    ce_mask = np.zeros((max_len,), dtype=bool)

    if not ev_vals:
        ce_flags = np.array([0.0, 1.0, 1.0 if from_nce else 0.0], dtype=np.float32)
        return ParsedCollisionEnergy(ce_values=ce_values, ce_mask=ce_mask, ce_flags=ce_flags)

    is_merged = len(ev_vals) > 1
    if len(ev_vals) > max_len:
        # Preserve min/max span cleanly when merged spectra exceed CE_MAX_LEN entries.
        sorted_vals = sorted(ev_vals)
        indices = np.linspace(0, len(sorted_vals) - 1, num=max_len, dtype=int)
        chosen = [sorted_vals[int(idx)] for idx in indices]
    else:
        chosen = ev_vals

    n_valid = len(chosen)
    ce_values[:n_valid] = np.asarray(chosen, dtype=np.float32)
    ce_mask[:n_valid] = True
    ce_flags = np.array(
        [1.0 if is_merged else 0.0, 0.0, 1.0 if from_nce else 0.0],
        dtype=np.float32,
    )
    return ParsedCollisionEnergy(ce_values=ce_values, ce_mask=ce_mask, ce_flags=ce_flags)


def encode_base_peak_feats(base_peak_intensity: float | None) -> np.ndarray:
    """Encode raw base_peak_intensity as [log10(I_base)/7, has_base_peak] float32[2]."""
    if base_peak_intensity is None:
        return np.array([0.0, 0.0], dtype=np.float32)
    val = float(base_peak_intensity)
    if not math.isfinite(val) or val <= 0.0:
        return np.array([0.0, 0.0], dtype=np.float32)
    scaled = min(max(math.log10(max(val, 1.0)) / 7.0, 0.0), 2.0)
    return np.array([scaled, 1.0], dtype=np.float32)
