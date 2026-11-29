"""Formula/mass-bucketed hard-negative batch sampler and Stage B Bio-Core isomer queue."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Sampler


def hash_ik14_int64(metric_ik14: str) -> int:
    """Deterministically map metric_ik14 string to signed int64 via blake2b."""
    digest = hashlib.blake2b(metric_ik14.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=True)


class MassBucketBatchSampler(Sampler[list[int]]):
    """Pack minibatches into 4-8 molecule formula/mass buckets with unique metric_ik14s."""

    def __init__(
        self,
        metric_ik14s: Sequence[str],
        formulas: Sequence[str],
        neutral_masses: Sequence[float] | np.ndarray,
        batch_size: int = 128,
        bucket_min: int = 4,
        bucket_max: int = 8,
        mass_ppm_tol: float = 15.0,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        n_items = len(metric_ik14s)
        if len(formulas) != n_items or len(neutral_masses) != n_items:
            raise ValueError("metric_ik14s, formulas, and neutral_masses must have equal length")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if bucket_min < 1 or bucket_max < bucket_min:
            raise ValueError(f"Invalid bucket range [{bucket_min}, {bucket_max}]")

        self.metric_ik14s = [str(x) for x in metric_ik14s]
        self.formulas = [str(x) for x in formulas]
        self.neutral_masses = np.asarray(neutral_masses, dtype=np.float64)
        self.batch_size = int(batch_size)
        self.bucket_min = int(bucket_min)
        self.bucket_max = int(bucket_max)
        self.mass_ppm_tol = float(mass_ppm_tol)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0

        self._formula_groups: dict[str, list[int]] = {}
        seen_ik: set[str] = set()
        self._unique_indices: list[int] = []
        for idx, (ik, form) in enumerate(zip(self.metric_ik14s, self.formulas, strict=True)):
            if ik in seen_ik:
                continue
            seen_ik.add(ik)
            self._unique_indices.append(idx)
            self._formula_groups.setdefault(form, []).append(idx)

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed for deterministic cross-epoch shuffling."""
        self._epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        if not self._unique_indices:
            return []
        rng = np.random.default_rng(self.seed + self._epoch)

        buckets: list[list[int]] = []
        small_pool: list[int] = []

        for form in sorted(self._formula_groups.keys()):
            idxs = np.asarray(self._formula_groups[form], dtype=np.int64)
            idxs = idxs[rng.permutation(idxs.size)]
            if idxs.size < self.bucket_min:
                small_pool.extend(idxs.tolist())
                continue

            pos = 0
            while pos < idxs.size:
                rem = int(idxs.size) - pos
                if rem < self.bucket_min:
                    small_pool.extend(idxs[pos:].tolist())
                    break
                if rem <= self.bucket_max:
                    buckets.append(idxs[pos:].tolist())
                    break
                take = min(
                    self.bucket_max,
                    max(self.bucket_min, int(rng.integers(self.bucket_min, self.bucket_max + 1))),
                )
                if rem - take < self.bucket_min:
                    take = min(self.bucket_max, rem)
                buckets.append(idxs[pos : pos + take].tolist())
                pos += take

        # Cluster singletons and small formula pools by sorted neutral mass (isobar buckets).
        if small_pool:
            small_arr = np.asarray(small_pool, dtype=np.int64)
            # Small jitter within mass_ppm_tol varies bucket boundaries cleanly across epochs.
            jitter = rng.uniform(-0.25, 0.25, size=small_arr.size) * (
                self.mass_ppm_tol * 1.0e-6 * np.maximum(self.neutral_masses[small_arr], 100.0)
            )
            order = np.argsort(self.neutral_masses[small_arr] + jitter, kind="mergesort")
            ordered = small_arr[order]

            pos = 0
            while pos < ordered.size:
                anchor = float(self.neutral_masses[ordered[pos]])
                tol_da = max(0.002, self.mass_ppm_tol * 1.0e-6 * anchor)
                end = pos + 1
                while (
                    end < ordered.size
                    and (end - pos) < self.bucket_max
                    and abs(float(self.neutral_masses[ordered[end]]) - anchor) <= tol_da
                ):
                    end += 1
                if end - pos >= self.bucket_min:
                    buckets.append(ordered[pos:end].tolist())
                    pos = end
                else:
                    take = min(self.bucket_max, int(ordered.size) - pos)
                    buckets.append(ordered[pos : pos + take].tolist())
                    pos += take

        # Shuffle buckets while keeping hard isomer/mass neighbors adjacent inside each batch.
        b_perm = rng.permutation(len(buckets))
        flat: list[int] = []
        for b_idx in b_perm.tolist():
            flat.extend(buckets[b_idx])

        batches: list[list[int]] = []
        for start in range(0, len(flat), self.batch_size):
            batch = flat[start : start + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            batches.append(batch)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._build_batches())

    def __len__(self) -> int:
        n_unique = len(self._unique_indices)
        if self.drop_last:
            return n_unique // self.batch_size
        return (n_unique + self.batch_size - 1) // self.batch_size


class BioCoreIsomerQueue:
    """Stop-grad Stage B Bio-Core isomer negative bank strictly excluding same-ik14 hits."""

    def __init__(
        self,
        capacity: int = 65536,
        embed_dim: int = 512,
        device: torch.device | str = "cpu",
    ) -> None:
        if capacity < 1 or embed_dim < 1:
            raise ValueError("capacity and embed_dim must be positive")
        self.capacity = int(capacity)
        self.embed_dim = int(embed_dim)
        self.device = torch.device(device)

        self.z_bank = torch.zeros(
            (self.capacity, self.embed_dim),
            dtype=torch.float32,
            device=device,
        )
        self.mass_bank = torch.zeros((self.capacity,), dtype=torch.float64, device=device)
        self.ik_hash_bank = torch.zeros((self.capacity,), dtype=torch.int64, device=device)
        self.valid_len = 0
        self.cursor = 0

    def _to_hash_tensor(self, ik14s: Sequence[str] | torch.Tensor) -> torch.Tensor:
        if isinstance(ik14s, torch.Tensor):
            return ik14s.to(device=self.device, dtype=torch.int64)
        hashes = [hash_ik14_int64(str(ik)) for ik in ik14s]
        return torch.tensor(hashes, dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def enqueue(
        self,
        z_graph: torch.Tensor,
        neutral_masses: torch.Tensor | Sequence[float],
        ik14s: Sequence[str] | torch.Tensor,
    ) -> None:
        """Append stop-grad Bio-Core embeddings into the ring buffer."""
        z_det = z_graph.detach().to(device=self.device, dtype=torch.float32)
        if z_det.ndim != 2 or z_det.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected z_graph shape (N, {self.embed_dim}), got {tuple(z_det.shape)}"
            )
        m_det = torch.as_tensor(neutral_masses, dtype=torch.float64, device=self.device)
        h_det = self._to_hash_tensor(ik14s)
        n = int(z_det.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            z_det = z_det[-self.capacity :]
            m_det = m_det[-self.capacity :]
            h_det = h_det[-self.capacity :]
            n = self.capacity

        first = min(n, self.capacity - self.cursor)
        self.z_bank[self.cursor : self.cursor + first] = z_det[:first]
        self.mass_bank[self.cursor : self.cursor + first] = m_det[:first]
        self.ik_hash_bank[self.cursor : self.cursor + first] = h_det[:first]
        rem = n - first
        if rem > 0:
            self.z_bank[:rem] = z_det[first:]
            self.mass_bank[:rem] = m_det[first:]
            self.ik_hash_bank[:rem] = h_det[first:]
        self.cursor = (self.cursor + n) % self.capacity
        self.valid_len = min(self.capacity, self.valid_len + n)

    @torch.no_grad()
    def query_hard_negatives(
        self,
        batch_masses: torch.Tensor,
        batch_ik14s: Sequence[str] | torch.Tensor,
        ppm_tol: float = 15.0,
        max_per_mol: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return [B, max_per_mol, D] stop-grad negatives and bool valid mask."""
        m_q = batch_masses.to(device=self.device, dtype=torch.float64)
        h_q = self._to_hash_tensor(batch_ik14s)
        bsz = int(m_q.shape[0])

        out_z = torch.zeros(
            (bsz, max_per_mol, self.embed_dim),
            dtype=torch.float32,
            device=self.device,
        )
        out_mask = torch.zeros((bsz, max_per_mol), dtype=torch.bool, device=self.device)
        if self.valid_len == 0 or bsz == 0:
            return out_z, out_mask

        m_bank = self.mass_bank[: self.valid_len]
        h_bank = self.ik_hash_bank[: self.valid_len]
        tol_da = torch.clamp(m_q * (ppm_tol * 1.0e-6), min=0.002)

        match_mat = (torch.abs(m_q[:, None] - m_bank[None, :]) <= tol_da[:, None]) & (
            h_q[:, None] != h_bank[None, :]
        )
        for row_i in range(bsz):
            hits = torch.nonzero(match_mat[row_i], as_tuple=False).flatten()
            if hits.numel() > 0:
                take = min(int(hits.numel()), max_per_mol)
                chosen = hits[:take]
                out_z[row_i, :take] = self.z_bank[chosen]
                out_mask[row_i, :take] = True
        return out_z, out_mask
