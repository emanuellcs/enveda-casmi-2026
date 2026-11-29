"""Subformula-Basis Forward Simulator F_phi(G, c_s), batched physics mask, and exact L_fwd."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from specworld.chemistry.adducts import (
    ATOMIC_MASSES,
    ELECTRON_MASS,
    NUM_ADDUCT_EMBEDDINGS,
    TEST_ADDUCT_SPECS,
)
from specworld.chemistry.subformula_basis import (
    DELTA_H_VALUES,
    HEAVY_ELEMENTS,
    NUM_DELTA_H,
    NUM_HEAVY_ELEMENTS,
    SLOT_META_DIM,
)
from specworld.models.layers import (
    BottleneckAdaLNZero,
    ConditionEncoder,
    FP32LayerNorm,
    RMSNorm,
    SwiGLU,
    WorldModelConfig,
    mask_fill_value,
    modulate,
)

_GRID_H_IDX = 11
_GRID_NA_IDX = 12
_GRID_K_IDX = 13
_NUM_GRID_ELEMS = 14
_ELEM_TO_IDX = {elem: i for i, elem in enumerate(HEAVY_ELEMENTS)}
_ZERO_DELTA_H_IDX = int((DELTA_H_VALUES == 0).nonzero()[0][0])


@dataclass(frozen=True)
class BatchedIonGrid:
    """Batched analytical monoisotopic ion grid and strict element/RDBE physics mask."""

    exact_mzs: torch.Tensor
    valid_mask: torch.Tensor
    ion_counts: torch.Tensor


@dataclass(frozen=True)
class ForwardSimOutput:
    """Forward Simulator cell probabilities, unexplained-TIC sink, and presence logits."""

    p_cell: torch.Tensor
    p_unexp: torch.Tensor
    beta: torch.Tensor
    ion_grid: BatchedIonGrid


def _delta_map_to_tensor(delta_map: dict[str, int]) -> list[int]:
    vec = [0] * _NUM_GRID_ELEMS
    for elem, cnt in delta_map.items():
        if elem == "H":
            vec[_GRID_H_IDX] += int(cnt)
        elif elem == "Na":
            vec[_GRID_NA_IDX] += int(cnt)
        elif elem == "K":
            vec[_GRID_K_IDX] += int(cnt)
        elif elem in _ELEM_TO_IDX:
            vec[_ELEM_TO_IDX[elem]] += int(cnt)
    return vec


def _build_adduct_tables() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build 12-entry adduct lookup tables (0..9 test, 10 OTHER pos, 11 OTHER neg)."""
    n_rows = NUM_ADDUCT_EMBEDDINGS + 1
    q0_delta_m = torch.zeros((n_rows,), dtype=torch.float64)
    q1_delta_m = torch.zeros((n_rows,), dtype=torch.float64)
    has_carrier = torch.zeros((n_rows,), dtype=torch.bool)
    has_add_slots = torch.zeros((n_rows,), dtype=torch.bool)
    prec_elem = torch.zeros((n_rows, _NUM_GRID_ELEMS), dtype=torch.int16)
    q0_elem = torch.zeros((n_rows, _NUM_GRID_ELEMS), dtype=torch.int16)
    q1_elem = torch.zeros((n_rows, _NUM_GRID_ELEMS), dtype=torch.int16)

    for spec in TEST_ADDUCT_SPECS:
        idx = spec.adduct_id
        q0_delta_m[idx] = float(spec.q0_mass_delta)
        has_carrier[idx] = bool(spec.has_carrier_channel)
        has_add_slots[idx] = len(spec.adduct_ion_slots) > 0
        if spec.q1_mass_delta is not None:
            q1_delta_m[idx] = float(spec.q1_mass_delta)
        prec_elem[idx] = torch.tensor(
            _delta_map_to_tensor(spec.precursor_element_delta), dtype=torch.int16
        )
        q0_vec = [0] * _NUM_GRID_ELEMS
        q0_vec[_GRID_H_IDX] = 1 if spec.charge > 0 else -1
        q0_elem[idx] = torch.tensor(q0_vec, dtype=torch.int16)
        q1_elem[idx] = torch.tensor(
            _delta_map_to_tensor(spec.q1_element_delta), dtype=torch.int16
        )

    m_h = ATOMIC_MASSES["H"]
    # Index 10: <OTHER> positive falls back to generic protonation.
    q0_delta_m[10] = m_h - ELECTRON_MASS
    prec_elem[10, _GRID_H_IDX] = 1
    q0_elem[10, _GRID_H_IDX] = 1
    # Index 11: <OTHER> negative falls back to generic deprotonation.
    q0_delta_m[11] = -m_h + ELECTRON_MASS
    prec_elem[11, _GRID_H_IDX] = -1
    q0_elem[11, _GRID_H_IDX] = -1

    return (
        q0_delta_m,
        q1_delta_m,
        has_carrier,
        has_add_slots,
        prec_elem,
        q0_elem,
        q1_elem,
    )


_ADD_TABLES = _build_adduct_tables()
_DELTA_H_CONST = torch.tensor(DELTA_H_VALUES, dtype=torch.int16)


def compute_batched_ion_grid(
    parent_heavy_counts: torch.Tensor,
    parent_h_count: torch.Tensor,
    basis_heavy_counts: torch.Tensor,
    basis_h_anchor: torch.Tensor,
    basis_heavy_mass: torch.Tensor,
    basis_tier: torch.Tensor,
    basis_nl_id: torch.Tensor,
    basis_is_adduct_ion: torch.Tensor,
    basis_valid: torch.Tensor,
    cond_adduct: torch.Tensor,
    cond_pol: torch.Tensor,
    precursor_mz: torch.Tensor,
    min_mz: float = 20.0,
    max_mz_margin: float = 2.0,
) -> BatchedIonGrid:
    """Compute exact [C, K, 13, 2] monoisotopic m/z grid matching chemistry.subformula_basis."""
    device = basis_valid.device
    c_cnt, k_cnt = basis_valid.shape
    m_h = float(ATOMIC_MASSES["H"])

    (
        q0_dm_tab,
        q1_dm_tab,
        has_car_tab,
        has_slot_tab,
        prec_el_tab,
        q0_el_tab,
        q1_el_tab,
    ) = [t.to(device=device) for t in _ADD_TABLES]
    delta_h_vals = _DELTA_H_CONST.to(device=device)

    add_clamped = cond_adduct.clamp(0, NUM_ADDUCT_EMBEDDINGS - 1)
    eff_id = torch.where(
        add_clamped < 10,
        add_clamped,
        torch.where(cond_pol == 1, 11, 10),
    )

    q0_dm = q0_dm_tab[eff_id]
    q1_dm = q1_dm_tab[eff_id]
    has_carrier = has_car_tab[eff_id]
    has_add_slots = has_slot_tab[eff_id]
    prec_delta = prec_el_tab[eff_id]
    q0_delta = q0_el_tab[eff_id]
    q1_delta = q1_el_tab[eff_id]

    parent_vec = torch.zeros((c_cnt, _NUM_GRID_ELEMS), dtype=torch.int16, device=device)
    parent_vec[:, :NUM_HEAVY_ELEMENTS] = parent_heavy_counts.to(torch.int16)
    parent_vec[:, _GRID_H_IDX] = parent_h_count.to(torch.int16)
    prec_counts = parent_vec + prec_delta
    prec_ok = (prec_counts >= 0).all(dim=-1)

    h_frag = basis_h_anchor.to(torch.int16).unsqueeze(-1) + delta_h_vals[None, None, :]
    heavy_m_safe = torch.where(
        basis_valid,
        torch.nan_to_num(basis_heavy_mass.to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
    )
    neutral_mass = heavy_m_safe.unsqueeze(-1) + h_frag.to(torch.float64) * m_h

    exact_mzs = torch.zeros((c_cnt, k_cnt, NUM_DELTA_H, 2), dtype=torch.float64, device=device)
    exact_mzs[:, :, :, 0] = neutral_mass + q0_dm[:, None, None]
    exact_mzs[:, :, :, 1] = torch.where(
        has_carrier[:, None, None],
        neutral_mass + q1_dm[:, None, None],
        0.0,
    )

    frag_counts = torch.zeros(
        (c_cnt, k_cnt, NUM_DELTA_H, _NUM_GRID_ELEMS),
        dtype=torch.int16,
        device=device,
    )
    frag_counts[:, :, :, :NUM_HEAVY_ELEMENTS] = basis_heavy_counts.to(torch.int16).unsqueeze(2)
    frag_counts[:, :, :, _GRID_H_IDX] = h_frag

    ion_counts = torch.zeros(
        (c_cnt, k_cnt, NUM_DELTA_H, 2, _NUM_GRID_ELEMS),
        dtype=torch.int16,
        device=device,
    )
    ion_counts[:, :, :, 0, :] = frag_counts + q0_delta[:, None, None, :]
    ion_counts[:, :, :, 1, :] = torch.where(
        has_carrier[:, None, None, None],
        frag_counts + q1_delta[:, None, None, :],
        0,
    )

    # Constraint (i): channel validity and explicit adduct-ion slot placement at delta_H=0, q=1.
    valid_mask = torch.zeros((c_cnt, k_cnt, NUM_DELTA_H, 2), dtype=torch.bool, device=device)
    is_reg = basis_valid & (~basis_is_adduct_ion)
    valid_mask[:, :, :, 0] = is_reg.unsqueeze(-1)
    valid_mask[:, :, :, 1] = is_reg.unsqueeze(-1) & has_carrier[:, None, None]
    add_slot_ok = basis_valid & basis_is_adduct_ion & has_add_slots[:, None]
    valid_mask[:, :, _ZERO_DELTA_H_IDX, 1] = (
        valid_mask[:, :, _ZERO_DELTA_H_IDX, 1] | add_slot_ok
    )

    # Constraint (ii): element-wise conservation 0 <= E_ion <= E_prec and intact parent delta_H<=0.
    valid_mask &= prec_ok[:, None, None, None]
    valid_mask &= (h_frag >= 0).unsqueeze(-1)
    cons_ok = (
        (ion_counts >= 0) & (ion_counts <= prec_counts[:, None, None, None, :])
    ).all(dim=-1)
    valid_mask &= cons_ok

    is_intact_parent = (
        basis_valid
        & (basis_tier == 0)
        & (basis_nl_id == 0)
        & (~basis_is_adduct_ion)
    )
    valid_mask &= ~(is_intact_parent[:, :, None, None] & (delta_h_vals[None, None, :, None] > 0))

    # Constraint (iii): m/z within [min_mz, precursor_mz + max_mz_margin].
    prec_safe = torch.nan_to_num(
        precursor_mz.to(torch.float64), nan=0.0, posinf=1.0e6, neginf=0.0
    ).clamp(min=0.0)
    mz_hi = prec_safe + float(max_mz_margin)
    valid_mask &= (exact_mzs >= float(min_mz)) & (exact_mzs <= mz_hi[:, None, None, None])

    # Constraint (iv): neutral composition RDBE >= -1.0 (bypassed only for adduct-ion slot).
    bh = basis_heavy_counts.to(torch.float64)
    c_si = bh[:, :, 0] + bh[:, :, 10]
    hal = bh[:, :, 5] + bh[:, :, 6] + bh[:, :, 7] + bh[:, :, 8]
    tri = bh[:, :, 1] + bh[:, :, 3] + bh[:, :, 9]
    rdbe = (
        c_si.unsqueeze(-1)
        - 0.5 * (h_frag.to(torch.float64) + hal.unsqueeze(-1))
        + 0.5 * tri.unsqueeze(-1)
        + 1.0
    )
    rdbe_ok = (rdbe >= -1.0) | basis_is_adduct_ion.unsqueeze(-1)
    valid_mask &= rdbe_ok.unsqueeze(-1)

    exact_mzs = torch.where(valid_mask, exact_mzs, 0.0)
    return BatchedIonGrid(exact_mzs=exact_mzs, valid_mask=valid_mask, ion_counts=ion_counts)


class _ForwardTransformerLayer(nn.Module):
    """AdaLN-Zero conditioned slot self-attention block with QK-Norm and SwiGLU."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1024,
        adaln_rank: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads

        self.norm1 = FP32LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = FP32LayerNorm(d_model, elementwise_affine=False)
        self.adaln = BottleneckAdaLNZero(d_model, d_model, rank=adaln_rank)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,
        cond_e: torch.Tensor,
        basis_valid: torch.Tensor,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln(cond_e)

        h_mod = modulate(self.norm1(h), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
        c_cnt, k_cnt, _ = h_mod.shape
        qkv = self.qkv_proj(h_mod).view(c_cnt, k_cnt, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(~basis_valid[:, None, None, :], mask_fill_value(logits.dtype))
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            attn = self.attn_drop(F.softmax(logits.float(), dim=-1))

        ctx = torch.matmul(attn.to(dtype=v.dtype), v)
        ctx = ctx.transpose(1, 2).contiguous().view(c_cnt, k_cnt, self.d_model)
        h = h + self.res_drop(gate_msa.unsqueeze(1) * self.out_proj(ctx))
        h = torch.where(basis_valid.unsqueeze(-1), h, 0.0)

        ff_in = modulate(self.norm2(h), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
        h = h + self.res_drop(gate_mlp.unsqueeze(1) * self.ffn(ff_in))
        return torch.where(basis_valid.unsqueeze(-1), h, 0.0)


def _select_merged_ce_energies(
    ce_vals_row: torch.Tensor,
    ce_mask_row: torch.Tensor,
) -> torch.Tensor:
    valid_e = torch.sort(ce_vals_row[ce_mask_row].float()).values
    n_e = int(valid_e.numel())
    if n_e <= 4:
        return valid_e
    q33 = int(round((n_e - 1) / 3.0))
    q67 = int(round((2 * (n_e - 1)) / 3.0))
    idxs = torch.tensor([0, q33, q67, n_e - 1], dtype=torch.int64, device=valid_e.device)
    return valid_e[idxs]


class SubformulaForwardSimulator(nn.Module):
    """Rep-anchored H(G) forward fragmentation simulator F_phi(G, c_s) with merged-CE mix."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.min_mz = float(cfg.fwd_min_mz)
        self.max_mz_margin = float(cfg.fwd_max_mz_margin)

        self.meta_mlp = nn.Sequential(
            nn.Linear(SLOT_META_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        self.slot_fuse = nn.Sequential(
            nn.Linear(3 * cfg.d_model + 128, cfg.d_model),
            nn.GELU(),
            FP32LayerNorm(cfg.d_model),
        )
        self.layers = nn.ModuleList(
            [
                _ForwardTransformerLayer(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff_fwd,
                    adaln_rank=cfg.adaln_rank_fwd,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_fwd_layers)
            ]
        )
        self.out_norm = FP32LayerNorm(cfg.d_model)
        self.intensity_head = nn.Linear(cfg.d_model, NUM_DELTA_H * 2)
        self.presence_head = nn.Linear(cfg.d_model, NUM_DELTA_H * 2)

        self.sink_head = nn.Sequential(
            nn.Linear(2 * cfg.d_model, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.merged_ce_weight_mlp = nn.Sequential(
            nn.Linear(2 * cfg.d_model, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        last_ce = self.merged_ce_weight_mlp[-1]
        assert isinstance(last_ce, nn.Linear)
        nn.init.zeros_(last_ce.weight)
        nn.init.zeros_(last_ce.bias)

    def encode_molecule_slots(
        self,
        v_a: torch.Tensor,
        e_ab: torch.Tensor,
        z_graph: torch.Tensor,
        node_mask: torch.Tensor,
        bond_mask: torch.Tensor,
        basis_atom_masks: torch.Tensor,
        basis_bond_masks: torch.Tensor,
        basis_rep_valid: torch.Tensor,
        basis_slot_meta: torch.Tensor,
        basis_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Pool retained atoms and cleaved boundary bonds into initial [G, K, d] slots."""
        g_cnt, k_cnt, _, _ = basis_atom_masks.shape
        rep_m = basis_rep_valid & basis_valid.unsqueeze(-1)
        rep_cnt = rep_m.sum(dim=-1).clamp(min=1).to(dtype=v_a.dtype)

        atom_m = basis_atom_masks & rep_m.unsqueeze(-1) & node_mask[:, None, None, :]
        atom_w = atom_m.to(dtype=v_a.dtype).sum(dim=2) / rep_cnt.unsqueeze(-1)
        v_pool = torch.bmm(atom_w, v_a)

        if e_ab.shape[1] > 0:
            bond_m = basis_bond_masks & rep_m.unsqueeze(-1) & bond_mask[:, None, None, :]
            bond_w = bond_m.to(dtype=e_ab.dtype).sum(dim=2) / rep_cnt.unsqueeze(-1)
            e_pool = torch.bmm(bond_w, e_ab)
        else:
            e_pool = v_pool.new_zeros((g_cnt, k_cnt, self.d_model))

        meta_safe = torch.where(
            basis_valid.unsqueeze(-1),
            torch.nan_to_num(basis_slot_meta.float(), nan=0.0, posinf=0.0, neginf=0.0),
            0.0,
        ).to(dtype=v_a.dtype)
        meta_emb = self.meta_mlp(meta_safe)
        z_exp = z_graph.to(dtype=v_a.dtype).unsqueeze(1).expand(-1, k_cnt, -1)
        slot_h0 = self.slot_fuse(torch.cat([v_pool, e_pool, z_exp, meta_emb], dim=-1))
        return torch.where(basis_valid.unsqueeze(-1), slot_h0, 0.0)

    def _run_forward_head(
        self,
        slot_h0: torch.Tensor,
        cond_e: torch.Tensor,
        z_graph: torch.Tensor,
        basis_valid: torch.Tensor,
        ion_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_cnt, k_cnt, _ = slot_h0.shape
        h = slot_h0
        for layer in self.layers:
            h = layer(h, cond_e, basis_valid)

        h = torch.where(basis_valid.unsqueeze(-1), self.out_norm(h), 0.0)
        alpha = self.intensity_head(h).view(c_cnt, k_cnt, NUM_DELTA_H, 2)
        beta = self.presence_head(h).view(c_cnt, k_cnt, NUM_DELTA_H, 2)
        beta = torch.where(ion_valid, beta.float(), 0.0)

        cond_pair = torch.cat([z_graph.to(dtype=cond_e.dtype), cond_e], dim=-1)
        alpha_unexp = self.sink_head(cond_pair)

        valid_flat = ion_valid.view(c_cnt, -1)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            alpha_masked = torch.where(
                valid_flat,
                alpha.reshape(c_cnt, -1).float(),
                float("-inf"),
            )
            logits_all = torch.cat([alpha_masked, alpha_unexp.float()], dim=-1)
            probs_all = F.softmax(logits_all, dim=-1)

        p_cell = probs_all[:, :-1].view(c_cnt, k_cnt, NUM_DELTA_H, 2)
        p_unexp = probs_all[:, -1:]
        return p_cell, p_unexp, beta

    def forward(
        self,
        v_a: torch.Tensor,
        e_ab: torch.Tensor,
        z_graph: torch.Tensor,
        node_mask: torch.Tensor,
        bond_mask: torch.Tensor,
        basis_atom_masks: torch.Tensor,
        basis_bond_masks: torch.Tensor,
        basis_rep_valid: torch.Tensor,
        basis_slot_meta: torch.Tensor,
        basis_valid: torch.Tensor,
        parent_heavy_counts: torch.Tensor,
        parent_h_count: torch.Tensor,
        basis_heavy_counts: torch.Tensor,
        basis_h_anchor: torch.Tensor,
        basis_heavy_mass: torch.Tensor,
        basis_tier: torch.Tensor,
        basis_nl_id: torch.Tensor,
        basis_is_adduct_ion: torch.Tensor,
        spec_to_mol: torch.Tensor,
        cond_e: torch.Tensor,
        cond_adduct: torch.Tensor,
        cond_pol: torch.Tensor,
        cond_inst: torch.Tensor,
        ce_values: torch.Tensor,
        ce_mask: torch.Tensor,
        ce_flags: torch.Tensor,
        base_peak_feats: torch.Tensor,
        precursor_mz: torch.Tensor,
        condition_encoder: ConditionEncoder | None = None,
    ) -> ForwardSimOutput:
        """Simulate physics-masked subformula spectra with single- and merged-CE fusion."""
        slot_h0_mol = self.encode_molecule_slots(
            v_a=v_a,
            e_ab=e_ab,
            z_graph=z_graph,
            node_mask=node_mask,
            bond_mask=bond_mask,
            basis_atom_masks=basis_atom_masks,
            basis_bond_masks=basis_bond_masks,
            basis_rep_valid=basis_rep_valid,
            basis_slot_meta=basis_slot_meta,
            basis_valid=basis_valid,
        )

        idx_m = spec_to_mol.clamp(0, max(v_a.shape[0] - 1, 0))
        slot_h0_c = slot_h0_mol[idx_m]
        z_graph_c = z_graph[idx_m]
        basis_valid_c = basis_valid[idx_m]

        ion_grid = compute_batched_ion_grid(
            parent_heavy_counts=parent_heavy_counts[idx_m],
            parent_h_count=parent_h_count[idx_m],
            basis_heavy_counts=basis_heavy_counts[idx_m],
            basis_h_anchor=basis_h_anchor[idx_m],
            basis_heavy_mass=basis_heavy_mass[idx_m],
            basis_tier=basis_tier[idx_m],
            basis_nl_id=basis_nl_id[idx_m],
            basis_is_adduct_ion=basis_is_adduct_ion[idx_m],
            basis_valid=basis_valid_c,
            cond_adduct=cond_adduct,
            cond_pol=cond_pol,
            precursor_mz=precursor_mz,
            min_mz=self.min_mz,
            max_mz_margin=self.max_mz_margin,
        )

        c_cnt, k_cnt = basis_valid_c.shape
        device = slot_h0_c.device
        flags_clean = torch.nan_to_num(ce_flags.float(), nan=0.0, posinf=0.0, neginf=0.0)
        is_merged = (flags_clean[:, 0] > 0.5) & (ce_mask.sum(dim=-1) >= 2)
        if condition_encoder is None:
            is_merged = torch.zeros_like(is_merged)

        merged_idxs = torch.nonzero(is_merged, as_tuple=False).flatten()
        single_idxs = torch.nonzero(~is_merged, as_tuple=False).flatten()

        p_cell_out = torch.zeros((c_cnt, k_cnt, NUM_DELTA_H, 2), dtype=torch.float32, device=device)
        p_unexp_out = torch.zeros((c_cnt, 1), dtype=torch.float32, device=device)
        beta_out = torch.zeros((c_cnt, k_cnt, NUM_DELTA_H, 2), dtype=torch.float32, device=device)

        if single_idxs.numel() > 0:
            pc_s, pu_s, b_s = self._run_forward_head(
                slot_h0=slot_h0_c[single_idxs],
                cond_e=cond_e[single_idxs],
                z_graph=z_graph_c[single_idxs],
                basis_valid=basis_valid_c[single_idxs],
                ion_valid=ion_grid.valid_mask[single_idxs],
            )
            p_cell_out = p_cell_out.index_add(0, single_idxs, pc_s)
            p_unexp_out = p_unexp_out.index_add(0, single_idxs, pu_s)
            beta_out = beta_out.index_add(0, single_idxs, b_s)

        if merged_idxs.numel() > 0 and condition_encoder is not None:
            sub_spec_indices: list[torch.Tensor] = []
            sub_energies: list[torch.Tensor] = []
            group_slices: list[tuple[int, int]] = []
            cursor = 0
            for r_t in merged_idxs.tolist():
                es = _select_merged_ce_energies(ce_values[r_t], ce_mask[r_t])
                m_cnt = int(es.numel())
                sub_spec_indices.append(
                    torch.full((m_cnt,), int(r_t), dtype=torch.int64, device=device)
                )
                sub_energies.append(es)
                group_slices.append((cursor, cursor + m_cnt))
                cursor += m_cnt

            sub_parent_idx = torch.cat(sub_spec_indices, dim=0)
            es_cat = torch.cat(sub_energies, dim=0)
            n_sub = int(sub_parent_idx.numel())
            m_ce = ce_values.shape[1]

            sub_ce_vals = torch.zeros((n_sub, m_ce), dtype=torch.float32, device=device)
            sub_ce_vals[:, 0] = es_cat
            sub_ce_mask = torch.zeros((n_sub, m_ce), dtype=torch.bool, device=device)
            sub_ce_mask[:, 0] = True
            sub_ce_flags = torch.zeros((n_sub, 3), dtype=torch.float32, device=device)
            sub_ce_flags[:, 2] = flags_clean[sub_parent_idx, 2]

            cond_e_sub = condition_encoder(
                cond_adduct=cond_adduct[sub_parent_idx],
                cond_pol=cond_pol[sub_parent_idx],
                cond_inst=cond_inst[sub_parent_idx],
                ce_values=sub_ce_vals,
                ce_mask=sub_ce_mask,
                ce_flags=sub_ce_flags,
                base_peak_feats=base_peak_feats[sub_parent_idx],
                precursor_mz=precursor_mz[sub_parent_idx],
            )
            pc_sub, pu_sub, b_sub = self._run_forward_head(
                slot_h0=slot_h0_c[sub_parent_idx],
                cond_e=cond_e_sub,
                z_graph=z_graph_c[sub_parent_idx],
                basis_valid=basis_valid_c[sub_parent_idx],
                ion_valid=ion_grid.valid_mask[sub_parent_idx],
            )
            w_logits = self.merged_ce_weight_mlp(
                torch.cat([z_graph_c[sub_parent_idx].to(dtype=cond_e_sub.dtype), cond_e_sub], -1)
            ).squeeze(-1).float()

            merged_pc: list[torch.Tensor] = []
            merged_pu: list[torch.Tensor] = []
            merged_beta: list[torch.Tensor] = []
            for start, end in group_slices:
                omega = F.softmax(w_logits[start:end], dim=0)
                merged_pc.append((omega[:, None, None, None] * pc_sub[start:end]).sum(dim=0))
                merged_pu.append((omega[:, None] * pu_sub[start:end]).sum(dim=0))
                p_pres_m = (
                    omega[:, None, None, None] * torch.sigmoid(b_sub[start:end].float())
                ).sum(dim=0)
                merged_beta.append(torch.logit(p_pres_m.clamp(1.0e-6, 1.0 - 1.0e-6)))

            p_cell_out = p_cell_out.index_add(0, merged_idxs, torch.stack(merged_pc, dim=0))
            p_unexp_out = p_unexp_out.index_add(0, merged_idxs, torch.stack(merged_pu, dim=0))
            beta_out = beta_out.index_add(0, merged_idxs, torch.stack(merged_beta, dim=0))

        return ForwardSimOutput(
            p_cell=p_cell_out,
            p_unexp=p_unexp_out,
            beta=beta_out,
            ion_grid=ion_grid,
        )


def renormalize_physical_probs(p_cell: torch.Tensor) -> torch.Tensor:
    """Drop p_unexp and renormalize physical ion probabilities to sum to 1.0 per spectrum."""
    p_fp32 = p_cell.float().clamp(min=0.0)
    total = p_fp32.sum(dim=(1, 2, 3), keepdim=True)
    return torch.where(total > 0.0, p_fp32 / total.clamp(min=1.0e-12), 0.0)


def _pack_formula_keys(spec_idx: torch.Tensor, ion_counts: torch.Tensor) -> torch.Tensor:
    shifted = ion_counts.to(torch.int64) + 2048
    k1 = torch.zeros_like(spec_idx)
    k2 = torch.zeros_like(spec_idx)
    k3 = torch.zeros_like(spec_idx)
    for j in range(5):
        k1 = (k1 << 12) | shifted[:, j]
    for j in range(5, 10):
        k2 = (k2 << 12) | shifted[:, j]
    for j in range(10, 14):
        k3 = (k3 << 12) | shifted[:, j]
    return torch.stack([spec_idx, k1, k2, k3], dim=-1)


def _safe_shannon_entropy(p: torch.Tensor) -> torch.Tensor:
    p_safe = p.clamp(min=1.0e-12)
    return -torch.where(p > 1.0e-12, p * torch.log(p_safe), 0.0).sum(dim=-1)


def compute_forward_loss(
    p_cell: torch.Tensor,
    p_unexp: torch.Tensor,
    beta: torch.Tensor,
    ion_grid: BatchedIonGrid,
    target_mzs: torch.Tensor,
    target_probs: torch.Tensor,
    target_valid_mask: torch.Tensor,
    quality_weight: torch.Tensor,
    match_ppm: float = 15.0,
    match_min_da: float = 0.003,
    cov_gate: float = 0.25,
    eps: float = 1.0e-5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute collision-marginalized fp32 Forward loss (L_ent, L_cos, L_pres) and metrics."""
    device = p_cell.device
    c_cnt, n_t = target_mzs.shape

    tmz = torch.where(
        target_valid_mask,
        torch.nan_to_num(target_mzs.float(), nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
    ).clamp(min=0.0)
    tprob = torch.where(
        target_valid_mask,
        torch.nan_to_num(target_probs.float(), nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
    ).clamp(min=0.0)
    t_sum = tprob.sum(dim=-1, keepdim=True)
    y_obs = torch.where(t_sum > 0.0, tprob / t_sum.clamp(min=1.0e-12), 0.0)
    w_qual = torch.nan_to_num(
        quality_weight.float(), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(min=0.0)

    coords = torch.nonzero(ion_grid.valid_mask, as_tuple=False)
    if coords.shape[0] == 0 or c_cnt == 0:
        zero = (p_cell.float().sum() + p_unexp.float().sum() + beta.float().sum()) * 0.0
        z_stat = torch.zeros((), dtype=torch.float32, device=device)
        return zero, {
            "fwd_ent": z_stat,
            "fwd_cos": z_stat,
            "fwd_pres": z_stat,
            "fwd_rho_cov": z_stat,
            "fwd_gate_frac": z_stat,
        }

    spec_val = coords[:, 0]
    cnt_val = ion_grid.ion_counts[ion_grid.valid_mask]
    p_val = p_cell[ion_grid.valid_mask].float()
    b_val = beta[ion_grid.valid_mask].float()
    mz_val = ion_grid.exact_mzs[ion_grid.valid_mask]

    keys = _pack_formula_keys(spec_val, cnt_val)
    uniq_keys, inv_idx = torch.unique(keys, sorted=True, return_inverse=True, dim=0)
    n_uniq = uniq_keys.shape[0]
    uniq_spec = uniq_keys[:, 0]

    p_uniq = torch.zeros((n_uniq,), dtype=torch.float32, device=device).scatter_add(
        0, inv_idx, p_val
    )
    log_not_b = F.logsigmoid(-b_val)
    sum_log_not_b = torch.zeros((n_uniq,), dtype=torch.float32, device=device).scatter_add(
        0, inv_idx, log_not_b
    )
    b_uniq = (-torch.expm1(sum_log_not_b.clamp(max=0.0))).clamp(1.0e-6, 1.0 - 1.0e-6)
    logit_b_uniq = torch.logit(b_uniq)
    mz_uniq = torch.zeros((n_uniq,), dtype=torch.float64, device=device).scatter(
        0, inv_idx, mz_val
    )

    best_j = torch.zeros((n_uniq,), dtype=torch.int64, device=device)
    is_matched = torch.zeros((n_uniq,), dtype=torch.bool, device=device)
    tmz_f64 = tmz.to(torch.float64)
    chunk_size = 32768
    for start in range(0, n_uniq, chunk_size):
        end = min(start + chunk_size, n_uniq)
        sp_c = uniq_spec[start:end]
        obs_mz_c = tmz_f64[sp_c]
        obs_val_c = target_valid_mask[sp_c]
        tols_c = torch.clamp(obs_mz_c * (match_ppm * 1.0e-6), min=match_min_da)
        diffs_c = torch.abs(mz_uniq[start:end].unsqueeze(1) - obs_mz_c)
        diffs_m = torch.where(obs_val_c & (diffs_c <= tols_c), diffs_c, float("inf"))
        b_diff, b_idx = diffs_m.min(dim=1)
        best_j[start:end] = b_idx
        is_matched[start:end] = torch.isfinite(b_diff)

    flat_idx = uniq_spec[is_matched] * n_t + best_j[is_matched]
    p_obs_hat = torch.zeros((c_cnt * n_t,), dtype=torch.float32, device=device).scatter_add(
        0, flat_idx, p_uniq[is_matched]
    ).view(c_cnt, n_t)
    matched_cnt = torch.zeros((c_cnt * n_t,), dtype=torch.int64, device=device).scatter_add(
        0, flat_idx, torch.ones_like(flat_idx)
    ).view(c_cnt, n_t)
    covered_peak = target_valid_mask & (matched_cnt > 0)

    p_miss = torch.zeros((c_cnt,), dtype=torch.float32, device=device).scatter_add(
        0, uniq_spec[~is_matched], p_uniq[~is_matched]
    )

    rho_cov = torch.where(covered_peak, y_obs, 0.0).sum(dim=-1)
    y_obs_cov = torch.where(covered_peak, y_obs, 0.0)
    y_unexp = (1.0 - rho_cov).clamp(min=0.0)

    q_hat = torch.cat([p_obs_hat, p_miss.unsqueeze(-1), p_unexp.float()], dim=-1)
    y_full = torch.cat(
        [y_obs_cov, torch.zeros_like(p_miss).unsqueeze(-1), y_unexp.unsqueeze(-1)],
        dim=-1,
    )

    w_obs = torch.clamp(
        0.25 + 0.25 * _safe_shannon_entropy(y_obs.detach()),
        min=0.25,
        max=1.0,
    ).detach()
    w_exp = w_obs.unsqueeze(-1)
    eps_pow = eps ** w_exp
    q_pow = torch.clamp((q_hat + eps).pow(w_exp) - eps_pow, min=0.0)
    y_pow = torch.clamp((y_full + eps).pow(w_exp) - eps_pow, min=0.0)

    q_tilde = q_pow / q_pow.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
    y_tilde = y_pow / y_pow.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
    mix = 0.5 * (q_tilde + y_tilde)
    jsd_2 = (
        2.0 * _safe_shannon_entropy(mix)
        - _safe_shannon_entropy(q_tilde)
        - _safe_shannon_entropy(y_tilde)
    ).clamp(min=0.0)
    l_ent = (jsd_2 / math.log(4.0)).clamp(0.0, 1.0)

    valid_f = target_valid_mask.float()
    num_c = (
        torch.sqrt((p_obs_hat + eps).clamp(min=eps))
        * torch.sqrt((y_obs + eps).clamp(min=eps))
        * valid_f
    ).sum(dim=-1)
    den_q = torch.sqrt(((p_obs_hat + eps) * valid_f).sum(dim=-1) + p_miss + eps)
    den_y = torch.sqrt(((y_obs + eps) * valid_f).sum(dim=-1) + eps)
    l_cos = (1.0 - num_c / (den_q * den_y).clamp(min=1.0e-12)).clamp(0.0, 1.0)

    # Presence FocalBCE (gamma=2.0, alpha_pos=0.75) evaluated on all unique ion formulas.
    y_matched_f = torch.zeros((n_uniq,), dtype=torch.float32, device=device)
    y_matched_f[is_matched] = y_obs[uniq_spec[is_matched], best_j[is_matched]]
    pres_target = (y_matched_f > 0.005).float()
    prob_b = torch.sigmoid(logit_b_uniq)
    pt = torch.where(pres_target > 0.5, prob_b, 1.0 - prob_b)
    alpha_t = torch.where(pres_target > 0.5, 0.75, 0.25)
    bce_f = F.binary_cross_entropy_with_logits(logit_b_uniq, pres_target, reduction="none")
    focal_f = alpha_t * ((1.0 - pt) ** 2.0) * bce_f

    focal_sum_c = torch.zeros((c_cnt,), dtype=torch.float32, device=device).scatter_add(
        0, uniq_spec, focal_f
    )
    pos_cnt_c = torch.zeros((c_cnt,), dtype=torch.float32, device=device).scatter_add(
        0, uniq_spec, pres_target
    )
    l_pres = focal_sum_c / pos_cnt_c.clamp(min=1.0)

    active = (rho_cov >= cov_gate).float() * w_qual
    denom = active.sum().clamp(min=1.0)
    per_spec_loss = 1.0 * l_ent + 0.5 * l_cos + 0.2 * l_pres
    loss_fwd = (active * per_spec_loss).sum() / denom

    with torch.no_grad():
        stat_den = active.sum().clamp(min=1.0)
        m_dict = {
            "fwd_ent": (active * l_ent).sum() / stat_den,
            "fwd_cos": (active * l_cos).sum() / stat_den,
            "fwd_pres": (active * l_pres).sum() / stat_den,
            "fwd_rho_cov": (w_qual * rho_cov).sum() / w_qual.sum().clamp(min=1.0),
            "fwd_gate_frac": (rho_cov >= cov_gate).float().mean(),
        }
    return loss_fwd, m_dict
