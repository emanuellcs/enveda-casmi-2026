"""Numba bitset graph-cut subformula basis H(G) and physics-masked ion grid."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numba as nb
import numpy as np
from rdkit import Chem

from specworld.chemistry.adducts import ATOMIC_MASSES, AdductSpec, get_adduct_spec
from specworld.chemistry.graph_features import canonicalize_mol_ordered

HEAVY_ELEMENTS: tuple[str, ...] = (
    "C",
    "N",
    "O",
    "P",
    "S",
    "F",
    "Cl",
    "Br",
    "I",
    "B",
    "Si",
)
NUM_HEAVY_ELEMENTS: int = len(HEAVY_ELEMENTS)
_ELEM_TO_IDX: dict[str, int] = {elem: idx for idx, elem in enumerate(HEAVY_ELEMENTS)}
_HEAVY_MASS_ARR: np.ndarray = np.array(
    [ATOMIC_MASSES[elem] for elem in HEAVY_ELEMENTS],
    dtype=np.float64,
)

DELTA_H_VALUES: np.ndarray = np.arange(-6, 7, dtype=np.int16)
NUM_DELTA_H: int = int(DELTA_H_VALUES.size)
MAX_REPS_PER_SLOT: int = 4
SLOT_META_DIM: int = 24
MAX_ATOMS_BITSET: int = 128
DEFAULT_K_MAX_TRAIN: int = 512
DEFAULT_K_MAX_INFER: int = 768

# Total element vector inside IonGrid: 11 HEAVY_ELEMENTS + H(11), Na(12), K(13).
_GRID_H_IDX = 11
_GRID_NA_IDX = 12
_GRID_K_IDX = 13
_NUM_GRID_ELEMS = 14


@dataclass(frozen=True)
class NeutralLossSpec:
    """Specification for a curated closed-shell neutral loss."""

    nl_id: int
    name: str
    heavy_delta: tuple[int, ...]
    h_delta: int
    tier3_enabled: bool


def _nl_vec(counts: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(int(counts.get(elem, 0)) for elem in HEAVY_ELEMENTS)


NEUTRAL_LOSSES: tuple[NeutralLossSpec, ...] = (
    NeutralLossSpec(0, "NONE", _nl_vec({}), 0, False),
    NeutralLossSpec(1, "H2O", _nl_vec({"O": 1}), 2, True),
    NeutralLossSpec(2, "2H2O", _nl_vec({"O": 2}), 4, True),
    NeutralLossSpec(3, "3H2O", _nl_vec({"O": 3}), 6, True),
    NeutralLossSpec(4, "NH3", _nl_vec({"N": 1}), 3, True),
    NeutralLossSpec(5, "CO", _nl_vec({"C": 1, "O": 1}), 0, True),
    NeutralLossSpec(6, "CO2", _nl_vec({"C": 1, "O": 2}), 0, True),
    NeutralLossSpec(7, "2CO2", _nl_vec({"C": 2, "O": 4}), 0, False),
    NeutralLossSpec(8, "C2H2O", _nl_vec({"C": 2, "O": 1}), 2, True),
    NeutralLossSpec(9, "CH2O", _nl_vec({"C": 1, "O": 1}), 2, False),
    NeutralLossSpec(10, "CH4O", _nl_vec({"C": 1, "O": 1}), 4, False),
    NeutralLossSpec(11, "C2H4", _nl_vec({"C": 2}), 4, False),
    NeutralLossSpec(12, "SO3", _nl_vec({"O": 3, "S": 1}), 0, False),
    NeutralLossSpec(13, "HPO3", _nl_vec({"O": 3, "P": 1}), 1, False),
    NeutralLossSpec(14, "H3PO4", _nl_vec({"O": 4, "P": 1}), 3, False),
    NeutralLossSpec(15, "H2SO4", _nl_vec({"O": 4, "S": 1}), 2, False),
    NeutralLossSpec(16, "HCl", _nl_vec({"Cl": 1}), 1, False),
    NeutralLossSpec(17, "HF", _nl_vec({"F": 1}), 1, False),
    NeutralLossSpec(18, "HBr", _nl_vec({"Br": 1}), 1, False),
    NeutralLossSpec(19, "CH2O2", _nl_vec({"C": 1, "O": 2}), 2, False),
    NeutralLossSpec(20, "C2H4O2", _nl_vec({"C": 2, "O": 2}), 4, False),
)

_NL_HEAVY_MAT: np.ndarray = np.array(
    [spec.heavy_delta for spec in NEUTRAL_LOSSES],
    dtype=np.int16,
)
_NL_H_ARR: np.ndarray = np.array([spec.h_delta for spec in NEUTRAL_LOSSES], dtype=np.int16)
TIER3_LOSS_IDS: np.ndarray = np.array(
    [spec.nl_id for spec in NEUTRAL_LOSSES if spec.tier3_enabled],
    dtype=np.int16,
)

@dataclass(frozen=True)
class SubformulaBasis:
    """Graph-induced heavy-atom subformula basis H(G) for one 2D molecule."""

    num_slots: int
    num_atoms: int
    num_bonds: int
    parent_heavy_counts: np.ndarray
    parent_h_count: int
    slot_heavy_counts: np.ndarray
    slot_h_anchor: np.ndarray
    slot_heavy_mass: np.ndarray
    slot_tier: np.ndarray
    slot_num_cuts: np.ndarray
    slot_nl_id: np.ndarray
    slot_multiplicity: np.ndarray
    slot_is_adduct_ion: np.ndarray
    basis_atom_masks: np.ndarray
    basis_bond_masks: np.ndarray
    basis_rep_valid: np.ndarray
    basis_slot_meta: np.ndarray


@dataclass(frozen=True)
class IonGrid:
    """Physics-masked exact ion mass grid and formula-collision grouping."""

    exact_mzs: np.ndarray
    valid_mask: np.ndarray
    ion_formula_ids: np.ndarray
    num_unique_ion_formulas: int
    precursor_mz: float


@nb.njit(inline="always")
def _splitmix64(x: np.uint64) -> np.uint64:
    z = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z


@nb.njit(inline="always")
def _popcount64(x: np.uint64) -> int:
    v = np.uint64(x)
    v = v - ((v >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + (
        (v >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    v = v * np.uint64(0x0101010101010101)
    return int(v >> np.uint64(56))


@nb.njit(inline="always")
def _popcount128(lo: np.uint64, hi: np.uint64) -> int:
    return _popcount64(lo) + _popcount64(hi)


@nb.njit(inline="always")
def _set_atom_bit(lo: np.uint64, hi: np.uint64, idx: int) -> tuple[np.uint64, np.uint64]:
    if idx < 64:
        return lo | (np.uint64(1) << np.uint64(idx)), hi
    return lo, hi | (np.uint64(1) << np.uint64(idx - 64))


@nb.njit(inline="always")
def _test_atom_bit(lo: np.uint64, hi: np.uint64, idx: int) -> bool:
    if idx < 64:
        return ((lo >> np.uint64(idx)) & np.uint64(1)) != np.uint64(0)
    return ((hi >> np.uint64(idx - 64)) & np.uint64(1)) != np.uint64(0)


@nb.njit
def _bfs_cut_pair(
    n_atoms: int,
    deg: np.ndarray,
    nbr_atom: np.ndarray,
    nbr_edge: np.ndarray,
    start_node: int,
    target_node: int,
    skip_e1: int,
    skip_e2: int,
    comp_lo: np.uint64,
    comp_hi: np.uint64,
) -> tuple[bool, np.uint64, np.uint64, np.uint64, np.uint64]:
    vis_lo = np.uint64(0)
    vis_hi = np.uint64(0)
    queue = np.empty(n_atoms, dtype=np.int32)
    q_head = 0
    q_tail = 1
    queue[0] = start_node
    vis_lo, vis_hi = _set_atom_bit(vis_lo, vis_hi, start_node)

    while q_head < q_tail:
        curr = int(queue[q_head])
        q_head += 1
        d_c = int(deg[curr])
        for k in range(d_c):
            e_idx = int(nbr_edge[curr, k])
            if e_idx != skip_e1 and e_idx != skip_e2:
                nxt = int(nbr_atom[curr, k])
                if nxt == target_node:
                    return False, np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0)
                if not _test_atom_bit(vis_lo, vis_hi, nxt):
                    vis_lo, vis_hi = _set_atom_bit(vis_lo, vis_hi, nxt)
                    queue[q_tail] = nxt
                    q_tail += 1

    other_lo = comp_lo ^ vis_lo
    other_hi = comp_hi ^ vis_hi
    if (other_lo | other_hi) == np.uint64(0):
        return False, np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0)
    return True, vis_lo, vis_hi, other_lo, other_hi


@nb.njit(inline="always")
def _count_subgraphs_and_pack_keys(
    lo: np.uint64,
    hi: np.uint64,
    atom_elem: np.ndarray,
    atom_h: np.ndarray,
    n_atoms: int,
    nl_heavy_row: np.ndarray,
    nl_h_val: int,
    nl_id: int,
    is_adduct_ion: int,
    out_heavy: np.ndarray,
) -> tuple[bool, int, int, np.uint64, np.uint64]:
    for e in range(NUM_HEAVY_ELEMENTS):
        out_heavy[e] = 0
    h_sum = 0
    total_heavy = 0
    for i in range(n_atoms):
        if _test_atom_bit(lo, hi, i):
            e_idx = int(atom_elem[i])
            out_heavy[e_idx] += 1
            h_sum += int(atom_h[i])
            total_heavy += 1

    if nl_id > 0:
        for e in range(NUM_HEAVY_ELEMENTS):
            val = int(out_heavy[e]) - int(nl_heavy_row[e])
            if val < 0:
                return False, 0, 0, np.uint64(0), np.uint64(0)
            out_heavy[e] = val
            total_heavy -= int(nl_heavy_row[e])
        h_sum -= nl_h_val
        if h_sum < 0 or total_heavy < 1:
            return False, 0, 0, np.uint64(0), np.uint64(0)
    elif is_adduct_ion == 0 and total_heavy < 1:
        return False, 0, 0, np.uint64(0), np.uint64(0)

    hk_lo = np.uint64(0)
    for e in range(8):
        hk_lo |= np.uint64(out_heavy[e]) << np.uint64(8 * e)
    hk_hi = (
        np.uint64(out_heavy[8])
        | (np.uint64(out_heavy[9]) << np.uint64(8))
        | (np.uint64(out_heavy[10]) << np.uint64(16))
        | (np.uint64(nl_id) << np.uint64(24))
        | (np.uint64(is_adduct_ion) << np.uint64(32))
    )
    return True, total_heavy, h_sum, hk_hi, hk_lo


@nb.njit
def _grow_raw_buffers(
    cap: int,
    count: int,
    out_lo: np.ndarray,
    out_hi: np.ndarray,
    out_hk_lo: np.ndarray,
    out_hk_hi: np.ndarray,
    out_h: np.ndarray,
    out_total_heavy: np.ndarray,
    out_tier: np.ndarray,
    out_prio: np.ndarray,
    out_cuts: np.ndarray,
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    new_cap = cap * 2
    n_lo = np.empty(new_cap, dtype=np.uint64)
    n_hi = np.empty(new_cap, dtype=np.uint64)
    n_hk_lo = np.empty(new_cap, dtype=np.uint64)
    n_hk_hi = np.empty(new_cap, dtype=np.uint64)
    n_h = np.empty(new_cap, dtype=np.int16)
    n_thv = np.empty(new_cap, dtype=np.int16)
    n_t = np.empty(new_cap, dtype=np.int8)
    n_p = np.empty(new_cap, dtype=np.int8)
    n_c = np.empty(new_cap, dtype=np.int8)
    n_lo[:count] = out_lo[:count]
    n_hi[:count] = out_hi[:count]
    n_hk_lo[:count] = out_hk_lo[:count]
    n_hk_hi[:count] = out_hk_hi[:count]
    n_h[:count] = out_h[:count]
    n_thv[:count] = out_total_heavy[:count]
    n_t[:count] = out_tier[:count]
    n_p[:count] = out_prio[:count]
    n_c[:count] = out_cuts[:count]
    return new_cap, n_lo, n_hi, n_hk_lo, n_hk_hi, n_h, n_thv, n_t, n_p, n_c


@nb.njit
def _append_raw_entry(
    lo: np.uint64,
    hi: np.uint64,
    tier: int,
    prio: int,
    cuts: int,
    nl_id: int,
    is_add: int,
    n_atoms: int,
    atom_elem: np.ndarray,
    atom_h: np.ndarray,
    nl_heavy_mat: np.ndarray,
    nl_h_arr: np.ndarray,
    tmp_heavy: np.ndarray,
    cap: int,
    count: int,
    out_lo: np.ndarray,
    out_hi: np.ndarray,
    out_hk_lo: np.ndarray,
    out_hk_hi: np.ndarray,
    out_h: np.ndarray,
    out_total_heavy: np.ndarray,
    out_tier: np.ndarray,
    out_prio: np.ndarray,
    out_cuts: np.ndarray,
) -> tuple[
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    ok, tot_hv, h_val, hk_hi, hk_lo = _count_subgraphs_and_pack_keys(
        lo,
        hi,
        atom_elem,
        atom_h,
        n_atoms,
        nl_heavy_mat[nl_id],
        int(nl_h_arr[nl_id]),
        nl_id,
        is_add,
        tmp_heavy,
    )
    if not ok:
        return (
            cap,
            count,
            out_lo,
            out_hi,
            out_hk_lo,
            out_hk_hi,
            out_h,
            out_total_heavy,
            out_tier,
            out_prio,
            out_cuts,
        )
    if count >= cap:
        (
            cap,
            out_lo,
            out_hi,
            out_hk_lo,
            out_hk_hi,
            out_h,
            out_total_heavy,
            out_tier,
            out_prio,
            out_cuts,
        ) = _grow_raw_buffers(
            cap,
            count,
            out_lo,
            out_hi,
            out_hk_lo,
            out_hk_hi,
            out_h,
            out_total_heavy,
            out_tier,
            out_prio,
            out_cuts,
        )
    out_lo[count] = lo
    out_hi[count] = hi
    out_hk_lo[count] = hk_lo
    out_hk_hi[count] = hk_hi
    out_h[count] = h_val
    out_total_heavy[count] = tot_hv
    out_tier[count] = tier
    out_prio[count] = prio
    out_cuts[count] = cuts
    count += 1
    return (
        cap,
        count,
        out_lo,
        out_hi,
        out_hk_lo,
        out_hk_hi,
        out_h,
        out_total_heavy,
        out_tier,
        out_prio,
        out_cuts,
    )


@nb.njit(inline="always")
def _mask_cmp_gt(
    a_lo: np.uint64,
    a_hi: np.uint64,
    a_prio: int,
    a_cuts: int,
    b_lo: np.uint64,
    b_hi: np.uint64,
    b_prio: int,
    b_cuts: int,
) -> bool:
    if a_hi != b_hi:
        return bool(a_hi > b_hi)
    if a_lo != b_lo:
        return bool(a_lo > b_lo)
    if a_prio != b_prio:
        return a_prio > b_prio
    return a_cuts > b_cuts


@nb.njit
def _heapsort_mask_indices(
    lo_arr: np.ndarray,
    hi_arr: np.ndarray,
    prio_arr: np.ndarray,
    cuts_arr: np.ndarray,
) -> np.ndarray:
    n = lo_arr.shape[0]
    order = np.arange(n, dtype=np.int32)
    if n <= 1:
        return order

    for start in range(n // 2 - 1, -1, -1):
        root = start
        while True:
            child = 2 * root + 1
            if child >= n:
                break
            c_idx = int(order[child])
            if child + 1 < n:
                r_idx = int(order[child + 1])
                if _mask_cmp_gt(
                    lo_arr[r_idx],
                    hi_arr[r_idx],
                    int(prio_arr[r_idx]),
                    int(cuts_arr[r_idx]),
                    lo_arr[c_idx],
                    hi_arr[c_idx],
                    int(prio_arr[c_idx]),
                    int(cuts_arr[c_idx]),
                ):
                    child += 1
                    c_idx = r_idx
            rt_idx = int(order[root])
            if _mask_cmp_gt(
                lo_arr[c_idx],
                hi_arr[c_idx],
                int(prio_arr[c_idx]),
                int(cuts_arr[c_idx]),
                lo_arr[rt_idx],
                hi_arr[rt_idx],
                int(prio_arr[rt_idx]),
                int(cuts_arr[rt_idx]),
            ):
                order[root] = c_idx
                order[child] = rt_idx
                root = child
            else:
                break

    for end in range(n - 1, 0, -1):
        tmp = order[0]
        order[0] = order[end]
        order[end] = tmp
        root = 0
        while True:
            child = 2 * root + 1
            if child >= end:
                break
            c_idx = int(order[child])
            if child + 1 < end:
                r_idx = int(order[child + 1])
                if _mask_cmp_gt(
                    lo_arr[r_idx],
                    hi_arr[r_idx],
                    int(prio_arr[r_idx]),
                    int(cuts_arr[r_idx]),
                    lo_arr[c_idx],
                    hi_arr[c_idx],
                    int(prio_arr[c_idx]),
                    int(cuts_arr[c_idx]),
                ):
                    child += 1
                    c_idx = r_idx
            rt_idx = int(order[root])
            if _mask_cmp_gt(
                lo_arr[c_idx],
                hi_arr[c_idx],
                int(prio_arr[c_idx]),
                int(cuts_arr[c_idx]),
                lo_arr[rt_idx],
                hi_arr[rt_idx],
                int(prio_arr[rt_idx]),
                int(cuts_arr[rt_idx]),
            ):
                order[root] = c_idx
                order[child] = rt_idx
                root = child
            else:
                break
    return order


@nb.njit
def _extract_raw_subgraphs_nb(
    n_atoms: int,
    n_bonds: int,
    atom_elem: np.ndarray,
    atom_h: np.ndarray,
    bond_u: np.ndarray,
    bond_v: np.ndarray,
    deg: np.ndarray,
    nbr_atom: np.ndarray,
    nbr_edge: np.ndarray,
    nl_heavy_mat: np.ndarray,
    nl_h_arr: np.ndarray,
    tier3_loss_ids: np.ndarray,
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    cap = 4096
    out_lo = np.empty(cap, dtype=np.uint64)
    out_hi = np.empty(cap, dtype=np.uint64)
    out_hk_lo = np.empty(cap, dtype=np.uint64)
    out_hk_hi = np.empty(cap, dtype=np.uint64)
    out_h = np.empty(cap, dtype=np.int16)
    out_total_heavy = np.empty(cap, dtype=np.int16)
    out_tier = np.empty(cap, dtype=np.int8)
    out_prio = np.empty(cap, dtype=np.int8)
    out_cuts = np.empty(cap, dtype=np.int8)
    count = 0
    tmp_heavy = np.zeros(NUM_HEAVY_ELEMENTS, dtype=np.int16)

    full_lo = np.uint64(0)
    full_hi = np.uint64(0)
    for i in range(n_atoms):
        full_lo, full_hi = _set_atom_bit(full_lo, full_hi, i)

    # Tier 0: intact parent, explicit adduct-ion carrier slot, and 1/2-step parent losses.
    (
        cap,
        count,
        out_lo,
        out_hi,
        out_hk_lo,
        out_hk_hi,
        out_h,
        out_total_heavy,
        out_tier,
        out_prio,
        out_cuts,
    ) = _append_raw_entry(
        full_lo,
        full_hi,
        0,
        0,
        0,
        0,
        0,
        n_atoms,
        atom_elem,
        atom_h,
        nl_heavy_mat,
        nl_h_arr,
        tmp_heavy,
        cap,
        count,
        out_lo,
        out_hi,
        out_hk_lo,
        out_hk_hi,
        out_h,
        out_total_heavy,
        out_tier,
        out_prio,
        out_cuts,
    )
    (
        cap,
        count,
        out_lo,
        out_hi,
        out_hk_lo,
        out_hk_hi,
        out_h,
        out_total_heavy,
        out_tier,
        out_prio,
        out_cuts,
    ) = _append_raw_entry(
        np.uint64(0),
        np.uint64(0),
        0,
        0,
        0,
        0,
        1,
        n_atoms,
        atom_elem,
        atom_h,
        nl_heavy_mat,
        nl_h_arr,
        tmp_heavy,
        cap,
        count,
        out_lo,
        out_hi,
        out_hk_lo,
        out_hk_hi,
        out_h,
        out_total_heavy,
        out_tier,
        out_prio,
        out_cuts,
    )

    n_losses = nl_h_arr.shape[0]
    for nl_idx in range(1, n_losses):
        (
            cap,
            count,
            out_lo,
            out_hi,
            out_hk_lo,
            out_hk_hi,
            out_h,
            out_total_heavy,
            out_tier,
            out_prio,
            out_cuts,
        ) = _append_raw_entry(
            full_lo,
            full_hi,
            0,
            0,
            0,
            nl_idx,
            0,
            n_atoms,
            atom_elem,
            atom_h,
            nl_heavy_mat,
            nl_h_arr,
            tmp_heavy,
            cap,
            count,
            out_lo,
            out_hi,
            out_hk_lo,
            out_hk_hi,
            out_h,
            out_total_heavy,
            out_tier,
            out_prio,
            out_cuts,
        )

    if n_bonds == 0:
        return (
            count,
            out_lo[:count],
            out_hi[:count],
            out_hk_lo[:count],
            out_hk_hi[:count],
            out_h[:count],
            out_total_heavy[:count],
            out_tier[:count],
            out_prio[:count],
            out_cuts[:count],
        )

    tier0_end = count

    # Spanning forest + 128-bit cycle-space XOR signatures in O(V + E).
    visited = np.zeros(n_atoms, dtype=np.uint8)
    tin = np.zeros(n_atoms, dtype=np.int32)
    parent = np.full(n_atoms, -1, dtype=np.int32)
    parent_edge = np.full(n_atoms, -1, dtype=np.int32)
    atom_comp = np.full(n_atoms, -1, dtype=np.int32)
    order = np.empty(n_atoms, dtype=np.int32)
    order_len = 0

    acc_a = np.zeros(n_atoms, dtype=np.uint64)
    acc_b = np.zeros(n_atoms, dtype=np.uint64)
    sub_lo = np.zeros(n_atoms, dtype=np.uint64)
    sub_hi = np.zeros(n_atoms, dtype=np.uint64)

    sig_a = np.zeros(n_bonds, dtype=np.uint64)
    sig_b = np.zeros(n_bonds, dtype=np.uint64)
    edge_comp = np.zeros(n_bonds, dtype=np.int32)

    comp_lo = np.zeros(n_atoms, dtype=np.uint64)
    comp_hi = np.zeros(n_atoms, dtype=np.uint64)
    num_comps = 0
    timer = 0

    dfs_node = np.empty(n_atoms * 2 + 4, dtype=np.int32)
    dfs_edge_cursor = np.empty(n_atoms * 2 + 4, dtype=np.int32)

    for root in range(n_atoms):
        if visited[root] != 0:
            continue
        cid = num_comps
        num_comps += 1
        visited[root] = 1
        atom_comp[root] = cid
        tin[root] = timer
        timer += 1
        order[order_len] = root
        order_len += 1

        sp = 0
        dfs_node[0] = root
        dfs_edge_cursor[0] = 0
        while sp >= 0:
            u = int(dfs_node[sp])
            k = int(dfs_edge_cursor[sp])
            if k >= int(deg[u]):
                sp -= 1
                continue
            dfs_edge_cursor[sp] = k + 1
            e = int(nbr_edge[u, k])
            if e == int(parent_edge[u]):
                continue
            v = int(nbr_atom[u, k])
            if visited[v] == 0:
                visited[v] = 1
                atom_comp[v] = cid
                parent[v] = u
                parent_edge[v] = e
                edge_comp[e] = cid
                tin[v] = timer
                timer += 1
                order[order_len] = v
                order_len += 1
                sp += 1
                dfs_node[sp] = v
                dfs_edge_cursor[sp] = 0
            elif tin[v] < tin[u]:
                edge_comp[e] = cid
                ra = _splitmix64(np.uint64(e + 1))
                rb = _splitmix64(np.uint64(e + 1) ^ np.uint64(0x9E3779B97F4A7C15))
                if (ra | rb) == np.uint64(0):
                    ra = np.uint64(1)
                sig_a[e] = ra
                sig_b[e] = rb
                acc_a[u] ^= ra
                acc_b[u] ^= rb
                acc_a[v] ^= ra
                acc_b[v] ^= rb

    for idx in range(order_len - 1, -1, -1):
        u = int(order[idx])
        s_lo, s_hi = _set_atom_bit(sub_lo[u], sub_hi[u], u)
        sub_lo[u] = s_lo
        sub_hi[u] = s_hi
        cid = int(atom_comp[u])
        comp_lo[cid], comp_hi[cid] = _set_atom_bit(comp_lo[cid], comp_hi[cid], u)
        pe = int(parent_edge[u])
        if pe >= 0:
            p = int(parent[u])
            sig_a[pe] = acc_a[u]
            sig_b[pe] = acc_b[u]
            acc_a[p] ^= acc_a[u]
            acc_b[p] ^= acc_b[u]
            sub_lo[p] |= s_lo
            sub_hi[p] |= s_hi

    # Identify all Tier 1 bridges.
    bridge_edges = np.empty(n_bonds, dtype=np.int32)
    bridge_side_lo = np.empty(n_bonds, dtype=np.uint64)
    bridge_side_hi = np.empty(n_bonds, dtype=np.uint64)
    bridge_other_lo = np.empty(n_bonds, dtype=np.uint64)
    bridge_other_hi = np.empty(n_bonds, dtype=np.uint64)
    bridge_comp = np.empty(n_bonds, dtype=np.int32)
    bridge_min_sz = np.empty(n_bonds, dtype=np.int32)
    bridge_hetero = np.zeros(n_bonds, dtype=np.uint8)
    n_bridges = 0

    edge_tree_child = np.full(n_bonds, -1, dtype=np.int32)
    for v in range(n_atoms):
        pe = int(parent_edge[v])
        if pe >= 0:
            edge_tree_child[pe] = v

    for e in range(n_bonds):
        if sig_a[e] == np.uint64(0) and sig_b[e] == np.uint64(0):
            child = int(edge_tree_child[e])
            if child < 0:
                continue
            cid = int(edge_comp[e])
            s1_lo = sub_lo[child]
            s1_hi = sub_hi[child]
            s2_lo = comp_lo[cid] ^ s1_lo
            s2_hi = comp_hi[cid] ^ s1_hi
            if (s1_lo | s1_hi) == np.uint64(0) or (s2_lo | s2_hi) == np.uint64(0):
                continue

            sz1 = _popcount128(s1_lo, s1_hi)
            sz2 = _popcount128(s2_lo, s2_hi)
            bridge_edges[n_bridges] = e
            bridge_side_lo[n_bridges] = s1_lo
            bridge_side_hi[n_bridges] = s1_hi
            bridge_other_lo[n_bridges] = s2_lo
            bridge_other_hi[n_bridges] = s2_hi
            bridge_comp[n_bridges] = cid
            bridge_min_sz[n_bridges] = sz1 if sz1 <= sz2 else sz2

            eu = int(bond_u[e])
            ev = int(bond_v[e])
            if int(atom_elem[eu]) != 0 or int(atom_elem[ev]) != 0:
                bridge_hetero[n_bridges] = 1
            n_bridges += 1

            for side_idx in range(2):
                slo = s1_lo if side_idx == 0 else s2_lo
                shi = s1_hi if side_idx == 0 else s2_hi
                (
                    cap,
                    count,
                    out_lo,
                    out_hi,
                    out_hk_lo,
                    out_hk_hi,
                    out_h,
                    out_total_heavy,
                    out_tier,
                    out_prio,
                    out_cuts,
                ) = _append_raw_entry(
                    slo,
                    shi,
                    1,
                    1,
                    1,
                    0,
                    0,
                    n_atoms,
                    atom_elem,
                    atom_h,
                    nl_heavy_mat,
                    nl_h_arr,
                    tmp_heavy,
                    cap,
                    count,
                    out_lo,
                    out_hi,
                    out_hk_lo,
                    out_hk_hi,
                    out_h,
                    out_total_heavy,
                    out_tier,
                    out_prio,
                    out_cuts,
                )

    # Tier 2B: O(1) 2-bridge XOR internal fragments (bounded at 48 bridges if huge).
    b2_limit = n_bridges if n_bridges <= 48 else 48
    for i in range(b2_limit):
        cid_i = int(bridge_comp[i])
        si_lo = bridge_side_lo[i]
        si_hi = bridge_side_hi[i]
        for j in range(i + 1, b2_limit):
            if int(bridge_comp[j]) != cid_i:
                continue
            sj_lo = bridge_side_lo[j]
            sj_hi = bridge_side_hi[j]
            xor_lo = si_lo ^ sj_lo
            xor_hi = si_hi ^ sj_hi
            if (xor_lo | xor_hi) == np.uint64(0):
                continue
            inter_lo = si_lo & sj_lo
            inter_hi = si_hi & sj_hi
            if (inter_lo | inter_hi) == np.uint64(0):
                in_lo = comp_lo[cid_i] ^ (si_lo | sj_lo)
                in_hi = comp_hi[cid_i] ^ (si_hi | sj_hi)
                ex_lo = si_lo | sj_lo
                ex_hi = si_hi | sj_hi
            else:
                in_lo = xor_lo
                in_hi = xor_hi
                ex_lo = comp_lo[cid_i] ^ xor_lo
                ex_hi = comp_hi[cid_i] ^ xor_hi
            for side_idx in range(2):
                slo = in_lo if side_idx == 0 else ex_lo
                shi = in_hi if side_idx == 0 else ex_hi
                if (slo | shi) == np.uint64(0):
                    continue
                (
                    cap,
                    count,
                    out_lo,
                    out_hi,
                    out_hk_lo,
                    out_hk_hi,
                    out_h,
                    out_total_heavy,
                    out_tier,
                    out_prio,
                    out_cuts,
                ) = _append_raw_entry(
                    slo,
                    shi,
                    3,
                    2,
                    2,
                    0,
                    0,
                    n_atoms,
                    atom_elem,
                    atom_h,
                    nl_heavy_mat,
                    nl_h_arr,
                    tmp_heavy,
                    cap,
                    count,
                    out_lo,
                    out_hi,
                    out_hk_lo,
                    out_hk_hi,
                    out_h,
                    out_total_heavy,
                    out_tier,
                    out_prio,
                    out_cuts,
                )

    # Tier 2A: Verified same-block 2-edge cuts via sig(e1) == sig(e2) != 0.
    max_cut2_store = n_bonds * 4 + 16
    cut2_e1 = np.empty(max_cut2_store, dtype=np.int32)
    cut2_e2 = np.empty(max_cut2_store, dtype=np.int32)
    cut2_s1_lo = np.empty(max_cut2_store, dtype=np.uint64)
    cut2_s1_hi = np.empty(max_cut2_store, dtype=np.uint64)
    cut2_s2_lo = np.empty(max_cut2_store, dtype=np.uint64)
    cut2_s2_hi = np.empty(max_cut2_store, dtype=np.uint64)
    n_cut2 = 0

    for e1 in range(n_bonds):
        sa1 = sig_a[e1]
        sb1 = sig_b[e1]
        if (sa1 | sb1) == np.uint64(0):
            continue
        cid1 = int(edge_comp[e1])
        u1 = int(bond_u[e1])
        v1 = int(bond_v[e1])
        h1 = (int(atom_elem[u1]) != 0) or (int(atom_elem[v1]) != 0)
        for e2 in range(e1 + 1, n_bonds):
            if int(edge_comp[e2]) != cid1:
                continue
            if sig_a[e2] != sa1 or sig_b[e2] != sb1:
                continue
            ok, c1_lo, c1_hi, c2_lo, c2_hi = _bfs_cut_pair(
                n_atoms,
                deg,
                nbr_atom,
                nbr_edge,
                u1,
                v1,
                e1,
                e2,
                comp_lo[cid1],
                comp_hi[cid1],
            )
            if not ok:
                continue
            u2 = int(bond_u[e2])
            v2 = int(bond_v[e2])
            h2 = (int(atom_elem[u2]) != 0) or (int(atom_elem[v2]) != 0)
            prio_2a = 3 if (h1 or h2) else 6
            for side_idx in range(2):
                slo = c1_lo if side_idx == 0 else c2_lo
                shi = c1_hi if side_idx == 0 else c2_hi
                (
                    cap,
                    count,
                    out_lo,
                    out_hi,
                    out_hk_lo,
                    out_hk_hi,
                    out_h,
                    out_total_heavy,
                    out_tier,
                    out_prio,
                    out_cuts,
                ) = _append_raw_entry(
                    slo,
                    shi,
                    2,
                    prio_2a,
                    2,
                    0,
                    0,
                    n_atoms,
                    atom_elem,
                    atom_h,
                    nl_heavy_mat,
                    nl_h_arr,
                    tmp_heavy,
                    cap,
                    count,
                    out_lo,
                    out_hi,
                    out_hk_lo,
                    out_hk_hi,
                    out_h,
                    out_total_heavy,
                    out_tier,
                    out_prio,
                    out_cuts,
                )
            if n_cut2 < max_cut2_store:
                cut2_e1[n_cut2] = e1
                cut2_e2[n_cut2] = e2
                cut2_s1_lo[n_cut2] = c1_lo
                cut2_s1_hi[n_cut2] = c1_hi
                cut2_s2_lo[n_cut2] = c2_lo
                cut2_s2_hi[n_cut2] = c2_hi
                n_cut2 += 1

    tier2a_end = count

    # Tier 2C (1): Aglycone/core 2-cuts inside top-16 labile heteroatom bridge sides.
    if n_bridges > 0 and n_cut2 > 0:
        labile_idx = np.empty(n_bridges, dtype=np.int32)
        labile_score = np.empty(n_bridges, dtype=np.int32)
        n_lab = 0
        for bi in range(n_bridges):
            if bridge_hetero[bi] != 0 and bridge_min_sz[bi] >= 2:
                labile_idx[n_lab] = bi
                labile_score[n_lab] = -int(bridge_min_sz[bi])
                n_lab += 1
        if n_lab > 0:
            lab_order = np.argsort(labile_score[:n_lab])
            top_lab = n_lab if n_lab <= 16 else 16
            for li in range(top_lab):
                bi = int(labile_idx[int(lab_order[li])])
                b_cid = int(bridge_comp[bi])
                for side_sel in range(2):
                    if side_sel == 0:
                        s_lo = bridge_side_lo[bi]
                        s_hi = bridge_side_hi[bi]
                    else:
                        s_lo = bridge_other_lo[bi]
                        s_hi = bridge_other_hi[bi]
                    if _popcount128(s_lo, s_hi) < 6:
                        continue
                    for ci in range(n_cut2):
                        e1 = int(cut2_e1[ci])
                        if int(edge_comp[e1]) != b_cid:
                            continue
                        e2 = int(cut2_e2[ci])
                        u1, v1 = int(bond_u[e1]), int(bond_v[e1])
                        u2, v2 = int(bond_u[e2]), int(bond_v[e2])
                        in_side = (
                            _test_atom_bit(s_lo, s_hi, u1)
                            and _test_atom_bit(s_lo, s_hi, v1)
                            and _test_atom_bit(s_lo, s_hi, u2)
                            and _test_atom_bit(s_lo, s_hi, v2)
                        )
                        if not in_side:
                            continue
                        p1_lo = s_lo & cut2_s1_lo[ci]
                        p1_hi = s_hi & cut2_s1_hi[ci]
                        p2_lo = s_lo & cut2_s2_lo[ci]
                        p2_hi = s_hi & cut2_s2_hi[ci]
                        if (p1_lo | p1_hi) == np.uint64(0) or (p2_lo | p2_hi) == np.uint64(0):
                            continue
                        for side_idx in range(2):
                            slo = p1_lo if side_idx == 0 else p2_lo
                            shi = p1_hi if side_idx == 0 else p2_hi
                            (
                                cap,
                                count,
                                out_lo,
                                out_hi,
                                out_hk_lo,
                                out_hk_hi,
                                out_h,
                                out_total_heavy,
                                out_tier,
                                out_prio,
                                out_cuts,
                            ) = _append_raw_entry(
                                slo,
                                shi,
                                4,
                                4,
                                3,
                                0,
                                0,
                                n_atoms,
                                atom_elem,
                                atom_h,
                                nl_heavy_mat,
                                nl_h_arr,
                                tmp_heavy,
                                cap,
                                count,
                                out_lo,
                                out_hi,
                                out_hk_lo,
                                out_hk_hi,
                                out_h,
                                out_total_heavy,
                                out_tier,
                                out_prio,
                                out_cuts,
                            )

    # Tier 2C (2): 3-bridge XOR central-hub cuts for hubs with >= 3 bridges.
    if n_bridges >= 3:
        two_ecc = np.empty(n_atoms, dtype=np.int32)
        for a in range(n_atoms):
            two_ecc[a] = a
        is_bridge_flag = np.zeros(n_bonds, dtype=np.uint8)
        for bi in range(n_bridges):
            is_bridge_flag[int(bridge_edges[bi])] = 1
        vis_ecc = np.zeros(n_atoms, dtype=np.uint8)
        ecc_q = np.empty(n_atoms, dtype=np.int32)
        for a in range(n_atoms):
            if vis_ecc[a] != 0:
                continue
            vis_ecc[a] = 1
            two_ecc[a] = a
            qh = 0
            qt = 1
            ecc_q[0] = a
            while qh < qt:
                curr = int(ecc_q[qh])
                qh += 1
                for k in range(int(deg[curr])):
                    e_i = int(nbr_edge[curr, k])
                    if is_bridge_flag[e_i] != 0:
                        continue
                    nxt = int(nbr_atom[curr, k])
                    if vis_ecc[nxt] == 0:
                        vis_ecc[nxt] = 1
                        two_ecc[nxt] = a
                        ecc_q[qt] = nxt
                        qt += 1

        br_lo = np.empty(n_bridges, dtype=np.uint64)
        br_hi = np.empty(n_bridges, dtype=np.uint64)
        br_sz = np.empty(n_bridges, dtype=np.int32)
        for hub_id in range(n_atoms):
            if two_ecc[hub_id] != hub_id:
                continue
            n_hb = 0
            hub_comp = int(atom_comp[hub_id])
            for bi in range(n_bridges):
                if int(bridge_comp[bi]) != hub_comp:
                    continue
                e = int(bridge_edges[bi])
                eu = int(bond_u[e])
                ev = int(bond_v[e])
                if two_ecc[eu] == hub_id:
                    away_node = ev
                elif two_ecc[ev] == hub_id:
                    away_node = eu
                else:
                    continue
                if _test_atom_bit(bridge_side_lo[bi], bridge_side_hi[bi], away_node):
                    alo, ahi = bridge_side_lo[bi], bridge_side_hi[bi]
                else:
                    alo, ahi = bridge_other_lo[bi], bridge_other_hi[bi]
                br_lo[n_hb] = alo
                br_hi[n_hb] = ahi
                br_sz[n_hb] = -_popcount128(alo, ahi)
                n_hb += 1
            if n_hb >= 3:
                hb_order = np.argsort(br_sz[:n_hb])
                top_hb = n_hb if n_hb <= 12 else 12
                c_lo = comp_lo[hub_comp]
                c_hi = comp_hi[hub_comp]
                for i in range(top_hb):
                    i_idx = int(hb_order[i])
                    for j in range(i + 1, top_hb):
                        j_idx = int(hb_order[j])
                        ij_lo = br_lo[i_idx] | br_lo[j_idx]
                        ij_hi = br_hi[i_idx] | br_hi[j_idx]
                        for k in range(j + 1, top_hb):
                            k_idx = int(hb_order[k])
                            core_lo = c_lo ^ (ij_lo | br_lo[k_idx])
                            core_hi = c_hi ^ (ij_hi | br_hi[k_idx])
                            if (core_lo | core_hi) == np.uint64(0):
                                continue
                            (
                                cap,
                                count,
                                out_lo,
                                out_hi,
                                out_hk_lo,
                                out_hk_hi,
                                out_h,
                                out_total_heavy,
                                out_tier,
                                out_prio,
                                out_cuts,
                            ) = _append_raw_entry(
                                core_lo,
                                core_hi,
                                4,
                                4,
                                3,
                                0,
                                0,
                                n_atoms,
                                atom_elem,
                                atom_h,
                                nl_heavy_mat,
                                nl_h_arr,
                                tmp_heavy,
                                cap,
                                count,
                                out_lo,
                                out_hi,
                                out_hk_lo,
                                out_hk_hi,
                                out_h,
                                out_total_heavy,
                                out_tier,
                                out_prio,
                                out_cuts,
                            )

    # Tier 3: secondary neutral losses applied to unique Tier 1 / 2B / 2A subgraphs.
    n_base_span = tier2a_end - tier0_end
    if n_base_span > 0:
        span_lo = out_lo[tier0_end:tier2a_end].copy()
        span_hi = out_hi[tier0_end:tier2a_end].copy()
        span_prio = out_prio[tier0_end:tier2a_end].copy()
        span_cuts = out_cuts[tier0_end:tier2a_end].copy()
        span_order = _heapsort_mask_indices(span_lo, span_hi, span_prio, span_cuts)

        n_t3 = tier3_loss_ids.shape[0]
        prev_lo = np.uint64(0xFFFFFFFFFFFFFFFF)
        prev_hi = np.uint64(0xFFFFFFFFFFFFFFFF)
        for s_i in range(n_base_span):
            idx = int(span_order[s_i])
            cur_lo = span_lo[idx]
            cur_hi = span_hi[idx]
            if cur_lo == prev_lo and cur_hi == prev_hi:
                continue
            prev_lo = cur_lo
            prev_hi = cur_hi
            base_prio = int(span_prio[idx])
            base_cuts = int(span_cuts[idx])
            t3_prio = 7 if base_prio == 6 else 5
            for li in range(n_t3):
                nl_id = int(tier3_loss_ids[li])
                (
                    cap,
                    count,
                    out_lo,
                    out_hi,
                    out_hk_lo,
                    out_hk_hi,
                    out_h,
                    out_total_heavy,
                    out_tier,
                    out_prio,
                    out_cuts,
                ) = _append_raw_entry(
                    cur_lo,
                    cur_hi,
                    5,
                    t3_prio,
                    base_cuts,
                    nl_id,
                    0,
                    n_atoms,
                    atom_elem,
                    atom_h,
                    nl_heavy_mat,
                    nl_h_arr,
                    tmp_heavy,
                    cap,
                    count,
                    out_lo,
                    out_hi,
                    out_hk_lo,
                    out_hk_hi,
                    out_h,
                    out_total_heavy,
                    out_tier,
                    out_prio,
                    out_cuts,
                )

    return (
        count,
        out_lo[:count],
        out_hi[:count],
        out_hk_lo[:count],
        out_hk_hi[:count],
        out_h[:count],
        out_total_heavy[:count],
        out_tier[:count],
        out_prio[:count],
        out_cuts[:count],
    )


@nb.njit(inline="always")
def _raw_cmp_gt(
    a_hk_hi: np.uint64,
    a_hk_lo: np.uint64,
    a_h: int,
    a_prio: int,
    a_cuts: int,
    a_hi: np.uint64,
    a_lo: np.uint64,
    b_hk_hi: np.uint64,
    b_hk_lo: np.uint64,
    b_h: int,
    b_prio: int,
    b_cuts: int,
    b_hi: np.uint64,
    b_lo: np.uint64,
) -> bool:
    if a_hk_hi != b_hk_hi:
        return bool(a_hk_hi > b_hk_hi)
    if a_hk_lo != b_hk_lo:
        return bool(a_hk_lo > b_hk_lo)
    if a_h != b_h:
        return a_h > b_h
    if a_prio != b_prio:
        return a_prio > b_prio
    if a_cuts != b_cuts:
        return a_cuts > b_cuts
    if a_hi != b_hi:
        return bool(a_hi > b_hi)
    return bool(a_lo > b_lo)


@nb.njit
def _heapsort_raw_indices_nb(
    n: int,
    hk_hi: np.ndarray,
    hk_lo: np.ndarray,
    h_arr: np.ndarray,
    prio_arr: np.ndarray,
    cuts_arr: np.ndarray,
    hi_arr: np.ndarray,
    lo_arr: np.ndarray,
) -> np.ndarray:
    order = np.arange(n, dtype=np.int32)
    if n <= 1:
        return order

    for start in range(n // 2 - 1, -1, -1):
        root = start
        while True:
            child = 2 * root + 1
            if child >= n:
                break
            c_idx = int(order[child])
            if child + 1 < n:
                r_idx = int(order[child + 1])
                if _raw_cmp_gt(
                    hk_hi[r_idx],
                    hk_lo[r_idx],
                    int(h_arr[r_idx]),
                    int(prio_arr[r_idx]),
                    int(cuts_arr[r_idx]),
                    hi_arr[r_idx],
                    lo_arr[r_idx],
                    hk_hi[c_idx],
                    hk_lo[c_idx],
                    int(h_arr[c_idx]),
                    int(prio_arr[c_idx]),
                    int(cuts_arr[c_idx]),
                    hi_arr[c_idx],
                    lo_arr[c_idx],
                ):
                    child += 1
                    c_idx = r_idx
            rt_idx = int(order[root])
            if _raw_cmp_gt(
                hk_hi[c_idx],
                hk_lo[c_idx],
                int(h_arr[c_idx]),
                int(prio_arr[c_idx]),
                int(cuts_arr[c_idx]),
                hi_arr[c_idx],
                lo_arr[c_idx],
                hk_hi[rt_idx],
                hk_lo[rt_idx],
                int(h_arr[rt_idx]),
                int(prio_arr[rt_idx]),
                int(cuts_arr[rt_idx]),
                hi_arr[rt_idx],
                lo_arr[rt_idx],
            ):
                order[root] = c_idx
                order[child] = rt_idx
                root = child
            else:
                break

    for end in range(n - 1, 0, -1):
        tmp = order[0]
        order[0] = order[end]
        order[end] = tmp
        root = 0
        while True:
            child = 2 * root + 1
            if child >= end:
                break
            c_idx = int(order[child])
            if child + 1 < end:
                r_idx = int(order[child + 1])
                if _raw_cmp_gt(
                    hk_hi[r_idx],
                    hk_lo[r_idx],
                    int(h_arr[r_idx]),
                    int(prio_arr[r_idx]),
                    int(cuts_arr[r_idx]),
                    hi_arr[r_idx],
                    lo_arr[r_idx],
                    hk_hi[c_idx],
                    hk_lo[c_idx],
                    int(h_arr[c_idx]),
                    int(prio_arr[c_idx]),
                    int(cuts_arr[c_idx]),
                    hi_arr[c_idx],
                    lo_arr[c_idx],
                ):
                    child += 1
                    c_idx = r_idx
            rt_idx = int(order[root])
            if _raw_cmp_gt(
                hk_hi[c_idx],
                hk_lo[c_idx],
                int(h_arr[c_idx]),
                int(prio_arr[c_idx]),
                int(cuts_arr[c_idx]),
                hi_arr[c_idx],
                lo_arr[c_idx],
                hk_hi[rt_idx],
                hk_lo[rt_idx],
                int(h_arr[rt_idx]),
                int(prio_arr[rt_idx]),
                int(cuts_arr[rt_idx]),
                hi_arr[rt_idx],
                lo_arr[rt_idx],
            ):
                order[root] = c_idx
                order[child] = rt_idx
                root = child
            else:
                break
    return order


@nb.njit(inline="always")
def _rep_gt(
    a_cuts: int,
    a_hi: np.uint64,
    a_lo: np.uint64,
    b_cuts: int,
    b_hi: np.uint64,
    b_lo: np.uint64,
) -> bool:
    if a_cuts != b_cuts:
        return a_cuts > b_cuts
    if a_hi != b_hi:
        return bool(a_hi > b_hi)
    return bool(a_lo > b_lo)


@nb.njit(inline="always")
def _slot_cmp_gt(
    a_prio: int,
    a_cuts: int,
    a_neg_hv: int,
    a_hk_hi: np.uint64,
    a_hk_lo: np.uint64,
    a_h_anc: int,
    a_nl_id: int,
    a_is_add: int,
    b_prio: int,
    b_cuts: int,
    b_neg_hv: int,
    b_hk_hi: np.uint64,
    b_hk_lo: np.uint64,
    b_h_anc: int,
    b_nl_id: int,
    b_is_add: int,
) -> bool:
    if a_prio != b_prio:
        return a_prio > b_prio
    if a_cuts != b_cuts:
        return a_cuts > b_cuts
    if a_neg_hv != b_neg_hv:
        return a_neg_hv > b_neg_hv
    a_f_hi = a_hk_hi & np.uint64(0xFFFFFF)
    b_f_hi = b_hk_hi & np.uint64(0xFFFFFF)
    if a_f_hi != b_f_hi:
        return bool(a_f_hi > b_f_hi)
    if a_hk_lo != b_hk_lo:
        return bool(a_hk_lo > b_hk_lo)
    if a_h_anc != b_h_anc:
        return a_h_anc > b_h_anc
    if a_nl_id != b_nl_id:
        return a_nl_id > b_nl_id
    return a_is_add > b_is_add


@nb.njit
def _heapsort_slot_indices_nb(
    n: int,
    s_prio: np.ndarray,
    s_cuts: np.ndarray,
    s_neg_hv: np.ndarray,
    s_hk_hi: np.ndarray,
    s_hk_lo: np.ndarray,
    s_h_anc: np.ndarray,
    s_nl_id: np.ndarray,
    s_is_add: np.ndarray,
) -> np.ndarray:
    order = np.arange(n, dtype=np.int32)
    if n <= 1:
        return order

    for start in range(n // 2 - 1, -1, -1):
        root = start
        while True:
            child = 2 * root + 1
            if child >= n:
                break
            c_idx = int(order[child])
            if child + 1 < n:
                r_idx = int(order[child + 1])
                if _slot_cmp_gt(
                    int(s_prio[r_idx]),
                    int(s_cuts[r_idx]),
                    int(s_neg_hv[r_idx]),
                    s_hk_hi[r_idx],
                    s_hk_lo[r_idx],
                    int(s_h_anc[r_idx]),
                    int(s_nl_id[r_idx]),
                    int(s_is_add[r_idx]),
                    int(s_prio[c_idx]),
                    int(s_cuts[c_idx]),
                    int(s_neg_hv[c_idx]),
                    s_hk_hi[c_idx],
                    s_hk_lo[c_idx],
                    int(s_h_anc[c_idx]),
                    int(s_nl_id[c_idx]),
                    int(s_is_add[c_idx]),
                ):
                    child += 1
                    c_idx = r_idx
            rt_idx = int(order[root])
            if _slot_cmp_gt(
                int(s_prio[c_idx]),
                int(s_cuts[c_idx]),
                int(s_neg_hv[c_idx]),
                s_hk_hi[c_idx],
                s_hk_lo[c_idx],
                int(s_h_anc[c_idx]),
                int(s_nl_id[c_idx]),
                int(s_is_add[c_idx]),
                int(s_prio[rt_idx]),
                int(s_cuts[rt_idx]),
                int(s_neg_hv[rt_idx]),
                s_hk_hi[rt_idx],
                s_hk_lo[rt_idx],
                int(s_h_anc[rt_idx]),
                int(s_nl_id[rt_idx]),
                int(s_is_add[rt_idx]),
            ):
                order[root] = c_idx
                order[child] = rt_idx
                root = child
            else:
                break

    for end in range(n - 1, 0, -1):
        tmp = order[0]
        order[0] = order[end]
        order[end] = tmp
        root = 0
        while True:
            child = 2 * root + 1
            if child >= end:
                break
            c_idx = int(order[child])
            if child + 1 < end:
                r_idx = int(order[child + 1])
                if _slot_cmp_gt(
                    int(s_prio[r_idx]),
                    int(s_cuts[r_idx]),
                    int(s_neg_hv[r_idx]),
                    s_hk_hi[r_idx],
                    s_hk_lo[r_idx],
                    int(s_h_anc[r_idx]),
                    int(s_nl_id[r_idx]),
                    int(s_is_add[r_idx]),
                    int(s_prio[c_idx]),
                    int(s_cuts[c_idx]),
                    int(s_neg_hv[c_idx]),
                    s_hk_hi[c_idx],
                    s_hk_lo[c_idx],
                    int(s_h_anc[c_idx]),
                    int(s_nl_id[c_idx]),
                    int(s_is_add[c_idx]),
                ):
                    child += 1
                    c_idx = r_idx
            rt_idx = int(order[root])
            if _slot_cmp_gt(
                int(s_prio[c_idx]),
                int(s_cuts[c_idx]),
                int(s_neg_hv[c_idx]),
                s_hk_hi[c_idx],
                s_hk_lo[c_idx],
                int(s_h_anc[c_idx]),
                int(s_nl_id[c_idx]),
                int(s_is_add[c_idx]),
                int(s_prio[rt_idx]),
                int(s_cuts[rt_idx]),
                int(s_neg_hv[rt_idx]),
                s_hk_hi[rt_idx],
                s_hk_lo[rt_idx],
                int(s_h_anc[rt_idx]),
                int(s_nl_id[rt_idx]),
                int(s_is_add[rt_idx]),
            ):
                order[root] = c_idx
                order[child] = rt_idx
                root = child
            else:
                break
    return order


@nb.njit
def _group_rank_and_pack_nb(
    raw_count: int,
    raw_lo: np.ndarray,
    raw_hi: np.ndarray,
    raw_hk_lo: np.ndarray,
    raw_hk_hi: np.ndarray,
    raw_h: np.ndarray,
    raw_total_heavy: np.ndarray,
    raw_tier: np.ndarray,
    raw_prio: np.ndarray,
    raw_cuts: np.ndarray,
    n_atoms: int,
    n_bonds: int,
    bond_u: np.ndarray,
    bond_v: np.ndarray,
    parent_tot_heavy: int,
    heavy_mass_arr: np.ndarray,
    k_max: int,
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    if raw_count == 0:
        return (
            0,
            np.zeros((0, NUM_HEAVY_ELEMENTS), dtype=np.int16),
            np.zeros(0, dtype=np.int16),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int8),
            np.zeros(0, dtype=np.int8),
            np.zeros(0, dtype=np.int16),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.bool_),
            np.zeros((0, MAX_REPS_PER_SLOT, n_atoms), dtype=np.bool_),
            np.zeros((0, MAX_REPS_PER_SLOT, n_bonds), dtype=np.bool_),
            np.zeros((0, MAX_REPS_PER_SLOT), dtype=np.bool_),
            np.zeros((0, SLOT_META_DIM), dtype=np.float32),
        )

    raw_order = _heapsort_raw_indices_nb(
        raw_count,
        raw_hk_hi,
        raw_hk_lo,
        raw_h,
        raw_prio,
        raw_cuts,
        raw_hi,
        raw_lo,
    )

    s_prio = np.empty(raw_count, dtype=np.int8)
    s_cuts = np.empty(raw_count, dtype=np.int8)
    s_neg_hv = np.empty(raw_count, dtype=np.int16)
    s_hk_lo = np.empty(raw_count, dtype=np.uint64)
    s_hk_hi = np.empty(raw_count, dtype=np.uint64)
    s_h_anc = np.empty(raw_count, dtype=np.int16)
    s_nl_id = np.empty(raw_count, dtype=np.int16)
    s_tier = np.empty(raw_count, dtype=np.int8)
    s_mult = np.empty(raw_count, dtype=np.int32)
    s_is_add = np.empty(raw_count, dtype=np.int8)
    s_rep_lo = np.zeros((raw_count, MAX_REPS_PER_SLOT), dtype=np.uint64)
    s_rep_hi = np.zeros((raw_count, MAX_REPS_PER_SLOT), dtype=np.uint64)
    s_rep_cnt = np.zeros(raw_count, dtype=np.int8)

    n_slots = 0
    idx = 0
    while idx < raw_count:
        cur_hk_hi = raw_hk_hi[int(raw_order[idx])]
        cur_hk_lo = raw_hk_lo[int(raw_order[idx])]
        end = idx + 1
        while (
            end < raw_count
            and raw_hk_hi[int(raw_order[end])] == cur_hk_hi
            and raw_hk_lo[int(raw_order[end])] == cur_hk_lo
        ):
            end += 1

        nl_id = int((cur_hk_hi >> np.uint64(24)) & np.uint64(0xFF))
        is_add = int((cur_hk_hi >> np.uint64(32)) & np.uint64(1))

        c_start = idx
        while c_start < end:
            h_min = int(raw_h[int(raw_order[c_start])])
            c_end = c_start + 1
            while c_end < end and int(raw_h[int(raw_order[c_end])]) - h_min <= 6:
                c_end += 1
            h_max = int(raw_h[int(raw_order[c_end - 1])])
            h_anchor = (h_min + h_max) // 2

            best_prio = 127
            best_cuts = 127
            best_tier = 127
            tot_hv = int(raw_total_heavy[int(raw_order[c_start])])

            r_cnt = 0
            rep_cuts = np.empty(MAX_REPS_PER_SLOT, dtype=np.int8)
            rep_lo = np.empty(MAX_REPS_PER_SLOT, dtype=np.uint64)
            rep_hi = np.empty(MAX_REPS_PER_SLOT, dtype=np.uint64)

            for p_pos in range(c_start, c_end):
                r_idx = int(raw_order[p_pos])
                pr = int(raw_prio[r_idx])
                ct = int(raw_cuts[r_idx])
                tr = int(raw_tier[r_idx])
                if pr < best_prio or (pr == best_prio and tr < best_tier):
                    best_prio = pr
                    best_tier = tr
                if ct < best_cuts:
                    best_cuts = ct

                m_lo = raw_lo[r_idx]
                m_hi = raw_hi[r_idx]
                dup_pos = -1
                for t in range(r_cnt):
                    if rep_lo[t] == m_lo and rep_hi[t] == m_hi:
                        dup_pos = t
                        break
                if dup_pos >= 0:
                    if ct < int(rep_cuts[dup_pos]):
                        rep_cuts[dup_pos] = ct
                        pos = dup_pos
                        while pos > 0 and _rep_gt(
                            int(rep_cuts[pos - 1]),
                            rep_hi[pos - 1],
                            rep_lo[pos - 1],
                            int(rep_cuts[pos]),
                            rep_hi[pos],
                            rep_lo[pos],
                        ):
                            tc = rep_cuts[pos - 1]
                            tlo = rep_lo[pos - 1]
                            thi = rep_hi[pos - 1]
                            rep_cuts[pos - 1] = rep_cuts[pos]
                            rep_lo[pos - 1] = rep_lo[pos]
                            rep_hi[pos - 1] = rep_hi[pos]
                            rep_cuts[pos] = tc
                            rep_lo[pos] = tlo
                            rep_hi[pos] = thi
                            pos -= 1
                else:
                    ins = -1
                    if r_cnt < MAX_REPS_PER_SLOT:
                        ins = r_cnt
                        r_cnt += 1
                    elif _rep_gt(
                        int(rep_cuts[MAX_REPS_PER_SLOT - 1]),
                        rep_hi[MAX_REPS_PER_SLOT - 1],
                        rep_lo[MAX_REPS_PER_SLOT - 1],
                        ct,
                        m_hi,
                        m_lo,
                    ):
                        ins = MAX_REPS_PER_SLOT - 1
                    if ins >= 0:
                        rep_cuts[ins] = ct
                        rep_lo[ins] = m_lo
                        rep_hi[ins] = m_hi
                        pos = ins
                        while pos > 0 and _rep_gt(
                            int(rep_cuts[pos - 1]),
                            rep_hi[pos - 1],
                            rep_lo[pos - 1],
                            int(rep_cuts[pos]),
                            rep_hi[pos],
                            rep_lo[pos],
                        ):
                            tc = rep_cuts[pos - 1]
                            tlo = rep_lo[pos - 1]
                            thi = rep_hi[pos - 1]
                            rep_cuts[pos - 1] = rep_cuts[pos]
                            rep_lo[pos - 1] = rep_lo[pos]
                            rep_hi[pos - 1] = rep_hi[pos]
                            rep_cuts[pos] = tc
                            rep_lo[pos] = tlo
                            rep_hi[pos] = thi
                            pos -= 1

            s_prio[n_slots] = best_prio
            s_cuts[n_slots] = best_cuts
            s_neg_hv[n_slots] = -tot_hv
            s_hk_lo[n_slots] = cur_hk_lo
            s_hk_hi[n_slots] = cur_hk_hi
            s_h_anc[n_slots] = h_anchor
            s_nl_id[n_slots] = nl_id
            s_tier[n_slots] = best_tier
            s_mult[n_slots] = c_end - c_start
            s_is_add[n_slots] = is_add
            s_rep_cnt[n_slots] = r_cnt
            for t in range(r_cnt):
                s_rep_lo[n_slots, t] = rep_lo[t]
                s_rep_hi[n_slots, t] = rep_hi[t]
            n_slots += 1
            c_start = c_end

        idx = end

    slot_order = _heapsort_slot_indices_nb(
        n_slots,
        s_prio,
        s_cuts,
        s_neg_hv,
        s_hk_hi,
        s_hk_lo,
        s_h_anc,
        s_nl_id,
        s_is_add,
    )

    out_k = n_slots if n_slots <= k_max else k_max
    slot_heavy_counts = np.zeros((out_k, NUM_HEAVY_ELEMENTS), dtype=np.int16)
    slot_h_anchor = np.zeros(out_k, dtype=np.int16)
    slot_heavy_mass = np.zeros(out_k, dtype=np.float64)
    slot_tier = np.zeros(out_k, dtype=np.int8)
    slot_num_cuts = np.zeros(out_k, dtype=np.int8)
    slot_nl_id = np.zeros(out_k, dtype=np.int16)
    slot_multiplicity = np.zeros(out_k, dtype=np.int32)
    slot_is_adduct_ion = np.zeros(out_k, dtype=np.bool_)
    basis_atom_masks = np.zeros((out_k, MAX_REPS_PER_SLOT, n_atoms), dtype=np.bool_)
    basis_bond_masks = np.zeros((out_k, MAX_REPS_PER_SLOT, n_bonds), dtype=np.bool_)
    basis_rep_valid = np.zeros((out_k, MAX_REPS_PER_SLOT), dtype=np.bool_)
    basis_slot_meta = np.zeros((out_k, SLOT_META_DIM), dtype=np.float32)

    for k in range(out_k):
        si = int(slot_order[k])
        k_lo = s_hk_lo[si]
        k_hi = s_hk_hi[si]
        tot_hv = 0
        heavy_m_k = 0.0
        for e in range(8):
            cnt_e = int((k_lo >> np.uint64(8 * e)) & np.uint64(0xFF))
            slot_heavy_counts[k, e] = cnt_e
            tot_hv += cnt_e
            heavy_m_k += float(cnt_e) * float(heavy_mass_arr[e])
        for e_off in range(3):
            e = 8 + e_off
            cnt_e = int((k_hi >> np.uint64(8 * e_off)) & np.uint64(0xFF))
            slot_heavy_counts[k, e] = cnt_e
            tot_hv += cnt_e
            heavy_m_k += float(cnt_e) * float(heavy_mass_arr[e])

        h_anc = int(s_h_anc[si])
        tier_val = int(s_tier[si])
        cuts_val = int(s_cuts[si])
        nl_val = int(s_nl_id[si])
        mult_val = int(s_mult[si])
        is_add = int(s_is_add[si]) != 0
        r_cnt = int(s_rep_cnt[si])

        slot_h_anchor[k] = h_anc
        slot_heavy_mass[k] = heavy_m_k
        slot_tier[k] = tier_val
        slot_num_cuts[k] = cuts_val
        slot_nl_id[k] = nl_val
        slot_multiplicity[k] = mult_val
        slot_is_adduct_ion[k] = is_add

        for r in range(r_cnt):
            basis_rep_valid[k, r] = True
            m_lo = s_rep_lo[si, r]
            m_hi = s_rep_hi[si, r]
            if (m_lo | m_hi) != np.uint64(0):
                for a in range(n_atoms):
                    if _test_atom_bit(m_lo, m_hi, a):
                        basis_atom_masks[k, r, a] = True
                for b in range(n_bonds):
                    bu = int(bond_u[b])
                    bv = int(bond_v[b])
                    basis_bond_masks[k, r, b] = (
                        basis_atom_masks[k, r, bu] != basis_atom_masks[k, r, bv]
                    )

        if is_add:
            rdbe_val = 0.0
            hetero_frac = 0.0
        else:
            c_si = float(int(slot_heavy_counts[k, 0]) + int(slot_heavy_counts[k, 10]))
            halos = float(
                int(slot_heavy_counts[k, 5])
                + int(slot_heavy_counts[k, 6])
                + int(slot_heavy_counts[k, 7])
                + int(slot_heavy_counts[k, 8])
            )
            tri = float(
                int(slot_heavy_counts[k, 1])
                + int(slot_heavy_counts[k, 3])
                + int(slot_heavy_counts[k, 9])
            )
            rdbe_val = c_si - 0.5 * (float(h_anc) + halos) + 0.5 * tri + 1.0
            hetero_cnt = tot_hv - int(slot_heavy_counts[k, 0])
            hetero_frac = float(hetero_cnt) / float(tot_hv if tot_hv > 1 else 1)

        for e in range(NUM_HEAVY_ELEMENTS):
            basis_slot_meta[k, e] = np.float32(float(slot_heavy_counts[k, e]) / 20.0)
        basis_slot_meta[k, 11] = np.float32(float(h_anc) / 40.0)
        basis_slot_meta[k, 12] = np.float32(heavy_m_k / 500.0)
        basis_slot_meta[k, 13] = np.float32(float(tier_val) / 5.0)
        basis_slot_meta[k, 14] = np.float32(float(cuts_val) / 4.0)
        basis_slot_meta[k, 15] = np.float32(math.log1p(float(mult_val)))
        basis_slot_meta[k, 16] = np.float32(float(nl_val) / 20.0)
        basis_slot_meta[k, 17] = np.float32(1.0 if nl_val > 0 else 0.0)
        basis_slot_meta[k, 18] = np.float32(1.0 if is_add else 0.0)
        basis_slot_meta[k, 19] = np.float32(float(tot_hv) / float(parent_tot_heavy))
        basis_slot_meta[k, 20] = np.float32(hetero_frac)
        basis_slot_meta[k, 21] = np.float32(rdbe_val / 20.0)
        basis_slot_meta[k, 22] = np.float32(
            1.0 if (tier_val == 0 and nl_val == 0 and not is_add) else 0.0
        )
        basis_slot_meta[k, 23] = np.float32(float(r_cnt) / float(MAX_REPS_PER_SLOT))

    return (
        out_k,
        slot_heavy_counts,
        slot_h_anchor,
        slot_heavy_mass,
        slot_tier,
        slot_num_cuts,
        slot_nl_id,
        slot_multiplicity,
        slot_is_adduct_ion,
        basis_atom_masks,
        basis_bond_masks,
        basis_rep_valid,
        basis_slot_meta,
    )


def _extract_mol_topology(
    mol_or_smiles: Chem.Mol | str,
    canonicalize: bool,
) -> tuple[
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    if isinstance(mol_or_smiles, str):
        if canonicalize:
            _, mol = canonicalize_mol_ordered(mol_or_smiles)
        else:
            parsed = Chem.MolFromSmiles(mol_or_smiles)
            if parsed is None:
                raise ValueError(f"Invalid SMILES: {mol_or_smiles!r}")
            mol = parsed
    elif isinstance(mol_or_smiles, Chem.Mol):
        if canonicalize:
            raw_smi = Chem.MolToSmiles(mol_or_smiles, isomericSmiles=False, canonical=True)
            _, mol = canonicalize_mol_ordered(raw_smi)
        else:
            mol = mol_or_smiles
    else:
        raise TypeError(f"Expected Chem.Mol or str, got {type(mol_or_smiles).__name__}")

    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        raise ValueError("Cannot build subformula basis for empty molecule")
    if n_atoms > MAX_ATOMS_BITSET:
        raise ValueError(
            f"Molecule has {n_atoms} heavy atoms, exceeding MAX_ATOMS_BITSET={MAX_ATOMS_BITSET}"
        )

    atom_elem = np.empty(n_atoms, dtype=np.int16)
    atom_h = np.empty(n_atoms, dtype=np.int16)
    deg = np.empty(n_atoms, dtype=np.int32)
    for idx, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        elem_idx = _ELEM_TO_IDX.get(sym)
        if elem_idx is None:
            raise ValueError(
                f"Unsupported heavy element {sym!r}; supported elements are {HEAVY_ELEMENTS}"
            )
        atom_elem[idx] = elem_idx
        atom_h[idx] = int(atom.GetTotalNumHs())
        deg[idx] = int(atom.GetDegree())

    n_bonds = mol.GetNumBonds()
    bond_u = np.empty(n_bonds, dtype=np.int32)
    bond_v = np.empty(n_bonds, dtype=np.int32)
    max_deg = max(int(deg.max()), 1)
    nbr_atom = np.full((n_atoms, max_deg), -1, dtype=np.int32)
    nbr_edge = np.full((n_atoms, max_deg), -1, dtype=np.int32)
    fill_ptr = np.zeros(n_atoms, dtype=np.int32)

    for b_idx, bond in enumerate(mol.GetBonds()):
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        bond_u[b_idx] = u
        bond_v[b_idx] = v
        pu = int(fill_ptr[u])
        pv = int(fill_ptr[v])
        nbr_atom[u, pu] = v
        nbr_edge[u, pu] = b_idx
        nbr_atom[v, pv] = u
        nbr_edge[v, pv] = b_idx
        fill_ptr[u] = pu + 1
        fill_ptr[v] = pv + 1

    return n_atoms, n_bonds, atom_elem, atom_h, bond_u, bond_v, deg, nbr_atom, nbr_edge


def build_subformula_basis(
    mol_or_smiles: Chem.Mol | str,
    k_max: int = DEFAULT_K_MAX_TRAIN,
    canonicalize: bool = True,
) -> SubformulaBasis:
    """Build deterministic heavy-atom subformula basis H(G) up to k_max slots."""
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}")

    (
        n_atoms,
        n_bonds,
        atom_elem,
        atom_h,
        bond_u,
        bond_v,
        deg,
        nbr_atom,
        nbr_edge,
    ) = _extract_mol_topology(mol_or_smiles, canonicalize=canonicalize)

    parent_heavy = np.bincount(atom_elem, minlength=NUM_HEAVY_ELEMENTS).astype(np.int16)
    parent_h = int(atom_h.sum())
    parent_tot_heavy = max(int(parent_heavy.sum()), 1)

    (
        raw_cnt,
        raw_lo,
        raw_hi,
        raw_hk_lo,
        raw_hk_hi,
        raw_h,
        raw_tot_hv,
        raw_tier,
        raw_prio,
        raw_cuts,
    ) = _extract_raw_subgraphs_nb(
        n_atoms,
        n_bonds,
        atom_elem,
        atom_h,
        bond_u,
        bond_v,
        deg,
        nbr_atom,
        nbr_edge,
        _NL_HEAVY_MAT,
        _NL_H_ARR,
        TIER3_LOSS_IDS,
    )

    (
        num_slots,
        slot_heavy_counts,
        slot_h_anchor,
        slot_heavy_mass,
        slot_tier,
        slot_num_cuts,
        slot_nl_id,
        slot_multiplicity,
        slot_is_adduct_ion,
        basis_atom_masks,
        basis_bond_masks,
        basis_rep_valid,
        basis_slot_meta,
    ) = _group_rank_and_pack_nb(
        raw_cnt,
        raw_lo,
        raw_hi,
        raw_hk_lo,
        raw_hk_hi,
        raw_h,
        raw_tot_hv,
        raw_tier,
        raw_prio,
        raw_cuts,
        n_atoms,
        n_bonds,
        bond_u,
        bond_v,
        parent_tot_heavy,
        _HEAVY_MASS_ARR,
        k_max,
    )
    return SubformulaBasis(
        num_slots=num_slots,
        num_atoms=n_atoms,
        num_bonds=n_bonds,
        parent_heavy_counts=parent_heavy,
        parent_h_count=parent_h,
        slot_heavy_counts=slot_heavy_counts,
        slot_h_anchor=slot_h_anchor,
        slot_heavy_mass=slot_heavy_mass,
        slot_tier=slot_tier,
        slot_num_cuts=slot_num_cuts,
        slot_nl_id=slot_nl_id,
        slot_multiplicity=slot_multiplicity,
        slot_is_adduct_ion=slot_is_adduct_ion,
        basis_atom_masks=basis_atom_masks,
        basis_bond_masks=basis_bond_masks,
        basis_rep_valid=basis_rep_valid,
        basis_slot_meta=basis_slot_meta,
    )


def compute_rdbe_neutral(heavy_counts: np.ndarray, h_counts: np.ndarray | int) -> np.ndarray:
    """Compute neutral composition RDBE = (C + Si) - (H + X)/2 + (N + P + B)/2 + 1."""
    hc = np.asarray(heavy_counts, dtype=np.float64)
    c_si = hc[..., 0] + hc[..., 10]
    halogens = hc[..., 5] + hc[..., 6] + hc[..., 7] + hc[..., 8]
    tri = hc[..., 1] + hc[..., 3] + hc[..., 9]
    h_arr = np.asarray(h_counts, dtype=np.float64)
    return c_si - 0.5 * (h_arr + halogens) + 0.5 * tri + 1.0


def _resolve_adduct_spec(adduct: str | AdductSpec) -> AdductSpec:
    if isinstance(adduct, AdductSpec):
        return adduct
    spec = get_adduct_spec(adduct)
    if spec is None:
        raise ValueError(f"Unsupported adduct specification: {adduct!r}")
    return spec


def _delta_dict_to_grid_vec(delta_map: Mapping[str, int]) -> np.ndarray:
    vec = np.zeros((_NUM_GRID_ELEMS,), dtype=np.int16)
    for elem, cnt in delta_map.items():
        if elem == "H":
            vec[_GRID_H_IDX] += int(cnt)
        elif elem == "Na":
            vec[_GRID_NA_IDX] += int(cnt)
        elif elem == "K":
            vec[_GRID_K_IDX] += int(cnt)
        else:
            idx = _ELEM_TO_IDX.get(elem)
            if idx is None:
                raise ValueError(f"Unsupported adduct element {elem!r}")
            vec[idx] += int(cnt)
    return vec


def compute_ion_grid_and_mask(
    basis: SubformulaBasis,
    adduct: str | AdductSpec,
    precursor_mz: float | None = None,
    min_mz: float = 20.0,
    max_mz_margin: float = 2.0,
) -> IonGrid:
    """Compute exact [K, 13, 2] monoisotopic m/z grid, physics mask, and formula IDs."""
    spec = _resolve_adduct_spec(adduct)
    k_cnt = basis.num_slots
    m_h = ATOMIC_MASSES["H"]

    parent_vec = np.zeros((_NUM_GRID_ELEMS,), dtype=np.int16)
    parent_vec[:NUM_HEAVY_ELEMENTS] = basis.parent_heavy_counts
    parent_vec[_GRID_H_IDX] = basis.parent_h_count

    prec_delta = _delta_dict_to_grid_vec(spec.precursor_element_delta)
    prec_counts = parent_vec + prec_delta

    neutral_mass = float(basis.parent_heavy_counts.astype(np.float64) @ _HEAVY_MASS_ARR) + (
        float(basis.parent_h_count) * m_h
    )
    theo_prec_mz = (neutral_mass + spec.mass_delta) / float(max(abs(spec.charge), 1))
    eff_prec_mz = theo_prec_mz if precursor_mz is None else float(precursor_mz)

    if np.any(prec_counts < 0):
        return IonGrid(
            exact_mzs=np.zeros((k_cnt, NUM_DELTA_H, 2), dtype=np.float64),
            valid_mask=np.zeros((k_cnt, NUM_DELTA_H, 2), dtype=bool),
            ion_formula_ids=np.full((k_cnt, NUM_DELTA_H, 2), -1, dtype=np.int32),
            num_unique_ion_formulas=0,
            precursor_mz=eff_prec_mz,
        )

    h_frag = basis.slot_h_anchor[:, None] + DELTA_H_VALUES[None, :]
    neutral_mass_grid = (
        basis.slot_heavy_mass[:, None] + h_frag.astype(np.float64) * m_h
    )

    exact_mzs = np.zeros((k_cnt, NUM_DELTA_H, 2), dtype=np.float64)
    exact_mzs[:, :, 0] = neutral_mass_grid + spec.q0_mass_delta
    if spec.has_carrier_channel and spec.q1_mass_delta is not None:
        exact_mzs[:, :, 1] = neutral_mass_grid + spec.q1_mass_delta

    frag_counts = np.zeros((k_cnt, NUM_DELTA_H, _NUM_GRID_ELEMS), dtype=np.int16)
    frag_counts[:, :, :NUM_HEAVY_ELEMENTS] = basis.slot_heavy_counts[:, None, :]
    frag_counts[:, :, _GRID_H_IDX] = h_frag

    q0_delta = np.zeros((_NUM_GRID_ELEMS,), dtype=np.int16)
    q0_delta[_GRID_H_IDX] = 1 if spec.charge > 0 else -1

    ion_counts = np.zeros((k_cnt, NUM_DELTA_H, 2, _NUM_GRID_ELEMS), dtype=np.int16)
    ion_counts[:, :, 0, :] = frag_counts + q0_delta[None, None, :]
    if spec.has_carrier_channel:
        q1_delta = _delta_dict_to_grid_vec(spec.q1_element_delta)
        ion_counts[:, :, 1, :] = frag_counts + q1_delta[None, None, :]

    # Constraint (i): channel validity and explicit adduct-ion carrier slot placement.
    valid_mask = np.zeros((k_cnt, NUM_DELTA_H, 2), dtype=bool)
    is_reg = ~basis.slot_is_adduct_ion
    valid_mask[is_reg, :, 0] = True
    if spec.has_carrier_channel:
        valid_mask[is_reg, :, 1] = True
        if len(spec.adduct_ion_slots) > 0:
            zero_dh_idx = int(np.where(DELTA_H_VALUES == 0)[0][0])
            valid_mask[basis.slot_is_adduct_ion, zero_dh_idx, 1] = True

    # Constraint (ii): element-wise conservation 0 <= E_ion[e] <= E_prec[e] & H_frag >= 0.
    valid_mask &= (h_frag >= 0)[:, :, None]
    cons_ok = np.all(
        (ion_counts >= 0) & (ion_counts <= prec_counts[None, None, None, :]),
        axis=-1,
    )
    valid_mask &= cons_ok
    # Intact parent F=M never gains positive delta_H radicals under NH4/FA carrier adducts.
    is_intact_parent = (
        (basis.slot_tier == 0) & (basis.slot_nl_id == 0) & (~basis.slot_is_adduct_ion)
    )
    valid_mask[is_intact_parent[:, None] & (DELTA_H_VALUES[None, :] > 0), :] = False

    # Constraint (iii): analytical m/z within [min_mz, precursor_mz + max_mz_margin].
    mz_hi = eff_prec_mz + max_mz_margin
    valid_mask &= (exact_mzs >= min_mz) & (exact_mzs <= mz_hi)

    # Constraint (iv): neutral composition RDBE >= -1.0 (bypassed only for adduct-ion slot).
    rdbe_grid = compute_rdbe_neutral(basis.slot_heavy_counts[:, None, :], h_frag)
    rdbe_ok = (rdbe_grid >= -1.0) | basis.slot_is_adduct_ion[:, None]
    valid_mask &= rdbe_ok[:, :, None]

    # Assign shared non-negative IDs to cells having identical total elemental ion formula.
    ion_formula_ids = np.full((k_cnt, NUM_DELTA_H, 2), -1, dtype=np.int32)
    valid_rows = ion_counts[valid_mask]
    if valid_rows.shape[0] > 0:
        row_bytes = (
            np.ascontiguousarray(valid_rows)
            .view(np.dtype((np.void, valid_rows.shape[1] * valid_rows.dtype.itemsize)))
            .ravel()
        )
        _, first_pos, inv = np.unique(row_bytes, return_index=True, return_inverse=True)
        order_first = np.argsort(first_pos)
        remap = np.empty_like(order_first, dtype=np.int32)
        remap[order_first] = np.arange(order_first.size, dtype=np.int32)
        ion_formula_ids[valid_mask] = remap[inv]
        num_unique = int(order_first.size)
    else:
        num_unique = 0

    return IonGrid(
        exact_mzs=exact_mzs,
        valid_mask=valid_mask,
        ion_formula_ids=ion_formula_ids,
        num_unique_ion_formulas=num_unique,
        precursor_mz=eff_prec_mz,
    )


def compute_basis_spectrum_coverage(
    basis: SubformulaBasis,
    adduct: str | AdductSpec,
    mzs: np.ndarray,
    intensities: np.ndarray,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.003,
) -> tuple[float, int, int, np.ndarray]:
    """Measure non-isotope spectrum intensity and peak coverage by valid IonGrid cells."""
    mz_arr = np.asarray(mzs, dtype=np.float64)
    int_arr = np.asarray(intensities, dtype=np.float64)
    if mz_arr.ndim != 1 or int_arr.shape != mz_arr.shape:
        raise ValueError("mzs and intensities must be matching 1D arrays")
    n_peaks = int(mz_arr.size)
    if n_peaks == 0:
        return 0.0, 0, 0, np.zeros((0,), dtype=np.float64)

    max_obs = float(mz_arr.max())
    grid = compute_ion_grid_and_mask(basis, adduct=adduct, precursor_mz=max_obs, max_mz_margin=5.0)
    cand_mzs = grid.exact_mzs[grid.valid_mask]
    if cand_mzs.size == 0:
        return 0.0, 0, n_peaks, np.full((n_peaks,), np.inf, dtype=np.float64)

    diffs = np.abs(mz_arr[:, None] - cand_mzs[None, :])
    min_da_errs = diffs.min(axis=1)
    tols = np.maximum(float(min_da_tol), float(ppm_tol) * 1.0e-6 * mz_arr)
    matched_mask = min_da_errs <= tols

    total_int = float(int_arr.sum())
    cov = float(int_arr[matched_mask].sum() / total_int) if total_int > 0.0 else 0.0
    return cov, int(matched_mask.sum()), n_peaks, min_da_errs
