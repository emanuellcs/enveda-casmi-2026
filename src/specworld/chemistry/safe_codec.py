"""128-token atom-explicit BRICS SAFE codec and deadlock-free budget-commit sampling."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS

from specworld.chemistry.canonicalize import CanonicalStructure, canonicalize_mol_2d
from specworld.chemistry.formula import compute_rdbe, parse_formula
from specworld.chemistry.subformula_basis import HEAVY_ELEMENTS, NUM_HEAVY_ELEMENTS

PAD_TOKEN: str = "<PAD>"
BOS_TOKEN: str = "<BOS>"
EOS_TOKEN: str = "<EOS>"
MASK_TOKEN: str = "<MASK>"

PAD_TOKEN_ID: int = 0
BOS_TOKEN_ID: int = 1
EOS_TOKEN_ID: int = 2
MASK_TOKEN_ID: int = 3

_SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, MASK_TOKEN)
_SYNTAX_TOKENS: tuple[str, ...] = ("(", ")", ".", "=", "#", ":")
_RING_TOKENS: tuple[str, ...] = tuple(str(i) for i in range(1, 10)) + tuple(
    f"%{i}" for i in range(10, 30)
)
_UNBRACKETED_ATOMS: tuple[str, ...] = (
    "C",
    "c",
    "N",
    "n",
    "O",
    "o",
    "P",
    "p",
    "S",
    "s",
    "F",
    "Cl",
    "Br",
    "I",
    "B",
)
_BRACKETED_ATOMS: tuple[str, ...] = (
    # Carbon (11)
    "[C]",
    "[c]",
    "[CH]",
    "[CH2]",
    "[CH3]",
    "[C+]",
    "[C-]",
    "[CH+]",
    "[CH-]",
    "[c-]",
    "[c+]",
    # Nitrogen (14)
    "[nH]",
    "[N+]",
    "[NH+]",
    "[NH2+]",
    "[NH3+]",
    "[n+]",
    "[nH+]",
    "[N-]",
    "[NH-]",
    "[n-]",
    "[N]",
    "[NH]",
    "[NH2]",
    "[n]",
    # Oxygen (7)
    "[O-]",
    "[O+]",
    "[OH+]",
    "[o+]",
    "[O]",
    "[OH]",
    "[o]",
    # Phosphorus (8)
    "[P]",
    "[PH]",
    "[PH2]",
    "[P+]",
    "[PH+]",
    "[P-]",
    "[p]",
    "[pH]",
    # Sulfur (9)
    "[S]",
    "[SH]",
    "[S+]",
    "[SH+]",
    "[S-]",
    "[SH-]",
    "[s+]",
    "[s]",
    "[sH]",
    # Halogens (12)
    "[F]",
    "[F-]",
    "[F+]",
    "[Cl]",
    "[Cl-]",
    "[Cl+]",
    "[Br]",
    "[Br-]",
    "[Br+]",
    "[I]",
    "[I-]",
    "[I+]",
    # Boron (7)
    "[B]",
    "[BH]",
    "[BH2]",
    "[BH3-]",
    "[B-]",
    "[BH-]",
    "[b]",
    # Silicon (6)
    "[Si]",
    "[SiH]",
    "[SiH2]",
    "[SiH3]",
    "[Si-]",
    "[Si+]",
)

SAFE_VOCAB: tuple[str, ...] = (
    _SPECIAL_TOKENS + _SYNTAX_TOKENS + _RING_TOKENS + _UNBRACKETED_ATOMS + _BRACKETED_ATOMS
)
SAFE_VOCAB_SIZE: int = len(SAFE_VOCAB)
if SAFE_VOCAB_SIZE != 128:
    raise RuntimeError(f"Expected exactly 128 SAFE tokens, got {SAFE_VOCAB_SIZE}")

ID_TO_TOKEN: tuple[str, ...] = SAFE_VOCAB
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(SAFE_VOCAB)}
if len(TOKEN_TO_ID) != SAFE_VOCAB_SIZE:
    raise RuntimeError("Duplicate tokens detected in SAFE_VOCAB")

_ELEM_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(HEAVY_ELEMENTS)}
_BRACKET_ELEM_RE = re.compile(r"^\[(Si|Cl|Br|[CNOPSFIBcnopsb])")
_UNBRACKETED_ELEM_MAP: dict[str, str] = {
    "C": "C",
    "c": "C",
    "N": "N",
    "n": "N",
    "O": "O",
    "o": "O",
    "P": "P",
    "p": "P",
    "S": "S",
    "s": "S",
    "F": "F",
    "Cl": "Cl",
    "Br": "Br",
    "I": "I",
    "B": "B",
}
_SAFE_TOKEN_RE = re.compile(r"(\[\d+\*\]|\[[^\]]+\]|%\d{2}|Cl|Br|[A-Za-z0-9\(\)\.\=\#\:\/\\])")
_DUMMY_TOKEN_RE = re.compile(r"^\[(\d+)\*\]$")
_EXISTING_RING_RE = re.compile(r"(%\d{2}|(?<!\[)\d(?!\*))")


def _atom_token_element(tok: str) -> str | None:
    if tok in _UNBRACKETED_ELEM_MAP:
        return _UNBRACKETED_ELEM_MAP[tok]
    if tok.startswith("[") and tok not in _SPECIAL_TOKENS:
        match = _BRACKET_ELEM_RE.match(tok)
        if match is not None:
            raw = match.group(1)
            if raw in {"Si", "Cl", "Br"}:
                return raw
            return raw.upper()
    return None


def _build_delta_table() -> tuple[np.ndarray, np.ndarray]:
    table = np.zeros((SAFE_VOCAB_SIZE, NUM_HEAVY_ELEMENTS), dtype=np.int16)
    is_atom = np.zeros((SAFE_VOCAB_SIZE,), dtype=bool)
    for idx, tok in enumerate(SAFE_VOCAB):
        elem = _atom_token_element(tok)
        if elem is not None:
            table[idx, _ELEM_TO_IDX[elem]] = 1
            is_atom[idx] = True
    return table, is_atom


DELTA_TABLE, TOKEN_IS_ATOM = _build_delta_table()
ELEMENT_TO_ATOM_TOKEN_IDS: dict[int, tuple[int, ...]] = {
    e_idx: tuple(int(i) for i in np.flatnonzero(DELTA_TABLE[:, e_idx] > 0))
    for e_idx in range(NUM_HEAVY_ELEMENTS)
}


def export_vocab_json(path: str | Path) -> Path:
    """Save fixed 128-token SAFE vocabulary and heavy-element delta metadata to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vocab_size": SAFE_VOCAB_SIZE,
        "heavy_elements": list(HEAVY_ELEMENTS),
        "tokens": list(SAFE_VOCAB),
        "token_elements": [_atom_token_element(tok) for tok in SAFE_VOCAB],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_vocab_json(path: str | Path) -> list[str]:
    """Load SAFE vocabulary JSON and verify exact parity with built-in 128-token table."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tokens = [str(t) for t in payload["tokens"]]
    if tuple(tokens) != SAFE_VOCAB:
        raise ValueError("Loaded SAFE vocabulary JSON does not match built-in 128-token SAFE_VOCAB")
    return tokens


def _tokenize_raw_smiles(smiles: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    for match in _SAFE_TOKEN_RE.finditer(smiles):
        if match.start() != pos:
            raise ValueError(f"Unrecognized SAFE/SMILES character in {smiles!r} at index {pos}")
        tokens.append(match.group(1))
        pos = match.end()
    if pos != len(smiles):
        raise ValueError(f"Unrecognized trailing character in {smiles!r} at index {pos}")
    return tokens


def tokenize_safe(safe_str: str, add_bos_eos: bool = True) -> list[int]:
    """Tokenize a SAFE/SMILES string into fixed 128-token vocabulary IDs."""
    raw_tokens = _tokenize_raw_smiles(safe_str.strip())
    ids: list[int] = [BOS_TOKEN_ID] if add_bos_eos else []
    for tok in raw_tokens:
        if tok not in TOKEN_TO_ID:
            raise ValueError(f"Token {tok!r} outside 128-token SAFE_VOCAB in {safe_str!r}")
        ids.append(TOKEN_TO_ID[tok])
    if add_bos_eos:
        ids.append(EOS_TOKEN_ID)
    return ids


def detokenize_safe(token_ids: Sequence[int]) -> str:
    """Decode token IDs back to SAFE/SMILES string, stopping cleanly at EOS/PAD."""
    parts: list[str] = []
    for raw_id in token_ids:
        tid = int(raw_id)
        if tid == BOS_TOKEN_ID:
            continue
        if tid in (EOS_TOKEN_ID, PAD_TOKEN_ID):
            break
        if tid == MASK_TOKEN_ID or not (0 <= tid < SAFE_VOCAB_SIZE):
            continue
        parts.append(ID_TO_TOKEN[tid])
    return "".join(parts)


def decode_safe(safe_str_or_ids: str | Sequence[int]) -> CanonicalStructure | None:
    """Parse a SAFE string or token ID sequence and canonicalize with RDKit 2026.03.3."""
    safe_str = (
        safe_str_or_ids
        if isinstance(safe_str_or_ids, str)
        else detokenize_safe(safe_str_or_ids)
    )
    if not safe_str:
        return None
    return canonicalize_mol_2d(safe_str)


def _splice_fragment_dummies(frag_smi: str, dummy_to_ring: Mapping[int, str]) -> str:
    """Replace terminal [k*] dummy tokens in fragment SMILES with SAFE ring closure tokens."""
    tokens = _tokenize_raw_smiles(frag_smi)
    out: list[list[object]] = []
    paren_stack: list[int | None] = []
    cur_atom_idx: int | None = None

    for tok in tokens:
        dum_match = _DUMMY_TOKEN_RE.match(tok)
        if dum_match is not None:
            dum_label = int(dum_match.group(1))
            if cur_atom_idx is None or dum_label not in dummy_to_ring:
                raise ValueError(f"Invalid dummy token {tok!r} in fragment {frag_smi!r}")
            rings_list = out[cur_atom_idx][2]
            assert isinstance(rings_list, list)
            rings_list.append(dummy_to_ring[dum_label])
            continue

        if tok == "(":
            paren_stack.append(cur_atom_idx)
            out.append(["SYN", "("])
            continue

        if tok == ")":
            if not paren_stack:
                raise ValueError(f"Unbalanced ')' in fragment {frag_smi!r}")
            cur_atom_idx = paren_stack.pop()
            if out and out[-1] == ["SYN", "("]:
                out.pop()
            else:
                out.append(["SYN", ")"])
            continue

        is_ring = tok.startswith("%") or (tok.isdigit() and len(tok) == 1)
        if is_ring:
            if cur_atom_idx is None:
                raise ValueError(f"Orphan ring token {tok!r} in fragment {frag_smi!r}")
            rings_list = out[cur_atom_idx][2]
            assert isinstance(rings_list, list)
            rings_list.append(tok)
            continue

        if _atom_token_element(tok) is not None:
            out.append(["ATOM", tok, []])
            cur_atom_idx = len(out) - 1
            continue

        out.append(["SYN", tok])

    rendered: list[str] = []
    for entry in out:
        if entry[0] == "ATOM":
            tok_str = entry[1]
            ring_toks = entry[2]
            assert isinstance(tok_str, str) and isinstance(ring_toks, list)
            rendered.append(tok_str + "".join(str(r) for r in ring_toks))
        else:
            rendered.append(str(entry[1]))
    return "".join(rendered)


def _max_ring_number(smiles: str) -> int:
    max_val = 9
    for match in _EXISTING_RING_RE.finditer(smiles):
        tok = match.group(1)
        num = int(tok[1:]) if tok.startswith("%") else int(tok)
        if num > max_val:
            max_val = num
    return max_val


def encode_safe(smiles_or_mol: str | Chem.Mol, max_cuts: int = 18) -> str:
    """Losslessly encode molecule to BRICS SAFE string preserving exact RDKit 2026.03.3 IK14."""
    raw_input = (
        smiles_or_mol
        if isinstance(smiles_or_mol, str)
        else Chem.MolToSmiles(smiles_or_mol, isomericSmiles=False, canonical=True)
    )
    canon = canonicalize_mol_2d(raw_input)
    if canon is None:
        raise ValueError(f"Invalid molecule for SAFE encoding: {raw_input!r}")

    mol = Chem.Mol(canon.mol)
    Chem.RemoveStereochemistry(mol)
    base_smi = canon.canonical_smiles

    # Find unique acyclic single BRICS bonds.
    bond_indices: list[int] = []
    seen_bonds: set[int] = set()
    for (u, v), _labels in BRICS.FindBRICSBonds(mol):
        bond = mol.GetBondBetweenAtoms(int(u), int(v))
        if (
            bond is not None
            and bond.GetBondType() == Chem.BondType.SINGLE
            and not bond.IsInRing()
            and bond.GetIdx() not in seen_bonds
        ):
            seen_bonds.add(bond.GetIdx())
            bond_indices.append(bond.GetIdx())

    if not bond_indices or max_cuts <= 0:
        tokenize_safe(base_smi, add_bos_eos=False)
        return base_smi

    # Cap cuts so BRICS ring indices fit within %10..%29 cleanly.
    start_ring = _max_ring_number(base_smi) + 1
    max_ring_slots = max(0, 29 - start_ring + 1)
    n_cuts = min(len(bond_indices), max_cuts, max_ring_slots)
    if n_cuts < 1:
        tokenize_safe(base_smi, add_bos_eos=False)
        return base_smi

    chosen_bonds = bond_indices[:n_cuts]
    dummy_labels = [(i + 1, i + 1) for i in range(n_cuts)]
    frag_mol = Chem.FragmentOnBonds(
        mol,
        chosen_bonds,
        addDummies=True,
        dummyLabels=dummy_labels,
    )
    frags = list(Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True))
    if len(frags) <= 1:
        tokenize_safe(base_smi, add_bos_eos=False)
        return base_smi

    # Sort descending by real heavy atom count so largest scaffold appears first.
    frags.sort(
        key=lambda f: (
            -sum(1 for a in f.GetAtoms() if a.GetAtomicNum() > 1),
            -f.GetNumAtoms(),
        )
    )

    dummy_to_ring: dict[int, str] = {
        i + 1: f"%{start_ring + i}" for i in range(n_cuts)
    }

    safe_blocks: list[str] = []
    try:
        for frag in frags:
            root_idx = next(
                (a.GetIdx() for a in frag.GetAtoms() if a.GetAtomicNum() > 0),
                -1,
            )
            if root_idx < 0:
                raise ValueError("Fragment without real atoms")
            frag_smi = Chem.MolToSmiles(
                frag,
                isomericSmiles=True,
                canonical=True,
                rootedAtAtom=root_idx,
            )
            spliced = _splice_fragment_dummies(frag_smi, dummy_to_ring)
            safe_blocks.append(spliced)

        candidate_safe = ".".join(safe_blocks)
        roundtrip = decode_safe(candidate_safe)
        if roundtrip is not None and roundtrip.ik14 == canon.ik14:
            tokenize_safe(candidate_safe, add_bos_eos=False)
            return candidate_safe
    except Exception:
        pass

    # Fallback cleanly to stereo-stripped single-block canonical SMILES when SAFE vocab/cuts clash.
    tokenize_safe(base_smi, add_bos_eos=False)
    return base_smi


def extract_safe_core_span(safe_str: str) -> tuple[str, list[int]]:
    """Extract primary scaffold block from a dot-separated SAFE string and its token IDs."""
    blocks = [b for b in safe_str.split(".") if b]
    core_block = blocks[0] if blocks else safe_str
    return core_block, tokenize_safe(core_block, add_bos_eos=False)


def formula_to_heavy_vec(
    formula: str | Mapping[str, int],
) -> tuple[np.ndarray, int, float]:
    """Convert neutral formula into 11-element heavy_vec, H count, and RDBE."""
    counts = parse_formula(formula) if isinstance(formula, str) else dict(formula)
    heavy_vec = np.zeros((NUM_HEAVY_ELEMENTS,), dtype=np.int32)
    for idx, elem in enumerate(HEAVY_ELEMENTS):
        heavy_vec[idx] = int(counts.get(elem, 0))
    h_count = int(counts.get("H", 0))
    rdbe = float(compute_rdbe(counts))
    return heavy_vec, h_count, rdbe


def compute_budget_allowed_mask(
    remaining_budget: np.ndarray,
    remaining_masks: int,
    allow_eos: bool = True,
    allow_pad: bool = True,
) -> np.ndarray:
    """Compute valid 128-token boolean mask enforcing deadlock-free budget Rules (i)-(iv)."""
    allow = np.ones((SAFE_VOCAB_SIZE,), dtype=bool)
    allow[BOS_TOKEN_ID] = False
    allow[MASK_TOKEN_ID] = False

    rem = np.asarray(remaining_budget, dtype=np.int64)
    rem_sum = int(rem.sum())
    if rem_sum < 0:
        raise ValueError(f"Negative remaining atom budget encountered: {rem.tolist()}")

    # Rule (i): forbid any heavy-atom token whose element budget is 0.
    zero_elem_idx = np.flatnonzero(rem <= 0)
    for e_idx in zero_elem_idx.tolist():
        for tok_id in ELEMENT_TO_ATOM_TOKEN_IDS[int(e_idx)]:
            allow[tok_id] = False

    if rem_sum == 0:
        # Rule (iii): once heavy-atom budget is exhausted, mask ALL heavy-atom tokens.
        allow[TOKEN_IS_ATOM] = False
        if not allow_eos:
            allow[EOS_TOKEN_ID] = False
        if not allow_pad:
            allow[PAD_TOKEN_ID] = False
    else:
        # Rule (iv): forbid <PAD> and <EOS> until every required heavy atom is committed.
        allow[PAD_TOKEN_ID] = False
        allow[EOS_TOKEN_ID] = False
        # Rule (ii): when remaining slots equal remaining atoms, mask ALL non-atom tokens.
        if remaining_masks <= rem_sum:
            allow[~TOKEN_IS_ATOM] = False

    if not np.any(allow):
        raise RuntimeError(
            f"Budget mask deadlock: rem_sum={rem_sum}, remaining_masks={remaining_masks}"
        )
    return allow


def _masked_confidence_and_sample(
    logits_1d: np.ndarray,
    allowed_mask: np.ndarray,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int = 0,
) -> tuple[float, int]:
    """Compute top-1 margin confidence and sample/select an allowed token."""
    masked = np.where(allowed_mask, logits_1d.astype(np.float64), -1.0e9)
    if top_k > 0 and int(np.sum(allowed_mask)) > top_k:
        thresh = float(np.partition(masked, -top_k)[-top_k])
        masked = np.where(masked >= thresh, masked, -1.0e9)

    temp = max(float(temperature), 1.0e-4)
    scaled = masked / temp
    scaled -= float(np.max(scaled))
    exp_v = np.where(allowed_mask & (masked > -1.0e8), np.exp(scaled), 0.0)
    z_sum = float(np.sum(exp_v))
    if z_sum <= 0.0 or not np.isfinite(z_sum):
        valid_idx = np.flatnonzero(allowed_mask)
        chosen = int(rng.choice(valid_idx))
        return 0.0, chosen

    probs = exp_v / z_sum
    if probs.size >= 2:
        top2 = np.partition(probs, -2)[-2:]
        margin = float(top2[-1] - top2[-2])
    else:
        margin = float(probs[0])

    if temperature <= 1.0e-5:
        chosen = int(np.argmax(probs))
    else:
        chosen = int(rng.choice(SAFE_VOCAB_SIZE, p=probs))
    return margin, chosen


def sequential_budget_commit_step(
    logits_seq: np.ndarray,
    token_ids: np.ndarray,
    mask_positions: np.ndarray,
    remaining_budget: np.ndarray,
    num_to_commit: int,
    rng: np.random.Generator | None = None,
    temperature: float = 1.0,
    top_k: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Commit up to num_to_commit masked tokens sequentially with immediate budget updates."""
    gen = np.random.default_rng() if rng is None else rng
    out_ids = np.array(token_ids, dtype=np.int64, copy=True)
    rem = np.array(remaining_budget, dtype=np.int64, copy=True)
    open_pos = [int(p) for p in mask_positions.tolist()]
    steps = min(max(int(num_to_commit), 0), len(open_pos))

    for _ in range(steps):
        m_rem = len(open_pos)
        id_list = out_ids.tolist()
        rightmost_content = max(
            (
                idx_t
                for idx_t, tid in enumerate(id_list)
                if tid not in (PAD_TOKEN_ID, EOS_TOKEN_ID, MASK_TOKEN_ID)
            ),
            default=0,
        )
        leftmost_term = min(
            (idx_t for idx_t, tid in enumerate(id_list) if tid in (PAD_TOKEN_ID, EOS_TOKEN_ID)),
            default=len(id_list),
        )

        best_list_idx = 0
        best_margin = -1.0e9
        best_tok = PAD_TOKEN_ID
        best_allow = compute_budget_allowed_mask(rem, remaining_masks=m_rem)
        for i_pos, seq_pos in enumerate(open_pos):
            if seq_pos > leftmost_term and int(rem.sum()) == 0:
                allow_pos = np.zeros((SAFE_VOCAB_SIZE,), dtype=bool)
                allow_pos[PAD_TOKEN_ID] = True
                allow_pos[EOS_TOKEN_ID] = True
            else:
                can_term = seq_pos > rightmost_content
                allow_pos = compute_budget_allowed_mask(
                    rem,
                    remaining_masks=m_rem,
                    allow_eos=can_term,
                    allow_pad=can_term,
                )

            masked = np.where(allow_pos, logits_seq[seq_pos].astype(np.float64), -1.0e9)
            scaled = masked - float(np.max(masked))
            exp_v = np.where(allow_pos, np.exp(scaled), 0.0)
            probs = exp_v / max(float(np.sum(exp_v)), 1.0e-12)
            top2 = np.partition(probs, -2)[-2:] if probs.size >= 2 else probs
            margin = float(top2[-1] - top2[-2]) if probs.size >= 2 else float(probs[0])
            if margin > best_margin:
                best_margin = margin
                best_list_idx = i_pos
                best_tok = int(np.argmax(probs))
                best_allow = allow_pos

        commit_pos = open_pos.pop(best_list_idx)
        if temperature > 1.0e-5:
            _m, sampled_tok = _masked_confidence_and_sample(
                logits_seq[commit_pos],
                best_allow,
                rng=gen,
                temperature=temperature,
                top_k=top_k,
            )
            chosen_tok = sampled_tok
        else:
            chosen_tok = best_tok

        out_ids[commit_pos] = chosen_tok
        rem = rem - DELTA_TABLE[chosen_tok].astype(np.int64)
        if int(rem.min()) < 0:
            raise RuntimeError("Budget underflow after constrained token selection")
    return out_ids, rem


def sequential_budget_commit_sample_from_logits(
    target_heavy_vec: np.ndarray,
    logit_fn: Callable[[np.ndarray, int, int], np.ndarray],
    max_seq_len: int = 160,
    num_steps: int = 16,
    scaffold_token_ids: Sequence[int] | None = None,
    rng: np.random.Generator | None = None,
    temperature: float = 1.0,
    top_k: int = 0,
) -> list[int]:
    """Run iterative denoising schedule guaranteeing 100% heavy-atom exactness & 0 deadlocks."""
    gen = np.random.default_rng() if rng is None else rng
    target = np.asarray(target_heavy_vec, dtype=np.int64)
    total_target = int(target.sum())

    prefix: list[int] = [BOS_TOKEN_ID]
    rem = target.copy()
    if scaffold_token_ids:
        scaf_clean = [
            int(t)
            for t in scaffold_token_ids
            if int(t) not in (PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID, MASK_TOKEN_ID)
        ]
        scaf_h = np.zeros((NUM_HEAVY_ELEMENTS,), dtype=np.int64)
        for tid in scaf_clean:
            scaf_h += DELTA_TABLE[tid].astype(np.int64)
        diff = target - scaf_h
        if np.all(diff >= 0) and (len(scaf_clean) + int(diff.sum()) + 2 <= max_seq_len):
            prefix.extend(scaf_clean)
            rem = diff

    rem_atoms = int(rem.sum())
    min_needed = len(prefix) + rem_atoms + 1
    if max_seq_len < min_needed:
        raise ValueError(
            f"max_seq_len={max_seq_len} too small for prefix+atoms={min_needed} "
            f"(target heavy atoms={total_target})"
        )

    # Allocate flexible sequence canvas with room for branches/rings + trailing EOS.
    desired_masks = max(rem_atoms + 2, int(round(1.8 * rem_atoms)) + 8)
    n_masks = min(desired_masks, max_seq_len - len(prefix) - 1)
    n_masks = max(n_masks, rem_atoms)
    seq_len = len(prefix) + n_masks + 1

    token_ids = np.full((seq_len,), MASK_TOKEN_ID, dtype=np.int64)
    token_ids[: len(prefix)] = np.asarray(prefix, dtype=np.int64)
    token_ids[-1] = EOS_TOKEN_ID

    total_steps = max(int(num_steps), 1)
    for step_idx in range(total_steps):
        mask_pos = np.flatnonzero(token_ids == MASK_TOKEN_ID)
        if mask_pos.size == 0:
            break
        steps_left = total_steps - step_idx
        n_commit = (
            int(mask_pos.size)
            if steps_left <= 1
            else max(1, int(np.ceil(float(mask_pos.size) / float(steps_left))))
        )
        logits_seq = np.asarray(logit_fn(token_ids, step_idx, total_steps), dtype=np.float32)
        if logits_seq.shape != (seq_len, SAFE_VOCAB_SIZE):
            raise ValueError(
                f"Expected logits shape ({seq_len}, {SAFE_VOCAB_SIZE}), got {logits_seq.shape}"
            )
        token_ids, rem = sequential_budget_commit_step(
            logits_seq=logits_seq,
            token_ids=token_ids,
            mask_positions=mask_pos,
            remaining_budget=rem,
            num_to_commit=n_commit,
            rng=gen,
            temperature=temperature,
            top_k=top_k,
        )

    if int(rem.sum()) != 0:
        raise RuntimeError(f"Post-sampling residual atom budget non-zero: {rem.tolist()}")
    return [int(x) for x in token_ids.tolist()]


__all__ = [
    "BOS_TOKEN",
    "BOS_TOKEN_ID",
    "DELTA_TABLE",
    "ELEMENT_TO_ATOM_TOKEN_IDS",
    "EOS_TOKEN",
    "EOS_TOKEN_ID",
    "ID_TO_TOKEN",
    "MASK_TOKEN",
    "MASK_TOKEN_ID",
    "PAD_TOKEN",
    "PAD_TOKEN_ID",
    "SAFE_VOCAB",
    "SAFE_VOCAB_SIZE",
    "TOKEN_IS_ATOM",
    "TOKEN_TO_ID",
    "compute_budget_allowed_mask",
    "decode_safe",
    "detokenize_safe",
    "encode_safe",
    "export_vocab_json",
    "extract_safe_core_span",
    "formula_to_heavy_vec",
    "load_vocab_json",
    "sequential_budget_commit_sample_from_logits",
    "sequential_budget_commit_step",
    "tokenize_safe",
]
