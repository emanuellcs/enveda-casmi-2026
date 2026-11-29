"""Unified Bidirectional World Model (~68.2M parameters) and composite multi-task losses."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from specworld.models.forward_simulator import (
    ForwardSimOutput,
    SubformulaForwardSimulator,
    compute_forward_loss,
    renormalize_physical_probs,
)
from specworld.models.graph_backbone import CleavageGraphBackbone, GraphBackboneOutput
from specworld.models.layers import ConditionEncoder, WorldModelConfig
from specworld.models.peak_encoder import PeakEncoder, PeakEncoderOutput
from specworld.models.set_fusion import InterSpectrumSetFusion, SetFusionOutput


@dataclass(frozen=True)
class WorldModelLossOutput:
    """Outputs and scalar loss decomposition emitted by UnifiedWorldModel.compute_losses."""

    total_loss: torch.Tensor
    loss_cl: torch.Tensor
    loss_fwd: torch.Tensor
    loss_fp: torch.Tensor
    loss_xspec: torch.Tensor
    loss_aux: torch.Tensor
    metrics: dict[str, float]
    z_mol: torch.Tensor
    z_graph: torch.Tensor
    fwd_out: ForwardSimOutput


def infer_spec_to_mol(
    bag_spec_indices: torch.Tensor,
    bag_mask: torch.Tensor,
    b_spec: int,
) -> torch.Tensor:
    """Map every spectrum row [0..b_spec-1] to its parent molecule index in [0..B_mol-1]."""
    spec_to_mol = torch.zeros((b_spec,), dtype=torch.int64, device=bag_mask.device)
    mol_ids = (
        torch.arange(bag_mask.shape[0], dtype=torch.int64, device=bag_mask.device)
        .unsqueeze(1)
        .expand_as(bag_mask)
    )
    valid_s = bag_spec_indices[bag_mask].clamp(0, max(b_spec - 1, 0))
    spec_to_mol[valid_s] = mol_ids[bag_mask]
    return spec_to_mol


class UnifiedWorldModel(nn.Module):
    """Bidirectional MS/MS World Model coupling Inverse Encoder, 2D Graph, and F_phi."""

    fp_pos_weight: torch.Tensor

    def __init__(self, cfg: WorldModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = WorldModelConfig() if cfg is None else cfg

        self.condition_encoder = ConditionEncoder(d_model=self.cfg.d_model)
        self.peak_encoder = PeakEncoder(self.cfg)
        self.set_fusion = InterSpectrumSetFusion(self.cfg)
        self.graph_backbone = CleavageGraphBackbone(self.cfg)
        self.forward_simulator = SubformulaForwardSimulator(self.cfg)

        self.log_logit_scale = nn.Parameter(
            torch.tensor(math.log(self.cfg.logit_scale_init), dtype=torch.float32)
        )
        self.register_buffer(
            "fp_pos_weight",
            torch.ones((self.cfg.fp_bits,), dtype=torch.float32),
        )

        # Frozen EMA single-spectrum encoders used as targets for L_xspec.
        self.ema_condition_encoder = copy.deepcopy(self.condition_encoder)
        self.ema_peak_encoder = copy.deepcopy(self.peak_encoder)
        for mod in (self.ema_condition_encoder, self.ema_peak_encoder):
            mod.eval()
            for param in mod.parameters():
                param.requires_grad_(False)

    def set_fp_bit_priors(self, pi_d: torch.Tensor) -> None:
        """Set inverse-sqrt Bayesian bit positive weights min(5.0, sqrt((1 - pi)/(pi + 1e-4)))."""
        pi = pi_d.detach().to(device=self.fp_pos_weight.device, dtype=torch.float32)
        pi = pi.clamp(0.0, 1.0 - 1.0e-6)
        w_d = torch.sqrt((1.0 - pi) / (pi + 1.0e-4)).clamp(max=5.0)
        self.fp_pos_weight.copy_(w_d)

    @torch.no_grad()
    def update_ema(self, decay: float | None = None) -> None:
        """Update frozen EMA encoders in-place from trainable weights."""
        d = float(self.cfg.ema_decay if decay is None else decay)
        pairs = [
            (self.ema_condition_encoder, self.condition_encoder),
            (self.ema_peak_encoder, self.peak_encoder),
        ]
        for ema_mod, src_mod in pairs:
            ema_mod.eval()
            for p_ema, p_src in zip(ema_mod.parameters(), src_mod.parameters(), strict=True):
                p_ema.data.mul_(d).add_(p_src.data, alpha=1.0 - d)
            for b_ema, b_src in zip(ema_mod.buffers(), src_mod.buffers(), strict=True):
                b_ema.data.copy_(b_src.data)

    def parameter_breakdown(self) -> dict[str, int]:
        """Return trainable parameter counts by submodule (excluding frozen EMA weights)."""
        counts = {
            "condition_encoder": sum(
                p.numel() for p in self.condition_encoder.parameters() if p.requires_grad
            ),
            "peak_encoder": sum(
                p.numel() for p in self.peak_encoder.parameters() if p.requires_grad
            ),
            "set_fusion": sum(
                p.numel() for p in self.set_fusion.parameters() if p.requires_grad
            ),
            "graph_backbone": sum(
                p.numel() for p in self.graph_backbone.parameters() if p.requires_grad
            ),
            "forward_simulator": sum(
                p.numel() for p in self.forward_simulator.parameters() if p.requires_grad
            ),
            "other": int(self.log_logit_scale.numel() if self.log_logit_scale.requires_grad else 0),
        }
        counts["total"] = sum(counts.values())
        return counts

    def encode_spectra_bag(
        self, batch: Mapping[str, Any]
    ) -> tuple[torch.Tensor, PeakEncoderOutput, SetFusionOutput]:
        """Encode spectrum bag into condition vectors, per-spectrum latents, and z_mol."""
        cond_e = self.condition_encoder(
            cond_adduct=batch["cond_adduct"],
            cond_pol=batch["cond_pol"],
            cond_inst=batch["cond_inst"],
            ce_values=batch["ce_values"],
            ce_mask=batch["ce_mask"],
            ce_flags=batch["ce_flags"],
            base_peak_feats=batch["base_peak_feats"],
            precursor_mz=batch["precursor_mz"],
        )
        peak_out = self.peak_encoder(
            mzs=batch["mzs"],
            intensities=batch["intensities"],
            peak_flags=batch["peak_flags"],
            peak_valid_mask=batch["peak_valid_mask"],
            precursor_mz=batch["precursor_mz"],
            cond_e=cond_e,
        )
        set_out = self.set_fusion(
            slots=peak_out.slots,
            bag_spec_indices=batch["bag_spec_indices"],
            bag_mask=batch["bag_mask"],
            cond_adduct=batch["cond_adduct"],
            cond_pol=batch["cond_pol"],
            precursor_mz=batch["precursor_mz"],
            ce_values=batch["ce_values"],
            ce_mask=batch["ce_mask"],
            ce_flags=batch["ce_flags"],
            base_peak_feats=batch["base_peak_feats"],
            peak_valid_mask=batch["peak_valid_mask"],
        )
        return cond_e, peak_out, set_out

    def encode_graphs(self, batch: Mapping[str, Any]) -> GraphBackboneOutput:
        """Encode candidate 2D molecular graphs into atom/bond embeddings and z_graph."""
        return self.graph_backbone(
            node_feats=batch["node_feats"],
            node_mask=batch["node_mask"],
            edge_feats=batch["edge_feats"],
            spd_mat=batch["spd_mat"],
            bond_index=batch["bond_index"],
            bond_feats=batch["bond_feats"],
            bond_mask=batch["bond_mask"],
        )

    def forward_simulate(
        self,
        batch: Mapping[str, Any],
        graph_out: GraphBackboneOutput,
        cond_e: torch.Tensor | None = None,
        spec_to_mol: torch.Tensor | None = None,
        renormalize_physical: bool = False,
    ) -> ForwardSimOutput:
        """Run SubformulaForwardSimulator across batch spectra with optional p_unexp drop."""
        if cond_e is None:
            cond_e = self.condition_encoder(
                cond_adduct=batch["cond_adduct"],
                cond_pol=batch["cond_pol"],
                cond_inst=batch["cond_inst"],
                ce_values=batch["ce_values"],
                ce_mask=batch["ce_mask"],
                ce_flags=batch["ce_flags"],
                base_peak_feats=batch["base_peak_feats"],
                precursor_mz=batch["precursor_mz"],
            )
        b_spec = int(cond_e.shape[0])
        if spec_to_mol is None:
            spec_to_mol = infer_spec_to_mol(
                batch["bag_spec_indices"], batch["bag_mask"], b_spec=b_spec
            )

        out = self.forward_simulator(
            v_a=graph_out.v_a,
            e_ab=graph_out.e_ab,
            z_graph=graph_out.z_graph,
            node_mask=batch["node_mask"],
            bond_mask=batch["bond_mask"],
            basis_atom_masks=batch["basis_atom_masks"],
            basis_bond_masks=batch["basis_bond_masks"],
            basis_rep_valid=batch["basis_rep_valid"],
            basis_slot_meta=batch["basis_slot_meta"],
            basis_valid=batch["basis_valid"],
            parent_heavy_counts=batch["parent_heavy_counts"],
            parent_h_count=batch["parent_h_count"],
            basis_heavy_counts=batch["basis_heavy_counts"],
            basis_h_anchor=batch["basis_h_anchor"],
            basis_heavy_mass=batch["basis_heavy_mass"],
            basis_tier=batch["basis_tier"],
            basis_nl_id=batch["basis_nl_id"],
            basis_is_adduct_ion=batch["basis_is_adduct_ion"],
            spec_to_mol=spec_to_mol,
            cond_e=cond_e,
            cond_adduct=batch["cond_adduct"],
            cond_pol=batch["cond_pol"],
            cond_inst=batch["cond_inst"],
            ce_values=batch["ce_values"],
            ce_mask=batch["ce_mask"],
            ce_flags=batch["ce_flags"],
            base_peak_feats=batch["base_peak_feats"],
            precursor_mz=batch["precursor_mz"],
            condition_encoder=self.condition_encoder,
        )
        if renormalize_physical:
            p_phys = renormalize_physical_probs(out.p_cell)
            return ForwardSimOutput(
                p_cell=p_phys,
                p_unexp=torch.zeros_like(out.p_unexp),
                beta=out.beta,
                ion_grid=out.ion_grid,
            )
        return out

    @torch.no_grad()
    def _encode_ema_targets(
        self, batch: Mapping[str, Any], spec_indices: torch.Tensor
    ) -> torch.Tensor:
        self.ema_condition_encoder.eval()
        self.ema_peak_encoder.eval()
        cond_e = self.ema_condition_encoder(
            cond_adduct=batch["cond_adduct"][spec_indices],
            cond_pol=batch["cond_pol"][spec_indices],
            cond_inst=batch["cond_inst"][spec_indices],
            ce_values=batch["ce_values"][spec_indices],
            ce_mask=batch["ce_mask"][spec_indices],
            ce_flags=batch["ce_flags"][spec_indices],
            base_peak_feats=batch["base_peak_feats"][spec_indices],
            precursor_mz=batch["precursor_mz"][spec_indices],
        )
        peak_out = self.ema_peak_encoder(
            mzs=batch["mzs"][spec_indices],
            intensities=batch["intensities"][spec_indices],
            peak_flags=batch["peak_flags"][spec_indices],
            peak_valid_mask=batch["peak_valid_mask"][spec_indices],
            precursor_mz=batch["precursor_mz"][spec_indices],
            cond_e=cond_e,
        )
        return peak_out.z_spec.detach()

    def compute_losses(
        self,
        batch: Mapping[str, Any],
        queue_z: torch.Tensor | None = None,
        queue_mask: torch.Tensor | None = None,
    ) -> WorldModelLossOutput:
        """Run full bidirectional forward pass and compute L_CL, L_fwd, L_fp, L_xspec, L_aux."""
        cond_e, peak_out, set_out = self.encode_spectra_bag(batch)
        graph_out = self.encode_graphs(batch)

        b_spec = int(cond_e.shape[0])
        b_mol = int(set_out.z_mol.shape[0])
        spec_to_mol = infer_spec_to_mol(batch["bag_spec_indices"], batch["bag_mask"], b_spec=b_spec)
        fwd_out = self.forward_simulate(
            batch, graph_out=graph_out, cond_e=cond_e, spec_to_mol=spec_to_mol
        )

        # 1. Symmetric InfoNCE (with optional Stage B Bio-Core hard-negative isomer queue).
        scale = torch.clamp(
            self.log_logit_scale.float().exp(),
            min=self.cfg.logit_scale_min,
            max=self.cfg.logit_scale_max,
        )
        z_m = set_out.z_mol.float()
        z_g = graph_out.z_graph.float()
        logits_mg = scale * torch.matmul(z_m, z_g.transpose(0, 1))
        targets = torch.arange(b_mol, dtype=torch.int64, device=z_m.device)

        if queue_z is not None and queue_mask is not None and int(queue_z.shape[1]) > 0:
            q_safe = torch.where(
                queue_mask.unsqueeze(-1),
                torch.nan_to_num(queue_z.float(), nan=0.0, posinf=0.0, neginf=0.0),
                0.0,
            )
            logits_mq = scale * torch.bmm(z_m.unsqueeze(1), q_safe.transpose(1, 2)).squeeze(1)
            logits_mq = logits_mq.masked_fill(~queue_mask, float("-inf"))
            logits_m_all = torch.cat([logits_mg, logits_mq], dim=-1)
        else:
            logits_m_all = logits_mg

        loss_cl = 0.5 * (
            F.cross_entropy(logits_m_all, targets)
            + F.cross_entropy(logits_mg.transpose(0, 1), targets)
        )
        # Align single-spectrum latents z_spec to z_graph (trains Engine A & EMA xSpec target).
        z_spec_target = z_g[spec_to_mol].detach()
        loss_spec_align = (
            1.0 - F.cosine_similarity(peak_out.z_spec.float(), z_spec_target, dim=-1)
        ).mean()
        loss_cl = loss_cl + 0.1 * loss_spec_align

        # 2. Subformula-basis physics Forward loss (L_fwd).
        loss_fwd, fwd_metrics = compute_forward_loss(
            p_cell=fwd_out.p_cell,
            p_unexp=fwd_out.p_unexp,
            beta=fwd_out.beta,
            ion_grid=fwd_out.ion_grid,
            target_mzs=batch["target_mzs"],
            target_probs=batch["target_probs"],
            target_valid_mask=batch["target_valid_mask"],
            quality_weight=batch["quality_weight"],
            match_ppm=self.cfg.fwd_match_ppm,
            match_min_da=self.cfg.fwd_match_min_da,
            cov_gate=self.cfg.fwd_cov_gate,
            eps=self.cfg.fwd_eps,
        )

        # 3. Weighted 4096-bit Bayesian Fingerprint loss (L_fp).
        fp_target = batch["fp_bits"].float()
        loss_fp = F.binary_cross_entropy_with_logits(
            set_out.fp_logits.float(),
            fp_target,
            pos_weight=self.fp_pos_weight.float(),
        )

        # 4. Cross-spectrum masked latent prediction (L_xspec) on S_u >= 2 bags.
        bag_mask = batch["bag_mask"]
        bag_spec_indices = batch["bag_spec_indices"]
        bag_sizes = bag_mask.sum(dim=-1)
        elig_idxs = torch.nonzero(bag_sizes >= 2, as_tuple=False).flatten()
        if elig_idxs.numel() > 0:
            n_elig = int(elig_idxs.shape[0])
            s_max = int(bag_mask.shape[1])
            scores = torch.where(
                bag_mask[elig_idxs],
                torch.rand((n_elig, s_max), device=bag_mask.device),
                -1.0,
            )
            hold_slot = scores.argmax(dim=-1)
            hold_spec_idx = bag_spec_indices[elig_idxs, hold_slot].clamp(0, max(b_spec - 1, 0))

            loo_mask = bag_mask[elig_idxs].clone()
            loo_mask.scatter_(1, hold_slot.unsqueeze(1), False)

            set_loo = self.set_fusion(
                slots=peak_out.slots,
                bag_spec_indices=bag_spec_indices[elig_idxs],
                bag_mask=loo_mask,
                cond_adduct=batch["cond_adduct"],
                cond_pol=batch["cond_pol"],
                precursor_mz=batch["precursor_mz"],
                ce_values=batch["ce_values"],
                ce_mask=batch["ce_mask"],
                ce_flags=batch["ce_flags"],
                base_peak_feats=batch["base_peak_feats"],
                peak_valid_mask=batch["peak_valid_mask"],
            )
            z_pred = self.set_fusion.predict_cross_spectrum(
                set_loo.z_mol,
                cond_e[hold_spec_idx].to(dtype=set_loo.z_mol.dtype),
            )
            z_ema_target = self._encode_ema_targets(batch, hold_spec_idx)
            cos_x = F.cosine_similarity(z_pred.float(), z_ema_target.float(), dim=-1)
            loss_xspec = (1.0 - cos_x).mean()
        else:
            loss_xspec = set_out.z_mol.float().sum() * 0.0

        # 5. Auxiliary chemical priors loss (10 elem BCE + 10 count SmoothL1 + 12 desc SmoothL1).
        aux_p = set_out.aux_preds.float()
        aux_t = batch["aux_targets"].float()
        loss_aux_elem = F.binary_cross_entropy_with_logits(aux_p[:, :10], aux_t[:, :10])
        loss_aux_cnt = F.smooth_l1_loss(aux_p[:, 10:20], aux_t[:, 10:20], beta=0.25)
        loss_aux_desc = F.smooth_l1_loss(aux_p[:, 20:32], aux_t[:, 20:32], beta=0.25)
        loss_aux = loss_aux_elem + loss_aux_cnt + loss_aux_desc

        w = self.cfg.loss_weights
        total = (
            w.cl * loss_cl
            + w.fwd * loss_fwd
            + w.fp * loss_fp
            + w.xspec * loss_xspec
            + w.aux * loss_aux
        )

        with torch.no_grad():
            top1_acc = float((logits_mg.argmax(dim=-1) == targets).float().mean().item())
            metrics: dict[str, float] = {
                "total_loss": float(total.item()),
                "loss_cl": float(loss_cl.item()),
                "loss_fwd": float(loss_fwd.item()),
                "loss_fp": float(loss_fp.item()),
                "loss_xspec": float(loss_xspec.item()),
                "loss_aux": float(loss_aux.item()),
                "cl_top1_acc": top1_acc,
                "logit_scale": float(scale.item()),
                "xspec_active_frac": float(elig_idxs.numel() / max(b_mol, 1)),
            }
            for k, val in fwd_metrics.items():
                metrics[k] = float(val.item())

        return WorldModelLossOutput(
            total_loss=total,
            loss_cl=loss_cl,
            loss_fwd=loss_fwd,
            loss_fp=loss_fp,
            loss_xspec=loss_xspec,
            loss_aux=loss_aux,
            metrics=metrics,
            z_mol=set_out.z_mol,
            z_graph=graph_out.z_graph,
            fwd_out=fwd_out,
        )
