"""
Uncertainty-Weighted Multi-Task Loss (Kendall et al., 1705.07115).

Implements the homoscedastic uncertainty formulation for automatic loss weighting:
  L_total(W, σ) ≈ Σ_i [ (1/(k_i σ_i²)) * L_i(W) + log(σ_i) ]

Where:
  - k_i = 2 for regression-like tasks (cox): (1/(2σ²))*L + log(σ)
  - k_i = 1 for classification tasks (seg, T, N): (1/(σ²))*L + log(σ)

Segmentation is dice+CE (classification-style). The σ parameters are learned
and represent task uncertainty. Higher σ = more uncertainty = lower weight.

Reference: Multi-Task Learning Using Uncertainty to Weigh Losses for Scene
Geometry and Semantics (Kendall, Gal, Cipolla), CVPR 2018.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class UncertaintyLossConfig:
    """Configuration for uncertainty-weighted loss."""
    # Initial values for log(σ) - σ = exp(log_sigma), so log_sigma=0 → σ=1
    init_log_sigma_seg: float = 0.0
    init_log_sigma_t: float = 0.0
    init_log_sigma_n: float = 0.0
    init_log_sigma_cox: float = 0.0

    # Cap on log(σ) to prevent task starvation (Kendall can downweight hard tasks
    # until they get almost no gradient). max_log_sigma=1.6 → σ≤5 → weight≥1/25.
    max_log_sigma: float = 1.6  # σ capped at ~5; set to float('inf') to disable


class UncertaintyWeightedLoss(nn.Module):
    """
    Multi-task loss with learned uncertainty weighting (Kendall et al. 1705.07115).

    Implements:
      L_total = (1/(σ_seg²))*L_seg + log(σ_seg)
              + (1/(σ_T²))*L_T + log(σ_T)
              + (1/(σ_N²))*L_N + log(σ_N)
              + (1/(2σ_cox²))*L_cox + log(σ_cox)

    Task mapping:
      - L_seg: Segmentation (dice + CE) - classification, k=1
      - L_T:   T-stage classification loss
      - L_N:   N-stage classification loss
      - L_cox: Cox PH loss - regression, k=2

    The σ parameters are learned as log(σ) to ensure positivity.
    """

    def __init__(self, cfg: Optional[UncertaintyLossConfig] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else UncertaintyLossConfig()

        # Learnable log(σ) parameters. σ = exp(log_sigma) > 0
        self.log_sigma_seg = nn.Parameter(
            torch.tensor(self.cfg.init_log_sigma_seg, dtype=torch.float32)
        )
        self.log_sigma_t = nn.Parameter(
            torch.tensor(self.cfg.init_log_sigma_t, dtype=torch.float32)
        )
        self.log_sigma_n = nn.Parameter(
            torch.tensor(self.cfg.init_log_sigma_n, dtype=torch.float32)
        )
        self.log_sigma_cox = nn.Parameter(
            torch.tensor(self.cfg.init_log_sigma_cox, dtype=torch.float32)
        )

    def _weighted_term(
        self,
        loss: torch.Tensor,
        log_sigma: torch.Tensor,
        use_factor_2: bool,
    ) -> torch.Tensor:
        """
        Compute (1/(k*σ²))*L + log(σ) where k=2 if use_factor_2 else 1.
        """
        sigma = torch.exp(log_sigma)
        sigma_sq = sigma ** 2
        if use_factor_2:
            # Regression-like: 1/(2σ²) * L + log(σ)
            weight = 1.0 / (2.0 * sigma_sq)
        else:
            # Classification: 1/(σ²) * L + log(σ)
            weight = 1.0 / sigma_sq
        return weight * loss + log_sigma

    def forward(
        self,
        L_seg: torch.Tensor,
        L_t: torch.Tensor,
        L_n: torch.Tensor,
        L_cox: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute uncertainty-weighted total loss.

        Args:
            L_seg: Segmentation loss (dice + CE)
            L_t: T-stage classification loss
            L_n: N-stage classification loss
            L_cox: Cox PH survival loss

        Returns:
            total_loss: Weighted sum
            losses_dict: Dict with total, per-task weighted terms, and sigma values
        """
        device = L_seg.device

        # Ensure all losses are on same device and have gradients
        L_seg = L_seg.to(device)
        L_t = L_t.to(device)
        L_n = L_n.to(device)
        L_cox = L_cox.to(device)

        # Align log_sigma to device and clamp to prevent task starvation
        max_log = self.cfg.max_log_sigma
        log_sigma_seg = self.log_sigma_seg.to(device)
        log_sigma_t = self.log_sigma_t.to(device)
        log_sigma_n = self.log_sigma_n.to(device)
        log_sigma_cox = self.log_sigma_cox.to(device)
        if max_log < float("inf"):
            log_sigma_seg = torch.clamp(log_sigma_seg, max=max_log)
            log_sigma_t = torch.clamp(log_sigma_t, max=max_log)
            log_sigma_n = torch.clamp(log_sigma_n, max=max_log)
            log_sigma_cox = torch.clamp(log_sigma_cox, max=max_log)

        # Seg, T, N: use 1/(σ²) (classification)
        term_seg = self._weighted_term(L_seg, log_sigma_seg, use_factor_2=False)
        term_t = self._weighted_term(L_t, log_sigma_t, use_factor_2=False)
        term_n = self._weighted_term(L_n, log_sigma_n, use_factor_2=False)
        # Cox: use 1/(2σ²) (regression-like)
        term_cox = self._weighted_term(L_cox, log_sigma_cox, use_factor_2=True)

        total = term_seg + term_t + term_n + term_cox

        losses_dict = {
            "loss_total": total.detach(),
            "loss_seg": L_seg.detach(),
            "loss_t": L_t.detach(),
            "loss_n": L_n.detach(),
            "loss_cox": L_cox.detach(),
            "term_seg": term_seg.detach(),
            "term_t": term_t.detach(),
            "term_n": term_n.detach(),
            "term_cox": term_cox.detach(),
            "sigma_seg": torch.exp(log_sigma_seg).detach(),
            "sigma_t": torch.exp(log_sigma_t).detach(),
            "sigma_n": torch.exp(log_sigma_n).detach(),
            "sigma_cox": torch.exp(log_sigma_cox).detach(),
        }

        return total, losses_dict

    def get_sigmas(self) -> Dict[str, float]:
        """Return current σ values (for logging)."""
        with torch.no_grad():
            return {
                "sigma_seg": float(torch.exp(self.log_sigma_seg)),
                "sigma_t": float(torch.exp(self.log_sigma_t)),
                "sigma_n": float(torch.exp(self.log_sigma_n)),
                "sigma_cox": float(torch.exp(self.log_sigma_cox)),
            }
