"""
Loss Functions for GenoPINN.

Implements the composite loss function:

    L_total = L_data + λ₁·L_physics + λ₂·L_reg

Where:
    L_data    = MSE between predicted and experimental permeability
    L_physics = MSE of Fick's Law PDE residual at collocation points
    L_reg     = L1 sparsity on ∂D_eff/∂φ + L2 weight decay

The physics loss enforces the Second Law of Fick as a soft constraint,
while the sparsity regularization ensures only the most relevant ADME
genes contribute to D_eff (biological interpretability).
"""

from __future__ import annotations

import logging
from typing import Optional, Dict

import torch
import torch.nn as nn

from genopinn.config import PINN_CONFIG

logger = logging.getLogger(__name__)


class GenoPINNLoss(nn.Module):
    """
    Composite loss function for GenoPINN training.

    L_total = L_data + λ₁·L_physics + λ₂·L_reg

    Parameters
    ----------
    lambda_physics : float
        Weight for the PDE residual loss (λ₁).
    lambda_reg : float
        Weight for the regularization loss (λ₂).
    lambda_sparsity : float
        Weight for L1 sparsity on genomic gradient (λ₃, part of L_reg).
    """

    def __init__(
        self,
        lambda_physics: float = PINN_CONFIG.lambda_physics,
        lambda_reg: float = PINN_CONFIG.lambda_reg,
        lambda_sparsity: float = PINN_CONFIG.lambda_sparsity,
    ):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.lambda_reg = lambda_reg
        self.lambda_sparsity = lambda_sparsity
        self.mse = nn.MSELoss()

    def compute_data_loss(
        self,
        perm_pred: torch.Tensor,
        perm_exp: torch.Tensor,
    ) -> torch.Tensor:
        """
        L_data: MSE between predicted and experimental permeability.

        L_data = (1/N) Σᵢ (P_pred,i - P_exp,i)²

        Parameters
        ----------
        perm_pred : torch.Tensor
            Predicted log permeability, shape (N,) or (N, 1).
        perm_exp : torch.Tensor
            Experimental log permeability, shape (N,) or (N, 1).

        Returns
        -------
        torch.Tensor
            Scalar data loss.
        """
        return self.mse(perm_pred.squeeze(), perm_exp.squeeze())

    def compute_physics_loss(
        self,
        residuals: torch.Tensor,
    ) -> torch.Tensor:
        """
        L_physics: MSE of the Fick's Law PDE residual.

        L_physics = (1/M) Σⱼ (∂Cⱼ/∂t - D_eff · ∂²Cⱼ/∂x²)²

        Parameters
        ----------
        residuals : torch.Tensor
            PDE residual values at collocation points, shape (M,) or (M, 1).

        Returns
        -------
        torch.Tensor
            Scalar physics loss.
        """
        return torch.mean(residuals.squeeze() ** 2)

    def compute_regularization_loss(
        self,
        d_eff_network: nn.Module,
        m: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        """
        L_reg: Sparsity + weight decay regularization.

        L_reg = λ₃ · ‖∂D_eff/∂φ‖₁ + λ₂ · ‖θ‖₂²

        The L1 term on ∂D_eff/∂φ promotes sparsity in the genomic
        dependency — only biologically relevant genes should influence
        D_eff significantly.

        Parameters
        ----------
        d_eff_network : nn.Module
            The D_eff neural network.
        m : torch.Tensor
            Molecular fingerprints, shape (batch_size, d_m).
        phi : torch.Tensor
            ADME expression vector, shape (batch_size, d_g).

        Returns
        -------
        torch.Tensor
            Scalar regularization loss.
        """
        loss = torch.tensor(0.0, device=m.device)

        # L1 sparsity on genomic gradient
        if self.lambda_sparsity > 0:
            phi_grad = phi.detach().clone().requires_grad_(True)
            d_eff = d_eff_network(m, phi_grad)
            grad = torch.autograd.grad(
                outputs=d_eff.sum(),
                inputs=phi_grad,
                create_graph=True,
                retain_graph=True,
            )[0]
            l1_grad = grad.abs().mean()
            loss = loss + self.lambda_sparsity * l1_grad

        # L2 weight decay on all parameters
        l2_reg = torch.tensor(0.0, device=m.device)
        for param in d_eff_network.parameters():
            l2_reg = l2_reg + torch.norm(param, 2) ** 2
        loss = loss + l2_reg

        return loss

    def forward(
        self,
        perm_pred: torch.Tensor,
        perm_exp: torch.Tensor,
        residuals: torch.Tensor,
        d_eff_network: nn.Module,
        m: torch.Tensor,
        phi: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the composite loss L_total = L_data + λ₁·L_physics + λ₂·L_reg.

        Parameters
        ----------
        perm_pred : torch.Tensor
            Predicted permeability.
        perm_exp : torch.Tensor
            Experimental permeability.
        residuals : torch.Tensor
            PDE residuals from Fick's Law.
        d_eff_network : nn.Module
            D_eff neural network (for gradient computation).
        m : torch.Tensor
            Molecular fingerprints.
        phi : torch.Tensor
            ADME expression vectors.

        Returns
        -------
        dict
            Dictionary with keys:
            - 'total': composite loss
            - 'data': data term
            - 'physics': physics term (before λ₁ scaling)
            - 'regularization': reg term (before λ₂ scaling)
        """
        l_data = self.compute_data_loss(perm_pred, perm_exp)
        l_physics = self.compute_physics_loss(residuals)
        l_reg = self.compute_regularization_loss(d_eff_network, m, phi)

        l_total = (
            l_data
            + self.lambda_physics * l_physics
            + self.lambda_reg * l_reg
        )

        return {
            "total": l_total,
            "data": l_data.detach(),
            "physics": l_physics.detach(),
            "regularization": l_reg.detach(),
        }


class AdaptiveLossWeighting(nn.Module):
    """
    Adaptive loss weighting using learnable log-variance parameters.

    Instead of fixed λ₁ and λ₂, learns the optimal balance between
    loss terms during training using the uncertainty-based approach
    from Kendall et al. (2018).

    L_total = (1/2σ₁²)·L_data + (1/2σ₂²)·L_physics + log(σ₁) + log(σ₂)

    This avoids manual tuning of loss weights, which is a common
    challenge in PINN training.
    """

    def __init__(self, n_losses: int = 3):
        super().__init__()
        # Learnable log-variance parameters
        self.log_vars = nn.Parameter(torch.zeros(n_losses))

    def forward(self, losses: list) -> Dict[str, torch.Tensor]:
        """
        Compute adaptively weighted composite loss.

        Parameters
        ----------
        losses : list of torch.Tensor
            Individual loss terms [L_data, L_physics, L_reg].

        Returns
        -------
        dict
            Dictionary with 'total' and individual weighted losses.
        """
        total = torch.tensor(0.0, device=losses[0].device)
        weights = {}

        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            weighted = precision * loss + self.log_vars[i]
            total = total + weighted
            weights[f"weight_{i}"] = precision.detach()

        return {
            "total": total,
            "weights": weights,
            "log_vars": self.log_vars.detach(),
        }
