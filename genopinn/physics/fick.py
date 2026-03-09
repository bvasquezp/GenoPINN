"""
Fick's Second Law — Physical Constraint Module for GenoPINN.

Implements the PDE residual of Fick's Second Law of Diffusion
as the physics-informed constraint in the PINN loss function:

    ∂C/∂t = D_eff · ∂²C/∂x²

The residual r(x, t) = ∂C/∂t - D_eff · ∂²C/∂x² should be zero
everywhere in the spatial-temporal domain if the physics is satisfied.

This module uses PyTorch's automatic differentiation to compute the
required partial derivatives ∂C/∂t and ∂²C/∂x².
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import numpy as np

from genopinn.config import PINN_CONFIG

logger = logging.getLogger(__name__)


class FickResidual(nn.Module):
    """
    Computes the PDE residual of Fick's Second Law for the PINN.

    Given a concentration field C(x, t) predicted by the neural network,
    computes the residual:

        r = ∂C/∂t - D_eff(m, φ) · ∂²C/∂x²

    Where x is the spatial position within the membrane,
    t is time, and D_eff is the effective diffusion coefficient.

    Parameters
    ----------
    membrane_thickness : float
        Thickness of the PAMPA membrane in cm (default: 0.0125 cm = 125 μm).
    """

    def __init__(
        self,
        membrane_thickness: float = PINN_CONFIG.membrane_thickness_cm,
    ):
        super().__init__()
        self.L = membrane_thickness

    def compute_residual(
        self,
        concentration_net: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        d_eff: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the Fick's Law PDE residual at collocation points.

        Parameters
        ----------
        concentration_net : nn.Module
            Neural network that predicts C(x, t).
            Input: (x, t) → Output: C
        x : torch.Tensor
            Spatial coordinates within membrane, shape (n_points, 1).
            Must have requires_grad=True for autograd.
        t : torch.Tensor
            Time coordinates, shape (n_points, 1).
            Must have requires_grad=True for autograd.
        d_eff : torch.Tensor
            Effective diffusion coefficient, shape (n_points, 1) or scalar.

        Returns
        -------
        torch.Tensor
            PDE residual r = ∂C/∂t - D_eff · ∂²C/∂x², shape (n_points, 1).
        """
        # Ensure gradients are tracked
        x = x.requires_grad_(True)
        t = t.requires_grad_(True)

        # Forward pass: predict concentration
        xt = torch.cat([x, t], dim=-1)
        C = concentration_net(xt)

        # Compute ∂C/∂t
        dC_dt = torch.autograd.grad(
            outputs=C,
            inputs=t,
            grad_outputs=torch.ones_like(C),
            create_graph=True,
            retain_graph=True,
        )[0]

        # Compute ∂C/∂x
        dC_dx = torch.autograd.grad(
            outputs=C,
            inputs=x,
            grad_outputs=torch.ones_like(C),
            create_graph=True,
            retain_graph=True,
        )[0]

        # Compute ∂²C/∂x²
        d2C_dx2 = torch.autograd.grad(
            outputs=dC_dx,
            inputs=x,
            grad_outputs=torch.ones_like(dC_dx),
            create_graph=True,
            retain_graph=True,
        )[0]

        # Fick's Second Law residual: r = ∂C/∂t - D_eff · ∂²C/∂x²
        residual = dC_dt - d_eff * d2C_dx2

        return residual

    def sample_collocation_points(
        self,
        n_points: int = PINN_CONFIG.n_collocation_points,
        t_max: float = 3600.0,  # 1 hour in seconds (typical PAMPA experiment)
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample collocation points (x, t) within the membrane domain.

        Points are sampled using Latin Hypercube Sampling (LHS) for
        better coverage of the spatial-temporal domain compared to
        uniform random sampling.

        Parameters
        ----------
        n_points : int
            Number of collocation points to sample.
        t_max : float
            Maximum time value in seconds.
        device : torch.device, optional
            Device to place tensors on.

        Returns
        -------
        tuple of torch.Tensor
            (x, t) each of shape (n_points, 1), with requires_grad=True.
        """
        # Latin Hypercube Sampling for better domain coverage
        x_samples = self._lhs_sample(n_points, 0.0, self.L, device)
        t_samples = self._lhs_sample(n_points, 0.0, t_max, device)

        return x_samples, t_samples

    def sample_boundary_points(
        self,
        n_points: int = 100,
        t_max: float = 3600.0,
        device: Optional[torch.device] = None,
    ) -> dict:
        """
        Sample boundary condition points for the PAMPA system.

        Boundary conditions:
            - Donor (x=0): C(0, t) = C₀ · exp(-k_d · t)
            - Receptor (x=L): C(L, t) is measured experimentally
            - Initial (t=0): C(x, 0) = 0 for x > 0 (only donor has drug)

        Parameters
        ----------
        n_points : int
            Number of boundary points per boundary.
        t_max : float
            Maximum time value in seconds.
        device : torch.device, optional
            Device to place tensors on.

        Returns
        -------
        dict
            Dictionary with keys 'donor', 'receptor', 'initial',
            each containing {'x': Tensor, 't': Tensor}.
        """
        device = device or torch.device("cpu")

        t_boundary = torch.linspace(0, t_max, n_points, device=device).reshape(-1, 1)
        x_interior = torch.linspace(0, self.L, n_points, device=device).reshape(-1, 1)

        return {
            "donor": {
                "x": torch.zeros(n_points, 1, device=device),
                "t": t_boundary,
            },
            "receptor": {
                "x": torch.full((n_points, 1), self.L, device=device),
                "t": t_boundary,
            },
            "initial": {
                "x": x_interior,
                "t": torch.zeros(n_points, 1, device=device),
            },
        }

    @staticmethod
    def _lhs_sample(
        n: int,
        low: float,
        high: float,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Latin Hypercube Sampling in 1D.

        Divides [low, high] into n equal intervals and samples one point
        from each, then shuffles.
        """
        device = device or torch.device("cpu")
        intervals = np.linspace(low, high, n + 1)
        samples = np.array([
            np.random.uniform(intervals[i], intervals[i + 1])
            for i in range(n)
        ])
        np.random.shuffle(samples)
        return torch.tensor(
            samples, dtype=torch.float32, device=device
        ).reshape(-1, 1).requires_grad_(True)


class ConcentrationNetwork(nn.Module):
    """
    Auxiliary neural network that predicts concentration C(x, t)
    within the membrane domain.

    This network is trained simultaneously with the D_eff network
    to satisfy both the data and the PDE constraints.

    Parameters
    ----------
    hidden_dims : list of int
        Hidden layer sizes.
    """

    def __init__(self, hidden_dims: Optional[list] = None):
        super().__init__()
        hidden_dims = hidden_dims or [64, 64, 64]

        layers = []
        prev_dim = 2  # Input: (x, t)
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.Tanh(),  # Tanh is preferred for PINNs (smooth derivatives)
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))  # Output: C(x, t)

        self.network = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        """
        Predict concentration at (x, t).

        Parameters
        ----------
        xt : torch.Tensor
            Spatial-temporal coordinates, shape (n_points, 2).

        Returns
        -------
        torch.Tensor
            Predicted concentration, shape (n_points, 1).
        """
        return self.network(xt)
