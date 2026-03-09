"""
D_eff Neural Network for GenoPINN.

Implements the dual-encoder architecture that predicts the effective
diffusion coefficient D_eff from both molecular structure (m) and
genomic expression profiles (φ):

    D_eff(m, φ) = D_PAMPA · softplus(N_θ(m, φ))

Architecture:
    Chemical Branch:   m ∈ ℝ^{d_m} → FC(256) → ReLU → FC(128) → h_chem ∈ ℝ^{128}
    Genomic Branch:    φ ∈ ℝ^{d_g} → FC(128) → ReLU → FC(128) → h_gene ∈ ℝ^{128}
    Fusion:           [h_chem ⊕ h_gene] ∈ ℝ^{256} → FC(128) → ReLU → FC(64) → ReLU → FC(1)
    Output:           D_eff = D_PAMPA · softplus(output)
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
import torch.nn as nn
import numpy as np

from genopinn.config import PINN_CONFIG, D_CHEMICAL, D_GENOMIC

logger = logging.getLogger(__name__)


class ChemicalEncoder(nn.Module):
    """
    Encodes molecular fingerprints into a latent chemical representation.

    Input:  m ∈ ℝ^{d_m}  (combined Morgan + MACCS + physicochemical)
    Output: h_chem ∈ ℝ^{hidden_dims[-1]}
    """

    def __init__(
        self,
        input_dim: int = D_CHEMICAL,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dims = hidden_dims or PINN_CONFIG.chem_hidden_dims

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        self.network = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        m : torch.Tensor
            Molecular fingerprint vector, shape (batch_size, d_m).

        Returns
        -------
        torch.Tensor
            Chemical latent representation, shape (batch_size, output_dim).
        """
        return self.network(m)


class GenomicEncoder(nn.Module):
    """
    Encodes ADME gene expression profiles into a latent genomic
    representation.

    Input:  φ ∈ ℝ^{d_g}  (ADME gene expression vector per cell type)
    Output: h_gene ∈ ℝ^{hidden_dims[-1]}
    """

    def __init__(
        self,
        input_dim: int = D_GENOMIC,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dims = hidden_dims or PINN_CONFIG.gene_hidden_dims

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        self.network = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        phi : torch.Tensor
            ADME expression vector, shape (batch_size, d_g).

        Returns
        -------
        torch.Tensor
            Genomic latent representation, shape (batch_size, output_dim).
        """
        return self.network(phi)


class FusionHead(nn.Module):
    """
    Fuses chemical and genomic latent representations and produces
    the raw D_eff scalar (before softplus scaling).

    Input:  [h_chem ⊕ h_gene] ∈ ℝ^{d_chem + d_gene}
    Output: scalar ∈ ℝ (pre-activation)
    """

    def __init__(
        self,
        input_dim: int = 256,  # chem_hidden[-1] + gene_hidden[-1]
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dims = hidden_dims or PINN_CONFIG.fusion_hidden_dims

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        # Final linear layer → scalar output
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, h_fused: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h_fused : torch.Tensor
            Concatenated latent vectors, shape (batch_size, d_chem + d_gene).

        Returns
        -------
        torch.Tensor
            Raw D_eff scalar (pre-activation), shape (batch_size, 1).
        """
        return self.network(h_fused)


class DEffNetwork(nn.Module):
    """
    Complete D_eff neural network with dual-encoder architecture.

    Computes:
        D_eff(m, φ) = D_PAMPA · softplus(N_θ(m, φ))

    Where:
        - m = molecular fingerprint vector ∈ ℝ^{d_m}
        - φ = ADME gene expression vector ∈ ℝ^{d_g}
        - D_PAMPA = experimental passive diffusion coefficient
        - softplus ensures D_eff > 0 (physical constraint)

    Parameters
    ----------
    d_chemical : int
        Dimensionality of chemical input (d_m ≈ 2220).
    d_genomic : int
        Dimensionality of genomic input (d_g ≈ 46).
    chem_hidden : list of int
        Hidden layer sizes for chemical branch.
    gene_hidden : list of int
        Hidden layer sizes for genomic branch.
    fusion_hidden : list of int
        Hidden layer sizes for fusion head.
    dropout : float
        Dropout rate applied uniformly across all branches.
    """

    def __init__(
        self,
        d_chemical: int = D_CHEMICAL,
        d_genomic: int = D_GENOMIC,
        chem_hidden: Optional[List[int]] = None,
        gene_hidden: Optional[List[int]] = None,
        fusion_hidden: Optional[List[int]] = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Branch encoders
        self.chemical_encoder = ChemicalEncoder(
            input_dim=d_chemical,
            hidden_dims=chem_hidden,
            dropout=dropout,
        )
        self.genomic_encoder = GenomicEncoder(
            input_dim=d_genomic,
            hidden_dims=gene_hidden,
            dropout=dropout,
        )

        # Fusion dimensions
        fusion_input_dim = (
            self.chemical_encoder.output_dim + self.genomic_encoder.output_dim
        )

        # Fusion head
        self.fusion_head = FusionHead(
            input_dim=fusion_input_dim,
            hidden_dims=fusion_hidden,
            dropout=dropout,
        )

        # Softplus activation for positive output
        self.softplus = nn.Softplus(beta=1.0)

        # Log architecture
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            "DEffNetwork initialized: d_m=%d, d_g=%d, "
            "total_params=%d, trainable=%d",
            d_chemical, d_genomic, total_params, trainable_params,
        )

    def forward(
        self,
        m: torch.Tensor,
        phi: torch.Tensor,
        d_pampa: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute D_eff(m, φ) = D_PAMPA · softplus(N_θ(m, φ)).

        Parameters
        ----------
        m : torch.Tensor
            Molecular fingerprints, shape (batch_size, d_m).
        phi : torch.Tensor
            ADME expression vector, shape (batch_size, d_g).
        d_pampa : torch.Tensor, optional
            Experimental PAMPA diffusion coefficient, shape (batch_size, 1).
            If None, the network outputs just the modulation factor
            softplus(N_θ(m, φ)).

        Returns
        -------
        torch.Tensor
            Effective diffusion coefficient D_eff, shape (batch_size, 1).
        """
        # Encode each modality
        h_chem = self.chemical_encoder(m)      # (B, 128)
        h_gene = self.genomic_encoder(phi)     # (B, 128)

        # Concatenate (fusion by concatenation)
        h_fused = torch.cat([h_chem, h_gene], dim=-1)  # (B, 256)

        # Predict raw scalar → apply softplus
        raw_output = self.fusion_head(h_fused)  # (B, 1)
        modulation = self.softplus(raw_output)  # (B, 1), always > 0

        # Scale by experimental D_PAMPA
        if d_pampa is not None:
            d_eff = d_pampa * modulation
        else:
            d_eff = modulation

        return d_eff

    def get_modulation_factor(
        self,
        m: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get only the genomic modulation factor (without D_PAMPA scaling).

        Useful for interpretability: how much does the biological
        context modify the passive diffusion?

        Returns
        -------
        torch.Tensor
            Modulation factor softplus(N_θ(m, φ)), shape (batch_size, 1).
            Values > 1 indicate enhanced permeability (active transport).
            Values < 1 indicate reduced permeability (efflux/metabolism).
        """
        return self.forward(m, phi, d_pampa=None)

    def get_genomic_gradient(
        self,
        m: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute ∂D_eff/∂φ — gradient of D_eff with respect to gene expression.

        This gradient indicates which ADME genes most influence the
        effective diffusion coefficient for a given molecule.

        Parameters
        ----------
        m : torch.Tensor
            Molecular fingerprints, requires_grad=False.
        phi : torch.Tensor
            ADME expression vector, requires_grad=True.

        Returns
        -------
        torch.Tensor
            Gradient ∂D_eff/∂φ, shape (batch_size, d_g).
        """
        phi = phi.detach().clone().requires_grad_(True)
        d_eff = self.forward(m, phi, d_pampa=None)
        d_eff.sum().backward()
        return phi.grad
