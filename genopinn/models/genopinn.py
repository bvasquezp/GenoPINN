"""
GenoPINN Trainer — Main Orchestrator.

Coordinates the training loop that jointly optimizes:
1. The D_eff network (dual-encoder: chemistry + genomics → diffusion)
2. The Concentration network C(x,t) (auxiliary PINN network)

Against the composite loss:
    L_total = L_data + λ₁·L_physics + λ₂·L_reg

Training loop overview:
    For each epoch:
        1. Forward pass: predict D_eff for training molecules
        2. Sample collocation points in (x, t) domain
        3. Predict C(x, t) and compute PDE residual
        4. Compute L_data from PAMPA measurements
        5. Compute L_physics from Fick's Law residual
        6. Compute L_reg from genomic gradient sparsity
        7. Backprop and update all parameters
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau

from genopinn.config import PINN_CONFIG
from genopinn.models.d_eff_network import DEffNetwork
from genopinn.models.losses import GenoPINNLoss
from genopinn.physics.fick import FickResidual, ConcentrationNetwork

logger = logging.getLogger(__name__)


class GenoPINNTrainer:
    """
    End-to-end trainer for the GenoPINN framework.

    Parameters
    ----------
    d_chemical : int
        Dimensionality of molecular fingerprints.
    d_genomic : int
        Dimensionality of ADME expression vectors.
    config : PINNConfig, optional
        Training and architecture hyperparameters.
    device : str
        Device to train on ('cuda' or 'cpu').

    Example
    -------
    >>> trainer = GenoPINNTrainer(d_chemical=2220, d_genomic=46)
    >>> trainer.prepare_data(m_train, phi_train, perm_train, d_pampa_train)
    >>> history = trainer.train(epochs=5000)
    >>> trainer.save_checkpoint("checkpoints/genopinn_best.pt")
    """

    def __init__(
        self,
        d_chemical: int = 2220,
        d_genomic: int = 46,
        config: Optional[object] = None,
        device: str = "auto",
    ):
        self.config = config or PINN_CONFIG
        self.device = self._resolve_device(device)

        # Initialize networks
        self.d_eff_net = DEffNetwork(
            d_chemical=d_chemical,
            d_genomic=d_genomic,
        ).to(self.device)

        self.concentration_net = ConcentrationNetwork().to(self.device)

        # Physics module
        self.fick = FickResidual(
            membrane_thickness=self.config.membrane_thickness_cm,
        )

        # Loss function
        self.loss_fn = GenoPINNLoss(
            lambda_physics=self.config.lambda_physics,
            lambda_reg=self.config.lambda_reg,
            lambda_sparsity=self.config.lambda_sparsity,
        )

        # Optimizer (will be initialized in train())
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[ReduceLROnPlateau] = None

        # Training state
        self.history: Dict[str, list] = {
            "total_loss": [],
            "data_loss": [],
            "physics_loss": [],
            "reg_loss": [],
            "lr": [],
        }
        self.best_loss = float("inf")
        self.best_state_dict = None

        logger.info("GenoPINNTrainer initialized on device=%s", self.device)

    # ------------------------------------------------------------------
    # Data Preparation
    # ------------------------------------------------------------------

    def prepare_data(
        self,
        m: np.ndarray,
        phi: np.ndarray,
        perm_exp: np.ndarray,
        d_pampa: Optional[np.ndarray] = None,
        val_fraction: float = 0.1,
    ) -> None:
        """
        Prepare training and validation data.

        Parameters
        ----------
        m : np.ndarray
            Molecular fingerprints, shape (N, d_m).
        phi : np.ndarray
            ADME expression vectors, shape (N, d_g).
        perm_exp : np.ndarray
            Experimental log permeability, shape (N,).
        d_pampa : np.ndarray, optional
            Experimental PAMPA diffusion coefficients, shape (N,).
            If None, defaults to ones.
        val_fraction : float
            Fraction of data for validation.
        """
        N = len(m)
        if d_pampa is None:
            d_pampa = np.ones(N, dtype=np.float32)

        # Convert to tensors
        m_t = torch.tensor(m, dtype=torch.float32)
        phi_t = torch.tensor(phi, dtype=torch.float32)
        perm_t = torch.tensor(perm_exp, dtype=torch.float32)
        d_pampa_t = torch.tensor(d_pampa, dtype=torch.float32).unsqueeze(-1)

        # Split train/val
        n_val = max(1, int(N * val_fraction))
        indices = torch.randperm(N)

        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

        self.train_dataset = TensorDataset(
            m_t[train_idx], phi_t[train_idx],
            perm_t[train_idx], d_pampa_t[train_idx],
        )
        self.val_dataset = TensorDataset(
            m_t[val_idx], phi_t[val_idx],
            perm_t[val_idx], d_pampa_t[val_idx],
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
        )

        logger.info("Data prepared: train=%d, val=%d", len(train_idx), len(val_idx))

    # ------------------------------------------------------------------
    # Training Loop
    # ------------------------------------------------------------------

    def train(
        self,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> Dict[str, list]:
        """
        Run the GenoPINN training loop.

        Parameters
        ----------
        epochs : int, optional
            Number of training epochs. Defaults to config.
        lr : float, optional
            Learning rate. Defaults to config.

        Returns
        -------
        dict
            Training history with loss curves.
        """
        epochs = epochs or self.config.epochs
        lr = lr or self.config.learning_rate

        # Combine parameters from both networks
        all_params = list(self.d_eff_net.parameters()) + list(
            self.concentration_net.parameters()
        )

        self.optimizer = torch.optim.Adam(
            all_params,
            lr=lr,
            weight_decay=self.config.weight_decay,
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            patience=self.config.scheduler_patience,
            factor=self.config.scheduler_factor,
            verbose=True,
        )

        logger.info("Starting training: epochs=%d, lr=%.1e", epochs, lr)

        for epoch in range(1, epochs + 1):
            # Training step
            train_losses = self._train_epoch()

            # Validation step
            val_losses = self._val_epoch()

            # Learning rate scheduling
            self.scheduler.step(val_losses["total"])

            # Record history
            self.history["total_loss"].append(train_losses["total"])
            self.history["data_loss"].append(train_losses["data"])
            self.history["physics_loss"].append(train_losses["physics"])
            self.history["reg_loss"].append(train_losses["regularization"])
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.history["lr"].append(current_lr)

            # Track best model
            if val_losses["total"] < self.best_loss:
                self.best_loss = val_losses["total"]
                self.best_state_dict = {
                    "d_eff_net": self.d_eff_net.state_dict(),
                    "concentration_net": self.concentration_net.state_dict(),
                }

            # Logging
            if epoch % 100 == 0 or epoch == 1:
                logger.info(
                    "Epoch %d/%d | Total: %.4e | Data: %.4e | "
                    "Physics: %.4e | Reg: %.4e | LR: %.1e",
                    epoch, epochs,
                    train_losses["total"],
                    train_losses["data"],
                    train_losses["physics"],
                    train_losses["regularization"],
                    current_lr,
                )

        logger.info("Training complete. Best loss: %.4e", self.best_loss)
        return self.history

    def _train_epoch(self) -> Dict[str, float]:
        """Run one training epoch."""
        self.d_eff_net.train()
        self.concentration_net.train()

        epoch_losses = {"total": 0, "data": 0, "physics": 0, "regularization": 0}
        n_batches = 0

        for batch in self.train_loader:
            m, phi, perm_exp, d_pampa = [b.to(self.device) for b in batch]

            self.optimizer.zero_grad()

            # 1. Predict D_eff
            d_eff = self.d_eff_net(m, phi, d_pampa)

            # 2. Predict permeability (simplified: log D_eff as proxy)
            perm_pred = torch.log10(d_eff.squeeze().clamp(min=1e-12))

            # 3. Sample collocation points and compute PDE residual
            x_coll, t_coll = self.fick.sample_collocation_points(
                n_points=self.config.n_collocation_points // len(self.train_loader),
                device=self.device,
            )
            residuals = self.fick.compute_residual(
                self.concentration_net, x_coll, t_coll, d_eff.mean()
            )

            # 4. Compute composite loss
            losses = self.loss_fn(
                perm_pred, perm_exp, residuals,
                self.d_eff_net, m, phi,
            )

            # 5. Backprop
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.d_eff_net.parameters()) +
                list(self.concentration_net.parameters()),
                max_norm=1.0,
            )
            self.optimizer.step()

            for key in epoch_losses:
                epoch_losses[key] += losses[key].item()
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}

    def _val_epoch(self) -> Dict[str, float]:
        """Run one validation epoch."""
        self.d_eff_net.eval()
        self.concentration_net.eval()

        epoch_losses = {"total": 0, "data": 0, "physics": 0, "regularization": 0}
        n_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                m, phi, perm_exp, d_pampa = [b.to(self.device) for b in batch]

                d_eff = self.d_eff_net(m, phi, d_pampa)
                perm_pred = torch.log10(d_eff.squeeze().clamp(min=1e-12))

                # Data loss only for validation (no physics gradients needed)
                data_loss = self.loss_fn.compute_data_loss(perm_pred, perm_exp)
                epoch_losses["total"] += data_loss.item()
                epoch_losses["data"] += data_loss.item()
                n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "d_eff_net": self.d_eff_net.state_dict(),
                "concentration_net": self.concentration_net.state_dict(),
                "optimizer": self.optimizer.state_dict() if self.optimizer else None,
                "history": self.history,
                "best_loss": self.best_loss,
                "config": self.config,
            },
            path,
        )
        logger.info("Checkpoint saved to %s", path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.d_eff_net.load_state_dict(checkpoint["d_eff_net"])
        self.concentration_net.load_state_dict(checkpoint["concentration_net"])
        self.history = checkpoint["history"]
        self.best_loss = checkpoint["best_loss"]
        logger.info("Checkpoint loaded from %s", path)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_d_eff(
        self,
        m: np.ndarray,
        phi: np.ndarray,
        d_pampa: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Predict D_eff for new molecules.

        Parameters
        ----------
        m : np.ndarray
            Molecular fingerprints, shape (N, d_m).
        phi : np.ndarray
            ADME expression vectors, shape (N, d_g).
        d_pampa : np.ndarray, optional
            Experimental PAMPA coefficients.

        Returns
        -------
        np.ndarray
            Predicted D_eff values, shape (N,).
        """
        self.d_eff_net.eval()

        with torch.no_grad():
            m_t = torch.tensor(m, dtype=torch.float32, device=self.device)
            phi_t = torch.tensor(phi, dtype=torch.float32, device=self.device)
            d_pampa_t = None
            if d_pampa is not None:
                d_pampa_t = torch.tensor(
                    d_pampa, dtype=torch.float32, device=self.device
                ).unsqueeze(-1)

            d_eff = self.d_eff_net(m_t, phi_t, d_pampa_t)

        return d_eff.cpu().numpy().squeeze()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        """Resolve device string to torch.device."""
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)
