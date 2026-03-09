#!/usr/bin/env python3
"""
CLI script to kick off training for GenoPINN.
This script demonstrates the usage of the GenoPINNTrainer on synthetic data
or loads actual data if pointed to an environment with processed datasets.
"""

import argparse
import logging
from pathlib import Path
import numpy as np
import torch

from genopinn.config import D_CHEMICAL, D_GENOMIC, PINN_CONFIG
from genopinn.models.genopinn import GenoPINNTrainer
from genopinn.data.data_loader import GenoPINNDataLoader
from genopinn.utils.metrics import compute_regression_metrics, print_metrics_report
from genopinn.utils.interpretation import extract_genomic_importance

# Configuration for logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def get_data(data_dir: str, use_synthetic: bool = False):
    """Obtain or generate the required arrays for the trainer."""
    if use_synthetic:
        logger.info("Generating synthetic dataset (fallback mode).")
        m = np.random.randn(500, D_CHEMICAL).astype(np.float32)
        phi = np.random.randn(500, D_GENOMIC).astype(np.float32)
        perm_exp = (-5.0 + np.random.randn(500)).astype(np.float32)
        d_pampa = np.random.uniform(1e-7, 1e-4, size=(500,)).astype(np.float32)
        return m, phi, perm_exp, d_pampa
    
    logger.info(f"Loading experimental data from directory: {data_dir}")
    loader = GenoPINNDataLoader(data_dir)
    return loader.load_training_tensors(n_mock_samples=500)


def main():
    parser = argparse.ArgumentParser(description="Train the GenoPINN model.")
    parser.add_argument("--epochs", type=int, default=500, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=PINN_CONFIG.batch_size, help="Batch size")
    parser.add_argument("--lr", type=float, default=PINN_CONFIG.learning_rate, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Compute device to use")
    parser.add_argument("--use-synthetic", action="store_true", help="Train on synthetic data for verification")
    parser.add_argument("--save-path", type=str, default="checkpoints/genopinn_best.pt", help="Path to save best model")
    
    args = parser.parse_args()
    
    parser.add_argument("--data-dir", type=str, default="data", help="Path to project data directory")
    
    args = parser.parse_args()
    
    logger.info("Initializing GenoPINN Trainer...")
    trainer = GenoPINNTrainer(
        d_chemical=D_CHEMICAL,
        d_genomic=D_GENOMIC,
        device=args.device
    )
    
    m, phi, perm_exp, d_pampa = get_data(args.data_dir, args.use_synthetic)
    
    trainer.config.batch_size = args.batch_size
    trainer.prepare_data(m, phi, perm_exp, d_pampa, val_fraction=0.1)
    
    logger.info("Starting training loop...")
    try:
        history = trainer.train(epochs=args.epochs, lr=args.lr)
        logger.info("Training completed successfully.")
        
        # Save checkpoint
        save_path = Path(args.save_path)
        trainer.save_checkpoint(save_path)
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user. Saving current checkpoint if possible...")
    except Exception as e:
        logger.error(f"Error during training: {e}", exc_info=True)
        return
        
    logger.info("Evaluating Performance...")
    # Predicción final sobre todo el set para demo (test split idealmente)
    d_eff_preds = trainer.predict_d_eff(m, phi, d_pampa)
    perm_preds = np.log10(np.clip(d_eff_preds, a_min=1e-12, a_max=None))
    
    metrics = compute_regression_metrics(perm_exp, perm_preds)
    print_metrics_report(metrics, split_name="Train/Val Full")
    
    logger.info("Extracting Biological Explainability...")
    extract_genomic_importance(trainer.d_eff_net.deff_model.phi_encoder, top_k=5)


if __name__ == "__main__":
    main()
