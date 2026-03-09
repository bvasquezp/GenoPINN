#!/usr/bin/env python3
"""
GenoPINN Prediction Script.

Allows users to predict the effective permeability (log Peff) of a molecule
given its SMILES string and a target intestinal cell type.
Also generates physical concentration profiles C(x, t).

Usage:
    python scripts/predict.py --smiles "c1ccccc1" --cell-type "Enterocyte"
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import pandas as pd

# Add the project root to the path
sys.path.append(str(Path(__file__).parent.parent))

from genopinn.config import D_CHEMICAL, D_GENOMIC, PINN_CONFIG, ADME_GENES
from genopinn.models.genopinn import GenoPINNTrainer
from genopinn.data.fingerprint_generator import FingerprintGenerator
from genopinn.utils.visualization import plot_concentration_profile, plot_spatiotemporal_heatmap

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_genomic_profile(cell_type: str, data_dir: Path) -> np.ndarray:
    """Loads the genomic profile (phi) for a given cell type from processed data."""
    expr_file = data_dir / "processed" / "expression_matrix.parquet"
    if not expr_file.exists():
        logger.warning(f"Expression matrix not found at {expr_file}. Using a dummy profile.")
        return np.random.randn(D_GENOMIC).astype(np.float32)
    
    df = pd.read_parquet(expr_file)
    if cell_type not in df.index:
        logger.warning(f"Cell type '{cell_type}' not found in matrix. Using first available.")
        return df.iloc[0].values.astype(np.float32)
    
    return df.loc[cell_type].values.astype(np.float32)

def main():
    parser = argparse.ArgumentParser(description="GenoPINN Inference & Visualization")
    parser.add_argument("--smiles", type=str, required=True, help="SMILES string of the molecule")
    parser.add_argument("--cell-type", type=str, default="Enterocyte", help="Target intestinal cell type")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/genopinn_best.pt", help="Path to model checkpoint")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory for genomic profiles")
    parser.add_argument("--plot", action="store_true", help="Generate spatiotemporal concentration plots")
    
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    checkpoint_path = Path(args.checkpoint)

    # 1. Initialize Trainer and Load Model
    trainer = GenoPINNTrainer(d_chemical=D_CHEMICAL, d_genomic=D_GENOMIC)
    if checkpoint_path.exists():
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        trainer.load_checkpoint(checkpoint_path)
    else:
        logger.warning(f"Checkpoint {checkpoint_path} not found. Using uninitialized model.")

    # 2. Process Input
    logger.info(f"Processing SMILES: {args.smiles}")
    fp_gen = FingerprintGenerator([args.smiles])
    m = fp_gen.generate_combined().values.astype(np.float32)
    
    logger.info(f"Fetching genomic profile for: {args.cell_type}")
    phi = load_genomic_profile(args.cell_type, data_dir).reshape(1, -1)
    
    # Static D_pampa (assume 1e-6 if not provided)
    d_pampa_base = np.array([[1e-6]], dtype=np.float32)

    # 3. Predict D_eff and log Peff
    d_eff = trainer.predict_d_eff(m, phi, d_pampa_base)
    log_peff = np.log10(np.clip(d_eff, a_min=1e-12, a_max=None))

    print("\n" + "="*50)
    print(f"🧪 GenoPINN Prediction Result")
    print("="*50)
    print(f"Molecule SMILES : {args.smiles}")
    print(f"Cell Context    : {args.cell_type}")
    print(f"Predicted D_eff : {d_eff:.4e} cm²/s")
    print(f"Predicted logPe : {log_peff:.4f} cm/s")
    print("="*50 + "\n")

    # 4. Visualization (Optional)
    if args.plot:
        logger.info("Generating concentration profiles...")
        L = PINN_CONFIG.membrane_thickness_cm
        x_points = 100
        t_points = 50
        t_max = 3600.0 # 1 hour
        
        x_grid = np.linspace(0, L, x_points)
        t_grid = np.linspace(0, t_max, t_points)
        
        # Prepare inputs for ConcentrationNetwork: (n_t * n_x, 2)
        X, T = np.meshgrid(x_grid, t_grid)
        xt_input = np.stack([X.flatten(), T.flatten()], axis=1)
        xt_tensor = torch.tensor(xt_input, dtype=torch.float32, device=trainer.device)
        
        trainer.concentration_net.eval()
        with torch.no_grad():
            c_pred = trainer.concentration_net(xt_tensor).cpu().numpy().reshape(t_points, x_points)
            
        # Plotting
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        # Concentration vs x for 5 selected time points
        times_to_plot_idx = np.linspace(0, t_points - 1, 5, dtype=int)
        plot_concentration_profile(
            x_grid, 
            c_pred[times_to_plot_idx], 
            t_grid[times_to_plot_idx],
            save_path=results_dir / "concentration_profile.png"
        )
        
        # Heatmap
        plot_spatiotemporal_heatmap(
            x_grid, 
            t_grid, 
            c_pred,
            save_path=results_dir / "spatiotemporal_heatmap.png"
        )

if __name__ == "__main__":
    main()
