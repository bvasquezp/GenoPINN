import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Union

def plot_concentration_profile(
    x_grid: np.ndarray,
    c_profiles: np.ndarray,
    times: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Drug Concentration Profile C(x, t)"
):
    """
    Plots concentration C across membrane thickness x for multiple time points t.
    
    Args:
        x_grid: Array of points across membrane thickness (0 to L).
        c_profiles: Matrix of shape (n_times, n_x_points) containing concentrations.
        times: Array of time points corresponding to rows in c_profiles.
        save_path: Optional path to save the figure.
        title: Plot title.
    """
    plt.figure(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(times)))
    
    for i, t in enumerate(times):
        plt.plot(x_grid, c_profiles[i], label=f"t = {t:.2e} s", color=colors[i], linewidth=2)
        
    plt.title(title, fontsize=14)
    plt.xlabel("Position in Membrane x (cm)", fontsize=12)
    plt.ylabel("Concentration C(x, t)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Concentration profile saved to: {save_path}")
    
    plt.show()
    plt.close()

def plot_spatiotemporal_heatmap(
    x_grid: np.ndarray,
    times: np.ndarray,
    c_matrix: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Spatiotemporal Concentration Heatmap"
):
    """
    Plots a heatmap of concentration C as a function of space (x) and time (t).
    
    Args:
        x_grid: Array of points across membrane thickness.
        times: Array of time points.
        c_matrix: Concentration matrix of shape (n_times, n_x_points).
        save_path: Optional path to save the figure.
    """
    plt.figure(figsize=(12, 8))
    
    extent = [x_grid.min(), x_grid.max(), times.min(), times.max()]
    
    plt.imshow(c_matrix, extent=extent, origin='lower', aspect='auto', cmap='magma')
    plt.colorbar(label='Concentration C')
    
    plt.title(title, fontsize=14)
    plt.xlabel("Position in Membrane x (cm)", fontsize=12)
    plt.ylabel("Time t (s)", fontsize=12)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to: {save_path}")
        
    plt.show()
    plt.close()
