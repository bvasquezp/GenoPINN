import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from pathlib import Path
from typing import Optional, List

# Dependencia del config principal (asumiendo se accede por el usuario)
import sys
sys.path.append(str(Path.cwd().parent.parent))
from genopinn.config import ADME_GENES

def plot_parity(
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        save_path: Optional[str | Path] = None, 
        title: str = "Parity Plot: GenoPINN P_eff Prediction"
    ) -> None:
    """
    Genera y guarda un gráfico de Paridad entre las observaciones y las inferencias.
    Muestra la varianza en escalas logarítmicas.
    """
    plt.figure(figsize=(8, 8))
    
    # Diagrama de dispersión principal
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.6, color='steelblue', edgecolor='black')
    
    # Línea ideal y=x
    min_val = min(np.min(y_true), np.min(y_pred)) - 0.5
    max_val = max(np.max(y_true), np.max(y_pred)) + 0.5
    plt.plot([min_val, max_val], [min_val, max_val], color='darkred', linestyle='--', label='Ideal Fit')
    
    # Líneas de margen de error de medio log
    plt.plot([min_val, max_val], [min_val+0.5, max_val+0.5], color='gray', linestyle=':', label='+/- 0.5 log')
    plt.plot([min_val, max_val], [min_val-0.5, max_val-0.5], color='gray', linestyle=':')
    
    plt.title(title, fontsize=14)
    plt.xlabel('Experimental $\log P_{eff}$ (cm/s)', fontsize=12)
    plt.ylabel('Predicted $\log P_{eff}$ (cm/s)', fontsize=12)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Parity plot guardado en: {save_path}")
    
    plt.close()

def extract_genomic_importance(
        model_encoder: torch.nn.Module, 
        gene_names: Optional[List[str]] = None, 
        top_k: int = 10
    ) -> None:
    """
    Examina los pesos de la capa lineal primaria (input layer) de la rama genómica
    para revelar qué transcriptos dominan la predicción física.
    
    Args:
        model_encoder (nn.Module): El bloque `D_eff_Network.phi_encoder`.
        gene_names (List[str]): Lista de IDs/Símbolos ordenados correspondientes a phi.
        top_k (int): Número de features a imprimir.
    """
    if gene_names is None:
        # Aplanar el diccionario de genes ADME guardado en el config para el orden predeterminado
        gene_names = [g for sublist in ADME_GENES.values() for g in sublist]
        
    try:
        # Extraemos la primera capa Lineal del secuencial
        first_layer = None
        for layer in model_encoder.children():
            if isinstance(layer, torch.nn.Linear):
                first_layer = layer
                break
                
        if first_layer is None:
            raise ValueError("No se halló capa Linear en el encoder provisto.")
            
        # Pesos absolutos promediados a la salida de la primera capa oculta L1 |w|
        # W = (out_features, in_features)
        w_abs = torch.abs(first_layer.weight.data).mean(dim=0).cpu().numpy()
        
        # Ordenar e imprimir
        indices = np.argsort(w_abs)[::-1]
        
        print("\n" + "="*40)
        print(f"🧬 GenoPINN Genomic Importance (Top {top_k})")
        print("="*40)
        
        for idx in indices[:top_k]:
            peso = w_abs[idx]
            nombre = gene_names[idx] if idx < len(gene_names) else f"Gene_{idx}"
            barra = "█" * int(peso * 50 / np.max(w_abs)) # ASCII visual bar
            print(f"{nombre:>10} | {peso:.4f} | {barra}")
            
        print("="*40 + "\n")
        
    except Exception as e:
        print(f"No se pudo completar la extracción de importancia: {e}")
