import numpy as np
from typing import Dict, Union

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calcula un set estándar de métricas de regresión para predicciones farmacocinéticas.
    Idealmente sobre log P_eff (observado vs predicho).
    
    Args:
        y_true (np.ndarray): Valores fundamentales empíricos.
        y_pred (np.ndarray): Valores inferidos por la PINN.
        
    Returns:
        Un diccionario conteniendo las métricas calculadas ("RMSE", "MAE", "R2", "Pearson").
    """
    if len(y_true) != len(y_pred):
        raise ValueError("Longitudes dispares entre las predicciones y verdad fundamental.")
        
    errors = y_pred - y_true
    
    # 1. Root Mean Square Error
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)
    
    # 2. Mean Absolute Error
    mae = np.mean(np.abs(errors))
    
    # 3. R-squared
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    # 4. Pearson Correlation
    # np.corrcoef devuelve matriz 2x2. Tomamos el elemento fuera de la diagonal.
    pearson = np.corrcoef(y_true.squeeze(), y_pred.squeeze())[0, 1] if len(y_true) > 1 else 0.0
    
    return {
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R2": float(r2),
        "Pearson": float(pearson)
    }

def print_metrics_report(metrics_dict: Dict[str, float], split_name: str = "Test") -> None:
    """Imprime el diccionario de manera legible en consola."""
    print(f"\n[{split_name} Set Perfomance]")
    print(f"--------------------------")
    for k, v in metrics_dict.items():
        print(f"{k:>8}: {v:.4f}")
    print(f"--------------------------\n")
