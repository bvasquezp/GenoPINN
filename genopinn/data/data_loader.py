import logging
from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class GenoPINNDataLoader:
    """
    Cargador de datos para ensamblar los vectores químicos y genómicos requeridos
    por el entrenador GenoPINN a partir de los archivos resultantes de la Fase 1.
    """
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        
        self.pampa_file = self.processed_dir / "pampa_curated.parquet"
        self.fp_file = self.processed_dir / "fingerprints.parquet"
        self.expr_file = self.processed_dir / "expression_matrix.parquet"

    def load_training_tensors(self, n_mock_samples: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Carga y ensambla los arreglos numéricos para el entrenamiento.
        Si los archivos no existen, caerá elegantemente a un modo mock (para propósitos de prueba de integración).
        
        Returns:
            m (np.ndarray): Matriz de huellas moleculares (N, d_chem)
            phi (np.ndarray): Matriz de perfiles de expresión (N, d_gene)
            perm_exp (np.ndarray): Targets de log P_eff experimental (N,)
            d_pampa (np.ndarray): Coeficientes pasivos PAMPA base (N,)
        """
        if self._check_files_exist():
            return self._load_real_data()
        else:
            logger.warning(
                f"Archivos procesados no encontrados en {self.processed_dir}. "
                "Generando datos mock de reemplazo para mantener el flujo."
            )
            return self._generate_mock_data(n_samples=n_mock_samples or 1000)

    def _check_files_exist(self) -> bool:
        """Verifica que los tres artefactos requeridos existan."""
        return self.pampa_file.exists() and self.fp_file.exists() and self.expr_file.exists()

    def _load_real_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Carga y cruza los DataFrames en Pandas/Numpy."""
        logger.info("Cargando artefactos experimentales desde Parquet...")
        
        df_pampa = pd.read_parquet(self.pampa_file)
        df_fp = pd.read_parquet(self.fp_file)
        df_expr = pd.read_parquet(self.expr_file)
        
        # En la vida real, aquí haríamos un MERGE entre df_pampa (SMILES) y df_fp (SMILES)
        # y un CROSS JOIN (o muestreo aleatorio ponderado) con los tipos celulares de df_expr.
        
        # Por ahora extraemos asumiendo que el índice/orden es directo para el prototipo
        # Implementar la fusión estricta en la iteración de datos de producción.
        raise NotImplementedError("Cruce formal SQL/Pandas pendiente de especificación de llaves primaria de los dataframes de Fase 1.")

    def _generate_mock_data(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Genera tensores mock con dimensiones correctas para simular la fase de acoplamiento."""
        from genopinn.config import D_CHEMICAL, D_GENOMIC
        
        logger.info(f"Generando {n_samples} muestras MOCK (m:{D_CHEMICAL}, phi:{D_GENOMIC})...")
        m = np.random.randn(n_samples, D_CHEMICAL).astype(np.float32)
        phi = np.random.randn(n_samples, D_GENOMIC).astype(np.float32)
        
        # Simulamos permeabilidad experimental pampa (log P_eff típicamente de -6 a -4 cm/s)
        perm_exp = (-5.0 + np.random.randn(n_samples) * 0.8).astype(np.float32)
        
        # Coeficiente D asumiendo membrana estandarizada
        d_pampa = np.power(10, perm_exp, dtype=np.float32) * 1e-2 # factor simple
        
        return m, phi, perm_exp, d_pampa
