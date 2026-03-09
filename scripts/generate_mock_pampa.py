import pandas as pd
import numpy as np
from pathlib import Path
import random

def create_mock_pampa_csv(output_path: str | Path, n_samples: int = 2000):
    """
    Genera un archivo CSV con columnas estándar que simulan un conjunto de datos PAMPA de ChEMBL.
    Contiene SMILES válidos básicos para que RDKit pueda calcular huellas químicas sin fallar.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    
    # Bloques constructores SMILES para variedad química (Aspirina, Ibuprofeno, Cafeína, etc. simplificados)
    base_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C", "c1ccccc1", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        "CC1(C)C2CCC1(C)C(=O)C2", "CC(C)(C)NCC(O)c1ccc(O)c(O)c1", "NC(N)=Nc1nc(cs1)CSCCNC(=N)NC#N"
    ]
    
    # Generar iteraciones largas con C-C adiciones para crear falsos análogos
    smiles_col = []
    for i in range(n_samples):
        base = random.choice(base_smiles)
        # Añade cadenas alifáticas irreales pero válidas para RDKit
        extension = "C" * random.randint(0, 10)
        if extension:
             base = base + extension
        smiles_col.append(base)
        
    # log Peff target centrado en membranas lipídicas típicas (-5 cm/s)
    perm_val = np.random.normal(loc=-5.0, scale=0.8, size=n_samples)
    
    # Crear DataFrame mock de ChEMBL
    df = pd.DataFrame({
        "Molecule ChEMBL ID": [f"CHEMBL_MOCK_{i}" for i in range(n_samples)],
        "Smiles": smiles_col,
        "Standard Value": perm_val, # asimilamos Peff a Standard Value
        "Standard Units": ["log_pe"] * n_samples # El curator soporta log_pe o nm/s
    })
    
    df.to_csv(out, index=False)
    print(f"✅ Archivo PAMPA (Mock) generado exitosamente en: {out}")

if __name__ == "__main__":
    create_mock_pampa_csv("data/raw/pampa/chembl_mock_pampa.csv")
