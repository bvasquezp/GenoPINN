#!/usr/bin/env python3
"""
GenoPINN Data Preparation Orchestrator.

Conecta todos los módulos de ETL de la Fase 1:
1. PAMPACurator (Carga CSVs -> Filtrado -> processed/pampa_curated.parquet)
2. FingerprintGenerator (SMILES -> 2220 descriptores -> processed/fingerprints.parquet)
3. ScRNAProcessor & ADMEExtractor (H5AD -> QC/Norm -> 46 ADME genes por cluster -> processed/expression_matrix.parquet)

Uso:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --use-mock
"""
import argparse
import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Configuración del paquete local
sys.path.append(str(Path(__file__).parent.parent))

from genopinn.data.pampa_curator import PAMPACurator
from genopinn.data.fingerprint_generator import FingerprintGenerator
from genopinn.data.scrna_processor import ScRNAProcessor
from genopinn.data.adme_extractor import ADMEExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

def ensure_directories():
    """Crea la estructura de carpetas si no existe."""
    (RAW_DIR / "pampa").mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "scrna").mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def step_1_and_2_pampa_and_chemistry(use_mock: bool):
    """Paso 1: Curación PAMPA y Paso 2: Generación de Fingerprints Químicos"""
    pampa_raw_dir = RAW_DIR / "pampa"
    pampa_out = PROCESSED_DIR / "pampa_curated.parquet"
    fp_out = PROCESSED_DIR / "fingerprints.parquet"

    if use_mock:
        logger.info("-> [Step 1] Generando dataset PAMPA sintético...")
        from scripts.generate_mock_pampa import create_mock_pampa_csv
        create_mock_pampa_csv(pampa_raw_dir / "chembl_mock_pampa.csv", n_samples=500)

    # Verifica que haya algo que curar
    if not list(pampa_raw_dir.glob("*.csv")):
        logger.error(f"No hay archivos CSV en {pampa_raw_dir}. Usa --use-mock o descarga datos reales.")
        sys.exit(1)

    # 1. Ejecutar PAMPA Curator
    logger.info("-> [Step 1] Ejecutando PAMPACurator...")
    curator = PAMPACurator(input_path=pampa_raw_dir)
    df_curated = curator.run_pipeline(output_path=pampa_out)
    
    unique_smiles = df_curated["canonical_smiles"].dropna().unique().tolist()
    if not unique_smiles:
        logger.error("No se encontraron SMILES válidos tras la curación.")
        sys.exit(1)

    # 2. Ejecutar Fingerprint Generator
    logger.info(f"-> [Step 2] Computando huellas moleculares para {len(unique_smiles)} SMILES únicos...")
    fp_gen = FingerprintGenerator(unique_smiles)
    fp_df = fp_gen.generate_combined(output_path=fp_out)
    logger.info(f"Matriz química computada exitosamente: {fp_df.shape}")

def step_3_scrna_and_adme(use_mock: bool):
    """Paso 3: Transcriptómica scRNA-seq y Vector de Expresión φ"""
    scrna_raw = RAW_DIR / "scrna" / "gut_atlas.h5ad"
    expr_out = PROCESSED_DIR / "expression_matrix.parquet"

    if use_mock:
        logger.info("-> [Step 3] Usando simulación rápida para perfiles ADME...")
        # Simular una matriz (CellTypes x 46Genes) de la forma esperada
        from genopinn.config import INTESTINAL_CELL_TYPES, D_GENOMIC, ADME_GENES
        genes = [g for fam in ADME_GENES.values() for g in fam]
        data = np.random.randn(len(INTESTINAL_CELL_TYPES), D_GENOMIC)
        df_expr = pd.DataFrame(data, index=INTESTINAL_CELL_TYPES, columns=genes)
        df_expr.to_parquet(expr_out)
        logger.info(f"Matriz genómica sintética guardada: {df_expr.shape}")
        return

    if not scrna_raw.exists():
        logger.error(f"Archivo {scrna_raw} no encontrado. Módulo saltado.")
        logger.error("Ejecute 'python scripts/download_gut_atlas.py' o use '--use-mock'.")
        sys.exit(1)

    logger.info("-> [Step 3] Pipeline scRNA-seq iniciado (Esto consume mucha memoria)...")
    processor = ScRNAProcessor(str(scrna_raw))
    adata_processed = processor.run_pipeline()
    
    logger.info("-> [Step 4] Extrayendo perfiles ADME consolidados...")
    # El procesador por defecto etiqueta con 'cell_type'
    extractor = ADMEExtractor(adata_processed, cell_type_column='cell_type')
    extractor.save_profiles(output_path=expr_out, scaling="zscore", format="parquet")

def main():
    parser = argparse.ArgumentParser(description="GenoPINN - ETL Pipeline")
    parser.add_argument("--use-mock", action="store_true", help="Inyecta datos falsos para validar la integración")
    args = parser.parse_args()

    print("=" * 60)
    print("🧬 G E N O P I N N  —  Data Preparation Pipeline")
    print("=" * 60)

    try:
        ensure_directories()
        step_1_and_2_pampa_and_chemistry(args.use_mock)
        step_3_scrna_and_adme(args.use_mock)
        
        print("=" * 60)
        print("✅ EL PIPELINE FUE EJECUTADO EXITOSAMENTE.")
        print(f"Los artefactos para el entrenador PINN están listos en: {PROCESSED_DIR}/")
        
    except Exception as e:
        logger.error(f"Falla crítica en el pipeline: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
