import argparse
import os
import sys
import subprocess
from pathlib import Path

# Configuración de URLs
HCA_GUT_URL = "https://cellxgene.cziscience.com/e/53d208b0-2cfd-4366-9866-c3c6114081bc.h5ad" # Reemplazar con el enlace directo actual si expira
TARGET_DIR = Path("data/raw/scrna")
TARGET_FILE = TARGET_DIR / "gut_atlas.h5ad"

def show_manual_instructions():
    print("="*60)
    print("🧠 GenoPINN: Descarga Manual del Human Gut Cell Atlas")
    print("="*60)
    print(f"URL: {HCA_GUT_URL}")
    print("\nInstrucciones:")
    print("1. Abre el enlace en tu navegador.")
    print("2. Descarga el archivo .h5ad completo (puede pesar varios GB).")
    print(f"3. Guarda el archivo descargado como: {TARGET_FILE.absolute()}")
    print("="*60)

def download_automated():
    print(f"Verificando directorio: {TARGET_DIR}")
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    
    if TARGET_FILE.exists():
        print(f"✅ El archivo {TARGET_FILE} ya existe. Ocupa {TARGET_FILE.stat().st_size / (1024**3):.2f} GB.")
        return
        
    print(f"⏳ Iniciando descarga de {HCA_GUT_URL}...")
    print(f"Guardando en {TARGET_FILE} (Esto puede tardar un rato...)")
    
    try:
        # Usamos curl porque es nativo en Windows/Linux/Mac hoy en día
        subprocess.run(
            ["curl", "-L", "-o", str(TARGET_FILE), HCA_GUT_URL], 
            check=True
        )
        print(f"✅ Descarga completada exitosamente: {TARGET_FILE}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error durante la descarga: {e}", file=sys.stderr)
        print("Sugerencia: Intenta la descarga manual usando el modo `--manual`.")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ 'curl' no se encontró en el sistema. Intenta la descarga manual.")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Descarga el dataset scRNA-seq del Gut Cell Atlas.")
    parser.add_argument(
        "--manual", 
        action="store_true", 
        help="Muestra las instrucciones para descargar el archivo manualmente."
    )
    
    args = parser.parse_args()
    
    if args.manual:
        show_manual_instructions()
    else:
        # Intentamos automatizado por defecto
        download_automated()

if __name__ == "__main__":
    main()
