# GenoPINN

**Redes Neuronales Físicamente Informadas con Integración Transcriptómica Single-Cell para la Predicción de Permeabilidad**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

GenoPINN es un framework híbrido que integra:

1. **Physics-Informed Neural Networks (PINNs)** con la Segunda Ley de Fick como restricción física
2. **Transcriptómica single-cell (scRNA-seq)** de tejido intestinal humano (transportadores SLC/ABC, enzimas CYP/UGT)
3. **Datos experimentales PAMPA** de permeabilidad pasiva

Para predecir un coeficiente de difusión efectivo $D_{eff}$ que supera la limitación de la difusión pasiva pura.

### Innovación Clave

```
D_eff(m, φ) = D_PAMPA · softplus(N_θ(m, φ))
```

Donde `m` es el vector de descriptores moleculares y `φ` es el perfil de expresión ADME del scRNA-seq.

---

## Project Structure

```
GenoPINN/
├── genopinn/              # Main package
│   ├── config.py          # Genes, paths, hyperparameters
│   ├── data/              # Data processing pipeline
│   │   ├── scrna_processor.py
│   │   ├── adme_extractor.py
│   │   ├── pampa_curator.py
│   │   └── fingerprint_generator.py
│   ├── models/            # Neural network architectures
│   │   ├── d_eff_network.py
│   │   ├── genopinn.py
│   │   └── losses.py
│   ├── physics/           # Physical constraints
│   │   └── fick.py
│   └── utils/             # Utilities
├── data/                  # Data directory (raw/processed/external)
├── notebooks/             # Jupyter notebooks for EDA & training
├── scripts/               # CLI scripts
├── tests/                 # Unit tests
└── docs/                  # Documentation & formulations
```

## Installation

```bash
# Clone the repository
git clone https://github.com/bvasquezp/GenoPINN.git
cd GenoPINN

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Usage

> El repositorio no incluye datos. Para probar el flujo sin descargar nada, `python scripts/prepare_data.py --use-mock` genera un conjunto **sintético**; los resultados obtenidos con él no tienen validez científica.

### 1. Data Processing

```python
from genopinn.data.scrna_processor import ScRNAProcessor
from genopinn.data.adme_extractor import ADMEExtractor
from genopinn.data.pampa_curator import PAMPACurator
from genopinn.data.fingerprint_generator import FingerprintGenerator

# Process scRNA-seq data
processor = ScRNAProcessor("data/raw/scrna/gut_atlas.h5ad")
adata = processor.run_pipeline()

# Extract ADME expression profiles
extractor = ADMEExtractor(adata)
expression_df = extractor.extract_adme_profiles()

# Curate PAMPA data
curator = PAMPACurator("data/raw/pampa/")
pampa_df = curator.run_pipeline()

# Generate molecular fingerprints
fp_gen = FingerprintGenerator(pampa_df["smiles"])
fingerprints_df = fp_gen.generate_combined()
```

### 2. Training

```python
from genopinn.models.genopinn import GenoPINNTrainer

trainer = GenoPINNTrainer(
    pampa_data=pampa_df,
    expression_data=expression_df,
    fingerprints=fingerprints_df,
)
trainer.train(epochs=5000, lr=1e-3)
```

---

## Citation

```bibtex
@thesis{genopinn2026,
  title={GenoPINN: Redes Neuronales Físicamente Informadas con Integración
         Transcriptómica Single-Cell para la Predicción de Permeabilidad},
  author={Benjamín},
  institution={Universidad Tecnológica Metropolitana (UTEM)},
  year={2026}
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.

---

> *Proyecto de tesis presentado al Instituto de Investigación y Desarrollo Tecnológico (IDT) — UTEM*
