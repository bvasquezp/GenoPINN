"""
GenoPINN Configuration Module.

Central configuration for ADME gene lists, file paths, hyperparameters,
and physical constants used throughout the project.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List


# ===========================================================================
# Project Paths
# ===========================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

RAW_PAMPA_DIR = RAW_DIR / "pampa"
RAW_SCRNA_DIR = RAW_DIR / "scrna"


# ===========================================================================
# ADME Gene Lists
# ===========================================================================
# Curated lists of ADME-relevant genes for intestinal permeability modeling.
# Sources: PharmGKB, DrugBank, IUPHAR, literature review (2022-2026).

ADME_GENES: Dict[str, List[str]] = {
    # -----------------------------------------------------------------------
    # Solute Carrier Transporters (SLC) — Influx transporters
    # Key intestinal uptake transporters for drug absorption
    # -----------------------------------------------------------------------
    "SLC": [
        "SLC15A1",   # PEPT1 — Di/tripeptide transporter (intestinal absorption)
        "SLC15A2",   # PEPT2 — Peptide transporter 2
        "SLC22A1",   # OCT1 — Organic cation transporter 1
        "SLC22A2",   # OCT2 — Organic cation transporter 2
        "SLC22A3",   # OCT3 — Organic cation transporter 3
        "SLC22A6",   # OAT1 — Organic anion transporter 1
        "SLC22A8",   # OAT3 — Organic anion transporter 3
        "SLC10A2",   # ASBT — Apical sodium-dependent bile acid transporter
        "SLCO2B1",   # OATP2B1 — Organic anion transporting polypeptide
        "SLCO1A2",   # OATP1A2
        "SLC28A1",   # CNT1 — Concentrative nucleoside transporter 1
        "SLC28A2",   # CNT2 — Concentrative nucleoside transporter 2
        "SLC29A1",   # ENT1 — Equilibrative nucleoside transporter 1
        "SLC29A2",   # ENT2 — Equilibrative nucleoside transporter 2
        "SLC16A1",   # MCT1 — Monocarboxylate transporter 1
        "SLC5A1",    # SGLT1 — Sodium-glucose co-transporter 1
        "SLC2A2",    # GLUT2 — Glucose transporter 2
        "SLC6A19",   # B0AT1 — Neutral amino acid transporter
        "SLC7A9",    # b(0,+)AT — Amino acid transporter
    ],

    # -----------------------------------------------------------------------
    # ABC Transporters — Efflux transporters
    # Limit drug absorption by pumping drugs back into intestinal lumen
    # -----------------------------------------------------------------------
    "ABC": [
        "ABCB1",     # P-gp / MDR1 — Major efflux pump, broad substrate specificity
        "ABCC1",     # MRP1 — Multidrug resistance-associated protein 1
        "ABCC2",     # MRP2 — Apical efflux, conjugated metabolites
        "ABCC3",     # MRP3 — Basolateral efflux
        "ABCC4",     # MRP4 — Nucleotide analogs
        "ABCG2",     # BCRP — Breast cancer resistance protein
        "ABCB4",     # MDR3 — Phospholipid transporter
        "ABCB11",    # BSEP — Bile salt export pump
    ],

    # -----------------------------------------------------------------------
    # Cytochrome P450 Enzymes — Phase I metabolism
    # Pre-systemic metabolism affects effective permeability
    # -----------------------------------------------------------------------
    "CYP": [
        "CYP3A4",    # Major intestinal CYP, metabolizes ~50% of drugs
        "CYP3A5",    # Polymorphic, intestinal expression varies
        "CYP2C9",    # NSAIDs, warfarin metabolism
        "CYP2C19",   # PPIs, clopidogrel
        "CYP2D6",    # Highly polymorphic, opioids, antidepressants
        "CYP1A2",    # Aromatic amines, caffeine
        "CYP2B6",    # Efavirenz, cyclophosphamide
        "CYP2J2",    # Intestinal-specific, arachidonic acid
        "CYP2C8",    # Paclitaxel, repaglinide
        "CYP1A1",    # Polycyclic aromatic hydrocarbons
    ],

    # -----------------------------------------------------------------------
    # UDP-Glucuronosyltransferases (UGT) — Phase II metabolism
    # Conjugation enzymes that modify drug permeability
    # -----------------------------------------------------------------------
    "UGT": [
        "UGT1A1",    # Bilirubin, SN-38 glucuronidation
        "UGT1A3",    # Bile acid conjugation
        "UGT1A4",    # Lamotrigine, trifluoperazine
        "UGT1A6",    # Serotonin, acetaminophen
        "UGT1A8",    # Intestinal-specific isoform
        "UGT1A10",   # Intestinal-specific, mycophenolic acid
        "UGT2B7",    # Morphine, zidovudine glucuronidation
        "UGT2B15",   # Oxazepam, lorazepam
        "UGT2B17",   # Testosterone, dihydrotestosterone
    ],
}

# Flat list of all ADME genes
ALL_ADME_GENES: List[str] = []
for _family, _genes in ADME_GENES.items():
    ALL_ADME_GENES.extend(_genes)

# Total dimension of the genomic input vector (d_g)
D_GENOMIC = len(ALL_ADME_GENES)


# ===========================================================================
# Intestinal Cell Types of Interest
# ===========================================================================
# Cell types from the Gut Cell Atlas relevant to drug absorption modeling.

INTESTINAL_CELL_TYPES: List[str] = [
    "Enterocyte",                 # Primary absorptive cells
    "Enterocyte (immature)",      # Immature absorptive cells
    "Goblet cell",                # Mucus-producing cells (barrier)
    "Enteroendocrine cell",       # Hormone-secreting cells
    "Paneth cell",                # Antimicrobial peptides
    "Transit-amplifying (TA)",    # Proliferating progenitor cells
    "Stem cell",                  # Intestinal stem cells (Lgr5+)
    "Tuft cell",                  # Chemosensory cells
    "M cell",                     # Microfold cells (transcytosis)
]


# ===========================================================================
# Molecular Fingerprint Configuration
# ===========================================================================

@dataclass
class FingerprintConfig:
    """Configuration for molecular fingerprint generation."""

    # Morgan / ECFP4
    morgan_radius: int = 2
    morgan_n_bits: int = 2048

    # MACCS keys
    use_maccs: bool = True
    maccs_n_bits: int = 166  # Fixed by definition

    # Physicochemical descriptors
    physicochemical_descriptors: List[str] = field(default_factory=lambda: [
        "MolWt",          # Molecular Weight
        "MolLogP",        # Crippen LogP
        "TPSA",           # Topological Polar Surface Area
        "NumRotatableBonds",
        "NumHDonors",     # H-bond donors
        "NumHAcceptors",  # H-bond acceptors
    ])

    @property
    def total_dim(self) -> int:
        """Total dimensionality of combined fingerprint vector (d_m ≈ 2220)."""
        d = self.morgan_n_bits
        if self.use_maccs:
            d += self.maccs_n_bits
        d += len(self.physicochemical_descriptors)
        return d


FINGERPRINT_CONFIG = FingerprintConfig()

# Total dimension of the chemical input vector (d_m)
D_CHEMICAL = FINGERPRINT_CONFIG.total_dim


# ===========================================================================
# PINN Hyperparameters
# ===========================================================================

@dataclass
class PINNConfig:
    """Hyperparameters for the GenoPINN architecture."""

    # D_eff Network architecture
    chem_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    gene_hidden_dims: List[int] = field(default_factory=lambda: [128, 128])
    fusion_hidden_dims: List[int] = field(default_factory=lambda: [128, 64])

    # Training
    learning_rate: float = 1e-3
    epochs: int = 5000
    batch_size: int = 64
    scheduler_patience: int = 200
    scheduler_factor: float = 0.5

    # Loss weights
    lambda_physics: float = 1.0   # λ₁ — Fick's Law residual weight
    lambda_reg: float = 0.01      # λ₂ — Regularization weight
    lambda_sparsity: float = 0.1  # λ₃ — L1 sparsity on genomic gradient
    weight_decay: float = 1e-4    # L2 weight decay

    # Physics
    membrane_thickness_cm: float = 0.0125  # PAMPA membrane thickness (125 μm)
    n_collocation_points: int = 1000       # Points for PDE residual evaluation

    # Activation for D_eff output (ensures D_eff > 0)
    # Using softplus: f(x) = ln(1 + exp(x))
    output_activation: str = "softplus"


PINN_CONFIG = PINNConfig()


# ===========================================================================
# scRNA-seq Processing Parameters
# ===========================================================================

@dataclass
class ScRNAConfig:
    """Configuration for scRNA-seq data processing."""

    # Quality control thresholds
    min_genes_per_cell: int = 200
    min_cells_per_gene: int = 3
    max_pct_mito: float = 20.0
    min_counts: int = 500

    # Normalization
    target_sum: float = 1e4  # Normalize to 10,000 counts per cell

    # Highly variable genes (for clustering, not for ADME extraction)
    n_top_genes: int = 2000
    hvg_flavor: str = "seurat_v3"

    # Dimensionality reduction
    n_pcs: int = 50
    n_neighbors: int = 15

    # Clustering
    leiden_resolution: float = 0.8


SCRNA_CONFIG = ScRNAConfig()


# ===========================================================================
# PAMPA Data Curation Parameters
# ===========================================================================

@dataclass
class PAMPAConfig:
    """Configuration for PAMPA data curation."""

    # ChEMBL assay types to search
    assay_keywords: List[str] = field(default_factory=lambda: [
        "PAMPA",
        "parallel artificial membrane permeability",
    ])

    # Permeability thresholds for classification
    high_perm_threshold: float = -4.5   # log Peff (cm/s), high permeability
    low_perm_threshold: float = -6.0    # log Peff (cm/s), low permeability

    # Outlier removal
    peff_min: float = -8.0  # log Peff lower bound
    peff_max: float = -2.0  # log Peff upper bound

    # Minimum dataset size after curation
    min_compounds: int = 100


PAMPA_CONFIG = PAMPAConfig()
