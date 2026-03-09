"""
PAMPA Data Curator for GenoPINN.

Handles acquisition, cleaning, standardization, and validation of
Parallel Artificial Membrane Permeability Assay (PAMPA) data from
ChEMBL and literature sources.

Pipeline:
    1. Load raw PAMPA data (CSV from ChEMBL export or literature)
    2. Filter by assay type (PAMPA-specific)
    3. Standardize permeability units to log Peff (cm/s)
    4. Validate SMILES with RDKit
    5. Remove duplicates and outliers
    6. Compute basic molecular descriptors
    7. Export curated dataset

Notes:
    - ChEMBL data can be downloaded from:
      https://www.ebi.ac.uk/chembl/
      Search: assay_type = "PAMPA"
    - Literature sources should be formatted as CSV with columns:
      smiles, permeability_value, permeability_unit, reference
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, List, Union

import numpy as np
import pandas as pd

from genopinn.config import PAMPA_CONFIG

logger = logging.getLogger(__name__)

# Try to import RDKit — it's optional but recommended
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    logger.warning(
        "RDKit not available. SMILES validation and descriptor "
        "computation will be skipped. Install with: "
        "conda install -c conda-forge rdkit"
    )


class PAMPACurator:
    """
    Curates PAMPA permeability datasets for GenoPINN training.

    Parameters
    ----------
    input_path : str or Path
        Path to raw CSV file or directory containing CSV files.
    config : optional
        PAMPAConfig instance. Uses default if not provided.

    Example
    -------
    >>> curator = PAMPACurator("data/raw/pampa/")
    >>> df = curator.run_pipeline()
    >>> print(f"Curated: {len(df)} compounds")
    >>> print(f"log Peff range: [{df['log_peff'].min():.2f}, {df['log_peff'].max():.2f}]")
    """

    # Standard column names after curation
    REQUIRED_COLUMNS = ["smiles", "log_peff"]
    OUTPUT_COLUMNS = [
        "smiles",
        "canonical_smiles",
        "log_peff",
        "perm_class",        # high / medium / low
        "mol_weight",
        "logp",
        "tpsa",
        "hbd",
        "hba",
        "rotatable_bonds",
        "source",
    ]

    def __init__(
        self,
        input_path: str | Path,
        config: Optional[object] = None,
    ):
        self.input_path = Path(input_path)
        self.config = config or PAMPA_CONFIG
        self.data: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def run_pipeline(
        self,
        output_path: Optional[str | Path] = None,
    ) -> pd.DataFrame:
        """
        Execute the full PAMPA curation pipeline.

        Parameters
        ----------
        output_path : optional
            Path to save curated data. If None, not saved.

        Returns
        -------
        pd.DataFrame
            Curated PAMPA dataset.
        """
        logger.info("=" * 60)
        logger.info("GenoPINN PAMPA Data Curation Pipeline")
        logger.info("=" * 60)

        self.load_data()
        self.standardize_columns()
        self.convert_units()
        self.validate_smiles()
        self.remove_duplicates()
        self.remove_outliers()
        self.compute_descriptors()
        self.classify_permeability()

        if output_path is not None:
            self.save(output_path)

        self._log_summary()
        return self.data

    # ------------------------------------------------------------------
    # Step 1: Load
    # ------------------------------------------------------------------

    def load_data(self) -> pd.DataFrame:
        """Load raw PAMPA data from CSV file(s)."""
        logger.info("Loading data from %s", self.input_path)

        if self.input_path.is_dir():
            # Load all CSVs in directory
            csv_files = list(self.input_path.glob("*.csv"))
            if not csv_files:
                raise FileNotFoundError(
                    f"No CSV files found in {self.input_path}"
                )
            dfs = []
            for f in csv_files:
                df = pd.read_csv(f)
                df["source"] = f.stem
                dfs.append(df)
                logger.info("  Loaded %s: %d rows", f.name, len(df))
            self.data = pd.concat(dfs, ignore_index=True)
        else:
            self.data = pd.read_csv(self.input_path)
            self.data["source"] = self.input_path.stem

        logger.info("Total raw records: %d", len(self.data))
        return self.data

    # ------------------------------------------------------------------
    # Step 2: Standardize columns
    # ------------------------------------------------------------------

    def standardize_columns(self) -> None:
        """Standardize column names to a canonical format."""
        if self.data is None:
            raise RuntimeError("Call load_data() first.")

        # Common column name mappings from ChEMBL and literature
        column_mapping = {
            # SMILES
            "Smiles": "smiles",
            "SMILES": "smiles",
            "canonical_smiles": "smiles",
            "Canonical Smiles": "smiles",
            "compound_smiles": "smiles",
            "Molecule ChEMBL ID": "chembl_id",
            # Permeability
            "Standard Value": "permeability_value",
            "standard_value": "permeability_value",
            "Peff": "permeability_value",
            "peff": "permeability_value",
            "permeability": "permeability_value",
            "Pe": "permeability_value",
            "log_pe": "log_peff",
            "logPe": "log_peff",
            "logPeff": "log_peff",
            "Log Peff": "log_peff",
            # Units
            "Standard Units": "permeability_unit",
            "standard_units": "permeability_unit",
            "unit": "permeability_unit",
        }

        # Apply mapping (only for columns that exist)
        rename_map = {k: v for k, v in column_mapping.items() if k in self.data.columns}
        self.data = self.data.rename(columns=rename_map)

        logger.info("Standardized columns: %s", list(self.data.columns))

    # ------------------------------------------------------------------
    # Step 3: Convert units
    # ------------------------------------------------------------------

    def convert_units(self) -> None:
        """Convert permeability values to log Peff (cm/s)."""
        if self.data is None:
            raise RuntimeError("Call load_data() first.")

        # If log_peff already exists, skip conversion
        if "log_peff" in self.data.columns:
            self.data["log_peff"] = pd.to_numeric(
                self.data["log_peff"], errors="coerce"
            )
            n_valid = self.data["log_peff"].notna().sum()
            logger.info("log_peff column found: %d valid values", n_valid)
            return

        if "permeability_value" not in self.data.columns:
            raise ValueError(
                "Neither 'log_peff' nor 'permeability_value' column found. "
                "Cannot compute permeability."
            )

        # Convert numeric
        self.data["permeability_value"] = pd.to_numeric(
            self.data["permeability_value"], errors="coerce"
        )

        # Detect unit and convert
        if "permeability_unit" in self.data.columns:
            # Handle different units
            unit_col = self.data["permeability_unit"].fillna("").str.lower()

            # nm/s → cm/s (divide by 1e7)
            mask_nm = unit_col.str.contains("nm")
            # 10^-6 cm/s (standard ChEMBL) → cm/s
            mask_10e6 = unit_col.str.contains("10.*-6|1e-6|e-6")

            self.data["peff_cm_s"] = self.data["permeability_value"]
            self.data.loc[mask_nm, "peff_cm_s"] /= 1e7
            self.data.loc[mask_10e6, "peff_cm_s"] *= 1e-6
        else:
            # Assume values are in 10^-6 cm/s (ChEMBL default)
            logger.warning(
                "No unit column found. Assuming values are in 10^-6 cm/s."
            )
            self.data["peff_cm_s"] = self.data["permeability_value"] * 1e-6

        # Compute log10
        self.data["log_peff"] = np.log10(
            self.data["peff_cm_s"].clip(lower=1e-12)  # Avoid log(0)
        )

        n_valid = self.data["log_peff"].notna().sum()
        logger.info("Converted to log Peff: %d valid values", n_valid)

    # ------------------------------------------------------------------
    # Step 4: Validate SMILES
    # ------------------------------------------------------------------

    def validate_smiles(self) -> None:
        """Validate and canonicalize SMILES using RDKit."""
        if self.data is None:
            raise RuntimeError("Call load_data() first.")

        if "smiles" not in self.data.columns:
            raise ValueError("No 'smiles' column found in data.")

        n_before = len(self.data)

        if not RDKIT_AVAILABLE:
            logger.warning("RDKit not available — skipping SMILES validation")
            self.data["canonical_smiles"] = self.data["smiles"]
            return

        canonical = []
        valid_mask = []

        for smi in self.data["smiles"]:
            if pd.isna(smi) or not isinstance(smi, str):
                canonical.append(None)
                valid_mask.append(False)
                continue

            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                canonical.append(Chem.MolToSmiles(mol, isomericSmiles=True))
                valid_mask.append(True)
            else:
                canonical.append(None)
                valid_mask.append(False)

        self.data["canonical_smiles"] = canonical
        self.data = self.data[valid_mask].reset_index(drop=True)

        n_after = len(self.data)
        logger.info(
            "SMILES validation: %d → %d compounds (%d invalid removed)",
            n_before, n_after, n_before - n_after,
        )

    # ------------------------------------------------------------------
    # Step 5: Remove duplicates
    # ------------------------------------------------------------------

    def remove_duplicates(self) -> None:
        """Remove duplicate compounds, keeping the median permeability."""
        if self.data is None:
            raise RuntimeError("Call load_data() first.")

        smiles_col = "canonical_smiles" if "canonical_smiles" in self.data.columns else "smiles"
        n_before = len(self.data)

        # Group by canonical SMILES and take median log_peff
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        agg_dict = {col: "median" for col in numeric_cols if col != "log_peff"}
        agg_dict["log_peff"] = "median"

        if "source" in self.data.columns:
            agg_dict["source"] = lambda x: "; ".join(x.unique())

        # Keep first occurrence for non-numeric columns
        first_row = self.data.groupby(smiles_col).first().reset_index()
        median_peff = self.data.groupby(smiles_col)["log_peff"].median().reset_index()

        self.data = first_row.drop(columns=["log_peff"], errors="ignore").merge(
            median_peff, on=smiles_col
        )

        n_after = len(self.data)
        logger.info(
            "Deduplication: %d → %d unique compounds",
            n_before, n_after,
        )

    # ------------------------------------------------------------------
    # Step 6: Remove outliers
    # ------------------------------------------------------------------

    def remove_outliers(self) -> None:
        """Remove outlier permeability values outside physical bounds."""
        if self.data is None:
            raise RuntimeError("Call load_data() first.")

        n_before = len(self.data)

        # Remove NaN
        self.data = self.data.dropna(subset=["log_peff"])

        # Apply bounds
        mask = (
            (self.data["log_peff"] >= self.config.peff_min)
            & (self.data["log_peff"] <= self.config.peff_max)
        )
        self.data = self.data[mask].reset_index(drop=True)

        n_after = len(self.data)
        logger.info(
            "Outlier removal (bounds [%.1f, %.1f]): %d → %d compounds",
            self.config.peff_min, self.config.peff_max,
            n_before, n_after,
        )

    # ------------------------------------------------------------------
    # Step 7: Compute descriptors
    # ------------------------------------------------------------------

    def compute_descriptors(self) -> None:
        """Compute basic molecular descriptors using RDKit."""
        if self.data is None:
            raise RuntimeError("Call load_data() first.")

        if not RDKIT_AVAILABLE:
            logger.warning("RDKit not available — skipping descriptor computation")
            for col in ["mol_weight", "logp", "tpsa", "hbd", "hba", "rotatable_bonds"]:
                if col not in self.data.columns:
                    self.data[col] = np.nan
            return

        smiles_col = "canonical_smiles" if "canonical_smiles" in self.data.columns else "smiles"

        descriptors = []
        for smi in self.data[smiles_col]:
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is not None:
                descriptors.append({
                    "mol_weight": Descriptors.MolWt(mol),
                    "logp": Descriptors.MolLogP(mol),
                    "tpsa": Descriptors.TPSA(mol),
                    "hbd": Lipinski.NumHDonors(mol),
                    "hba": Lipinski.NumHAcceptors(mol),
                    "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
                })
            else:
                descriptors.append({
                    "mol_weight": np.nan,
                    "logp": np.nan,
                    "tpsa": np.nan,
                    "hbd": np.nan,
                    "hba": np.nan,
                    "rotatable_bonds": np.nan,
                })

        desc_df = pd.DataFrame(descriptors)
        for col in desc_df.columns:
            self.data[col] = desc_df[col].values

        logger.info("Computed molecular descriptors for %d compounds", len(self.data))

    # ------------------------------------------------------------------
    # Step 8: Classify permeability
    # ------------------------------------------------------------------

    def classify_permeability(self) -> None:
        """Classify compounds into high/medium/low permeability bins."""
        if self.data is None:
            raise RuntimeError("Call load_data() first.")

        conditions = [
            self.data["log_peff"] >= self.config.high_perm_threshold,
            self.data["log_peff"] <= self.config.low_perm_threshold,
        ]
        choices = ["high", "low"]

        self.data["perm_class"] = np.select(conditions, choices, default="medium")

        counts = self.data["perm_class"].value_counts()
        logger.info(
            "Permeability classification: high=%d, medium=%d, low=%d",
            counts.get("high", 0),
            counts.get("medium", 0),
            counts.get("low", 0),
        )

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save(self, output_path: str | Path, format: str = "parquet") -> None:
        """Save curated dataset."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Select output columns that exist
        cols = [c for c in self.OUTPUT_COLUMNS if c in self.data.columns]
        export_df = self.data[cols]

        if format == "parquet":
            export_df.to_parquet(output_path, index=False)
        elif format == "csv":
            export_df.to_csv(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info("Saved curated PAMPA data to %s", output_path)

    def _log_summary(self) -> None:
        """Log summary statistics of the curated dataset."""
        if self.data is None:
            return

        logger.info("-" * 40)
        logger.info("PAMPA Curation Summary:")
        logger.info("  Total compounds: %d", len(self.data))
        logger.info("  log Peff range: [%.2f, %.2f]",
                     self.data["log_peff"].min(),
                     self.data["log_peff"].max())
        logger.info("  log Peff mean: %.2f ± %.2f",
                     self.data["log_peff"].mean(),
                     self.data["log_peff"].std())

        if "mol_weight" in self.data.columns:
            logger.info("  MW range: [%.0f, %.0f]",
                         self.data["mol_weight"].min(),
                         self.data["mol_weight"].max())
        logger.info("-" * 40)
