"""
ADME Gene Expression Extractor for GenoPINN.

Extracts expression profiles of ADME-relevant genes (SLC, ABC, CYP, UGT)
from processed scRNA-seq data and generates the genomic input vectors (φ)
for the D_eff neural network.

The key output is a matrix of shape (n_cell_types × d_g) where:
    - n_cell_types = number of intestinal cell types
    - d_g = number of ADME genes (≈46)

This matrix represents the average expression of each ADME gene
per intestinal cell type, serving as the genomic encoding of the
biological environment that modulates drug permeability.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import pandas as pd
import anndata as ad

from genopinn.config import ADME_GENES, ALL_ADME_GENES, INTESTINAL_CELL_TYPES

logger = logging.getLogger(__name__)


class ADMEExtractor:
    """
    Extracts ADME gene expression profiles from processed scRNA-seq data.

    Generates the genomic input vector φ ∈ ℝ^{d_g} that modulates D_eff
    in the GenoPINN architecture. The vector represents the expression
    landscape of drug transporters and metabolizing enzymes in intestinal
    epithelium.

    Parameters
    ----------
    adata : AnnData
        Processed scRNA-seq data (post QC, normalization, clustering).
    cell_type_column : str
        Column in adata.obs containing cell type annotations.
    gene_families : dict, optional
        Dictionary of gene family names to gene lists.
        Defaults to ADME_GENES from config.

    Example
    -------
    >>> extractor = ADMEExtractor(adata, cell_type_column="cell_type")
    >>> profiles = extractor.extract_adme_profiles()
    >>> print(f"Expression matrix shape: {profiles.shape}")
    """

    def __init__(
        self,
        adata: ad.AnnData,
        cell_type_column: str = "cell_type",
        gene_families: Optional[Dict[str, List[str]]] = None,
    ):
        self.adata = adata
        self.cell_type_column = cell_type_column
        self.gene_families = gene_families or ADME_GENES
        self._all_genes = []
        for genes in self.gene_families.values():
            self._all_genes.extend(genes)

        # Track which genes are found / missing
        self.found_genes: List[str] = []
        self.missing_genes: List[str] = []
        self._validate_inputs()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_inputs(self) -> None:
        """Validate that the AnnData object has required annotations."""
        if self.cell_type_column not in self.adata.obs.columns:
            raise ValueError(
                f"Cell type column '{self.cell_type_column}' not found in "
                f"adata.obs. Available columns: {list(self.adata.obs.columns)}"
            )

        # Check gene overlap
        available_genes = set(self.adata.var_names)
        self.found_genes = [g for g in self._all_genes if g in available_genes]
        self.missing_genes = [g for g in self._all_genes if g not in available_genes]

        logger.info(
            "ADME gene coverage: %d/%d found (%.1f%%)",
            len(self.found_genes),
            len(self._all_genes),
            100 * len(self.found_genes) / len(self._all_genes),
        )

        if self.missing_genes:
            logger.warning(
                "Missing %d ADME genes: %s",
                len(self.missing_genes),
                ", ".join(self.missing_genes[:10])
                + ("..." if len(self.missing_genes) > 10 else ""),
            )

        if len(self.found_genes) == 0:
            raise ValueError(
                "No ADME genes found in the dataset. "
                "Check gene name format (HGNC symbols expected)."
            )

    # ------------------------------------------------------------------
    # Core Extraction
    # ------------------------------------------------------------------

    def extract_adme_profiles(
        self,
        scaling: str = "zscore",
        use_raw: bool = False,
    ) -> pd.DataFrame:
        """
        Extract mean ADME gene expression per cell type.

        Parameters
        ----------
        scaling : str
            Scaling method: 'zscore', 'minmax', or 'none'.
        use_raw : bool
            If True, use raw counts (adata.layers['counts']) instead
            of normalized values.

        Returns
        -------
        pd.DataFrame
            Expression matrix of shape (n_cell_types × n_adme_genes)
            with cell types as index and gene names as columns.
        """
        logger.info("Extracting ADME profiles (scaling=%s, use_raw=%s)", scaling, use_raw)

        # Select expression matrix
        if use_raw and "counts" in self.adata.layers:
            expr_layer = self.adata.layers["counts"]
        else:
            expr_layer = self.adata.X

        # Subset to found ADME genes
        gene_mask = self.adata.var_names.isin(self.found_genes)
        adme_data = self.adata[:, gene_mask]

        if use_raw and "counts" in self.adata.layers:
            expr_matrix = adme_data.layers["counts"]
        else:
            expr_matrix = adme_data.X

        # Convert sparse matrix to dense if needed
        if hasattr(expr_matrix, "toarray"):
            expr_matrix = expr_matrix.toarray()

        # Create DataFrame with cell type labels
        expr_df = pd.DataFrame(
            expr_matrix,
            index=self.adata.obs[self.cell_type_column].values,
            columns=adme_data.var_names,
        )

        # Compute mean expression per cell type
        mean_expression = expr_df.groupby(level=0).mean()

        # Apply scaling
        mean_expression = self._apply_scaling(mean_expression, method=scaling)

        # Reorder columns by gene family for interpretability
        ordered_cols = [g for g in self._all_genes if g in mean_expression.columns]
        mean_expression = mean_expression[ordered_cols]

        logger.info(
            "ADME profiles extracted: %d cell types × %d genes",
            mean_expression.shape[0],
            mean_expression.shape[1],
        )

        return mean_expression

    def extract_per_cell_profiles(self) -> pd.DataFrame:
        """
        Extract ADME gene expression for each individual cell.

        Useful for single-cell resolution analysis rather than
        cell-type averages.

        Returns
        -------
        pd.DataFrame
            Matrix of shape (n_cells × n_adme_genes).
        """
        gene_mask = self.adata.var_names.isin(self.found_genes)
        adme_data = self.adata[:, gene_mask]
        expr_matrix = adme_data.X

        if hasattr(expr_matrix, "toarray"):
            expr_matrix = expr_matrix.toarray()

        df = pd.DataFrame(
            expr_matrix,
            index=self.adata.obs_names,
            columns=adme_data.var_names,
        )

        # Add cell type as a metadata column
        df["cell_type"] = self.adata.obs[self.cell_type_column].values

        return df

    # ------------------------------------------------------------------
    # Gene Family Analysis
    # ------------------------------------------------------------------

    def get_family_summary(self) -> pd.DataFrame:
        """
        Get expression summary statistics per gene family.

        Returns
        -------
        pd.DataFrame
            Summary with mean, std, max expression per gene family
            across cell types.
        """
        profiles = self.extract_adme_profiles(scaling="none")
        rows = []

        for family_name, gene_list in self.gene_families.items():
            found_in_family = [g for g in gene_list if g in profiles.columns]
            if not found_in_family:
                continue

            family_expr = profiles[found_in_family]
            rows.append({
                "family": family_name,
                "n_genes_total": len(gene_list),
                "n_genes_found": len(found_in_family),
                "mean_expression": family_expr.values.mean(),
                "max_expression": family_expr.values.max(),
                "top_gene": family_expr.mean().idxmax(),
                "top_gene_mean": family_expr.mean().max(),
                "top_cell_type": family_expr.mean(axis=1).idxmax(),
            })

        return pd.DataFrame(rows)

    def get_gene_coverage_report(self) -> Dict[str, dict]:
        """
        Report gene coverage per family.

        Returns
        -------
        dict
            Dictionary mapping family names to coverage information.
        """
        report = {}
        available = set(self.adata.var_names)

        for family_name, gene_list in self.gene_families.items():
            found = [g for g in gene_list if g in available]
            missing = [g for g in gene_list if g not in available]
            report[family_name] = {
                "total": len(gene_list),
                "found": len(found),
                "missing": len(missing),
                "coverage_pct": 100 * len(found) / len(gene_list) if gene_list else 0,
                "found_genes": found,
                "missing_genes": missing,
            }

        return report

    # ------------------------------------------------------------------
    # Scaling
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_scaling(df: pd.DataFrame, method: str = "zscore") -> pd.DataFrame:
        """
        Apply scaling to the expression matrix.

        Parameters
        ----------
        df : pd.DataFrame
            Raw mean expression matrix.
        method : str
            'zscore' — zero mean, unit variance per gene
            'minmax' — scale to [0, 1] per gene
            'none' — no scaling

        Returns
        -------
        pd.DataFrame
            Scaled expression matrix.
        """
        if method == "zscore":
            mean = df.mean(axis=0)
            std = df.std(axis=0).replace(0, 1)  # Avoid division by zero
            return (df - mean) / std

        elif method == "minmax":
            min_val = df.min(axis=0)
            max_val = df.max(axis=0)
            range_val = (max_val - min_val).replace(0, 1)
            return (df - min_val) / range_val

        elif method == "none":
            return df

        else:
            raise ValueError(f"Unknown scaling method: {method}. Use 'zscore', 'minmax', or 'none'.")

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def save_profiles(
        self,
        output_path: str | Path,
        scaling: str = "zscore",
        format: str = "parquet",
    ) -> None:
        """
        Save extracted ADME profiles to disk.

        Parameters
        ----------
        output_path : str or Path
            Output file path.
        scaling : str
            Scaling method to apply before saving.
        format : str
            'parquet' or 'csv'.
        """
        profiles = self.extract_adme_profiles(scaling=scaling)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "parquet":
            profiles.to_parquet(output_path)
        elif format == "csv":
            profiles.to_csv(output_path)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info("Saved ADME profiles to %s", output_path)

    def generate_phi_vector(
        self,
        cell_type: str = "Enterocyte",
        scaling: str = "zscore",
    ) -> np.ndarray:
        """
        Generate the genomic input vector φ for a specific cell type.

        This is the vector that feeds into the genomic branch of the
        D_eff neural network.

        Parameters
        ----------
        cell_type : str
            Cell type to extract the expression vector for.
        scaling : str
            Scaling method.

        Returns
        -------
        np.ndarray
            Vector φ ∈ ℝ^{d_g} of ADME gene expression values.
        """
        profiles = self.extract_adme_profiles(scaling=scaling)

        if cell_type not in profiles.index:
            available = list(profiles.index)
            raise ValueError(
                f"Cell type '{cell_type}' not found. Available: {available}"
            )

        phi = profiles.loc[cell_type].values.astype(np.float32)
        logger.info("Generated φ vector for '%s': shape=%s", cell_type, phi.shape)
        return phi
