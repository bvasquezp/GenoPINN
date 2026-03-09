"""
scRNA-seq Data Processor for GenoPINN.

Handles loading, quality control, normalization, and preprocessing of
single-cell RNA sequencing data from the Gut Cell Atlas or similar
intestinal tissue datasets.

Pipeline:
    1. Load .h5ad file (AnnData format)
    2. Quality control filtering (genes, counts, mitochondrial %)
    3. Normalization (library size + log1p)
    4. Highly variable gene selection (for clustering)
    5. Dimensionality reduction (PCA)
    6. Neighborhood graph + Leiden clustering
    7. Cell type annotation (manual or transfer labels)

References:
    - Elmentaite et al. (2021) Nature — Gut Cell Atlas
    - Wolf et al. (2018) Genome Biology — Scanpy
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, List

import numpy as np
import scanpy as sc
import anndata as ad

from genopinn.config import SCRNA_CONFIG, INTESTINAL_CELL_TYPES

logger = logging.getLogger(__name__)


class ScRNAProcessor:
    """
    Processes raw scRNA-seq data from intestinal tissue for GenoPINN.

    This processor follows the standard Scanpy workflow with parameters
    tuned for intestinal epithelial datasets (Gut Cell Atlas).

    Parameters
    ----------
    input_path : str or Path
        Path to the raw .h5ad file.
    config : optional
        ScRNAConfig instance. Uses default if not provided.

    Example
    -------
    >>> processor = ScRNAProcessor("data/raw/scrna/gut_atlas.h5ad")
    >>> adata = processor.run_pipeline()
    >>> print(f"Cells: {adata.n_obs}, Genes: {adata.n_vars}")
    """

    def __init__(
        self,
        input_path: str | Path,
        config: Optional[object] = None,
    ):
        self.input_path = Path(input_path)
        self.config = config or SCRNA_CONFIG
        self.adata: Optional[ad.AnnData] = None
        self._qc_applied = False

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def run_pipeline(
        self,
        output_path: Optional[str | Path] = None,
    ) -> ad.AnnData:
        """
        Execute the full scRNA-seq processing pipeline.

        Parameters
        ----------
        output_path : optional
            Path to save processed AnnData (.h5ad). If None, not saved.

        Returns
        -------
        AnnData
            Processed AnnData object with QC, normalization, PCA,
            neighbors, and clustering applied.
        """
        logger.info("=" * 60)
        logger.info("GenoPINN scRNA-seq Processing Pipeline")
        logger.info("=" * 60)

        self.load_data()
        self.compute_qc_metrics()
        self.filter_cells_and_genes()
        self.normalize()
        self.find_highly_variable_genes()
        self.run_pca()
        self.compute_neighbors()
        self.cluster()

        if output_path is not None:
            self.save(output_path)

        logger.info("Pipeline complete. Final shape: %s", self.adata.shape)
        return self.adata

    # ------------------------------------------------------------------
    # Step 1: Load Data
    # ------------------------------------------------------------------

    def load_data(self) -> ad.AnnData:
        """Load raw .h5ad file into AnnData object."""
        logger.info("Loading data from %s", self.input_path)

        if not self.input_path.exists():
            raise FileNotFoundError(
                f"Input file not found: {self.input_path}\n"
                "Download the Gut Cell Atlas from: "
                "https://www.gutcellatlas.org/ or "
                "https://cellxgene.cziscience.com/"
            )

        self.adata = sc.read_h5ad(self.input_path)
        logger.info(
            "Loaded AnnData: %d cells × %d genes",
            self.adata.n_obs,
            self.adata.n_vars,
        )

        # Ensure gene names are unique
        self.adata.var_names_make_unique()

        return self.adata

    # ------------------------------------------------------------------
    # Step 2: QC Metrics
    # ------------------------------------------------------------------

    def compute_qc_metrics(self) -> None:
        """Compute quality control metrics including mitochondrial gene %."""
        if self.adata is None:
            raise RuntimeError("Call load_data() first.")

        # Identify mitochondrial genes
        self.adata.var["mt"] = self.adata.var_names.str.startswith("MT-")

        # Compute QC metrics
        sc.pp.calculate_qc_metrics(
            self.adata,
            qc_vars=["mt"],
            percent_top=None,
            log1p=False,
            inplace=True,
        )

        logger.info(
            "QC metrics computed. Median genes/cell: %.0f, "
            "Median counts/cell: %.0f, Median mito%%: %.1f%%",
            np.median(self.adata.obs["n_genes_by_counts"]),
            np.median(self.adata.obs["total_counts"]),
            np.median(self.adata.obs["pct_counts_mt"]),
        )

    # ------------------------------------------------------------------
    # Step 3: Filter
    # ------------------------------------------------------------------

    def filter_cells_and_genes(self) -> None:
        """Apply quality control filters to remove low-quality cells/genes."""
        if self.adata is None:
            raise RuntimeError("Call load_data() first.")

        n_before = self.adata.n_obs
        logger.info("Filtering with thresholds: min_genes=%d, min_counts=%d, max_mito=%.1f%%",
                     self.config.min_genes_per_cell,
                     self.config.min_counts,
                     self.config.max_pct_mito)

        # Filter cells
        sc.pp.filter_cells(self.adata, min_genes=self.config.min_genes_per_cell)
        sc.pp.filter_cells(self.adata, min_counts=self.config.min_counts)

        # Filter by mitochondrial percentage
        self.adata = self.adata[
            self.adata.obs["pct_counts_mt"] < self.config.max_pct_mito, :
        ].copy()

        # Filter genes
        sc.pp.filter_genes(self.adata, min_cells=self.config.min_cells_per_gene)

        n_after = self.adata.n_obs
        logger.info("Filtered: %d → %d cells (removed %d)", n_before, n_after, n_before - n_after)
        self._qc_applied = True

    # ------------------------------------------------------------------
    # Step 4: Normalize
    # ------------------------------------------------------------------

    def normalize(self) -> None:
        """Normalize counts: library size normalization + log1p transform."""
        if self.adata is None:
            raise RuntimeError("Call load_data() first.")

        # Store raw counts before normalization
        self.adata.layers["counts"] = self.adata.X.copy()

        # Library size normalization
        sc.pp.normalize_total(self.adata, target_sum=self.config.target_sum)

        # Log transform
        sc.pp.log1p(self.adata)

        logger.info("Normalization complete (target_sum=%.0f + log1p)", self.config.target_sum)

    # ------------------------------------------------------------------
    # Step 5: HVGs
    # ------------------------------------------------------------------

    def find_highly_variable_genes(self) -> None:
        """Identify highly variable genes for downstream clustering."""
        if self.adata is None:
            raise RuntimeError("Call normalize() first.")

        sc.pp.highly_variable_genes(
            self.adata,
            n_top_genes=self.config.n_top_genes,
            flavor=self.config.hvg_flavor,
            layer="counts",  # Use raw counts for Seurat v3
        )

        n_hvg = self.adata.var["highly_variable"].sum()
        logger.info("Found %d highly variable genes", n_hvg)

    # ------------------------------------------------------------------
    # Step 6: PCA
    # ------------------------------------------------------------------

    def run_pca(self) -> None:
        """Run PCA on highly variable genes."""
        if self.adata is None:
            raise RuntimeError("Call normalize() first.")

        # Scale to unit variance (use HVGs only for PCA)
        sc.pp.scale(self.adata, max_value=10)
        sc.tl.pca(self.adata, n_comps=self.config.n_pcs, svd_solver="arpack")

        logger.info("PCA complete with %d components", self.config.n_pcs)

    # ------------------------------------------------------------------
    # Step 7: Neighbors + Clustering
    # ------------------------------------------------------------------

    def compute_neighbors(self) -> None:
        """Compute neighborhood graph for clustering."""
        if self.adata is None:
            raise RuntimeError("Call run_pca() first.")

        sc.pp.neighbors(
            self.adata,
            n_neighbors=self.config.n_neighbors,
            n_pcs=self.config.n_pcs,
        )

        logger.info("Neighborhood graph computed (k=%d)", self.config.n_neighbors)

    def cluster(self) -> None:
        """Run Leiden clustering for cell type identification."""
        if self.adata is None:
            raise RuntimeError("Call compute_neighbors() first.")

        sc.tl.leiden(self.adata, resolution=self.config.leiden_resolution)

        n_clusters = self.adata.obs["leiden"].nunique()
        logger.info("Leiden clustering: %d clusters (resolution=%.2f)",
                     n_clusters, self.config.leiden_resolution)

    # ------------------------------------------------------------------
    # Cell Type Annotation
    # ------------------------------------------------------------------

    def annotate_cell_types(
        self,
        annotation_column: str = "cell_type",
        mapping: Optional[dict] = None,
    ) -> None:
        """
        Annotate cell types from existing labels or a cluster-to-type mapping.

        Parameters
        ----------
        annotation_column : str
            Name of the obs column containing cell type labels.
            If it already exists in adata.obs, it is used directly.
        mapping : dict, optional
            Dictionary mapping Leiden cluster IDs to cell type names.
            Example: {"0": "Enterocyte", "1": "Goblet cell", ...}
        """
        if self.adata is None:
            raise RuntimeError("Run pipeline first.")

        if annotation_column in self.adata.obs.columns:
            logger.info("Using existing cell type annotations from '%s'", annotation_column)
            # Standardize names to match our intestinal cell type list
            known_types = set(INTESTINAL_CELL_TYPES)
            found = self.adata.obs[annotation_column].unique()
            matched = [ct for ct in found if ct in known_types]
            logger.info("Matched %d/%d cell types to intestinal types",
                        len(matched), len(found))

        elif mapping is not None:
            logger.info("Annotating cell types from provided cluster mapping")
            self.adata.obs[annotation_column] = (
                self.adata.obs["leiden"].map(mapping).astype("category")
            )

        else:
            logger.warning(
                "No cell type annotations found. Column '%s' not in adata.obs "
                "and no mapping provided. Use marker genes or label transfer "
                "to annotate clusters.", annotation_column
            )

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save(self, output_path: str | Path) -> None:
        """Save processed AnnData to .h5ad file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.adata.write_h5ad(output_path)
        logger.info("Saved processed AnnData to %s", output_path)

    def get_summary(self) -> dict:
        """Return a summary of the current AnnData state."""
        if self.adata is None:
            return {"status": "No data loaded"}

        summary = {
            "n_cells": self.adata.n_obs,
            "n_genes": self.adata.n_vars,
            "qc_applied": self._qc_applied,
            "has_pca": "X_pca" in self.adata.obsm,
            "has_clustering": "leiden" in self.adata.obs,
            "layers": list(self.adata.layers.keys()),
        }

        if "cell_type" in self.adata.obs:
            summary["cell_types"] = self.adata.obs["cell_type"].value_counts().to_dict()

        return summary
