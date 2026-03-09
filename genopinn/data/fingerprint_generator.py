"""
Molecular Fingerprint Generator for GenoPINN.

Generates combined molecular fingerprint vectors m ∈ ℝ^{d_m} from SMILES
for the chemical branch of the D_eff neural network.

Combined vector composition (d_m ≈ 2220):
    - Morgan/ECFP4 fingerprints: 2048 bits (radius=2)
    - MACCS keys: 166 bits
    - Physicochemical descriptors: 6 features (MW, LogP, TPSA, RotBonds, HBD, HBA)

The resulting vector captures both:
    1. Structural motifs (via hashed circular substructures)
    2. Pharmacophoric patterns (via MACCS)
    3. Global molecular properties (via physicochemical descriptors)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, List, Union

import numpy as np
import pandas as pd

from genopinn.config import FINGERPRINT_CONFIG

logger = logging.getLogger(__name__)

# Try to import RDKit
try:
    from rdkit import Chem
    from rdkit.Chem import (
        AllChem,
        MACCSkeys,
        Descriptors,
        Lipinski,
    )
    from rdkit.DataStructs import ConvertToNumpyArray
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    logger.error(
        "RDKit is REQUIRED for fingerprint generation. "
        "Install with: conda install -c conda-forge rdkit"
    )


class FingerprintGenerator:
    """
    Generates combined molecular fingerprints for the chemical branch
    of the D_eff network.

    Parameters
    ----------
    smiles_list : list of str or pd.Series
        SMILES strings to generate fingerprints for.
    config : FingerprintConfig, optional
        Configuration for fingerprint parameters.

    Example
    -------
    >>> smiles = ["CC(=O)OC1=CC=CC=C1C(O)=O", "C1=CC=CC=C1"]  # Aspirin, Benzene
    >>> gen = FingerprintGenerator(smiles)
    >>> fp_df = gen.generate_combined()
    >>> print(f"Fingerprint shape: {fp_df.shape}")  # (2, 2220)
    """

    def __init__(
        self,
        smiles_list: Union[List[str], pd.Series],
        config: Optional[object] = None,
    ):
        if not RDKIT_AVAILABLE:
            raise ImportError(
                "RDKit is required for fingerprint generation. "
                "Install with: conda install -c conda-forge rdkit"
            )

        self.config = config or FINGERPRINT_CONFIG
        self.smiles_list = list(smiles_list)
        self.mols: List[Optional[object]] = []
        self._parse_molecules()

    # ------------------------------------------------------------------
    # Molecule Parsing
    # ------------------------------------------------------------------

    def _parse_molecules(self) -> None:
        """Parse SMILES strings into RDKit Mol objects."""
        valid_count = 0
        for smi in self.smiles_list:
            if pd.isna(smi) or not isinstance(smi, str):
                self.mols.append(None)
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                valid_count += 1
            self.mols.append(mol)

        logger.info(
            "Parsed %d/%d valid molecules",
            valid_count, len(self.smiles_list),
        )

    # ------------------------------------------------------------------
    # Individual Fingerprint Types
    # ------------------------------------------------------------------

    def generate_morgan(self) -> np.ndarray:
        """
        Generate Morgan/ECFP4 circular fingerprints.

        Returns
        -------
        np.ndarray
            Binary fingerprint matrix of shape (n_molecules, n_bits).
            n_bits = config.morgan_n_bits (default: 2048)
        """
        n_bits = self.config.morgan_n_bits
        radius = self.config.morgan_radius
        fps = np.zeros((len(self.mols), n_bits), dtype=np.float32)

        for i, mol in enumerate(self.mols):
            if mol is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol, radius=radius, nBits=n_bits
            )
            arr = np.zeros(n_bits, dtype=np.float32)
            ConvertToNumpyArray(fp, arr)
            fps[i] = arr

        logger.info("Generated Morgan/ECFP4 fingerprints: shape=%s", fps.shape)
        return fps

    def generate_maccs(self) -> np.ndarray:
        """
        Generate MACCS structural keys.

        Returns
        -------
        np.ndarray
            Binary fingerprint matrix of shape (n_molecules, 167).
            MACCS keys are 167 bits but the first bit is always 0,
            so we use bits 1-166 (166 informative bits).
        """
        fps = np.zeros((len(self.mols), self.config.maccs_n_bits), dtype=np.float32)

        for i, mol in enumerate(self.mols):
            if mol is None:
                continue
            fp = MACCSkeys.GenMACCSKeys(mol)
            arr = np.zeros(167, dtype=np.float32)
            ConvertToNumpyArray(fp, arr)
            # Use bits 1-166 (bit 0 is always 0 in MACCS)
            fps[i] = arr[1:]

        logger.info("Generated MACCS keys: shape=%s", fps.shape)
        return fps

    def generate_physicochemical(self) -> np.ndarray:
        """
        Compute physicochemical molecular descriptors.

        Returns
        -------
        np.ndarray
            Descriptor matrix of shape (n_molecules, n_descriptors).
        """
        descriptor_funcs = {
            "MolWt": Descriptors.MolWt,
            "MolLogP": Descriptors.MolLogP,
            "TPSA": Descriptors.TPSA,
            "NumRotatableBonds": Lipinski.NumRotatableBonds,
            "NumHDonors": Lipinski.NumHDonors,
            "NumHAcceptors": Lipinski.NumHAcceptors,
        }

        # Only compute descriptors specified in config
        active_descs = {
            name: func
            for name, func in descriptor_funcs.items()
            if name in self.config.physicochemical_descriptors
        }

        n_desc = len(active_descs)
        descs = np.full((len(self.mols), n_desc), np.nan, dtype=np.float32)

        for i, mol in enumerate(self.mols):
            if mol is None:
                continue
            for j, (name, func) in enumerate(active_descs.items()):
                try:
                    descs[i, j] = func(mol)
                except Exception:
                    descs[i, j] = np.nan

        # Standardize descriptors (z-score)
        mean = np.nanmean(descs, axis=0, keepdims=True)
        std = np.nanstd(descs, axis=0, keepdims=True)
        std[std == 0] = 1.0
        descs_scaled = (descs - mean) / std

        # Replace NaN with 0 after scaling
        descs_scaled = np.nan_to_num(descs_scaled, nan=0.0)

        logger.info(
            "Generated physicochemical descriptors: shape=%s, features=%s",
            descs_scaled.shape,
            list(active_descs.keys()),
        )
        return descs_scaled

    # ------------------------------------------------------------------
    # Combined Fingerprint
    # ------------------------------------------------------------------

    def generate_combined(self) -> pd.DataFrame:
        """
        Generate the combined molecular fingerprint vector m ∈ ℝ^{d_m}.

        Concatenates Morgan + MACCS + Physicochemical descriptors.

        Returns
        -------
        pd.DataFrame
            Combined fingerprint matrix with column names.
            Shape: (n_molecules, d_m) where d_m ≈ 2220
        """
        parts = []
        col_names = []

        # 1. Morgan / ECFP4
        morgan = self.generate_morgan()
        parts.append(morgan)
        col_names.extend([f"morgan_{i}" for i in range(morgan.shape[1])])

        # 2. MACCS keys
        if self.config.use_maccs:
            maccs = self.generate_maccs()
            parts.append(maccs)
            col_names.extend([f"maccs_{i}" for i in range(maccs.shape[1])])

        # 3. Physicochemical descriptors
        physchem = self.generate_physicochemical()
        parts.append(physchem)
        col_names.extend(
            [f"physchem_{name}" for name in self.config.physicochemical_descriptors]
        )

        # Concatenate all parts
        combined = np.concatenate(parts, axis=1)

        logger.info(
            "Combined fingerprint vector: d_m = %d "
            "(Morgan=%d + MACCS=%d + PhysChem=%d)",
            combined.shape[1],
            morgan.shape[1],
            maccs.shape[1] if self.config.use_maccs else 0,
            physchem.shape[1],
        )

        return pd.DataFrame(
            combined,
            columns=col_names,
            index=range(len(self.smiles_list)),
        )

    # ------------------------------------------------------------------
    # Utility Methods
    # ------------------------------------------------------------------

    def get_single_fingerprint(self, smiles: str) -> np.ndarray:
        """
        Generate combined fingerprint for a single molecule.

        Parameters
        ----------
        smiles : str
            SMILES string.

        Returns
        -------
        np.ndarray
            Combined fingerprint vector of shape (d_m,).
        """
        gen = FingerprintGenerator([smiles], config=self.config)
        df = gen.generate_combined()
        return df.values[0]

    def save(
        self,
        output_path: str | Path,
        format: str = "parquet",
    ) -> None:
        """Save combined fingerprints to disk."""
        fp_df = self.generate_combined()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "parquet":
            fp_df.to_parquet(output_path, index=False)
        elif format == "csv":
            fp_df.to_csv(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info("Saved fingerprints to %s", output_path)

    @staticmethod
    def compute_similarity_matrix(fps: np.ndarray) -> np.ndarray:
        """
        Compute Tanimoto similarity matrix from binary fingerprints.

        Parameters
        ----------
        fps : np.ndarray
            Binary fingerprint matrix of shape (n, d).

        Returns
        -------
        np.ndarray
            Similarity matrix of shape (n, n).
        """
        # Tanimoto for binary vectors: |A∩B| / |A∪B|
        intersection = fps @ fps.T
        row_sums = fps.sum(axis=1, keepdims=True)
        union = row_sums + row_sums.T - intersection
        union[union == 0] = 1  # Avoid division by zero
        return intersection / union
