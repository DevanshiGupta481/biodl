"""
biodl.datasets
==============
Synthetic but biologically realistic datasets for teaching.
"""

import numpy as np
import pandas as pd


def get_genomic_dataset(n_samples=1000, random_state=42):
    """
    Generate a synthetic DNA promoter classification dataset.

    Returns a DataFrame with nucleotide features and labels:
      0 = Non-Promoter  |  1 = Promoter

    Example
    -------
    >>> from biodl.datasets import get_genomic_dataset
    >>> df = get_genomic_dataset()
    >>> print(df.head())
    """
    np.random.seed(random_state)
    X, y = [], []

    # ── Non-promoter sequences ──────────────────────────────────────────────
    for _ in range(n_samples // 2):
        gc = np.random.uniform(0.40, 0.55)
        at = 1 - gc
        feats = [
            at / 2 + np.random.normal(0, 0.015),   # A frequency
            at / 2 + np.random.normal(0, 0.015),   # T frequency
            gc / 2 + np.random.normal(0, 0.015),   # G frequency
            gc / 2 + np.random.normal(0, 0.015),   # C frequency
            gc  + np.random.normal(0, 0.015),       # GC content
            np.random.uniform(0.00, 0.15),          # TATA-box score  (low)
            np.random.uniform(0.00, 0.12),          # CpG island density (low)
            np.random.uniform(30, 55),              # Melting temperature (°C)
            np.random.uniform(0.00, 0.20),          # Conservation score
            np.random.uniform(0.00, 0.10),          # DNase sensitivity
        ]
        X.append(feats)
        y.append(0)

    # ── Promoter sequences ──────────────────────────────────────────────────
    for _ in range(n_samples // 2):
        gc = np.random.uniform(0.55, 0.78)
        at = 1 - gc
        feats = [
            at / 2 + np.random.normal(0, 0.015),
            at / 2 + np.random.normal(0, 0.015),
            gc / 2 + np.random.normal(0, 0.015),
            gc / 2 + np.random.normal(0, 0.015),
            gc  + np.random.normal(0, 0.015),
            np.random.uniform(0.40, 0.95),          # TATA-box score  (high)
            np.random.uniform(0.30, 0.90),          # CpG density (high)
            np.random.uniform(58, 88),              # Melting temperature (high)
            np.random.uniform(0.50, 1.00),          # Conservation score (high)
            np.random.uniform(0.55, 1.00),          # DNase sensitivity (high)
        ]
        X.append(feats)
        y.append(1)

    cols = [
        "A_freq", "T_freq", "G_freq", "C_freq",
        "GC_content", "TATA_box", "CpG_density",
        "Melting_Temp", "Conservation", "DNase_Sensitivity",
    ]
    df = pd.DataFrame(X, columns=cols)
    df["label"] = y
    df["label_name"] = df["label"].map({0: "Non-Promoter", 1: "Promoter"})

    # Clip frequency columns to [0,1]
    for c in ["A_freq", "T_freq", "G_freq", "C_freq", "GC_content",
              "TATA_box", "CpG_density", "Conservation", "DNase_Sensitivity"]:
        df[c] = df[c].clip(0, 1)

    return df.sample(frac=1, random_state=random_state).reset_index(drop=True)


def get_drug_dataset(n_samples=600, random_state=42):
    """
    Generate a synthetic Compound-Target Interaction (CTI) dataset.

    Columns model Lipinski-style molecular descriptors.
    Label: 0 = Inactive  |  1 = Active (binder)

    Example
    -------
    >>> from biodl.datasets import get_drug_dataset
    >>> df = get_drug_dataset()
    >>> print(df["activity"].value_counts())
    """
    np.random.seed(random_state)
    X, y = [], []

    # ── Inactive compounds ──────────────────────────────────────────────────
    for _ in range(n_samples // 2):
        feats = [
            np.random.uniform(100, 700),            # Molecular Weight (Da)
            np.random.uniform(-3, 8),               # LogP
            np.random.randint(0, 8),                # H-Bond Donors
            np.random.randint(0, 14),               # H-Bond Acceptors
            np.random.uniform(10, 220),             # TPSA (Å²)
            np.random.randint(0, 15),               # Rotatable Bonds
            np.random.randint(0, 5),                # Aromatic Rings
            np.random.uniform(0.0, 0.40),           # Binding score (pIC50-like, low)
            np.random.uniform(60, 90),              # % Human Serum Albumin binding
            np.random.uniform(0.0, 0.25),           # Selectivity index
        ]
        X.append(feats)
        y.append(0)

    # ── Active compounds (drug-like, Lipinski-compliant) ────────────────────
    for _ in range(n_samples // 2):
        feats = [
            np.random.uniform(180, 500),            # MW < 500 (Lipinski)
            np.random.uniform(0.0, 5.0),            # LogP < 5
            np.random.randint(0, 5),                # HBD < 5
            np.random.randint(2, 10),               # HBA < 10
            np.random.uniform(15, 140),             # TPSA < 140 (oral bioavailability)
            np.random.randint(0, 9),                # RotBonds < 10
            np.random.randint(1, 4),                # ≥1 aromatic ring
            np.random.uniform(0.55, 1.00),          # Binding score (high)
            np.random.uniform(30, 70),              # HSA binding (moderate)
            np.random.uniform(0.45, 1.00),          # Selectivity (high)
        ]
        X.append(feats)
        y.append(1)

    cols = [
        "MW", "LogP", "HBD", "HBA", "TPSA",
        "RotBonds", "AromaticRings", "BindingScore",
        "HSA_Binding", "Selectivity",
    ]
    df = pd.DataFrame(X, columns=cols)
    df["active"] = y
    df["activity"] = df["active"].map({0: "Inactive", 1: "Active"})

    return df.sample(frac=1, random_state=random_state).reset_index(drop=True)


def get_protein_dataset(n_samples=600, random_state=42):
    """
    Generate synthetic protein window features for secondary-structure prediction.

    Labels: 'Helix' | 'Sheet' | 'Coil'

    Example
    -------
    >>> from biodl.datasets import get_protein_dataset
    >>> df = get_protein_dataset()
    """
    np.random.seed(random_state)
    structures = ["Helix", "Sheet", "Coil"]
    X, y = [], []

    for _ in range(n_samples):
        s = np.random.choice(structures)
        if s == "Helix":
            feats = [
                np.random.uniform(0.60, 1.00),  # Hydrophobicity (high)
                np.random.uniform(-0.20, 0.20), # Net charge (near 0)
                np.random.uniform(5.5, 8.5),    # pI
                np.random.uniform(0.10, 0.40),  # Flexibility (low)
                np.random.uniform(0.70, 1.00),  # Helix propensity (high)
                np.random.uniform(0.10, 0.40),  # Sheet propensity (low)
                np.random.uniform(0.30, 0.60),  # Solvent accessibility
            ]
        elif s == "Sheet":
            feats = [
                np.random.uniform(0.35, 0.75),
                np.random.uniform(-0.40, 0.40),
                np.random.uniform(4.5, 9.5),
                np.random.uniform(0.20, 0.60),
                np.random.uniform(0.10, 0.40),  # Helix propensity (low)
                np.random.uniform(0.65, 1.00),  # Sheet propensity (high)
                np.random.uniform(0.15, 0.55),
            ]
        else:  # Coil
            feats = [
                np.random.uniform(0.10, 0.60),
                np.random.uniform(-0.60, 0.60),
                np.random.uniform(4.0, 10.0),
                np.random.uniform(0.50, 1.00),  # High flexibility
                np.random.uniform(0.10, 0.50),
                np.random.uniform(0.10, 0.50),
                np.random.uniform(0.45, 0.95),  # High solvent accessibility
            ]
        # add small noise
        feats = [f + np.random.normal(0, 0.03) for f in feats]
        X.append(feats)
        y.append(s)

    cols = [
        "Hydrophobicity", "Net_Charge", "pI",
        "Flexibility", "Helix_Propensity", "Sheet_Propensity",
        "Solvent_Accessibility",
    ]
    df = pd.DataFrame(X, columns=cols).clip(0, 1.05)
    df["pI"] = pd.DataFrame(X)[3].clip(3, 12)   # restore pI
    df["structure"] = y
    return df.sample(frac=1, random_state=random_state).reset_index(drop=True)
