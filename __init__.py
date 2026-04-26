"""
biodl — Deep Learning for Biology & AI in Drug Discovery
=========================================================

A teaching package covering:
  • Module 9  — Introduction to Deep Learning for Biology
  • Module 10 — AI in Drug Discovery

Quick Start
-----------
    # ── Module 9 ─────────────────────────────────
    from biodl import show_neural_network
    show_neural_network()
    plt.show()

    from biodl import compare_dl_vs_ml
    compare_dl_vs_ml()
    plt.show()

    from biodl import classify_promoters
    classify_promoters()
    plt.show()

    from biodl import visualize_dna_features
    visualize_dna_features()
    plt.show()

    # ── Module 10 ────────────────────────────────
    from biodl import virtual_screening
    virtual_screening()
    plt.show()

    from biodl import predict_drug_binding
    predict_drug_binding()
    plt.show()

    from biodl import lipinski_analysis
    lipinski_analysis()
    plt.show()

    from biodl import show_molecular_properties
    show_molecular_properties()
    plt.show()

    from biodl import drug_target_heatmap
    drug_target_heatmap()
    plt.show()
"""

__version__ = "1.0.0"
__author__  = "biodl teaching package"

# ── Module 9 — Deep Learning for Biology ──────────────────────────────────────
from .neural import (
    show_neural_network,
    compare_dl_vs_ml,
    classify_promoters,
    visualize_dna_features,
    build_keras_classifier,
)

# ── Module 10 — AI in Drug Discovery ──────────────────────────────────────────
from .drug import (
    virtual_screening,
    predict_drug_binding,
    lipinski_analysis,
    show_molecular_properties,
    drug_target_heatmap,
)

# ── Datasets ──────────────────────────────────────────────────────────────────
from .datasets import (
    get_genomic_dataset,
    get_drug_dataset,
    get_protein_dataset,
)

__all__ = [
    # neural
    "show_neural_network",
    "compare_dl_vs_ml",
    "classify_promoters",
    "visualize_dna_features",
    "build_keras_classifier",
    # drug
    "virtual_screening",
    "predict_drug_binding",
    "lipinski_analysis",
    "show_molecular_properties",
    "drug_target_heatmap",
    # datasets
    "get_genomic_dataset",
    "get_drug_dataset",
    "get_protein_dataset",
]
