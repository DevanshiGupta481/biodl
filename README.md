# 🧬 biodl — Deep Learning for Biology & AI in Drug Discovery

> A ready-to-use teaching package that generates stunning scientific visualizations.  
> Covers **Module 9** (Intro to Deep Learning for Biology) and **Module 10** (AI in Drug Discovery).

---

## ⚡ Installation

### Option A — From GitHub (recommended for class)
```bash
pip install git+https://github.com/YOUR_USERNAME/biodl.git
```

### Option B — Google Colab (paste in first cell)
```python
!pip install git+https://github.com/YOUR_USERNAME/biodl.git
import matplotlib
%matplotlib inline
```

### Option C — Local install (clone the repo)
```bash
git clone https://github.com/YOUR_USERNAME/biodl.git
cd biodl
pip install -e .
```

### Optional: TensorFlow (for Keras demos)
```bash
pip install tensorflow        # local
# or in Colab:
!pip install tensorflow
```

---

## 📦 What's inside?

| Function | Description |
|---|---|
| `show_neural_network()` | Beautiful NN architecture diagram with biological labels |
| `compare_dl_vs_ml()` | LogReg vs Random Forest vs MLP — accuracy + ROC curves |
| `classify_promoters()` | Full genomics pipeline: confusion matrix, ROC, learning curve |
| `visualize_dna_features()` | DNA feature heatmap + t-SNE embedding |
| `build_keras_classifier()` | Train a real Keras neural network (needs TF) |
| `virtual_screening()` | AI drug-discovery screening funnel |
| `predict_drug_binding()` | ML binding prediction dashboard |
| `lipinski_analysis()` | Lipinski Rule of 5 violin plots |
| `show_molecular_properties()` | Radar chart comparing real drug compounds |
| `drug_target_heatmap()` | Compound-Target Interaction (CTI) matrix |

---

## 🎓 Class Demo Script (2-hour session)

### Setup (run once at the start)
```python
!pip install git+https://github.com/YOUR_USERNAME/biodl.git
import matplotlib.pyplot as plt
import biodl
print("biodl version:", biodl.__version__)
```

---

### 🧬 MODULE 9 — Introduction to Deep Learning for Biology

#### Demo 1 — What is a Neural Network?
```python
from biodl import show_neural_network

fig = show_neural_network(
    architecture=[10, 16, 12, 8, 2],
    input_labels=["A_freq","T_freq","G_freq","C_freq","GC_content",
                  "TATA_box","CpG_density","Melting_T","Conservation","DNase"],
    output_labels=["Non-Promoter","Promoter"],
    title="Genomic Promoter Classifier — Neural Network"
)
plt.show()
```

#### Demo 2 — Deep Learning vs Classical ML
```python
from biodl import compare_dl_vs_ml

fig = compare_dl_vs_ml()
plt.show()
# Students will see side-by-side: Logistic Regression, Random Forest, Neural Net
```

#### Demo 3 — Binary Classification on Real Genomic Data
```python
from biodl import classify_promoters

fig = classify_promoters()
plt.show()
# 4-panel: Confusion Matrix | ROC | Learning Curve | Feature Importance
```

#### Demo 4 — See the Data (DNA Feature Landscape)
```python
from biodl import visualize_dna_features

fig = visualize_dna_features()
plt.show()
# Left: feature heatmap | Right: t-SNE 2D embedding
```

#### Demo 5 (Optional) — Build a Real Keras Model
```python
from biodl import build_keras_classifier

fig, model = build_keras_classifier(epochs=40)
plt.show()
model.summary()
```

---

### 💊 MODULE 10 — AI in Drug Discovery

#### Demo 6 — The Drug Discovery Funnel
```python
from biodl import virtual_screening

fig = virtual_screening()
plt.show()
# From 2M compounds → 1 approved drug
```

#### Demo 7 — ML Binding Prediction
```python
from biodl import predict_drug_binding

fig = predict_drug_binding()
plt.show()
# 4-panel: Confusion Matrix | ROC | Feature Importance | Score Distribution
```

#### Demo 8 — Lipinski's Rule of 5
```python
from biodl import lipinski_analysis

fig = lipinski_analysis()
plt.show()
# Violin plots: how active vs inactive drugs differ on key properties
```

#### Demo 9 — Molecular Properties Radar Chart
```python
from biodl import show_molecular_properties

fig = show_molecular_properties()
plt.show()
# Spider chart: Aspirin, Ibuprofen, Metformin, Penicillin G
```

#### Demo 10 — Compound-Target Interaction Matrix
```python
from biodl import drug_target_heatmap

fig = drug_target_heatmap(n_compounds=20, n_targets=10)
plt.show()
# Heatmap: which drugs bind which protein targets
```

---

## 🔬 Working with the Datasets

```python
from biodl import get_genomic_dataset, get_drug_dataset, get_protein_dataset
import pandas as pd

# Genomic dataset (promoter classification)
df_genome = get_genomic_dataset(n_samples=1000)
print(df_genome.head())
print(df_genome["label_name"].value_counts())

# Drug dataset (CTI — compound-target interaction)
df_drug = get_drug_dataset(n_samples=600)
print(df_drug.describe())
print(df_drug["activity"].value_counts())

# Protein secondary structure
df_protein = get_protein_dataset(n_samples=600)
print(df_protein["structure"].value_counts())
```

---

## 🛠 Customization Examples

### Custom neural network diagram
```python
from biodl import show_neural_network

fig = show_neural_network(
    architecture=[5, 10, 8, 3],
    input_labels=["MW","LogP","HBD","HBA","TPSA"],
    output_labels=["Inactive","Partial","Active"],
    title="Drug Activity Predictor"
)
plt.show()
```

### Custom virtual screening funnel
```python
from biodl import virtual_screening

fig = virtual_screening(
    compound_counts=[500_000, 80_000, 12_000, 2_000, 200, 30, 5, 1],
    stage_names=[
        "🗄️  Your Library",
        "⚗️  ADMET filter",
        "🔬  Lipinski Ro5",
        "🤖  AI Screening",
        "🧪  Docking",
        "🧫  In-Vitro",
        "🐭  In-Vivo",
        "💊  Drug Candidate",
    ]
)
plt.show()
```

---

## 📚 Concepts Covered

| Concept | Where used |
|---|---|
| Neural Networks basics | `show_neural_network`, `classify_promoters` |
| Deep Learning vs ML | `compare_dl_vs_ml` |
| Applications in Genomics | `classify_promoters`, `visualize_dna_features` |
| Binary classification | All classifiers |
| TensorFlow/Keras | `build_keras_classifier` |
| Virtual screening | `virtual_screening` |
| Ligand-target prediction | `predict_drug_binding` |
| CTI datasets | `drug_target_heatmap`, `get_drug_dataset` |
| Molecular descriptors | `lipinski_analysis`, `show_molecular_properties` |
| Lipinski Rule of 5 | `lipinski_analysis` |

---

## 📁 Package Structure
```
biodl/
├── setup.py
├── requirements.txt
├── README.md
└── biodl/
    ├── __init__.py      ← clean public API
    ├── datasets.py      ← synthetic biological datasets
    ├── neural.py        ← Module 9 functions
    └── drug.py          ← Module 10 functions
```

---

## 🤝 License
MIT License — free to use for teaching and research.
