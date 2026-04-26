"""
biodl.neural
============
Module 9 — Introduction to Deep Learning for Biology

Functions
---------
show_neural_network()        — beautiful NN architecture diagram
compare_dl_vs_ml()           — side-by-side DL vs ML accuracy comparison
classify_promoters()         — full promoter/non-promoter pipeline with plots
visualize_dna_features()     — DNA feature heatmap & t-SNE
build_keras_classifier()     — Keras model builder (if TF available)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, accuracy_score,
)

from .datasets import get_genomic_dataset

# ── Style helper ─────────────────────────────────────────────────────────────
BG      = "#0D1117"
ACCENT1 = "#00D4AA"   # teal  – input / DNA
ACCENT2 = "#7B2FBE"   # violet – hidden layers
ACCENT3 = "#FF6B35"   # orange – output
WHITE   = "#E6EDF3"
GRID    = "#21262D"

def _set_style():
    plt.rcParams.update({
        "figure.facecolor":  BG,
        "axes.facecolor":    BG,
        "axes.edgecolor":    GRID,
        "axes.labelcolor":   WHITE,
        "xtick.color":       WHITE,
        "ytick.color":       WHITE,
        "text.color":        WHITE,
        "grid.color":        GRID,
        "grid.alpha":        0.6,
        "font.family":       "monospace",
    })


# ─────────────────────────────────────────────────────────────────────────────
# 1.  NEURAL NETWORK ARCHITECTURE DIAGRAM
# ─────────────────────────────────────────────────────────────────────────────

def show_neural_network(
    architecture=None,
    input_labels=None,
    output_labels=None,
    title="Deep Neural Network — Promoter Classifier",
    figsize=(14, 8),
):
    """
    Draw a stunning neural-network architecture diagram with biological labels.

    Parameters
    ----------
    architecture : list of int
        Neurons per layer, e.g. [10, 16, 12, 8, 2].
        Defaults to a genomics-themed network.
    input_labels : list of str
        Names of input features.
    output_labels : list of str
        Names of output classes.
    title : str
        Figure title.

    Example
    -------
    >>> from biodl.neural import show_neural_network
    >>> show_neural_network()
    >>> plt.show()
    """
    _set_style()

    if architecture is None:
        architecture = [10, 16, 12, 8, 2]
    if input_labels is None:
        input_labels = [
            "A_freq", "T_freq", "G_freq", "C_freq",
            "GC_content", "TATA_box", "CpG_density",
            "Melting_T", "Conservation", "DNase",
        ]
    if output_labels is None:
        output_labels = ["Non-Promoter", "Promoter"]

    n_layers = len(architecture)
    max_n    = max(architecture)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold",
                 color=WHITE, pad=20, loc="center")

    node_pos = []   # (x, y) per node per layer
    H_SPACE  = 2.5
    V_SPACE  = 1.0

    for li, n_nodes in enumerate(architecture):
        x = li * H_SPACE
        y_start = (max_n - n_nodes) / 2 * V_SPACE
        layer_pos = []
        for ni in range(n_nodes):
            y = y_start + ni * V_SPACE
            layer_pos.append((x, y))
        node_pos.append(layer_pos)

    # ── connections ──────────────────────────────────────────────────────────
    np.random.seed(0)
    for li in range(n_layers - 1):
        for (x1, y1) in node_pos[li]:
            for (x2, y2) in node_pos[li + 1]:
                w = np.random.randn()
                color = ACCENT1 if w > 0 else "#FF4D6D"
                ax.plot(
                    [x1, x2], [y1, y2],
                    color=color,
                    alpha=0.08 + 0.04 * abs(w),
                    linewidth=0.6,
                    zorder=1,
                )

    # ── nodes ────────────────────────────────────────────────────────────────
    RADIUS = 0.30
    for li, layer_pos in enumerate(node_pos):
        if li == 0:
            clr, ec = ACCENT1, "#FFFFFF"
            lbl = "Input Layer"
        elif li == n_layers - 1:
            clr, ec = ACCENT3, "#FFFFFF"
            lbl = "Output Layer"
        else:
            t   = (li - 1) / max(n_layers - 2, 1)
            r   = int(0x7B + t * (0xFF - 0x7B))
            g   = int(0x2F - t * 0x2F)
            b   = int(0xBE + t * (0x35 - 0xBE))
            clr = f"#{r:02X}{g:02X}{b:02X}"
            ec  = "#FFFFFF"
            lbl = f"Hidden Layer {li}" if li == 1 else f"Hidden {li}"

        for ni, (x, y) in enumerate(layer_pos):
            circle = plt.Circle(
                (x, y), RADIUS,
                color=clr, zorder=3,
                linewidth=1.5, edgecolor=ec, alpha=0.95,
            )
            ax.add_patch(circle)

            # activation symbol inside node
            ax.text(x, y, "σ", ha="center", va="center",
                    fontsize=7, color=WHITE, zorder=4, alpha=0.9)

        # layer label below
        mid_y = node_pos[li][len(node_pos[li]) // 2][1]
        ax.text(
            li * H_SPACE,
            -1.2,
            lbl + f"\n({architecture[li]})",
            ha="center", va="top",
            fontsize=8, color=WHITE, alpha=0.8,
        )

    # ── input / output labels ─────────────────────────────────────────────
    for ni, (x, y) in enumerate(node_pos[0]):
        if ni < len(input_labels):
            ax.text(x - RADIUS - 0.1, y,
                    input_labels[ni], ha="right", va="center",
                    fontsize=7.5, color=ACCENT1)

    for ni, (x, y) in enumerate(node_pos[-1]):
        if ni < len(output_labels):
            ax.text(x + RADIUS + 0.1, y,
                    output_labels[ni], ha="left", va="center",
                    fontsize=9, color=ACCENT3, fontweight="bold")

    # ── legend ───────────────────────────────────────────────────────────────
    legend_elems = [
        mpatches.Patch(facecolor=ACCENT1, label="Input  (genomic features)"),
        mpatches.Patch(facecolor=ACCENT2, label="Hidden (learned patterns)"),
        mpatches.Patch(facecolor=ACCENT3, label="Output (class prediction)"),
    ]
    ax.legend(handles=legend_elems, loc="upper right",
              facecolor=GRID, edgecolor="none", labelcolor=WHITE,
              fontsize=8, framealpha=0.8)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DEEP LEARNING vs MACHINE LEARNING COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def compare_dl_vs_ml(df=None, figsize=(14, 6)):
    """
    Train three models (LogReg, Random Forest, Neural Net) on genomic data
    and compare their performance with beautiful bar + ROC plots.

    Example
    -------
    >>> from biodl.neural import compare_dl_vs_ml
    >>> compare_dl_vs_ml()
    >>> plt.show()
    """
    _set_style()

    if df is None:
        df = get_genomic_dataset()

    FEAT_COLS = [c for c in df.columns if c not in ("label", "label_name")]
    X = df[FEAT_COLS].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    models = {
        "Logistic\nRegression": LogisticRegression(max_iter=500, random_state=42),
        "Random\nForest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "Neural\nNetwork\n(MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            max_iter=500, random_state=42, early_stopping=True
        ),
    }

    results = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        y_pred  = mdl.predict(X_test)
        y_prob  = mdl.predict_proba(X_test)[:, 1]
        acc     = accuracy_score(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        results[name] = dict(acc=acc, auc=roc_auc, fpr=fpr, tpr=tpr)

    # ── figure ────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(
        "Deep Learning vs Classical ML — Genomic Promoter Classification",
        fontsize=14, fontweight="bold", color=WHITE, y=1.02,
    )

    # Accuracy bars
    COLORS = [ACCENT1, "#4ECDC4", ACCENT3]
    names  = list(results.keys())
    accs   = [results[n]["acc"] * 100 for n in names]
    aucs   = [results[n]["auc"] * 100 for n in names]

    x = np.arange(len(names))
    bars1 = ax1.bar(x - 0.2, accs, 0.35, label="Accuracy (%)",
                    color=[c + "CC" for c in COLORS], edgecolor=WHITE, linewidth=0.8)
    bars2 = ax1.bar(x + 0.2, aucs, 0.35, label="AUC-ROC (%)",
                    color=COLORS, edgecolor=WHITE, linewidth=0.8, alpha=0.85)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                 f"{h:.1f}%", ha="center", va="bottom", fontsize=9, color=WHITE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9)
    ax1.set_ylim(60, 105)
    ax1.set_ylabel("Score (%)", fontsize=11)
    ax1.set_title("Model Performance Comparison", fontsize=12, color=WHITE)
    ax1.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE)
    ax1.grid(axis="y", alpha=0.3)

    # ROC curves
    for (name, res), clr in zip(results.items(), COLORS):
        label = name.replace("\n", " ")
        ax2.plot(res["fpr"], res["tpr"], color=clr, linewidth=2.5,
                 label=f"{label}  (AUC = {res['auc']:.3f})")

    ax2.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.2, label="Random")
    ax2.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax2.set_xlabel("False Positive Rate", fontsize=11)
    ax2.set_ylabel("True Positive Rate", fontsize=11)
    ax2.set_title("ROC Curves", fontsize=12, color=WHITE)
    ax2.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE, fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.05)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3.  FULL GENOMICS CLASSIFICATION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def classify_promoters(df=None, figsize=(16, 12)):
    """
    Full pipeline: train an MLP on genomic data, then plot a 4-panel
    diagnostic dashboard (confusion matrix, ROC, learning curve, feature
    importance).

    Example
    -------
    >>> from biodl.neural import classify_promoters
    >>> classify_promoters()
    >>> plt.show()
    """
    _set_style()

    if df is None:
        df = get_genomic_dataset()

    FEAT_COLS = [c for c in df.columns if c not in ("label", "label_name")]
    X = df[FEAT_COLS].values
    y = df["label"].values
    class_names = ["Non-Promoter", "Promoter"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        max_iter=600,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, y_pred)
    cm     = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    # ── 4-panel figure ────────────────────────────────────────────────────────
    fig = plt.figure(figsize=figsize)
    fig.suptitle(
        f"🧬  Neural Network — Genomic Promoter Classifier  |  Accuracy: {acc:.1%}",
        fontsize=15, fontweight="bold", color=WHITE, y=1.01,
    )
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.35)

    # ─ Panel 1: Confusion matrix ────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    cmap = LinearSegmentedColormap.from_list("bio", [BG, ACCENT1, ACCENT3])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap,
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor=GRID,
        ax=ax1, cbar_kws={"shrink": 0.7},
        annot_kws={"size": 16, "weight": "bold"},
    )
    ax1.set_xlabel("Predicted", fontsize=11)
    ax1.set_ylabel("Actual", fontsize=11)
    ax1.set_title("Confusion Matrix", fontsize=12, color=WHITE)

    # ─ Panel 2: ROC curve ──────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(fpr, tpr, color=ACCENT1, linewidth=3,
             label=f"MLP  (AUC = {roc_auc:.3f})")
    ax2.fill_between(fpr, tpr, alpha=0.15, color=ACCENT1)
    ax2.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.5,
             label="Random classifier")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curve", fontsize=12, color=WHITE)
    ax2.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE)
    ax2.grid(alpha=0.3)

    # ─ Panel 3: Learning curve ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    train_sizes, train_sc, val_sc = learning_curve(
        MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=400,
                      random_state=42),
        X_train, y_train,
        train_sizes=np.linspace(0.1, 1.0, 8),
        cv=4, scoring="accuracy", n_jobs=-1,
    )
    train_mean = train_sc.mean(axis=1)
    train_std  = train_sc.std(axis=1)
    val_mean   = val_sc.mean(axis=1)
    val_std    = val_sc.std(axis=1)

    ax3.plot(train_sizes, train_mean, "o-", color=ACCENT3, linewidth=2,
             label="Training accuracy")
    ax3.fill_between(train_sizes,
                     train_mean - train_std, train_mean + train_std,
                     color=ACCENT3, alpha=0.15)
    ax3.plot(train_sizes, val_mean, "o-", color=ACCENT1, linewidth=2,
             label="Validation accuracy")
    ax3.fill_between(train_sizes,
                     val_mean - val_std, val_mean + val_std,
                     color=ACCENT1, alpha=0.15)
    ax3.set_xlabel("Training Samples")
    ax3.set_ylabel("Accuracy")
    ax3.set_title("Learning Curve", fontsize=12, color=WHITE)
    ax3.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE)
    ax3.grid(alpha=0.3)
    ax3.set_ylim(0.50, 1.05)

    # ─ Panel 4: Feature importance (via RF proxy) ──────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    importances = rf.feature_importances_
    indices     = np.argsort(importances)[::-1]
    feat_names  = [FEAT_COLS[i] for i in indices]
    colors_bar  = [ACCENT1 if imp > np.median(importances) else ACCENT2
                   for imp in importances[indices]]

    ax4.barh(range(len(feat_names)), importances[indices],
             color=colors_bar, edgecolor=WHITE, linewidth=0.5)
    ax4.set_yticks(range(len(feat_names)))
    ax4.set_yticklabels(feat_names, fontsize=9)
    ax4.set_xlabel("Feature Importance")
    ax4.set_title("Feature Importance\n(Random Forest proxy)", fontsize=12,
                  color=WHITE)
    ax4.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    print(f"\n📊  Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=class_names))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DNA FEATURE HEATMAP  +  t-SNE
# ─────────────────────────────────────────────────────────────────────────────

def visualize_dna_features(df=None, figsize=(16, 7)):
    """
    Show a 2-panel plot:
      • Left  — DNA feature heatmap (z-scored, sorted by label)
      • Right — 2-D t-SNE embedding coloured by class

    Example
    -------
    >>> from biodl.neural import visualize_dna_features
    >>> visualize_dna_features()
    >>> plt.show()
    """
    _set_style()
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    if df is None:
        df = get_genomic_dataset(n_samples=600)

    FEAT_COLS = [c for c in df.columns if c not in ("label", "label_name")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle("🧬  DNA Genomic Feature Landscape",
                 fontsize=15, fontweight="bold", color=WHITE)

    # ─ Heatmap ───────────────────────────────────────────────────────────────
    df_sorted = df.sort_values("label").reset_index(drop=True)
    X_raw     = df_sorted[FEAT_COLS].values
    scaler    = StandardScaler()
    X_z       = scaler.fit_transform(X_raw)

    cmap_heat = LinearSegmentedColormap.from_list(
        "genome", ["#0D1117", "#1E3A5F", ACCENT1, "#FFFFFF"]
    )
    im = ax1.imshow(X_z.T, aspect="auto", cmap=cmap_heat, vmin=-3, vmax=3)
    ax1.set_yticks(range(len(FEAT_COLS)))
    ax1.set_yticklabels(FEAT_COLS, fontsize=9)
    ax1.set_xlabel("Samples (sorted by class)", fontsize=10)
    ax1.set_title("Genomic Feature Heatmap\n(Z-scored)", fontsize=12, color=WHITE)
    plt.colorbar(im, ax=ax1, fraction=0.03, label="Z-score")

    # class boundary line
    boundary = (df_sorted["label"] == 0).sum()
    ax1.axvline(boundary, color=ACCENT3, linewidth=2, linestyle="--")
    ax1.text(boundary + 5, -1.0, "← Non-Promoter  |  Promoter →",
             color=ACCENT3, fontsize=8)

    # ─ t-SNE ────────────────────────────────────────────────────────────────
    X_all = scaler.transform(df[FEAT_COLS].values)
    tsne  = TSNE(n_components=2, perplexity=35, random_state=42, max_iter=800)
    X_2d  = tsne.fit_transform(X_all)

    for label_val, label_name, clr, mk in [
        (0, "Non-Promoter", "#FF4D6D", "o"),
        (1, "Promoter",     ACCENT1,   "^"),
    ]:
        mask = df["label"].values == label_val
        ax2.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            c=clr, s=30, alpha=0.7, label=label_name,
            marker=mk, edgecolors="none",
        )

    ax2.set_xlabel("t-SNE dim 1", fontsize=10)
    ax2.set_ylabel("t-SNE dim 2", fontsize=10)
    ax2.set_title("t-SNE Embedding\n(2-D feature space)", fontsize=12, color=WHITE)
    ax2.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE)
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5.  KERAS MODEL BUILDER  (optional — needs TensorFlow)
# ─────────────────────────────────────────────────────────────────────────────

def build_keras_classifier(df=None, epochs=40, figsize=(14, 5)):
    """
    Build, train, and evaluate a Keras neural network on the genomic dataset.
    Plots training/validation loss and accuracy.

    Requires TensorFlow ≥ 2.8:
        pip install tensorflow

    Example
    -------
    >>> from biodl.neural import build_keras_classifier
    >>> build_keras_classifier()
    >>> plt.show()
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError:
        print("⚠️  TensorFlow not found.\n"
              "   Install it with:  pip install tensorflow\n"
              "   In Colab:         !pip install tensorflow")
        return None

    _set_style()
    if df is None:
        df = get_genomic_dataset()

    FEAT_COLS = [c for c in df.columns if c not in ("label", "label_name")]
    X = df[FEAT_COLS].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Build model
    model = keras.Sequential([
        keras.layers.Input(shape=(X_train.shape[1],)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ], name="GenomicClassifier")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.15,
        verbose=0,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✅  Test Accuracy: {test_acc:.1%}   |   Test Loss: {test_loss:.4f}")

    # ── Plot training history ─────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(f"Keras Neural Network Training  (Test Acc: {test_acc:.1%})",
                 fontsize=14, fontweight="bold", color=WHITE)

    ep = range(1, len(history.history["loss"]) + 1)
    ax1.plot(ep, history.history["loss"],       color=ACCENT3,  linewidth=2, label="Train Loss")
    ax1.plot(ep, history.history["val_loss"],   color=ACCENT1,  linewidth=2, label="Val Loss", linestyle="--")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve"); ax1.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE)
    ax1.grid(alpha=0.3)

    ax2.plot(ep, history.history["accuracy"],     color=ACCENT3, linewidth=2, label="Train Acc")
    ax2.plot(ep, history.history["val_accuracy"], color=ACCENT1, linewidth=2, label="Val Acc", linestyle="--")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve"); ax2.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    return fig, model
