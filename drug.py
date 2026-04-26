"""
biodl.drug
==========
Module 10 — AI in Drug Discovery

Functions
---------
virtual_screening()          — drug screening funnel visualization
predict_drug_binding()       — ML-based binding prediction pipeline
show_molecular_properties()  — Lipinski radar chart + property distributions
drug_target_heatmap()        — Compound-Target Interaction (CTI) heatmap
lipinski_analysis()          — Lipinski Rule of 5 compliance dashboard
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, accuracy_score,
)

from .datasets import get_drug_dataset

# ── Style ─────────────────────────────────────────────────────────────────────
BG      = "#0D1117"
ACCENT1 = "#00D4AA"   # teal
ACCENT2 = "#7B2FBE"   # violet
ACCENT3 = "#FF6B35"   # orange
ACCENT4 = "#FFD700"   # gold
WHITE   = "#E6EDF3"
GRID    = "#21262D"
RED     = "#FF4D6D"

def _set_style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor":   BG,
        "axes.edgecolor":   GRID,
        "axes.labelcolor":  WHITE,
        "xtick.color":      WHITE,
        "ytick.color":      WHITE,
        "text.color":       WHITE,
        "grid.color":       GRID,
        "grid.alpha":       0.5,
        "font.family":      "monospace",
    })


# ─────────────────────────────────────────────────────────────────────────────
# 1.  VIRTUAL SCREENING FUNNEL
# ─────────────────────────────────────────────────────────────────────────────

def virtual_screening(
    compound_counts=None,
    stage_names=None,
    figsize=(10, 9),
):
    """
    Draw a beautiful drug-discovery screening funnel showing how a large
    compound library is progressively filtered down to clinical candidates.

    Parameters
    ----------
    compound_counts : list of int
        Compounds surviving each stage (descending).
    stage_names : list of str
        Label for each stage.

    Example
    -------
    >>> from biodl.drug import virtual_screening
    >>> virtual_screening()
    >>> plt.show()
    """
    _set_style()

    if compound_counts is None:
        compound_counts = [2_000_000, 250_000, 45_000, 8_000, 1_200, 150, 22, 4, 1]
    if stage_names is None:
        stage_names = [
            "🗄️  Compound Library",
            "⚗️  ADMET Pre-filter",
            "🔬  Lipinski Rule of 5",
            "🤖  AI Virtual Screening",
            "🧪  In-Silico Docking",
            "🧫  In-Vitro Assay",
            "🐭  In-Vivo (Animal)",
            "🏥  Clinical Trials",
            "💊  Approved Drug",
        ]

    n = len(compound_counts)
    max_c = compound_counts[0]

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_title("🔭  AI-Driven Virtual Screening Funnel",
                 fontsize=15, fontweight="bold", color=WHITE, pad=20)

    COLORS = [
        ACCENT1, "#00B8A9", "#4ECDC4", ACCENT4,
        "#F9844A", ACCENT3, RED, ACCENT2, "#9B5DE5",
    ]

    height = 0.80
    y_pos  = np.linspace(0.92, 0.05, n)

    for i, (cnt, name, y) in enumerate(zip(compound_counts, stage_names, y_pos)):
        width   = 0.15 + 0.70 * (cnt / max_c) ** 0.25   # log-like scaling
        x_left  = 0.5 - width / 2
        x_right = 0.5 + width / 2
        bar_h   = 0.070

        rect = mpatches.FancyBboxPatch(
            (x_left, y - bar_h / 2), width, bar_h,
            boxstyle="round,pad=0.005",
            facecolor=COLORS[i % len(COLORS)],
            edgecolor=WHITE, linewidth=0.8, alpha=0.90,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)

        # stage name
        ax.text(0.5, y, name,
                ha="center", va="center",
                fontsize=10, color=BG, fontweight="bold",
                transform=ax.transAxes)

        # count
        count_str = (f"{cnt:,}" if cnt < 1_000
                     else (f"{cnt/1_000:.0f}K" if cnt < 1_000_000
                           else f"{cnt/1_000_000:.1f}M"))
        ax.text(x_right + 0.03, y, count_str,
                ha="left", va="center", fontsize=9,
                color=COLORS[i % len(COLORS)],
                fontweight="bold", transform=ax.transAxes)

        # reduction arrow
        if i < n - 1:
            ratio = compound_counts[i + 1] / cnt * 100
            ax.annotate("", xy=(0.5, y_pos[i + 1] + bar_h / 2 + 0.005),
                        xytext=(0.5, y - bar_h / 2 - 0.005),
                        xycoords="axes fraction", textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", color=GRID,
                                        lw=1.5, mutation_scale=12))
            ax.text(0.87, (y + y_pos[i + 1]) / 2,
                    f"↓ {ratio:.1f}%",
                    ha="left", va="center", fontsize=8,
                    color=WHITE, alpha=0.7, transform=ax.transAxes)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2.  ML BINDING PREDICTION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def predict_drug_binding(df=None, figsize=(16, 12)):
    """
    Train three classifiers on the CTI dataset and display a 4-panel
    diagnostic dashboard.

    Example
    -------
    >>> from biodl.drug import predict_drug_binding
    >>> predict_drug_binding()
    >>> plt.show()
    """
    _set_style()

    if df is None:
        df = get_drug_dataset()

    FEAT_COLS = [c for c in df.columns if c not in ("active", "activity")]
    X = df[FEAT_COLS].values
    y = df["active"].values
    class_names = ["Inactive", "Active"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    models = {
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=42
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500,
            random_state=42, early_stopping=True,
        ),
    }

    results = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        y_pred  = mdl.predict(X_test)
        y_prob  = mdl.predict_proba(X_test)[:, 1]
        acc     = accuracy_score(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        results[name] = dict(
            acc=acc, auc=auc(fpr, tpr),
            fpr=fpr, tpr=tpr,
            cm=confusion_matrix(y_test, y_pred),
            model=mdl,
        )

    best_name = max(results, key=lambda k: results[k]["auc"])
    best      = results[best_name]

    # ── 4-panel dashboard ────────────────────────────────────────────────────
    fig = plt.figure(figsize=figsize)
    fig.suptitle(
        f"💊  AI Drug Binding Prediction Dashboard  |  "
        f"Best: {best_name} (AUC {best['auc']:.3f})",
        fontsize=14, fontweight="bold", color=WHITE, y=1.01,
    )
    gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.35)

    COLORS3 = [ACCENT1, ACCENT4, ACCENT3]

    # ─ P1: Confusion matrix ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    cmap = LinearSegmentedColormap.from_list("drug", [BG, "#1E3A5F", ACCENT1, ACCENT4])
    sns.heatmap(
        best["cm"], annot=True, fmt="d", cmap=cmap,
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor=GRID,
        ax=ax1, annot_kws={"size": 18, "weight": "bold"},
        cbar_kws={"shrink": 0.7},
    )
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("Actual")
    ax1.set_title(f"Confusion Matrix\n({best_name})", fontsize=12, color=WHITE)

    # ─ P2: Multi-model ROC ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    for (name, res), clr in zip(results.items(), COLORS3):
        ax2.plot(res["fpr"], res["tpr"], color=clr, linewidth=2.5,
                 label=f"{name}  AUC={res['auc']:.3f}")
    ax2.fill_between(best["fpr"], best["tpr"], alpha=0.12, color=ACCENT1)
    ax2.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.2, label="Random")
    ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curves — All Models", fontsize=12, color=WHITE)
    ax2.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE, fontsize=8)
    ax2.grid(alpha=0.3)

    # ─ P3: Feature importances ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    rf_model = results["Random Forest"]["model"]
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)
    feat_names  = [FEAT_COLS[i] for i in indices]
    clrs_bar    = [ACCENT1 if importances[i] > importances.mean() else ACCENT2
                   for i in indices]

    ax3.barh(range(len(feat_names)), importances[indices],
             color=clrs_bar, edgecolor=WHITE, linewidth=0.5)
    ax3.set_yticks(range(len(feat_names)))
    ax3.set_yticklabels(feat_names, fontsize=9)
    ax3.set_xlabel("Importance Score")
    ax3.set_title("Molecular Descriptor Importance\n(Random Forest)", fontsize=12, color=WHITE)
    ax3.grid(axis="x", alpha=0.3)
    ax3.axvline(importances.mean(), color=ACCENT3, linestyle="--", linewidth=1.5,
                label="Mean")
    ax3.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE)

    # ─ P4: Binding score distribution ─────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    for label_val, label_name, clr in [
        (0, "Inactive", RED),
        (1, "Active",   ACCENT1),
    ]:
        sub = df[df["active"] == label_val]["BindingScore"]
        ax4.hist(sub, bins=30, alpha=0.65, color=clr,
                 edgecolor=WHITE, linewidth=0.4, label=label_name, density=True)

    ax4.set_xlabel("Binding Score (pIC50-like)")
    ax4.set_ylabel("Density")
    ax4.set_title("Binding Score Distribution\nby Activity Class", fontsize=12, color=WHITE)
    ax4.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE)
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    print(f"\n📊  Best Model: {best_name}\n")
    print(classification_report(y_test,
                                results[best_name]["model"].predict(X_test),
                                target_names=class_names))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3.  LIPINSKI RULE OF 5 DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

def lipinski_analysis(df=None, figsize=(16, 8)):
    """
    Lipinski's Rule of 5 compliance analysis with beautiful violin + bar plots.

    Ro5 Rules:
      MW  ≤ 500  |  LogP ≤ 5  |  HBD ≤ 5  |  HBA ≤ 10

    Example
    -------
    >>> from biodl.drug import lipinski_analysis
    >>> lipinski_analysis()
    >>> plt.show()
    """
    _set_style()

    if df is None:
        df = get_drug_dataset()

    rules = {
        "MW\n(≤ 500 Da)":     ("MW",   500),
        "LogP\n(≤ 5)":        ("LogP",   5),
        "H-Bond Donors\n(≤ 5)": ("HBD",  5),
        "H-Bond Acceptors\n(≤ 10)": ("HBA", 10),
    }

    fig, axes = plt.subplots(1, 4, figsize=figsize)
    fig.suptitle("💊  Lipinski's Rule of Five (Ro5) — Oral Drug-Likeness Analysis",
                 fontsize=14, fontweight="bold", color=WHITE, y=1.02)

    for ax, (rule_name, (col, threshold)) in zip(axes, rules.items()):
        active   = df[df["active"] == 1][col]
        inactive = df[df["active"] == 0][col]

        parts = ax.violinplot(
            [inactive, active],
            positions=[0, 1],
            showmeans=True, showmedians=True,
        )
        for pc, clr in zip(parts["bodies"], [RED, ACCENT1]):
            pc.set_facecolor(clr)
            pc.set_alpha(0.75)
            pc.set_edgecolor(WHITE)
        for part_name in ("cmeans", "cmedians", "cbars", "cmins", "cmaxes"):
            parts[part_name].set_edgecolor(WHITE)
            parts[part_name].set_linewidth(1.2)

        ax.axhline(threshold, color=ACCENT4, linewidth=2, linestyle="--",
                   label=f"Ro5 limit = {threshold}", zorder=5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Inactive", "Active"], fontsize=10)
        ax.set_title(rule_name, fontsize=11, color=WHITE)
        ax.set_ylabel(col)
        ax.legend(facecolor=GRID, edgecolor="none", labelcolor=WHITE, fontsize=7)
        ax.grid(axis="y", alpha=0.3)

        # compliance %
        comply_active   = (active   <= threshold).mean() * 100
        comply_inactive = (inactive <= threshold).mean() * 100
        ax.text(0, ax.get_ylim()[0], f"{comply_inactive:.0f}%\npass",
                ha="center", va="bottom", fontsize=8, color=RED)
        ax.text(1, ax.get_ylim()[0], f"{comply_active:.0f}%\npass",
                ha="center", va="bottom", fontsize=8, color=ACCENT1)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4.  MOLECULAR PROPERTIES RADAR CHART
# ─────────────────────────────────────────────────────────────────────────────

def show_molecular_properties(drug_profiles=None, figsize=(12, 8)):
    """
    Radar (spider) chart comparing up to 4 drug compound profiles across
    key molecular descriptors.

    Parameters
    ----------
    drug_profiles : dict of {name: {descriptor: value}}
        If None, uses built-in example drugs.

    Example
    -------
    >>> from biodl.drug import show_molecular_properties
    >>> show_molecular_properties()
    >>> plt.show()
    """
    _set_style()

    if drug_profiles is None:
        drug_profiles = {
            "Aspirin\n(Analgesic)": {
                "MW (norm)":  0.36,   # 180 / 500
                "LogP (norm)": 0.28,
                "HBD (norm)":  0.20,
                "HBA (norm)":  0.40,
                "TPSA (norm)": 0.47,
                "Selectivity": 0.55,
                "Bioavail.":   0.85,
            },
            "Ibuprofen\n(NSAID)": {
                "MW (norm)":  0.41,
                "LogP (norm)": 0.72,
                "HBD (norm)":  0.20,
                "HBA (norm)":  0.20,
                "TPSA (norm)": 0.30,
                "Selectivity": 0.60,
                "Bioavail.":   0.80,
            },
            "Metformin\n(Diabetes)": {
                "MW (norm)":  0.26,
                "LogP (norm)": 0.05,
                "HBD (norm)":  0.80,
                "HBA (norm)":  0.50,
                "TPSA (norm)": 0.62,
                "Selectivity": 0.75,
                "Bioavail.":   0.60,
            },
            "Penicillin G\n(Antibiotic)": {
                "MW (norm)":  0.67,
                "LogP (norm)": 0.33,
                "HBD (norm)":  0.40,
                "HBA (norm)":  0.60,
                "TPSA (norm)": 0.75,
                "Selectivity": 0.90,
                "Bioavail.":   0.30,
            },
        }

    categories = list(next(iter(drug_profiles.values())).keys())
    N   = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize,
                           subplot_kw=dict(projection="polar"))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("#0D1117CC")
    ax.set_title("🧪  Molecular Property Radar Chart\nDrug Compound Comparison",
                 fontsize=14, fontweight="bold", color=WHITE, pad=35)

    COLORS_RADAR = [ACCENT1, ACCENT4, ACCENT3, ACCENT2]

    for (name, props), clr in zip(drug_profiles.items(), COLORS_RADAR):
        values = [props[c] for c in categories] + [props[categories[0]]]
        ax.plot(angles, values, "o-", linewidth=2.5, color=clr, label=name)
        ax.fill(angles, values, alpha=0.15, color=clr)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, color=WHITE)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"],
                       fontsize=7, color=WHITE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines["polar"].set_color(GRID)

    ax.legend(
        loc="upper right", bbox_to_anchor=(1.40, 1.15),
        facecolor=GRID, edgecolor="none", labelcolor=WHITE,
        fontsize=9, framealpha=0.8,
    )

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5.  COMPOUND-TARGET INTERACTION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────

def drug_target_heatmap(n_compounds=20, n_targets=10,
                        random_state=42, figsize=(14, 9)):
    """
    Generate and visualize a synthetic Compound-Target Interaction (CTI)
    matrix — a key tool in AI-driven drug discovery.

    Color indicates binding affinity (pIC50 scale).

    Example
    -------
    >>> from biodl.drug import drug_target_heatmap
    >>> drug_target_heatmap()
    >>> plt.show()
    """
    _set_style()
    np.random.seed(random_state)

    # Drug target families
    targets = [
        "EGFR (kinase)", "VEGFR2 (kinase)", "CDK2 (kinase)",
        "COX-2 (enzyme)", "ACE (enzyme)",  "HIV-PR (protease)",
        "ER-α (receptor)", "AR (receptor)", "GPCR-A1", "P53 (tumor)",
    ][:n_targets]

    compounds = [f"Cpd-{i:03d}" for i in range(1, n_compounds + 1)]

    # Simulate sparse CTI matrix (most compounds don't bind most targets)
    ctm = np.zeros((n_compounds, n_targets))
    for i in range(n_compounds):
        for j in range(n_targets):
            if np.random.random() < 0.30:   # 30% chance of activity
                ctm[i, j] = np.random.uniform(4.5, 10.0)  # pIC50

    ctm_df = __import__("pandas").DataFrame(ctm, index=compounds, columns=targets)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG)

    cmap = LinearSegmentedColormap.from_list(
        "cti", [BG, "#1E3A5F", "#00A8CC", ACCENT1, ACCENT4, ACCENT3]
    )
    sns.heatmap(
        ctm_df,
        cmap=cmap,
        linewidths=0.4,
        linecolor=GRID,
        ax=ax,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 7, "color": WHITE},
        mask=(ctm == 0),
        cbar_kws={"label": "pIC50 (Binding Affinity)", "shrink": 0.6},
        vmin=4, vmax=10,
    )

    # Mark inactive cells
    for i in range(n_compounds):
        for j in range(n_targets):
            if ctm[i, j] == 0:
                ax.text(j + 0.5, i + 0.5, "–",
                        ha="center", va="center",
                        fontsize=8, color=GRID, alpha=0.5)

    ax.set_xlabel("Biological Targets", fontsize=12)
    ax.set_ylabel("Drug Compounds", fontsize=12)
    ax.set_title(
        "🎯  Compound-Target Interaction (CTI) Matrix\n"
        "Color = pIC50 Binding Affinity  |  – = No Activity",
        fontsize=13, fontweight="bold", color=WHITE, pad=15,
    )
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    return fig
