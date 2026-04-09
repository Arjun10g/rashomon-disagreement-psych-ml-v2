"""
Visualization module for Rashomon analysis figures.
All figures use DejaVu Sans (available on Linux servers).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import FIGURE_DIR

# Global style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def fig1_step0_boxplot(step0_results, save=True):
    """Figure 1: Algorithm comparison boxplot (Step 0)."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    algo_data = []
    for algo_name, res in step0_results.items():
        if isinstance(res, dict) and "fold_aucs" in res:
            for auc in res["fold_aucs"]:
                algo_data.append({"Algorithm": algo_name, "AUC": auc})

    if not algo_data:
        print("  [WARNING] No data for Step 0 boxplot")
        return

    df = pd.DataFrame(algo_data)
    colors = sns.color_palette("Set2", n_colors=len(df["Algorithm"].unique()))
    sns.boxplot(data=df, x="Algorithm", y="AUC", ax=ax, hue="Algorithm",
                palette=colors, legend=False, width=0.6)

    ax.set_title("Step 0: Inter-Algorithm Performance Comparison")
    ax.set_ylabel("AUC (outer CV folds)")
    ax.axhline(y=df["AUC"].median(), color="gray", linestyle="--", alpha=0.5)

    # Annotate range
    auc_range = step0_results.get("auc_range", None)
    if auc_range is not None:
        ax.text(0.02, 0.02, f"\u0394AUC = {auc_range:.4f}",
                transform=ax.transAxes, fontsize=10, style="italic",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    if save:
        for ext in ["png", "pdf"]:
            fig.savefig(f"{FIGURE_DIR}/fig1_step0_boxplot.{ext}")
        print("  Figure 1 saved.")
    plt.close(fig)


def fig2_rashomon_composition(sobol, save=True):
    """Figure 2: Rashomon set composition by model class and complexity."""
    cdf = sobol.complexity_distribution()
    if cdf.empty:
        print("  [WARNING] No data for composition figure")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Class breakdown
    class_counts = cdf["class"].value_counts()
    colors_map = {"logreg": "#3498DB", "rf": "#2ECC71", "xgb": "#E74C3C"}
    colors = [colors_map.get(c, "#95A5A6") for c in class_counts.index]
    axes[0].bar(class_counts.index, class_counts.values, color=colors)
    axes[0].set_title("A. Model Classes in R(\u03B5)")
    axes[0].set_ylabel("Number of models")
    axes[0].set_xlabel("Model class")

    # Panel B: Complexity distribution
    comp_counts = cdf["complexity_label"].value_counts()
    comp_order = ["linear", "additive", "low_interaction", "high_interaction",
                  "shallow_ensemble", "deep_ensemble"]
    comp_counts = comp_counts.reindex([c for c in comp_order if c in comp_counts.index])
    comp_colors = ["#3498DB", "#85C1E9", "#F39C12", "#E74C3C", "#2ECC71", "#1ABC9C"]
    axes[1].barh(comp_counts.index, comp_counts.values,
                 color=comp_colors[:len(comp_counts)])
    axes[1].set_title("B. Effective Complexity in R(\u03B5)")
    axes[1].set_xlabel("Number of models")

    plt.tight_layout()
    if save:
        for ext in ["png", "pdf"]:
            fig.savefig(f"{FIGURE_DIR}/fig2_rashomon_composition.{ext}")
        print("  Figure 2 saved.")
    plt.close(fig)


def fig3_mcr_bar_chart(mcr_df, save=True):
    """Figure 3: MCR range bar chart for all features."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Sort by MCR_width descending
    df = mcr_df.sort_values("MCR_width", ascending=True).copy()
    n = len(df)

    y_pos = np.arange(n)
    colors = ["#E74C3C" if w > 0.01 else "#95A5A6" for w in df["MCR_width"]]

    # Bar from MCR_minus to MCR_plus
    ax.barh(y_pos, df["MCR_width"], left=df["MCR_minus"],
            color=colors, height=0.7, alpha=0.8)

    # MCR_minus markers
    ax.scatter(df["MCR_minus"], y_pos, color="navy", s=20, zorder=3, label="MCR\u207B")
    ax.scatter(df["MCR_plus"], y_pos, color="darkred", s=20, zorder=3, label="MCR\u207A")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df.index, fontsize=9)
    ax.set_xlabel("Model Reliance (MR ratio)")
    ax.set_title("Model Class Reliance: Range Across R(\u03B5)")
    ax.axvline(x=1.0, color="black", linestyle="--", alpha=0.5, label="MR=1 (no reliance)")
    ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    if save:
        for ext in ["png", "pdf"]:
            fig.savefig(f"{FIGURE_DIR}/fig3_mcr_bar_chart.{ext}")
        print("  Figure 3 saved.")
    plt.close(fig)


def fig4_2x2_scatter(mcr_summary, pm_results, feature_names,
                      classifications, save=True):
    """Figure 4: 2x2 diagnostic matrix scatter plot."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    widths = [mcr_summary[f]["MCR_width"] for f in feature_names]
    means = [mcr_summary[f]["MCR_mean"] for f in feature_names]
    classes = [classifications[f] for f in feature_names]

    color_map = {
        "STABLE": "#2ECC71",
        "REPRESENTATIONAL": "#9B59B6",
        "EPISTEMIC": "#E74C3C",
        "UNUSUAL": "#F39C12",
    }
    colors = [color_map.get(c, "#95A5A6") for c in classes]

    ax.scatter(widths, means, c=colors, s=60, alpha=0.7, edgecolors="white", linewidth=0.5)

    # Label top features
    sorted_idx = np.argsort(widths)[::-1]
    for i in sorted_idx[:5]:
        ax.annotate(feature_names[i], (widths[i], means[i]),
                    textcoords="offset points", xytext=(5, 5),
                    fontsize=8, alpha=0.8)

    ax.set_xlabel("MCR Width (MCR\u207A \u2212 MCR\u207B)")
    ax.set_ylabel("MCR Mean")
    ax.set_title("Feature Instability: MCR Width vs. MCR Mean")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=v, label=k) for k, v in color_map.items()
                       if k in set(classes)]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9)

    plt.tight_layout()
    if save:
        for ext in ["png", "pdf"]:
            fig.savefig(f"{FIGURE_DIR}/fig4_2x2_scatter.{ext}")
        print("  Figure 4 saved.")
    plt.close(fig)


def fig5_epsilon_sensitivity(sobol, save=True):
    """Figure 5: Epsilon sensitivity - how R(ε) changes with threshold."""
    epsilons = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
    n_total = []
    n_logreg = []
    n_rf = []
    n_xgb = []

    for eps in epsilons:
        rset = sobol.filter_rashomon(eps, epsilon_type="pct", verbose=False)
        n_total.append(len(rset))
        per_class = {}
        for m in rset:
            per_class[m["class"]] = per_class.get(m["class"], 0) + 1
        n_logreg.append(per_class.get("logreg", 0))
        n_rf.append(per_class.get("rf", 0))
        n_xgb.append(per_class.get("xgb", 0))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Total count
    axes[0].plot([e*100 for e in epsilons], n_total, "o-", color="navy", linewidth=2)
    axes[0].set_xlabel("\u03B5 (% of F* loss)")
    axes[0].set_ylabel("Models in R(\u03B5)")
    axes[0].set_title("A. Rashomon Set Size vs. \u03B5")
    axes[0].axvline(x=2, color="red", linestyle="--", alpha=0.5, label="Primary \u03B5=2%")
    axes[0].legend()

    # Panel B: Per-class breakdown
    axes[1].stackplot([e*100 for e in epsilons], n_logreg, n_rf, n_xgb,
                       labels=["LogReg", "RF", "XGBoost"],
                       colors=["#3498DB", "#2ECC71", "#E74C3C"], alpha=0.7)
    axes[1].set_xlabel("\u03B5 (% of F* loss)")
    axes[1].set_ylabel("Models in R(\u03B5)")
    axes[1].set_title("B. Class Composition vs. \u03B5")
    axes[1].legend(loc="upper left")
    axes[1].axvline(x=2, color="red", linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save:
        for ext in ["png", "pdf"]:
            fig.savefig(f"{FIGURE_DIR}/fig5_epsilon_sensitivity.{ext}")
        print("  Figure 5 saved.")
    plt.close(fig)


def fig6_seed_vs_rashomon(seed_df, mcr_df, feature_names, save=True):
    """Figure 6: Seed stability vs. Rashomon instability comparison."""
    if seed_df is None or mcr_df is None:
        print("  [WARNING] Missing data for seed vs. Rashomon figure")
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Merge seed CV with MCR width
    merged = []
    for f in feature_names:
        if f in mcr_df.index and f in seed_df["feature"].values:
            mcr_w = mcr_df.loc[f, "MCR_width"]
            seed_row = seed_df[seed_df["feature"] == f].iloc[0]
            seed_cv = seed_row["cv"]
            merged.append({"feature": f, "mcr_width": mcr_w, "seed_cv": seed_cv})

    if not merged:
        print("  [WARNING] No matching features for seed vs. Rashomon")
        return

    mdf = pd.DataFrame(merged)

    ax.scatter(mdf["seed_cv"], mdf["mcr_width"], s=50, alpha=0.7,
               color="navy", edgecolors="white", linewidth=0.5)

    # Label outliers (high Rashomon, low seed instability)
    for _, row in mdf.iterrows():
        if row["mcr_width"] > mdf["mcr_width"].quantile(0.8) or \
           row["seed_cv"] > mdf["seed_cv"].quantile(0.8):
            ax.annotate(row["feature"],
                        (row["seed_cv"], row["mcr_width"]),
                        textcoords="offset points", xytext=(5, 5),
                        fontsize=8, alpha=0.8)

    ax.set_xlabel("Seed Instability (CV of importance across 20 seeds)")
    ax.set_ylabel("Rashomon Instability (MCR Width)")
    ax.set_title("Seed Stability vs. Rashomon Stability")

    # Quadrant lines
    ax.axhline(y=mdf["mcr_width"].median(), color="gray", linestyle=":",
               alpha=0.5)
    ax.axvline(x=mdf["seed_cv"].median(), color="gray", linestyle=":",
               alpha=0.5)

    plt.tight_layout()
    if save:
        for ext in ["png", "pdf"]:
            fig.savefig(f"{FIGURE_DIR}/fig6_seed_vs_rashomon.{ext}")
        print("  Figure 6 saved.")
    plt.close(fig)


def generate_all_figures(step0_results, sobol, mcr_summary, mcr_df,
                          pm_results, classifications, feature_names,
                          seed_df=None):
    """Generate all figures."""
    print("\nGenerating figures...")
    fig1_step0_boxplot(step0_results)
    fig2_rashomon_composition(sobol)
    fig3_mcr_bar_chart(mcr_df)
    fig4_2x2_scatter(mcr_summary, pm_results, feature_names, classifications)
    fig5_epsilon_sensitivity(sobol)
    if seed_df is not None:
        fig6_seed_vs_rashomon(seed_df, mcr_df, feature_names)
    print("All figures generated.")
