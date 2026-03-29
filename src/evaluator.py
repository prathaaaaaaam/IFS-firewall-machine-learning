"""
src/evaluator.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive model evaluation:
  • Classification metrics (accuracy, precision, recall, F1, ROC‑AUC)
  • Confusion matrix plot
  • ROC curve (per‑model comparison)
  • Feature importance bar chart (Random Forest / LR coefficients)
  • Plaintext evaluation report
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve,
)


# ── Palette & style ───────────────────────────────────────────────────────

PALETTE = {
    "bg":      "#0f1117",
    "panel":   "#1c1f26",
    "accent1": "#00c8ff",
    "accent2": "#ff4d6d",
    "accent3": "#39d98a",
    "text":    "#e0e6f0",
    "muted":   "#6b7280",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["panel"],
    "axes.edgecolor":    PALETTE["muted"],
    "axes.labelcolor":   PALETTE["text"],
    "xtick.color":       PALETTE["text"],
    "ytick.color":       PALETTE["text"],
    "text.color":        PALETTE["text"],
    "grid.color":        "#2d3142",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "monospace",
    "figure.dpi":        150,
})


# ── Core metrics ──────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Return a dict of evaluation metrics."""
    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1_score":  f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
    return metrics


def print_metrics(metrics: dict, model_name: str = ""):
    header = f"  {'='*46}"
    print(f"\n{header}")
    print(f"  Model: {model_name}")
    print(header)
    for k, v in metrics.items():
        print(f"  {k:<14}: {v:.4f}")
    print(header)


# ── Confusion matrix ──────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred,
                          model_name: str = "Model",
                          save_dir: str = "outputs/plots") -> str:
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"],
        linewidths=0.5, linecolor=PALETTE["muted"],
        ax=ax,
        annot_kws={"size": 16, "weight": "bold"},
    )
    ax.set_title(f"Confusion Matrix — {model_name}",
                 color=PALETTE["accent1"], pad=14, fontsize=13)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label",      fontsize=11)
    plt.tight_layout()
    path = os.path.join(save_dir, f"confusion_{model_name.lower().replace(' ','_')}.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluator] Confusion matrix → {path}")
    return path


# ── ROC curve ─────────────────────────────────────────────────────────────

def plot_roc_curves(results: list[dict],
                    save_dir: str = "outputs/plots") -> str:
    """
    results: list of {'name': str, 'y_true': array, 'y_proba': array}
    """
    os.makedirs(save_dir, exist_ok=True)
    colours = [PALETTE["accent1"], PALETTE["accent2"],
               PALETTE["accent3"], "#f5a623"]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["muted"],
            linewidth=1.2, label="Random Classifier (AUC = 0.50)")

    for res, col in zip(results, colours):
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_proba"][:, 1])
        auc          = roc_auc_score(res["y_true"], res["y_proba"][:, 1])
        ax.plot(fpr, tpr, color=col, linewidth=2.2,
                label=f"{res['name']} (AUC = {auc:.4f})")

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title("ROC Curves — All Models", color=PALETTE["accent1"],
                 fontsize=13, pad=14)
    ax.legend(loc="lower right", fontsize=9,
              facecolor=PALETTE["panel"], edgecolor=PALETTE["muted"])
    ax.grid(True)
    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curves.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluator] ROC curves       → {path}")
    return path


# ── Feature importance ────────────────────────────────────────────────────

def plot_feature_importance(importance_dict: dict,
                            model_name:      str = "RandomForest",
                            top_n:           int = 20,
                            save_dir:        str = "outputs/plots") -> str:
    os.makedirs(save_dir, exist_ok=True)
    items   = list(importance_dict.items())[:top_n]
    feats   = [i[0] for i in items]
    vals    = [i[1] for i in items]

    # Gradient bar colours
    colours = plt.cm.Blues(np.linspace(0.85, 0.35, len(feats)))

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(feats[::-1], vals[::-1], color=colours[::-1],
                   edgecolor=PALETTE["muted"], linewidth=0.5)

    for bar, val in zip(bars, vals[::-1]):
        ax.text(val + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8,
                color=PALETTE["text"])

    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}",
                 color=PALETTE["accent1"], fontsize=13, pad=14)
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    path = os.path.join(save_dir,
                        f"feature_importance_{model_name.lower().replace(' ','_')}.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluator] Feature importance → {path}")
    return path


# ── Model comparison bar chart ────────────────────────────────────────────

def plot_model_comparison(all_metrics: dict[str, dict],
                          save_dir: str = "outputs/plots") -> str:
    os.makedirs(save_dir, exist_ok=True)
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_keys = [k for k in metric_keys
                   if any(k in v for v in all_metrics.values())]

    models = list(all_metrics.keys())
    x      = np.arange(len(metric_keys))
    width  = 0.22
    colours = [PALETTE["accent1"], PALETTE["accent2"],
               PALETTE["accent3"], "#f5a623"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (mdl, col) in enumerate(zip(models, colours)):
        vals = [all_metrics[mdl].get(k, 0) for k in metric_keys]
        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=mdl,
                      color=col, edgecolor=PALETTE["bg"], linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=7.5, color=PALETTE["text"])

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metric_keys],
                       fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance Comparison",
                 color=PALETTE["accent1"], fontsize=13, pad=14)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["muted"],
              fontsize=9)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    path = os.path.join(save_dir, "model_comparison.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluator] Model comparison   → {path}")
    return path


# ── Text report ───────────────────────────────────────────────────────────

def save_report(all_metrics: dict[str, dict],
                y_true_dict: dict[str, np.ndarray],
                y_pred_dict: dict[str, np.ndarray],
                save_dir: str = "outputs/reports") -> str:
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "evaluation_report.txt")

    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(" INTELLIGENT FIREWALL SYSTEM - EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        for model_name, metrics in all_metrics.items():
            f.write("-" * 60 + "\n")
            f.write(f" Model: {model_name}\n")
            f.write("-" * 60 + "\n")
            for k, v in metrics.items():
                f.write(f"  {k:<16}: {v:.4f}\n")
            f.write("\n")
            f.write(" Detailed Classification Report:\n")
            f.write(classification_report(
                y_true_dict[model_name],
                y_pred_dict[model_name],
                target_names=["Normal", "Attack"],
            ))
            f.write("\n")

    print(f"[evaluator] Report saved       → {path}")
    return path
