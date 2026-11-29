"""Classification evaluation metrics, threshold tuning, feature importance, and plots."""

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline


def compute_binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics and confusion matrix at a probability threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    has_both_classes = len(np.unique(y_true_arr)) > 1

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4)
        if has_both_classes
        else None,
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4)
        if has_both_classes
        else None,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def find_best_f1_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    min_thresh: float = 0.05,
    max_thresh: float = 0.95,
    grid_size: int = 181,
) -> tuple[float, float]:
    """Find probability threshold maximizing Hit-class F1 on validation probabilities."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    thresholds = np.linspace(min_thresh, max_thresh, grid_size)

    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in thresholds:
        y_pred = (y_prob_arr >= thresh).astype(int)
        score = float(f1_score(y_true_arr, y_pred, zero_division=0))
        if score > best_f1 + 1e-12 or (
            abs(score - best_f1) <= 1e-12 and abs(float(thresh) - 0.5) < abs(best_thresh - 0.5)
        ):
            best_f1 = score
            best_thresh = float(thresh)

    return round(best_thresh, 4), round(best_f1, 4)


def compute_feature_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
    n_repeats: int = 5,
    top_n_native: int = 20,
) -> dict[str, Any]:
    """Compute raw-column permutation importance (PR-AUC drop) and optional native importances."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    perm_items = []
    for col, mean_imp, std_imp in zip(
        X_test.columns, perm.importances_mean, perm.importances_std
    ):
        perm_items.append(
            {
                "feature": str(col),
                "importance_mean": round(float(mean_imp), 6),
                "importance_std": round(float(std_imp), 6),
            }
        )
    perm_items.sort(key=lambda item: item["importance_mean"], reverse=True)

    native_items: list[dict[str, Any]] | None = None
    clf = pipeline.named_steps.get("classifier")
    preprocessor = pipeline.named_steps.get("preprocessor")
    if clf is not None and preprocessor is not None:
        feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
        if hasattr(clf, "feature_importances_"):
            raw_vals = np.asarray(clf.feature_importances_, dtype=float)
        elif hasattr(clf, "coef_"):
            raw_vals = np.abs(np.asarray(clf.coef_, dtype=float).ravel())
        else:
            raw_vals = None

        if raw_vals is not None and len(raw_vals) == len(feature_names):
            paired = [
                {"feature": fname, "importance": round(float(val), 6)}
                for fname, val in zip(feature_names, raw_vals)
            ]
            paired.sort(key=lambda item: item["importance"], reverse=True)
            native_items = paired[:top_n_native]

    return {
        "scoring": "average_precision",
        "n_repeats": int(n_repeats),
        "grouped_permutation_importance": perm_items,
        "model_native_importance": native_items,
    }


def generate_classification_figures(
    cv_results: dict[str, Any],
    best_model_name: str,
    y_test: pd.Series,
    test_probs_by_model: dict[str, np.ndarray],
    best_threshold: float,
    importance_summary: dict[str, Any],
    figures_dir: Path,
    dpi: int = 150,
) -> list[Path]:
    """Generate and save 4 academic-English classification diagnostic figures."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    saved_paths: list[Path] = []
    model_names = list(cv_results.keys())
    display_labels = [name.replace("_", " ").title() for name in model_names]

    # 1. Model CV Comparison (PR-AUC, ROC-AUC, F1@0.5)
    metrics_to_plot = [
        ("pr_auc", "PR-AUC", "#1d4ed8"),
        ("roc_auc", "ROC-AUC", "#0f766e"),
        ("f1", "F1 @ 0.50", "#d97706"),
    ]
    x = np.arange(len(model_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for idx, (metric_key, label, color) in enumerate(metrics_to_plot):
        means = [cv_results[m]["cv_metrics"][metric_key]["mean"] for m in model_names]
        stds = [cv_results[m]["cv_metrics"][metric_key]["std"] for m in model_names]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=label,
            color=color,
            alpha=0.9,
        )
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score (5-Fold CV Mean +/- Std)")
    ax.set_title("Classification Model Comparison (Stratified 5-Fold CV)", fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    p1 = out_dir / "classification_model_comparison.png"
    fig.savefig(p1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. ROC and Precision-Recall Curves on Hold-out Test Set
    y_test_arr = np.asarray(y_test, dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    palette = ["#64748b", "#d97706", "#0f766e", "#1d4ed8"]

    for idx, name in enumerate(model_names):
        probs = test_probs_by_model[name]
        color = palette[idx % len(palette)]
        label_name = name.replace("_", " ").title()

        fpr, tpr, _ = roc_curve(y_test_arr, probs)
        roc_val = roc_auc_score(y_test_arr, probs)
        axes[0].plot(fpr, tpr, color=color, linewidth=2.0, label=f"{label_name} (AUC = {roc_val:.3f})")

        precision_pts, recall_pts, _ = precision_recall_curve(y_test_arr, probs)
        pr_val = average_precision_score(y_test_arr, probs)
        axes[1].plot(
            recall_pts,
            precision_pts,
            color=color,
            linewidth=2.0,
            label=f"{label_name} (PR-AUC = {pr_val:.3f})",
        )

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Random (0.500)")
    axes[0].set_title("ROC Curves (Hold-out Test Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    pos_rate = float(y_test_arr.mean())
    axes[1].axhline(
        pos_rate,
        linestyle="--",
        color="#94a3b8",
        linewidth=1.2,
        label=f"Baseline Positive Rate ({pos_rate:.3f})",
    )
    axes[1].set_title("Precision-Recall Curves (Hold-out Test Set)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    p2 = out_dir / "classification_roc_pr_curves.png"
    fig.savefig(p2, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Confusion Matrix Comparison for Best Model (0.50 vs OOF-tuned threshold)
    best_probs = test_probs_by_model[best_model_name]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    best_display = best_model_name.replace("_", " ").title()

    for ax, thresh, subtitle in [
        (axes[0], 0.5, "Default Threshold = 0.50"),
        (axes[1], best_threshold, f"OOF-Tuned Threshold = {best_threshold:.2f}"),
    ]:
        y_pred = (best_probs >= thresh).astype(int)
        cm = confusion_matrix(y_test_arr, y_pred, labels=[0, 1])
        row_sums = cm.sum(axis=1, keepdims=True)
        pct_matrix = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0
        annot = np.array(
            [[f"{cm[r, c]:,}\n({pct_matrix[r, c]:.1f}%)" for c in range(2)] for r in range(2)]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Not Hit", "Pred Hit"],
            yticklabels=["Actual Not Hit", "Actual Hit"],
            ax=ax,
        )
        ax.set_title(f"{best_display}\n{subtitle}", fontweight="bold", fontsize=10.5)

    plt.tight_layout()
    p3 = out_dir / "classification_confusion_matrix.png"
    fig.savefig(p3, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Feature Importance (Permutation Importance + Optional Native Importance)
    perm_top = importance_summary.get("grouped_permutation_importance", [])[:15]
    native_top = importance_summary.get("model_native_importance")

    if native_top:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
        ax_perm, ax_native = axes[0], axes[1]
    else:
        fig, ax_perm = plt.subplots(1, 1, figsize=(9.5, 6.5))
        ax_native = None

    if perm_top:
        rev_perm = list(reversed(perm_top))
        ax_perm.barh(
            [item["feature"] for item in rev_perm],
            [item["importance_mean"] for item in rev_perm],
            xerr=[item["importance_std"] for item in rev_perm],
            color="#1d4ed8",
            alpha=0.9,
            capsize=3,
        )
        ax_perm.set_title(
            f"Top 15 Raw Features - Permutation Importance ({best_display})",
            fontweight="bold",
        )
        ax_perm.set_xlabel("Mean PR-AUC Drop")
        ax_perm.set_ylabel("Raw Feature")

    if ax_native is not None and native_top:
        rev_native = list(reversed(native_top[:15]))
        ax_native.barh(
            [item["feature"] for item in rev_native],
            [item["importance"] for item in rev_native],
            color="#0f766e",
            alpha=0.9,
        )
        ax_native.set_title(
            f"Top 15 Encoded Features - Model Importance ({best_display})",
            fontweight="bold",
        )
        ax_native.set_xlabel("Importance Score")
        ax_native.set_ylabel("Encoded Feature")

    plt.tight_layout()
    p4 = out_dir / "classification_feature_importance.png"
    fig.savefig(p4, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths


def save_classification_metrics(metrics: dict[str, Any], output_path: Path) -> Path:
    """Persist classification comparison and evaluation metrics to formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    return path
