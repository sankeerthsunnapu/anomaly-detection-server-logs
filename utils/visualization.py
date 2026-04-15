"""
utils/visualization.py
───────────────────────
All plotting utilities for the project.

Functions / Methods
───────────────────
  Visualizer.plot_training_curves     — loss & accuracy over epochs
  Visualizer.plot_confusion_matrix    — annotated heatmap
  Visualizer.plot_roc_curves          — multi-model ROC overlay
  Visualizer.plot_pr_curves           — multi-model PR overlay
  Visualizer.plot_anomaly_distribution— score histogram (normal vs anomaly)
  Visualizer.plot_anomaly_timeline    — time-series of anomaly flags
  Visualizer.plot_model_comparison    — bar chart of metric comparison
  Visualizer.save                     — save last figure to disk
"""

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ── Global style ──────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)
PALETTE = {"normal": "#4CAF50", "anomaly": "#F44336", "model": "#2196F3"}
MODEL_COLORS = {
    "lstm":        "#2196F3",
    "autoencoder": "#FF9800",
    "transformer": "#9C27B0",
    "ensemble":    "#009688",
}


class Visualizer:
    """Collection of plotting helpers. Each method returns a Matplotlib Figure."""

    def __init__(self, results_dir: str = config.RESULTS_DIR):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self._last_fig: Optional[plt.Figure] = None

    # ── Training curves ───────────────────────────────────────────────────────

    def plot_training_curves(
        self,
        histories:  Dict[str, Dict[str, List[float]]],
        save_name:  str = "training_curves.png",
    ) -> plt.Figure:
        """Plot train/val loss and accuracy for multiple models.

        Args:
            histories : {model_name: {train_loss, val_loss, train_acc, val_acc}}
        """
        n_models = len(histories)
        fig, axes = plt.subplots(n_models, 2, figsize=(14, 4 * n_models))
        if n_models == 1:
            axes = [axes]

        for ax_row, (name, hist) in zip(axes, histories.items()):
            color = MODEL_COLORS.get(name, "#607D8B")

            # Loss
            epochs = range(1, len(hist["train_loss"]) + 1)
            ax_row[0].plot(epochs, hist["train_loss"], label="Train", color=color, lw=2)
            ax_row[0].plot(epochs, hist["val_loss"],   label="Val",   color=color,
                           lw=2, linestyle="--", alpha=0.7)
            ax_row[0].set_title(f"{name.upper()} — Loss")
            ax_row[0].set_xlabel("Epoch"); ax_row[0].set_ylabel("Loss")
            ax_row[0].legend()

            # Accuracy (only for supervised models)
            if "train_acc" in hist and hist["train_acc"]:
                ax_row[1].plot(epochs, hist["train_acc"], label="Train", color=color, lw=2)
                ax_row[1].plot(epochs, hist["val_acc"],   label="Val",   color=color,
                               lw=2, linestyle="--", alpha=0.7)
                ax_row[1].set_title(f"{name.upper()} — Accuracy")
                ax_row[1].set_xlabel("Epoch"); ax_row[1].set_ylabel("Accuracy")
                ax_row[1].set_ylim(0, 1)
                ax_row[1].legend()
            else:
                ax_row[1].set_visible(False)

        fig.suptitle("Training Curves", fontsize=16, fontweight="bold")
        plt.tight_layout()
        self._save_fig(fig, save_name)
        return fig

    # ── Confusion matrix ──────────────────────────────────────────────────────

    def plot_confusion_matrix(
        self,
        cm:         List[List[int]],
        model_name: str = "model",
        save_name:  str = "confusion_matrix.png",
    ) -> plt.Figure:
        cm_arr = np.array(cm)
        labels = ["Normal", "Anomaly"]

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm_arr, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax,
            linewidths=0.5, linecolor="white",
        )
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(f"Confusion Matrix — {model_name.upper()}", fontsize=14)
        plt.tight_layout()
        self._save_fig(fig, save_name)
        return fig

    # ── ROC curves ────────────────────────────────────────────────────────────

    def plot_roc_curves(
        self,
        roc_data:  Dict[str, Tuple[np.ndarray, np.ndarray, float]],
        save_name: str = "roc_curves.png",
    ) -> plt.Figure:
        """Plot ROC curves for multiple models.

        Args:
            roc_data : {model_name: (fpr, tpr, auc_value)}
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.5)")

        for name, (fpr, tpr, auc_val) in roc_data.items():
            color = MODEL_COLORS.get(name, "#607D8B")
            ax.plot(fpr, tpr, lw=2, color=color,
                    label=f"{name.upper()} (AUC={auc_val:.4f})")

        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — Model Comparison", fontsize=14)
        ax.legend(loc="lower right"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
        plt.tight_layout()
        self._save_fig(fig, save_name)
        return fig

    # ── PR curves ─────────────────────────────────────────────────────────────

    def plot_pr_curves(
        self,
        pr_data:   Dict[str, Tuple[np.ndarray, np.ndarray, float]],
        save_name: str = "pr_curves.png",
    ) -> plt.Figure:
        """Plot Precision-Recall curves.

        Args:
            pr_data : {model_name: (precision, recall, ap_value)}
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        for name, (precision, recall, ap) in pr_data.items():
            color = MODEL_COLORS.get(name, "#607D8B")
            ax.plot(recall, precision, lw=2, color=color,
                    label=f"{name.upper()} (AP={ap:.4f})")

        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curves", fontsize=14)
        ax.legend(loc="upper right"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
        plt.tight_layout()
        self._save_fig(fig, save_name)
        return fig

    # ── Anomaly score distribution ────────────────────────────────────────────

    def plot_anomaly_distribution(
        self,
        scores_normal:  np.ndarray,
        scores_anomaly: np.ndarray,
        threshold:      Optional[float] = None,
        model_name:     str             = "model",
        save_name:      str             = "anomaly_distribution.png",
    ) -> plt.Figure:
        """Plot histogram of anomaly scores split by true label."""
        fig, ax = plt.subplots(figsize=(10, 5))

        ax.hist(scores_normal, bins=60, alpha=0.6,
                color=PALETTE["normal"], label="Normal", density=True)
        ax.hist(scores_anomaly, bins=60, alpha=0.6,
                color=PALETTE["anomaly"], label="Anomaly", density=True)

        if threshold is not None:
            ax.axvline(threshold, color="black", linestyle="--", lw=2,
                       label=f"Threshold = {threshold:.4f}")

        ax.set_xlabel("Anomaly Score"); ax.set_ylabel("Density")
        ax.set_title(f"Anomaly Score Distribution — {model_name.upper()}", fontsize=14)
        ax.legend()
        plt.tight_layout()
        self._save_fig(fig, save_name)
        return fig

    # ── Timeline ─────────────────────────────────────────────────────────────

    def plot_anomaly_timeline(
        self,
        result_df:  pd.DataFrame,
        score_col:  str = "anomaly_score",
        pred_col:   str = "is_anomaly_pred",
        save_name:  str = "anomaly_timeline.png",
    ) -> plt.Figure:
        """Plot anomaly scores over log index with flagged anomalies highlighted."""
        fig, ax = plt.subplots(figsize=(14, 4))

        idx = np.arange(len(result_df))
        scores = result_df[score_col].values if score_col in result_df.columns else np.zeros(len(result_df))

        ax.plot(idx, scores, color="#607D8B", lw=0.8, alpha=0.7, label="Anomaly Score")

        if pred_col in result_df.columns:
            anom_mask = result_df[pred_col].values == 1
            ax.scatter(idx[anom_mask], scores[anom_mask],
                       color=PALETTE["anomaly"], s=20, zorder=5, label="Flagged Anomaly")

        if "is_anomaly" in result_df.columns:
            true_mask = result_df["is_anomaly"].values == 1
            ax.scatter(idx[true_mask], scores[true_mask],
                       marker="x", color="black", s=30, zorder=6, label="True Anomaly")

        ax.set_xlabel("Log Entry Index"); ax.set_ylabel("Anomaly Score")
        ax.set_title("Anomaly Detection Timeline", fontsize=14)
        ax.legend()
        plt.tight_layout()
        self._save_fig(fig, save_name)
        return fig

    # ── Model comparison bar chart ────────────────────────────────────────────

    def plot_model_comparison(
        self,
        metrics:   Dict[str, Dict],
        save_name: str = "model_comparison.png",
    ) -> plt.Figure:
        """Bar chart comparing key metrics across models."""
        metric_keys = ["accuracy", "precision", "recall", "f1"]
        models      = list(metrics.keys())

        x   = np.arange(len(metric_keys))
        w   = 0.8 / len(models)
        fig, ax = plt.subplots(figsize=(10, 6))

        for i, name in enumerate(models):
            vals  = [metrics[name].get(k, 0) for k in metric_keys]
            color = MODEL_COLORS.get(name, "#607D8B")
            bars  = ax.bar(x + i * w, vals, width=w * 0.9, label=name.upper(), color=color, alpha=0.85)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x + w * (len(models) - 1) / 2)
        ax.set_xticklabels([m.replace("_", " ").title() for m in metric_keys])
        ax.set_ylim(0, 1.12); ax.set_ylabel("Score")
        ax.set_title("Model Performance Comparison", fontsize=14)
        ax.legend()
        plt.tight_layout()
        self._save_fig(fig, save_name)
        return fig

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _save_fig(self, fig: plt.Figure, name: str) -> None:
        path = os.path.join(self.results_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        self._last_fig = fig
        logger.debug("Saved figure: %s", path)

    def save(self, path: str) -> None:
        """Save the most recently created figure to an explicit path."""
        if self._last_fig:
            self._last_fig.savefig(path, dpi=150, bbox_inches="tight")


import logging
logger = logging.getLogger(__name__)
