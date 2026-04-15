"""
training/evaluator.py
─────────────────────
Comprehensive evaluation of trained anomaly-detection models.

Provides:
  • per-class precision, recall, F1, accuracy
  • confusion matrix
  • ROC-AUC and PR-AUC curves
  • false-positive / false-negative analysis
  • side-by-side model comparison table
"""

import os
import sys
import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate one or more models on a held-out test set.

    Parameters
    ----------
    device : Compute device.
    threshold : Classification cut-off for sigmoid models.
    """

    def __init__(
        self,
        device:    torch.device = config.DEVICE,
        threshold: float        = config.CLASSIFICATION_THRESHOLD,
    ):
        self.device    = device
        self.threshold = threshold

    # ── Prediction collection ─────────────────────────────────────────────────

    @torch.no_grad()
    def collect_predictions(
        self,
        model:      nn.Module,
        loader:     DataLoader,
        model_type: str = "classification",   # "classification" | "autoencoder"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run inference and collect ground-truth labels + predictions.

        Returns
        -------
        y_true  : (N,)  int
        y_pred  : (N,)  int   (0 or 1)
        y_score : (N,)  float (probability or reconstruction error)
        """
        model.eval()
        model.to(self.device)

        y_true_list, y_pred_list, y_score_list = [], [], []

        for batch in loader:
            X, y = batch
            X = X.to(self.device)
            y_np = y.numpy()

            if model_type == "autoencoder":
                # Use reconstruction error as anomaly score
                recon, target_emb, _ = model(X)
                error = nn.functional.mse_loss(recon, target_emb, reduction="none")
                score = error.mean(dim=(1, 2)).cpu().numpy()        # (B,)
                threshold = model._reconstruction_threshold
                pred = (score > threshold).astype(int)
            else:
                probs = model(X).cpu().numpy()                      # (B,)
                score = probs
                pred  = (probs >= self.threshold).astype(int)

            y_true_list.extend(y_np.tolist())
            y_pred_list.extend(pred.tolist())
            y_score_list.extend(score.tolist())

        return (
            np.array(y_true_list, dtype=int),
            np.array(y_pred_list, dtype=int),
            np.array(y_score_list, dtype=float),
        )

    # ── Metrics ───────────────────────────────────────────────────────────────

    @staticmethod
    def compute_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_score: Optional[np.ndarray] = None,
    ) -> Dict:
        """Compute classification metrics.

        Returns a dict with:
            accuracy, precision, recall, f1,
            tp, tn, fp, fn, support_anomaly, support_normal,
            roc_auc (if y_score provided)
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, confusion_matrix, roc_auc_score,
            average_precision_score,
        )

        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)

        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            tn, fp, fn, tp = cm[0, 0], 0, 0, 0

        metrics = {
            "accuracy":        float(acc),
            "precision":       float(prec),
            "recall":          float(rec),
            "f1":              float(f1),
            "tp":              int(tp),
            "tn":              int(tn),
            "fp":              int(fp),
            "fn":              int(fn),
            "support_anomaly": int(y_true.sum()),
            "support_normal":  int((1 - y_true).sum()),
            "confusion_matrix": cm.tolist(),
        }

        if y_score is not None and len(np.unique(y_true)) > 1:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
                metrics["pr_auc"]  = float(average_precision_score(y_true, y_score))
            except Exception:
                metrics["roc_auc"] = None
                metrics["pr_auc"]  = None

        return metrics

    # ── FP / FN analysis ──────────────────────────────────────────────────────

    @staticmethod
    def analyse_errors(
        y_true:  np.ndarray,
        y_pred:  np.ndarray,
        y_score: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Return indices and scores for false-positives and false-negatives."""
        fp_mask = (y_true == 0) & (y_pred == 1)   # normal predicted as anomaly
        fn_mask = (y_true == 1) & (y_pred == 0)   # anomaly missed

        return {
            "fp_indices": np.where(fp_mask)[0],
            "fp_scores":  y_score[fp_mask],
            "fn_indices": np.where(fn_mask)[0],
            "fn_scores":  y_score[fn_mask],
            "fp_count":   int(fp_mask.sum()),
            "fn_count":   int(fn_mask.sum()),
        }

    # ── Full evaluation pipeline ──────────────────────────────────────────────

    def evaluate(
        self,
        model:      nn.Module,
        loader:     DataLoader,
        model_name: str  = "model",
        model_type: str  = "classification",
        verbose:    bool = True,
    ) -> Dict:
        """End-to-end evaluation: collect preds → compute metrics → log.

        Returns the full metrics dict.
        """
        y_true, y_pred, y_score = self.collect_predictions(model, loader, model_type)
        metrics = self.compute_metrics(y_true, y_pred, y_score)
        errors  = self.analyse_errors(y_true, y_pred, y_score)

        metrics.update({
            "fp_count": errors["fp_count"],
            "fn_count": errors["fn_count"],
        })

        if verbose:
            self._print_report(model_name, metrics)

        return metrics, y_true, y_pred, y_score

    @staticmethod
    def _print_report(name: str, m: Dict) -> None:
        sep = "─" * 52
        print(f"\n{sep}")
        print(f"  Evaluation: {name}")
        print(sep)
        print(f"  Accuracy  : {m['accuracy']:.4f}")
        print(f"  Precision : {m['precision']:.4f}")
        print(f"  Recall    : {m['recall']:.4f}")
        print(f"  F1-Score  : {m['f1']:.4f}")
        if "roc_auc" in m and m["roc_auc"] is not None:
            print(f"  ROC-AUC   : {m['roc_auc']:.4f}")
        if "pr_auc" in m and m["pr_auc"] is not None:
            print(f"  PR-AUC    : {m['pr_auc']:.4f}")
        print(f"  TP={m['tp']}  TN={m['tn']}  FP={m['fp']}  FN={m['fn']}")
        print(f"  False Positives: {m['fp_count']}  False Negatives: {m['fn_count']}")
        print(sep)

    # ── Model comparison ──────────────────────────────────────────────────────

    @staticmethod
    def compare_models(results: Dict[str, Dict]) -> None:
        """Print a side-by-side comparison table of multiple model results."""
        print("\n" + "=" * 78)
        print(f"  {'Model':<20} {'Acc':>8} {'Prec':>8} {'Recall':>8} "
              f"{'F1':>8} {'ROC-AUC':>9} {'PR-AUC':>8}")
        print("=" * 78)
        for name, m in results.items():
            roc = f"{m.get('roc_auc', 0.0):.4f}" if m.get("roc_auc") else "  N/A  "
            pr  = f"{m.get('pr_auc', 0.0):.4f}"  if m.get("pr_auc")  else "  N/A  "
            print(
                f"  {name:<20} "
                f"{m['accuracy']:>8.4f} "
                f"{m['precision']:>8.4f} "
                f"{m['recall']:>8.4f} "
                f"{m['f1']:>8.4f} "
                f"{roc:>9} "
                f"{pr:>8}"
            )
        print("=" * 78)
