"""
utils/metrics.py
─────────────────
Standalone metric utilities used across training, evaluation, and the UI.
"""

import os
import sys
import json
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def compute_all_metrics(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict:
    """Compute a comprehensive set of binary-classification metrics.

    Parameters
    ----------
    y_true  : Ground-truth labels (0/1).
    y_pred  : Predicted labels (0/1).
    y_score : Continuous anomaly scores (optional, enables AUC metrics).

    Returns
    -------
    dict with: accuracy, precision, recall, f1, specificity, mcc,
               tp, tn, fp, fn, roc_auc, pr_auc (last two when y_score given)
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, matthews_corrcoef, confusion_matrix,
        roc_auc_score, average_precision_score,
        roc_curve, precision_recall_curve,
    )

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    mcc  = matthews_corrcoef(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (cm[0, 0], 0, 0, 0)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics: Dict = {
        "accuracy":    float(acc),
        "precision":   float(prec),
        "recall":      float(rec),
        "f1":          float(f1),
        "specificity": float(specificity),
        "mcc":         float(mcc),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "support_anomaly": int(y_true.sum()),
        "support_normal":  int((1 - y_true).sum()),
        "confusion_matrix": cm.tolist(),
    }

    if y_score is not None and len(np.unique(y_true)) > 1:
        y_score = np.asarray(y_score, dtype=float)
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
            metrics["pr_auc"]  = float(average_precision_score(y_true, y_score))

            fpr, tpr, _     = roc_curve(y_true, y_score)
            prec_c, rec_c, _ = precision_recall_curve(y_true, y_score)
            metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
            metrics["pr_curve"]  = {"precision": prec_c.tolist(), "recall": rec_c.tolist()}
        except Exception:
            metrics["roc_auc"] = None
            metrics["pr_auc"]  = None

    return metrics


def format_metrics_table(results: Dict[str, Dict]) -> str:
    """Return a pretty-printed ASCII table of metrics for multiple models."""
    header = (
        f"{'Model':<20} {'Acc':>7} {'Prec':>7} {'Recall':>7} "
        f"{'F1':>7} {'ROC-AUC':>9} {'PR-AUC':>8}"
    )
    sep = "─" * len(header)
    rows = [sep, header, sep]

    for name, m in results.items():
        roc = f"{m['roc_auc']:.4f}" if m.get("roc_auc") else "  N/A  "
        pr  = f"{m['pr_auc']:.4f}"  if m.get("pr_auc")  else "  N/A  "
        rows.append(
            f"{name:<20} "
            f"{m['accuracy']:>7.4f} "
            f"{m['precision']:>7.4f} "
            f"{m['recall']:>7.4f} "
            f"{m['f1']:>7.4f} "
            f"{roc:>9} "
            f"{pr:>8}"
        )

    rows.append(sep)
    return "\n".join(rows)


def save_metrics(metrics: Dict, path: str) -> None:
    """Serialise metrics dict to a JSON file."""
    # Remove numpy arrays which are not JSON-serialisable
    safe = {}
    for k, v in metrics.items():
        if isinstance(v, (np.ndarray,)):
            safe[k] = v.tolist()
        elif isinstance(v, (np.integer,)):
            safe[k] = int(v)
        elif isinstance(v, (np.floating,)):
            safe[k] = float(v)
        else:
            safe[k] = v
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(safe, fh, indent=2)


def load_metrics(path: str) -> Dict:
    """Load a metrics JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
