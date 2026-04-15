"""
detection/anomaly_detector.py
──────────────────────────────
High-level inference wrapper that sits on top of trained models.

Features
────────
  • Load any of the three trained models by name.
  • Run anomaly detection on:
      – a pandas DataFrame (batch)
      – a single log-line string (real-time)
      – a list of raw log strings (streaming simulation)
  • Return both binary predictions and continuous anomaly scores.
  • Flag and highlight suspicious entries.
  • Ensemble scoring (mean of available model scores).
"""

import os
import sys
import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data.preprocessor import Preprocessor
from data.log_parser    import parse_log_lines, parse_logs_from_dicts
from models             import LSTMAnomalyDetector, LSTMAutoencoder, TransformerAnomalyDetector

logger = logging.getLogger(__name__)


# ─── Model factory ────────────────────────────────────────────────────────────

def _build_model(model_type: str, vocab_size: int) -> nn.Module:
    if model_type == "lstm":
        return LSTMAnomalyDetector(vocab_size=vocab_size)
    elif model_type == "autoencoder":
        return LSTMAutoencoder(vocab_size=vocab_size)
    elif model_type == "transformer":
        return TransformerAnomalyDetector(vocab_size=vocab_size)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ─── AnomalyDetector ──────────────────────────────────────────────────────────

class AnomalyDetector:
    """Unified inference interface for all trained anomaly-detection models.

    Usage
    -----
    >>> detector = AnomalyDetector.from_saved(model_dir, preprocessor_path)
    >>> results  = detector.detect_dataframe(df)
    >>> results  = detector.detect_stream(log_lines, model_name="lstm")
    """

    def __init__(
        self,
        preprocessor: Preprocessor,
        device:       torch.device = config.DEVICE,
        threshold:    float        = config.CLASSIFICATION_THRESHOLD,
    ):
        self.preprocessor = preprocessor
        self.device       = device
        self.threshold    = threshold
        self.models: Dict[str, nn.Module] = {}

    # ── Model management ──────────────────────────────────────────────────────

    def add_model(self, name: str, model: nn.Module) -> None:
        """Register a trained model under *name*."""
        model.eval()
        model.to(self.device)
        self.models[name] = model

    def load_model(self, model_type: str, checkpoint_path: str) -> None:
        """Load a trained model checkpoint from disk.

        Args:
            model_type      : "lstm" | "autoencoder" | "transformer"
            checkpoint_path : Path to the .pt file saved by Trainer.
        """
        vocab_size = len(self.preprocessor.vocab)
        model = _build_model(model_type, vocab_size)

        state = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
            if model_type == "autoencoder" and "threshold" in state:
                model._reconstruction_threshold = state["threshold"]
        else:
            model.load_state_dict(state)

        model.eval()
        model.to(self.device)
        self.models[model_type] = model
        logger.info("Loaded %s from %s", model_type, checkpoint_path)

    # ── Auto-load from directory ──────────────────────────────────────────────

    @classmethod
    def from_saved(
        cls,
        model_dir:        str,
        preprocessor_path: str,
        device:           torch.device = config.DEVICE,
    ) -> "AnomalyDetector":
        """Create a detector by loading all available model checkpoints."""
        preprocessor = Preprocessor.load(preprocessor_path)
        detector = cls(preprocessor=preprocessor, device=device)

        for model_type in config.MODELS:
            ckpt = os.path.join(model_dir, f"{model_type}_best.pt")
            if os.path.exists(ckpt):
                try:
                    detector.load_model(model_type, ckpt)
                    print(f"  ✓ Loaded {model_type} from {ckpt}")
                except Exception as exc:
                    logger.warning("Could not load %s: %s", model_type, exc)

        return detector

    # ── Core inference ────────────────────────────────────────────────────────

    def _score_batch(
        self,
        X:          torch.Tensor,
        model_name: str,
    ) -> np.ndarray:
        """Return anomaly scores for a batch of sequences.

        Returns
        -------
        scores : (N,) float  — probability / reconstruction error
        """
        model = self.models[model_name]
        model.eval()

        with torch.no_grad():
            X = X.to(self.device)
            if model_name == "autoencoder":
                recon, target_emb, _ = model(X)
                err = torch.nn.functional.mse_loss(
                    recon, target_emb, reduction="none"
                ).mean(dim=(1, 2))
                scores = err.cpu().numpy()
            else:
                scores = model(X).cpu().numpy()

        return scores

    def _threshold_for(self, model_name: str) -> float:
        """Return the appropriate threshold for a given model."""
        if model_name == "autoencoder":
            return self.models["autoencoder"]._reconstruction_threshold
        return self.threshold

    # ── DataFrame-level detection ─────────────────────────────────────────────

    def detect_dataframe(
        self,
        df:         pd.DataFrame,
        model_name: str = "lstm",
        batch_size: int = 64,
    ) -> pd.DataFrame:
        """Run anomaly detection on a structured log DataFrame.

        Adds columns: anomaly_score, is_anomaly_pred, is_suspicious.

        Args:
            df         : DataFrame with at least a 'message' column.
            model_name : Which model to use.
            batch_size : Inference batch size.

        Returns:
            df with detection columns added.
        """
        if model_name not in self.models:
            raise KeyError(f"Model '{model_name}' not loaded. Available: {list(self.models)}")

        # Ensure is_anomaly column exists (set to 0 if not available)
        if "is_anomaly" not in df.columns:
            df = df.copy()
            df["is_anomaly"] = 0

        X, _ = self.preprocessor.transform(df)

        if len(X) == 0:
            df["anomaly_score"]    = 0.0
            df["is_anomaly_pred"]  = 0
            df["is_suspicious"]    = False
            return df

        # Batch inference
        X_tensor = torch.from_numpy(X).long()
        all_scores = []
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i: i + batch_size]
            scores = self._score_batch(batch, model_name)
            all_scores.extend(scores.tolist())

        all_scores = np.array(all_scores)
        th = self._threshold_for(model_name)
        preds = (all_scores >= th).astype(int)

        # Map window scores back to individual log lines
        # A log line is flagged if ANY window containing it is anomalous
        n_lines   = len(df)
        line_scores = np.zeros(n_lines)
        line_counts = np.zeros(n_lines)
        seq_len   = self.preprocessor.sequence_length
        stride    = self.preprocessor.window_stride

        for win_idx, start in enumerate(range(0, n_lines - seq_len + 1, stride)):
            if win_idx >= len(all_scores):
                break
            end = start + seq_len
            line_scores[start:end] = np.maximum(
                line_scores[start:end], all_scores[win_idx]
            )
            line_counts[start:end] += 1

        result_df = df.copy()
        result_df["anomaly_score"]   = line_scores
        result_df["is_anomaly_pred"] = (line_scores >= th).astype(int)
        result_df["is_suspicious"]   = result_df["is_anomaly_pred"] == 1

        return result_df

    # ── Streaming / real-time detection ──────────────────────────────────────

    def detect_stream(
        self,
        log_lines:  List[str],
        model_name: str = "lstm",
    ) -> List[Dict]:
        """Process a list of raw log strings and return per-line results.

        Returns
        -------
        List of dicts, one per log line:
            raw, timestamp, level, component, message,
            anomaly_score, is_anomaly_pred
        """
        df = parse_log_lines(log_lines)
        if df.empty:
            return []

        result_df = self.detect_dataframe(df, model_name=model_name)
        return result_df.to_dict(orient="records")

    # ── Ensemble scoring ──────────────────────────────────────────────────────

    def ensemble_detect(
        self,
        df:         pd.DataFrame,
        batch_size: int = 64,
    ) -> pd.DataFrame:
        """Average anomaly scores across all loaded models.

        Returns df with ensemble_score and ensemble_pred columns.
        """
        if not self.models:
            raise RuntimeError("No models loaded.")

        if "is_anomaly" not in df.columns:
            df = df.copy()
            df["is_anomaly"] = 0

        X, _ = self.preprocessor.transform(df)
        if len(X) == 0:
            return df

        X_tensor   = torch.from_numpy(X).long()
        model_scores: Dict[str, np.ndarray] = {}

        for name in self.models:
            scores = []
            for i in range(0, len(X_tensor), batch_size):
                s = self._score_batch(X_tensor[i: i + batch_size], name)
                scores.extend(s.tolist())
            # Normalise autoencoder scores to [0,1] using sigmoid
            arr = np.array(scores)
            if name == "autoencoder":
                th = self._threshold_for("autoencoder")
                # Scale so that the threshold maps to ~0.5
                arr = 1 / (1 + np.exp(-(arr - th) * 10))
            model_scores[name] = arr

        ensemble = np.mean(list(model_scores.values()), axis=0)

        n_lines = len(df)
        seq_len = self.preprocessor.sequence_length
        stride  = self.preprocessor.window_stride
        line_scores = np.zeros(n_lines)

        for win_idx, start in enumerate(range(0, n_lines - seq_len + 1, stride)):
            if win_idx >= len(ensemble):
                break
            end = start + seq_len
            line_scores[start:end] = np.maximum(line_scores[start:end], ensemble[win_idx])

        result_df = df.copy()
        result_df["ensemble_score"] = line_scores
        result_df["ensemble_pred"]  = (line_scores >= 0.5).astype(int)

        return result_df

    # ── Summary stats ─────────────────────────────────────────────────────────

    @staticmethod
    def summarise(result_df: pd.DataFrame) -> Dict:
        """Return a summary dict of detection results."""
        total     = len(result_df)
        pred_col  = "is_anomaly_pred" if "is_anomaly_pred" in result_df.columns else "ensemble_pred"
        anomalies = int(result_df[pred_col].sum()) if pred_col in result_df.columns else 0
        normals   = total - anomalies

        summary = {
            "total_logs":    total,
            "anomalies":     anomalies,
            "normals":       normals,
            "anomaly_pct":   round(100.0 * anomalies / max(total, 1), 2),
        }

        if "level" in result_df.columns:
            summary["level_distribution"] = result_df["level"].value_counts().to_dict()

        if "component" in result_df.columns and pred_col in result_df.columns:
            anom_df = result_df[result_df[pred_col] == 1]
            if not anom_df.empty:
                summary["top_anomalous_components"] = (
                    anom_df["component"].value_counts().head(5).to_dict()
                )

        return summary
