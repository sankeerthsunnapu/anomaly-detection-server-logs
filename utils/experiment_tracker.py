"""
utils/experiment_tracker.py
────────────────────────────
Thin wrapper around TensorBoard SummaryWriter that also keeps an in-memory
log of every experiment run for easy comparison and JSON export.
"""

import os
import sys
import json
import time
import logging
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """Tracks hyperparameters, metrics, and loss curves for one experiment run.

    Parameters
    ----------
    experiment_name : Human-readable identifier for this run.
    tb_dir          : Root directory for TensorBoard event files.
    results_dir     : Directory for JSON experiment summaries.
    """

    def __init__(
        self,
        experiment_name: str,
        tb_dir:          str = config.TENSORBOARD_DIR,
        results_dir:     str = config.RESULTS_DIR,
    ):
        self.name         = experiment_name
        self.results_dir  = results_dir
        self.start_time   = time.time()

        self._params:  Dict[str, Any]        = {}
        self._metrics: Dict[str, Any]        = {}
        self._history: Dict[str, List[float]] = {}

        # TensorBoard writer
        run_dir = os.path.join(tb_dir, experiment_name)
        os.makedirs(run_dir, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter
            self._writer = SummaryWriter(log_dir=run_dir)
        except (ImportError, Exception):
            self._writer = None
            logger.warning("TensorBoard not available — skipping TB logging.")

        os.makedirs(results_dir, exist_ok=True)

    # ── Hyperparameters ───────────────────────────────────────────────────────

    def log_params(self, params: Dict[str, Any]) -> None:
        """Record hyperparameter values."""
        self._params.update(params)
        if self._writer:
            self._writer.add_hparams(
                hparam_dict={str(k): str(v) for k, v in params.items()},
                metric_dict={},
            )

    # ── Scalar metrics ────────────────────────────────────────────────────────

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a single scalar metric at an optional step."""
        self._metrics[key] = value
        if self._writer:
            self._writer.add_scalar(key, value, global_step=step or 0)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log multiple scalar metrics at once."""
        for k, v in metrics.items():
            self.log_metric(k, v, step=step)

    # ── Loss history ──────────────────────────────────────────────────────────

    def log_history(self, model_name: str, history: Dict[str, List[float]]) -> None:
        """Store a full training history dict and push to TensorBoard."""
        self._history[model_name] = history
        if self._writer:
            for key, values in history.items():
                for step, val in enumerate(values, 1):
                    tag = f"{model_name}/{key}"
                    self._writer.add_scalar(tag, val, global_step=step)

    # ── Comparison table ──────────────────────────────────────────────────────

    def log_comparison(self, comparison: Dict[str, Dict]) -> None:
        """Store a model-comparison dict."""
        self._metrics["model_comparison"] = comparison

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, filename: Optional[str] = None) -> str:
        """Write a JSON summary of this experiment to disk.

        Returns the path of the saved file.
        """
        elapsed = time.time() - self.start_time
        summary = {
            "experiment":  self.name,
            "elapsed_s":   round(elapsed, 2),
            "params":      self._params,
            "metrics":     {k: v for k, v in self._metrics.items()
                            if not isinstance(v, (np.ndarray,))},
        }

        name = filename or f"{self.name.replace(' ', '_')}.json"
        path = os.path.join(self.results_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=str)

        logger.info("Experiment saved: %s", path)
        return path

    def close(self) -> None:
        """Flush and close TensorBoard writer."""
        if self._writer:
            self._writer.flush()
            self._writer.close()

    # ── Report ────────────────────────────────────────────────────────────────

    def report(self) -> str:
        """Return a formatted summary string."""
        lines = [
            f"\n{'='*60}",
            f"  Experiment : {self.name}",
            f"  Duration   : {time.time() - self.start_time:.1f}s",
            "  Parameters:",
        ]
        for k, v in self._params.items():
            lines.append(f"    {k:<25} = {v}")
        lines.append("  Metrics:")
        for k, v in self._metrics.items():
            if isinstance(v, float):
                lines.append(f"    {k:<25} = {v:.4f}")
            elif not isinstance(v, dict):
                lines.append(f"    {k:<25} = {v}")
        lines.append("=" * 60)
        return "\n".join(lines)
