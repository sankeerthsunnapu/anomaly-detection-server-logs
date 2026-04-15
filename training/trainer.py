"""
training/trainer.py
────────────────────
Training loops for all three model types.

Classes
-------
  Trainer              — supervised binary-classification trainer
                         (LSTM, Transformer)
  AutoencoderTrainer   — unsupervised reconstruction trainer
                         (LSTMAutoencoder)

Both classes implement:
  • fit(train_loader, val_loader) → history dict
  • Early stopping (patience-based on val loss)
  • Gradient clipping
  • TensorBoard logging
  • Model checkpoint (best val-loss)
"""

import os
import sys
import time
import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False
    class SummaryWriter:  # no-op stub
        def __init__(self, *a, **kw): pass
        def add_scalars(self, *a, **kw): pass
        def add_scalar(self, *a, **kw): pass
        def add_hparams(self, *a, **kw): pass
        def flush(self): pass
        def close(self): pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _move(batch, device: torch.device):
    if isinstance(batch, (list, tuple)):
        return [b.to(device) if isinstance(b, torch.Tensor) else b for b in batch]
    return batch.to(device)


# ─── Supervised Trainer ───────────────────────────────────────────────────────

class Trainer:
    """Generic supervised trainer for binary anomaly classification.

    Parameters
    ----------
    model        : PyTorch model whose forward() returns (batch,) probs.
    model_name   : Identifier string used for checkpoint filenames.
    device       : Target compute device.
    lr           : Learning rate.
    weight_decay : L2 regularisation coefficient.
    clip_grad    : Max gradient norm (0 = disabled).
    patience     : Early-stopping patience (val-loss epochs).
    tb_dir       : TensorBoard run directory.
    """

    def __init__(
        self,
        model:        nn.Module,
        model_name:   str,
        device:       torch.device  = config.DEVICE,
        lr:           float         = config.LEARNING_RATE,
        weight_decay: float         = config.WEIGHT_DECAY,
        clip_grad:    float         = config.CLIP_GRAD,
        patience:     int           = config.PATIENCE,
        tb_dir:       str           = config.TENSORBOARD_DIR,
        model_dir:    str           = config.MODEL_DIR,
    ):
        self.model       = model.to(device)
        self.model_name  = model_name
        self.device      = device
        self.clip_grad   = clip_grad
        self.patience    = patience
        self.model_dir   = model_dir

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3
        )
        self.criterion = nn.BCELoss()

        os.makedirs(tb_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=os.path.join(tb_dir, model_name))

        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "train_acc":  [], "val_acc":  [],
        }

    # ── One epoch ─────────────────────────────────────────────────────────────

    def _train_epoch(self, loader: DataLoader) -> tuple:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for batch in loader:
            X, y = _move(batch, self.device)

            self.optimizer.zero_grad()
            probs = self.model(X)                   # (B,)
            loss  = self.criterion(probs, y)
            loss.backward()

            if self.clip_grad > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)

            self.optimizer.step()

            total_loss += loss.item() * len(y)
            preds = (probs >= 0.5).long()
            correct += (preds == y.long()).sum().item()
            total   += len(y)

        return total_loss / total, correct / total

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> tuple:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        for batch in loader:
            X, y = _move(batch, self.device)
            probs = self.model(X)
            loss  = self.criterion(probs, y)

            total_loss += loss.item() * len(y)
            preds = (probs >= 0.5).long()
            correct += (preds == y.long()).sum().item()
            total   += len(y)

        return total_loss / total, correct / total

    # ── Full training loop ────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        num_epochs:   int = config.NUM_EPOCHS,
    ) -> Dict[str, List[float]]:
        """Train for *num_epochs* with early stopping.

        Returns
        -------
        history : dict with keys train_loss, val_loss, train_acc, val_acc
        """
        best_val_loss  = float("inf")
        patience_count = 0
        best_ckpt_path = os.path.join(self.model_dir, f"{self.model_name}_best.pt")

        logger.info("Starting training: %s  device=%s", self.model_name, self.device)

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()

            tr_loss, tr_acc = self._train_epoch(train_loader)
            vl_loss, vl_acc = self._eval_epoch(val_loader)

            self.scheduler.step(vl_loss)

            # Record history
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(vl_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_acc"].append(vl_acc)

            # TensorBoard
            self.writer.add_scalars(
                "Loss",  {"train": tr_loss, "val": vl_loss}, epoch
            )
            self.writer.add_scalars(
                "Accuracy", {"train": tr_acc, "val": vl_acc}, epoch
            )
            self.writer.add_scalar(
                "LR",
                self.optimizer.param_groups[0]["lr"], epoch
            )

            elapsed = time.time() - t0
            logger.info(
                "Epoch %3d/%d  tr_loss=%.4f  vl_loss=%.4f  "
                "tr_acc=%.3f  vl_acc=%.3f  lr=%.2e  %.1fs",
                epoch, num_epochs, tr_loss, vl_loss,
                tr_acc, vl_acc,
                self.optimizer.param_groups[0]["lr"], elapsed,
            )
            print(
                f"[{self.model_name}] Epoch {epoch:3d}/{num_epochs} | "
                f"Loss: {tr_loss:.4f}/{vl_loss:.4f} | "
                f"Acc: {tr_acc:.3f}/{vl_acc:.3f} | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.2e} | "
                f"{elapsed:.1f}s"
            )

            # Checkpointing
            if vl_loss < best_val_loss:
                best_val_loss  = vl_loss
                patience_count = 0
                self.save(best_ckpt_path)
                logger.info("  -> New best checkpoint saved (val_loss=%.4f)", vl_loss)
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    print(f"  -> Early stopping triggered at epoch {epoch}")
                    break

        # Load best model weights
        if os.path.exists(best_ckpt_path):
            self.load(best_ckpt_path)

        self.writer.close()
        return self.history

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save model state dict to *path*."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        """Load model state dict from *path*."""
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state)


# ─── Autoencoder Trainer ──────────────────────────────────────────────────────

class AutoencoderTrainer:
    """Unsupervised reconstruction trainer for LSTMAutoencoder.

    Trained ONLY on normal sequences (the DataLoader must supply normal-only
    batches, e.g. via NormalOnlyDataset).

    After training, :meth:`calibrate_threshold` should be called on a
    held-out set of normal sequences to determine the anomaly threshold.
    """

    def __init__(
        self,
        model:        nn.Module,
        model_name:   str   = "autoencoder",
        device:       torch.device  = config.DEVICE,
        lr:           float         = config.LEARNING_RATE,
        weight_decay: float         = config.WEIGHT_DECAY,
        clip_grad:    float         = config.CLIP_GRAD,
        patience:     int           = config.PATIENCE,
        tb_dir:       str           = config.TENSORBOARD_DIR,
        model_dir:    str           = config.MODEL_DIR,
        threshold_percentile: int   = config.ANOMALY_THRESHOLD_PERCENTILE,
    ):
        self.model        = model.to(device)
        self.model_name   = model_name
        self.device       = device
        self.clip_grad    = clip_grad
        self.patience     = patience
        self.model_dir    = model_dir
        self.threshold_pct = threshold_percentile

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3
        )
        self.criterion = nn.MSELoss()

        os.makedirs(tb_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=os.path.join(tb_dir, model_name))

        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": []
        }

    # ── Autoencoder training / eval epoch (normal-only) ───────────────────────

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss, total = 0.0, 0

        for batch in loader:
            # NormalOnlyDataset yields just X (no label)
            X = batch.to(self.device) if isinstance(batch, torch.Tensor) else batch[0].to(self.device)

            self.optimizer.zero_grad()
            recon, target_emb, _ = self.model(X)
            loss = self.criterion(recon, target_emb)
            loss.backward()

            if self.clip_grad > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)

            self.optimizer.step()
            total_loss += loss.item() * len(X)
            total      += len(X)

        return total_loss / max(total, 1)

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss, total = 0.0, 0

        for batch in loader:
            X = batch.to(self.device) if isinstance(batch, torch.Tensor) else batch[0].to(self.device)
            recon, target_emb, _ = self.model(X)
            loss = self.criterion(recon, target_emb)
            total_loss += loss.item() * len(X)
            total      += len(X)

        return total_loss / max(total, 1)

    # ── Full training loop ────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        num_epochs:   int = config.NUM_EPOCHS,
    ) -> Dict[str, List[float]]:
        best_val_loss  = float("inf")
        patience_count = 0
        best_ckpt_path = os.path.join(self.model_dir, f"{self.model_name}_best.pt")

        logger.info("AutoencoderTrainer: %s  device=%s", self.model_name, self.device)

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()

            tr_loss = self._train_epoch(train_loader)
            vl_loss = self._eval_epoch(val_loader)

            self.scheduler.step(vl_loss)
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(vl_loss)

            self.writer.add_scalars("Loss", {"train": tr_loss, "val": vl_loss}, epoch)

            elapsed = time.time() - t0
            logger.info(
                "Epoch %3d/%d  tr_loss=%.6f  vl_loss=%.6f  %.1fs",
                epoch, num_epochs, tr_loss, vl_loss, elapsed
            )
            print(
                f"[{self.model_name}] Epoch {epoch:3d}/{num_epochs} | "
                f"Loss: {tr_loss:.6f}/{vl_loss:.6f} | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.2e} | "
                f"{elapsed:.1f}s"
            )

            if vl_loss < best_val_loss:
                best_val_loss  = vl_loss
                patience_count = 0
                self.save(best_ckpt_path)
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    print(f"  -> Early stopping at epoch {epoch}")
                    break

        if os.path.exists(best_ckpt_path):
            self.load(best_ckpt_path)

        self.writer.close()
        return self.history

    # ── Threshold calibration ─────────────────────────────────────────────────

    @torch.no_grad()
    def calibrate_threshold(self, normal_loader: DataLoader) -> float:
        """Compute reconstruction errors on normal data and set threshold
        at *threshold_pct* percentile.

        Returns
        -------
        threshold : float
        """
        import numpy as np

        self.model.eval()
        errors = []

        for batch in normal_loader:
            X = batch.to(self.device) if isinstance(batch, torch.Tensor) else batch[0].to(self.device)
            recon, target_emb, _ = self.model(X)
            err = F.mse_loss(recon, target_emb, reduction="none")
            err = err.mean(dim=(1, 2))                      # (B,)
            errors.extend(err.cpu().numpy().tolist())

        threshold = float(np.percentile(errors, self.threshold_pct))
        self.model.set_threshold(threshold)
        logger.info(
            "Autoencoder threshold set to %.6f (%d-th percentile)",
            threshold, self.threshold_pct
        )
        return threshold

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "threshold":  self.model._reconstruction_threshold,
            },
            path,
        )

    def load(self, path: str) -> None:
        data = torch.load(path, map_location=self.device)
        if isinstance(data, dict) and "state_dict" in data:
            self.model.load_state_dict(data["state_dict"])
            self.model._reconstruction_threshold = data.get("threshold", 0.0)
        else:
            self.model.load_state_dict(data)
