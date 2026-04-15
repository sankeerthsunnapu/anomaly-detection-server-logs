"""
data/dataset.py
───────────────
PyTorch Dataset and DataLoader factories for log-sequence anomaly detection.

Three dataset variants are exposed:
  • LogSequenceDataset      – supervised (X, y) for LSTM / Transformer
  • NormalOnlyDataset       – only normal sequences, for autoencoder training
  • StreamingLogDataset     – iterator over individual log lines (simulation)
"""

import os
import sys
from typing import Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─── Supervised Dataset ───────────────────────────────────────────────────────

class LogSequenceDataset(Dataset):
    """Wraps (X, y) numpy arrays for supervised anomaly detection.

    X shape : (N, sequence_length, max_log_tokens)  int32
    y shape : (N,)                                   int32  {0, 1}
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        assert len(X) == len(y), "X and y must have the same number of samples"
        self.X = torch.from_numpy(X).long()   # (N, seq_len, max_log_tokens)
        self.y = torch.from_numpy(y).float()  # (N,)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]

    @property
    def num_anomalies(self) -> int:
        return int(self.y.sum().item())

    @property
    def num_normal(self) -> int:
        return len(self) - self.num_anomalies


# ─── Autoencoder Dataset (normal-only during training) ────────────────────────

class NormalOnlyDataset(Dataset):
    """Contains only normal (is_anomaly=0) sequences.

    Used to train the autoencoder in an unsupervised manner.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        normal_mask = y == 0
        self.X = torch.from_numpy(X[normal_mask]).long()

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.X[idx]


# ─── Streaming / Simulation Dataset ──────────────────────────────────────────

class StreamingLogDataset(Dataset):
    """Yields individual log sequences one at a time (for simulation).

    X shape per item : (sequence_length, max_log_tokens)
    y shape per item : scalar float
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).long()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# ─── DataLoader factory ───────────────────────────────────────────────────────

def build_dataloaders(
    X: np.ndarray,
    y: np.ndarray,
    train_split: float = config.TRAIN_SPLIT,
    val_split:   float = config.VAL_SPLIT,
    batch_size:  int   = config.BATCH_SIZE,
    seed:        int   = config.SEED,
    for_autoencoder: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Split arrays into train / val / test DataLoaders.

    Args:
        X               : Sequence array (N, seq_len, max_log_tokens).
        y               : Label array (N,).
        train_split     : Fraction of data used for training.
        val_split       : Fraction for validation.
        batch_size      : Mini-batch size.
        seed            : RNG seed for reproducible splits.
        for_autoencoder : If True, the training DataLoader contains only
                          normal sequences (for reconstruction training).

    Returns:
        (train_loader, val_loader, test_loader)
    """
    n = len(y)
    n_train = int(n * train_split)
    n_val   = int(n * val_split)
    n_test  = n - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    full_dataset = LogSequenceDataset(X, y)

    train_ds, val_ds, test_ds = random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator
    )

    # For autoencoder training: replace train split with normal-only sequences
    if for_autoencoder:
        train_indices = list(train_ds.indices)
        X_train = X[train_indices]
        y_train = y[train_indices]
        train_loader = DataLoader(
            NormalOnlyDataset(X_train, y_train),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, test_loader
