"""
data/preprocessor.py
────────────────────
Converts structured log DataFrames into tokenised, padded integer
sequences ready for PyTorch models.

Pipeline
--------
1. build_vocabulary(df)  → saves vocab to disk, returns Preprocessor
2. preprocess(df)        → tokenises + builds sliding-window sequences
3. fit_transform / transform   (sklearn-style convenience wrappers)

Vocabulary special tokens
--------------------------
  0 → <PAD>
  1 → <UNK>
  2 → <BOS>
  3 → <EOS>
"""

import re
import os
import json
import pickle
from collections import Counter
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ─── Constants ────────────────────────────────────────────────────────────────
SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
_SPECIAL_OFFSET = len(SPECIAL_TOKENS)   # regular tokens start at index 4

# Simple tokeniser: split on whitespace + common delimiters, lowercase
_TOK_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenise(text: str) -> List[str]:
    """Lowercase word-level tokenisation."""
    return _TOK_RE.findall(text.lower())


class Preprocessor:
    """Builds vocabulary and converts log DataFrames to numpy arrays.

    Attributes
    ----------
    vocab       : word → int mapping (includes special tokens)
    inv_vocab   : int → word
    vocab_size  : total size (including specials)
    """

    def __init__(
        self,
        vocab_size: int = config.VOCAB_SIZE,
        max_log_tokens: int = config.MAX_LOG_TOKENS,
        sequence_length: int = config.SEQUENCE_LENGTH,
        window_stride: int = config.WINDOW_STRIDE,
        pad_idx: int = config.PAD_IDX,
        unk_idx: int = config.UNK_IDX,
    ):
        self.vocab_size      = vocab_size
        self.max_log_tokens  = max_log_tokens
        self.sequence_length = sequence_length
        self.window_stride   = window_stride
        self.pad_idx         = pad_idx
        self.unk_idx         = unk_idx

        self.vocab: Dict[str, int] = {}
        self.inv_vocab: Dict[int, str] = {}
        self._fitted = False

    # ── Vocabulary ────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        """Build vocabulary from the 'message' column of *df*."""
        counter: Counter = Counter()
        for msg in df["message"].dropna().astype(str):
            counter.update(_tokenise(msg))

        # Start with special tokens then most-common words
        self.vocab = dict(SPECIAL_TOKENS)
        for word, _ in counter.most_common(self.vocab_size - _SPECIAL_OFFSET):
            if word not in self.vocab:
                self.vocab[word] = len(self.vocab)

        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self._fitted = True
        return self

    def _encode_message(self, message: str) -> List[int]:
        """Tokenise and convert a single log message to a padded int list."""
        tokens = _tokenise(str(message))
        ids = [self.vocab.get(t, self.unk_idx) for t in tokens]
        # Truncate
        ids = ids[: self.max_log_tokens]
        # Pad
        ids += [self.pad_idx] * (self.max_log_tokens - len(ids))
        return ids

    # ── Sequence creation ─────────────────────────────────────────────────────

    def transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert DataFrame to sliding-window sequences.

        Returns
        -------
        X : np.ndarray  shape (N, sequence_length, max_log_tokens)  int32
        y : np.ndarray  shape (N,)                                   int32
            Label = 1 if *any* log in the window is anomalous.
        """
        if not self._fitted:
            raise RuntimeError("Call .fit() before .transform()")

        messages   = df["message"].fillna("").astype(str).tolist()
        labels_raw = df["is_anomaly"].fillna(0).astype(int).tolist()

        # Encode every log line
        encoded = [self._encode_message(m) for m in messages]  # list of lists

        n = len(encoded)
        X_list, y_list = [], []

        for start in range(0, n - self.sequence_length + 1, self.window_stride):
            end = start + self.sequence_length
            window_X = encoded[start:end]            # (seq_len, max_log_tokens)
            window_y = max(labels_raw[start:end])    # 1 if any anomaly present
            X_list.append(window_X)
            y_list.append(window_y)

        if not X_list:
            return np.empty((0, self.sequence_length, self.max_log_tokens), dtype=np.int32), \
                   np.empty((0,), dtype=np.int32)

        X = np.array(X_list, dtype=np.int32)
        y = np.array(y_list, dtype=np.int32)
        return X, y

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit vocabulary then transform — convenience wrapper."""
        self.fit(df)
        return self.transform(df)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save the fitted preprocessor to *path* (pickle)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str) -> "Preprocessor":
        """Load a previously saved Preprocessor from *path*."""
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, Preprocessor):
            raise TypeError("File does not contain a Preprocessor object.")
        return obj

    def save_vocab(self, path: str) -> None:
        """Export vocabulary as a human-readable JSON file."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.vocab, fh, indent=2)

    # ── Representation ────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        status = f"vocab_size={len(self.vocab)}" if self._fitted else "not fitted"
        return (
            f"Preprocessor({status}, "
            f"seq_len={self.sequence_length}, "
            f"max_log_tokens={self.max_log_tokens})"
        )
