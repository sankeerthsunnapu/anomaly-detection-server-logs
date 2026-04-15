"""
models/lstm_model.py
────────────────────
Hierarchical LSTM anomaly detector.

Architecture
────────────
  Input  : (batch, seq_len, max_log_tokens)   ← integer token IDs

  ┌─ Line encoder (applied to each log line independently) ──────────────────┐
  │  Embedding → Bi-LSTM → concat last forward+backward hidden → line_repr   │
  └──────────────────────────────────────────────────────────────────────────┘
  ┌─ Sequence LSTM ──────────────────────────────────────────────────────────┐
  │  (batch, seq_len, hidden_dim) → LSTM → last hidden state                 │
  └──────────────────────────────────────────────────────────────────────────┘
  ┌─ Classifier head ─────────────────────────────────────────────────────────┐
  │  Linear → ReLU → Dropout → Linear → Sigmoid → anomaly_prob               │
  └───────────────────────────────────────────────────────────────────────────┘

Output : (batch,)  probability in [0, 1]
Loss   : BCELoss   (binary cross-entropy)
"""

import os
import sys
import math

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class LSTMAnomalyDetector(nn.Module):
    """Hierarchical bidirectional LSTM for log-sequence anomaly detection.

    Parameters
    ----------
    vocab_size    : Vocabulary size (including special tokens).
    embedding_dim : Token embedding dimension.
    hidden_dim    : LSTM hidden state size.
    num_layers    : Number of stacked LSTM layers for the sequence encoder.
    dropout       : Dropout probability applied to non-recurrent connections.
    pad_idx       : Index of the <PAD> token (excluded from gradient updates).
    """

    def __init__(
        self,
        vocab_size:    int   = config.VOCAB_SIZE,
        embedding_dim: int   = config.EMBEDDING_DIM,
        hidden_dim:    int   = config.HIDDEN_DIM,
        num_layers:    int   = config.NUM_LAYERS,
        dropout:       float = config.DROPOUT,
        pad_idx:       int   = config.PAD_IDX,
    ):
        super().__init__()
        self.hidden_dim    = hidden_dim
        self.num_layers    = num_layers

        # ── Token embedding ───────────────────────────────────────────────────
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_idx
        )

        # ── Per-line bidirectional LSTM ───────────────────────────────────────
        self.line_lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # ── Sequence-level LSTM ───────────────────────────────────────────────
        self.seq_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ── Attention over LSTM output ────────────────────────────────────────
        self.attention = nn.Linear(hidden_dim, 1)

        # ── Classifier head ───────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier-uniform init for linear layers; orthogonal for LSTM weights."""
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)
            elif "embedding" in name:
                nn.init.uniform_(param.data, -0.05, 0.05)

    def _encode_lines(self, x: torch.Tensor) -> torch.Tensor:
        """Encode each log line into a single vector.

        Args:
            x : (batch, seq_len, max_log_tokens)  long

        Returns:
            line_repr : (batch, seq_len, hidden_dim)  float
        """
        batch, seq_len, max_log_tok = x.shape
        x_flat = x.view(batch * seq_len, max_log_tok)   # merge batch + seq

        emb = self.embedding(x_flat)                    # (B*S, max_tok, emb)
        _, (hidden, _) = self.line_lstm(emb)            # hidden: (2, B*S, H/2)

        # Concatenate bidirectional last hidden states
        line_repr = torch.cat([hidden[-2], hidden[-1]], dim=-1)  # (B*S, H)
        return line_repr.view(batch, seq_len, self.hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x : (batch, seq_len, max_log_tokens)  long

        Returns:
            prob : (batch,)  anomaly probability in [0, 1]
        """
        # 1. Encode each log line
        line_repr = self._encode_lines(x)           # (B, S, H)

        # 2. Contextualise across the sequence
        lstm_out, (hidden, _) = self.seq_lstm(line_repr)  # lstm_out: (B, S, H)

        # 3. Soft attention over timesteps
        attn_scores = self.attention(lstm_out)      # (B, S, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)   # (B, S, 1)
        context = (attn_weights * lstm_out).sum(dim=1)     # (B, H)

        # 4. Classify
        prob = self.classifier(context).squeeze(-1)        # (B,)
        return prob

    def get_line_encodings(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-line encodings (for interpretability / visualisation)."""
        return self._encode_lines(x)
