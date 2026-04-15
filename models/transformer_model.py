"""
models/transformer_model.py
────────────────────────────
Transformer-based anomaly detector for log sequences.

Architecture
────────────
  Input   : (batch, seq_len, max_log_tokens)    ← integer token IDs

  1. Token Embedding  + Positional Encoding (per log-line tokens)
  2. Mean-pool tokens → per-line embedding  (batch, seq_len, d_model)
  3. Add sequence-level Positional Encoding
  4. Prepend learnable [CLS] token
  5. N × Transformer Encoder layers (multi-head self-attention + FFN)
  6. Extract [CLS] representation
  7. Classifier head → sigmoid → anomaly probability

Loss   : BCELoss
Output : (batch,)  probability in [0, 1]
"""

import os
import sys
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─── Positional Encoding ──────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)               # (max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)                              # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to *x* in-place.

        Args:
            x : (batch, seq_len, d_model)
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ─── Transformer Anomaly Detector ─────────────────────────────────────────────

class TransformerAnomalyDetector(nn.Module):
    """Transformer encoder for log-sequence anomaly detection.

    Parameters
    ----------
    vocab_size         : Vocabulary size.
    embedding_dim      : Token embedding / d_model dimension.
    num_heads          : Number of attention heads (must divide embedding_dim).
    ff_dim             : Feed-forward inner dimension.
    num_layers         : Number of transformer encoder layers.
    dropout            : Dropout rate.
    pad_idx            : Padding token index.
    max_seq_len        : Maximum log-sequence length (for positional encoding).
    max_tok_len        : Maximum tokens per log line.
    """

    def __init__(
        self,
        vocab_size:    int   = config.VOCAB_SIZE,
        embedding_dim: int   = config.EMBEDDING_DIM,
        num_heads:     int   = config.NUM_HEADS,
        ff_dim:        int   = config.FF_DIM,
        num_layers:    int   = config.TRANSFORMER_LAYERS,
        dropout:       float = config.DROPOUT,
        pad_idx:       int   = config.PAD_IDX,
        max_seq_len:   int   = config.SEQUENCE_LENGTH + 1,  # +1 for CLS
        max_tok_len:   int   = config.MAX_LOG_TOKENS,
    ):
        super().__init__()
        assert embedding_dim % num_heads == 0, (
            f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.embedding_dim = embedding_dim
        self.max_tok_len   = max_tok_len

        # ── Token embedding ───────────────────────────────────────────────────
        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_idx
        )
        self.token_pos_enc = PositionalEncoding(
            embedding_dim, max_len=max_tok_len, dropout=dropout
        )

        # ── Per-line projection after mean-pooling ────────────────────────────
        self.line_proj = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

        # ── [CLS] learnable token ─────────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # ── Sequence-level positional encoding ───────────────────────────────
        self.seq_pos_enc = PositionalEncoding(
            embedding_dim, max_len=max_seq_len, dropout=dropout
        )

        # ── Transformer encoder ───────────────────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,          # Pre-LayerNorm (more stable training)
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim),
            enable_nested_tensor=False,   # required when norm_first=True
        )

        # ── Classifier head ───────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    # ─────────────────────────────────────────────────────────────────────────

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _embed_lines(self, x: torch.Tensor) -> torch.Tensor:
        """Embed tokens and pool to per-line vectors.

        Args:
            x : (batch, seq_len, max_log_tokens)  long

        Returns:
            line_emb : (batch, seq_len, embedding_dim)  float
        """
        batch, seq_len, max_tok = x.shape
        x_flat = x.view(batch * seq_len, max_tok)              # (B*S, T)

        tok_emb = self.token_embedding(x_flat)                 # (B*S, T, E)
        tok_emb = self.token_pos_enc(tok_emb)

        # Masked mean-pool (exclude padding tokens)
        mask = (x_flat != 0).unsqueeze(-1).float()             # (B*S, T, 1)
        tok_sum = (tok_emb * mask).sum(dim=1)                  # (B*S, E)
        tok_cnt = mask.sum(dim=1).clamp(min=1)
        pooled  = tok_sum / tok_cnt                            # (B*S, E)

        line_emb = self.line_proj(pooled)                      # (B*S, E)
        return line_emb.view(batch, seq_len, self.embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x : (batch, seq_len, max_log_tokens)  long

        Returns:
            prob : (batch,)  anomaly probability in [0, 1]
        """
        batch = x.size(0)

        # 1. Per-line embeddings
        line_emb = self._embed_lines(x)                        # (B, S, E)

        # 2. Prepend [CLS] token
        cls = self.cls_token.expand(batch, -1, -1)             # (B, 1, E)
        seq = torch.cat([cls, line_emb], dim=1)                # (B, S+1, E)

        # 3. Sequence-level positional encoding
        seq = self.seq_pos_enc(seq)                            # (B, S+1, E)

        # 4. Transformer encoder
        enc = self.transformer_encoder(seq)                    # (B, S+1, E)

        # 5. Take [CLS] representation
        cls_repr = enc[:, 0, :]                                # (B, E)

        # 6. Classify
        prob = self.classifier(cls_repr).squeeze(-1)           # (B,)
        return prob

    def get_attention_weights(self, x: torch.Tensor):
        """Return attention weights from the first transformer layer
        (useful for visualising which log lines the model attends to).

        NOTE: Requires PyTorch ≥ 2.0 for reliable weight extraction.
        """
        self.eval()
        with torch.no_grad():
            batch = x.size(0)
            line_emb = self._embed_lines(x)
            cls = self.cls_token.expand(batch, -1, -1)
            seq = torch.cat([cls, line_emb], dim=1)
            seq = self.seq_pos_enc(seq)

            # Pass through first layer manually to get weights
            layer = self.transformer_encoder.layers[0]
            # Use built-in multi-head attention
            _, attn = layer.self_attn(seq, seq, seq, need_weights=True, average_attn_weights=True)
        return attn  # (B, S+1, S+1)
