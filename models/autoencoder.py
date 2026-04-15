"""
models/autoencoder.py
─────────────────────
LSTM Autoencoder for unsupervised anomaly detection.

Training strategy
─────────────────
  • Trained ONLY on normal log sequences.
  • Loss    : MSE between original embeddings and reconstructed embeddings.
  • At test : sequences with reconstruction error > learned threshold
              are flagged as anomalous.

Architecture
────────────
  Input   : (batch, seq_len, max_log_tokens)    ← integer token IDs

  Encoder : Embedding  → mean-pool over tokens → per-line embedding
            LSTM over sequence → last hidden state h (latent vector)

  Decoder : Repeat h for seq_len steps
            LSTM decoder → per-step output
            Linear projection → reconstructed embedding

  Loss    : MSE(original_embeddings, reconstructed_embeddings)

  Anomaly : reconstruction_error > threshold
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class LSTMAutoencoder(nn.Module):
    """LSTM-based sequence autoencoder for anomaly detection.

    Parameters
    ----------
    vocab_size    : Total vocabulary size.
    embedding_dim : Token embedding dimension.
    hidden_dim    : LSTM hidden state / encoder output dimension.
    latent_dim    : Dimension of the compressed latent code.
    num_layers    : Number of LSTM layers in encoder and decoder.
    dropout       : Dropout applied between LSTM layers.
    pad_idx       : Padding token index.
    """

    def __init__(
        self,
        vocab_size:    int   = config.VOCAB_SIZE,
        embedding_dim: int   = config.EMBEDDING_DIM,
        hidden_dim:    int   = config.HIDDEN_DIM,
        latent_dim:    int   = config.LATENT_DIM,
        num_layers:    int   = config.NUM_LAYERS,
        dropout:       float = config.DROPOUT,
        pad_idx:       int   = config.PAD_IDX,
    ):
        super().__init__()
        self.hidden_dim    = hidden_dim
        self.latent_dim    = latent_dim
        self.num_layers    = num_layers
        self.embedding_dim = embedding_dim

        # ── Shared token embedding ────────────────────────────────────────────
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_idx
        )

        # ── Line summariser (mean-pool + linear) ──────────────────────────────
        self.line_proj = nn.Linear(embedding_dim, hidden_dim)

        # ── Encoder LSTM ──────────────────────────────────────────────────────
        self.encoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ── Latent bottleneck ─────────────────────────────────────────────────
        self.to_latent   = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)

        # ── Decoder LSTM ──────────────────────────────────────────────────────
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ── Output projection (reconstruct per-line embedding) ────────────────
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

        self._reconstruction_threshold: float = 0.0  # set after training

        self._init_weights()

    # ─────────────────────────────────────────────────────────────────────────

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)

    def _embed_lines(self, x: torch.Tensor) -> torch.Tensor:
        """Convert token IDs to per-line embedding vectors.

        Args:
            x : (batch, seq_len, max_log_tokens)  long

        Returns:
            line_emb : (batch, seq_len, hidden_dim)  float
        """
        batch, seq_len, max_tok = x.shape
        x_flat = x.view(batch * seq_len, max_tok)           # (B*S, T)
        tok_emb = self.embedding(x_flat)                    # (B*S, T, E)

        # Mean-pool over non-padding tokens
        mask = (x_flat != 0).unsqueeze(-1).float()          # (B*S, T, 1)
        tok_sum = (tok_emb * mask).sum(dim=1)               # (B*S, E)
        tok_cnt = mask.sum(dim=1).clamp(min=1)              # (B*S, 1)
        line_emb_flat = tok_sum / tok_cnt                   # (B*S, E)

        line_emb = F.relu(self.line_proj(line_emb_flat))    # (B*S, H)
        return line_emb.view(batch, seq_len, self.hidden_dim)

    # ── Encode ────────────────────────────────────────────────────────────────

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of log sequences to latent vectors.

        Returns:
            z : (batch, latent_dim)
        """
        line_emb = self._embed_lines(x)                     # (B, S, H)
        _, (h_n, _) = self.encoder_lstm(line_emb)           # h_n: (L, B, H)
        h_top = h_n[-1]                                     # (B, H)
        z = self.to_latent(h_top)                           # (B, latent_dim)
        return z

    # ── Decode ────────────────────────────────────────────────────────────────

    def decode(
        self, z: torch.Tensor, seq_len: int
    ) -> torch.Tensor:
        """Reconstruct a sequence of line embeddings from latent code *z*.

        Returns:
            recon : (batch, seq_len, hidden_dim)
        """
        h0 = self.from_latent(z)                            # (B, H)
        # Initialise decoder hidden state from latent
        h0 = h0.unsqueeze(0).repeat(self.num_layers, 1, 1)  # (L, B, H)
        c0 = torch.zeros_like(h0)

        # Decoder input: repeat latent projection at every timestep
        dec_input = self.from_latent(z).unsqueeze(1).repeat(1, seq_len, 1)  # (B, S, H)
        dec_out, _ = self.decoder_lstm(dec_input, (h0, c0))                  # (B, S, H)
        recon = self.output_proj(dec_out)                                    # (B, S, H)
        return recon

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self, x: torch.Tensor
    ):
        """Full encode → decode pass.

        Returns
        -------
        recon      : (batch, seq_len, hidden_dim)  reconstructed embeddings
        target_emb : (batch, seq_len, hidden_dim)  original embeddings
        z          : (batch, latent_dim)           latent codes
        """
        target_emb = self._embed_lines(x)                   # (B, S, H) — target
        z = self.encode(x)
        recon = self.decode(z, seq_len=x.size(1))
        return recon, target_emb, z

    # ── Reconstruction error (anomaly score) ──────────────────────────────────

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-sample MSE reconstruction error.

        Args:
            x : (batch, seq_len, max_log_tokens)

        Returns:
            error : (batch,)  float
        """
        self.eval()
        with torch.no_grad():
            recon, target_emb, _ = self(x)
            error = F.mse_loss(recon, target_emb, reduction="none")  # (B, S, H)
            error = error.mean(dim=(1, 2))                            # (B,)
        return error

    # ── Threshold management ──────────────────────────────────────────────────

    def set_threshold(self, threshold: float) -> None:
        """Store the anomaly threshold determined from normal training data."""
        self._reconstruction_threshold = threshold

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Binary predictions: 1 = anomaly, 0 = normal.

        Requires threshold to be set via :meth:`set_threshold` first.
        """
        error = self.reconstruction_error(x)
        return (error > self._reconstruction_threshold).long()
