"""
config.py
─────────
Central configuration for the Real-Time Anomaly Detection project.
All hyperparameters, paths, and toggles live here so every module can
import a single source of truth.
"""

import os
import torch
import random
import numpy as np

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Pin all random sources so experiments are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data_files")       # generated / uploaded log files
MODEL_DIR       = os.path.join(BASE_DIR, "saved_models")     # serialised model checkpoints
RESULTS_DIR     = os.path.join(BASE_DIR, "results")          # plots, metrics JSON
TENSORBOARD_DIR = os.path.join(BASE_DIR, "runs")             # TensorBoard event files

for _d in [DATA_DIR, MODEL_DIR, RESULTS_DIR, TENSORBOARD_DIR]:
    os.makedirs(_d, exist_ok=True)

# ─── Synthetic Data Generation ────────────────────────────────────────────────
NUM_NORMAL_LOGS  = 8_000
NUM_ANOMALY_LOGS = 800      # ~9 % of total — realistic imbalance
ANOMALY_RATIO    = NUM_ANOMALY_LOGS / (NUM_NORMAL_LOGS + NUM_ANOMALY_LOGS)

# ─── Preprocessing ────────────────────────────────────────────────────────────
SEQUENCE_LENGTH  = 20       # sliding-window length (log lines)
MAX_LOG_TOKENS   = 30       # max tokens kept per log line (pad/truncate)
VOCAB_SIZE       = 3_000    # vocabulary cap (top-N by frequency)
PAD_IDX          = 0        # padding token index
UNK_IDX          = 1        # unknown token index
WINDOW_STRIDE    = 5        # sliding-window step size

# ─── Model Architecture ───────────────────────────────────────────────────────
EMBEDDING_DIM    = 64
HIDDEN_DIM       = 128
NUM_LAYERS       = 2
DROPOUT          = 0.3

# Transformer specifics
NUM_HEADS        = 4        # must divide EMBEDDING_DIM
FF_DIM           = 256      # feed-forward inner dimension
TRANSFORMER_LAYERS = 2

# Autoencoder specifics
LATENT_DIM       = 64

# ─── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE       = 64
LEARNING_RATE    = 1e-3
NUM_EPOCHS       = 30
WEIGHT_DECAY     = 1e-5
CLIP_GRAD        = 1.0
PATIENCE         = 7        # early-stopping patience (val-loss epochs)
TRAIN_SPLIT      = 0.70
VAL_SPLIT        = 0.15
TEST_SPLIT       = 0.15     # remainder implicitly guaranteed to sum to 1

# ─── Anomaly Detection ────────────────────────────────────────────────────────
ANOMALY_THRESHOLD_PERCENTILE  = 95   # reconstruction-error percentile (autoencoder)
CLASSIFICATION_THRESHOLD       = 0.5  # sigmoid cut-off for LSTM / Transformer

# ─── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Models to train ──────────────────────────────────────────────────────────
MODELS = ["lstm", "autoencoder", "transformer"]

# ─── Hyperparameter search space (used by train.py --tune) ───────────────────
HYPERPARAM_SPACE = {
    "learning_rate": [1e-4, 5e-4, 1e-3],
    "hidden_dim":    [64, 128, 256],
    "num_layers":    [1, 2, 3],
    "dropout":       [0.2, 0.3, 0.4],
    "batch_size":    [32, 64, 128],
}
HYPERPARAM_TRIALS = 10

# ─── Logging format (for Python logging module) ───────────────────────────────
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
