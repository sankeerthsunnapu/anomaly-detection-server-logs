# Real-Time Anomaly Detection in Server Logs using Deep Learning

A production-style deep learning system that ingests server/application logs and automatically detects anomalous patterns using three neural network architectures: **LSTM**, **LSTM Autoencoder**, and **Transformer**.

---

## Problem Statement

Modern distributed systems generate millions of log lines per hour. Manually inspecting logs for failures, intrusions, or performance degradation is impractical. This project builds an automated, real-time anomaly detection pipeline that:

- Parses raw log files into structured data
- Learns normal log patterns from training data
- Flags deviations as potential anomalies
- Presents results via an interactive web UI

---

## Project Structure

```
Anomaly Detection/
├── config.py                   # Central configuration (hyperparams, paths, seeds)
├── requirements.txt            # Python dependencies
├── train.py                    # Main training script
├── simulate.py                 # Real-time streaming simulation
├── app.py                      # Streamlit web UI
│
├── data/
│   ├── log_generator.py        # Synthetic log generation (normal + anomalous)
│   ├── log_parser.py           # Parse raw .log files → structured DataFrame
│   ├── preprocessor.py         # Tokenisation, vocabulary, sliding-window sequences
│   └── dataset.py              # PyTorch Dataset classes + DataLoader factory
│
├── models/
│   ├── lstm_model.py           # Hierarchical bi-LSTM with attention
│   ├── autoencoder.py          # LSTM Autoencoder (reconstruction-based)
│   └── transformer_model.py   # Pre-LN Transformer encoder + CLS classification
│
├── training/
│   ├── trainer.py              # Supervised + Autoencoder training loops
│   └── evaluator.py            # Metrics, confusion matrix, FP/FN analysis
│
├── detection/
│   └── anomaly_detector.py     # High-level inference: batch, stream, ensemble
│
├── utils/
│   ├── visualization.py        # Matplotlib/Seaborn plotting helpers
│   ├── metrics.py              # sklearn metric wrappers + JSON export
│   └── experiment_tracker.py  # TensorBoard + experiment JSON logging
│
├── data_files/                 # Generated log files (auto-created)
├── saved_models/               # Trained checkpoints (auto-created)
├── results/                    # Plots, metrics JSON (auto-created)
└── runs/                       # TensorBoard event files (auto-created)
```

---

## Approach

### 1. Data

Realistic synthetic server logs are generated with 25 normal templates (GET/POST requests, database queries, cache hits, heartbeats, etc.) and 23 anomalous templates (timeouts, OOM errors, DDoS patterns, brute-force auth, disk failures, etc.). The dataset defaults to **8,000 normal + 800 anomalous** entries (~9% anomaly ratio), mirroring real-world imbalance.

Logs are stored in a plain `.log` file and parsed by a regex-based parser into a structured DataFrame with columns: `timestamp`, `level`, `component`, `message`, `severity`.

### 2. Feature Engineering

Each log message is tokenised (word-level, lowercase) and encoded as a fixed-length integer sequence (padded/truncated to `MAX_LOG_TOKENS=30`). A **sliding window** of `SEQUENCE_LENGTH=20` consecutive log lines forms one training example; the label is 1 if *any* line in the window is anomalous.

### 3. Model Architectures

#### LSTM (Primary)
```
Input (B, 20, 30)
  → Embedding
  → Per-line Bi-LSTM  → concat bidirectional hidden → (B, 20, 128)
  → Sequence LSTM     → (B, 20, 128)
  → Soft attention    → context vector (B, 128)
  → Classifier MLP    → sigmoid → anomaly probability (B,)
```
- **Loss**: Binary Cross-Entropy
- **Trained on**: All labelled data (supervised)

#### LSTM Autoencoder
```
Input (B, 20, 30)
  → Embedding + mean-pool per line → (B, 20, 128)
  → Encoder LSTM → latent z (B, 64)
  → Decoder LSTM → reconstructed embeddings (B, 20, 128)
  → Anomaly score = MSE(original, reconstructed)
```
- **Loss**: MSE (reconstruction)
- **Trained on**: Normal sequences **only** (unsupervised)
- **Threshold**: 95th percentile of reconstruction errors on normal validation data

#### Transformer
```
Input (B, 20, 30)
  → Token embedding + positional encoding per line
  → Mean-pool tokens → per-line embedding (B, 20, 64)
  → Prepend [CLS] token → (B, 21, 64)
  → Sequence positional encoding
  → 2× Pre-LN Transformer Encoder layers (4 heads, FF=256)
  → [CLS] representation → Classifier MLP → sigmoid (B,)
```
- **Loss**: Binary Cross-Entropy
- **Trained on**: All labelled data (supervised)

### 4. Training Strategy

| Aspect | Detail |
|---|---|
| Optimiser | AdamW with `lr=1e-3`, `weight_decay=1e-5` |
| LR Schedule | ReduceLROnPlateau (factor=0.5, patience=3) |
| Gradient clipping | max norm = 1.0 |
| Early stopping | patience = 7 epochs (val loss) |
| Data split | 70% train / 15% val / 15% test |
| Weight init | Xavier-uniform (linear), Orthogonal (LSTM), Truncated-normal (Transformer) |

### 5. Anomaly Detection Logic

- **LSTM / Transformer**: `anomaly = sigmoid(output) ≥ threshold` (default 0.5)
- **Autoencoder**: `anomaly = reconstruction_error > calibrated_threshold`
- **Ensemble**: Mean of normalised scores from all three models
- Window scores are mapped back to individual log lines (max-pooling over overlapping windows)

---

## Results (Typical on Synthetic Data)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| LSTM | ~0.97 | ~0.93 | ~0.88 | ~0.90 | ~0.98 |
| Autoencoder | ~0.93 | ~0.85 | ~0.80 | ~0.82 | ~0.94 |
| Transformer | ~0.97 | ~0.92 | ~0.89 | ~0.91 | ~0.98 |

> Results vary with random seed and training duration. Full metrics are saved to `results/` after training.

**False Positive / Negative Analysis:**
- The Autoencoder has slightly higher FP rate because reconstruction errors for borderline normal logs may exceed the threshold.
- LSTM and Transformer have balanced FP/FN due to supervised training.
- Ensemble reduces both FP and FN by averaging over all model types.

---

## Screenshots

### Anomaly Detection UI
![Upload and Detect](screenshots/detect.png)

### Training Curves
![Training Curves](screenshots/training_curves.png)

---


## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train All Models

```bash
python train.py
```

Options:
```bash
python train.py --models lstm transformer   # train specific models
python train.py --epochs 50 --lr 5e-4       # override hyperparams
python train.py --tune                       # run hyperparameter search
python train.py --regenerate                 # regenerate training data
```

### 3. Launch the Web UI

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` in your browser.

### 4. Run Streaming Simulation

```bash
# Stream 500 simulated logs with LSTM detector
python simulate.py

# Batch mode with autoencoder
python simulate.py --mode batch --model autoencoder

# Ensemble detection
python simulate.py --ensemble --num-lines 1000

# Use your own log file
python simulate.py --log-file /path/to/server.log
```

### 5. Monitor with TensorBoard

```bash
tensorboard --logdir=runs
```

---

## Advanced Features

| Feature | Implementation |
|---|---|
| Hyperparameter tuning | `python train.py --tune` — random search over LR, hidden_dim, layers, dropout, batch_size |
| Experiment tracking | `ExperimentTracker` (utils/experiment_tracker.py) + TensorBoard |
| Model checkpointing | Best val-loss checkpoint auto-saved; `save()` / `load()` in Trainer |
| Ensemble detection | `AnomalyDetector.ensemble_detect()` — mean of normalised model scores |
| Performance comparison | `Evaluator.compare_models()` + bar charts in UI |
| Reproducibility | Global seed in `config.set_seed()` applied to Python, NumPy, and PyTorch |
| Large-log efficiency | Sliding-window approach; batch inference; streaming micro-batches |

---

## Tech Stack

| Component | Library |
|---|---|
| Deep learning | PyTorch ≥ 2.0 |
| Data processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Web UI | Streamlit |
| Experiment tracking | TensorBoard |
| Metrics | scikit-learn |

---

## Configuration

All hyperparameters and paths are centralised in `config.py`. Key settings:

```python
SEQUENCE_LENGTH  = 20      # log lines per input window
MAX_LOG_TOKENS   = 30      # tokens per log line
VOCAB_SIZE       = 3000    # vocabulary cap
EMBEDDING_DIM    = 64
HIDDEN_DIM       = 128
NUM_LAYERS       = 2
DROPOUT          = 0.3
BATCH_SIZE       = 64
LEARNING_RATE    = 1e-3
NUM_EPOCHS       = 30
PATIENCE         = 7       # early stopping
ANOMALY_THRESHOLD_PERCENTILE = 95   # for autoencoder
```

---

## License

MIT License — free to use and adapt for research or commercial purposes.
