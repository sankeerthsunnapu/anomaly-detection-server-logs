"""
train.py
─────────
Main entry-point for training all anomaly-detection models.

Usage examples
──────────────
  # Train all three models with default config
  python train.py

  # Train only LSTM
  python train.py --models lstm

  # Hyperparameter tuning on LSTM
  python train.py --models lstm --tune

  # Override specific config values
  python train.py --epochs 50 --batch-size 32 --lr 5e-4
"""

import os
import sys
import json
import logging
import argparse
import random
import time

# Force UTF-8 output on Windows
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import torch

# ── Project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
config.set_seed(config.SEED)

from data.log_generator  import generate_logs, save_logs_to_file
from data.log_parser     import parse_logs_from_dicts
from data.preprocessor   import Preprocessor
from data.dataset        import build_dataloaders

from models              import LSTMAnomalyDetector, LSTMAutoencoder, TransformerAnomalyDetector
from training.trainer    import Trainer, AutoencoderTrainer
from training.evaluator  import Evaluator
from utils.visualization import Visualizer
from utils.metrics       import compute_all_metrics, format_metrics_table, save_metrics
from utils.experiment_tracker import ExperimentTracker

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(config.RESULTS_DIR, "train.log"), mode="a"),
    ],
)
logger = logging.getLogger(__name__)


# ─── Data preparation ─────────────────────────────────────────────────────────

def prepare_data(args) -> tuple:
    """Generate / load logs, parse, preprocess, and build DataLoaders."""
    print("\n" + "=" * 60)
    print("  STEP 1 — Data Preparation")
    print("=" * 60)

    log_path = os.path.join(config.DATA_DIR, "synthetic_logs.log")
    label_path = os.path.join(config.DATA_DIR, "synthetic_labels.json")

    if os.path.exists(log_path) and not args.regenerate:
        print(f"  Loading existing log file: {log_path}")
        from data.log_parser import parse_log_file
        df = parse_log_file(log_path, label_anomalies=True)
        # Load saved labels if available
        if os.path.exists(label_path):
            with open(label_path) as f:
                labels = json.load(f)
            df["is_anomaly"] = labels[:len(df)]
    else:
        print(f"  Generating {config.NUM_NORMAL_LOGS} normal + "
              f"{config.NUM_ANOMALY_LOGS} anomalous logs …")
        logs = generate_logs(
            num_normal=args.num_normal,
            num_anomaly=args.num_anomaly,
            seed=config.SEED,
        )
        save_logs_to_file(logs, log_path)
        with open(label_path, "w") as f:
            json.dump([l["is_anomaly"] for l in logs], f)
        df = parse_logs_from_dicts(logs)
        print(f"  ✓ Generated {len(df)} log entries "
              f"({df['is_anomaly'].sum()} anomalies, {(df['is_anomaly']==0).sum()} normal)")

    # Preprocessor
    prep_path = os.path.join(config.MODEL_DIR, "preprocessor.pkl")
    if os.path.exists(prep_path) and not args.regenerate:
        print(f"  Loading preprocessor: {prep_path}")
        preprocessor = Preprocessor.load(prep_path)
    else:
        print("  Fitting preprocessor …")
        preprocessor = Preprocessor(
            vocab_size=args.vocab_size,
            max_log_tokens=config.MAX_LOG_TOKENS,
            sequence_length=config.SEQUENCE_LENGTH,
            window_stride=config.WINDOW_STRIDE,
        )
        preprocessor.fit(df)
        preprocessor.save(prep_path)
        preprocessor.save_vocab(os.path.join(config.MODEL_DIR, "vocab.json"))
        print(f"  ✓ Vocabulary size: {len(preprocessor.vocab)}")

    print("  Building sequences …")
    X, y = preprocessor.transform(df)
    print(f"  ✓ Sequences: {X.shape}  Anomaly ratio: {y.mean():.3f}")

    return preprocessor, X, y


# ─── Hyperparameter tuning ────────────────────────────────────────────────────

def tune_hyperparams(model_type: str, X: np.ndarray, y: np.ndarray) -> dict:
    """Simple random-search over HYPERPARAM_SPACE."""
    print(f"\n  Hyperparameter tuning for {model_type} ({config.HYPERPARAM_TRIALS} trials) …")
    best_val_f1 = -1.0
    best_params = {}

    vocab_size = X.max() + 1  # approx

    for trial in range(config.HYPERPARAM_TRIALS):
        params = {k: random.choice(v) for k, v in config.HYPERPARAM_SPACE.items()}
        print(f"  Trial {trial+1}/{config.HYPERPARAM_TRIALS}: {params}")

        train_loader, val_loader, _ = build_dataloaders(
            X, y, batch_size=params["batch_size"],
            for_autoencoder=(model_type == "autoencoder"),
        )

        model = _build_model(model_type, vocab_size,
                             hidden_dim=params["hidden_dim"],
                             num_layers=params["num_layers"],
                             dropout=params["dropout"])

        trainer_cls = AutoencoderTrainer if model_type == "autoencoder" else Trainer
        trainer = trainer_cls(
            model=model,
            model_name=f"{model_type}_tune_{trial}",
            lr=params["learning_rate"],
        )
        trainer.fit(train_loader, val_loader, num_epochs=5)

        evaluator = Evaluator()
        model_type_eval = "autoencoder" if model_type == "autoencoder" else "classification"
        if model_type == "autoencoder":
            trainer.calibrate_threshold(val_loader)
        metrics, *_ = evaluator.evaluate(model, val_loader, model_name=model_type,
                                          model_type=model_type_eval, verbose=False)
        val_f1 = metrics["f1"]
        print(f"    → val F1 = {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_params = params

    print(f"  ✓ Best params (F1={best_val_f1:.4f}): {best_params}")
    return best_params


# ─── Model factory ────────────────────────────────────────────────────────────

def _build_model(
    model_type:    str,
    vocab_size:    int,
    hidden_dim:    int   = config.HIDDEN_DIM,
    num_layers:    int   = config.NUM_LAYERS,
    dropout:       float = config.DROPOUT,
) -> torch.nn.Module:
    if model_type == "lstm":
        return LSTMAnomalyDetector(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    elif model_type == "autoencoder":
        return LSTMAutoencoder(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    elif model_type == "transformer":
        return TransformerAnomalyDetector(
            vocab_size=vocab_size,
            embedding_dim=config.EMBEDDING_DIM,   # transformer uses its own dim
            num_layers=min(num_layers, config.TRANSFORMER_LAYERS),
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ─── Single model training ────────────────────────────────────────────────────

def train_model(
    model_type:   str,
    X:            np.ndarray,
    y:            np.ndarray,
    args,
    preprocessor: Preprocessor,
    tracker:      ExperimentTracker,
) -> dict:
    """Train, evaluate, and save one model. Returns metrics dict."""
    print(f"\n{'='*60}")
    print(f"  Training: {model_type.upper()}")
    print(f"{'='*60}")

    vocab_size = len(preprocessor.vocab)

    # Optionally tune hyperparams
    if args.tune:
        best_params = tune_hyperparams(model_type, X, y)
        hidden_dim  = best_params.get("hidden_dim", config.HIDDEN_DIM)
        num_layers  = best_params.get("num_layers", config.NUM_LAYERS)
        dropout     = best_params.get("dropout", config.DROPOUT)
        lr          = best_params.get("learning_rate", args.lr)
        batch_size  = best_params.get("batch_size", args.batch_size)
        tracker.log_params({f"{model_type}_{k}": v for k, v in best_params.items()})
    else:
        hidden_dim = config.HIDDEN_DIM
        num_layers = config.NUM_LAYERS
        dropout    = config.DROPOUT
        lr         = args.lr
        batch_size = args.batch_size

    # DataLoaders
    train_loader, val_loader, test_loader = build_dataloaders(
        X, y,
        batch_size=batch_size,
        for_autoencoder=(model_type == "autoencoder"),
    )

    # Model
    model = _build_model(model_type, vocab_size, hidden_dim, num_layers, dropout)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")

    # Trainer
    t0 = time.time()
    if model_type == "autoencoder":
        trainer = AutoencoderTrainer(
            model=model, model_name=model_type, lr=lr,
            tb_dir=config.TENSORBOARD_DIR, model_dir=config.MODEL_DIR,
        )
        history = trainer.fit(train_loader, val_loader, num_epochs=args.epochs)
        # Calibrate threshold on normal data from val set
        trainer.calibrate_threshold(val_loader)
    else:
        trainer = Trainer(
            model=model, model_name=model_type, lr=lr,
            tb_dir=config.TENSORBOARD_DIR, model_dir=config.MODEL_DIR,
        )
        history = trainer.fit(train_loader, val_loader, num_epochs=args.epochs)

    elapsed = time.time() - t0
    tracker.log_history(model_type, history)

    # Save final model
    final_path = os.path.join(config.MODEL_DIR, f"{model_type}_final.pt")
    if model_type == "autoencoder":
        trainer.save(final_path)
    else:
        trainer.save(final_path)
    print(f"  ✓ Model saved: {final_path}")

    # Evaluate on test set
    print(f"\n  Evaluating {model_type.upper()} on test set …")
    evaluator   = Evaluator()
    model_type_eval = "autoencoder" if model_type == "autoencoder" else "classification"
    metrics, y_true, y_pred, y_score = evaluator.evaluate(
        model, test_loader,
        model_name=model_type,
        model_type=model_type_eval,
        verbose=True,
    )
    metrics["training_time_s"] = round(elapsed, 2)
    metrics["n_params"]        = n_params

    # Save metrics
    save_metrics(metrics, os.path.join(config.RESULTS_DIR, f"{model_type}_metrics.json"))
    tracker.log_metrics(
        {f"{model_type}_{k}": v for k, v in metrics.items()
         if isinstance(v, float)},
    )

    return metrics, y_true, y_pred, y_score, history


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Train anomaly detection models on server logs."
    )
    p.add_argument("--models",       nargs="+", default=config.MODELS,
                   choices=["lstm", "autoencoder", "transformer"],
                   help="Which models to train.")
    p.add_argument("--epochs",       type=int,   default=config.NUM_EPOCHS)
    p.add_argument("--batch-size",   type=int,   default=config.BATCH_SIZE)
    p.add_argument("--lr",           type=float, default=config.LEARNING_RATE)
    p.add_argument("--num-normal",   type=int,   default=config.NUM_NORMAL_LOGS)
    p.add_argument("--num-anomaly",  type=int,   default=config.NUM_ANOMALY_LOGS)
    p.add_argument("--vocab-size",   type=int,   default=config.VOCAB_SIZE)
    p.add_argument("--tune",         action="store_true",
                   help="Run hyperparameter search before full training.")
    p.add_argument("--regenerate",   action="store_true",
                   help="Regenerate log data even if cached files exist.")
    p.add_argument("--seed",         type=int,   default=config.SEED)
    return p.parse_args()


def main():
    args = parse_args()
    config.set_seed(args.seed)

    tracker = ExperimentTracker("anomaly_detection_training")
    tracker.log_params({
        "models":     args.models,
        "epochs":     args.epochs,
        "batch_size": args.batch_size,
        "lr":         args.lr,
        "seed":       args.seed,
    })

    # ── 1. Data preparation ──────────────────────────────────────────────────
    preprocessor, X, y = prepare_data(args)

    # ── 2. Train each model ──────────────────────────────────────────────────
    all_metrics:  dict = {}
    all_histories: dict = {}
    all_preds:    dict = {}
    viz = Visualizer(results_dir=config.RESULTS_DIR)

    for model_type in args.models:
        metrics, y_true, y_pred, y_score, history = train_model(
            model_type, X, y, args, preprocessor, tracker
        )
        all_metrics[model_type]  = metrics
        all_histories[model_type] = history
        all_preds[model_type]    = (y_true, y_pred, y_score)

        # Confusion matrix
        viz.plot_confusion_matrix(
            cm=metrics["confusion_matrix"],
            model_name=model_type,
            save_name=f"{model_type}_confusion_matrix.png",
        )

        # Score distribution
        if y_score is not None:
            normal_scores  = y_score[y_true == 0]
            anomaly_scores = y_score[y_true == 1]
            threshold = (
                metrics.get("reconstruction_threshold")
                or config.CLASSIFICATION_THRESHOLD
            )
            viz.plot_anomaly_distribution(
                normal_scores, anomaly_scores,
                threshold=threshold,
                model_name=model_type,
                save_name=f"{model_type}_score_dist.png",
            )

    # ── 3. Training curves ───────────────────────────────────────────────────
    if all_histories:
        viz.plot_training_curves(all_histories, save_name="training_curves.png")

    # ── 4. ROC / PR curves ───────────────────────────────────────────────────
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
    roc_data, pr_data = {}, {}

    for name, (y_true, y_pred, y_score) in all_preds.items():
        if y_score is not None and len(np.unique(y_true)) > 1:
            fpr, tpr, _    = roc_curve(y_true, y_score)
            auc_val        = roc_auc_score(y_true, y_score)
            prec, rec, _   = precision_recall_curve(y_true, y_score)
            ap             = average_precision_score(y_true, y_score)
            roc_data[name] = (fpr, tpr, auc_val)
            pr_data[name]  = (prec, rec, ap)

    if roc_data:
        viz.plot_roc_curves(roc_data)
    if pr_data:
        viz.plot_pr_curves(pr_data)

    # ── 5. Model comparison ──────────────────────────────────────────────────
    if len(all_metrics) > 1:
        viz.plot_model_comparison(all_metrics)
        Evaluator.compare_models(all_metrics)
        tracker.log_comparison(
            {k: {m: v for m, v in met.items() if isinstance(v, float)}
             for k, met in all_metrics.items()}
        )

    print("\n" + format_metrics_table(
        {k: v for k, v in all_metrics.items()}
    ))

    # ── 6. Save experiment summary ───────────────────────────────────────────
    summary_path = tracker.save("training_summary.json")
    tracker.close()
    print(f"\n  ✓ Training complete. Summary: {summary_path}")
    print(f"  ✓ Plots saved to: {config.RESULTS_DIR}")
    print(f"  ✓ Models saved to: {config.MODEL_DIR}")
    print(f"  ✓ TensorBoard: tensorboard --logdir={config.TENSORBOARD_DIR}")


if __name__ == "__main__":
    main()
