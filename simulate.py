"""
simulate.py
────────────
Real-time log streaming simulation.

Modes
─────
  batch   — Process the entire log file at once, output results to CSV.
  stream  — Simulate log lines arriving one-by-one (or in micro-batches)
            with a configurable delay, printing live detections to console.

Usage
─────
  # Stream simulation (default, delay=0.05s, model=lstm)
  python simulate.py

  # Batch mode
  python simulate.py --mode batch --model autoencoder

  # Use a custom log file
  python simulate.py --log-file path/to/server.log

  # Faster stream
  python simulate.py --delay 0.01 --window 10

  # Ensemble all models
  python simulate.py --ensemble
"""

import os
import sys
import time
import json
import argparse
import logging

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
config.set_seed(config.SEED)

from data.log_generator   import generate_logs, save_logs_to_file
from data.log_parser      import parse_log_lines, parse_logs_from_dicts
from data.preprocessor    import Preprocessor
from detection.anomaly_detector import AnomalyDetector

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
)
logger = logging.getLogger(__name__)

# ── ANSI colours (Windows-friendly via colorama fallback) ─────────────────────
try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    RED    = Fore.RED
    GREEN  = Fore.GREEN
    YELLOW = Fore.YELLOW
    RESET  = Style.RESET_ALL
except ImportError:
    RED = GREEN = YELLOW = RESET = ""


# ─── Console output helpers ───────────────────────────────────────────────────

def _print_header() -> None:
    print("\n" + "=" * 78)
    print("  Real-Time Anomaly Detection — Log Streaming Simulation")
    print("=" * 78)
    print(f"  {'IDX':>5}  {'TIMESTAMP':<23}  {'LVL':<8}  {'COMPONENT':<14}  "
          f"{'SCORE':>8}  STATUS")
    print("-" * 78)


def _print_entry(idx: int, entry: dict) -> None:
    ts        = str(entry.get("timestamp", ""))[:23]
    level     = str(entry.get("level", "INFO"))[:8]
    component = str(entry.get("component", ""))[:14]
    score     = entry.get("anomaly_score", 0.0)
    is_anom   = entry.get("is_anomaly_pred", 0)

    if is_anom:
        status = f"{RED}  ANOMALY  {RESET}"
        color  = RED
    else:
        status = f"{GREEN}  normal   {RESET}"
        color  = GREEN

    print(
        f"  {idx:>5}  {ts:<23}  "
        f"{color}{level:<8}{RESET}  "
        f"{component:<14}  "
        f"{score:>8.4f}  {status}  "
        f"{str(entry.get('message', ''))[:40]}"
    )


# ─── Batch mode ───────────────────────────────────────────────────────────────

def run_batch(
    detector:   AnomalyDetector,
    log_lines:  list,
    model_name: str,
    ensemble:   bool,
    output_csv: str,
) -> None:
    print(f"\n  Processing {len(log_lines)} log lines in batch mode …")

    df = parse_log_lines(log_lines)
    if df.empty:
        print("  ✗ No parseable log lines found.")
        return

    if ensemble and len(detector.models) > 1:
        result_df = detector.ensemble_detect(df)
        result_df["is_anomaly_pred"] = result_df.get("ensemble_pred", 0)
        result_df["anomaly_score"]   = result_df.get("ensemble_score", 0.0)
    else:
        result_df = detector.detect_dataframe(df, model_name=model_name)

    summary = detector.summarise(result_df)

    # Print summary
    print("\n" + "─" * 50)
    print("  DETECTION SUMMARY")
    print("─" * 50)
    print(f"  Total logs     : {summary['total_logs']}")
    print(f"  Anomalies      : {RED}{summary['anomalies']}{RESET}  ({summary['anomaly_pct']}%)")
    print(f"  Normal         : {GREEN}{summary['normals']}{RESET}")
    if "level_distribution" in summary:
        print(f"  Level dist.    : {summary['level_distribution']}")
    if "top_anomalous_components" in summary:
        print(f"  Top anomalous  : {summary['top_anomalous_components']}")

    # Print flagged entries
    flagged = result_df[result_df["is_anomaly_pred"] == 1]
    if not flagged.empty:
        print(f"\n  {RED}Flagged Anomalies:{RESET}")
        for _, row in flagged.head(20).iterrows():
            ts  = str(row.get("timestamp", ""))[:23]
            lvl = str(row.get("level", ""))[:8]
            msg = str(row.get("message", ""))[:60]
            sc  = row.get("anomaly_score", 0.0)
            print(f"    [{ts}] {RED}{lvl:<8}{RESET} score={sc:.4f}  {msg}")
        if len(flagged) > 20:
            print(f"    … and {len(flagged) - 20} more")

    # Save CSV
    result_df.to_csv(output_csv, index=False)
    print(f"\n  ✓ Results saved: {output_csv}")


# ─── Streaming mode ───────────────────────────────────────────────────────────

def run_stream(
    detector:   AnomalyDetector,
    log_lines:  list,
    model_name: str,
    delay:      float,
    window:     int,
    ensemble:   bool,
) -> None:
    """Simulate logs arriving in micro-batches of *window* lines."""
    _print_header()
    total_anom = 0

    for i in range(0, len(log_lines), window):
        batch_lines = log_lines[i: i + window]
        if not batch_lines:
            break

        results = detector.detect_stream(batch_lines, model_name=model_name)

        for j, entry in enumerate(results):
            _print_entry(i + j, entry)
            if entry.get("is_anomaly_pred", 0):
                total_anom += 1

        time.sleep(delay)

    print("-" * 78)
    print(f"  Stream complete.  "
          f"Lines processed: {len(log_lines)}  "
          f"Anomalies flagged: {RED}{total_anom}{RESET}")
    print("=" * 78)


# ─── Argument parsing ─────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Streaming anomaly detection simulation.")
    p.add_argument("--mode",       choices=["stream", "batch"], default="stream")
    p.add_argument("--model",      choices=["lstm", "autoencoder", "transformer"],
                   default="lstm")
    p.add_argument("--ensemble",   action="store_true",
                   help="Use all available models for ensemble scoring.")
    p.add_argument("--log-file",   type=str, default=None,
                   help="Path to a .log file. Defaults to auto-generated logs.")
    p.add_argument("--num-lines",  type=int, default=500,
                   help="Number of lines to simulate (when generating on the fly).")
    p.add_argument("--delay",      type=float, default=0.03,
                   help="Delay (seconds) between stream windows.")
    p.add_argument("--window",     type=int, default=5,
                   help="Number of log lines per stream batch.")
    p.add_argument("--output",     type=str,
                   default=os.path.join(config.RESULTS_DIR, "simulation_results.csv"))
    return p.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Load detector ─────────────────────────────────────────────────────────
    prep_path = os.path.join(config.MODEL_DIR, "preprocessor.pkl")
    if not os.path.exists(prep_path):
        print(
            "  ✗ Preprocessor not found. Run `python train.py` first."
        )
        sys.exit(1)

    print("  Loading trained models …")
    detector = AnomalyDetector.from_saved(config.MODEL_DIR, prep_path)

    if not detector.models:
        print("  ✗ No trained model checkpoints found in saved_models/.")
        print("    Run `python train.py` to train the models first.")
        sys.exit(1)

    # Use first available model if requested one isn't loaded
    if args.model not in detector.models:
        args.model = list(detector.models.keys())[0]
        print(f"  ! Requested model not found. Falling back to: {args.model}")

    # ── Load / generate log lines ─────────────────────────────────────────────
    if args.log_file and os.path.exists(args.log_file):
        print(f"  Reading log file: {args.log_file}")
        with open(args.log_file, "r", encoding="utf-8", errors="replace") as fh:
            log_lines = fh.readlines()
    else:
        print(f"  Generating {args.num_lines} simulation logs …")
        n_normal  = int(args.num_lines * 0.9)
        n_anomaly = args.num_lines - n_normal
        logs = generate_logs(num_normal=n_normal, num_anomaly=n_anomaly, seed=99)
        log_lines = [l["raw"] + "\n" for l in logs]

    print(f"  ✓ {len(log_lines)} log lines ready.")

    # ── Run simulation ────────────────────────────────────────────────────────
    if args.mode == "batch":
        run_batch(detector, log_lines, args.model, args.ensemble, args.output)
    else:
        run_stream(detector, log_lines, args.model, args.delay, args.window, args.ensemble)


if __name__ == "__main__":
    main()
