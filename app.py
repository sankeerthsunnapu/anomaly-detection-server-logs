"""
app.py
───────
Streamlit UI for Real-Time Anomaly Detection in Server Logs.

Pages / Tabs
────────────
  1. 🏠 Overview        — project summary, quick-start guide
  2. 📂 Upload & Detect — upload .log file or paste log text → run detection
  3. 📡 Streaming Sim   — watch logs arrive in pseudo-real-time
  4. 📊 Model Compare   — side-by-side performance metrics
  5. 📈 Visualizations  — training curves, ROC, score distributions
  6. ⚙️  Configuration  — adjust thresholds and model settings

Run:
  streamlit run app.py
"""

import os
import sys
import json
import time
import io
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Log Anomaly Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .anomaly-row  { background-color: #ffebee; color: #1a1a1a !important; border-left: 4px solid #c62828; padding: 6px 10px; margin: 3px 0; border-radius: 4px; font-family: monospace; font-size: 12px; line-height: 1.5; }
    .anomaly-row * { color: #1a1a1a !important; }
    .normal-row   { background-color: #e8f5e9; color: #1a1a1a !important; border-left: 4px solid #2e7d32; padding: 6px 10px; margin: 3px 0; border-radius: 4px; font-family: monospace; font-size: 12px; line-height: 1.5; }
    .normal-row * { color: #1a1a1a !important; }
    .metric-card  { background: #f8f9fa; border-radius: 8px; padding: 16px; text-align: center; border: 1px solid #dee2e6; }
    .stProgress > div > div { background-color: #2196F3; }
    .log-label-anom { display: inline-block; background:#c62828; color:#fff !important; border-radius:3px; padding:1px 5px; font-size:11px; font-weight:bold; margin-left:6px; }
    .log-label-norm { display: inline-block; background:#2e7d32; color:#fff !important; border-radius:3px; padding:1px 5px; font-size:11px; font-weight:bold; margin-left:6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.ERROR)

# ─── Session-state helpers ────────────────────────────────────────────────────

def _get_detector():
    """Load (and cache) the AnomalyDetector in session state."""
    if "detector" not in st.session_state:
        st.session_state["detector"] = None
        st.session_state["detector_error"] = None
        _try_load_detector()
    return st.session_state["detector"]


def _try_load_detector():
    prep_path = os.path.join(config.MODEL_DIR, "preprocessor.pkl")
    if not os.path.exists(prep_path):
        st.session_state["detector_error"] = (
            "Preprocessor not found. Train the models first: `python train.py`"
        )
        return

    try:
        from detection.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector.from_saved(config.MODEL_DIR, prep_path)
        st.session_state["detector"] = detector
        st.session_state["detector_error"] = None
    except Exception as exc:
        st.session_state["detector_error"] = str(exc)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.image(
            "https://img.icons8.com/fluency/96/bug.png",
            width=64,
        )
        st.title("Log Anomaly Detector")
        st.caption("Deep Learning · PyTorch · Streamlit")

        st.divider()
        page = st.radio(
            "Navigate",
            ["🏠 Overview", "📂 Upload & Detect", "📡 Streaming Sim",
             "📊 Model Compare", "📈 Visualizations", "⚙️ Configuration"],
            label_visibility="collapsed",
        )

        st.divider()
        # Model status
        st.subheader("Model Status")
        detector = _get_detector()
        if detector and detector.models:
            for name in config.MODELS:
                if name in detector.models:
                    st.success(f"✓ {name.upper()}")
                else:
                    st.warning(f"✗ {name.upper()} (not trained)")
        else:
            err = st.session_state.get("detector_error", "Models not loaded")
            st.error(err)
            if st.button("🔄 Retry Load"):
                _try_load_detector()
                st.rerun()

        st.divider()
        st.caption(f"Device: `{config.DEVICE}`")
        st.caption(f"Seed: `{config.SEED}`")

    return page


# ─── Pages ────────────────────────────────────────────────────────────────────

def page_overview():
    st.title("🔍 Real-Time Anomaly Detection in Server Logs")
    st.markdown(
        """
        **A production-style deep learning system for detecting anomalies
        in server / application log streams.**

        ---
        ### Architecture at a Glance
        """
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**LSTM**\n\nHierarchical bi-LSTM with attention. Trained with binary cross-entropy on labelled sequences.")
    with col2:
        st.warning("**Autoencoder**\n\nLSTM encoder–decoder trained on normal logs only. Anomaly = high reconstruction error.")
    with col3:
        st.success("**Transformer**\n\nPre-LN Transformer encoder with CLS token classification head.")

    st.markdown("---")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Sequence Length", config.SEQUENCE_LENGTH)
    col_b.metric("Vocabulary Size", config.VOCAB_SIZE)
    col_c.metric("Embedding Dim",   config.EMBEDDING_DIM)
    col_d.metric("Hidden Dim",      config.HIDDEN_DIM)

    st.markdown("---")
    st.subheader("Quick Start")
    st.code(
        """# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all models (generates synthetic logs automatically)
python train.py

# 3. Launch the UI
streamlit run app.py

# 4. Or run the streaming simulation
python simulate.py --mode stream --model lstm""",
        language="bash",
    )

    st.markdown("---")
    st.subheader("Data Pipeline")
    st.markdown(
        """
        ```
        Raw Logs  →  Parser  →  Preprocessor  →  Sequences  →  Models  →  Predictions
        (.log)       (regex)    (tokenise,         (N, 20, 30)   LSTM        Normal /
                                build vocab,                      AE          Anomaly
                                sliding window)                   Transformer
        ```
        """
    )


def page_upload_detect():
    st.title("📂 Upload & Detect Anomalies")

    detector = _get_detector()
    if not detector or not detector.models:
        st.error("No trained models available. Run `python train.py` first.")
        return

    # ── Input method ──────────────────────────────────────────────────────────
    input_method = st.radio(
        "Input method",
        ["Upload .log file", "Paste log text", "Generate sample logs"],
        horizontal=True,
    )

    log_lines: List[str] = []

    if input_method == "Upload .log file":
        uploaded = st.file_uploader("Upload a .log file", type=["log", "txt"])
        if uploaded:
            content = uploaded.read().decode("utf-8", errors="replace")
            log_lines = content.splitlines(keepends=True)
            st.caption(f"Loaded {len(log_lines)} lines")

    elif input_method == "Paste log text":
        default_text = (
            "2024-01-15 10:23:45.123 INFO [webserver] GET /api/users 200 45ms\n"
            "2024-01-15 10:23:46.200 ERROR [database] Connection timeout after 5000ms host=10.0.0.1\n"
            "2024-01-15 10:23:47.300 INFO [auth] User usr_1234 authenticated successfully\n"
            "2024-01-15 10:23:48.100 CRITICAL [auth] Brute-force detected 150 failed attempts from 192.168.1.100\n"
            "2024-01-15 10:23:49.500 INFO [cache] Cache HIT key=key_42 ttl=300s\n"
        )
        text = st.text_area("Paste log lines here", value=default_text, height=200)
        log_lines = text.splitlines(keepends=True)

    else:  # Generate sample
        n_lines = st.slider("Number of lines", 50, 2000, 200)
        anomaly_pct = st.slider("Anomaly %", 5, 40, 10)
        if st.button("Generate"):
            from data.log_generator import generate_logs
            n_anom = int(n_lines * anomaly_pct / 100)
            n_norm = n_lines - n_anom
            logs = generate_logs(num_normal=n_norm, num_anomaly=n_anom, seed=42)
            log_lines = [l["raw"] + "\n" for l in logs]
            st.session_state["sample_log_lines"] = log_lines
        log_lines = st.session_state.get("sample_log_lines", [])

    if not log_lines:
        return

    # ── Model selection ───────────────────────────────────────────────────────
    st.divider()
    col_m, col_t, col_e = st.columns([2, 2, 1])
    with col_m:
        available = list(detector.models.keys())
        model_choice = st.selectbox("Detection model", available)
    with col_t:
        threshold = st.slider(
            "Anomaly threshold",
            0.1, 0.99, config.CLASSIFICATION_THRESHOLD, step=0.01,
        )
    with col_e:
        use_ensemble = st.checkbox("Ensemble", value=False)
        st.caption("(all models)")

    detector.threshold = threshold

    if st.button("🔍 Run Detection", type="primary"):
        with st.spinner("Analysing logs …"):
            from data.log_parser import parse_log_lines
            df = parse_log_lines(log_lines)

            if df.empty:
                st.error("Could not parse any log lines.")
                return

            if use_ensemble and len(detector.models) > 1:
                result_df = detector.ensemble_detect(df)
                score_col = "ensemble_score"
                pred_col  = "ensemble_pred"
            else:
                result_df = detector.detect_dataframe(df, model_name=model_choice)
                score_col = "anomaly_score"
                pred_col  = "is_anomaly_pred"

            st.session_state["result_df"] = result_df
            st.session_state["score_col"] = score_col
            st.session_state["pred_col"]  = pred_col

    # ── Results display ───────────────────────────────────────────────────────
    result_df = st.session_state.get("result_df")
    if result_df is None:
        return

    score_col = st.session_state.get("score_col", "anomaly_score")
    pred_col  = st.session_state.get("pred_col",  "is_anomaly_pred")

    summary = detector.summarise(result_df)

    # Metric cards
    st.markdown("---")
    st.subheader("Detection Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Logs",     summary["total_logs"])
    m2.metric("🔴 Anomalies",   summary["anomalies"],
              f"{summary['anomaly_pct']}%", delta_color="inverse")
    m3.metric("🟢 Normal",      summary["normals"])
    if "level_distribution" in summary:
        errors = summary["level_distribution"].get("ERROR", 0) + \
                 summary["level_distribution"].get("CRITICAL", 0)
        m4.metric("ERROR/CRITICAL", errors)

    # Timeline chart
    st.subheader("Anomaly Score Timeline")
    chart_df = pd.DataFrame({
        "index": range(len(result_df)),
        "score": result_df[score_col].values if score_col in result_df.columns else np.zeros(len(result_df)),
        "anomaly": result_df[pred_col].values if pred_col in result_df.columns else np.zeros(len(result_df)),
    })
    st.line_chart(chart_df.set_index("index")["score"])

    # Log table with highlighting
    st.subheader("Log Entries")
    tab_all, tab_anom = st.tabs(["All Entries", "Anomalies Only"])

    display_cols = ["timestamp", "level", "component", "message",
                    score_col, pred_col]
    display_cols = [c for c in display_cols if c in result_df.columns]

    with tab_all:
        _render_log_table(result_df[display_cols].head(500), pred_col)

    with tab_anom:
        anom_df = result_df[result_df[pred_col] == 1][display_cols]
        if anom_df.empty:
            st.success("No anomalies detected!")
        else:
            _render_log_table(anom_df.head(200), pred_col)

    # Download
    csv_buf = io.StringIO()
    result_df.to_csv(csv_buf, index=False)
    st.download_button(
        "⬇️ Download Results CSV",
        data=csv_buf.getvalue(),
        file_name="anomaly_detection_results.csv",
        mime="text/csv",
    )


def _render_log_table(df: pd.DataFrame, pred_col: str) -> None:
    """Render log entries with red/green row highlighting."""
    if df.empty:
        st.info("No entries to display.")
        return

    import html as html_lib

    html_rows = []
    for _, row in df.iterrows():
        is_anom = int(row.get(pred_col, 0))
        css_class = "anomaly-row" if is_anom else "normal-row"
        label_class = "log-label-anom" if is_anom else "log-label-norm"
        label_text  = "ANOMALY" if is_anom else "normal"

        ts  = str(row.get("timestamp", ""))[:23]
        lvl = html_lib.escape(str(row.get("level", "INFO")))
        cmp = html_lib.escape(str(row.get("component", "")))
        msg = html_lib.escape(str(row.get("message", ""))[:100])
        sc  = float(row.get("anomaly_score", row.get("ensemble_score", 0.0)))

        html_rows.append(
            f'<div class="{css_class}">'
            f'<span style="color:#555;font-size:11px;">{ts}</span>'
            f'&nbsp;&nbsp;<b style="font-size:11px;">[{lvl}]</b>'
            f'&nbsp;<span style="color:#444;font-size:11px;">({cmp})</span>'
            f'&nbsp;&nbsp;<span style="font-size:12px;">{msg}</span>'
            f'&nbsp;&nbsp;<span style="color:#888;font-size:11px;">score={sc:.4f}</span>'
            f'<span class="{label_class}">{label_text}</span>'
            f'</div>'
        )

    st.markdown("\n".join(html_rows[:300]), unsafe_allow_html=True)
    if len(df) > 300:
        st.caption(f"Showing first 300 of {len(df)} entries.")


def page_streaming():
    st.title("📡 Real-Time Streaming Simulation")
    st.markdown(
        "Watch log lines arrive one micro-batch at a time, "
        "with anomalies highlighted as they're detected."
    )

    detector = _get_detector()
    if not detector or not detector.models:
        st.error("No trained models available. Run `python train.py` first.")
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        model_choice = st.selectbox(
            "Model", list(detector.models.keys()), key="stream_model"
        )
    with col2:
        n_lines = st.slider("Lines to stream", 50, 1000, 200, key="stream_n")
    with col3:
        delay = st.slider("Delay (ms)", 20, 500, 80, key="stream_delay")

    anomaly_pct = st.slider("Anomaly % in stream", 5, 40, 12, key="stream_anom_pct")

    if st.button("▶️ Start Streaming", type="primary"):
        from data.log_generator import generate_logs

        n_anom = int(n_lines * anomaly_pct / 100)
        n_norm = n_lines - n_anom
        logs = generate_logs(num_normal=n_norm, num_anomaly=n_anom, seed=int(time.time()))
        log_lines = [l["raw"] + "\n" for l in logs]

        progress = st.progress(0)
        status_box = st.empty()
        log_container = st.container()

        window_size = config.SEQUENCE_LENGTH
        total_anomalies = 0
        total_processed = 0
        html_buffer: List[str] = []

        for i in range(0, len(log_lines), window_size):
            batch = log_lines[i: i + window_size]
            results = detector.detect_stream(batch, model_name=model_choice)

            for entry in results:
                total_processed += 1
                is_anom = entry.get("is_anomaly_pred", 0)
                if is_anom:
                    total_anomalies += 1
                ts  = str(entry.get("timestamp", ""))[:23]
                lvl = str(entry.get("level", ""))
                msg = str(entry.get("message", ""))[:70]
                sc  = entry.get("anomaly_score", 0.0)
                css = "anomaly-row" if is_anom else "normal-row"
                lbl = '<span class="log-label-anom">ANOMALY</span>' if is_anom else '<span class="log-label-norm">normal</span>'
                html_buffer.append(
                    f'<div class="{css}">'
                    f'<span style="color:#555;font-size:11px;">{ts}</span>'
                    f'&nbsp;&nbsp;<b style="font-size:11px;">[{lvl}]</b>'
                    f'&nbsp;&nbsp;<span style="font-size:12px;">{msg}</span>'
                    f'&nbsp;&nbsp;<span style="color:#888;font-size:11px;">score={sc:.4f}</span>'
                    f'{lbl}</div>'
                )

            # Show last 30 entries
            with log_container:
                st.markdown("\n".join(html_buffer[-30:]), unsafe_allow_html=True)

            pct = min(int((i + window_size) / len(log_lines) * 100), 100)
            progress.progress(pct)
            status_box.info(
                f"Processed: **{total_processed}** | "
                f"Anomalies: **{total_anomalies}** | "
                f"Rate: **{100*total_anomalies/max(total_processed,1):.1f}%**"
            )
            time.sleep(delay / 1000)

        progress.progress(100)
        st.success(
            f"Stream complete — {total_processed} lines, "
            f"{total_anomalies} anomalies ({100*total_anomalies/max(total_processed,1):.1f}%)"
        )


def page_model_compare():
    st.title("📊 Model Performance Comparison")

    metrics_dir = config.RESULTS_DIR
    results = {}
    for model_type in config.MODELS:
        path = os.path.join(metrics_dir, f"{model_type}_metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                results[model_type] = json.load(f)

    if not results:
        st.warning(
            "No evaluation results found. "
            "Train the models first with `python train.py`."
        )
        return

    # ── Metric cards ──────────────────────────────────────────────────────────
    st.subheader("Key Metrics")
    cols = st.columns(len(results))
    for col, (name, m) in zip(cols, results.items()):
        with col:
            st.markdown(f"### {name.upper()}")
            st.metric("Accuracy",  f"{m.get('accuracy', 0):.4f}")
            st.metric("Precision", f"{m.get('precision', 0):.4f}")
            st.metric("Recall",    f"{m.get('recall', 0):.4f}")
            st.metric("F1-Score",  f"{m.get('f1', 0):.4f}")
            if m.get("roc_auc"):
                st.metric("ROC-AUC", f"{m['roc_auc']:.4f}")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Comparison Chart")
    metric_keys = ["accuracy", "precision", "recall", "f1"]

    chart_data = pd.DataFrame(
        {k: [results[m].get(k, 0) for m in results] for k in metric_keys},
        index=list(results.keys()),
    )
    st.bar_chart(chart_data, height=400)

    # ── Confusion matrices ────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Confusion Matrices")
    cm_cols = st.columns(len(results))
    for col, (name, m) in zip(cm_cols, results.items()):
        with col:
            if "confusion_matrix" in m:
                import seaborn as sns
                fig, ax = plt.subplots(figsize=(4, 3))
                cm_arr = np.array(m["confusion_matrix"])
                sns.heatmap(
                    cm_arr, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Normal", "Anomaly"],
                    yticklabels=["Normal", "Anomaly"],
                    ax=ax, linewidths=0.5,
                )
                ax.set_title(name.upper(), fontsize=10)
                ax.set_xlabel("Predicted"); ax.set_ylabel("True")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    # ── FP/FN table ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Error Analysis")
    err_data = []
    for name, m in results.items():
        err_data.append({
            "Model": name.upper(),
            "TP": m.get("tp", 0), "TN": m.get("tn", 0),
            "FP": m.get("fp", 0), "FN": m.get("fn", 0),
            "False Positive Rate": f"{m.get('fp',0)/(m.get('fp',0)+m.get('tn',1)):.4f}",
            "False Negative Rate": f"{m.get('fn',0)/(m.get('fn',0)+m.get('tp',1)):.4f}",
            "Training Time (s)":   m.get("training_time_s", "N/A"),
        })
    st.dataframe(pd.DataFrame(err_data), use_container_width=True)


def page_visualizations():
    st.title("📈 Visualizations")

    results_dir = config.RESULTS_DIR
    plot_files  = {
        "Training Curves":         "training_curves.png",
        "ROC Curves":              "roc_curves.png",
        "Precision-Recall Curves": "pr_curves.png",
        "Model Comparison":        "model_comparison.png",
        "LSTM Confusion Matrix":   "lstm_confusion_matrix.png",
        "AE Confusion Matrix":     "autoencoder_confusion_matrix.png",
        "Transformer CM":          "transformer_confusion_matrix.png",
        "LSTM Score Distribution": "lstm_score_dist.png",
        "AE Score Distribution":   "autoencoder_score_dist.png",
        "Transformer Score Dist":  "transformer_score_dist.png",
    }

    found = {k: v for k, v in plot_files.items()
             if os.path.exists(os.path.join(results_dir, v))}

    if not found:
        st.warning(
            "No visualisation files found. "
            "Run `python train.py` to generate them."
        )
        return

    tab_names = list(found.keys())
    tabs = st.tabs(tab_names)
    for tab, (name, fname) in zip(tabs, found.items()):
        with tab:
            path = os.path.join(results_dir, fname)
            st.image(path, use_container_width=True, caption=name)


def page_configuration():
    st.title("⚙️ Configuration")

    st.subheader("Current Settings")
    cfg_data = {
        "Seed":                     config.SEED,
        "Sequence Length":          config.SEQUENCE_LENGTH,
        "Max Log Tokens":           config.MAX_LOG_TOKENS,
        "Vocabulary Size":          config.VOCAB_SIZE,
        "Window Stride":            config.WINDOW_STRIDE,
        "Embedding Dim":            config.EMBEDDING_DIM,
        "Hidden Dim":               config.HIDDEN_DIM,
        "LSTM Layers":              config.NUM_LAYERS,
        "Dropout":                  config.DROPOUT,
        "Transformer Heads":        config.NUM_HEADS,
        "Transformer FF Dim":       config.FF_DIM,
        "Transformer Layers":       config.TRANSFORMER_LAYERS,
        "Latent Dim (AE)":          config.LATENT_DIM,
        "Batch Size":               config.BATCH_SIZE,
        "Learning Rate":            config.LEARNING_RATE,
        "Epochs":                   config.NUM_EPOCHS,
        "Early Stop Patience":      config.PATIENCE,
        "Anomaly Threshold %ile":   config.ANOMALY_THRESHOLD_PERCENTILE,
        "Classification Threshold": config.CLASSIFICATION_THRESHOLD,
        "Device":                   str(config.DEVICE),
    }
    st.dataframe(
        pd.DataFrame({"Setting": list(cfg_data.keys()),
                      "Value":   list(cfg_data.values())}),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Paths")
    path_data = {
        "Base Directory":    config.BASE_DIR,
        "Data Directory":    config.DATA_DIR,
        "Model Directory":   config.MODEL_DIR,
        "Results Directory": config.RESULTS_DIR,
        "TensorBoard Dir":   config.TENSORBOARD_DIR,
    }
    for k, v in path_data.items():
        exists = "✓" if os.path.exists(v) else "✗"
        st.text(f"  {exists}  {k:<22}: {v}")

    st.markdown("---")
    st.subheader("Saved Model Checkpoints")
    ckpt_files = [f for f in os.listdir(config.MODEL_DIR)
                  if f.endswith(".pt")] if os.path.exists(config.MODEL_DIR) else []
    if ckpt_files:
        for f in sorted(ckpt_files):
            path = os.path.join(config.MODEL_DIR, f)
            size_kb = os.path.getsize(path) / 1024
            st.text(f"  {f:<40}  {size_kb:>8.1f} KB")
    else:
        st.info("No checkpoints found. Run `python train.py` to train models.")

    st.markdown("---")
    st.subheader("Inline Log Testing")
    test_line = st.text_input(
        "Test a single log line",
        value="2024-01-15 10:23:46.200 ERROR [database] Connection timeout after 5000ms host=10.0.0.1",
    )
    if st.button("Classify") and test_line:
        detector = _get_detector()
        if detector and detector.models:
            model_name = list(detector.models.keys())[0]
            # Need at least SEQUENCE_LENGTH lines — pad with normal logs
            from data.log_generator import generate_logs
            padding = generate_logs(num_normal=config.SEQUENCE_LENGTH, num_anomaly=0, seed=1)
            padding_lines = [l["raw"] + "\n" for l in padding]
            all_lines = padding_lines + [test_line + "\n"]
            results = detector.detect_stream(all_lines, model_name=model_name)
            if results:
                last = results[-1]
                score = last.get("anomaly_score", 0.0)
                pred  = last.get("is_anomaly_pred", 0)
                if pred:
                    st.error(f"🔴 **ANOMALY** detected!  Score = {score:.4f}")
                else:
                    st.success(f"🟢 **Normal** log.  Score = {score:.4f}")
        else:
            st.error("No models loaded.")


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    page = render_sidebar()

    if page == "🏠 Overview":
        page_overview()
    elif page == "📂 Upload & Detect":
        page_upload_detect()
    elif page == "📡 Streaming Sim":
        page_streaming()
    elif page == "📊 Model Compare":
        page_model_compare()
    elif page == "📈 Visualizations":
        page_visualizations()
    elif page == "⚙️ Configuration":
        page_configuration()


if __name__ == "__main__":
    main()
