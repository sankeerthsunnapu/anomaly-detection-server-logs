"""
data/log_parser.py
──────────────────
Parses raw log files (plain text, one log line per row) into a structured
pandas DataFrame that the rest of the pipeline consumes.

Supported format:
  YYYY-MM-DD HH:MM:SS.mmm  LEVEL  [component]  message

If a line does not match the pattern it is kept as-is with level=UNKNOWN.
"""

import re
import os
from typing import List, Dict, Optional

import pandas as pd

# ─── Regex patterns ───────────────────────────────────────────────────────────

# Matches:  2024-01-15 10:23:45.123 INFO [webserver] GET /api/...
_FULL_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}\s\d{2}:\d{2}:\d{2}(?:\.\d+)?)"
    r"\s+(?P<level>DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|NOTICE|FATAL)"
    r"\s+\[(?P<component>[^\]]+)\]"
    r"\s+(?P<message>.+)$",
    re.IGNORECASE,
)

# Fallback: timestamp + level only (no component brackets)
_PARTIAL_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}\s\d{2}:\d{2}:\d{2}(?:\.\d+)?)"
    r"\s+(?P<level>DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|NOTICE|FATAL)"
    r"\s+(?P<message>.+)$",
    re.IGNORECASE,
)

LEVEL_SEVERITY: Dict[str, int] = {
    "DEBUG": 0, "INFO": 1, "NOTICE": 2,
    "WARN": 3, "WARNING": 3,
    "ERROR": 4, "CRITICAL": 5, "FATAL": 5,
}


def _parse_line(raw: str) -> Dict:
    """Parse a single raw log line into a dict."""
    raw = raw.strip()
    if not raw:
        return None

    m = _FULL_RE.match(raw)
    if m:
        level = m.group("level").upper().replace("WARNING", "WARN")
        return {
            "timestamp": m.group("timestamp"),
            "level":     level,
            "component": m.group("component"),
            "message":   m.group("message").strip(),
            "raw":       raw,
            "severity":  LEVEL_SEVERITY.get(level, 1),
        }

    m = _PARTIAL_RE.match(raw)
    if m:
        level = m.group("level").upper().replace("WARNING", "WARN")
        return {
            "timestamp": m.group("timestamp"),
            "level":     level,
            "component": "unknown",
            "message":   m.group("message").strip(),
            "raw":       raw,
            "severity":  LEVEL_SEVERITY.get(level, 1),
        }

    # Could not parse structure — keep raw as message
    return {
        "timestamp": None,
        "level":     "UNKNOWN",
        "component": "unknown",
        "message":   raw,
        "raw":       raw,
        "severity":  1,
    }


def parse_log_lines(lines: List[str]) -> pd.DataFrame:
    """Parse a list of raw log strings into a structured DataFrame.

    Columns: timestamp, level, component, message, raw, severity
    """
    records = [_parse_line(ln) for ln in lines]
    records = [r for r in records if r is not None]
    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Convert timestamp to datetime where possible
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Add is_anomaly placeholder (will be filled by ground-truth or detector)
    if "is_anomaly" not in df.columns:
        df["is_anomaly"] = 0

    return df.reset_index(drop=True)


def parse_log_file(path: str, label_anomalies: bool = False) -> pd.DataFrame:
    """Read a .log file from *path* and return a parsed DataFrame.

    Args:
        path:             Absolute or relative path to the log file.
        label_anomalies:  If True, infer is_anomaly from log level
                          (ERROR/CRITICAL → 1).  Useful when ground-truth
                          labels are unavailable.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Log file not found: {path}")

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    df = parse_log_lines(lines)

    if label_anomalies and not df.empty:
        df["is_anomaly"] = df["level"].isin(["ERROR", "CRITICAL", "FATAL"]).astype(int)

    return df


def parse_logs_from_dicts(log_dicts: List[Dict]) -> pd.DataFrame:
    """Convert a list of dicts (e.g., from log_generator) to a DataFrame.

    Handles dicts that already have timestamp/level/component/message keys.
    """
    df = pd.DataFrame(log_dicts)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["severity"]  = df["level"].map(LEVEL_SEVERITY).fillna(1).astype(int)
    return df.reset_index(drop=True)
