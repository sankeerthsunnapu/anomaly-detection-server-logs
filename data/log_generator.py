"""
data/log_generator.py
─────────────────────
Generates realistic synthetic server / application logs that closely
resemble HDFS, web-server, and micro-service log corpora.

Normal logs follow predictable patterns; anomalous logs introduce error
conditions, latency spikes, auth failures, disk/memory exhaustion, etc.
"""

import random
import os
import re
from datetime import datetime, timedelta
from typing import List, Dict, Tuple

# ─── Templates ────────────────────────────────────────────────────────────────

NORMAL_TEMPLATES: List[str] = [
    "INFO [webserver] GET /api/{endpoint} {ok_code} {low_lat}ms user={user_id}",
    "INFO [webserver] POST /api/{endpoint} {ok_code} {low_lat}ms user={user_id}",
    "INFO [webserver] PUT /api/{endpoint} {ok_code} {low_lat}ms user={user_id}",
    "INFO [database] Query executed successfully rows={rows} duration={low_lat}ms",
    "INFO [database] Connection pool healthy size={pool} active={active}",
    "INFO [auth] User {user_id} authenticated successfully session={session}",
    "INFO [auth] Token refreshed for user={user_id} expiry={expiry}s",
    "INFO [cache] Cache HIT key={cache_key} ttl={ttl}s",
    "INFO [cache] Cache SET key={cache_key} size={size}B ttl={ttl}s",
    "INFO [scheduler] Job {job_id} completed duration={duration}s status=OK",
    "INFO [metrics] CPU={cpu_low}% MEM={mem_low}% DISK={disk_low}%",
    "INFO [loadbalancer] Routed request to node-{node_id} latency={low_lat}ms",
    "INFO [storage] File {file_id} written size={size}KB checksum=OK",
    "INFO [network] TCP connection from {ip} port={port} established",
    "INFO [heartbeat] Node node-{node_id} healthy uptime={uptime}h",
    "INFO [backup] Backup job {job_id} started",
    "INFO [backup] Backup job {job_id} completed size={size}MB",
    "INFO [gc] Garbage collection minor pause={gc_pause}ms heap_used={heap}MB",
    "DEBUG [webserver] Session {session} validated headers=OK",
    "DEBUG [database] Index scan on table=logs rows_scanned={rows}",
    "INFO [deploy] Service {service} health check passed version={version}",
    "INFO [api_gateway] Upstream {service} responded {ok_code} {low_lat}ms",
    "INFO [queue] Message {msg_id} consumed queue={queue_name} lag={lag}ms",
    "INFO [queue] Producer {producer_id} published to {queue_name} offset={offset}",
    "INFO [tls] Certificate for {domain} valid days_remaining={days}",
]

ANOMALY_TEMPLATES: List[str] = [
    "ERROR [webserver] GET /api/{endpoint} 500 InternalServerError latency={high_lat}ms",
    "ERROR [webserver] POST /api/{endpoint} 503 ServiceUnavailable retries={retries}",
    "ERROR [database] Connection timeout after {timeout}ms host={host} retries={retries}",
    "ERROR [database] Deadlock detected txn={txn_id} rolled_back=true",
    "ERROR [database] Query exceeded timeout {timeout}ms table={table}",
    "CRITICAL [auth] Brute-force detected {attempts} failed attempts from {ip}",
    "CRITICAL [auth] Account {user_id} locked after {attempts} failed logins",
    "ERROR [memory] OOM: process={process} rss={used}GB limit={limit}GB killed=true",
    "CRITICAL [disk] Disk usage {disk_high}% on volume {volume} — threshold exceeded",
    "ERROR [network] Connection refused {ip}:{port} after {retries} retries",
    "CRITICAL [system] Kernel panic on node-{node_id} — rebooting",
    "ERROR [scheduler] Job {job_id} FAILED after {attempts} retries exception={exception}",
    "CRITICAL [security] Unauthorized access to {resource} by user={user_id} — blocked",
    "CRITICAL [network] Anomalous traffic from subnet {subnet} rate={rate}req/s",
    "ERROR [storage] I/O error sector={sector} volume={volume} — read failed",
    "CRITICAL [process] Process {process} crashed — core dump saved",
    "ERROR [cache] Cache corruption key={cache_key} — evicting",
    "ERROR [api_gateway] Upstream {service} returned 502 timeout={timeout}ms",
    "CRITICAL [tls] Certificate for {domain} EXPIRED — connections rejected",
    "ERROR [queue] Consumer lag critical queue={queue_name} lag={high_lag}ms",
    "CRITICAL [metrics] CPU spike: {cpu_high}% for {duration}s on node-{node_id}",
    "ERROR [metrics] MEM usage {mem_high}% — approaching OOM on node-{node_id}",
    "ERROR [deploy] Health check FAILED service={service} retries={retries}",
]

# ─── Filler values ────────────────────────────────────────────────────────────

ENDPOINTS    = ["users", "orders", "products", "payments", "auth", "metrics",
                "search", "notifications", "sessions", "inventory"]
OK_CODES     = [200, 201, 204]
SERVICES     = ["user-svc", "order-svc", "payment-svc", "search-svc", "auth-svc"]
EXCEPTIONS   = ["NullPointerException", "TimeoutException", "RuntimeException",
                "OutOfMemoryError", "SocketException", "ConnectionResetError"]
QUEUES       = ["orders.created", "payments.processed", "notifications.send",
                "audit.log", "metrics.ingest"]
DOMAINS      = ["api.example.com", "auth.example.com", "cdn.example.com"]
VOLUMES      = ["/dev/sda1", "/dev/sdb1", "/mnt/data", "/var/log"]
PROCESSES    = ["java", "python", "node", "postgres", "redis", "nginx"]
TABLES       = ["users", "orders", "events", "logs", "sessions"]


def _rnd_ip() -> str:
    return f"{random.randint(1,254)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"


def _rnd_subnet() -> str:
    return f"{random.randint(1,254)}.{random.randint(0,255)}.0.0/16"


def _fill_normal(template: str) -> str:
    """Substitute placeholders with realistic normal values."""
    replacements = {
        "{endpoint}":  random.choice(ENDPOINTS),
        "{ok_code}":   str(random.choice(OK_CODES)),
        "{low_lat}":   str(random.randint(5, 200)),
        "{user_id}":   f"usr_{random.randint(1000, 9999)}",
        "{session}":   f"sess_{random.randint(10000, 99999)}",
        "{expiry}":    str(random.randint(300, 3600)),
        "{rows}":      str(random.randint(1, 500)),
        "{pool}":      str(random.randint(5, 20)),
        "{active}":    str(random.randint(1, 10)),
        "{cache_key}": f"key_{random.randint(1, 1000)}",
        "{ttl}":       str(random.randint(60, 600)),
        "{size}":      str(random.randint(1, 1024)),
        "{job_id}":    f"job_{random.randint(100, 999)}",
        "{duration}":  str(random.randint(1, 30)),
        "{cpu_low}":   str(random.randint(5, 60)),
        "{mem_low}":   str(random.randint(20, 70)),
        "{disk_low}":  str(random.randint(10, 65)),
        "{node_id}":   str(random.randint(1, 10)),
        "{file_id}":   f"file_{random.randint(1000, 9999)}",
        "{ip}":        _rnd_ip(),
        "{port}":      str(random.randint(1024, 65535)),
        "{uptime}":    str(random.randint(1, 720)),
        "{gc_pause}":  str(random.randint(5, 50)),
        "{heap}":      str(random.randint(200, 800)),
        "{service}":   random.choice(SERVICES),
        "{version}":   f"v{random.randint(1,5)}.{random.randint(0,9)}.{random.randint(0,9)}",
        "{msg_id}":    f"msg_{random.randint(10000, 99999)}",
        "{queue_name}":random.choice(QUEUES),
        "{lag}":       str(random.randint(0, 50)),
        "{producer_id}": f"prod_{random.randint(1, 20)}",
        "{offset}":    str(random.randint(1000, 999999)),
        "{domain}":    random.choice(DOMAINS),
        "{days}":      str(random.randint(30, 365)),
    }
    for k, v in replacements.items():
        template = template.replace(k, v)
    return template


def _fill_anomaly(template: str) -> str:
    """Substitute placeholders with anomalous (extreme) values."""
    replacements = {
        "{endpoint}":   random.choice(ENDPOINTS),
        "{high_lat}":   str(random.randint(3000, 30000)),
        "{timeout}":    str(random.randint(5000, 30000)),
        "{retries}":    str(random.randint(3, 10)),
        "{host}":       _rnd_ip(),
        "{txn_id}":     f"txn_{random.randint(1000, 9999)}",
        "{table}":      random.choice(TABLES),
        "{attempts}":   str(random.randint(10, 200)),
        "{ip}":         _rnd_ip(),
        "{user_id}":    f"usr_{random.randint(1000, 9999)}",
        "{process}":    random.choice(PROCESSES),
        "{used}":       str(round(random.uniform(14.0, 32.0), 1)),
        "{limit}":      str(random.randint(8, 16)),
        "{disk_high}":  str(random.randint(90, 99)),
        "{volume}":     random.choice(VOLUMES),
        "{port}":       str(random.randint(1024, 65535)),
        "{node_id}":    str(random.randint(1, 10)),
        "{job_id}":     f"job_{random.randint(100, 999)}",
        "{exception}":  random.choice(EXCEPTIONS),
        "{resource}":   f"/api/{random.choice(ENDPOINTS)}/admin",
        "{subnet}":     _rnd_subnet(),
        "{rate}":       str(random.randint(5000, 50000)),
        "{sector}":     str(random.randint(0, 10_000_000)),
        "{cache_key}":  f"key_{random.randint(1, 1000)}",
        "{service}":    random.choice(SERVICES),
        "{domain}":     random.choice(DOMAINS),
        "{queue_name}": random.choice(QUEUES),
        "{high_lag}":   str(random.randint(10000, 100000)),
        "{cpu_high}":   str(random.randint(90, 100)),
        "{mem_high}":   str(random.randint(88, 99)),
        "{duration}":   str(random.randint(60, 600)),
        "{msg_id}":     f"msg_{random.randint(10000, 99999)}",
    }
    for k, v in replacements.items():
        template = template.replace(k, v)
    return template


# ─── Public API ───────────────────────────────────────────────────────────────

def generate_logs(
    num_normal: int = 8_000,
    num_anomaly: int = 800,
    seed: int = 42,
) -> List[Dict]:
    """Return a chronologically-sorted list of log-entry dicts.

    Each entry has keys:
        timestamp (str), level (str), component (str),
        message (str), raw (str), is_anomaly (int 0/1)
    """
    random.seed(seed)

    start_time = datetime(2024, 1, 1, 0, 0, 0)
    entries: List[Dict] = []

    # ── Generate normal logs ──────────────────────────────────────────────────
    t = start_time
    for _ in range(num_normal):
        t += timedelta(seconds=random.uniform(0.1, 5.0))
        template = random.choice(NORMAL_TEMPLATES)
        message  = _fill_normal(template)
        parts    = _parse_message(message)
        entries.append({
            "timestamp":  t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "level":      parts["level"],
            "component":  parts["component"],
            "message":    parts["body"],
            "raw":        f"{t.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} {message}",
            "is_anomaly": 0,
        })

    # ── Generate anomalous logs ───────────────────────────────────────────────
    t2 = start_time + timedelta(seconds=random.uniform(10, 100))
    for _ in range(num_anomaly):
        t2 += timedelta(seconds=random.uniform(0.1, 20.0))
        template = random.choice(ANOMALY_TEMPLATES)
        message  = _fill_anomaly(template)
        parts    = _parse_message(message)
        entries.append({
            "timestamp":  t2.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "level":      parts["level"],
            "component":  parts["component"],
            "message":    parts["body"],
            "raw":        f"{t2.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} {message}",
            "is_anomaly": 1,
        })

    # Sort by timestamp so the stream looks realistic
    entries.sort(key=lambda e: e["timestamp"])
    return entries


def save_logs_to_file(logs: List[Dict], path: str) -> None:
    """Write raw log strings to a plain-text .log file, one entry per line."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for entry in logs:
            fh.write(entry["raw"] + "\n")


# ─── Internal helpers ─────────────────────────────────────────────────────────

_MSG_RE = re.compile(r"^(INFO|DEBUG|WARN|WARNING|ERROR|CRITICAL)\s+\[([^\]]+)\]\s+(.+)$")


def _parse_message(message: str) -> Dict[str, str]:
    """Extract level, component, body from a raw message string."""
    m = _MSG_RE.match(message)
    if m:
        return {"level": m.group(1), "component": m.group(2), "body": m.group(3)}
    return {"level": "INFO", "component": "unknown", "body": message}
