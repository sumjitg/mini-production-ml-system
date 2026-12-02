"""Empirical latency, throughput and batch-scoring benchmark.

The API benchmark launches a real uvicorn process (not an in-process test
client), waits for readiness, sends sequential and concurrent requests, and
reports p50/p95/p99 latency.  The batch benchmark invokes the production CLI on
a 5,000-row sample and measures end-to-end rows per second.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import httpx
import numpy as np
import pandas as pd

from src.config import (
    FIGURE_DIR,
    LOG_DIR,
    METADATA_PATH,
    MODEL_PATH,
    PROJECT_ROOT as ROOT,
    REPORT_DIR,
    TEST_FILE,
    ensure_directories,
)
from src.plots import plot_batch_throughput, plot_latency
from serving.schemas import raw_row_to_api_payload

LOGGER = logging.getLogger("serving.benchmark")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_health(base_url: str, timeout_seconds: float = 120.0) -> dict:
    deadline = time.perf_counter() + timeout_seconds
    last_error: Exception | None = None
    while time.perf_counter() < deadline:
        try:
            response = httpx.get(f"{base_url}/health", timeout=2.0)
            if response.status_code == 200:
                return response.json()
        except Exception as exc:  # server may still be importing
            last_error = exc
        time.sleep(0.4)
    raise RuntimeError(f"Service did not become healthy: {last_error}")


def start_server(log_path: Path) -> tuple[subprocess.Popen, int, object]:
    port = find_free_port()
    env = os.environ.copy()
    env["MODEL_ARTIFACT"] = str(MODEL_PATH)
    env["MODEL_METADATA"] = str(METADATA_PATH)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "serving.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )
    return process, port, log_handle


def summarize_latencies(latencies_ms: list[float], wall_seconds: float, count: int) -> dict:
    values = np.asarray(latencies_ms, dtype=float)
    return {
        "requests": int(count),
        "elapsed_seconds": round(float(wall_seconds), 4),
        "throughput_rps": round(float(count) / wall_seconds, 2)
        if wall_seconds
        else None,
        "p50_ms": round(float(np.percentile(values, 50)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "p99_ms": round(float(np.percentile(values, 99)), 3),
        "mean_ms": round(float(values.mean()), 3),
        "min_ms": round(float(values.min()), 3),
        "max_ms": round(float(values.max()), 3),
    }


def benchmark_api(base_url: str, requests: int, concurrency: int, seed: int) -> dict:
    test = pd.read_csv(TEST_FILE)
    payload = raw_row_to_api_payload(test.iloc[0].to_dict())

    with httpx.Client(
        base_url=base_url,
        timeout=30.0,
        limits=httpx.Limits(
            max_connections=concurrency + 4,
            max_keepalive_connections=concurrency + 4,
        ),
    ) as client:
        for _ in range(10):
            warmup = client.post("/predict", json=payload)
            if warmup.status_code != 200:
                raise RuntimeError(f"Warm-up failed: {warmup.status_code} {warmup.text}")

        sequential_latencies: list[float] = []
        sequential_errors: list[str] = []
        started = time.perf_counter()
        for _ in range(requests):
            tick = time.perf_counter()
            response = client.post("/predict", json=payload)
            sequential_latencies.append((time.perf_counter() - tick) * 1000)
            if response.status_code != 200:
                sequential_errors.append(f"{response.status_code}: {response.text[:200]}")
        sequential_wall = time.perf_counter() - started

        concurrent_latencies: list[float] = []
        concurrent_errors: list[str] = []

        def one_request(_: int) -> tuple[float, int]:
            tick = time.perf_counter()
            response = client.post("/predict", json=payload)
            latency = (time.perf_counter() - tick) * 1000
            return latency, response.status_code

        concurrent_requests = requests * 2
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for latency, status_code in pool.map(one_request, range(concurrent_requests)):
                concurrent_latencies.append(latency)
                if status_code != 200:
                    concurrent_errors.append(str(status_code))
        concurrent_wall = time.perf_counter() - started

    if sequential_errors:
        raise RuntimeError(f"Sequential errors: {sequential_errors[:3]}")
    if concurrent_errors:
        raise RuntimeError(f"Concurrent errors: {concurrent_errors[:3]}")

    return {
        "endpoint": "/predict",
        "warmup_requests": 10,
        "concurrency": concurrency,
        "sequential": summarize_latencies(
            sequential_latencies, sequential_wall, requests
        ),
        "concurrent": summarize_latencies(
            concurrent_latencies, concurrent_wall, concurrent_requests
        ),
        "latencies_ms": [round(value, 3) for value in sequential_latencies],
    }


def benchmark_batch(batch_rows: int, seed: int, batch_size: int = 512) -> dict:
    scratch = REPORT_DIR / "benchmark_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    input_path = scratch / "benchmark_input.csv"
    output_path = scratch / "benchmark_output.csv"
    summary_path = scratch / "benchmark_batch_summary.json"

    test = pd.read_csv(TEST_FILE)
    sample = test.sample(n=batch_rows, replace=True, random_state=seed).reset_index(
        drop=True
    )
    sample.to_csv(input_path, index=False)

    command = [
        sys.executable,
        str(ROOT / "serving" / "predict_batch.py"),
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--batch-size",
        str(batch_size),
        "--summary",
        str(summary_path),
        "--log-file",
        str(LOG_DIR / "batch_benchmark.log"),
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=600,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(
            f"Batch CLI failed ({completed.returncode}): "
            f"{completed.stdout[-800:]} {completed.stderr[-800:]}"
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "rows": int(len(sample)),
        "batch_size": batch_size,
        "end_to_end_seconds": round(elapsed, 4),
        "end_to_end_rows_per_second": round(len(sample) / elapsed, 2),
        "cli_internal_seconds": summary["elapsed_seconds"],
        "cli_internal_rows_per_second": summary["rows_per_second"],
        "degraded_rows": summary["degraded_rows"],
        "warnings": summary["warnings"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the churn serving system")
    parser.add_argument("--api-requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch-rows", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-api", action="store_true")
    parser.add_argument("--skip-batch", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    result: dict = {}
    server_process = None
    log_handle = None

    try:
        if not args.skip_api:
            LOGGER.info("Starting benchmark server ...")
            server_process, port, log_handle = start_server(
                LOG_DIR / "benchmark_server.log"
            )
            base_url = f"http://127.0.0.1:{port}"
            health = wait_for_health(base_url)
            LOGGER.info("Service healthy: %s", health)
            api = benchmark_api(base_url, args.api_requests, args.concurrency, args.seed)
            result["api"] = api
            (REPORT_DIR / "benchmark_api.json").write_text(
                json.dumps({**api, "health": health}, indent=2), encoding="utf-8"
            )
            plot_latency(
                {
                    "p50": api["sequential"]["p50_ms"],
                    "p95": api["sequential"]["p95_ms"],
                    "p99": api["sequential"]["p99_ms"],
                },
                api["latencies_ms"],
                api["sequential"]["throughput_rps"],
                FIGURE_DIR / "latency.png",
            )

        if not args.skip_batch:
            LOGGER.info("Benchmarking batch CLI on %d rows ...", args.batch_rows)
            batch = benchmark_batch(args.batch_rows, args.seed, args.batch_size)
            result["batch"] = batch
            (REPORT_DIR / "benchmark_batch.json").write_text(
                json.dumps(batch, indent=2), encoding="utf-8"
            )
            plot_batch_throughput(
                batch["end_to_end_rows_per_second"],
                batch["rows"],
                FIGURE_DIR / "batch_throughput.png",
            )

        (REPORT_DIR / "benchmark_summary.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
        return 0
    finally:
        if server_process is not None:
            server_process.terminate()
            try:
                server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_process.kill()
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
