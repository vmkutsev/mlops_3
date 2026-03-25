from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Thread

import httpx
import psutil

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import BASELINE_PORT, DYNAMIC_PORT, HOST, ONNX_PORT


SAMPLE_TEXTS = [
    "categorize: В Ярославской области разрешили работу бань, но без посетителей.",
    "paraphrase: Ярославским баням разрешили работать без посетителей.",
    "search_query: Сколько программистов нужно, чтобы вкрутить лампочку?",
    "search_document: Чтобы вкрутить лампочку, требуется три программиста.",
    "categorize_entailment: Женщину доставили в больницу, врачи борются за ее жизнь.",
]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int((len(ordered) - 1) * q)
    return ordered[idx]


def monitor_process(pid: int, stop: Event, out: dict[str, float]) -> None:
    proc = psutil.Process(pid)
    cpu_samples: list[float] = []
    peak_rss_mb = 0.0
    proc.cpu_percent(interval=None)
    while not stop.is_set():
        cpu_samples.append(proc.cpu_percent(interval=0.2))
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss_mb)
    out["cpu_avg_percent"] = statistics.mean(cpu_samples) if cpu_samples else 0.0
    out["rss_peak_mb"] = peak_rss_mb


async def wait_health(base_url: str, timeout_s: float = 90.0) -> None:
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.perf_counter() - started < timeout_s:
            try:
                response = await client.get(f"{base_url}/health")
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"Service is not healthy: {base_url}")


async def run_load(
    base_url: str,
    endpoint: str,
    total_requests: int,
    concurrency: int,
    warmup_requests: int,
) -> dict[str, float]:
    latencies_ms: list[float] = []
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=30.0) as client:
        for i in range(warmup_requests):
            text = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
            payload = {"text": text} if endpoint == "/embed_one" else {"texts": [text]}
            await client.post(f"{base_url}{endpoint}", json=payload)

        async def single_request(i: int) -> None:
            text = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
            payload = {"text": text} if endpoint == "/embed_one" else {"texts": [text]}
            async with semaphore:
                start = time.perf_counter()
                response = await client.post(f"{base_url}{endpoint}", json=payload)
                elapsed_ms = (time.perf_counter() - start) * 1000
                response.raise_for_status()
                latencies_ms.append(elapsed_ms)

        started = time.perf_counter()
        await asyncio.gather(*(single_request(i) for i in range(total_requests)))
        elapsed_s = time.perf_counter() - started

    return {
        "requests": float(total_requests),
        "concurrency": float(concurrency),
        "throughput_rps": total_requests / max(elapsed_s, 1e-9),
        "latency_mean_ms": statistics.mean(latencies_ms),
        "latency_p50_ms": percentile(latencies_ms, 0.50),
        "latency_p95_ms": percentile(latencies_ms, 0.95),
    }


def benchmark_service(
    app_path: str,
    port: int,
    endpoint: str,
    total_requests: int,
    concurrency: int,
    warmup_requests: int,
) -> dict[str, float]:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        app_path,
        "--host",
        HOST,
        "--port",
        str(port),
        "--log-level",
        "error",
    ]
    proc = subprocess.Popen(cmd)
    base_url = f"http://{HOST}:{port}"
    monitor_state: dict[str, float] = {}
    stop_event = Event()
    monitor_thread = Thread(target=monitor_process, args=(proc.pid, stop_event, monitor_state), daemon=True)
    monitor_thread.start()

    try:
        asyncio.run(wait_health(base_url))
        metrics = asyncio.run(run_load(base_url, endpoint, total_requests, concurrency, warmup_requests))
    finally:
        stop_event.set()
        monitor_thread.join(timeout=2.0)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    metrics.update(monitor_state)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.json"))
    args = parser.parse_args()

    results = {
        "baseline": benchmark_service(
            app_path="app.service_baseline:app",
            port=BASELINE_PORT,
            endpoint="/embed",
            total_requests=args.requests,
            concurrency=args.concurrency,
            warmup_requests=args.warmup,
        ),
        "onnx": benchmark_service(
            app_path="app.service_onnx:app",
            port=ONNX_PORT,
            endpoint="/embed",
            total_requests=args.requests,
            concurrency=args.concurrency,
            warmup_requests=args.warmup,
        ),
        "onnx_dynamic": benchmark_service(
            app_path="app.service_onnx_dynamic:app",
            port=DYNAMIC_PORT,
            endpoint="/embed_one",
            total_requests=args.requests,
            concurrency=args.concurrency,
            warmup_requests=args.warmup,
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
