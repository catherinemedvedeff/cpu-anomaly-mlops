"""Нагрузочная проверка FastAPI через loopback VPS с ограничением интенсивности."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re
from statistics import mean, quantiles
import subprocess
import sys
from threading import Event, Thread
import time


CASES = (("small", 6), ("typical", 60), ("maximum", 1440))


def payload(size):
    return json.dumps({"telemetry": [
        {"timestamp": f"2026-01-01T{i // 60:02d}:{i % 60:02d}:00Z", "cpu_utilization": float(35 + i % 30)}
        for i in range(size)
    ]}).encode()


def request(port, path, body=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    start = time.perf_counter()
    try:
        connection.request(
            "GET" if body is None else "POST", path, body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        data = response.read()
        return str(response.status), time.perf_counter() - start, data
    except (HTTPException, OSError):
        return "transport_error", time.perf_counter() - start, b""
    finally:
        connection.close()


def memory_bytes(value):
    number, unit = re.fullmatch(r"([0-9.]+)([A-Za-z]+)", value).groups()
    scale = {"B": 1, "kB": 1000, "MB": 1000**2, "GB": 1000**3,
             "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4}
    return round(float(number) * scale[unit])


def sample_docker(container, stop, samples):
    while not stop.is_set():
        try:
            result = subprocess.run(
                ["docker", "stats", "--no-stream", "--format", "{{json .}}", container],
                capture_output=True, text=True, timeout=6, check=True, stdin=subprocess.DEVNULL,
            )
            sample = json.loads(result.stdout)
            samples.append((
                float(sample["CPUPerc"].removesuffix("%")),
                memory_bytes(sample["MemUsage"].split(" / ", 1)[0].strip()),
            ))
        except (OSError, ValueError, AttributeError, KeyError, subprocess.SubprocessError):
            pass
        stop.wait(2)


def scenario(port, size, requests, workers, rate, container):
    body = payload(size)

    def predict():
        return request(port, "/predict", body)[:2]

    samples = []
    stop = Event()
    sampler = None
    if container:
        sampler = Thread(target=sample_docker, args=(container, stop, samples), daemon=True)
        sampler.start()
    responses = []
    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []
            last_start = start - 1 / rate
            for _ in range(requests):
                if len(pending) == workers:
                    responses.append(pending.pop(0).result())
                delay = last_start + 1 / rate - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                last_start = time.perf_counter()
                pending.append(pool.submit(predict))
            responses.extend(future.result() for future in pending)
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        if sampler is not None:
            sampler.join()
    latency_ms = [duration * 1000 for _, duration in responses]
    percentiles = quantiles(latency_ms, n=100, method="inclusive") if requests > 1 else latency_ms * 99
    statuses = {}
    for status, _ in responses:
        statuses[status] = statuses.get(status, 0) + 1
    failures = requests - statuses.get("200", 0)
    return {
        "points": size, "workers": workers, "requested_max_rps": rate,
        "requests": requests, "seconds": elapsed, "requests_per_second": requests / elapsed,
        "mean_ms": mean(latency_ms), "p50_ms": percentiles[49], "p95_ms": percentiles[94],
        "p99_ms": percentiles[98], "errors": failures, "error_ratio": failures / requests,
        "statuses": statuses,
        "docker_samples": len(samples),
        "docker_peak_cpu_percent": max((cpu for cpu, _ in samples), default=None),
        "docker_peak_memory_bytes": max((memory for _, memory in samples), default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=30, help="requests per scenario (1–200)")
    parser.add_argument("--workers", type=int, default=3, help="parallel phase workers (2–8)")
    parser.add_argument("--max-rps", type=float, default=3, help="request starts per second (0.5–10)")
    parser.add_argument("--container", help="FastAPI container ID for docker stats")
    parser.add_argument("--output", type=Path, help="optional JSON file")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.requests <= 200 or not 2 <= args.workers <= 8:
        parser.error("port, requests or workers are outside the allowed range")
    if not 0.5 <= args.max_rps <= 10:
        parser.error("--max-rps must be between 0.5 and 10")
    if args.container is not None and not re.fullmatch(r"[a-f0-9]{12,64}", args.container):
        parser.error("--container must be a Docker container ID")
    version_status, _, version_data = request(args.port, "/version")
    if version_status != "200":
        parser.exit(1, f"Could not verify the starting service version ({version_status}).\n")
    version = json.loads(version_data)
    invalid, _, _ = request(args.port, "/predict", b'{"telemetry":[]}')
    report = {"version": version, "invalid_input_status": invalid, "scenarios": []}
    for name, size in CASES:
        for workers in (1, args.workers):
            print(f"{name}: {size} points, {workers} worker(s)", flush=True, file=sys.stderr)
            report["scenarios"].append({
                "case": name,
                **scenario(args.port, size, args.requests, workers, args.max_rps, args.container),
            })
    status_after, _, data_after = request(args.port, "/version")
    report["version_unchanged"] = status_after == "200" and json.loads(data_after) == version
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return int(
        invalid != "422" or not report["version_unchanged"]
        or any(case["errors"] or (args.container and not case["docker_samples"]) for case in report["scenarios"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
