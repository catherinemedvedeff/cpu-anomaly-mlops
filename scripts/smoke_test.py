"""Проверка работоспособности запущенного FastAPI-сервиса."""

import argparse
import json
import sys
from urllib.request import Request, urlopen


def request_json(port, path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    with urlopen(request, timeout=10) as response:
        if response.status != 200:
            raise ValueError(f"{path}: HTTP {response.status}")
        return json.load(response)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--expected-version", type=int)
    args = parser.parse_args()

    try:
        # Проверка готовности сервиса
        health = request_json(args.port, "/health")
        check(
            health["status"] == "ok" and health["model_loaded"] is True,
            "Model is not ready",
        )
        print("PASS: /health")

        # Проверка загруженной версии
        version = request_json(args.port, "/version")
        check(
            version["model_version"] > 0
            and bool(version["model_name"])
            and bool(version["run_id"]),
            "Invalid model metadata",
        )

        if args.expected_version is not None:
            check(
                version["model_version"] == args.expected_version,
                f"Expected version {args.expected_version}, "
                f"got {version['model_version']}",
            )

        print(f"PASS: /version — {json.dumps(version)}")

        # Проверка предсказания на шести измерениях
        payload = {
            "telemetry": [
                {
                    "timestamp": f"2026-01-12T00:{i:02d}:00Z",
                    "cpu_utilization": float(i * 10),
                }
                for i in range(6)
            ]
        }

        result = request_json(args.port, "/predict", payload)

        check(
            result["model_version"] == version["model_version"],
            "Prediction model version mismatch",
        )
        check(bool(result["request_id"]), "Missing request ID")
        check(result["excluded_count"] == 5, "Incorrect warm-up count")
        check(len(result["predictions"]) == 1, "Incorrect prediction count")

        prediction = result["predictions"][0]

        check(prediction["source_index"] == 5, "Incorrect source index")
        check(0 <= prediction["score"] <= 1, "Invalid anomaly score")
        check(prediction["prediction"] in (0, 1), "Invalid prediction")

        print(f"PASS: /predict — {json.dumps(result)}")

    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1

    print("Smoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())