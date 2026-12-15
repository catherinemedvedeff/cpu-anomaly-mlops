"""Метрики Prometheus для одного процесса FastAPI и обслуживаемой модели."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

import mlflow
from prometheus_client import CollectorRegistry, Counter, Histogram, Info, ProcessCollector
from prometheus_client.core import GaugeMetricFamily

from .config import Settings


LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10)
EVAL_KEYS = ("f1", "precision", "recall", "fpr", "average_precision")
EVAL_REFRESH_SECONDS = 300


def load_eval_metrics(run_id):
    uri = Settings.from_env().tracking_uri
    client = mlflow.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    if (
        run.info.run_id != run_id or run.info.status != "FINISHED"
        or run.info.lifecycle_stage != "active" or not run.data.tags.get("eval.dataset_version")
    ):
        raise ValueError("No completed evaluation for the serving run")
    # В последнем отчёте также записаны неопределённые значения. История метрик MLflow
    # может сохранить прежнее значение, если при новой оценке метрика не определена.
    with TemporaryDirectory() as directory:
        report = client.download_artifacts(run_id, "evaluation/eval/metrics.json", directory)
        values = json.loads(Path(report).read_text(encoding="utf-8"))["metrics"]
    result = {}
    support = {
        "precision": values["tp"] + values["fp"],
        "recall": values["tp"] + values["fn"],
        "f1": 2 * values["tp"] + values["fp"] + values["fn"],
    }
    for key in EVAL_KEYS:
        value = values[key]
        if value is None or not support.get(key, 1):
            continue
        if (
            type(value) not in (int, float) or not 0 <= value <= 1
            or not math.isclose(value, run.data.metrics.get(f"eval.{key}", math.nan), abs_tol=1e-12)
        ):
            raise ValueError("Evaluation artifact does not match the tracked metrics")
        result[key] = value
    return result


class ServiceMetrics:
    def __init__(self, version):
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        self.version = str(version)
        self.eval_snapshot = None
        self.registry.register(self)
        Info("cpu_anomaly_model", "Actually loaded model", registry=self.registry).info({"version": self.version})
        self.requests = Counter(
            "cpu_anomaly_http_requests", "HTTP requests by route and status class",
            ("route", "status_class"), registry=self.registry,
        )
        self.request_duration = Histogram(
            "cpu_anomaly_http_request_duration_seconds", "HTTP processing time",
            ("route",), buckets=LATENCY_BUCKETS, registry=self.registry,
        )
        for route in ("/predict", "/version", "other"):
            self.request_duration.labels(route)
            for status_class in ("1xx", "2xx", "3xx", "4xx", "5xx", "other"):
                self.requests.labels(route, status_class)
        self.inference_duration = Histogram(
            "cpu_anomaly_inference_duration_seconds", "Time inside model.predict including failed calls",
            buckets=LATENCY_BUCKETS, registry=self.registry,
        )
        self.input_points = Counter(
            "cpu_anomaly_inference_input_points", "Input measurements passed to model.predict", registry=self.registry,
        )
        self.predictions = Counter(
            "cpu_anomaly_predictions", "Predicted measurements after warm-up",
            ("class",), registry=self.registry,
        )
        for label in ("normal", "anomaly"):
            self.predictions.labels(label)
        self.scores = Histogram(
            "cpu_anomaly_anomaly_score", "Anomaly scores from successful predictions",
            buckets=(0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1),
            registry=self.registry,
        )

    def collect(self):
        snapshot = self.eval_snapshot
        if snapshot is None:
            return
        values, fetched_at = snapshot
        quality = GaugeMetricFamily(
            "cpu_anomaly_eval_quality", "Confirmed MLflow eval metrics for the serving model",
            labels=("version", "metric"),
        )
        for key, value in values.items():
            quality.add_metric((self.version, key), value)
        yield quality
        yield GaugeMetricFamily(
            "cpu_anomaly_eval_fetched_timestamp_seconds", "Time the MLflow evaluation was last verified",
            value=fetched_at,
        )

    def refresh_eval(self, run_id, logger):
        stop = Event()

        def refresh():
            while not stop.is_set():
                try:
                    self.eval_snapshot = load_eval_metrics(run_id), time.time()
                except Exception:
                    # Ошибки SDK могут содержать учётные данные, URL или тела ответов.
                    logger.warning("eval_monitoring_refresh_failed")
                stop.wait(EVAL_REFRESH_SECONDS)

        try:
            Thread(target=refresh, name="eval-monitoring", daemon=True).start()
        except RuntimeError:
            logger.warning("eval_monitoring_start_failed")
        return stop
