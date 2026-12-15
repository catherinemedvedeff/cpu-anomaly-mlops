import importlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app import model_loader
from src.features import FEATURES_V1, MIN_PERIODS, WINDOWS
from src.mlflow_model import CpuAnomalyModel

MODEL = {"name": "test-detector", "version": 17, "run_id": "test-run"}
SECRET = "synthetic-password-and-token"
RAW_ERROR = f"Raw backend exception containing {SECRET}"


def telemetry(count=6):
    start = datetime(2026, 1, 12, tzinfo=timezone.utc)
    return [
        {"timestamp": (start + timedelta(minutes=index)).isoformat(), "cpu_utilization": min(index * 10, 100)}
        for index in range(count)
    ]


class StubClassifier:
    feature_names_in_ = np.array(FEATURES_V1)
    classes_ = np.array([0, 1])

    def predict_proba(self, features):
        score = features["cpu_utilization"].to_numpy() / 100
        return np.column_stack((1 - score, score))


@pytest.fixture
def service(monkeypatch, caplog):
    from app.main import app, logger

    wrapper = CpuAnomalyModel()
    wrapper.artifact = {
        "model": StubClassifier(),
        "feature_names": FEATURES_V1,
        "preprocessing": {"windows": WINDOWS, "min_periods": MIN_PERIODS},
        "threshold": 0.55,
    }
    predict = Mock(side_effect=lambda frame: wrapper.predict(None, frame))
    load = Mock(return_value=(SimpleNamespace(predict=predict), MODEL.copy()))
    monkeypatch.setattr(model_loader, "load_model", load)
    monkeypatch.setattr("app.metrics.load_eval_metrics", Mock(return_value={}))
    logger.addHandler(caplog.handler)
    try:
        with TestClient(app) as client:
            yield client, predict, load
    finally:
        logger.removeHandler(caplog.handler)


def test_import_does_not_load_model(monkeypatch):
    load = Mock()
    monkeypatch.setattr(model_loader, "load_model", load)
    importlib.reload(importlib.import_module("app.main"))
    load.assert_not_called()


def test_startup_error_is_safe_and_blocks_service(monkeypatch, capsys):
    from app.main import app

    load = Mock(side_effect=RuntimeError(RAW_ERROR))
    monkeypatch.setattr(model_loader, "load_model", load)
    with pytest.raises(RuntimeError, match="^Could not load the published model$") as failure:
        with TestClient(app):
            pytest.fail("The service started without a model")
    load.assert_called_once_with()
    assert failure.value.__suppress_context__
    logs = capsys.readouterr().out
    assert "model_load_failed" in logs
    assert RAW_ERROR not in logs and SECRET not in logs


def test_health_and_version_use_model_loaded_once(service, caplog):
    client, predict, load = service
    for _ in range(2):
        health = client.get("/health")
        version = client.get("/version")
        assert health.status_code == version.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}
        assert version.json() == {"model_name": MODEL["name"], "model_version": MODEL["version"], "run_id": MODEL["run_id"]}
    load.assert_called_once_with()
    predict.assert_not_called()
    assert f"model_loaded model_name={MODEL['name']!r} model_version={MODEL['version']} run_id={MODEL['run_id']!r}" in [
        record.getMessage() for record in caplog.get_records("setup")
    ]


def metric_sample(exposition, name, **labels):
    for family in text_string_to_metric_families(exposition):
        for sample in family.samples:
            if sample.name == name and sample.labels == labels:
                return sample.value
    return None


def test_metrics_export_serving_version_and_successful_inference(service):
    client, _, _ = service
    before = client.get("/metrics")
    assert before.status_code == 200 and before.headers["content-type"].startswith("text/plain")
    assert metric_sample(before.text, "cpu_anomaly_model_info", version="17") == 1
    assert metric_sample(before.text, "cpu_anomaly_http_requests_total", route="/predict", status_class="2xx") == 0
    assert metric_sample(before.text, "cpu_anomaly_http_request_duration_seconds_count", route="/predict") == 0
    assert metric_sample(before.text, "cpu_anomaly_inference_duration_seconds_count") == 0
    client.get("/health")
    response = client.post("/predict", json={"telemetry": telemetry(7)})
    assert response.status_code == 200
    after = client.get("/metrics").text
    assert metric_sample(after, "cpu_anomaly_http_requests_total", route="/predict", status_class="2xx") == 1
    assert metric_sample(after, "cpu_anomaly_http_request_duration_seconds_count", route="/predict") == 1
    assert metric_sample(after, "cpu_anomaly_http_requests_total", route="other", status_class="2xx") == 0
    assert metric_sample(after, "cpu_anomaly_inference_duration_seconds_count") == 1
    assert metric_sample(after, "cpu_anomaly_inference_input_points_total") == 7
    assert metric_sample(after, "cpu_anomaly_predictions_total", **{"class": "anomaly"}) == 1
    assert metric_sample(after, "cpu_anomaly_predictions_total", **{"class": "normal"}) == 1
    assert metric_sample(after, "cpu_anomaly_anomaly_score_count") == 2
    assert MODEL["run_id"] not in after and telemetry()[0]["timestamp"] not in after
    assert response.headers["X-Request-ID"] not in after


def test_predict_keeps_source_indices_and_excludes_chronological_warmup(service, caplog):
    client, predict, load = service
    points = telemetry(8)
    order = [6, 0, 5, 1, 4, 7, 3, 2]
    payload = [points[index] for index in order]
    response = client.post("/predict", json={"telemetry": payload})
    assert response.status_code == 200
    result = response.json()
    assert result.keys() == {"request_id", "model_version", "processing_ms", "excluded_count", "predictions"}
    assert result["request_id"] == response.headers["X-Request-ID"]
    assert result["model_version"] == MODEL["version"]
    assert result["processing_ms"] >= 0
    assert result["excluded_count"] == 5
    assert result["predictions"] == [
        {"source_index": index, "timestamp": payload[index]["timestamp"], "score": score, "prediction": label}
        for index, score, label in ((0, 0.6, 1), (2, 0.5, 0), (5, 0.7, 1))
    ]
    predict.assert_called_once()
    load.assert_called_once_with()
    logs = caplog.text
    assert f"request_id={result['request_id']} method=POST route=/predict status=200 processing_ms=" in logs
    assert "model_version=17 input_count=8 prediction_count=3 excluded_count=5 anomaly_count=2" in logs
    assert payload[0]["timestamp"] not in logs


@pytest.mark.parametrize("count", [6, 1440])
def test_predict_accepts_length_boundaries(service, count):
    client, _, _ = service
    response = client.post("/predict", json={"telemetry": telemetry(count)})
    assert response.status_code == 200
    assert response.json()["excluded_count"] == 5
    assert len(response.json()["predictions"]) == count - 5


def assert_invalid(service, payload):
    client, predict, _ = service
    response = client.post("/predict", content=json.dumps(payload), headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.headers["X-Request-ID"]
    assert response.json()["detail"][0]["msg"] == "Invalid request"
    predict.assert_not_called()
    return response


@pytest.mark.parametrize("count", [0, 5, 1441])
def test_invalid_length_does_not_call_model(service, count):
    assert_invalid(service, {"telemetry": telemetry(count)})


@pytest.mark.parametrize("value", [-0.01, 100.01, True, "42", None, float("nan"), float("inf")])
def test_invalid_cpu_does_not_call_model(service, value):
    points = telemetry()
    points[0]["cpu_utilization"] = value
    assert_invalid(service, {"telemetry": points})


@pytest.mark.parametrize("field", ["timestamp", "cpu_utilization"])
def test_missing_measurement_field_does_not_call_model(service, field):
    points = telemetry()
    del points[0][field]
    assert_invalid(service, {"telemetry": points})


def test_missing_telemetry_does_not_call_model(service):
    assert_invalid(service, {})


def test_extra_measurement_field_does_not_call_model(service):
    points = telemetry()
    points[0]["is_anomaly"] = 1
    assert_invalid(service, {"telemetry": points})


@pytest.mark.parametrize("timestamp", [SECRET, 1768176000, "2026-01-12T03:01:00+03:00", "2026-01-12T00:00:30Z"])
def test_invalid_duplicate_or_irregular_timestamp_does_not_call_model(service, timestamp, caplog):
    points = telemetry()
    points[0]["timestamp"] = timestamp
    response = assert_invalid(service, {"telemetry": points})
    assert "model_version=17 input_count=6" in caplog.text
    assert SECRET not in response.text + caplog.text


def test_inference_error_is_safe_and_logged(service, caplog):
    client, predict, _ = service
    predict.side_effect = RuntimeError(RAW_ERROR)
    response = client.post("/predict", json={"telemetry": telemetry()})
    assert response.status_code == 500
    assert response.json() == {"detail": "Inference failed"}
    predict.assert_called_once()
    logs = caplog.text
    request_id = response.headers["X-Request-ID"]
    assert f"request_id={request_id} method=POST route=/predict status=500 processing_ms=" in logs
    assert "model_version=17 input_count=6" in logs
    for content in (logs, response.text):
        assert RAW_ERROR not in content and SECRET not in content and "Traceback" not in content
    exposition = client.get("/metrics").text
    assert metric_sample(exposition, "cpu_anomaly_http_requests_total", route="/predict", status_class="5xx") == 1
    assert metric_sample(exposition, "cpu_anomaly_inference_duration_seconds_count") == 1
    assert metric_sample(exposition, "cpu_anomaly_anomaly_score_count") == 0
    assert RAW_ERROR not in exposition


def test_success_and_validation_error_have_unique_safe_logged_ids(service, caplog):
    client, _, _ = service
    healthy = client.get("/health", params={"password": SECRET}, headers={"X-Request-ID": SECRET})
    invalid = assert_invalid(service, {"telemetry": SECRET})
    health_id, invalid_id = (response.headers["X-Request-ID"] for response in (healthy, invalid))
    assert health_id != invalid_id
    logs = caplog.text
    assert f"request_id={health_id} method=GET route=/health status=200 processing_ms=" in logs
    assert f"request_id={invalid_id} method=POST route=/predict status=422 processing_ms=" in logs
    assert "model_version=17" in logs
    assert SECRET not in logs + healthy.text + invalid.text
    exposition = client.get("/metrics").text
    assert metric_sample(exposition, "cpu_anomaly_http_requests_total", route="/predict", status_class="4xx") == 1
    assert metric_sample(exposition, "cpu_anomaly_inference_duration_seconds_count") == 0
    assert SECRET not in exposition and invalid_id not in exposition


def test_malformed_json_is_422(service):
    client, predict, _ = service
    response = client.post("/predict", content=b'{"telemetry": ', headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.headers["X-Request-ID"]
    predict.assert_not_called()


@pytest.mark.parametrize("key,value", [("MODEL_NAME", ""), ("MODEL_NAME", "bad/name"),
                                       ("MODEL_ALIAS", ""), ("MODEL_ALIAS", "latest"),
                                       ("MODEL_ALIAS", "v12"), ("MODEL_ALIAS", "bad/alias")])
def test_settings_require_valid_model_uri_parts(monkeypatch, key, value):
    from app.config import Settings
    from src.tracking import TrackingError

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MODEL_NAME", "test-detector")
    monkeypatch.setenv("MODEL_ALIAS", "production")
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    monkeypatch.setenv(key, value)
    with pytest.raises(TrackingError, match=key):
        Settings.from_env()
