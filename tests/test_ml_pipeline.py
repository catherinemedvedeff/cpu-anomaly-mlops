import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import RandomForestClassifier

from src.evaluate import evaluate
from src.features import FEATURES_V3, MIN_PERIODS, WINDOWS
from src.inference import predict_telemetry
from src.train import train


@pytest.mark.parametrize("uri,username,password", [
    ("http://localhost:5000", None, None),
    ("https://mlflow.example.invalid", "synthetic-user", "synthetic-password"),
])
def test_tracking_and_service_use_environment(monkeypatch, uri, username, password):
    import mlflow
    from app.config import Settings
    from src import tracking

    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "  test-cpu-experiment  ")
    monkeypatch.setenv("MODEL_NAME", "test-detector")
    monkeypatch.setenv("MODEL_ALIAS", "production")
    for key, value in (("MLFLOW_TRACKING_USERNAME", username), ("MLFLOW_TRACKING_PASSWORD", password)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    client = Mock()
    client.get_experiment_by_name.return_value = SimpleNamespace(lifecycle_stage="active", experiment_id="1")
    factory = Mock(return_value=client)
    monkeypatch.setattr(mlflow, "MlflowClient", factory)
    assert tracking._connect() == (client, "1")
    factory.assert_called_once_with(tracking_uri=uri)
    client.get_experiment_by_name.assert_called_once_with("test-cpu-experiment")
    settings = Settings.from_env()
    assert settings.tracking_uri == uri
    assert (settings.model_name, settings.model_alias) == ("test-detector", "production")
    assert "synthetic-password" not in repr(settings)


@pytest.mark.parametrize("value", [None, "", " \t"])
def test_tracking_requires_experiment_name(monkeypatch, value):
    import mlflow
    from src import tracking

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///tracking.db")
    if value is None:
        monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", value)
    factory = Mock()
    monkeypatch.setattr(mlflow, "MlflowClient", factory)

    with pytest.raises(tracking.TrackingError, match="^Set MLFLOW_EXPERIMENT_NAME$"):
        tracking._connect()
    factory.assert_not_called()


@pytest.mark.parametrize("uri,username,password,message", [
    ("https://mlflow.example.invalid", "synthetic-user", "", "Set both"),
    ("https://mlflow.example.invalid", "", "synthetic-password", "Set both"),
    ("https://synthetic-user:synthetic-password@mlflow.example.invalid", "", "", "without embedded credentials"),
])
def test_tracking_and_service_reject_unsafe_credentials(monkeypatch, uri, username, password, message):
    import mlflow
    from app.config import Settings
    from src import tracking

    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MODEL_NAME", "test-detector")
    monkeypatch.setenv("MODEL_ALIAS", "production")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", username)
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", password)
    factory = Mock()
    monkeypatch.setattr(mlflow, "MlflowClient", factory)
    for configure in (tracking._connect, Settings.from_env):
        with pytest.raises(tracking.TrackingError, match=message) as error:
            configure()
        assert "synthetic-" not in str(error.value)
    factory.assert_not_called()


def test_training_and_evaluation_tracking_metadata(tmp_path, monkeypatch):
    import mlflow
    from src import tracking
    from src.train import train_with_tracking
    from src.evaluate import evaluate_with_tracking

    # Реальный локальный Tracking и Logged Model, без сервера и без сети.
    project = tracking.ROOT
    (tmp_path / "data").mkdir()
    (tmp_path / "src").mkdir()
    for name in ("uv.lock", "src/preprocessing.py", "src/features.py", "params.yaml"):
        shutil.copyfile(project / name, tmp_path / name)
    train_csv = tmp_path / "data/train.csv"
    eval_csv = tmp_path / "data/eval.csv"
    scenarios = tmp_path / "scenarios.json"
    model, run_id_file = tmp_path / "model.joblib", tmp_path / "run-id.txt"
    minute_telemetry("2026-01-12", 40, 24, {6: 78, 13: 85, 20: 91, 28: 75, 35: 87}).to_csv(train_csv, index=False)
    minute_telemetry("2026-01-13", 32, 29, {2: 82, 9: 78, 17: 90, 26: 85, 30: 81}).assign(
        scenario_id="synthetic").to_csv(eval_csv, index=False)
    scenarios.write_text(json.dumps([{"scenario_id": "synthetic", "anomaly_type": "spike", "expected": {
        "status": "success", "anomaly_present": True, "anomaly_indices": [2, 9, 17, 26, 30],
    }}]), encoding="utf-8")

    monkeypatch.setattr(tracking, "ROOT", tmp_path)
    git = {"git.commit": "a" * 40, "git.dirty": "false"}
    monkeypatch.setattr(tracking, "_git_metadata", lambda: dict(git))
    airflow = {"dag_id": "cpu_anomaly_pipeline", "airflow_run_id": "manual__test"}
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    previous_uri = mlflow.get_tracking_uri()
    experiment_name = "integration-cpu-experiment"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", experiment_name)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "synthetic-user")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "synthetic-password")
    mlflow.set_tracking_uri(uri)
    try:
        client = mlflow.MlflowClient(tracking_uri=uri)
        experiment = client.create_experiment(experiment_name, artifact_location=(tmp_path / "store").as_uri())
        _, run_id, info = train_with_tracking(tmp_path / "params.yaml", train_csv, model, run_id_file, airflow=airflow)
        assert run_id_file.read_text().strip() == run_id
        run = client.get_run(run_id)
        assert run.info.experiment_id == experiment and run.info.status == "FINISHED"
        tags = run.data.tags
        assert tags["git.commit"] == git["git.commit"] and tags["git.dirty"] == "false"
        assert tags["train.dataset_version"] == f"sha256:{hashlib.sha256(train_csv.read_bytes()).hexdigest()}"
        assert tags["train.execution"] == "airflow" and tags["train.function"] == "src.train.train_with_tracking"
        assert tags["train.airflow_dag_id"] == airflow["dag_id"]
        assert tags["train.airflow_run_id"] == airflow["airflow_run_id"]
        assert json.loads(tags["train.parameters"])["dataset_path"] == str(train_csv)
        assert tags["model.sha256"] == tracking.sha256_file(model)
        assert tags["model.id"] == info.model_id
        assert tags["features.version"] == tracking.sha256_file(tmp_path / "src/features.py")
        assert tags["preprocessing.version"] == tracking.sha256_file(tmp_path / "src/preprocessing.py")
        assert tags["python.version"] and tags["library.scikit-learn.version"]
        logged = client.get_logged_model(info.model_id)
        assert logged.source_run_id == run_id and logged.experiment_id == experiment
        metadata = Path(client.download_artifacts(run_id, "training-metadata.json")).read_text(encoding="utf-8")
        assert json.loads(metadata)["model.sha256"] == tags["model.sha256"]
        assert "synthetic-password" not in str(tags) + metadata
        for filename in ("params.yaml", "uv.lock", "model.joblib"):
            downloaded = Path(client.download_artifacts(run_id, filename))
            assert downloaded.read_bytes() == (tmp_path / filename).read_bytes()

        # Оценка записывается в тот же run, в том числе при новом Git SHA и нестандартном имени файла.
        git["git.commit"] = "b" * 40
        custom = tmp_path / "custom.json"
        report = evaluate_with_tracking(model, eval_csv, custom, run_id, scenarios_path=scenarios)
        assert json.loads(custom.read_text(encoding="utf-8")) == report
        run = client.get_run(run_id)
        assert run.info.status == "FINISHED"
        assert run.data.tags["git.commit"] == "a" * 40
        assert run.data.tags["eval.git.commit"] == "b" * 40
        assert run.data.tags["eval.execution"] == "python"
        assert run.data.tags["eval.function"] == "src.evaluate.evaluate_with_tracking"
        assert run.data.tags["eval.dataset_version"] == f"sha256:{hashlib.sha256(eval_csv.read_bytes()).hexdigest()}"
        assert run.data.tags["eval.scenarios_version"] == f"sha256:{hashlib.sha256(scenarios.read_bytes()).hexdigest()}"
        assert run.data.tags["eval.f1_method"] == tracking.EVAL_F1_METHOD
        assert run.data.metrics["eval.f1"] == pytest.approx(report["metrics"]["f1"])
        assert any(metric.key == "eval.f1" and metric.value == run.data.metrics["eval.f1"]
                   for metric in client.get_logged_model(info.model_id).metrics)
        canonical = "evaluation/eval/metrics.json"
        assert json.loads(Path(client.download_artifacts(run_id, canonical)).read_text(encoding="utf-8")) == report
        # Повтор той же оценки разрешён и сохраняется под прежним каноническим именем.
        output = tmp_path / "metrics.json"
        assert evaluate_with_tracking(model, eval_csv, output, run_id, scenarios_path=scenarios) == report
        assert json.loads(Path(client.download_artifacts(run_id, canonical)).read_text(encoding="utf-8")) == report

        # Подмена модели, данных или манифеста не должна заменять уже сохранённую оценку.
        wrong = tmp_path / "wrong.joblib"
        wrong.write_bytes(b"not the trained model")
        with pytest.raises(tracking.TrackingError, match="does not match"):
            evaluate_with_tracking(wrong, eval_csv, output, run_id, scenarios_path=scenarios)
        for path, message in [(eval_csv, "different dataset version"), (scenarios, "scenario manifest version")]:
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with pytest.raises(tracking.TrackingError, match=message):
                evaluate_with_tracking(model, eval_csv, output, run_id, scenarios_path=scenarios)
            path.write_bytes(original)
        assert json.loads(output.read_text(encoding="utf-8")) == report
        after = client.get_run(run_id)
        assert after.info.status == "FINISHED"
        assert after.data.tags["eval.dataset_version"] == run.data.tags["eval.dataset_version"]
        assert after.data.metrics == run.data.metrics
        assert json.loads(Path(client.download_artifacts(run_id, canonical)).read_text(encoding="utf-8")) == report
        assert "synthetic-password" not in str(after.data.tags)
    finally:
        mlflow.set_tracking_uri(previous_uri)


def minute_telemetry(start, count, baseline, spikes):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=count, freq="min", tz="UTC"),
            "cpu_utilization": [spikes.get(i, baseline + i % 7) for i in range(count)],
            "is_anomaly": [int(i in spikes) for i in range(count)],
            "anomaly_type": ["spike" if i in spikes else "normal" for i in range(count)],
        }
    )


def test_v3_pipeline_trains_loads_scores_and_evaluates(tmp_path):
    train_csv = tmp_path / "train.csv"
    eval_csv = tmp_path / "eval.csv"
    config_path = tmp_path / "params.yaml"
    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "metrics.json"

    train_data = minute_telemetry("2026-01-12", 40, 24, {6: 78, 13: 85, 20: 91, 28: 75, 35: 87})
    eval_data = minute_telemetry("2026-01-13", 32, 29, {2: 82, 9: 78, 17: 90, 26: 85, 30: 81})
    # Меняем порядок CSV на обратный, чтобы исходные позиции строк отличались от хронологических.
    eval_data = eval_data.iloc[::-1].reset_index(drop=True).assign(scenario_id="synthetic")
    train_data.to_csv(train_csv, index=False)
    eval_data.to_csv(eval_csv, index=False)

    config = {
        "features": {"version": "v3"},
        "model": {
            "algorithm": "random_forest",
            "n_estimators": 12,
            "max_depth": None,
            "min_samples_leaf": 1,
            "class_weight": "balanced",
            "random_state": 42,
        },
        "prediction": {"threshold": 0.65},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    train(config_path, train_csv, model_path)

    artifact = joblib.load(model_path)
    model = artifact["model"]
    assert isinstance(model, RandomForestClassifier)
    assert model.classes_.tolist() == [0, 1]
    assert len(model.estimators_) == config["model"]["n_estimators"]
    assert model.random_state == config["model"]["random_state"]
    assert artifact["feature_version"] == "v3"
    assert artifact["feature_names"] == model.feature_names_in_.tolist() == FEATURES_V3
    assert artifact["preprocessing"] == {"windows": WINDOWS, "min_periods": MIN_PERIODS}
    assert artifact["threshold"] == config["prediction"]["threshold"]
    assert artifact["training_rows"] == len(train_data) - MIN_PERIODS

    input_columns = ["timestamp", "cpu_utilization", "scenario_id"]
    inputs = pd.read_csv(eval_csv, usecols=input_columns)
    expected_rows = eval_data.sort_values("timestamp").iloc[MIN_PERIODS:]
    scored = predict_telemetry(inputs, artifact)

    assert len(scored) == len(eval_data) - MIN_PERIODS
    pd.testing.assert_frame_equal(scored[input_columns], expected_rows[input_columns])
    scores = scored["score"]
    predictions = scored["prediction"]
    assert np.isfinite(scores).all()
    assert scores.between(0, 1).all()
    assert predictions.isin([0, 1]).all()
    np.testing.assert_array_equal(predictions, (scores >= artifact["threshold"]).astype(int))
    repeated = predict_telemetry(inputs, artifact)
    pd.testing.assert_frame_equal(
        repeated[["score", "prediction"]], scored[["score", "prediction"]], check_exact=True
    )

    report = evaluate(model_path, eval_csv, report_path)

    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert report["feature_version"] == artifact["feature_version"]
    assert report["feature_names"] == artifact["feature_names"]
    assert report["threshold"] == artifact["threshold"]
    assert report["observations"]["evaluated"] == len(scored)
    assert report["observations"]["excluded"] == MIN_PERIODS
    (scenario,) = report["scenarios"]
    assert scenario["scenario_id"] == "synthetic"
    prediction_rows = scenario["predictions"]
    assert [row["source_index"] for row in prediction_rows] == scored.index.tolist()
    assert [row["timestamp"] for row in prediction_rows] == [
        value.isoformat() for value in scored["timestamp"]
    ]
    assert [row["score"] for row in prediction_rows] == scores.tolist()
    assert [row["prediction"] for row in prediction_rows] == predictions.tolist()

    assert sum(report["metrics"][name] for name in ("tp", "tn", "fp", "fn")) == len(scored)
