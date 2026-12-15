"""Оценка сохранённой модели с её фиксированными признаками и порогом классификации."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from . import tracking
from .inference import score_validated_telemetry
from .preprocessing import ANOMALY_TYPES, load_dataset, validate_scenarios

DEFAULT_MODEL = Path("artifacts/model.joblib")
DEFAULT_METRICS = Path("artifacts/metrics.json")
EVAL_DATASET = Path("data/eval.csv")
EVAL_SCENARIOS = Path("eval/scenarios.json")


def calculate_metrics(data, scored):
    """Агрегирует оценённые строки и учитывает метки, исключённые при warm-up."""
    y = scored["is_anomaly"]
    predictions = scored["prediction"]
    if scored.empty:
        tn = fp = fn = tp = 0
    else:
        counts = confusion_matrix(y, predictions, labels=[0, 1])
        tn, fp, fn, tp = map(int, counts.ravel())
    metrics = {
        "f1": f1_score(y, predictions, zero_division=0) if len(scored) else None,
        "precision": precision_score(y, predictions, zero_division=0) if len(scored) else None,
        "recall": recall_score(y, predictions, zero_division=0) if len(scored) else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "average_precision": average_precision_score(y, scored["score"]) if tp + fn else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
    recall_by_type = {}
    for anomaly_type in ANOMALY_TYPES:
        detected = predictions[y.eq(1) & scored["anomaly_type"].eq(anomaly_type)]
        recall_by_type[anomaly_type] = {
            "support": len(detected),
            "recall": float(detected.mean()) if len(detected) else None,
        }

    raw_anomalies = int(data["is_anomaly"].sum())
    evaluated_anomalies = tp + fn
    return {
        "observations": {
            "raw": len(data),
            "evaluated": len(scored),
            "excluded": len(data) - len(scored),
            "raw_anomalies": raw_anomalies,
            "evaluated_anomalies": evaluated_anomalies,
            "excluded_anomalies": raw_anomalies - evaluated_anomalies,
        },
        "metrics": metrics,
        "recall_by_type": recall_by_type,
    }


def _scenarios_for(dataset, scenarios_path):
    if scenarios_path is None and dataset.resolve() == EVAL_DATASET.resolve():
        return EVAL_SCENARIOS
    return scenarios_path


def evaluate(model_path=DEFAULT_MODEL, dataset_path="data/validation.csv", output_path=DEFAULT_METRICS, *,
             scenarios_path=None):
    """Оценивает один CSV и сохраняет метрики и результаты по строкам для сценарных данных."""
    dataset = Path(dataset_path)
    output = Path(output_path)
    scenarios_path = _scenarios_for(dataset, scenarios_path)
    inputs = [Path(model_path), dataset]
    if scenarios_path is not None:
        inputs.append(Path(scenarios_path))
    if output.resolve() in {file.resolve() for file in inputs}:
        raise ValueError("Metrics output must differ from the input files")

    artifact = joblib.load(model_path)
    feature_names = artifact["feature_names"]
    threshold = artifact["threshold"]

    data = load_dataset(dataset, labeled=True)
    if scenarios_path is not None:
        validate_scenarios(data, scenarios_path)
    scored = score_validated_telemetry(data, artifact)

    result = {
        "dataset": str(dataset),
        "feature_version": artifact["feature_version"],
        "feature_names": feature_names,
        "threshold": threshold,
        **calculate_metrics(data, scored),
    }
    if "scenario_id" in data:
        scenarios = []
        for scenario_id, observations in data.groupby("scenario_id", sort=False):
            scenario_scored = scored.loc[scored["scenario_id"].eq(scenario_id)]
            scenarios.append({
                "scenario_id": scenario_id,
                **calculate_metrics(observations, scenario_scored),
                "predictions": [
                    {"source_index": int(index), "timestamp": timestamp.isoformat(),
                     "score": float(score), "prediction": int(prediction)}
                    for index, timestamp, score, prediction in scenario_scored[
                        ["timestamp", "score", "prediction"]
                    ].itertuples(name=None)
                ],
            })
        result["scenarios"] = scenarios

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def evaluate_with_tracking(model_path, dataset_path, output_path, run_id, *, scenarios_path=None, airflow=None):
    """Оценивает снимок модели и записывает метрики в её существующий MLflow run."""
    model = Path(model_path)
    dataset = Path(dataset_path)
    output = Path(output_path)
    if output.resolve() == model.resolve():
        raise ValueError("Metrics output must differ from the input files")
    scenarios_path = _scenarios_for(dataset, scenarios_path)
    prefix, versions = tracking.evaluation_input_versions(dataset, scenarios_path)
    tags = tracking.evaluation_metadata(prefix, versions, {
        "model_path": str(model),
        "dataset_path": str(dataset),
        "output_path": str(output),
        "run_id": run_id,
        "scenarios_path": str(scenarios_path) if scenarios_path is not None else None,
    }, airflow=airflow)
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "model.joblib"
        shutil.copyfile(model, snapshot)
        with tracking.evaluation_run(run_id, snapshot, prefix, versions) as (client, model_id):
            result = evaluate(snapshot, dataset, output, scenarios_path=scenarios_path)
            if tracking.evaluation_input_versions(dataset, scenarios_path) != (prefix, versions):
                raise tracking.TrackingError("Evaluation data or scenario manifest changed during the run")
            tracking.log_evaluation(client, run_id, prefix, tags, result, output, model_id=model_id)
    return result
