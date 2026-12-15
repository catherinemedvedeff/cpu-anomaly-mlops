"""Запись результатов эксперимента обнаружения аномалий CPU в MLflow по запросу."""

import hashlib
import json
import os
import platform
import re
import subprocess
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
MODEL_HASH_TAG = "model.sha256"
MODEL_ID_TAG = "model.id"
EVAL_F1_METHOD = "binary-positive-1-pooled-after-warmup-v1"


class TrackingError(RuntimeError):
    """Ошибка Tracking, которую можно выводить без сведений о подключении."""


def experiment_name():
    value = os.environ.get("MLFLOW_EXPERIMENT_NAME", "").strip()
    if not value:
        raise TrackingError("Set MLFLOW_EXPERIMENT_NAME")
    return value


def model_name():
    # Имя используется в URI models:/ и в фильтре поиска версий реестра.
    value = os.environ.get("MODEL_NAME", "").strip()
    if not re.fullmatch(r"[\w.-]+", value) or value in {".", ".."}:
        raise TrackingError("Set MODEL_NAME to a name usable in an MLflow model version URI")
    return value


def model_alias():
    value = os.environ.get("MODEL_ALIAS", "").strip()
    if (not re.fullmatch(r"[\w-]{1,255}", value)
            or value.lower() == "latest" or re.fullmatch(r"[vV]\d+", value)):
        raise TrackingError("Set MODEL_ALIAS to a valid, non-reserved registered model alias")
    return value


def _request(action, method, *args, **kwargs):
    try:
        return method(*args, **kwargs)
    except Exception as error:
        # Ошибки SDK могут содержать адрес сервера или тело ответа.
        raise TrackingError(f"MLflow failed to {action} ({type(error).__name__})") from None


def _connect():
    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not uri:
        raise TrackingError("Set MLFLOW_TRACKING_URI to enable tracking")
    try:
        address = urlsplit(uri)
    except ValueError:
        raise TrackingError("Invalid MLFLOW_TRACKING_URI") from None
    if address.scheme in {"http", "https"}:
        if not address.hostname or address.username is not None or address.query or address.fragment:
            raise TrackingError("Use an MLflow server URL without embedded credentials, query or fragment")
        username = os.environ.get("MLFLOW_TRACKING_USERNAME")
        password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
        if bool(username) != bool(password):
            raise TrackingError("Set both MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD, or neither")

    from mlflow import MlflowClient

    name = experiment_name()
    client = _request("initialize the tracking client", MlflowClient, tracking_uri=uri)
    experiment = _request("find the experiment", client.get_experiment_by_name, name)
    if experiment is None or experiment.lifecycle_stage != "active":
        raise TrackingError(f"Active MLflow experiment {name!r} was not found")
    return client, experiment.experiment_id


@contextmanager
def _finish_run(client, run_id):
    try:
        yield
        _request("finish the run", client.set_terminated, run_id, status="FINISHED")
    except BaseException:
        _request("mark the run as failed", client.set_terminated, run_id, status="FAILED")
        raise


@contextmanager
def training_run():
    import mlflow

    client, experiment_id = _connect()
    run = _request("create a training run", client.create_run, experiment_id)
    run_id = run.info.run_id
    with _finish_run(client, run_id):
        _request("activate the training run", mlflow.start_run, run_id=run_id)
        try:
            yield client, run_id
        except BaseException:
            _request("end the active run", mlflow.end_run, status="FAILED")
            raise
        else:
            _request("end the active run", mlflow.end_run)


@contextmanager
def evaluation_run(run_id, model_path, prefix, input_versions):
    client, experiment_id = _connect()
    run = _request("load the requested run", client.get_run, run_id)
    if run.info.experiment_id != experiment_id or run.info.lifecycle_stage != "active":
        raise TrackingError(f"Run must be active in experiment {experiment_name()!r}")
    model_sha = sha256_file(model_path)
    if run.data.tags.get(MODEL_HASH_TAG) != model_sha:
        raise TrackingError("The model artifact does not match the model recorded in this run")
    if run.info.status not in {"FINISHED", "FAILED"}:
        raise TrackingError(f"Cannot evaluate a run in status {run.info.status}")

    previous = run.data.tags
    dataset_key = f"{prefix}.dataset_version"
    scenarios_key = f"{prefix}.scenarios_version"
    if dataset_key in previous or scenarios_key in previous:
        if previous.get(dataset_key) != input_versions[dataset_key]:
            raise TrackingError(f"Cannot repeat {prefix} evaluation with a different dataset version")
        if previous.get(scenarios_key) != input_versions.get(scenarios_key):
            raise TrackingError(f"Cannot repeat {prefix} evaluation: the scenario manifest version or presence changed")

    with _finish_run(client, run_id):
        _request("resume the evaluation run", client.update_run, run_id, status="RUNNING")
        yield client, previous.get(MODEL_ID_TAG)


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dataset_version(path):
    return f"sha256:{sha256_file(path)}"


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=ROOT, stderr=subprocess.PIPE, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        raise TrackingError("Could not read Git commit and working tree status") from None


def _git_metadata():
    return {
        "git.commit": _git("rev-parse", "HEAD"),
        "git.dirty": str(bool(_git("status", "--porcelain", "--untracked-files=normal"))).lower(),
    }


def operation_metadata(prefix, function, parameters, airflow):
    tags = {
        f"{prefix}.execution": "airflow" if airflow is not None else "python",
        f"{prefix}.function": function,
        f"{prefix}.parameters": json.dumps(parameters, ensure_ascii=False),
    }
    if airflow is not None:
        tags.update({
            f"{prefix}.airflow_dag_id": airflow["dag_id"],
            f"{prefix}.airflow_run_id": airflow["airflow_run_id"],
        })
    return tags


def training_metadata(dataset_path, parameters, *, airflow=None):
    return {
        **_git_metadata(),
        "train.dataset_version": dataset_version(dataset_path),
        **operation_metadata("train", "src.train.train_with_tracking", parameters, airflow),
        "preprocessing.version": sha256_file(ROOT / "src/preprocessing.py"),
        "features.version": sha256_file(ROOT / "src/features.py"),
        "python.version": platform.python_version(),
        **{
            f"library.{name}.version": version(name)
            for name in ("mlflow", "scikit-learn", "numpy", "pandas", "joblib", "PyYAML")
        },
    }


def log_training(client, run_id, artifact, staging, metadata):
    from mlflow.entities import Param, RunTag

    from .mlflow_model import log_model

    params = {
        "model.algorithm": artifact["algorithm"],
        **{f"model.{key}": value for key, value in artifact["model"].get_params().items()},
        "features.set": artifact["feature_version"],
        **{f"preprocessing.{key}": value for key, value in artifact["preprocessing"].items()},
        "prediction.threshold": artifact["threshold"],
    }
    _request(
        "log training parameters and tags", client.log_batch, run_id,
        params=[Param(key, value if isinstance(value, str) else json.dumps(value)) for key, value in params.items()],
        tags=[RunTag(key, value) for key, value in metadata.items()],
        synchronous=True,
    )
    model_sha = sha256_file(staging / "model.joblib")
    model_info = _request(
        "log the MLflow model", log_model, staging / "model.joblib", artifact["preprocessing"]["min_periods"],
    )
    model_tags = {MODEL_ID_TAG: model_info.model_id, "model.uri": model_info.model_uri}
    (staging / "training-metadata.json").write_text(json.dumps({
        "feature_names": artifact["feature_names"],
        "training_rows": artifact["training_rows"],
        MODEL_HASH_TAG: model_sha,
        **model_tags,
        **metadata,
    }, indent=2) + "\n", encoding="utf-8")
    for path in staging.iterdir():
        _request(f"upload {path.name}", client.log_artifact, run_id, str(path))
    _request(
        "record the model identity", client.log_batch, run_id,
        tags=[RunTag(key, value) for key, value in {MODEL_HASH_TAG: model_sha, **model_tags}.items()],
        synchronous=True,
    )
    return model_info


def evaluation_input_versions(dataset_path, scenarios_path):
    dataset = Path(dataset_path).resolve()
    dataset_id = dataset_version(dataset_path)
    prefix = next(
        (split for split in ("validation", "eval") if dataset == (ROOT / f"data/{split}.csv").resolve()),
        None,
    )
    if prefix is None:
        prefix = f"custom.{sha256_file(dataset_path)}"
    versions = {f"{prefix}.dataset_version": dataset_id}
    if scenarios_path is not None:
        versions[f"{prefix}.scenarios_version"] = f"sha256:{sha256_file(scenarios_path)}"
    return prefix, versions


def evaluation_metadata(prefix, input_versions, parameters, *, airflow=None):
    return {
        **input_versions,
        **{f"{prefix}.{key}": value for key, value in _git_metadata().items()},
        **operation_metadata(prefix, "src.evaluate.evaluate_with_tracking", parameters, airflow),
    }


def log_evaluation(client, run_id, prefix, tags, result, report_path, *, model_id=None):
    from mlflow.entities import Metric, RunTag

    values = result["metrics"]
    tp, fp, fn = (values[key] for key in ("tp", "fp", "fn"))
    support = {"precision": tp + fp, "recall": tp + fn, "f1": 2 * tp + fp + fn}
    defined = {key: value for key, value in values.items() if value is not None and support.get(key, 1)}
    defined.update({
        f"recall_{kind}": item["recall"]
        for kind, item in result["recall_by_type"].items()
        if item["recall"] is not None
    })
    if prefix == "eval":
        # В MLflow может остаться прежний F1, если при последней оценке F1 не определён.
        tags = {**tags, "eval.f1_method": EVAL_F1_METHOD if "f1" in defined else "undefined"}
    timestamp = time.time_ns() // 1_000_000
    # Сохраняем версии входных данных перед загрузкой заменяемого артефакта метрик.
    _request(
        "log evaluation metrics and tags", client.log_batch, run_id,
        metrics=[
            Metric(f"{prefix}.{key}", float(value), timestamp, 0, model_id=model_id)
            for key, value in defined.items()
        ],
        tags=[RunTag(key, value) for key, value in tags.items()],
        synchronous=True,
    )
    artifact_path = f"evaluation/{prefix}"
    if report_path.name == "metrics.json":
        _request("upload evaluation results", client.log_artifact, run_id, str(report_path), artifact_path=artifact_path)
    else:
        _request("upload evaluation results", client.log_dict, run_id, result, f"{artifact_path}/metrics.json")
