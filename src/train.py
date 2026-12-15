"""Обучение и сохранение модели обнаружения аномалий CPU по конфигурации."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import yaml
from sklearn.ensemble import RandomForestClassifier

from . import tracking
from .features import FEATURE_SETS, MIN_PERIODS, WINDOWS, generate_features
from .preprocessing import load_dataset

DEFAULT_MODEL = Path("artifacts/model.joblib")


def load_config(path):
    """Читает YAML-конфигурацию и проверяет допустимые параметры модели."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sections = ("features", "model", "prediction")
    if not isinstance(config, dict) or set(config) != set(sections):
        raise ValueError("Expected configuration sections: features, model and prediction")
    if any(not isinstance(config[section], dict) for section in sections):
        raise ValueError("Configuration sections must be mappings")

    version = config["features"].get("version")
    if set(config["features"]) != {"version"} or not isinstance(version, str) or version not in FEATURE_SETS:
        raise ValueError("features.version must be v1, v2 or v3")
    threshold = config["prediction"].get("threshold")
    if set(config["prediction"]) != {"threshold"} or type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("prediction.threshold must be a number between 0 and 1")

    model = config["model"]
    model_keys = {"algorithm", "n_estimators", "max_depth", "min_samples_leaf", "class_weight", "random_state"}
    if set(model) != model_keys:
        raise ValueError(f"Expected model settings: {', '.join(sorted(model_keys))}")
    if model["algorithm"] != "random_forest":
        raise ValueError("model.algorithm must be random_forest")
    for key in ("n_estimators", "min_samples_leaf"):
        if type(model[key]) is not int or model[key] < 1:
            raise ValueError(f"model.{key} must be a positive integer")
    depth = model["max_depth"]
    if depth is not None and (type(depth) is not int or depth < 1):
        raise ValueError("model.max_depth must be null or a positive integer")
    if model["class_weight"] not in (None, "balanced", "balanced_subsample"):
        raise ValueError("model.class_weight must be null, balanced or balanced_subsample")
    seed = model["random_state"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("model.random_state must be an integer from 0 to 2**32 - 1")
    return config


def train(config_path="params.yaml", dataset_path="data/train.csv", output_path=DEFAULT_MODEL):
    """Обучает на одном размеченном CSV и сохраняет самодостаточный артефакт модели."""
    output = Path(output_path)
    if output.resolve() in (Path(config_path).resolve(), Path(dataset_path).resolve()):
        raise ValueError("Model output must differ from the input files")
    config = load_config(config_path)
    data = load_dataset(dataset_path, labeled=True)
    preprocessing = {"windows": list(WINDOWS), "min_periods": MIN_PERIODS}
    featured = generate_features(data, **preprocessing)
    if set(featured["is_anomaly"]) != {0, 1}:
        raise ValueError("Training requires both classes after the warm-up period")

    version = config["features"]["version"]
    feature_names = list(FEATURE_SETS[version])
    model_params = {key: value for key, value in config["model"].items() if key != "algorithm"}
    model = RandomForestClassifier(**model_params)
    model.fit(featured[feature_names], featured["is_anomaly"])
    artifact = {
        "model": model,
        "algorithm": config["model"]["algorithm"],
        "model_params": model_params,
        "feature_version": version,
        "feature_names": feature_names,
        "preprocessing": preprocessing,
        "threshold": config["prediction"]["threshold"],
        "training_rows": len(featured),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output)
    return artifact


def train_with_tracking(config_path, dataset_path, output_path, run_id_file=None, *, airflow=None):
    """Обучает модель, записывает результаты в MLflow и сохраняет ID успешного run."""
    config = Path(config_path)
    dataset = Path(dataset_path)
    output = Path(output_path)
    run_id_file = Path(run_id_file) if run_id_file is not None else None
    lock_path = tracking.ROOT / "uv.lock"
    inputs = {config.resolve(), dataset.resolve(), lock_path.resolve()}
    if output.resolve() in inputs:
        raise ValueError("Model output must differ from the input files")
    if run_id_file is not None and run_id_file.resolve() in inputs | {output.resolve()}:
        raise ValueError("Run ID output must differ from the model and input files")

    with tracking.training_run() as (client, run_id):
        metadata = tracking.training_metadata(dataset, {
            "config_path": str(config),
            "dataset_path": str(dataset),
            "output_path": str(output),
            "run_id_file": str(run_id_file) if run_id_file is not None else None,
        }, airflow=airflow)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            staging = Path(directory)
            shutil.copyfile(config, staging / "params.yaml")
            shutil.copyfile(lock_path, staging / "uv.lock")
            staged_model = staging / "model.joblib"
            artifact = train(staging / "params.yaml", dataset, staged_model)
            if tracking.dataset_version(dataset) != metadata["train.dataset_version"]:
                raise tracking.TrackingError("Training dataset changed during the run")
            model_info = tracking.log_training(client, run_id, artifact, staging, metadata)
            staged_model.replace(output)
    if run_id_file is not None:
        run_id_file.parent.mkdir(parents=True, exist_ok=True)
        run_id_file.write_text(run_id + "\n", encoding="utf-8")
    return artifact, run_id, model_info
