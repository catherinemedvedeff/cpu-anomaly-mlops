"""Упаковка модели обнаружения аномалий и кода inference в MLflow Python Model."""

import os
import shutil
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types.schema import AnyType, ColSpec, Schema

from .inference import predict_telemetry


class CpuAnomalyModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.artifact = joblib.load(context.artifacts["model"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        # Позиции входных строк однозначны даже при повторяющихся значениях индекса.
        scored = predict_telemetry(model_input.reset_index(drop=True), self.artifact).sort_index()
        result = scored[["timestamp", "score", "prediction"]].copy()
        result.insert(0, "source_index", scored.index.to_numpy(dtype="int64"))
        result["timestamp"] = result["timestamp"].map(lambda value: value.isoformat()).astype("str")
        if "scenario_id" in scored:
            result["scenario_id"] = scored["scenario_id"].astype("str")
        return result.reset_index(drop=True)


def log_model(model_path, min_periods):
    signature = ModelSignature(
        inputs=Schema([
            # Единообразная обработка столбцов в MLflow 3.16.1 сохраняет позиции строк.
            # Общий валидатор телеметрии проверяет временные метки и числовые типы.
            ColSpec(AnyType(), "timestamp"),
            ColSpec(AnyType(), "cpu_utilization"),
            ColSpec(AnyType(), "scenario_id", required=False),
        ]),
        outputs=Schema([
            ColSpec("long", "source_index"),
            ColSpec("string", "timestamp"),
            ColSpec("double", "score"),
            ColSpec("long", "prediction"),
            ColSpec("string", "scenario_id", required=False),
        ]),
    )
    timestamps = pd.date_range("2020-01-01", periods=min_periods + 1, freq="min", tz="UTC")
    example = pd.DataFrame({
        "timestamp": [timestamp.isoformat() for timestamp in timestamps],
        "cpu_utilization": 42.0,
    })
    requirements = [
        f"{name}=={version(name)}"
        for name in ("mlflow", "joblib", "numpy", "pandas", "scikit-learn")
    ]
    with TemporaryDirectory() as directory:
        staging = Path(directory)
        code = staging / "src"
        code.mkdir()
        for name in ("__init__.py", "features.py", "inference.py", "mlflow_model.py", "preprocessing.py"):
            shutil.copyfile(Path(__file__).with_name(name), code / name)
        entrypoint = staging / "model.py"
        entrypoint.write_text(
            "from mlflow.models import set_model\n"
            "from src.mlflow_model import CpuAnomalyModel\n\n"
            "set_model(CpuAnomalyModel())\n",
            encoding="utf-8",
        )
        # В пакет входят зависимости inference, а не всего проекта обучения.
        uv_autodetect = "MLFLOW_UV_AUTO_DETECT"
        previous = os.environ.get(uv_autodetect)
        os.environ[uv_autodetect] = "false"
        try:
            return mlflow.pyfunc.log_model(
                name="cpu-anomaly-model",
                python_model=str(entrypoint),
                artifacts={"model": str(model_path.resolve())},
                code_paths=[str(code)],
                pip_requirements=requirements,
                signature=signature,
                input_example=example,
            )
        finally:
            if previous is None:
                os.environ.pop(uv_autodetect, None)
            else:
                os.environ[uv_autodetect] = previous
