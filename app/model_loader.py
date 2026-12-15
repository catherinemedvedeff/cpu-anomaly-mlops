"""Загрузка опубликованной модели по определённой версии реестра."""

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import ErrorCode, RESOURCE_DOES_NOT_EXIST

from src import tracking

from .config import Settings


def _find_resource(method, *args):
    try:
        return method(*args)
    except MlflowException as error:
        if error.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return None
        raise


def load_model() -> tuple[mlflow.pyfunc.PyFuncModel, dict[str, str | int]]:
    """Возвращает модель, её имя, числовую версию и run ID. При ошибке вызывает TrackingError."""
    settings = Settings.from_env()
    name = settings.model_name
    uri = settings.tracking_uri
    client = tracking._request(
        "initialize the model registry client", mlflow.MlflowClient, tracking_uri=uri, registry_uri=uri,
    )

    registered = tracking._request("find the registered model", _find_resource, client.get_registered_model, name)
    if registered is None:
        raise tracking.TrackingError("Registered model was not found")
    if registered.name != name:
        raise tracking.TrackingError("MLflow returned a different registered model")
    alias_target = registered.aliases.get(settings.model_alias)
    if alias_target is None:
        raise tracking.TrackingError("Registered model alias was not found")

    version_number = str(alias_target)
    if not version_number.isascii() or not version_number.isdecimal():
        raise tracking.TrackingError("Model alias did not resolve to a numeric version")
    version = tracking._request(
        "find the resolved model version", _find_resource, client.get_model_version, name, version_number,
    )
    if version is None:
        raise tracking.TrackingError("The resolved model version was not found")
    if version.name != name or str(version.version) != version_number:
        raise tracking.TrackingError("MLflow returned a different registered model or version")
    if version.status != "READY":
        raise tracking.TrackingError("The resolved model version is not READY")
    if not version.run_id or not version.run_id.strip():
        raise tracking.TrackingError("The resolved model version has no MLflow run ID")

    metadata = {"name": version.name, "version": int(version_number), "run_id": version.run_id}
    # PyFunc определяет числовой URI по настройкам адресов MLflow для текущего процесса.
    tracking._request("set the tracking URI", mlflow.set_tracking_uri, uri)
    tracking._request("set the registry URI", mlflow.set_registry_uri, uri)
    model = tracking._request("load the model version", mlflow.pyfunc.load_model, f"models:/{name}/{version_number}")
    return model, metadata
