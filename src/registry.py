"""Регистрация Logged Model из завершённого запуска обучения."""

import mlflow
from mlflow.entities import LoggedModelStatus

from src import tracking


def _matches_logged_model(version, model_id, model_uri):
    # В реестре SQLite MLflow 3.16.1 URI Logged Model хранится в source.
    if version.model_id:
        return version.model_id == model_id
    return version.source == model_uri


def _find_registered_version(client, model_name, model_id, model_uri):
    page_token = None
    while True:
        versions = tracking._request(
            "search registered model versions",
            client.search_model_versions,
            filter_string=f"name = '{model_name}'",
            page_token=page_token,
        )
        for version in versions:
            if _matches_logged_model(version, model_id, model_uri):
                return version
        page_token = versions.token
        if not page_token:
            return None


def register_run_model(run_id):
    model_name = tracking.model_name()
    client, experiment_id = tracking._connect()
    if mlflow.get_tracking_uri() != client.tracking_uri:
        raise tracking.TrackingError("MLflow tracking URI must match MLFLOW_TRACKING_URI")

    run = tracking._request("load the requested run", client.get_run, run_id)
    if run.info.experiment_id != experiment_id or run.info.lifecycle_stage != "active":
        raise tracking.TrackingError(f"Run must be active in experiment {tracking.experiment_name()!r}")
    if run.info.status != "FINISHED":
        raise tracking.TrackingError(f"Run must be FINISHED; current status is {run.info.status}")

    model_id = run.data.tags.get(tracking.MODEL_ID_TAG)
    model_uri = run.data.tags.get("model.uri")
    if not model_id or not model_uri:
        raise tracking.TrackingError("Run has no Logged Model tags (model.id and model.uri)")
    if model_uri != f"models:/{model_id}":
        raise tracking.TrackingError("Run tag model.uri must be models:/<model_id> and match model.id")

    logged = tracking._request("load the Logged Model", client.get_logged_model, model_id)
    if logged.source_run_id != run_id or logged.experiment_id != experiment_id:
        raise tracking.TrackingError("Logged Model does not belong to the requested run")
    if logged.status != LoggedModelStatus.READY:
        raise tracking.TrackingError(f"Logged Model must be READY; current status is {logged.status}")

    version = _find_registered_version(client, model_name, model_id, model_uri)
    if version is None:
        version = tracking._request("register the Logged Model", mlflow.register_model, model_uri, model_name)

    version = tracking._request("verify the registered version", client.get_model_version, model_name, version.version)
    if version.status != "READY":
        raise tracking.TrackingError(f"Registered version {version.version} must be READY; current status is {version.status}")
    if version.run_id != run_id or not _matches_logged_model(version, model_id, model_uri):
        raise tracking.TrackingError("Registered version does not match the source run and Logged Model")

    return {
        "name": version.name,
        "version": int(version.version),
        "model_uri": f"models:/{version.name}/{version.version}",
        "run_id": run_id,
        "model_id": model_id,
    }
