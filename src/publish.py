"""Публикация зарегистрированной версии модели после повторной проверки Quality Gate."""

from uuid import uuid4

from mlflow.entities import LoggedModelStatus
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import ErrorCode, INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST

from . import quality_gate, tracking
from .registry import _matches_logged_model

ARTIFACT = "publication/publish.json"
NOT_FOUND = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


class PublicationRejected(ValueError):
    """Запрошенный run или версия не соответствует правилу публикации."""


def _find_resource(method, *args):
    try:
        return method(*args)
    except MlflowException as error:
        if error.error_code == NOT_FOUND:
            return None
        raise


def _get_champion(client, model_name, model_alias):
    try:
        return client.get_model_version_by_alias(model_name, model_alias)
    except MlflowException as error:
        # В MLflow 3.16.1 SQLite сообщает об отсутствующем alias через INVALID_PARAMETER_VALUE.
        if error.error_code in {NOT_FOUND, ErrorCode.Name(INVALID_PARAMETER_VALUE)}:
            registered = quality_gate._registered_model(client, model_name)
            if registered is None or model_alias not in registered.aliases:
                return None
        raise


def _read_champion(client, result):
    result["current_champion_version"] = None
    result["champion_confirmed"] = False
    champion = tracking._request("read the champion alias", _get_champion, client, result["name"], result["alias"])
    result["current_champion_version"] = int(champion.version) if champion is not None else None
    result["champion_confirmed"] = True
    return champion


def _check_version(client, experiment_id, run, result):
    version = tracking._request("load the registered version", _find_resource, client.get_model_version,
                                result["name"], result["version"])
    if version is None:
        raise PublicationRejected(f"Registered version {result['version']} does not exist")
    if version.name != result["name"] or str(version.version) != str(result["version"]):
        raise tracking.TrackingError("MLflow returned a different registered model or version")
    if version.status != "READY":
        raise PublicationRejected(f"Registered version must be READY. Current status is {version.status}")

    model_id = result["model_id"]
    model_uri = run.data.tags.get("model.uri")
    if not model_id or model_uri != f"models:/{model_id}":
        raise PublicationRejected("Run has missing or inconsistent Logged Model tags")
    if version.run_id != result["run_id"] or not _matches_logged_model(version, model_id, model_uri):
        raise PublicationRejected("Registered version does not match the requested run and Logged Model")
    logged = tracking._request("load the Logged Model", _find_resource, client.get_logged_model, model_id)
    if logged is None or logged.source_run_id != result["run_id"] or logged.experiment_id != experiment_id:
        raise PublicationRejected("Logged Model does not belong to the requested run")
    if logged.status != LoggedModelStatus.READY:
        raise PublicationRejected(f"Logged Model must be READY. Current status is {logged.status}")
    return model_uri


def _assign_and_confirm(client, result, model_uri):
    version = result["version"]
    already_published = result["previous_champion_version"] == version
    write_error = None
    if not already_published:
        try:
            tracking._request("assign the champion alias", client.set_registered_model_alias,
                              result["name"], result["alias"], version)
        except tracking.TrackingError as error:
            write_error = error

    try:
        champion = _read_champion(client, result)
    except tracking.TrackingError as error:
        if write_error is not None:
            raise tracking.TrackingError(f"{write_error}. {error}") from None
        raise
    if (
        champion is None or champion.name != result["name"] or int(champion.version) != version
        or champion.status != "READY" or champion.run_id != result["run_id"]
        or not _matches_logged_model(champion, result["model_id"], model_uri)
    ):
        raise tracking.TrackingError(str(write_error) if write_error is not None else
                                     "Champion could not be confirmed as the requested registered version")

    result["status"] = "ALREADY_PUBLISHED" if already_published else "PUBLISHED"
    if write_error is not None:
        result["warning"] = str(write_error)


def publish_model(run_id, version):
    result = {
        "status": "ERROR",
        "name": None,
        "version": version,
        "run_id": run_id,
        "model_id": None,
        "alias": None,
        "previous_champion_version": None,
        "current_champion_version": None,
        "champion_confirmed": False,
        "quality_gate": None,
        "reason": None,
    }
    verified_run = False
    try:
        result["name"], result["alias"] = tracking.model_name(), tracking.model_alias()
        client, experiment_id = tracking._connect()
        run = tracking._request("load the requested run", _find_resource, client.get_run, run_id)
        if (run is None or run.info.run_id != run_id or run.info.experiment_id != experiment_id
                or run.info.lifecycle_stage != "active" or run.info.status != "FINISHED"):
            raise PublicationRejected(f"Run must exist, be active and FINISHED in {tracking.experiment_name()!r}")
        verified_run = True
        result["model_id"] = run.data.tags.get(tracking.MODEL_ID_TAG)
        _read_champion(client, result)
        result["previous_champion_version"] = result["current_champion_version"]
        if version < 1:
            raise PublicationRejected("The registered version must be a positive integer")
        model_uri = _check_version(client, experiment_id, run, result)

        gate = quality_gate.check_quality(run_id)
        result["quality_gate"] = gate
        if gate["error_type"] == "technical":
            raise tracking.TrackingError("Quality Gate could not complete its checks")
        if gate["status"] != "PASS":
            raise PublicationRejected("Quality Gate rejected the candidate")
        evaluated_champion = gate["champion"]["version"] if gate["champion"] is not None else None
        if (gate["candidate"]["model_id"] != result["model_id"]
                or evaluated_champion != result["previous_champion_version"]):
            _read_champion(client, result)
            raise PublicationRejected("The candidate identity or champion changed during the release check")
        _assign_and_confirm(client, result, model_uri)
    except PublicationRejected as error:
        result.update(status="REJECTED", reason=str(error))
    except tracking.TrackingError as error:
        result.update(status="ERROR", reason=str(error))

    if verified_run:
        try:
            attempt_artifact = f"publication/publish-{uuid4().hex}.json"
            tracking._request("save the publication attempt report", client.log_dict, run_id, result, attempt_artifact)
            tracking._request("save the publication report", client.log_dict, run_id, result, ARTIFACT)
        except tracking.TrackingError as error:
            result.update(status="ERROR", reason=". ".join(filter(None, (result["reason"], str(error)))))
    return result
