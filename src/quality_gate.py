"""Проверка качества выпуска по завершённым результатам eval в MLflow."""

import math

import yaml
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import ErrorCode, RESOURCE_DOES_NOT_EXIST

from . import tracking

CONFIG = tracking.ROOT / "quality_gate.yaml"
METRIC = "eval.f1"
ARTIFACT = "quality_gate/quality-gate.json"


def _is_f1(value):
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def _load_policy():
    policy = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if (
        not isinstance(policy, dict)
        or policy.get("metric") != METRIC
        or not _is_f1(policy.get("minimum"))
        or policy.get("require_no_regression") is not True
    ):
        raise ValueError(f"Invalid quality gate config. Expected {METRIC}, a minimum in [0, 1], and require_no_regression: true")
    return policy


def _check(result, name, passed, reason):
    result["checks"][name] = "PASS" if passed else "FAIL"
    if not passed:
        result["reasons"].append(reason)
    return passed


def _finished_run(client, experiment_id, run_id, role, result):
    run = tracking._request(f"load the {role} run", client.get_run, run_id)
    valid = run.info.experiment_id == experiment_id and run.info.lifecycle_stage == "active" and run.info.status == "FINISHED"
    reason = f"The {role} run must be active and FINISHED in {tracking.experiment_name()!r}"
    if _check(result, f"{role}_run", valid, reason):
        return run
    return None


def _evaluation(run, role, result):
    evidence = result[role]
    f1 = run.data.metrics.get(METRIC)
    if _check(result, f"{role}_f1", _is_f1(f1), f"The {role} run has missing or invalid {METRIC}"):
        evidence["f1"] = f1

    for field in ("dataset_version", "scenarios_version", "f1_method"):
        tag = run.data.tags.get(f"eval.{field}") or ""
        evidence[field] = tag.strip() or None
    _check(result, f"{role}_dataset_version", bool(evidence["dataset_version"]), f"The {role} run has no eval dataset version")
    _check(result, f"{role}_scenarios_version", bool(evidence["scenarios_version"]), f"The {role} run has no eval scenario manifest version")
    _check(result, f"{role}_f1_method", evidence["f1_method"] == tracking.EVAL_F1_METHOD,
           f"The {role} run has no supported eval F1 method")


def _registered_model(client, model_name):
    try:
        registered = client.get_registered_model(model_name)
    except MlflowException as error:
        if error.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return None
        raise
    if registered.name != model_name:
        raise ValueError("MLflow returned an unexpected registered model")
    return registered


def _compare_to_champion(client, experiment_id, result):
    checks = result["checks"]
    model_name, model_alias = tracking.model_name(), tracking.model_alias()
    registered = tracking._request("look up the registered model", _registered_model, client, model_name)
    version_number = registered.aliases.get(model_alias) if registered is not None else None
    if version_number is None:
        result["champion_lookup"] = "no_registered_model" if registered is None else "no_alias"
        return

    result["champion_lookup"] = "found"
    result["champion"] = {"version": int(version_number), "run_id": None, "f1": None}
    version = tracking._request("load the champion version", client.get_model_version, model_name, version_number)
    champion = result["champion"]
    champion["run_id"] = version.run_id
    if not _check(result, "champion_version", version.status == "READY" and bool(version.run_id),
                  "The champion version must be READY and linked to a source run"):
        return
    run = _finished_run(client, experiment_id, version.run_id, "champion", result)
    if run is None:
        return
    _evaluation(run, "champion", result)

    candidate = result["candidate"]
    comparable = True
    for field in ("dataset_version", "scenarios_version", "f1_method"):
        if checks[f"candidate_{field}"] != "PASS" or checks[f"champion_{field}"] != "PASS":
            comparable = False
        else:
            agrees = _check(result, f"same_{field}", candidate[field] == champion[field],
                            f"Candidate and champion have different eval {field}")
            comparable = comparable and agrees
    if comparable and candidate["f1"] is not None and champion["f1"] is not None:
        _check(result, "no_regression", candidate["f1"] >= champion["f1"],
               "Candidate eval F1 is lower than champion eval F1")


def _technical_failure(result, error):
    result["status"] = "FAIL"
    result["error_type"] = "technical"
    result["reasons"].append(str(error))


def check_quality(run_id):
    result = {
        "status": "FAIL",
        "error_type": None,
        "metric": METRIC,
        "minimum": None,
        "candidate": {"run_id": run_id, "model_id": None, "f1": None, "dataset_version": None,
                      "scenarios_version": None, "f1_method": None},
        "champion": None,
        "champion_lookup": "not_checked",
        "checks": {"absolute_threshold": "SKIPPED", "no_regression": "SKIPPED"},
        "reasons": [],
    }
    run = None
    try:
        policy = _load_policy()
        result["minimum"] = policy["minimum"]
        client, experiment_id = tracking._connect()
        run = _finished_run(client, experiment_id, run_id, "candidate", result)
        if run is not None:
            candidate = result["candidate"]
            model_id = run.data.tags.get(tracking.MODEL_ID_TAG)
            candidate["model_id"] = model_id or None
            _check(result, "candidate_model_id", bool(model_id and model_id.strip()),
                   "The candidate run has no Logged Model ID")
            _evaluation(run, "candidate", result)
            if candidate["f1"] is not None:
                _check(result, "absolute_threshold", candidate["f1"] >= result["minimum"],
                       "Candidate eval F1 is below the minimum")
            _compare_to_champion(client, experiment_id, result)
        if result["reasons"]:
            result["error_type"] = "quality"
        else:
            result["status"] = "PASS"
    except (tracking.TrackingError, OSError, ValueError, yaml.YAMLError) as error:
        _technical_failure(result, error)

    if run is not None:
        try:
            tracking._request("save the quality gate result", client.log_dict, run_id, result, ARTIFACT)
        except tracking.TrackingError as error:
            _technical_failure(result, error)
    return result
