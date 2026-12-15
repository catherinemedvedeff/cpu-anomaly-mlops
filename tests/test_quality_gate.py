from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import quality_gate as gate


def make_run(f1):
    return SimpleNamespace(
        info=SimpleNamespace(experiment_id="1", lifecycle_stage="active", status="FINISHED"),
        data=SimpleNamespace(
            metrics={gate.METRIC: f1},
            tags={
                gate.tracking.MODEL_ID_TAG: "logged-model-id",
                "eval.dataset_version": "eval-v2",
                "eval.scenarios_version": "scenarios-v1",
                "eval.f1_method": gate.tracking.EVAL_F1_METHOD,
            },
        ),
    )


@pytest.fixture
def runs(monkeypatch):
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "custom-cpu-experiment")
    monkeypatch.setenv("MODEL_NAME", "custom-detector")
    monkeypatch.setenv("MODEL_ALIAS", "production")
    candidate, champion = make_run(0.35), make_run(0.30)
    client = Mock()
    client.get_run.side_effect = {"candidate": candidate, "champion-run": champion}.__getitem__
    client.get_registered_model.return_value = SimpleNamespace(name="custom-detector", aliases={"production": "4"})
    client.get_model_version.return_value = SimpleNamespace(status="READY", run_id="champion-run")
    monkeypatch.setattr(gate.tracking, "_connect", lambda: (client, "1"))
    return candidate, champion


@pytest.mark.parametrize(
    "candidate_f1,champion_f1,status,threshold,no_regression",
    [
        pytest.param(0.24, 0.20, "FAIL", "FAIL", "PASS", id="below-absolute-minimum"),
        pytest.param(0.25, 0.25, "PASS", "PASS", "PASS", id="on-minimum-without-regression"),
        pytest.param(0.35, 0.30, "PASS", "PASS", "PASS", id="better-than-champion"),
        pytest.param(0.30, 0.35, "FAIL", "PASS", "FAIL", id="worse-than-champion"),
    ],
)
def test_quality_threshold_and_champion(runs, candidate_f1, champion_f1, status, threshold, no_regression):
    candidate, champion = runs
    candidate.data.metrics[gate.METRIC] = candidate_f1
    champion.data.metrics[gate.METRIC] = champion_f1
    result = gate.check_quality("candidate")
    assert result["status"] == status
    assert result["minimum"] == 0.25
    assert result["checks"]["absolute_threshold"] == threshold
    assert result["checks"]["no_regression"] == no_regression


@pytest.mark.parametrize("field", ["dataset_version", "scenarios_version"])
def test_mismatched_eval_versions_are_rejected(runs, field):
    candidate, _ = runs
    candidate.data.tags[f"eval.{field}"] = "different-version"
    result = gate.check_quality("candidate")
    assert result["status"] == "FAIL"
    assert result["checks"][f"same_{field}"] == "FAIL"
    assert result["checks"]["no_regression"] == "SKIPPED"


def test_run_from_other_experiment_is_rejected(runs):
    candidate, _ = runs
    candidate.info.experiment_id = "2"
    result = gate.check_quality("candidate")
    assert result["status"] == "FAIL"
    assert result["checks"]["candidate_run"] == "FAIL"
    assert result["reasons"] == ["The candidate run must be active and FINISHED in 'custom-cpu-experiment'"]


@pytest.mark.parametrize("role,tag,check", [
    ("candidate", gate.tracking.MODEL_ID_TAG, "candidate_model_id"),
    ("candidate", "eval.dataset_version", "candidate_dataset_version"),
    ("candidate", "eval.scenarios_version", "candidate_scenarios_version"),
    ("candidate", "eval.f1_method", "candidate_f1_method"),
    ("champion", "eval.dataset_version", "champion_dataset_version"),
])
def test_missing_required_metadata_is_rejected(runs, role, tag, check):
    candidate, champion = runs
    run = candidate if role == "candidate" else champion
    del run.data.tags[tag]
    result = gate.check_quality("candidate")
    assert result["status"] == "FAIL"
    assert result["checks"][check] == "FAIL"


@pytest.mark.parametrize("registered,f1,status", [
    (False, 0.25, "PASS"), (True, 0.25, "PASS"), (False, 0.24, "FAIL"),
])
def test_first_release_without_published_alias(runs, registered, f1, status):
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

    candidate, _ = runs
    candidate.data.metrics[gate.METRIC] = f1
    client, _ = gate.tracking._connect()
    if registered:
        client.get_registered_model.return_value = SimpleNamespace(name="custom-detector", aliases={})
    else:
        client.get_registered_model.side_effect = MlflowException("not found", RESOURCE_DOES_NOT_EXIST)
    result = gate.check_quality("candidate")
    assert result["status"] == status
    assert result["checks"]["no_regression"] == "SKIPPED"
    client.get_registered_model.assert_called_once_with("custom-detector")
    client.get_model_version.assert_not_called()


def test_missing_registry_configuration_is_technical_failure(runs, monkeypatch):
    monkeypatch.delenv("MODEL_ALIAS")
    result = gate.check_quality("candidate")
    assert result["status"] == "FAIL" and result["error_type"] == "technical"


def test_unsupported_eval_method_blocks_release(runs):
    candidate, _ = runs
    candidate.data.tags["eval.f1_method"] = "different-method"
    result = gate.check_quality("candidate")
    assert result["status"] == "FAIL"
    assert result["checks"]["candidate_f1_method"] == "FAIL"
    assert result["checks"]["no_regression"] == "SKIPPED"


@pytest.mark.parametrize("role,f1", [
    ("candidate", None), ("candidate", 1.1), ("candidate", float("nan")), ("champion", None),
])
def test_missing_or_invalid_f1_blocks_release(runs, role, f1):
    candidate, champion = runs
    run = candidate if role == "candidate" else champion
    if f1 is None:
        del run.data.metrics[gate.METRIC]
    else:
        run.data.metrics[gate.METRIC] = f1
    result = gate.check_quality("candidate")
    assert result["status"] == "FAIL"
    assert result["checks"][f"{role}_f1"] == "FAIL"
    assert result["checks"]["no_regression"] == "SKIPPED"


def test_unavailable_champion_data_is_technical_failure(runs):
    client, _ = gate.tracking._connect()
    candidate, _ = runs
    client.get_run.side_effect = [candidate, RuntimeError("synthetic-secret")]
    result = gate.check_quality("candidate")
    assert result["status"] == "FAIL" and result["error_type"] == "technical"
    assert result["checks"]["no_regression"] == "SKIPPED"
    assert "synthetic-secret" not in str(result)
