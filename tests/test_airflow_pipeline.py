"""Проверка последовательности этапов без обучения и подключения к MLflow."""

import hashlib
import json
import logging
import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from src import airflow_pipeline as pipeline
from src import evaluate, publish, quality_gate, registry, train


IDENTITY = ("cpu_anomaly_pipeline", "manual__test")
COMMIT = "a" * 40
MLFLOW_RUN = "synthetic-run"
SECRET = "synthetic-${literal}"


@pytest.fixture
def workspace(tmp_path_factory, monkeypatch):
    # Сохраняем короткий путь для Windows, поскольку каталог запуска содержит полный SHA-256.
    tmp_path = tmp_path_factory.mktemp("p")
    monkeypatch.setattr(pipeline, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "git_commit", Mock(return_value=COMMIT))
    monkeypatch.setattr(pipeline, "command_output", Mock(side_effect=lambda *args: "uv 0.13.10" if args[0] == "uv" else "Python 3.12.16"))

    for dataset in pipeline.DATASETS:
        path = tmp_path / dataset
        path.parent.mkdir(exist_ok=True)
        path.touch()
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval/scenarios.json").write_text("{}", encoding="utf-8")
    (tmp_path / "params.yaml").touch()
    (tmp_path / "quality_gate.yaml").touch()
    (tmp_path / "uv.lock").write_text("locked", encoding="utf-8")
    (tmp_path / ".venv/bin").mkdir(parents=True)
    (tmp_path / ".venv/bin/python").touch()
    run_dir = tmp_path / "artifacts/pipeline" / hashlib.sha256(IDENTITY[1].encode()).hexdigest()
    with patch.dict(os.environ, {
        "MLFLOW_TRACKING_URI": "https://mlflow.example.invalid",
        "MLFLOW_TRACKING_USERNAME": "synthetic-user",
        "MLFLOW_TRACKING_PASSWORD": SECRET,
    }):
        yield run_dir


@pytest.fixture
def ml_calls(monkeypatch):
    def fake_train(config, dataset, model, run_id_file, *, airflow):
        assert Path.cwd() == pipeline.PROJECT_DIR
        assert os.environ["MLFLOW_TRACKING_URI"] == "https://mlflow.example.invalid"
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "synthetic-user"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == SECRET
        assert Path(config) == Path("params.yaml") and Path(dataset) == Path("data/train.csv")
        assert airflow["git_commit"] == COMMIT and airflow["dag_id"] == IDENTITY[0]
        expected_dir = Path("artifacts/pipeline") / hashlib.sha256(airflow["airflow_run_id"].encode()).hexdigest()
        assert model.parent == run_id_file.parent == expected_dir
        model.write_bytes(b"synthetic model")
        run_id_file.write_text(MLFLOW_RUN + "\n", encoding="utf-8")

    def fake_evaluate(model, dataset, output, run_id, *, scenarios_path, airflow):
        assert model.read_bytes() == b"synthetic model" and run_id == MLFLOW_RUN
        assert Path(dataset) == Path("data/eval.csv") and scenarios_path == Path("eval/scenarios.json")
        assert airflow["git_commit"] == COMMIT and airflow["airflow_run_id"] == IDENTITY[1]
        assert airflow["dag_id"] == IDENTITY[0] and model.parent == output.parent
        result = {"metrics": {"f1": 0.4}}
        output.write_text(json.dumps(result) + "\n", encoding="utf-8")
        return result

    calls = {
        "train": Mock(side_effect=fake_train),
        "evaluate": Mock(side_effect=fake_evaluate),
        "validate": Mock(return_value={"status": "PASS", "error_type": None, "minimum": 0.25,
                                       "candidate": {"f1": 0.4}, "checks": {}}),
        "register": Mock(return_value={"version": 9, "run_id": MLFLOW_RUN}),
        "publish": Mock(return_value={"status": "PUBLISHED", "version": 9, "champion_confirmed": True}),
    }
    monkeypatch.setattr(train, "train_with_tracking", calls["train"])
    monkeypatch.setattr(evaluate, "evaluate_with_tracking", calls["evaluate"])
    monkeypatch.setattr(quality_gate, "check_quality", calls["validate"])
    monkeypatch.setattr(registry, "register_run_model", calls["register"])
    monkeypatch.setattr(publish, "publish_model", calls["publish"])
    return calls


def test_stages_use_prepared_checkout_and_preserve_artifacts(workspace, ml_calls):
    dotenv = pipeline.PROJECT_DIR / ".env"
    dotenv.write_text(
        "MLFLOW_TRACKING_URI=http://wrong.invalid\nMLFLOW_TRACKING_USERNAME=wrong\n"
        "MLFLOW_TRACKING_PASSWORD=wrong\n", encoding="utf-8",
    )
    for stage in ("prepare", *ml_calls):
        getattr(pipeline, stage)(*IDENTITY)

    metadata = json.loads((workspace / "prepare.json").read_text())
    assert metadata["git_commit"] == COMMIT and metadata["airflow_run_id"] == IDENTITY[1]
    assert metadata["dag_id"] == IDENTITY[0]
    assert metadata["python_version"] == "3.12.16"
    assert metadata["uv_lock_sha256"] == hashlib.sha256(b"locked").hexdigest()
    assert metadata["uv_version"] == "uv 0.13.10"
    # Подготовка только читает версии, не устанавливает зависимости.
    assert {entry.args for entry in pipeline.command_output.call_args_list} == {
        (str(pipeline.PROJECT_DIR / ".venv/bin/python"), "--version"), ("uv", "--version"),
    }

    assert (workspace / "model.joblib").read_bytes() == b"synthetic model"
    assert (workspace / "run-id.txt").read_text().strip() == MLFLOW_RUN
    assert json.loads((workspace / "metrics.json").read_text())["metrics"]["f1"] == 0.4
    ml_calls["validate"].assert_called_once_with(MLFLOW_RUN)
    ml_calls["register"].assert_called_once_with(MLFLOW_RUN)
    ml_calls["publish"].assert_called_once_with(MLFLOW_RUN, 9)
    for stage, filename in (("validate", "quality-gate.json"), ("register", "model-version.json"),
                            ("publish", "publish.json")):
        assert json.loads((workspace / filename).read_text()) == ml_calls[stage].return_value

    # Clear не должен повторно выполнять успешные задачи или задачи с побочными эффектами в том же DAG Run.
    for stage in ("prepare", *ml_calls):
        with pytest.raises(pipeline.PipelineError, match="already started"):
            getattr(pipeline, stage)(*IDENTITY)
    for mock in ml_calls.values():
        assert mock.call_count == 1
    assert dotenv.exists()
    for path in workspace.glob("*.json"):
        assert SECRET not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("error_type", ["quality", "technical"])
def test_gate_failure_stops_the_chain_and_keeps_report(workspace, ml_calls, error_type, capfd):
    report = {"status": "FAIL", "error_type": error_type, "minimum": 0.25,
              "candidate": {"f1": 0.1}, "checks": {"absolute_threshold": "FAIL", SECRET: "FAIL"}, "reasons": [SECRET]}
    ml_calls["validate"].return_value = report
    with pytest.raises(pipeline.PipelineError, match="Quality Gate"):
        for stage in ("prepare", *ml_calls):
            getattr(pipeline, stage)(*IDENTITY)
    assert json.loads((workspace / "quality-gate.json").read_text()) == report
    assert (workspace / ".validate.started").is_file()
    ml_calls["register"].assert_not_called()
    ml_calls["publish"].assert_not_called()
    with pytest.raises(pipeline.PipelineError, match="already started"):
        pipeline.validate(*IDENTITY)
    assert ml_calls["validate"].call_count == 1
    captured = capfd.readouterr()
    assert "quality_gate status=FAIL" in captured.out
    assert "quality_gate failed_check=absolute_threshold" in captured.out
    assert SECRET not in captured.out + captured.err


def test_failed_evaluation_logs_only_safe_summary(workspace, ml_calls, capfd, caplog):
    pipeline.prepare(*IDENTITY)
    pipeline.train(*IDENTITY)

    def fail(model, dataset, output, run_id, *, scenarios_path, airflow):
        print(SECRET)
        os.write(2, SECRET.encode())
        logging.getLogger("synthetic-ml-sdk").error(SECRET)
        output.write_text('{"metrics":{"f1":0.4}}', encoding="utf-8")
        raise RuntimeError(SECRET)

    ml_calls["evaluate"].side_effect = fail
    with pytest.raises(pipeline.PipelineError, match="operation failed") as failure:
        pipeline.evaluate(*IDENTITY)
    assert SECRET not in str(failure.value)
    assert failure.value.__suppress_context__
    captured = capfd.readouterr()
    assert "evaluation f1=0.4" in captured.out
    assert SECRET not in captured.out + captured.err + caplog.text
    with pytest.raises(pipeline.PipelineError, match="already started"):
        pipeline.evaluate(*IDENTITY)


def test_changed_checkout_blocks_stage_before_side_effects(workspace, ml_calls):
    pipeline.prepare(*IDENTITY)
    pipeline.git_commit.return_value = "b" * 40
    with pytest.raises(pipeline.PipelineError, match="does not match prepare.json"):
        pipeline.train(*IDENTITY)
    ml_calls["train"].assert_not_called()
    assert not (workspace / ".train.started").exists()


@pytest.mark.parametrize("status", ["REJECTED", "ERROR"])
def test_publication_failure_keeps_report_and_blocks_repeat(workspace, ml_calls, status):
    ml_calls["publish"].return_value = {"status": status, "champion_confirmed": False, "reason": SECRET}
    with pytest.raises(pipeline.PipelineError, match="Publication did not succeed"):
        for stage in ("prepare", *ml_calls):
            getattr(pipeline, stage)(*IDENTITY)
    assert json.loads((workspace / "publish.json").read_text()) == ml_calls["publish"].return_value
    with pytest.raises(pipeline.PipelineError, match="already started"):
        pipeline.publish(*IDENTITY)
    ml_calls["publish"].assert_called_once_with(MLFLOW_RUN, 9)


def test_two_runs_have_separate_artifacts(workspace, ml_calls):
    another = (IDENTITY[0], "manual__another")
    pipeline.prepare(*IDENTITY)
    pipeline.train(*IDENTITY)
    first_files = {path.name: path.read_bytes() for path in workspace.iterdir()}
    pipeline.prepare(*another)
    pipeline.train(*another)
    assert {path.name: path.read_bytes() for path in workspace.iterdir()} == first_files
    second = workspace.parent / hashlib.sha256(another[1].encode()).hexdigest()
    assert second != workspace
    assert (workspace / "model.joblib").is_file() and (second / "model.joblib").is_file()
    assert json.loads((second / "prepare.json").read_text())["airflow_run_id"] == another[1]
    with pytest.raises(pipeline.PipelineError, match="does not match prepare.json"):
        pipeline.evaluate("other_dag", another[1])
    ml_calls["evaluate"].assert_not_called()


@pytest.mark.parametrize("missing", ["data/train.csv", "eval/scenarios.json", "uv.lock", ".venv/bin/python"])
def test_prepare_requires_local_inputs(workspace, missing):
    (pipeline.PROJECT_DIR / missing).unlink()
    with pytest.raises(pipeline.PipelineError, match="Required file is missing"):
        pipeline.prepare(*IDENTITY)
    assert not (workspace / "prepare.json").exists()
    pipeline.command_output.assert_not_called()


def test_git_commit_checks_root_and_clean_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = ("git", "rev-parse", "--show-toplevel")
    status = ("git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal")
    outputs = {root: str(tmp_path), ("git", "rev-parse", "--verify", "HEAD"): COMMIT, status: ""}
    monkeypatch.setattr(pipeline, "command_output", lambda *args: outputs[args])
    assert pipeline.git_commit() == COMMIT
    outputs[status] = " M params.yaml"
    with pytest.raises(pipeline.PipelineError, match="must be clean"):
        pipeline.git_commit()
    outputs[root] = str(tmp_path.parent)
    with pytest.raises(pipeline.PipelineError, match="root of the project"):
        pipeline.git_commit()
