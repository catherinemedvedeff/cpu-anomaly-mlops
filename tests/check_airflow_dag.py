"""Проверка DAG и реальных TaskFlow-операторов без MLflow и обучения."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import venv

from airflow.dag_processing.dagbag import DagBag
from airflow.providers.standard.operators.python import ExternalPythonOperator, PythonOperator
from airflow.serialization.serialized_objects import DagSerialization

DAG_ID = "cpu_anomaly_pipeline"
TASK_IDS = ("prepare", "train", "evaluate", "validate", "register", "publish")
SECRET = "synthetic-$literal"


def load_dag(dag_folder):
    bag = DagBag(dag_folder=str(dag_folder))
    assert not bag.import_errors, bag.import_errors
    return bag.dags[DAG_ID]


def check_structure(dag, project):
    assert set(dag.task_ids) == set(TASK_IDS)
    edges = {(task.task_id, child) for task in dag.tasks for child in task.downstream_task_ids}
    assert edges == set(zip(TASK_IDS, TASK_IDS[1:]))
    assert not dag.timetable.can_be_scheduled and not dag.catchup
    assert dag.max_active_runs == 1 and not dag.params

    for task in dag.tasks:
        assert tuple(task.op_args) == (DAG_ID, "{{ run_id }}")
        assert task.trigger_rule == "all_success" and not task.do_xcom_push
        assert task.retries == 0 and task.retry_policy is None
        if task.task_id == "prepare":
            assert isinstance(task, PythonOperator) and not isinstance(task, ExternalPythonOperator)
        else:
            assert isinstance(task, ExternalPythonOperator)
            assert str(task.python) == str(project / ".venv/bin/python")
            assert task.inherit_env and not task.skip_on_exit_code
            assert not task.expect_airflow and not task.expect_pendulum
            assert task.env_vars == {"PYTHONPATH": str(project), "PYTHONUNBUFFERED": "1"}

    serialized = DagSerialization.to_dict(dag)
    assert SECRET not in json.dumps(serialized) and "synthetic-user" not in json.dumps(serialized)
    restored = DagSerialization.from_dict(serialized)
    assert set(restored.task_ids) == set(TASK_IDS)


def check_execution(dag_folder, project):
    # Временный проект нужен, потому что airflow-check не устанавливает ML-зависимости.
    # Выполняем настоящие операторы DAG, а не отдельную пробную задачу или копию их исходника.
    venv.create(project / ".venv", system_site_packages=False, with_pip=False)
    package = project / "src"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "airflow_pipeline.py").write_text("""
import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path

def record(stage, dag_id, run_id):
    root = Path(__file__).resolve().parents[1]
    assert dag_id == "cpu_anomaly_pipeline" and run_id == "manual__test"
    assert os.environ["MLFLOW_TRACKING_URI"] == "http://localhost:5000"
    assert os.environ["MLFLOW_EXPERIMENT_NAME"] == "test-airflow-experiment"
    assert os.environ["MODEL_NAME"] == "test-detector"
    assert os.environ["MODEL_ALIAS"] == "production"
    authenticated = os.environ["TEST_AUTH"] == "1"
    assert os.environ.get("MLFLOW_TRACKING_USERNAME", "") == ("synthetic-user" if authenticated else "")
    assert os.environ.get("MLFLOW_TRACKING_PASSWORD", "") == ("synthetic-$literal" if authenticated else "")
    if stage != "prepare":
        assert Path(sys.prefix).resolve() == (root / ".venv").resolve()
        assert find_spec("airflow") is None
        assert os.environ["PYTHONPATH"] == str(root)
        assert all("synthetic-$literal" not in arg and "synthetic-user" not in arg for arg in sys.argv)
    with (root / "calls.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps([stage, authenticated]) + "\\n")

def prepare(dag_id, run_id): record("prepare", dag_id, run_id)
def train(dag_id, run_id): record("train", dag_id, run_id)
def evaluate(dag_id, run_id): record("evaluate", dag_id, run_id)
def validate(dag_id, run_id): record("validate", dag_id, run_id)
def register(dag_id, run_id): record("register", dag_id, run_id)
def publish(dag_id, run_id): record("publish", dag_id, run_id)
""", encoding="utf-8")

    os.environ["ML_PROJECT_DIR"] = str(project)
    dag = load_dag(dag_folder)
    check_structure(dag, project)
    # Стандартное шаблонирование и выполнение операторов, без Scheduler.
    for task_id in TASK_IDS:
        task = dag.get_task(task_id)
        context = {"run_id": "manual__test", "task": task, "ti": SimpleNamespace(bundle_instance=None)}
        task.render_template_fields(context)
        task.execute(context=context)

    # Отдельно проверяем, что тот же внешний оператор не требует авторизации.
    os.environ.pop("MLFLOW_TRACKING_USERNAME", None)
    os.environ.pop("MLFLOW_TRACKING_PASSWORD", None)
    os.environ["TEST_AUTH"] = "0"
    task = dag.get_task("train")
    task.execute(context={"run_id": "manual__test", "task": task, "ti": SimpleNamespace(bundle_instance=None)})
    calls = [json.loads(line) for line in (project / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert calls == [[stage, True] for stage in TASK_IDS] + [["train", False]]


def main():
    if not __debug__:
        raise SystemExit("Run the DAG check without Python optimization")
    dag_folder = Path(__file__).resolve().parents[1] / "dags"
    with patch.dict(os.environ, {
        "MLFLOW_TRACKING_URI": "http://localhost:5000",
        "MLFLOW_EXPERIMENT_NAME": "test-airflow-experiment",
        "MLFLOW_TRACKING_USERNAME": "synthetic-user",
        "MLFLOW_TRACKING_PASSWORD": SECRET,
        "MODEL_NAME": "test-detector",
        "MODEL_ALIAS": "production",
        "TEST_AUTH": "1",
    }):
        os.environ.pop("ML_PROJECT_DIR", None)
        check_structure(load_dag(dag_folder), dag_folder.parent)
        with TemporaryDirectory() as directory:
            check_execution(dag_folder, Path(directory).resolve())
    print(f"Airflow DAG check passed for {DAG_ID}: {' -> '.join(TASK_IDS)}")


if __name__ == "__main__":
    main()
