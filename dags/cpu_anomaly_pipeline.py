"""Обучение, оценка и выпуск модели обнаружения аномалий CPU."""

import os
from pathlib import Path

from airflow.sdk import DAG, task

DAG_ID = "cpu_anomaly_pipeline"
PROJECT_DIR = str(
    Path(
        os.environ.get(
            "ML_PROJECT_DIR",
            Path(__file__).resolve().parents[1],
        )
    ).resolve()
)


EXTERNAL_PYTHON = {
    "python": f"{PROJECT_DIR}/.venv/bin/python",
    "expect_airflow": False,
    "expect_pendulum": False,
    "do_xcom_push": False,
    "inherit_env": True,
    "skip_on_exit_code": None,
    "env_vars": {"PYTHONPATH": PROJECT_DIR, "PYTHONUNBUFFERED": "1"},
}

with DAG(
    dag_id=DAG_ID,
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
) as dag:
    @task(do_xcom_push=False)
    def prepare(pipeline_dag_id, pipeline_run_id):
        import sys

        sys.path.insert(0, PROJECT_DIR)
        from src.airflow_pipeline import prepare as prepare_stage

        prepare_stage(pipeline_dag_id, pipeline_run_id)

    # External Python выполняет исходный код функции в отдельном интерпретаторе.
    # Импорты находятся внутри функции, а аргументы передаются обычными строками.
    @task.external_python(**EXTERNAL_PYTHON)
    def train(pipeline_dag_id, pipeline_run_id):
        from src.airflow_pipeline import train as train_stage

        train_stage(pipeline_dag_id, pipeline_run_id)

    @task.external_python(**EXTERNAL_PYTHON)
    def evaluate(pipeline_dag_id, pipeline_run_id):
        from src.airflow_pipeline import evaluate as evaluate_stage

        evaluate_stage(pipeline_dag_id, pipeline_run_id)

    @task.external_python(**EXTERNAL_PYTHON)
    def validate(pipeline_dag_id, pipeline_run_id):
        from src.airflow_pipeline import validate as validate_stage

        validate_stage(pipeline_dag_id, pipeline_run_id)

    @task.external_python(**EXTERNAL_PYTHON)
    def register(pipeline_dag_id, pipeline_run_id):
        from src.airflow_pipeline import register as register_stage

        register_stage(pipeline_dag_id, pipeline_run_id)

    @task.external_python(**EXTERNAL_PYTHON)
    def publish(pipeline_dag_id, pipeline_run_id):
        from src.airflow_pipeline import publish as publish_stage

        publish_stage(pipeline_dag_id, pipeline_run_id)

    pipeline_args = (DAG_ID, "{{ run_id }}")
    prepare(*pipeline_args) >> train(*pipeline_args) >> evaluate(*pipeline_args) >> validate(*pipeline_args) \
        >> register(*pipeline_args) >> publish(*pipeline_args)
