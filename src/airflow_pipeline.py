"""Функции этапов выпуска модели Airflow в локальном Git-репозитории."""

from contextlib import chdir, contextmanager, redirect_stderr, redirect_stdout
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASETS = ("data/train.csv", "data/eval.csv", "data/validation.csv")
EVAL_METRICS = ("f1", "precision", "recall", "fpr", "average_precision")
GATE_CHECKS = (
    "candidate_run", "candidate_model_id", "candidate_f1", "candidate_dataset_version",
    "candidate_scenarios_version", "candidate_f1_method", "absolute_threshold",
    "champion_version", "champion_run", "champion_f1", "champion_dataset_version",
    "champion_scenarios_version", "champion_f1_method", "same_dataset_version",
    "same_scenarios_version", "same_f1_method", "no_regression",
)


class PipelineError(RuntimeError):
    """Ошибка этапа, сообщение которой безопасно выводить."""


def command_output(*args):
    return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True).strip()


def git_commit():
    try:
        root = command_output("git", "rev-parse", "--show-toplevel")
        commit = command_output("git", "rev-parse", "--verify", "HEAD")
    except subprocess.CalledProcessError:
        raise PipelineError("The project directory must contain a Git checkout") from None
    if Path(root).resolve() != Path.cwd().resolve():
        raise PipelineError("The working directory must be the root of the project checkout")
    if command_output("git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"):
        raise PipelineError("The Git working tree must be clean")
    print(f"git_commit={commit}")
    return commit


def require_file(path):
    if not path.is_file():
        raise PipelineError(f"Required file is missing: {path.name}")
    return path


@contextmanager
def quiet_ml_output():
    # Изолированный процесс задачи может скрыть вывод Python, SDK и нативных
    # библиотек, сохраняя безопасные сводки этапа после вызова.
    previous_level = logging.root.manager.disable
    with open(os.devnull, "w") as sink, os.fdopen(os.dup(1), "wb") as stdout, os.fdopen(os.dup(2), "wb") as stderr:
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            logging.disable(logging.CRITICAL)
            # Обычные потоки остаются открытыми для логгеров SDK, созданных при импорте.
            out_stream = sys.stdout if sys.stdout is sys.__stdout__ else sink
            err_stream = sys.stderr if sys.stderr is sys.__stderr__ else sink
            with redirect_stdout(out_stream), redirect_stderr(err_stream):
                yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(stdout.fileno(), 1)
            os.dup2(stderr.fileno(), 2)
            logging.disable(previous_level)


def report_object(value):
    return value if isinstance(value, dict) else {}


def metric_value(value):
    return value if type(value) in (int, float) and 0 <= value <= 1 else "unavailable"


def log_evaluation(report):
    metrics = report_object(report.get("metrics"))
    print("evaluation " + " ".join(f"{name}={metric_value(metrics.get(name))}" for name in EVAL_METRICS))


def log_quality_gate(report):
    status = report.get("status")
    candidate = report_object(report.get("candidate"))
    champion = report_object(report.get("champion"))
    champion_f1 = metric_value(champion.get("f1"))
    summary = (
        f"quality_gate status={status if status in ('PASS', 'FAIL') else 'unavailable'} "
        f"candidate_f1={metric_value(candidate.get('f1'))} minimum={metric_value(report.get('minimum'))}"
    )
    if champion_f1 != "unavailable":
        summary += f" champion_f1={champion_f1}"
    print(summary)
    if status == "FAIL":
        checks = report_object(report.get("checks"))
        failed = [check for check in GATE_CHECKS if checks.get(check) == "FAIL"]
        for check in failed:
            print(f"quality_gate failed_check={check}")
        if report.get("error_type") == "technical":
            print("quality_gate reason: A technical error occurred during Quality Gate")
        elif not failed:
            print("quality_gate reason: Quality Gate reported a failure without a recognized failed check")


def champion_version(value):
    return value if type(value) is int and value > 0 else "unavailable"


def log_publication(report):
    status = report.get("status")
    if status not in ("PUBLISHED", "ALREADY_PUBLISHED", "REJECTED", "ERROR"):
        status = "unavailable"
    confirmed = report.get("champion_confirmed") is True
    previous_value = report.get("previous_champion_version", "unavailable")
    previous = "none" if confirmed and previous_value is None else champion_version(previous_value)
    current = "unavailable"
    if confirmed:
        value = report.get("current_champion_version", "unavailable")
        current = "none" if value is None else champion_version(value)
    print(f"publication status={status} previous_champion_version={previous} "
          f"current_champion_version={current} champion_confirmed={str(confirmed).lower()}")


def save_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_run_id(run_dir):
    run_id = (run_dir / "run-id.txt").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise PipelineError("Invalid MLflow run ID in run-id.txt")
    print(f"mlflow_run_id={run_id}")
    return run_id


def model_version(registered, run_id):
    if not isinstance(registered, dict) or registered.get("run_id") != run_id:
        raise PipelineError("Registered model run ID does not match the training run")
    version = registered.get("version")
    if type(version) is not int or version < 1:
        raise PipelineError("Invalid registered model version")
    print(f"model_version={version}")
    return version


@contextmanager
def stage_run(stage, dag_id, airflow_run_id):
    """Проверяет идентификаторы выпуска и фиксирует начало задачи до выполнения операций."""
    if not dag_id or not airflow_run_id:
        raise PipelineError("The Airflow DAG ID and run ID are required")
    run_dir = Path("artifacts/pipeline") / hashlib.sha256(airflow_run_id.encode("utf-8")).hexdigest()
    print(f"dag_id={dag_id!r} airflow_run_id={airflow_run_id!r} stage={stage} status=started")
    try:
        with chdir(PROJECT_DIR):
            commit = git_commit()
            identity = {"dag_id": dag_id, "airflow_run_id": airflow_run_id, "git_commit": commit}
            if stage == "prepare":
                run_dir.mkdir(parents=True, mode=0o700)
            else:
                metadata = json.loads((run_dir / "prepare.json").read_text(encoding="utf-8"))
                if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in identity.items()):
                    raise PipelineError("Current Git commit or Airflow run does not match prepare.json")
                # Атомарно фиксируем начало задачи, блокируя повтор даже после ошибки предыдущей попытки.
                (run_dir / f".{stage}.started").touch(exist_ok=False)
            yield run_dir, identity
    except FileExistsError:
        message = "already started in this DAG Run. Create a new DAG Run."
    except subprocess.CalledProcessError as error:
        message = f"command exited with code {error.returncode}"
    except PipelineError as error:
        message = str(error)
    except Exception as error:
        # Исключения библиотек могут содержать учётные данные или исходные ответы серверов.
        message = f"operation failed ({type(error).__name__})"
    else:
        print(f"stage={stage} status=succeeded artifacts={run_dir}")
        return
    print(f"stage={stage} status=failed: {message}")
    raise PipelineError(f"{stage}: {message}") from None


def prepare(dag_id, airflow_run_id):
    # Только этот этап выполняется в Python-окружении Airflow.
    with stage_run("prepare", dag_id, airflow_run_id) as (run_dir, metadata):
        for name in (*DATASETS, "eval/scenarios.json", "params.yaml", "quality_gate.yaml", "uv.lock"):
            require_file(Path(name))

        python = require_file(PROJECT_DIR / ".venv/bin/python")
        with Path("uv.lock").open("rb") as lockfile:
            lock_hash = hashlib.file_digest(lockfile, "sha256").hexdigest()
        metadata.update(
            python_version=command_output(str(python), "--version").removeprefix("Python "),
            uv_version=command_output("uv", "--version"),
            uv_lock_sha256=lock_hash,
        )
        python_version = re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", metadata["python_version"])
        uv_version = re.match(r"uv ([0-9]+\.[0-9]+\.[0-9]+)(?: |$)", metadata["uv_version"])
        print(f"environment_ready python_version={python_version[0] if python_version else 'unavailable'} "
              f"uv_version={uv_version[1] if uv_version else 'unavailable'}")
        with (run_dir / "prepare.json").open("x", encoding="utf-8") as output:
            json.dump(metadata, output, indent=2)
            output.write("\n")


def train(dag_id, airflow_run_id):
    with stage_run("train", dag_id, airflow_run_id) as (run_dir, identity):
        with quiet_ml_output():
            from .train import train_with_tracking

            train_with_tracking("params.yaml", "data/train.csv", run_dir / "model.joblib", run_dir / "run-id.txt",
                                airflow=identity)
        require_file(run_dir / "model.joblib")
        read_run_id(run_dir)


def evaluate(dag_id, airflow_run_id):
    with stage_run("evaluate", dag_id, airflow_run_id) as (run_dir, identity):
        run_id = read_run_id(run_dir)
        model = require_file(run_dir / "model.joblib")
        output = run_dir / "metrics.json"
        try:
            with quiet_ml_output():
                from .evaluate import evaluate_with_tracking

                report = evaluate_with_tracking(model, "data/eval.csv", output, run_id,
                                                scenarios_path=Path("eval/scenarios.json"), airflow=identity)
        except Exception:
            # Отчёт мог сохраниться до ошибки передачи результатов в MLflow.
            try:
                report = json.loads(output.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                report = None
            if isinstance(report, dict):
                log_evaluation(report)
            else:
                print(f"operation=src.evaluate report={output.name} summary=unavailable")
            raise
        log_evaluation(report)
        require_file(output)


def validate(dag_id, airflow_run_id):
    with stage_run("validate", dag_id, airflow_run_id) as (run_dir, _):
        run_id = read_run_id(run_dir)
        with quiet_ml_output():
            from .quality_gate import check_quality

            result = check_quality(run_id)
        log_quality_gate(result)
        save_report(run_dir / "quality-gate.json", result)
        if result["error_type"] == "technical":
            raise PipelineError("Quality Gate encountered a technical error")
        if result["status"] != "PASS":
            raise PipelineError("Quality Gate rejected the candidate")


def register(dag_id, airflow_run_id):
    with stage_run("register", dag_id, airflow_run_id) as (run_dir, _):
        run_id = read_run_id(run_dir)
        with quiet_ml_output():
            from .registry import register_run_model

            result = register_run_model(run_id)
        save_report(run_dir / "model-version.json", result)
        model_version(result, run_id)


def publish(dag_id, airflow_run_id):
    with stage_run("publish", dag_id, airflow_run_id) as (run_dir, _):
        run_id = read_run_id(run_dir)
        registered = json.loads((run_dir / "model-version.json").read_text(encoding="utf-8"))
        version = model_version(registered, run_id)
        with quiet_ml_output():
            from .publish import publish_model

            result = publish_model(run_id, version)
        log_publication(result)
        save_report(run_dir / "publish.json", result)
        if result["status"] not in ("PUBLISHED", "ALREADY_PUBLISHED"):
            raise PipelineError("Publication did not succeed")
