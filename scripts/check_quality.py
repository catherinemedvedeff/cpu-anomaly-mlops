"""Обучение, оценка и фактический Quality Gate для CI без публикации модели."""

import json
from pathlib import Path

from src.evaluate import evaluate_with_tracking
from src.quality_gate import check_quality
from src.train import train_with_tracking
from src.tracking import TrackingError


def main():
    output = Path("artifacts/ci")
    output.mkdir(parents=True, exist_ok=True)
    model = output / "model.joblib"
    report_path = output / "quality-gate.json"
    try:
        _, run_id, _ = train_with_tracking("params.yaml", "data/train.csv", model, output / "run-id.txt")
        evaluate_with_tracking(model, "data/eval.csv", output / "metrics.json", run_id,
                               scenarios_path=Path("eval/scenarios.json"))
        report = check_quality(run_id)
    except Exception as error:
        # Не выводим детали исключения SDK, которые могут содержать настройки подключения.
        reason = str(error) if isinstance(error, TrackingError) else type(error).__name__
        report = {"status": "FAIL", "error_type": "technical", "reasons": [reason]}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Quality Gate: {report['status']} (report: {report_path})")
    return 0 if report["status"] == "PASS" and report["error_type"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
