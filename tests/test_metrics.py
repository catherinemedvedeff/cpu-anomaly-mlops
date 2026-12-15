import json

import numpy as np
import pandas as pd
import pytest

from src import evaluate as evaluation
from src.features import MIN_PERIODS, WINDOWS


def scored_rows(labels, predictions, scores, *, anomaly_types=None):
    if anomaly_types is None:
        anomaly_types = ["spike" if label == 1 else "normal" for label in labels]
    return pd.DataFrame(
        {
            "is_anomaly": labels,
            "anomaly_type": anomaly_types,
            "prediction": predictions,
            "score": scores,
        }
    )


def test_binary_metrics_and_recall_by_anomaly_type():
    scored = scored_rows(
        labels=[0, 1, 1, 0, 1, 1, 0, 0, 1, 0],
        predictions=[0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
        scores=[0.35, 0.95, 0.4, 0.9, 0.1, 0.8, 0.05, 0.45, 0.3, 0.2],
        anomaly_types=[
            "normal", "spike", "drop", "normal", "drop",
            "drop", "normal", "normal", "spike", "normal",
        ],
    )

    result = evaluation.calculate_metrics(scored, scored)

    # Положительные примеры занимают места 1, 3, 5, 7 и 9 при сортировке score по убыванию.
    expected_metrics = {
        "tp": 2,
        "tn": 4,
        "fp": 1,
        "fn": 3,
        "f1": 1 / 2,
        "precision": 2 / 3,
        "recall": 2 / 5,
        "fpr": 1 / 5,
        "average_precision": (1 + 2 / 3 + 3 / 5 + 4 / 7 + 5 / 9) / 5,
    }
    assert result["metrics"] == pytest.approx(expected_metrics, rel=0, abs=1e-12)
    assert result["recall_by_type"] == {
        "spike": {"support": 2, "recall": 1 / 2},
        "drop": {"support": 3, "recall": pytest.approx(1 / 3, rel=0, abs=1e-12)},
        "sustained_deviation": {"support": 0, "recall": None},
        "level_shift": {"support": 0, "recall": None},
        "high_variance": {"support": 0, "recall": None},
        "flatline": {"support": 0, "recall": None},
    }


def test_average_precision_changes_with_score_ranking_at_fixed_predictions():
    scored = scored_rows([1, 0, 1, 0], [1, 1, 0, 0], [0.9, 0.8, 0.4, 0.3])
    reordered = scored.assign(score=[0.8, 0.9, 0.3, 0.4])

    original_metrics = evaluation.calculate_metrics(scored, scored)["metrics"]
    reordered_metrics = evaluation.calculate_metrics(reordered, reordered)["metrics"]

    # Положительные примеры смещаются с мест 1 и 3 на места 2 и 4.
    assert original_metrics["average_precision"] == pytest.approx(5 / 6, rel=0, abs=1e-12)
    assert reordered_metrics["average_precision"] == pytest.approx(1 / 2, rel=0, abs=1e-12)


@pytest.mark.parametrize(
    "labels,predictions,scores,expected",
    [
        pytest.param(
            [0, 1, 0, 1], [0, 1, 0, 1], [0.05, 0.9, 0.2, 0.8],
            {
                "tp": 2, "tn": 2, "fp": 0, "fn": 0,
                "f1": 1, "precision": 1, "recall": 1, "fpr": 0, "average_precision": 1,
            },
            id="perfect-predictions",
        ),
        pytest.param(
            [1, 0, 1, 0], [0, 0, 0, 0], [0.4, 0.3, 0.2, 0.1],
            {
                "tp": 0, "tn": 2, "fp": 0, "fn": 2,
                "f1": 0, "precision": 0, "recall": 0, "fpr": 0, "average_precision": 5 / 6,
            },
            id="no-predicted-anomalies",
        ),
        pytest.param(
            [0, 0, 0], [1, 0, 0], [0.8, 0.4, 0.1],
            {
                "tp": 0, "tn": 2, "fp": 1, "fn": 0,
                "f1": 0, "precision": 0, "recall": 0, "fpr": 1 / 3, "average_precision": None,
            },
            id="no-positive-labels",
        ),
        pytest.param(
            [1, 1, 1], [1, 0, 1], [0.9, 0.1, 0.7],
            {
                "tp": 2, "tn": 0, "fp": 0, "fn": 1,
                "f1": 4 / 5, "precision": 1, "recall": 2 / 3, "fpr": None, "average_precision": 1,
            },
            id="no-negative-labels",
        ),
    ],
)
def test_metric_edge_cases(labels, predictions, scores, expected):
    scored = scored_rows(labels, predictions, scores)

    metrics = evaluation.calculate_metrics(scored, scored)["metrics"]

    assert metrics == pytest.approx(expected, rel=0, abs=1e-12)


def test_metrics_are_undefined_when_all_rows_are_excluded():
    rows = scored_rows([1, 0], [1, 0], [0.9, 0.1])
    data = rows[["is_anomaly", "anomaly_type"]]

    result = evaluation.calculate_metrics(data, rows.iloc[:0])

    assert result["metrics"] == {
        "tp": 0, "tn": 0, "fp": 0, "fn": 0,
        "f1": None, "precision": None, "recall": None, "fpr": None, "average_precision": None,
    }
    assert result["observations"] == {
        "raw": 2, "evaluated": 0, "excluded": 2,
        "raw_anomalies": 1, "evaluated_anomalies": 0, "excluded_anomalies": 1,
    }
    assert result["recall_by_type"]["spike"] == {"support": 0, "recall": None}


class CpuScoreStub:
    feature_names_in_ = ["cpu_utilization"]
    classes_ = np.array([1, 0])

    def predict_proba(self, features):
        scores = features["cpu_utilization"].to_numpy() / 100
        return np.column_stack((scores, 1 - scores))


def scenario_telemetry(scenario_id, evaluated_cpu, evaluated_types):
    anomaly_types = ["drop"] + ["normal"] * 4 + evaluated_types
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-12", periods=len(anomaly_types), freq="min", tz="UTC"),
            "cpu_utilization": [95, 70, 30, 25, 15] + evaluated_cpu,
            "is_anomaly": [int(kind != "normal") for kind in anomaly_types],
            "anomaly_type": anomaly_types,
            "scenario_id": scenario_id,
        }
    )


def test_evaluate_pools_scored_rows_after_each_scenario_warmup(tmp_path, monkeypatch):
    dataset = tmp_path / "synthetic.csv"
    output = tmp_path / "metrics.json"
    first = scenario_telemetry("a", [90, 10], ["spike", "normal"])
    second = scenario_telemetry("b", [20, 30, 40, 80], ["drop", "drop", "drop", "normal"])
    pd.concat([first, second], ignore_index=True).to_csv(dataset, index=False)
    artifact = {
        "model": CpuScoreStub(),
        "feature_version": "v1",
        "feature_names": ["cpu_utilization"],
        "preprocessing": {"windows": WINDOWS, "min_periods": MIN_PERIODS},
        "threshold": 0.5,
    }
    monkeypatch.setattr(evaluation.joblib, "load", lambda path: artifact)

    result = evaluation.evaluate(tmp_path / "stub.joblib", dataset, output)

    # F1 сценариев равны 1 и 0. При объединении получаем один TP, один FP и три FN.
    by_scenario = {scenario["scenario_id"]: scenario["metrics"]["f1"] for scenario in result["scenarios"]}
    assert by_scenario == {"a": 1.0, "b": 0.0}
    assert result["metrics"] == pytest.approx(
        {
            "tp": 1, "tn": 1, "fp": 1, "fn": 3,
            "f1": 1 / 3, "precision": 1 / 2, "recall": 1 / 4, "fpr": 1 / 2,
            # Четыре истинные аномалии занимают места 1, 3, 4 и 5.
            "average_precision": (1 + 2 / 3 + 3 / 4 + 4 / 5) / 4,
        },
        rel=0,
        abs=1e-12,
    )
    assert result["observations"] == {
        "raw": 16, "evaluated": 6, "excluded": 10,
        "raw_anomalies": 6, "evaluated_anomalies": 4, "excluded_anomalies": 2,
    }
    assert result["recall_by_type"]["spike"] == {"support": 1, "recall": 1.0}
    assert result["recall_by_type"]["drop"] == {"support": 3, "recall": 0.0}
    assert json.loads(output.read_text(encoding="utf-8")) == result
