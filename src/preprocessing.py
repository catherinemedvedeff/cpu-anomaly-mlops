"""Чтение и проверка минутной телеметрии CPU и разметки."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

ANOMALY_TYPES = ("spike", "drop", "sustained_deviation", "level_shift", "high_variance", "flatline")


def _require_columns(data, columns):
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if data[list(columns)].isna().any().any():
        raise ValueError(f"Missing values in required columns: {', '.join(columns)}")


def validate_telemetry(data):
    """Возвращает копию с временными метками UTC, отсортированную по времени, с исходными индексами."""
    if data.empty:
        raise ValueError("The telemetry dataset is empty")
    _require_columns(data, ("timestamp", "cpu_utilization"))
    cpu = data["cpu_utilization"]
    if not is_numeric_dtype(cpu) or cpu.dtype.kind not in "iuf":
        raise ValueError("cpu_utilization must contain real numbers")
    if not np.isfinite(cpu).all() or not cpu.between(0, 100).all():
        raise ValueError("cpu_utilization must be finite and between 0 and 100")

    try:
        timestamps = pd.to_datetime(data["timestamp"], format="ISO8601", utc=True)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid timestamp: {error}") from error
    if timestamps.isna().any() or is_numeric_dtype(data["timestamp"]):
        raise ValueError("timestamp must contain valid datetimes")
    ordered = data.assign(timestamp=timestamps).sort_values("timestamp", kind="stable")

    if "scenario_id" in ordered:
        _require_columns(ordered, ("scenario_id",))
        if ordered["scenario_id"].astype(str).str.strip().eq("").any():
            raise ValueError("scenario_id cannot be blank")
        series = ordered.groupby("scenario_id", sort=False)
    else:
        series = [(None, ordered)]

    for scenario_id, observations in series:
        scope = f" in scenario {scenario_id!r}" if scenario_id is not None else ""
        if observations["timestamp"].duplicated().any():
            raise ValueError(f"Duplicate timestamps{scope}")
        spacing = observations["timestamp"].diff().iloc[1:]
        if not spacing.eq(pd.Timedelta(minutes=1)).all():
            raise ValueError(f"Timestamps must be exactly one minute apart{scope}")
    return ordered


def validate_labels(data):
    """Проверяет разметку независимо от полей телеметрии."""
    _require_columns(data, ("is_anomaly", "anomaly_type"))
    labels = data["is_anomaly"]
    if labels.dtype.kind not in "iuf" or not labels.isin([0, 1]).all():
        raise ValueError("is_anomaly must contain only 0 or 1")
    kinds = data["anomaly_type"]
    if not kinds.isin(("normal", *ANOMALY_TYPES)).all():
        raise ValueError("Unknown anomaly_type")
    if not kinds.eq("normal").eq(labels.eq(0)).all():
        raise ValueError("anomaly_type must be 'normal' exactly when is_anomaly is 0")


def load_dataset(path, *, labeled=False):
    """Читает и проверяет CSV, сохраняя исходные индексы строк с нуля."""
    try:
        data = pd.read_csv(path, dtype={"scenario_id": "string"}, skip_blank_lines=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path}: the CSV dataset is empty") from error
    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError(f"{path}: CSV rows have more fields than the header")
    data = validate_telemetry(data)
    if labeled:
        validate_labels(data)
    return data


def validate_scenarios(data, path):
    """Сравнивает метки с успешными сценариями по хронологическим позициям с нуля."""
    if "scenario_id" not in data:
        raise ValueError("Scenario verification requires a scenario_id column")
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        raise ValueError("The scenario manifest must contain a list of scenarios")
    expected = {}
    seen = set()
    for entry in manifest:
        scenario_id = entry["scenario_id"]
        if scenario_id in seen:
            raise ValueError(f"Duplicate scenario {scenario_id!r} in the manifest")
        seen.add(scenario_id)
        if entry["expected"]["status"] == "success":
            expected[scenario_id] = entry

    actual_ids = set(data["scenario_id"])
    if actual_ids != expected.keys():
        missing = sorted(expected.keys() - actual_ids)
        unexpected = sorted(actual_ids - expected.keys())
        raise ValueError(f"Scenario IDs differ from the manifest. Missing: {missing}. Unexpected: {unexpected}")

    for scenario_id, observations in data.groupby("scenario_id", sort=False):
        entry = expected[scenario_id]
        reference = entry["expected"]
        ordered = observations.sort_values("timestamp")
        anomalous = ordered["is_anomaly"].eq(1).to_numpy()
        positions = np.flatnonzero(anomalous).tolist()
        if (
            bool(positions) != reference["anomaly_present"]
            or positions != sorted(reference["anomaly_indices"])
            or not ordered.loc[anomalous, "anomaly_type"].eq(entry["anomaly_type"]).all()
            or (not positions and entry["anomaly_type"] != "normal")
        ):
            raise ValueError(f"Labels for scenario {scenario_id!r} differ from the manifest")
