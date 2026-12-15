import pandas as pd
import pytest

from src.preprocessing import validate_telemetry


@pytest.fixture
def unordered_telemetry():
    return pd.DataFrame(
        {
            "timestamp": [
                "2026-01-12T03:02:00+03:00",
                "2026-01-11T19:00:00-05:00",
                "2026-01-12T00:01:00Z",
            ],
            "cpu_utilization": [64.5, 23.0, 38.25],
            "is_anomaly": [1, 0, 0],
        },
        index=[42, 7, 19],
    )


@pytest.fixture
def overlapping_scenarios():
    minutes = pd.date_range("2026-01-12", periods=4, freq="min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": minutes[[2, 2, 0, 1, 3, 1]],
            "cpu_utilization": [72, 12, 10, 71, 73, 11],
            "scenario_id": ["b", "a", "a", "b", "b", "a"],
        }
    )


def test_validate_telemetry_sorts_and_normalizes_to_utc(unordered_telemetry):
    validated = validate_telemetry(unordered_telemetry)

    expected = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-12", periods=3, freq="min", tz="UTC"),
            "cpu_utilization": [23.0, 38.25, 64.5],
            "is_anomaly": [0, 0, 1],
        },
        index=[7, 19, 42],
    )
    pd.testing.assert_frame_equal(validated, expected)


def test_validate_telemetry_leaves_input_unchanged(unordered_telemetry):
    original = unordered_telemetry.copy(deep=True)

    validate_telemetry(unordered_telemetry)

    pd.testing.assert_frame_equal(unordered_telemetry, original)


def test_validate_telemetry_rejects_duplicate_instants(unordered_telemetry):
    unordered_telemetry.loc[42, "timestamp"] = "2026-01-11T19:01:00-05:00"

    with pytest.raises(ValueError, match="Duplicate timestamps"):
        validate_telemetry(unordered_telemetry)


def test_validate_telemetry_rejects_a_gap(unordered_telemetry):
    unordered_telemetry.loc[42, "timestamp"] = "2026-01-12T00:03:00Z"

    with pytest.raises(ValueError, match="exactly one minute apart"):
        validate_telemetry(unordered_telemetry)


@pytest.mark.parametrize("column", ["timestamp", "cpu_utilization"])
def test_validate_telemetry_rejects_missing_columns(unordered_telemetry, column):
    with pytest.raises(ValueError, match=f"Missing columns: {column}"):
        validate_telemetry(unordered_telemetry.drop(columns=column))


@pytest.mark.parametrize("column", ["timestamp", "cpu_utilization"])
def test_validate_telemetry_rejects_missing_values(unordered_telemetry, column):
    unordered_telemetry.loc[42, column] = None

    with pytest.raises(ValueError, match="Missing values in required columns"):
        validate_telemetry(unordered_telemetry)


def test_validate_telemetry_accepts_overlapping_scenarios(overlapping_scenarios):
    validated = validate_telemetry(overlapping_scenarios)

    pd.testing.assert_frame_equal(
        validated.loc[validated["scenario_id"].eq("a")],
        overlapping_scenarios.loc[[2, 5, 1]],
    )
    pd.testing.assert_frame_equal(
        validated.loc[validated["scenario_id"].eq("b")],
        overlapping_scenarios.loc[[3, 0, 4]],
    )


def test_validate_telemetry_rejects_a_gap_within_a_scenario(overlapping_scenarios):
    # В сценарии b есть измерение на минуте, которая пропущена в сценарии a.
    telemetry = overlapping_scenarios.drop(index=5)

    with pytest.raises(ValueError, match="exactly one minute apart.*scenario 'a'"):
        validate_telemetry(telemetry)
