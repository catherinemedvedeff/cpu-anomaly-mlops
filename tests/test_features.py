from math import sqrt

import pandas as pd
import pytest

from src.features import FEATURE_SETS, generate_features


# Допуск учитывает округление значений в масштабе процентных пунктов загрузки CPU.
FEATURE_TOLERANCE = 1e-10


def minute_telemetry(cpu_values, *, start="2026-01-12"):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=len(cpu_values), freq="min", tz="UTC"),
            "cpu_utilization": cpu_values,
        }
    )


def test_feature_sets_define_ordered_model_inputs():
    v1 = ["cpu_utilization"]
    v2 = v1 + ["cpu_diff_1", "rolling_mean_5", "rolling_std_5", "deviation_5"]
    v3 = v2 + [
        "rolling_mean_30",
        "rolling_std_30",
        "deviation_30",
        "mean_diff_5_30",
        "rolling_std_180",
        "deviation_180",
    ]

    assert FEATURE_SETS == {"v1": v1, "v2": v2, "v3": v3}


def test_calculates_features_at_first_row_after_warmup():
    data = minute_telemetry([2, 4, 6, 8, 10, 20])
    featured = generate_features(data.iloc[::-1])

    # Окно из пяти точек содержит [4, 6, 8, 10, 20]. Оба длинных окна используют
    # все шесть значений. Среднее предыдущих пяти равно 6, а для выборочных
    # стандартных отклонений в знаменателе используется n - 1.
    expected = {
        "cpu_utilization": 20,
        "cpu_diff_1": 10,
        "rolling_mean_5": 48 / 5,
        "rolling_std_5": sqrt(38.8),
        "deviation_5": 14,
        "rolling_mean_30": 25 / 3,
        "rolling_std_30": sqrt(122 / 3),
        "deviation_30": 14,
        "mean_diff_5_30": 19 / 15,
        "rolling_mean_180": 25 / 3,
        "rolling_std_180": sqrt(122 / 3),
        "deviation_180": 14,
    }
    assert featured.loc[5, list(expected)].to_dict() == pytest.approx(
        expected, rel=0, abs=FEATURE_TOLERANCE
    )


def test_long_windows_drop_observations_outside_their_boundaries():
    data = minute_telemetry([80] + [20] * 149 + [80] + [20] * 29 + [50])
    featured = generate_features(data)

    # На минуте 180 текущее окно из 30 точек начинается с 151-й минуты, а
    # окно из 180 точек — с 1-й. Для отклонений оба окна заканчиваются на минуте 179.
    # В текущих окнах значения выше 20 — [50] и [80, 50].
    expected = {
        "rolling_mean_30": 21,
        "rolling_std_30": sqrt(30),
        "deviation_30": 28,
        "mean_diff_5_30": 5,
        "rolling_mean_180": 20.5,
        "rolling_std_180": sqrt(4455 / 179),
        "deviation_180": 88 / 3,
    }
    assert featured.loc[180, list(expected)].to_dict() == pytest.approx(
        expected, rel=0, abs=FEATURE_TOLERANCE
    )


def test_warmup_drops_first_five_chronological_rows():
    data = minute_telemetry([12, 14, 11, 15, 17, 16, 25, 18]).assign(
        is_anomaly=[0, 0, 0, 0, 0, 0, 1, 0],
        anomaly_type=["normal"] * 6 + ["spike", "normal"],
    )

    featured = generate_features(data.iloc[::-1])

    model_inputs = featured[FEATURE_SETS["v3"]]
    assert model_inputs.index.tolist() == [5, 6, 7]
    pd.testing.assert_frame_equal(featured[data.columns], data.loc[[5, 6, 7]])


@pytest.mark.parametrize("count", [1, 5])
def test_short_series_returns_empty_frame_with_feature_columns(count):
    data = minute_telemetry([20] * count)

    featured = generate_features(data)

    assert featured.empty
    assert set(data.columns).union(FEATURE_SETS["v3"]).issubset(featured.columns)


def test_future_cpu_changes_do_not_affect_earlier_features():
    data = minute_telemetry([20 + minute % 11 for minute in range(190)])
    modified = data.copy()
    modified.loc[187:, "cpu_utilization"] = [80, 70, 90]
    columns = FEATURE_SETS["v3"]

    original_features = generate_features(data)[columns]
    modified_features = generate_features(modified)[columns]

    assert modified_features.loc[187:, "cpu_utilization"].tolist() == [80, 70, 90]
    pd.testing.assert_frame_equal(
        original_features.loc[:186],
        modified_features.loc[:186],
        rtol=0,
        atol=FEATURE_TOLERANCE,
    )


def test_scenarios_have_independent_features_and_warmup():
    first = minute_telemetry([10, 12, 11, 15, 14, 18, 19, 17]).assign(scenario_id="a")
    second = minute_telemetry(
        [72, 70, 77, 74, 73, 78, 70, 71, 79], start="2026-01-12 00:02"
    ).set_axis(range(100, 109)).assign(scenario_id="b")
    combined = pd.concat([first, second]).sort_values("timestamp")

    featured = generate_features(combined)
    first_features = featured.loc[featured["scenario_id"].eq("a")]
    second_features = featured.loc[featured["scenario_id"].eq("b")]

    assert first_features.index.tolist() == [5, 6, 7]
    assert second_features.index.tolist() == [105, 106, 107, 108]
    pd.testing.assert_frame_equal(
        first_features, generate_features(first), rtol=0, atol=FEATURE_TOLERANCE
    )
    pd.testing.assert_frame_equal(
        second_features, generate_features(second), rtol=0, atol=FEATURE_TOLERANCE
    )

    modified = combined.copy()
    modified.loc[second.index, "cpu_utilization"] = 95
    after_change = generate_features(modified)
    pd.testing.assert_frame_equal(
        first_features,
        after_change.loc[after_change["scenario_id"].eq("a")],
        rtol=0,
        atol=FEATURE_TOLERANCE,
    )
