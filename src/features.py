"""Расчёт причинных признаков, общих для обучения и оценки."""

import numpy as np
import pandas as pd

WINDOWS = [5, 30, 180]
MIN_PERIODS = 5

FEATURES_V1 = ["cpu_utilization"]
FEATURES_V2 = FEATURES_V1 + [
    "cpu_diff_1", "rolling_mean_5", "rolling_std_5", "deviation_5",
]
FEATURES_V3 = FEATURES_V2 + [
    "rolling_mean_30", "rolling_std_30", "deviation_30", "mean_diff_5_30",
    "rolling_std_180", "deviation_180",
]
FEATURE_SETS = {"v1": FEATURES_V1, "v2": FEATURES_V2, "v3": FEATURES_V3}


def generate_features(data, *, windows=WINDOWS, min_periods=MIN_PERIODS):
    """Вычисляет признаки проверенной телеметрии, сохраняя исходные индексы и метки."""
    ordered = data.sort_values("timestamp", kind="stable")
    groups = ordered.groupby("scenario_id", sort=False) if "scenario_id" in ordered else [(None, ordered)]
    featured_groups = []
    for scenario_id, observations in groups:
        featured = observations.copy()
        cpu = featured["cpu_utilization"]
        featured["cpu_diff_1"] = cpu.diff()
        for window in windows:
            rolling = cpu.rolling(window, min_periods=min_periods)
            featured[f"rolling_mean_{window}"] = rolling.mean()
            featured[f"rolling_std_{window}"] = rolling.std()
            previous_mean = cpu.shift(1).rolling(window, min_periods=min_periods).mean()
            featured[f"deviation_{window}"] = cpu - previous_mean
        featured["mean_diff_5_30"] = featured["rolling_mean_5"] - featured["rolling_mean_30"]

        # Для сдвинутого скользящего среднего нужны пять полных наблюдений до текущего.
        featured = featured.iloc[min_periods:]
        if not np.isfinite(featured[FEATURES_V3].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite features after warm-up in time series {scenario_id!r}")
        featured_groups.append(featured)
    return pd.concat(featured_groups)
