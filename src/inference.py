"""Оценка исходной телеметрии CPU с помощью артефакта обученной модели."""

import numpy as np

from .features import generate_features
from .preprocessing import validate_telemetry


def score_validated_telemetry(data, artifact):
    """Оценивает проверенную телеметрию, сохраняя индексы и метки оценённых строк."""
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    if list(model.feature_names_in_) != feature_names:
        raise ValueError("The artifact feature order differs from the trained model")

    featured = generate_features(data, **artifact["preprocessing"])
    positive = np.flatnonzero(model.classes_ == 1).item()
    scores = model.predict_proba(featured[feature_names])[:, positive] if len(featured) else np.empty(0)
    predictions = (scores >= artifact["threshold"]).astype(int)
    return featured.assign(score=scores, prediction=predictions)


def predict_telemetry(data, artifact):
    """Проверяет и оценивает DataFrame с неразмеченной телеметрией."""
    return score_validated_telemetry(validate_telemetry(data), artifact)
