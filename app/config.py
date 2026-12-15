"""Настройки окружения для загрузки опубликованной модели."""

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from src.tracking import TrackingError, model_alias, model_name


def _required_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise TrackingError(f"Set {name} to load the published model")
    return value


@dataclass(frozen=True)
class Settings:
    tracking_uri: str = field(repr=False)
    model_name: str
    model_alias: str

    @classmethod
    def from_env(cls):
        uri = _required_env("MLFLOW_TRACKING_URI")
        try:
            address = urlsplit(uri)
        except ValueError:
            raise TrackingError("Invalid MLFLOW_TRACKING_URI") from None

        if address.scheme in {"http", "https"}:
            if not address.hostname or address.username is not None or address.query or address.fragment:
                raise TrackingError("Use an MLflow server URL without embedded credentials, query or fragment")
            # MLflow читает необязательные учётные данные непосредственно из окружения.
            username = os.environ.get("MLFLOW_TRACKING_USERNAME")
            password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
            if bool(username) != bool(password):
                raise TrackingError("Set both MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD, or neither")

        return cls(uri, model_name(), model_alias())
