"""Схемы запросов и ответов API обнаружения аномалий CPU."""

from typing import Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.preprocessing import validate_telemetry


class _ApiSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TelemetryMeasurement(_ApiSchema):
    timestamp: str = Field(description="ISO 8601 timestamp. A missing UTC offset is interpreted as UTC.")
    cpu_utilization: float = Field(ge=0, le=100, allow_inf_nan=False)


class PredictRequest(_ApiSchema):
    telemetry: list[TelemetryMeasurement] = Field(min_length=6, max_length=1440)

    def to_dataframe(self) -> pd.DataFrame:
        """Формирует вход модели в порядке запроса, чтобы source_index ссылался на исходные строки."""
        return pd.DataFrame([measurement.model_dump() for measurement in self.telemetry])

    @model_validator(mode="after")
    def validate_series(self) -> Self:
        # Общий валидатор проверяет копию, отсортированную по времени в UTC.
        try:
            validate_telemetry(self.to_dataframe())
        except OverflowError:
            # Разность далёких дат может выходить за пределы диапазона timedelta в pandas.
            raise ValueError("Timestamps must be exactly one minute apart") from None
        return self


class Prediction(_ApiSchema):
    source_index: int = Field(ge=0)
    timestamp: str = Field(json_schema_extra={"format": "date-time"})
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    prediction: int = Field(ge=0, le=1)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: str) -> str:
        if pd.isna(pd.to_datetime(value, format="ISO8601", utc=True)):
            raise ValueError("timestamp must contain a valid datetime")
        return value


class PredictResponse(_ApiSchema):
    request_id: str
    model_version: int = Field(gt=0)
    processing_ms: float = Field(ge=0, allow_inf_nan=False)
    excluded_count: int = Field(ge=0, description="Number of measurements excluded during warm-up.")
    predictions: list[Prediction] = Field(description="Predictions after the five chronological warm-up measurements.")


class HealthResponse(_ApiSchema):
    status: str
    model_loaded: bool


class VersionResponse(_ApiSchema):
    model_name: str
    model_version: int = Field(gt=0)
    run_id: str
