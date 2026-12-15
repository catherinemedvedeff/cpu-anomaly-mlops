"""HTTP-сервис опубликованной модели обнаружения аномалий CPU."""

import logging
import sys
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import model_loader
from .metrics import ServiceMetrics
from .schemas import HealthResponse, PredictRequest, PredictResponse, VersionResponse

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False


@asynccontextmanager
async def lifespan(application: FastAPI):
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        try:
            model, metadata = model_loader.load_model()
            info = VersionResponse(
                model_name=metadata["name"], model_version=metadata["version"], run_id=metadata["run_id"],
            )
        except Exception:
            logger.error("model_load_failed")
            raise RuntimeError("Could not load the published model") from None

        application.state.model = model
        application.state.model_info = info
        metrics = application.state.metrics = ServiceMetrics(info.model_version)
        logger.info("model_loaded model_name=%r model_version=%s run_id=%r",
                    info.model_name, info.model_version, info.run_id)
        stop = metrics.refresh_eval(info.run_id, logger)
        try:
            yield
        finally:
            stop.set()
    finally:
        application.state.model = None
        application.state.model_info = None
        logger.removeHandler(handler)
        handler.close()


app = FastAPI(title="CPU Anomaly Detector", lifespan=lifespan)


def route_path(request: Request) -> str:
    return getattr(request.scope.get("route"), "path", "<unmatched>")


def elapsed_ms(request: Request) -> float:
    return round((perf_counter() - request.state.started_at) * 1000, 3)


@app.middleware("http")
async def log_request(request: Request, call_next):
    if request.scope["path"].rstrip("/") == "/metrics":
        return await call_next(request)
    request.state.started_at = perf_counter()
    request_id = request.state.request_id = uuid4().hex
    request.state.prediction_counts = {}
    try:
        response = await call_next(request)
    except Exception:
        response = JSONResponse(status_code=500, content={"detail": "Internal server error"})

    response.headers["X-Request-ID"] = request_id
    info = getattr(request.app.state, "model_info", None)
    level = logging.INFO
    if response.status_code >= 500:
        level = logging.ERROR
    elif response.status_code >= 400:
        level = logging.WARNING
    counts = "".join(f" {key}={value}" for key, value in request.state.prediction_counts.items())
    route = route_path(request)
    duration = perf_counter() - request.state.started_at
    logger.log(level, "request_id=%s method=%s route=%s status=%s processing_ms=%.3f model_version=%s%s",
               request_id, request.method, route, response.status_code, round(duration * 1000, 3),
               info.model_version if info else "-", counts)
    metrics = getattr(request.app.state, "metrics", None)
    if metrics is not None and route != "/health":
        label = route if route in {"/predict", "/version"} else "other"
        category = response.status_code // 100
        status_class = f"{category}xx" if 1 <= category <= 5 else "other"
        metrics.requests.labels(label, status_class).inc()
        metrics.request_duration.labels(label).observe(duration)
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    if route_path(request) == "/predict" and isinstance(error.body, dict):
        telemetry = error.body.get("telemetry")
        if isinstance(telemetry, list):
            request.state.prediction_counts["input_count"] = len(telemetry)
    # Стандартные сведения об ошибках валидации могут содержать исходный ввод, включая NaN и Infinity.
    return JSONResponse(status_code=422, content={
        "detail": [{"loc": ["body"], "msg": "Invalid request", "type": "value_error"}],
    })


@app.get("/health")
def health(request: Request) -> HealthResponse:
    if getattr(request.app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model is unavailable")
    return HealthResponse(status="ok", model_loaded=True)


@app.get("/version")
def version(request: Request) -> VersionResponse:
    return request.app.state.model_info


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request) -> Response:
    return Response(
        generate_latest(request.app.state.metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST},
    )


@app.post("/predict")
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    counts = request.state.prediction_counts
    counts["input_count"] = len(payload.telemetry)
    try:
        model = request.app.state.model
        metrics = request.app.state.metrics
        frame = payload.to_dataframe()
        metrics.input_points.inc(len(frame))
        with metrics.inference_duration.time():
            predictions = model.predict(frame)
        records = predictions.to_dict(orient="records")
        counts["prediction_count"] = len(records)
        excluded_count = counts["excluded_count"] = counts["input_count"] - len(records)
        result = PredictResponse(
            request_id=request.state.request_id,
            model_version=request.app.state.model_info.model_version,
            processing_ms=elapsed_ms(request),
            excluded_count=excluded_count,
            predictions=records,
        )
    except Exception:
        raise HTTPException(status_code=500, detail="Inference failed") from None

    counts["anomaly_count"] = sum(prediction.prediction for prediction in result.predictions)
    metrics.predictions.labels("anomaly").inc(counts["anomaly_count"])
    metrics.predictions.labels("normal").inc(len(result.predictions) - counts["anomaly_count"])
    for prediction in result.predictions:
        metrics.scores.observe(prediction.score)
    return result
