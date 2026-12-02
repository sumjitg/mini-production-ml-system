"""FastAPI service for online churn scoring."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from serving.model_service import ModelService, ModelUnavailableError
from serving.schemas import (
    BatchPredictRequest,
    BatchPredictionResponse,
    CustomerRecord,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)

LOGGER = logging.getLogger("serving.api")


def _configure_logging() -> None:
    if LOGGER.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    LOGGER.addHandler(handler)
    LOGGER.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    LOGGER.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    model_path = os.getenv("MODEL_ARTIFACT")
    metadata_path = os.getenv("MODEL_METADATA")
    kwargs = {}
    if model_path:
        kwargs["model_path"] = model_path
    if metadata_path:
        kwargs["metadata_path"] = metadata_path
    app.state.model_service = ModelService(**kwargs)
    LOGGER.info(
        "Service ready=%s version=%s",
        app.state.model_service.is_ready,
        app.state.model_service.model_version,
    )
    yield


app = FastAPI(
    title="Churn Risk Scoring API",
    description=(
        "Production-style inference service for customer churn. The model is a "
        "calibrated soft-voting ensemble exported by `python -m src.train`. "
        "Use `/predict` for one customer, `/predict/batch` for up to 1,000, and "
        "`/health` for readiness."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _service(request: Request) -> ModelService:
    return request.app.state.model_service


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = request_id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - started) * 1000
        LOGGER.exception(
            json.dumps(
                {
                    "event": "request_error",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "latency_ms": round(elapsed_ms, 3),
                }
            )
        )
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
    LOGGER.info(
        json.dumps(
            {
                "event": "request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round(elapsed_ms, 3),
            }
        )
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    details = [
        {
            "location": ".".join(str(part) for part in error.get("loc", [])),
            "message": error.get("msg", "invalid value"),
            "type": error.get("type", "value_error"),
        }
        for error in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Request payload failed schema validation.",
                "details": details,
            }
        },
    )


@app.exception_handler(ModelUnavailableError)
async def model_unavailable_handler(request: Request, exc: ModelUnavailableError):
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "code": "MODEL_UNAVAILABLE",
                "message": "The scoring model is not available.",
                "details": [{"reason": str(exc)}],
            }
        },
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": f"HTTP_{exc.status_code}",
                "message": str(exc.detail),
                "details": None,
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    LOGGER.exception("Unhandled server error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "An unexpected server error occurred.",
                "details": None,
            }
        },
    )


@app.get("/", tags=["meta"])
def root() -> dict[str, Any]:
    return {
        "service": "churn-risk-scoring",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "batch": "/predict/batch",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health(request: Request):
    service = _service(request)
    payload = service.health()
    if not service.is_ready:
        return JSONResponse(status_code=503, content=payload)
    return payload


@app.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
def model_info(request: Request):
    service = _service(request)
    if not service.is_ready:
        raise ModelUnavailableError(service.load_error or "model is not loaded")
    return service.model_info()


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(record: CustomerRecord, request: Request):
    service = _service(request)
    if not service.is_ready:
        raise ModelUnavailableError(service.load_error or "model is not loaded")
    return service.predict_record(record, request.state.request_id)


@app.post(
    "/predict/batch", response_model=BatchPredictionResponse, tags=["inference"]
)
def predict_batch(payload: BatchPredictRequest, request: Request):
    service = _service(request)
    if not service.is_ready:
        raise ModelUnavailableError(service.load_error or "model is not loaded")
    started = time.perf_counter()
    results, degraded = service.predict_records(
        payload.records, request.state.request_id
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    return BatchPredictionResponse(
        request_id=request.state.request_id,
        count=len(results),
        elapsed_ms=elapsed_ms,
        degraded=degraded,
        results=results,
    )
