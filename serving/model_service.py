"""Model loading, scoring and fallback logic for the serving layer."""

from __future__ import annotations

import os

# Cap OpenMP/BLAS pools before NumPy and sklearn are imported.  Histogram
# gradient boosting otherwise pays a large thread-pool startup cost per call.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import METADATA_PATH, MODEL_PATH, PRIOR_FALLBACK_PROBABILITY
from src.runtime import force_single_thread_inference
from src.schema import RAW_FEATURES
from serving.schemas import CustomerRecord, PredictionResponse

LOGGER = logging.getLogger("serving.model")


class ModelUnavailableError(RuntimeError):
    """Raised when the artifact cannot be loaded at all."""


class ModelService:
    """Owns the immutable model artifact and exposes thread-safe scoring."""

    def __init__(
        self,
        model_path: Path | str = MODEL_PATH,
        metadata_path: Path | str = METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.model: Any | None = None
        self.metadata: dict[str, Any] = {}
        self.load_error: str | None = None
        self.loaded_at_utc: str | None = None
        self.load()

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> None:
        started = time.perf_counter()
        try:
            self.model = joblib.load(self.model_path)
            force_single_thread_inference(self.model)
            self.metadata = json.loads(
                self.metadata_path.read_text(encoding="utf-8")
            )
            self.load_error = None
            self.loaded_at_utc = self.metadata.get("trained_at_utc")
            LOGGER.info(
                "Loaded model %s version=%s in %.1f ms",
                self.model_path,
                self.model_version,
                (time.perf_counter() - started) * 1000,
            )
        except Exception as exc:  # pragma: no cover - exercised by failure tests
            self.model = None
            self.metadata = {}
            self.load_error = f"{type(exc).__name__}: {exc}"
            LOGGER.exception("Failed to load model artifact from %s", self.model_path)

    @property
    def is_ready(self) -> bool:
        return self.model is not None and bool(self.metadata)

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))

    @property
    def decision_threshold(self) -> float:
        return float(self.metadata.get("decision_threshold", 0.5))

    @property
    def class_prior(self) -> float:
        return float(
            self.metadata.get("class_prior", PRIOR_FALLBACK_PROBABILITY)
        )

    @property
    def low_band_multiplier(self) -> float:
        risk_bands = self.metadata.get("risk_bands", {})
        return float(risk_bands.get("low_multiplier", 0.5))

    # -- scoring -----------------------------------------------------------
    def risk_band(self, probability: float, threshold: float | None = None) -> str:
        threshold = self.decision_threshold if threshold is None else threshold
        if probability >= threshold:
            return "high"
        if probability >= threshold * self.low_band_multiplier:
            return "medium"
        return "low"

    def predict_frame(
        self, frame: pd.DataFrame, threshold: float | None = None
    ) -> tuple[np.ndarray, bool, str | None]:
        """Score a frame, degrading to the prior if inference fails.

        Returns ``(probabilities, degraded, reason)``.  The fallback keeps the
        service available during a model-specific incident while making the
        degradation explicit to the caller and to the logs.
        """

        if not self.is_ready:
            raise ModelUnavailableError(self.load_error or "model is not loaded")

        missing = [column for column in RAW_FEATURES if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        try:
            probabilities = np.asarray(
                self.model.predict_proba(frame[RAW_FEATURES])[:, 1], dtype=float
            )
            if probabilities.shape[0] != len(frame):
                raise ValueError("model returned an unexpected number of rows")
            if not np.isfinite(probabilities).all():
                raise ValueError("model returned non-finite probabilities")
            return np.clip(probabilities, 0.0, 1.0), False, None
        except Exception as exc:
            LOGGER.exception("Inference failed; returning prior fallback")
            fallback = np.full(len(frame), self.class_prior, dtype=float)
            return fallback, True, "model scoring failed; prior probability returned"

    def predict_record(
        self, record: CustomerRecord, request_id: str, threshold: float | None = None
    ) -> PredictionResponse:
        frame = pd.DataFrame([record.to_model_row()])
        probabilities, degraded, reason = self.predict_frame(frame, threshold)
        probability = float(probabilities[0])
        effective_threshold = self.decision_threshold if threshold is None else threshold
        return PredictionResponse(
            request_id=request_id,
            churn_probability=probability,
            churn_prediction=bool(probability >= effective_threshold),
            risk_band=self.risk_band(probability, effective_threshold),
            decision_threshold=effective_threshold,
            model_version=self.model_version,
            degraded=degraded,
            fallback_reason=reason,
        )

    def predict_records(
        self, records: list[CustomerRecord], request_id: str, threshold: float | None = None
    ) -> tuple[list[PredictionResponse], bool]:
        frame = pd.DataFrame([record.to_model_row() for record in records])
        probabilities, degraded, reason = self.predict_frame(frame, threshold)
        effective_threshold = self.decision_threshold if threshold is None else threshold
        results = [
            PredictionResponse(
                request_id=f"{request_id}:{index}",
                churn_probability=float(probability),
                churn_prediction=bool(probability >= effective_threshold),
                risk_band=self.risk_band(float(probability), effective_threshold),
                decision_threshold=effective_threshold,
                model_version=self.model_version,
                degraded=degraded,
                fallback_reason=reason,
            )
            for index, probability in enumerate(probabilities)
        ]
        return results, degraded

    # -- introspection -----------------------------------------------------
    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.is_ready else "degraded",
            "model_loaded": self.is_ready,
            "model_version": self.model_version if self.is_ready else None,
            "decision_threshold": self.decision_threshold if self.is_ready else None,
            "trained_at_utc": self.loaded_at_utc,
            "load_error": self.load_error,
        }

    def model_info(self) -> dict[str, Any]:
        return {
            "model_name": self.metadata.get("model_name"),
            "model_version": self.metadata.get("model_version"),
            "trained_at_utc": self.metadata.get("trained_at_utc"),
            "decision_threshold": self.metadata.get("decision_threshold"),
            "class_prior": self.metadata.get("class_prior"),
            "selected_candidate": self.metadata.get("selected_candidate"),
            "calibration_method": self.metadata.get("calibration", {}).get("method"),
            "test_metrics": self.metadata.get("test_metrics"),
            "features": self.metadata.get("features"),
        }
