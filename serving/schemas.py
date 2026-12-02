"""Pydantic contracts for the churn inference API.

The API intentionally exposes snake_case fields while the training CSV uses
the original IBM column names.  ``API_TO_COLUMN`` performs the translation, so
clients never need to know the dataset's historical naming.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

from src.config import MAX_BATCH_SIZE
from src.schema import API_TO_COLUMN

COLUMN_TO_API = {column: field for field, column in API_TO_COLUMN.items()}

YesNo = Literal["No", "Yes"]
ServiceLevel = Literal["No", "Yes", "No internet service"]
PhoneLevel = Literal["No", "Yes", "No phone service"]


class CustomerRecord(BaseModel):
    """One customer billing snapshot, validated before it reaches the model."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {
                    "gender": "Female",
                    "senior_citizen": 0,
                    "partner": "Yes",
                    "dependents": "No",
                    "tenure": 1,
                    "phone_service": "No",
                    "multiple_lines": "No phone service",
                    "internet_service": "DSL",
                    "online_security": "No",
                    "online_backup": "No",
                    "device_protection": "No",
                    "tech_support": "No",
                    "streaming_tv": "No",
                    "streaming_movies": "No",
                    "contract": "Month-to-month",
                    "paperless_billing": "Yes",
                    "payment_method": "Electronic check",
                    "monthly_charges": 29.85,
                    "total_charges": 29.85,
                }
            ]
        },
    )

    gender: Literal["Female", "Male"] = Field(description="Customer gender")
    senior_citizen: int = Field(
        ge=0, le=1, description="1 when the customer is a senior citizen, else 0"
    )
    partner: YesNo = Field(description="Whether the customer has a partner")
    dependents: YesNo = Field(description="Whether the customer has dependents")
    tenure: int = Field(
        ge=0, le=100, description="Months the customer has been with the company"
    )
    phone_service: YesNo = Field(description="Whether the customer has phone service")
    multiple_lines: PhoneLevel = Field(description="Multiple-line subscription")
    internet_service: Literal["DSL", "Fiber optic", "No"] = Field(
        description="Internet service type"
    )
    online_security: ServiceLevel = Field(description="Online security add-on")
    online_backup: ServiceLevel = Field(description="Online backup add-on")
    device_protection: ServiceLevel = Field(description="Device protection add-on")
    tech_support: ServiceLevel = Field(description="Tech support add-on")
    streaming_tv: ServiceLevel = Field(description="Streaming TV add-on")
    streaming_movies: ServiceLevel = Field(description="Streaming movies add-on")
    contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        description="Contract term"
    )
    paperless_billing: YesNo = Field(description="Paperless billing flag")
    payment_method: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ] = Field(description="Payment method")
    monthly_charges: float = Field(
        ge=0, le=1000, description="Current monthly charge in USD"
    )
    total_charges: float | None = Field(
        default=None,
        ge=0,
        le=100000,
        description="Lifetime charges; null is accepted and median-imputed",
    )

    def to_model_row(self) -> dict[str, Any]:
        """Convert validated API fields to the raw model column names."""

        values = self.model_dump()
        return {API_TO_COLUMN[field]: value for field, value in values.items()}


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[CustomerRecord] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"Between 1 and {MAX_BATCH_SIZE} customer records",
    )


class PredictionResponse(BaseModel):
    request_id: str
    churn_probability: float = Field(ge=0.0, le=1.0)
    churn_prediction: bool
    risk_band: Literal["low", "medium", "high"]
    decision_threshold: float
    model_version: str
    degraded: bool = Field(
        default=False,
        description="True when the prior-probability fallback was used",
    )
    fallback_reason: str | None = None


class BatchPredictionResponse(BaseModel):
    request_id: str
    count: int
    elapsed_ms: float
    degraded: bool
    results: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    decision_threshold: float | None = None
    trained_at_utc: str | None = None
    load_error: str | None = None


class ModelInfoResponse(BaseModel):
    model_name: str | None
    model_version: str | None
    trained_at_utc: str | None
    decision_threshold: float | None
    class_prior: float | None
    selected_candidate: str | None
    calibration_method: str | None
    test_metrics: dict[str, Any] | None
    features: dict[str, Any] | None


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


def raw_row_to_api_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    """Translate one raw CSV row into a JSON payload for /predict.

    Used by the benchmark and by the README examples.  ``NaN`` values become
    JSON null so that the request remains valid.
    """

    payload: dict[str, Any] = {}
    for raw_column, api_field in COLUMN_TO_API.items():
        value = row.get(raw_column)
        if isinstance(value, float) and math.isnan(value):
            value = None
        if api_field == "senior_citizen" and value is not None:
            value = int(value)
        elif api_field == "tenure" and value is not None:
            value = int(value)
        elif api_field in {"monthly_charges", "total_charges"} and value is not None:
            value = float(value)
        payload[api_field] = value
    return payload
