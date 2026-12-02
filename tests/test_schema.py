"""Schema-level contract tests."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from serving.schemas import (
    BatchPredictRequest,
    CustomerRecord,
    raw_row_to_api_payload,
)


def test_valid_record_maps_to_expected_columns(sample_record):
    row = sample_record.to_model_row()
    assert row["SeniorCitizen"] == 0
    assert row["MonthlyCharges"] == 29.85
    assert row["TotalCharges"] == 29.85
    assert row["Contract"] == "Month-to-month"
    assert "senior_citizen" not in row


def test_unknown_category_is_rejected(sample_record):
    payload = sample_record.model_dump()
    payload["internet_service"] = "Satellite"
    with pytest.raises(ValidationError):
        CustomerRecord(**payload)


def test_extra_field_is_rejected(sample_record):
    payload = sample_record.model_dump()
    payload["churn_score"] = 0.9
    with pytest.raises(ValidationError):
        CustomerRecord(**payload)


def test_out_of_range_numeric_is_rejected(sample_record):
    payload = sample_record.model_dump()
    payload["tenure"] = -1
    with pytest.raises(ValidationError):
        CustomerRecord(**payload)


def test_null_total_charges_is_accepted(sample_record):
    payload = sample_record.model_dump()
    payload["total_charges"] = None
    record = CustomerRecord(**payload)
    assert record.total_charges is None


def test_empty_batch_is_rejected():
    with pytest.raises(ValidationError):
        BatchPredictRequest(records=[])


def test_raw_row_payload_converts_nan_to_null():
    payload = raw_row_to_api_payload(
        {
            "customerID": "x",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 29.85,
            "TotalCharges": math.nan,
        }
    )
    assert payload["total_charges"] is None
    assert payload["senior_citizen"] == 0
    assert "SeniorCitizen" not in payload
