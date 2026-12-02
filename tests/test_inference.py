"""Inference integrity and graceful-degradation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.schema import RAW_FEATURES


def test_probability_and_band_are_valid(service, sample_record):
    result = service.predict_record(sample_record, request_id="test-1")
    assert 0.0 <= result.churn_probability <= 1.0
    assert result.risk_band in {"low", "medium", "high"}
    assert result.churn_prediction == (
        result.churn_probability >= result.decision_threshold
    )
    assert result.model_version
    assert result.degraded is False


def test_batch_scoring_is_consistent(service, sample_record):
    results, degraded = service.predict_records([sample_record] * 4, "test-batch")
    probabilities = [row.churn_probability for row in results]
    assert degraded is False
    assert len(results) == 4
    assert max(probabilities) - min(probabilities) <= 1e-9


def test_missing_total_charges_is_imputed(service, sample_record):
    payload = sample_record.model_dump()
    payload["total_charges"] = None
    from serving.schemas import CustomerRecord

    result = service.predict_record(CustomerRecord(**payload), "test-null")
    assert 0.0 <= result.churn_probability <= 1.0


def test_missing_required_columns_raise(service):
    frame = pd.DataFrame([{column: "x" for column in RAW_FEATURES[:-1]}])
    with pytest.raises(ValueError, match="Missing required columns"):
        service.predict_frame(frame)


def test_fallback_uses_prior_when_model_raises(service, sample_record, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("simulated scoring failure")

    monkeypatch.setattr(service.model, "predict_proba", boom)
    frame = pd.DataFrame([sample_record.to_model_row()])
    probabilities, degraded, reason = service.predict_frame(frame)
    assert degraded is True
    assert "prior" in reason
    assert np.allclose(probabilities, service.class_prior)

    result = service.predict_record(sample_record, "test-fallback")
    assert result.degraded is True
    assert result.churn_probability == pytest.approx(service.class_prior)
