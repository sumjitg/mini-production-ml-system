"""Drift metric tests (PSI, KS, status thresholds)."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_pipeline import load_splits
from src.monitoring import (
    _psi_from_proportions,
    build_reference_profile,
    compute_drift,
    psi_status,
    simulate_shifted_batch,
)
from src.schema import RAW_FEATURES


def test_psi_is_zero_for_identical_distributions():
    value = _psi_from_proportions(
        np.array([0.2, 0.3, 0.5]), np.array([0.2, 0.3, 0.5])
    )
    assert value == pytest.approx(0.0, abs=1e-12)


def test_psi_status_thresholds():
    assert psi_status(0.05) == "stable"
    assert psi_status(0.10) == "moderate"
    assert psi_status(0.25) == "significant"


def test_held_out_test_partition_looks_stable():
    train, _, test = load_splits()
    profile = build_reference_profile(train[RAW_FEATURES])
    result = compute_drift(profile, test[RAW_FEATURES])
    assert result["overall_status"] in {"stable", "watch"}
    assert result["max_psi"] < 0.15


def test_simulated_shift_triggers_alert_and_ks_detection():
    train, _, test = load_splits()
    profile = build_reference_profile(train[RAW_FEATURES])
    shifted = simulate_shifted_batch(test[RAW_FEATURES])
    result = compute_drift(profile, shifted)

    assert result["overall_status"] == "alert"
    assert len(result["significant_features"]) >= 2
    assert result["max_psi"] > 0.25
    assert result["recommended_action"]

    tenure = result["features"]["tenure"]
    assert tenure["ks_pvalue"] < 0.01
    assert tenure["ks_statistic"] > 0.20
