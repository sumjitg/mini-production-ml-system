"""Artifact and metadata integrity checks."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATASET_SHA256,
    METADATA_PATH,
    MODEL_PATH,
    REFERENCE_PROFILE_PATH,
)
from src.schema import RAW_FEATURES


def test_artifacts_exist_and_are_nonempty():
    for path in (MODEL_PATH, METADATA_PATH, REFERENCE_PROFILE_PATH):
        assert path.exists(), f"Missing artifact: {path}"
        assert path.stat().st_size > 0


def test_metadata_contract():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    for key in (
        "model_version",
        "decision_threshold",
        "class_prior",
        "split",
        "test_metrics",
        "calibration",
        "library_versions",
    ):
        assert key in metadata

    assert 0.0 < metadata["decision_threshold"] < 1.0
    assert 0.0 < metadata["class_prior"] < 1.0
    assert metadata["dataset"]["sha256"] == DATASET_SHA256
    assert metadata["features"]["raw"] == RAW_FEATURES
    assert metadata["test_metrics"]["pr_auc"] > 0.50
    assert metadata["test_metrics"]["roc_auc"] > 0.70


def test_model_loads_and_scores(sample_record):
    model = joblib.load(MODEL_PATH)
    frame = pd.DataFrame([sample_record.to_model_row() for _ in range(3)])
    probabilities = model.predict_proba(frame[RAW_FEATURES])[:, 1]
    assert probabilities.shape == (3,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_reference_profile_contains_every_feature():
    profile = json.loads(REFERENCE_PROFILE_PATH.read_text(encoding="utf-8"))
    for column in RAW_FEATURES:
        assert column in profile["numeric"] or column in profile["categorical"]
