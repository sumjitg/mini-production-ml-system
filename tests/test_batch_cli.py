"""Regression tests for batch-cell quarantine.

A single unknown category or extreme numeric value must not degrade an entire
chunk to the prior fallback.  This test reproduces the pandas 3.0 ``pd.NA`` /
``SimpleImputer`` interaction that originally triggered the fallback.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TEST_FILE
from src.schema import RAW_FEATURES
from serving.predict_batch import clean_chunk


def test_clean_chunk_scores_after_quarantine(service):
    frame = pd.read_csv(TEST_FILE).head(3)
    frame.loc[0, "InternetService"] = "Satellite"
    frame.loc[1, "MonthlyCharges"] = 99999.0

    cleaned, flags = clean_chunk(frame)
    assert flags["unknown_category"] == 1
    assert flags["out_of_range_numeric"] == 1
    assert cleaned.loc[0, "InternetService"] is np.nan or pd.isna(
        cleaned.loc[0, "InternetService"]
    )

    probabilities, degraded, reason = service.predict_frame(cleaned[RAW_FEATURES])
    assert degraded is False, reason
    assert np.isfinite(probabilities).all()
    assert len(probabilities) == 3
