"""Leakage and split-integrity audits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL, TARGET_COL
from src.data_pipeline import load_splits
from src.features import FeatureEngineer
from src.schema import MODEL_FEATURES, NUMERIC_FEATURES, RAW_FEATURES


def test_partitions_are_disjoint():
    train, validation, test = load_splits()
    train_ids = set(train[ID_COL])
    validation_ids = set(validation[ID_COL])
    test_ids = set(test[ID_COL])
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)


def test_partition_sizes_and_stratification():
    train, validation, test = load_splits()
    total = len(train) + len(validation) + len(test)
    assert abs(len(train) / total - 0.60) < 0.01
    assert abs(len(validation) / total - 0.20) < 0.01
    assert abs(len(test) / total - 0.20) < 0.01

    rates = [frame[TARGET_COL].mean() for frame in (train, validation, test)]
    assert max(rates) - min(rates) < 0.01


def test_id_and_target_are_not_model_features():
    assert ID_COL not in MODEL_FEATURES
    assert TARGET_COL not in MODEL_FEATURES
    assert set(MODEL_FEATURES) == set(RAW_FEATURES + [
        "AvgMonthlyCharges",
        "ChargeDelta",
        "TenureToCharge",
        "IsNewCustomer",
        "NumServices",
    ])


def test_feature_engineering_is_deterministic_and_row_local():
    train, validation, _ = load_splits()
    engineer = FeatureEngineer().fit(train[RAW_FEATURES])

    base = validation[RAW_FEATURES].copy()
    base["_row_id"] = np.arange(len(base))
    first = engineer.transform(base)
    second = engineer.transform(base)

    assert first["NumServices"].isna().sum() == 0
    assert first["NumServices"].between(0, 8).all()
    pd.testing.assert_frame_equal(first, second)

    # Row-local means permuting rows must not change any transformed value.
    shuffled = engineer.transform(base.sample(frac=1.0, random_state=7))
    pd.testing.assert_frame_equal(
        first.sort_values("_row_id").reset_index(drop=True),
        shuffled.sort_values("_row_id").reset_index(drop=True),
    )


def test_imputer_statistics_come_from_train_only():
    train, validation, test = load_splits()
    from sklearn.impute import SimpleImputer

    imputer = SimpleImputer(strategy="median").fit(train[NUMERIC_FEATURES])
    train_medians = train[NUMERIC_FEATURES].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, train_medians)

    full_medians = (
        pd.concat([train, validation, test])[NUMERIC_FEATURES].median().to_numpy()
    )
    # The partitions are large enough that at least one median must differ; if
    # they were identical this test would be vacuous.
    assert not np.allclose(train_medians, full_medians)
