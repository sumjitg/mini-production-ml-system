"""Leakage-safe, serialisable feature engineering.

``FeatureEngineer`` is used by the training pipeline, the REST service and the
batch scorer.  Because it is part of the serialised scikit-learn pipeline,
there is no second implementation that could drift away from training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.schema import RAW_FEATURES, SERVICE_COLUMNS


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create five row-local churn features.

    All calculations use only fields available in the current billing snapshot.
    None of them aggregate over other customers or future observations, so
    fitting on the training partition introduces no leakage.

    Engineered features
    -------------------
    ``AvgMonthlyCharges``  Total charges divided by tenure (at least one month).
    ``ChargeDelta``        Current monthly charge minus the historical average.
    ``TenureToCharge``     Tenure per dollar of the current monthly charge.
    ``IsNewCustomer``      Indicator for tenure of six months or less.
    ``NumServices``        Count of add-on services subscribed to.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> "FeatureEngineer":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a pandas DataFrame")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self._validate_columns(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a pandas DataFrame")
        self._validate_columns(X)

        out = X.copy()

        tenure = pd.to_numeric(out["tenure"], errors="coerce")
        monthly = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
        total = pd.to_numeric(out["TotalCharges"], errors="coerce")

        out["tenure"] = tenure
        out["MonthlyCharges"] = monthly
        out["TotalCharges"] = total
        out["SeniorCitizen"] = pd.to_numeric(out["SeniorCitizen"], errors="coerce")

        safe_tenure = tenure.clip(lower=1)
        out["AvgMonthlyCharges"] = total / safe_tenure
        out["ChargeDelta"] = monthly - out["AvgMonthlyCharges"]
        out["TenureToCharge"] = tenure / monthly.clip(lower=1)
        out["IsNewCustomer"] = np.where(
            tenure.isna(), np.nan, (tenure <= 6).astype(float)
        )
        out["NumServices"] = (
            out[SERVICE_COLUMNS].eq("Yes").sum(axis=1).astype(float)
        )

        return out

    @staticmethod
    def _validate_columns(X: pd.DataFrame) -> None:
        missing = [column for column in RAW_FEATURES if column not in X.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
