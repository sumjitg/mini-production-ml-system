"""Single source of truth for the churn feature schema.

The raw CSV uses a mixture of PascalCase and camelCase column names.  The REST
API exposes clean snake_case names; the mapping below translates between the
two.  Training, batch scoring and serving all import these constants, so a
schema change is made in exactly one place.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# Raw dataset columns
# ---------------------------------------------------------------------------
TARGET_COL: Final = "Churn"
ID_COL: Final = "customerID"

CATEGORICAL_FEATURES: Final = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_FEATURES: Final = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

# Deterministic, row-local transforms.  They are implemented as a scikit-learn
# transformer so that they are fitted (no-op) and serialised with the model.
ENGINEERED_FEATURES: Final = [
    "AvgMonthlyCharges",
    "ChargeDelta",
    "TenureToCharge",
    "IsNewCustomer",
    "NumServices",
]

MODEL_NUMERIC_FEATURES: Final = NUMERIC_FEATURES + ENGINEERED_FEATURES
MODEL_FEATURES: Final = CATEGORICAL_FEATURES + MODEL_NUMERIC_FEATURES
RAW_FEATURES: Final = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# ---------------------------------------------------------------------------
# Allowed category levels (taken from the IBM Telco dataset)
# ---------------------------------------------------------------------------
CATEGORY_LEVELS: Final[dict[str, list[str]]] = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

# Plausible operational bounds.  They are deliberately wider than the training
# range so genuine future customers are not rejected, while absurd payloads
# (negative bills, 10^9 charges) are caught before they reach the model.
NUMERIC_BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "SeniorCitizen": (0, 1),
    "tenure": (0, 100),
    "MonthlyCharges": (0.0, 1000.0),
    "TotalCharges": (0.0, 100000.0),
}

# API field -> raw CSV/model column.
API_TO_COLUMN: Final[dict[str, str]] = {
    "gender": "gender",
    "senior_citizen": "SeniorCitizen",
    "partner": "Partner",
    "dependents": "Dependents",
    "tenure": "tenure",
    "phone_service": "PhoneService",
    "multiple_lines": "MultipleLines",
    "internet_service": "InternetService",
    "online_security": "OnlineSecurity",
    "online_backup": "OnlineBackup",
    "device_protection": "DeviceProtection",
    "tech_support": "TechSupport",
    "streaming_tv": "StreamingTV",
    "streaming_movies": "StreamingMovies",
    "contract": "Contract",
    "paperless_billing": "PaperlessBilling",
    "payment_method": "PaymentMethod",
    "monthly_charges": "MonthlyCharges",
    "total_charges": "TotalCharges",
}

# Service add-ons counted by the NumServices feature.
SERVICE_COLUMNS: Final = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def required_columns() -> list[str]:
    """Columns that an unseen batch must contain."""

    return list(RAW_FEATURES)


def allowed_values(column: str) -> list[str] | None:
    """Return allowed levels for a categorical column, else ``None``."""

    return CATEGORY_LEVELS.get(column)
