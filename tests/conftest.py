"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import METADATA_PATH, MODEL_PATH  # noqa: E402


@pytest.fixture(scope="session")
def service():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        pytest.skip("Run `python -m src.train` before the inference tests")
    from serving.model_service import ModelService

    instance = ModelService()
    if not instance.is_ready:
        pytest.skip(f"Model artifact is unavailable: {instance.load_error}")
    return instance


@pytest.fixture()
def sample_record():
    from serving.schemas import CustomerRecord

    return CustomerRecord(
        gender="Female",
        senior_citizen=0,
        partner="Yes",
        dependents="No",
        tenure=1,
        phone_service="No",
        multiple_lines="No phone service",
        internet_service="DSL",
        online_security="No",
        online_backup="No",
        device_protection="No",
        tech_support="No",
        streaming_tv="No",
        streaming_movies="No",
        contract="Month-to-month",
        paperless_billing="Yes",
        payment_method="Electronic check",
        monthly_charges=29.85,
        total_charges=29.85,
    )
