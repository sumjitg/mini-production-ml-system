"""Central configuration for the churn mini production ML system.

Every path and modelling constant lives here so that the training job, the
REST service, the batch scorer and the drift monitor are guaranteed to agree.
Paths are resolved relative to the repository root, which makes the project
runnable from any working directory.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", str(PROJECT_ROOT / "artifacts")))
LOG_DIR = PROJECT_ROOT / "logs"

# Canonical artefact names.  Override the directory with ARTIFACT_DIR; keeping
# the file names fixed makes deployment manifests and tests simple.
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"
REFERENCE_PROFILE_PATH = ARTIFACT_DIR / "reference_profile.json"

RAW_DATA_FILE = RAW_DATA_DIR / "Telco-Customer-Churn.csv"
TRAIN_FILE = PROCESSED_DATA_DIR / "train.csv"
VALIDATION_FILE = PROCESSED_DATA_DIR / "validation.csv"
TEST_FILE = PROCESSED_DATA_DIR / "test.csv"
SPLIT_SUMMARY_FILE = PROCESSED_DATA_DIR / "split_summary.json"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# IBM's public Telco Customer Churn sample.  The file is committed for offline
# reproducibility; ``src.data_pipeline`` re-downloads it if it is deleted.
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATASET_SHA256 = (
    "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
)  # SHA-256 of the committed IBM Telco Customer Churn CSV.

# ---------------------------------------------------------------------------
# Splitting and modelling
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20
TEST_FRACTION = 0.20

TARGET_COL = "Churn"
ID_COL = "customerID"

# Business cost matrix used for threshold selection.  A missed churner (FN) is
# assumed to cost five hundred dollars of lost contribution margin; a wasted
# retention offer (FP) costs fifty dollars.  Both values are documented as
# configurable business assumptions, not ground truth.
COST_FALSE_NEGATIVE = 400.0
COST_FALSE_POSITIVE = 100.0

# Risk bands are expressed as multiples of the deployed decision threshold.
RISK_BAND_LOW_MULTIPLIER = 0.50

MODEL_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Service / operational defaults
# ---------------------------------------------------------------------------
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_BATCH_SIZE = 1000
PRIOR_FALLBACK_PROBABILITY = 0.265  # train prevalence; overwritten by metadata


def ensure_directories() -> None:
    """Create every directory the pipeline writes to (idempotent)."""

    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        REPORT_DIR,
        FIGURE_DIR,
        ARTIFACT_DIR,
        LOG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
