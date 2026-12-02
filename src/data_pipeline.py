"""Feature engineering and dataset ingestion.

The transformer below is a first-class scikit-learn component: it is fitted on
the training partition, serialised inside the model pipeline, and re-used
verbatim at inference time.  That removes the classic train/serve skew caused
by recomputing features in a separate serving code path.
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATASET_URL,
    ID_COL,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RAW_DATA_FILE,
    SPLIT_SUMMARY_FILE,
    TARGET_COL,
    TRAIN_FILE,
    VALIDATION_FILE,
    TEST_FILE,
    ensure_directories,
)
from src.schema import CATEGORICAL_FEATURES

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(destination: Path = RAW_DATA_FILE) -> Path:
    """Download the public IBM Telco churn CSV if it is not present."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    LOGGER.info("Downloading dataset from %s", DATASET_URL)
    with urllib.request.urlopen(DATASET_URL, timeout=60) as response:
        payload = response.read()
    destination.write_bytes(payload)
    if destination.stat().st_size == 0:
        raise RuntimeError("Downloaded dataset is empty")
    return destination


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and dtypes without dropping informative rows."""

    out = df.copy()
    out.columns = [str(column).strip() for column in out.columns]

    for column in ("tenure", "MonthlyCharges", "SeniorCitizen"):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")

    if "TotalCharges" in out.columns:
        # The IBM CSV stores eleven blank TotalCharges values as " ".
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        if column in out.columns:
            out[column] = out[column].astype("string").str.strip()

    if TARGET_COL in out.columns:
        if not pd.api.types.is_numeric_dtype(out[TARGET_COL]):
            out[TARGET_COL] = out[TARGET_COL].map(
                {"Yes": 1, "No": 0, "yes": 1, "no": 0}
            )
        out[TARGET_COL] = pd.to_numeric(out[TARGET_COL], errors="coerce")

    return out


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load, download-if-needed, and clean the raw churn dataset."""

    source = Path(path) if path is not None else RAW_DATA_FILE
    download_dataset(source)
    df = pd.read_csv(source)
    return clean_raw_dataframe(df)


# ---------------------------------------------------------------------------
# Leak-free split
# ---------------------------------------------------------------------------
def _assert_disjoint(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame) -> None:
    train_ids = set(train[ID_COL])
    validation_ids = set(validation[ID_COL])
    test_ids = set(test[ID_COL])
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise AssertionError("Customer leakage detected between partitions")


def split_data(
    df: pd.DataFrame, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return stratified 60/20/20 train/validation/test partitions.

    Stratification is the scientifically appropriate choice for this
    cross-sectional, class-imbalanced dataset: the churn prevalence is held
    constant in every partition and there is no timestamp to order by.  The
    split is performed *before* any preprocessing is fitted.
    """

    from sklearn.model_selection import train_test_split

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column {TARGET_COL!r} is missing")

    frame = df.dropna(subset=[TARGET_COL]).copy()
    frame[TARGET_COL] = frame[TARGET_COL].astype(int)
    if ID_COL in frame.columns and frame[ID_COL].duplicated().any():
        raise ValueError("customerID must be unique before splitting")

    indices = np.arange(len(frame))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.40,
        stratify=frame[TARGET_COL],
        random_state=seed,
    )
    validation_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=frame.iloc[temp_idx][TARGET_COL],
        random_state=seed,
    )

    train = frame.iloc[np.sort(train_idx)].reset_index(drop=True)
    validation = frame.iloc[np.sort(validation_idx)].reset_index(drop=True)
    test = frame.iloc[np.sort(test_idx)].reset_index(drop=True)

    _assert_disjoint(train, validation, test)
    return train, validation, test


def _split_summary(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    dataset_hash: str,
    seed: int,
) -> dict:
    def describe(frame: pd.DataFrame) -> dict:
        positives = int(frame[TARGET_COL].sum())
        return {
            "rows": int(len(frame)),
            "positive": positives,
            "negative": int(len(frame) - positives),
            "churn_rate": round(float(frame[TARGET_COL].mean()), 6),
        }

    return {
        "dataset_sha256": dataset_hash,
        "seed": seed,
        "strategy": "stratified 60/20/20 holdout on the churn label",
        "target": TARGET_COL,
        "split": {
            "train": describe(train),
            "validation": describe(validation),
            "test": describe(test),
        },
    }


def prepare_data(
    force: bool = False, seed: int = RANDOM_SEED, path: str | Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create and persist the three partitions, or load existing ones."""

    ensure_directories()
    if not force and TRAIN_FILE.exists() and VALIDATION_FILE.exists() and TEST_FILE.exists():
        LOGGER.info("Reusing existing splits in %s", PROCESSED_DATA_DIR)
        train = pd.read_csv(TRAIN_FILE)
        validation = pd.read_csv(VALIDATION_FILE)
        test = pd.read_csv(TEST_FILE)
        if not SPLIT_SUMMARY_FILE.exists():
            summary = _split_summary(
                train,
                validation,
                test,
                dataset_hash=dataset_digest(),
                seed=seed,
            )
            SPLIT_SUMMARY_FILE.write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
        return train, validation, test

    df = load_raw_data(path)
    train, validation, test = split_data(df, seed=seed)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_FILE, index=False)
    validation.to_csv(VALIDATION_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)

    summary = _split_summary(
        train,
        validation,
        test,
        dataset_hash=_sha256(RAW_DATA_FILE),
        seed=seed,
    )
    SPLIT_SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "Prepared splits: train=%d validation=%d test=%d",
        len(train),
        len(validation),
        len(test),
    )
    return train, validation, test


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load persisted splits, preparing them first if necessary."""

    return prepare_data(force=False)


def dataset_digest() -> str:
    """SHA-256 of the raw dataset (downloads it if missing)."""

    download_dataset()
    return _sha256(RAW_DATA_FILE)


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Prepare leak-free churn splits")
    parser.add_argument("--force", action="store_true", help="rebuild existing splits")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--input", type=str, default=None, help="optional raw CSV path")
    args = parser.parse_args()
    prepare_data(force=args.force, seed=args.seed, path=args.input)
