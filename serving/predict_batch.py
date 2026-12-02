"""Batch scoring CLI for unseen CSV files.

The CLI is intentionally independent of the REST service: it loads the same
serialised artifact, validates and cleans each chunk, scores vectorised, and
writes one row per input record with a stable record identifier.

Exit codes
----------
0  success
1  runtime / model-loading failure
2  input-schema failure (missing required columns or no rows)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from src.config import (
    ID_COL,
    LOG_DIR,
    METADATA_PATH,
    MODEL_PATH,
    REPORT_DIR,
    ensure_directories,
)
from src.schema import (
    CATEGORY_LEVELS,
    NUMERIC_BOUNDS,
    NUMERIC_FEATURES,
    RAW_FEATURES,
)
from serving.model_service import ModelService

LOGGER = logging.getLogger("serving.batch")


class SchemaError(ValueError):
    """The input file cannot be scored without guessing at missing columns."""


def clean_chunk(chunk: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Coerce numeric fields and quarantine unusable category values.

    Invalid values become missing rather than crashing the batch; the model's
    fitted imputers then handle them.  Counts are returned for the run log.
    """

    flags = {
        "invalid_numeric": 0,
        "out_of_range_numeric": 0,
        "unknown_category": 0,
        "missing_total_charges": 0,
    }
    cleaned = chunk.copy()

    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(cleaned[column], errors="coerce")
        flags["invalid_numeric"] += int(
            (values.isna() & cleaned[column].notna()).sum()
        )
        lower, upper = NUMERIC_BOUNDS[column]
        out_of_range = values.notna() & ((values < lower) | (values > upper))
        flags["out_of_range_numeric"] += int(out_of_range.sum())
        cleaned[column] = values.mask(out_of_range, np.nan)

    flags["missing_total_charges"] = int(cleaned["TotalCharges"].isna().sum())

    for column, levels in CATEGORY_LEVELS.items():
        values = cleaned[column].astype("string").str.strip()
        unknown = values.notna() & ~values.isin(levels)
        flags["unknown_category"] += int(unknown.sum())
        # Use np.nan rather than pd.NA: sklearn's SimpleImputer on pandas 3.0
        # string columns raises "boolean value of NA is ambiguous" for pd.NA.
        object_values = values.astype(object).where(values.notna(), np.nan)
        cleaned[column] = object_values.where(~unknown, np.nan)

    return cleaned, flags


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-score a churn CSV")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPORT_DIR / "batch_predictions.csv")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--id-column",
        type=str,
        default=None,
        help="Column to use as record_id when customerID is absent",
    )
    parser.add_argument(
        "--summary", type=Path, default=REPORT_DIR / "batch_summary.json"
    )
    parser.add_argument(
        "--log-file", type=Path, default=LOG_DIR / "batch_score.log"
    )
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    args = parser.parse_args()

    ensure_directories()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(args.log_file, mode="w", encoding="utf-8"),
        ],
    )

    service = ModelService(model_path=args.model, metadata_path=args.metadata)
    if not service.is_ready:
        LOGGER.error("Model artifact is unavailable: %s", service.load_error)
        return 1

    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else service.decision_threshold
    )
    if not 0.0 < threshold < 1.0:
        LOGGER.error("Threshold must be strictly between 0 and 1, got %s", threshold)
        return 2

    started = time.perf_counter()
    totals = {
        "rows": 0,
        "degraded_rows": 0,
        "invalid_numeric": 0,
        "out_of_range_numeric": 0,
        "unknown_category": 0,
        "missing_total_charges": 0,
    }
    class_counts = {"0": 0, "1": 0}
    risk_counts = {"low": 0, "medium": 0, "high": 0}
    first_chunk = True

    try:
        reader = pd.read_csv(args.input, chunksize=args.batch_size)
    except FileNotFoundError:
        LOGGER.error("Input file not found: %s", args.input)
        return 1
    except pd.errors.EmptyDataError:
        LOGGER.error("Input file is empty: %s", args.input)
        return 2

    for chunk_number, chunk in enumerate(reader, start=1):
        if chunk.empty:
            continue
        missing = [column for column in RAW_FEATURES if column not in chunk.columns]
        if missing:
            LOGGER.error("Input is missing required columns: %s", missing)
            return 2

        cleaned, flags = clean_chunk(chunk)
        for key, value in flags.items():
            totals[key] += int(value)

        probabilities, degraded, reason = service.predict_frame(
            cleaned[RAW_FEATURES], threshold=threshold
        )
        predictions = (probabilities >= threshold).astype(int)
        bands = [service.risk_band(float(p), threshold) for p in probabilities]

        if args.id_column and args.id_column in chunk.columns:
            record_ids = chunk[args.id_column].astype("string")
        elif ID_COL in chunk.columns:
            record_ids = chunk[ID_COL].astype("string")
        else:
            record_ids = pd.Series(chunk.index.astype(str), index=chunk.index)

        output = pd.DataFrame(
            {
                "record_id": record_ids.to_numpy(),
                "churn_probability": np.round(probabilities, 6),
                "churn_prediction": predictions,
                "risk_band": bands,
                "decision_threshold": threshold,
                "model_version": service.model_version,
                "degraded": degraded,
            }
        )
        output.to_csv(
            args.output,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
        )
        first_chunk = False

        totals["rows"] += len(chunk)
        totals["degraded_rows"] += int(degraded) * len(chunk)
        for value, count in zip(*np.unique(predictions, return_counts=True)):
            class_counts[str(int(value))] += int(count)
        for band, count in pd.Series(bands).value_counts().items():
            risk_counts[str(band)] += int(count)

        LOGGER.info(
            "chunk=%d rows=%d degraded=%s reason=%s",
            chunk_number,
            len(chunk),
            degraded,
            reason,
        )

    if totals["rows"] == 0:
        LOGGER.error("Input contained no scorable rows")
        return 2

    elapsed = time.perf_counter() - started
    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "model_version": service.model_version,
        "threshold": threshold,
        "rows": totals["rows"],
        "elapsed_seconds": round(elapsed, 4),
        "rows_per_second": round(totals["rows"] / elapsed, 2),
        "degraded_rows": totals["degraded_rows"],
        "class_counts": class_counts,
        "risk_counts": risk_counts,
        "warnings": {
            "invalid_numeric": totals["invalid_numeric"],
            "out_of_range_numeric": totals["out_of_range_numeric"],
            "unknown_category": totals["unknown_category"],
            "missing_total_charges": totals["missing_total_charges"],
        },
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "Scored %d rows in %.3fs (%.1f rows/s); flagged=%d; degraded=%d",
        summary["rows"],
        elapsed,
        summary["rows_per_second"],
        class_counts["1"],
        summary["degraded_rows"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
