"""Independent audit of the serialised artifact on the held-out test split.

Run this after training (or after pulling the repo) to confirm that the
committed model, threshold and metadata reproduce the reported test metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ID_COL,
    METADATA_PATH,
    MODEL_PATH,
    REPORT_DIR,
    TARGET_COL,
    TEST_FILE,
)
from src.metrics import binary_metrics, business_comparison, top_fraction_lift

LOGGER = logging.getLogger("evaluate")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the exported churn model")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--test", type=Path, default=TEST_FILE)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--output", type=Path, default=REPORT_DIR / "evaluation_audit.json"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    model = joblib.load(args.model)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    frame = pd.read_csv(args.test)

    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(metadata["decision_threshold"])
    )
    X = frame.drop(columns=[ID_COL, TARGET_COL])
    y = frame[TARGET_COL].astype(int).to_numpy()
    probabilities = model.predict_proba(X)[:, 1]

    metrics = binary_metrics(y, probabilities, threshold)
    lift = top_fraction_lift(y, probabilities, 0.10)
    reported = metadata.get("test_metrics", {})

    deltas = {
        key: float(metrics[key] - reported[key])
        for key in ("pr_auc", "roc_auc", "f1", "precision", "recall", "brier")
        if key in reported
    }
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    audit = {
        "model": str(args.model),
        "model_sha256": digest,
        "threshold": threshold,
        "rows": int(len(frame)),
        "metrics": metrics,
        "top_decile_lift": lift,
        "reported_test_metrics": reported,
        "deltas_vs_reported": deltas,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    LOGGER.info("Artifact SHA-256: %s", digest)
    LOGGER.info(
        "Test @ %.3f | PR-AUC %.4f | ROC-AUC %.4f | F1 %.4f | recall %.4f | precision %.4f | Brier %.4f",
        threshold,
        metrics["pr_auc"],
        metrics["roc_auc"],
        metrics["f1"],
        metrics["recall"],
        metrics["precision"],
        metrics["brier"],
    )
    if any(abs(value) > 5e-4 for value in deltas.values()):
        LOGGER.warning("Audit metrics differ from metadata: %s", deltas)
    else:
        LOGGER.info("Audit matches metadata within 5e-4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
