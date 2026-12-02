"""Metric and business-cost utilities shared by training and evaluation."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def expected_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> float:
    counts = confusion_counts(y_true, y_pred)
    return float(cost_fn * counts["fn"] + cost_fp * counts["fp"])


def binary_metrics(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> dict:
    """Return discrimination, calibration, confusion and business metrics."""

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same shape")

    y_pred = (y_prob >= threshold).astype(int)
    counts = confusion_counts(y_true, y_pred)
    cost = float(cost_fn * counts["fn"] + cost_fp * counts["fp"])
    clipped = np.clip(y_prob, 1e-9, 1 - 1e-9)

    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "alert_rate": float(y_pred.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(_safe_div(counts["tp"], counts["tp"] + counts["fp"])),
        "recall": float(_safe_div(counts["tp"], counts["tp"] + counts["fn"])),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
        "expected_cost": cost,
        "cost_per_1000": float(cost / len(y_true) * 1000.0),
        **counts,
    }


def recall_at_precision(
    y_true: Iterable[int], y_prob: Iterable[float], target_precision: float = 0.80
) -> dict:
    """Best recall achievable while precision is at least the target."""

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    mask = precision[:-1] >= target_precision
    if not mask.any():
        return {"target_precision": target_precision, "recall": None, "threshold": None}
    idx = int(np.argmax(recall[:-1][mask]))
    return {
        "target_precision": target_precision,
        "recall": float(recall[:-1][mask][idx]),
        "threshold": float(thresholds[mask][idx]),
    }


def top_fraction_lift(
    y_true: Iterable[int], y_prob: Iterable[float], fraction: float = 0.10
) -> dict:
    """Churn rate in the highest-scoring fraction versus the overall rate."""

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_top = max(1, int(round(len(y_prob) * fraction)))
    order = np.argsort(-y_prob)[:n_top]
    top_rate = float(y_true[order].mean())
    overall = float(y_true.mean())
    return {
        "fraction": fraction,
        "n_top": n_top,
        "top_rate": top_rate,
        "overall_rate": overall,
        "lift": float(_safe_div(top_rate, overall)),
    }


def threshold_table(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    thresholds: Iterable[float] | None = None,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> list[dict]:
    """Evaluate a grid of decision thresholds."""

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if thresholds is None:
        thresholds = np.round(np.linspace(0.01, 0.99, 197), 4)

    rows = []
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        counts = confusion_counts(y_true, y_pred)
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        cost = float(cost_fn * fn + cost_fp * fp)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(_safe_div(tp, tp + fp)),
                "recall": float(_safe_div(tp, tp + fn)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "alert_rate": float(y_pred.mean()),
                "expected_cost": cost,
                "cost_per_1000": float(cost / len(y_true) * 1000.0),
                **counts,
            }
        )
    return rows


def best_threshold_by_cost(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> dict:
    rows = threshold_table(y_true, y_prob, cost_fn=cost_fn, cost_fp=cost_fp)
    # On exact ties prefer the higher threshold: fewer unnecessary offers.
    return min(rows, key=lambda row: (row["expected_cost"], -row["threshold"]))


def best_threshold_by_f1(
    y_true: Iterable[int], y_prob: Iterable[float]
) -> dict:
    rows = threshold_table(y_true, y_prob)
    return max(rows, key=lambda row: (row["f1"], row["threshold"]))


def capacity_threshold(
    y_prob: Iterable[float], capacity_fraction: float = 0.20
) -> float:
    """Threshold that flags roughly ``capacity_fraction`` of the population."""

    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.quantile(y_prob, 1.0 - capacity_fraction))


def business_comparison(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    heuristic_pred: Iterable[int],
    threshold: float,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> list[dict]:
    """Compare deployed model with no-action, contact-all and heuristic policies."""

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    positives = int(y_true.sum())
    negatives = n - positives
    model_pred = (y_prob >= threshold).astype(int)
    heuristic_pred = np.asarray(heuristic_pred).astype(int)

    policies = {
        "No retention action": np.zeros(n, dtype=int),
        "Contact every customer": np.ones(n, dtype=int),
        "Heuristic rule (month-to-month, tenure<=12)": heuristic_pred,
        f"Deployed ensemble @ {threshold:.3f}": model_pred,
    }
    rows = []
    for name, pred in policies.items():
        counts = confusion_counts(y_true, pred)
        cost = float(cost_fn * counts["fn"] + cost_fp * counts["fp"])
        rows.append(
            {
                "policy": name,
                "tp": counts["tp"],
                "fp": counts["fp"],
                "fn": counts["fn"],
                "tn": counts["tn"],
                "precision": float(_safe_div(counts["tp"], counts["tp"] + counts["fp"])),
                "recall": float(_safe_div(counts["tp"], counts["tp"] + counts["fn"])),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "expected_cost": cost,
                "cost_per_1000": float(cost / n * 1000.0),
            }
        )
    return rows
