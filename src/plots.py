"""Consistent, publication-ready figures for the report and README."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

NAVY = "#1f3a5f"
TEAL = "#2a9d8f"
AMBER = "#e9c46a"
CORAL = "#e76f51"
GRAY = "#6c757d"
LIGHT = "#eef2f7"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 170,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#d9dee5",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "font.family": "DejaVu Sans",
    }
)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_pr_curves(
    curves: dict[str, tuple[Iterable[int], Iterable[float]]],
    prevalence: float,
    path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    colors = [GRAY, TEAL, AMBER, CORAL, NAVY]
    for (name, (y_true, y_prob)), color in zip(curves.items(), colors):
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})", color=color, lw=1.7)
    ax.axhline(
        prevalence,
        color=GRAY,
        ls="--",
        lw=1,
        label=f"Churn prevalence ({prevalence:.3f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall curves on the validation partition")
    ax.legend(loc="lower left", fontsize=7.5)
    return _save(fig, path)


def plot_model_comparison(rows: list[dict], path: Path) -> Path:
    names = [row["model"] for row in rows]
    ap = [row["pr_auc"] for row in rows]
    roc = [row["roc_auc"] for row in rows]
    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars1 = ax.bar(x - width / 2, ap, width, label="PR-AUC", color=TEAL)
    bars2 = ax.bar(x + width / 2, roc, width, label="ROC-AUC", color=NAVY)
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0.45, 0.95)
    ax.set_ylabel("Score")
    ax.set_title("Validation discrimination by candidate model")
    ax.legend(loc="lower right", ncols=2)
    return _save(fig, path)


def plot_thresholds(
    table: list[dict],
    deployed_threshold: float,
    f1_threshold: float,
    path: Path,
) -> Path:
    thresholds = [row["threshold"] for row in table]
    cost = [row["cost_per_1000"] for row in table]
    precision = [row["precision"] for row in table]
    recall = [row["recall"] for row in table]
    f1 = [row["f1"] for row in table]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    fig.subplots_adjust(wspace=0.32)

    ax1.plot(thresholds, cost, color=CORAL, lw=1.8)
    ax1.axvline(deployed_threshold, color=NAVY, ls="--", lw=1.2)
    ax1.set_xlabel("Decision threshold")
    ax1.set_ylabel("Expected cost per 1,000 customers (USD)")
    ax1.set_title("Expected cost per 1,000 customers")
    ax1.annotate(
        f"t={deployed_threshold:.3f}",
        xy=(deployed_threshold, max(cost) * 0.92),
        xytext=(6, 0),
        textcoords="offset points",
        color=NAVY,
        fontsize=8,
    )

    ax2.plot(thresholds, precision, label="Precision", color=TEAL, lw=1.6)
    ax2.plot(thresholds, recall, label="Recall", color=CORAL, lw=1.6)
    ax2.plot(thresholds, f1, label="F1", color=NAVY, lw=1.6)
    ax2.axvline(deployed_threshold, color=NAVY, ls="--", lw=1.1)
    ax2.axvline(f1_threshold, color=GRAY, ls=":", lw=1.1)
    ax2.set_xlabel("Decision threshold")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("Precision, recall and F1")
    ax2.legend(loc="lower left", ncols=3, fontsize=7.5)
    return _save(fig, path)


def plot_confusion(metrics: dict, path: Path) -> Path:
    matrix = np.array(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int
    )
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.imshow(matrix, cmap="Blues")
    labels = [["TN", "FP"], ["FN", "TP"]]
    for row in range(2):
        for col in range(2):
            value = matrix[row, col]
            ax.text(
                col,
                row,
                f"{labels[row][col]}\n{value}",
                ha="center",
                va="center",
                color="white" if value > matrix.max() * 0.55 else NAVY,
                fontsize=10,
            )
    ax.set_xticks([0, 1], ["Predicted 0", "Predicted 1"])
    ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
    ax.set_title("Test confusion matrix at the deployed threshold")
    ax.grid(False)
    return _save(fig, path)


def plot_calibration(
    y_true: Iterable[int], y_prob: Iterable[float], brier: float, path: Path
) -> Path:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fraction_positive, mean_predicted = calibration_curve(
        y_true, y_prob, n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(4.1, 3.3))
    ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=1, label="Perfect calibration")
    ax.plot(mean_predicted, fraction_positive, marker="o", color=TEAL, lw=1.6, label="Model")
    ax.fill_between(
        mean_predicted,
        fraction_positive,
        mean_predicted,
        color=TEAL,
        alpha=0.12,
    )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Calibration on test (Brier = {brier:.3f})")
    ax.legend(loc="upper left", fontsize=7.5)
    return _save(fig, path)


def plot_feature_importance(importance: list[dict], path: Path, top_n: int = 12) -> Path:
    rows = sorted(importance, key=lambda item: item["importance_mean"])[-top_n:]
    names = [row["feature"] for row in rows]
    means = [row["importance_mean"] for row in rows]
    stds = [row["importance_std"] for row in rows]

    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    ax.barh(names, means, xerr=stds, color=TEAL, alpha=0.9, error_kw={"lw": 0.8})
    ax.set_xlabel("Drop in average precision when permuted")
    ax.set_title("Permutation importance on the validation partition")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def plot_latency(
    percentiles: dict[str, float],
    latencies_ms: list[float],
    throughput_rps: float,
    path: Path,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    fig.subplots_adjust(wspace=0.32)

    labels = ["p50", "p95", "p99"]
    values = [percentiles["p50"], percentiles["p95"], percentiles["p99"]]
    bars = ax1.bar(labels, values, color=[TEAL, AMBER, CORAL])
    for bar, value in zip(bars, values):
        ax1.annotate(
            f"{value:.1f} ms",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title(f"Latency percentiles ({throughput_rps:.0f} req/s)")

    ax2.hist(latencies_ms, bins=40, color=NAVY, alpha=0.85)
    ax2.axvline(percentiles["p95"], color=CORAL, ls="--", lw=1.2)
    ax2.set_xlabel("Request latency (ms)")
    ax2.set_ylabel("Requests")
    ax2.set_title("Sequential latency distribution")
    return _save(fig, path)


def plot_drift(features: dict[str, dict], path: Path) -> Path:
    ordered = sorted(features.items(), key=lambda item: item[1]["psi"])
    names = [name for name, _ in ordered]
    values = [item["psi"] for _, item in ordered]
    colors = [
        CORAL if item["status"] == "significant" else AMBER if item["status"] == "moderate" else TEAL
        for _, item in ordered
    ]

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.barh(names, values, color=colors)
    ax.axvline(0.10, color=AMBER, ls="--", lw=1)
    ax.axvline(0.25, color=CORAL, ls="--", lw=1)
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title("Simulated drift: PSI per feature versus the training reference")
    legend = [
        Patch(color=TEAL, label="Stable (<0.10)"),
        Patch(color=AMBER, label="Moderate (0.10-0.25)"),
        Patch(color=CORAL, label="Significant (>=0.25)"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=7.5)
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def plot_batch_throughput(rows_per_second: float, n_rows: int, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.bar(["Batch CLI"], [rows_per_second], color=TEAL, width=0.45)
    ax.annotate(
        f"{rows_per_second:,.0f} rows/s\n({n_rows:,} rows)",
        xy=(0, rows_per_second),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    ax.set_ylabel("Rows per second")
    ax.set_title("Vectorised batch scoring throughput")
    ax.set_ylim(0, rows_per_second * 1.25)
    return _save(fig, path)
