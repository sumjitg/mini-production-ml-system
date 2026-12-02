"""Data-drift monitoring: PSI, Kolmogorov-Smirnov and chi-square tests.

The reference profile is built from the *training* partition only.  At
monitoring time a new batch is compared against those frozen statistics, which
keeps the drift calculation independent of any model retraining.

PSI thresholds follow the widely used convention:

* ``< 0.10``  stable
* ``0.10 - 0.25`` moderate shift, investigate
* ``>= 0.25`` significant shift, alert / retrain
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from src.config import REFERENCE_PROFILE_PATH, REPORT_DIR, ensure_directories
from src.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES

LOGGER = logging.getLogger(__name__)
EPSILON = 1e-6
PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25
REFERENCE_SAMPLE_SIZE = 2000


def _clean_json(value: object) -> object:
    """Make NumPy scalars JSON serialisable."""

    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    return value


def _psi_from_proportions(
    reference: np.ndarray, current: np.ndarray
) -> float:
    reference = np.clip(np.asarray(reference, dtype=float), EPSILON, None)
    current = np.clip(np.asarray(current, dtype=float), EPSILON, None)
    reference = reference / reference.sum()
    current = current / current.sum()
    return float(np.sum((current - reference) * np.log(current / reference)))


def psi_status(value: float) -> str:
    if value >= PSI_SIGNIFICANT:
        return "significant"
    if value >= PSI_MODERATE:
        return "moderate"
    return "stable"


def _numeric_bin_edges(values: pd.Series, bins: int = 10) -> list[float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy()
    if clean.size == 0:
        return [0.0, 1.0]
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(clean, quantiles))
    if edges.size < 2:
        edges = np.array([clean.min() - 1e-9, clean.max() + 1e-9])
    edges[0] = -np.inf
    edges[-1] = np.inf
    return [float(edge) for edge in edges]


def build_reference_profile(
    df: pd.DataFrame,
    numeric_features: Iterable[str] = NUMERIC_FEATURES,
    categorical_features: Iterable[str] = CATEGORICAL_FEATURES,
    sample_size: int = REFERENCE_SAMPLE_SIZE,
    seed: int = 42,
) -> dict:
    """Freeze reference distributions from the training partition."""

    profile: dict[str, dict] = {"numeric": {}, "categorical": {}}

    for column in numeric_features:
        values = pd.to_numeric(df[column], errors="coerce")
        clean = values.dropna()
        edges = _numeric_bin_edges(clean)
        counts, _ = np.histogram(clean.to_numpy(), bins=edges)
        proportions = counts / max(counts.sum(), 1)
        sample = clean.sample(
            n=min(sample_size, len(clean)), random_state=seed
        ).to_numpy()
        profile["numeric"][column] = {
            "count": int(clean.size),
            "missing_rate": float(values.isna().mean()),
            "mean": float(clean.mean()) if clean.size else None,
            "std": float(clean.std(ddof=0)) if clean.size else None,
            "min": float(clean.min()) if clean.size else None,
            "max": float(clean.max()) if clean.size else None,
            "quantiles": {
                str(q): float(clean.quantile(q))
                for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
            }
            if clean.size
            else {},
            "bin_edges": edges,
            "bin_proportions": [float(p) for p in proportions],
            "sample": [float(v) for v in sample],
        }

    for column in categorical_features:
        values = df[column].astype("string")
        counts = values.value_counts(dropna=True)
        total = int(counts.sum())
        profile["categorical"][column] = {
            "count": total,
            "missing_rate": float(values.isna().mean()),
            "levels": {str(level): int(count) for level, count in counts.items()},
            "proportions": {
                str(level): float(count / total) if total else 0.0
                for level, count in counts.items()
            },
        }

    return {
        "created_from": "training partition",
        "n_rows": int(len(df)),
        "psi_thresholds": {
            "moderate": PSI_MODERATE,
            "significant": PSI_SIGNIFICANT,
        },
        **profile,
    }


def _numeric_drift(reference: dict, current: pd.Series) -> dict:
    values = pd.to_numeric(current, errors="coerce")
    clean = values.dropna()
    edges = np.asarray(reference["bin_edges"], dtype=float)
    counts, _ = np.histogram(clean.to_numpy(), bins=edges)
    proportions = counts / max(counts.sum(), 1)
    psi = _psi_from_proportions(reference["bin_proportions"], proportions)

    ref_sample = np.asarray(reference.get("sample", []), dtype=float)
    if ref_sample.size and clean.size:
        ks_stat, ks_pvalue = stats.ks_2samp(ref_sample, clean.to_numpy())
    else:
        ks_stat, ks_pvalue = float("nan"), float("nan")

    return {
        "psi": psi,
        "status": psi_status(psi),
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_pvalue),
        "current_mean": float(clean.mean()) if clean.size else None,
        "reference_mean": reference.get("mean"),
        "current_missing_rate": float(values.isna().mean()),
        "reference_missing_rate": reference.get("missing_rate"),
    }


def _categorical_drift(reference: dict, current: pd.Series) -> dict:
    values = current.astype("string")
    current_counts = values.value_counts(dropna=True)
    reference_levels = reference["levels"]
    all_levels = sorted(set(reference_levels) | {str(v) for v in current_counts.index})

    ref = np.array([reference_levels.get(level, 0) for level in all_levels], dtype=float)
    cur = np.array([current_counts.get(level, 0) for level in all_levels], dtype=float)
    psi = _psi_from_proportions(ref, cur)

    # Chi-square goodness of fit against reference proportions, with unseen
    # categories retained as their own bucket.
    total_ref = ref.sum()
    total_cur = cur.sum()
    chi2 = float("nan")
    pvalue = float("nan")
    if total_ref > 0 and total_cur > 0:
        expected = ref / total_ref * total_cur
        mask = expected > 0
        if mask.sum() > 1:
            observed = cur[mask]
            expected_masked = expected[mask]
            # Unseen categories have zero reference mass; renormalise the
            # expected counts after excluding them so chi-square's totals match.
            expected_masked = expected_masked / expected_masked.sum() * observed.sum()
            chi2, pvalue = stats.chisquare(observed, f_exp=expected_masked)
            chi2, pvalue = float(chi2), float(pvalue)

    return {
        "psi": psi,
        "status": psi_status(psi),
        "chi2": chi2,
        "chi2_pvalue": pvalue,
        "current_missing_rate": float(values.isna().mean()),
        "reference_missing_rate": reference.get("missing_rate"),
        "top_current_levels": {
            str(level): int(count)
            for level, count in current_counts.head(5).items()
        },
    }


def compute_drift(reference_profile: dict, current: pd.DataFrame) -> dict:
    """Compare a new batch against the frozen training profile."""

    numeric_results = {}
    categorical_results = {}

    for column, reference in reference_profile.get("numeric", {}).items():
        if column in current.columns:
            numeric_results[column] = _numeric_drift(reference, current[column])

    for column, reference in reference_profile.get("categorical", {}).items():
        if column in current.columns:
            categorical_results[column] = _categorical_drift(reference, current[column])

    all_features = {**numeric_results, **categorical_results}
    psi_values = [item["psi"] for item in all_features.values()]
    significant = [
        name for name, item in all_features.items() if item["status"] == "significant"
    ]
    moderate = [
        name for name, item in all_features.items() if item["status"] == "moderate"
    ]

    if significant:
        overall = "alert"
        action = (
            "Retrain after confirming labels; at least one feature has PSI >= 0.25."
        )
    elif moderate:
        overall = "watch"
        action = "Investigate shifted features and increase monitoring frequency."
    else:
        overall = "stable"
        action = "No action; continue scheduled monitoring."

    return {
        "n_rows": int(len(current)),
        "overall_status": overall,
        "recommended_action": action,
        "max_psi": float(max(psi_values)) if psi_values else 0.0,
        "mean_psi": float(np.mean(psi_values)) if psi_values else 0.0,
        "significant_features": significant,
        "moderate_features": moderate,
        "features": all_features,
    }


def simulate_shifted_batch(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create a deliberately drifted batch for the monitoring demonstration."""

    rng = np.random.default_rng(seed)
    shifted = df.copy()

    # Newer, shorter-tenure customers with higher bills: a plausible
    # post-campaign population shift.
    tenure = pd.to_numeric(shifted["tenure"], errors="coerce")
    shifted["tenure"] = np.clip(tenure * 0.55 + rng.normal(0, 2, len(shifted)), 0, None)
    charges = pd.to_numeric(shifted["MonthlyCharges"], errors="coerce")
    shifted["MonthlyCharges"] = charges * 1.18

    # Contract mix moves towards month-to-month.
    contract = shifted["Contract"].astype("string")
    flip = rng.random(len(shifted)) < 0.25
    shifted.loc[flip, "Contract"] = "Month-to-month"
    shifted["Contract"] = contract.where(~flip, "Month-to-month")

    # Introduce a small fraction of an unseen category.
    unseen = rng.random(len(shifted)) < 0.03
    shifted.loc[unseen, "InternetService"] = "Satellite"
    return shifted


def save_profile(profile: dict, path: Path = REFERENCE_PROFILE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_json(profile), indent=2), encoding="utf-8")
    return path


def load_profile(path: Path = REFERENCE_PROFILE_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:  # pragma: no cover - CLI wrapper
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Compute feature drift for a batch")
    parser.add_argument("--reference", type=Path, default=REFERENCE_PROFILE_PATH)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPORT_DIR / "drift_report.json")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="replace the input with a deliberately shifted copy (demonstration)",
    )
    args = parser.parse_args()

    ensure_directories()
    profile = load_profile(args.reference)
    frame = pd.read_csv(args.input)
    if args.demo:
        frame = simulate_shifted_batch(frame)
    result = compute_drift(profile, frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_clean_json(result), indent=2), encoding="utf-8")
    LOGGER.info(
        "Drift status=%s max_psi=%.4f written to %s",
        result["overall_status"],
        result["max_psi"],
        args.output,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
