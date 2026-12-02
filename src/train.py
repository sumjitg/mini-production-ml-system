"""Train, select, calibrate and export the churn model.

The script deliberately separates three data roles:

* **train**     - fits preprocessing, base models, calibration and tuning;
* **validation**- selects the model family, ensemble weights and threshold;
* **test**      - touched exactly once, for the final reportable estimate.

No preprocessing statistic is learned from validation or test data.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ARTIFACT_DIR,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    DATASET_SHA256,
    DATASET_URL,
    FIGURE_DIR,
    ID_COL,
    LOG_DIR,
    METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_SEED,
    REFERENCE_PROFILE_PATH,
    REPORT_DIR,
    RISK_BAND_LOW_MULTIPLIER,
    SPLIT_SUMMARY_FILE,
    TARGET_COL,
    ensure_directories,
)
from src.data_pipeline import load_splits, prepare_data
from src.features import FeatureEngineer
from src.metrics import (
    best_threshold_by_cost,
    best_threshold_by_f1,
    binary_metrics,
    business_comparison,
    capacity_threshold,
    recall_at_precision,
    threshold_table,
    top_fraction_lift,
)
from src.monitoring import build_reference_profile, save_profile
from src.plots import (
    plot_calibration,
    plot_confusion,
    plot_feature_importance,
    plot_model_comparison,
    plot_pr_curves,
    plot_thresholds,
)
from src.runtime import force_single_thread_inference
from src.schema import (
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    MODEL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    RAW_FEATURES,
)

warnings.filterwarnings("ignore", category=UserWarning)
LOGGER = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------
def make_preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), MODEL_NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(model: object, scale: bool = False) -> Pipeline:
    return Pipeline(
        [
            ("engineer", FeatureEngineer()),
            ("preprocess", make_preprocessor(scale)),
            ("model", model),
        ]
    )


def make_voting_pipeline(
    base_models: dict[str, object], weights: tuple, n_jobs: int = -1
) -> Pipeline:
    """A shared preprocessing layer feeding three heterogeneous classifiers.

    Preprocessing once (rather than inside each base pipeline) cuts online
    latency substantially and keeps the fitted encoders identical for every
    ensemble member.
    """

    voting = VotingClassifier(
        estimators=[
            ("logistic", clone(base_models["logistic"])),
            ("random_forest", clone(base_models["random_forest"])),
            ("hist_gradient_boosting", clone(base_models["hgb"])),
        ],
        voting="soft",
        weights=list(weights),
        n_jobs=n_jobs,
    )
    return Pipeline(
        [
            ("engineer", FeatureEngineer()),
            ("preprocess", make_preprocessor(scale=True)),
            ("model", voting),
        ]
    )


# ---------------------------------------------------------------------------
# Hyper-parameter search
# ---------------------------------------------------------------------------
def tune_logistic(X_train, y_train, seed: int):
    search = GridSearchCV(
        make_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=5000,
                random_state=seed,
            ),
            scale=True,
        ),
        {"model__C": [0.05, 0.10, 0.30, 1.00, 3.00]},
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=seed),
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    LOGGER.info("Logistic best params: %s", search.best_params_)
    return search.best_params_, clone(search.best_estimator_)


def tune_hist_gradient_boosting(X_train, y_train, seed: int):
    base = HistGradientBoostingClassifier(
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
    )
    search = RandomizedSearchCV(
        make_pipeline(base, scale=False),
        {
            "model__learning_rate": [0.03, 0.05, 0.08],
            "model__max_leaf_nodes": [7, 15, 31],
            "model__min_samples_leaf": [20, 40],
            "model__l2_regularization": [1.0, 5.0, 10.0],
            "model__max_iter": [300, 400],
        },
        n_iter=8,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
        random_state=seed,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    LOGGER.info("HGB best params: %s", search.best_params_)
    return search.best_params_, clone(search.best_estimator_)


# ---------------------------------------------------------------------------
# Candidate evaluation
# ---------------------------------------------------------------------------
def fit_and_score(name: str, model, X_train, y_train, X_val, y_val):
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    # Keep parallel fitting, but make inference single-process and low-latency.
    force_single_thread_inference(model)
    proba = model.predict_proba(X_val)[:, 1]
    metrics = binary_metrics(y_val, proba, threshold=0.5)
    metrics["model"] = name
    metrics["fit_seconds"] = round(fit_seconds, 3)
    LOGGER.info(
        "%-28s val PR-AUC=%.4f ROC-AUC=%.4f Brier=%.4f (%.1fs)",
        name,
        metrics["pr_auc"],
        metrics["roc_auc"],
        metrics["brier"],
        fit_seconds,
    )
    return model, proba, metrics


def heuristic_labels(frame: pd.DataFrame) -> np.ndarray:
    """A transparent retention rule used as a non-ML baseline."""

    return (
        (frame["Contract"].astype("string") == "Month-to-month")
        & (pd.to_numeric(frame["tenure"], errors="coerce") <= 12)
    ).astype(int).to_numpy()


def heuristic_metrics(frame: pd.DataFrame) -> dict:
    from src.metrics import confusion_counts

    y_true = frame[TARGET_COL].to_numpy().astype(int)
    y_pred = heuristic_labels(frame)
    counts = confusion_counts(y_true, y_pred)
    from sklearn.metrics import f1_score

    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    cost = COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp
    return {
        "model": "Heuristic rule",
        "pr_auc": None,
        "roc_auc": None,
        "brier": None,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float((tp + counts["tn"]) / len(y_true)),
        "alert_rate": float(y_pred.mean()),
        "expected_cost": float(cost),
        "cost_per_1000": float(cost / len(y_true) * 1000),
        **counts,
    }


def select_best_candidate(candidates: dict[str, dict]) -> tuple[str, dict]:
    """Pick the highest validation PR-AUC; break near-ties by Brier score."""

    ordered = sorted(
        candidates.items(), key=lambda item: item[1]["metrics"]["pr_auc"], reverse=True
    )
    best_name, best = ordered[0]
    for name, candidate in ordered[1:]:
        if (
            best["metrics"]["pr_auc"] - candidate["metrics"]["pr_auc"] <= 0.003
            and candidate["metrics"]["brier"] < best["metrics"]["brier"]
        ):
            best_name, best = name, candidate
    return best_name, best


def choose_ensemble(
    base_models: dict[str, object],
    X_train,
    y_train,
    X_val,
    y_val,
    seed: int,
) -> tuple[dict, list[dict]]:
    """Fit a small, pre-registered grid of soft-voting weights."""

    weight_grid = [(1, 1, 1), (2, 1, 1), (3, 1, 1), (4, 1, 1), (2, 0.5, 1)]
    variants: list[dict] = []
    fitted: dict[tuple, dict] = {}

    for weights in weight_grid:
        model = make_voting_pipeline(base_models, weights, n_jobs=-1)
        model, proba, metrics = fit_and_score(
            f"Ensemble {weights}", model, X_train, y_train, X_val, y_val
        )
        variants.append({"weights": list(weights), **metrics})
        fitted[weights] = {"model": model, "proba": proba, "metrics": metrics}

    best_weights = max(
        variants, key=lambda row: (row["pr_auc"], -row["brier"])
    )["weights"]
    best = fitted[tuple(best_weights)]
    best["weights"] = best_weights
    best["unfitted"] = make_voting_pipeline(base_models, best_weights, n_jobs=-1)
    best["metrics"]["model"] = "Soft-voting ensemble"
    LOGGER.info("Selected ensemble weights: %s", best_weights)
    return best, variants


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # pragma: no cover - git is optional at runtime
        return None


def _library_versions() -> dict:
    import matplotlib
    import pydantic
    import scipy

    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
        "pydantic": pydantic.__version__,
    }


def _risk_band(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "high"
    if probability >= threshold * RISK_BAND_LOW_MULTIPLIER:
        return "medium"
    return "low"


def _assemble_comparison(
    dummy_metrics: dict,
    heuristic: dict,
    candidates: dict[str, dict],
) -> pd.DataFrame:
    rows = [
        {
            key: dummy_metrics.get(key)
            for key in (
                "model",
                "pr_auc",
                "roc_auc",
                "brier",
                "f1",
                "precision",
                "recall",
                "accuracy",
                "alert_rate",
                "cost_per_1000",
            )
        },
        {
            key: heuristic.get(key)
            for key in (
                "model",
                "pr_auc",
                "roc_auc",
                "brier",
                "f1",
                "precision",
                "recall",
                "accuracy",
                "alert_rate",
                "cost_per_1000",
            )
        },
    ]
    for name, candidate in candidates.items():
        metrics = candidate["metrics"]
        rows.append(
            {
                "model": metrics["model"],
                "pr_auc": metrics.get("pr_auc"),
                "roc_auc": metrics.get("roc_auc"),
                "brier": metrics.get("brier"),
                "f1": metrics.get("f1"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "accuracy": metrics.get("accuracy"),
                "alert_rate": metrics.get("alert_rate"),
                "cost_per_1000": metrics.get("cost_per_1000"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Train the churn production model")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--force-data", action="store_true", help="rebuild data splits")
    parser.add_argument("--no-tune", action="store_true", help="skip hyper-parameter search")
    args = parser.parse_args()

    ensure_directories()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_DIR / "train.log", mode="w", encoding="utf-8"),
        ],
    )
    started = time.perf_counter()

    if args.force_data:
        prepare_data(force=True, seed=args.seed)
    train, validation, test = load_splits()
    LOGGER.info(
        "Rows: train=%d validation=%d test=%d | seed=%d",
        len(train),
        len(validation),
        len(test),
        args.seed,
    )

    X_train = train.drop(columns=[ID_COL, TARGET_COL])
    y_train = train[TARGET_COL].astype(int)
    X_val = validation.drop(columns=[ID_COL, TARGET_COL])
    y_val = validation[TARGET_COL].astype(int)
    X_test = test.drop(columns=[ID_COL, TARGET_COL])
    y_test = test[TARGET_COL].astype(int)

    # -- Baselines ---------------------------------------------------------
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
    dummy_proba = dummy.predict_proba(X_val)[:, 1]
    dummy_metrics = binary_metrics(y_val, dummy_proba, threshold=0.5)
    dummy_metrics["model"] = "Prior-only dummy"
    heuristic = heuristic_metrics(validation)
    LOGGER.info(
        "Baselines | dummy PR-AUC=%.4f | heuristic F1=%.4f recall=%.4f",
        dummy_metrics["pr_auc"],
        heuristic["f1"],
        heuristic["recall"],
    )

    # -- Candidates --------------------------------------------------------
    if args.no_tune:
        logistic_params = {"model__C": 1.0}
        hgb_params = {
            "model__learning_rate": 0.03,
            "model__max_leaf_nodes": 15,
            "model__min_samples_leaf": 20,
            "model__l2_regularization": 1.0,
            "model__max_iter": 400,
        }
    else:
        logistic_params, _ = tune_logistic(X_train, y_train, args.seed)
        hgb_params, _ = tune_hist_gradient_boosting(
            X_train, y_train, args.seed
        )

    base_models = {
        "logistic": LogisticRegression(
            C=logistic_params["model__C"],
            class_weight="balanced",
            max_iter=5000,
            random_state=args.seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=8,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=args.seed,
        ),
        "hgb": HistGradientBoostingClassifier(
            **{key.replace("model__", ""): value for key, value in hgb_params.items()},
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=args.seed,
        ),
    }

    logistic_unfitted = make_pipeline(clone(base_models["logistic"]), scale=True)
    rf_unfitted = make_pipeline(clone(base_models["random_forest"]), scale=False)
    hgb_unfitted = make_pipeline(clone(base_models["hgb"]), scale=False)

    candidates: dict[str, dict] = {}
    for name, unfitted in (
        ("Logistic regression", logistic_unfitted),
        ("Random forest", rf_unfitted),
        ("Histogram gradient boosting", hgb_unfitted),
    ):
        fitted, proba, metrics = fit_and_score(
            name, clone(unfitted), X_train, y_train, X_val, y_val
        )
        candidates[name] = {
            "model": fitted,
            "unfitted": unfitted,
            "proba": proba,
            "metrics": metrics,
        }

    ensemble, weight_variants = choose_ensemble(
        base_models, X_train, y_train, X_val, y_val, args.seed
    )
    candidates["Soft-voting ensemble"] = ensemble

    best_name, best = select_best_candidate(candidates)
    LOGGER.info(
        "Selected candidate: %s (val PR-AUC=%.4f, Brier=%.4f)",
        best_name,
        best["metrics"]["pr_auc"],
        best["metrics"]["brier"],
    )

    # -- Calibration -------------------------------------------------------
    # ``ensemble=False`` uses cross-validated predictions to fit the calibrator
    # but stores a single base model fitted on the full training partition.
    # This keeps inference cost and artifact size low without leaking data.
    calibration_cv = CalibratedClassifierCV(
        estimator=clone(best["unfitted"]),
        method="sigmoid",
        cv=5,
        ensemble=False,
        n_jobs=-1,
    )
    calibration_cv.fit(X_train, y_train)
    force_single_thread_inference(calibration_cv)
    calibrated_proba = calibration_cv.predict_proba(X_val)[:, 1]
    calibrated_metrics = binary_metrics(y_val, calibrated_proba, threshold=0.5)

    use_calibration = (
        calibrated_metrics["brier"] <= best["metrics"]["brier"] - 0.005
        and calibrated_metrics["pr_auc"]
        >= best["metrics"]["pr_auc"] - 0.005
    )
    if use_calibration:
        final_model = calibration_cv
        val_proba = calibrated_proba
        calibration_method = "sigmoid (5-fold cross-validated, single stored model)"
        LOGGER.info(
            "Calibration accepted: Brier %.4f -> %.4f, PR-AUC %.4f -> %.4f",
            best["metrics"]["brier"],
            calibrated_metrics["brier"],
            best["metrics"]["pr_auc"],
            calibrated_metrics["pr_auc"],
        )
    else:
        final_model = best["model"]
        val_proba = best["proba"]
        calibration_method = "none"
        LOGGER.info("Calibration rejected; keeping raw probabilities")

    # -- Thresholds --------------------------------------------------------
    cost_row = best_threshold_by_cost(y_val, val_proba)
    f1_row = best_threshold_by_f1(y_val, val_proba)
    deployed_threshold = float(np.clip(cost_row["threshold"], 0.02, 0.90))
    capacity_t = capacity_threshold(val_proba, 0.20)
    recall_precision = recall_at_precision(y_val, val_proba, 0.80)

    validation_metrics = binary_metrics(y_val, val_proba, deployed_threshold)
    validation_metrics_at_050 = binary_metrics(y_val, val_proba, 0.50)
    validation_metrics_at_capacity = binary_metrics(y_val, val_proba, capacity_t)
    threshold_rows = threshold_table(y_val, val_proba)

    test_proba = final_model.predict_proba(X_test)[:, 1]
    test_metrics = binary_metrics(y_test, test_proba, deployed_threshold)
    test_metrics_at_050 = binary_metrics(y_test, test_proba, 0.50)
    test_metrics_at_capacity = binary_metrics(y_test, test_proba, capacity_t)
    lift = top_fraction_lift(y_test, test_proba, fraction=0.10)
    business = business_comparison(
        y_test, test_proba, heuristic_labels(test), deployed_threshold
    )

    # Cost-ratio sensitivity table.
    sensitivity = []
    for ratio in (2.0, 3.0, 4.0, 5.0, 10.0):
        row = best_threshold_by_cost(
            y_val,
            val_proba,
            cost_fn=100.0 * ratio,
            cost_fp=100.0,
        )
        sensitivity.append(
            {
                "cost_ratio_fn_to_fp": ratio,
                "threshold": row["threshold"],
                "recall": row["recall"],
                "precision": row["precision"],
                "f1": row["f1"],
                "alert_rate": row["alert_rate"],
            }
        )

    # -- Feature importance ------------------------------------------------
    importance = permutation_importance(
        final_model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=args.seed,
        n_jobs=-1,
    )
    importance_rows = [
        {
            "feature": column,
            "importance_mean": float(importance.importances_mean[index]),
            "importance_std": float(importance.importances_std[index]),
        }
        for index, column in enumerate(X_val.columns)
    ]
    importance_rows.sort(key=lambda row: row["importance_mean"], reverse=True)

    # -- Artefacts ---------------------------------------------------------
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    force_single_thread_inference(final_model)
    joblib.dump(final_model, MODEL_PATH, compress=3)
    profile = build_reference_profile(train[RAW_FEATURES], seed=args.seed)
    save_profile(profile, REFERENCE_PROFILE_PATH)

    split_summary = (
        json.loads(SPLIT_SUMMARY_FILE.read_text(encoding="utf-8"))
        if SPLIT_SUMMARY_FILE.exists()
        else {}
    )
    metadata = {
        "model_name": "Calibrated soft-voting churn classifier",
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "IBM Telco Customer Churn",
            "url": DATASET_URL,
            "sha256": split_summary.get("dataset_sha256", DATASET_SHA256),
            "rows": int(len(train) + len(validation) + len(test)),
        },
        "split": split_summary,
        "target": TARGET_COL,
        "id_column": ID_COL,
        "features": {
            "raw": RAW_FEATURES,
            "engineered": ENGINEERED_FEATURES,
            "model": MODEL_FEATURES,
        },
        "class_prior": float(y_train.mean()),
        "selected_candidate": best_name,
        "selected_candidate_validation": best["metrics"],
        "calibration": {
            "method": calibration_method,
            "cross_validation_folds": 5,
            "ensemble": False,
            "validation_brier": calibrated_metrics["brier"],
            "validation_pr_auc": calibrated_metrics["pr_auc"],
        },
        "ensemble": {
            "weights": ensemble.get("weights"),
            "members": ["logistic_regression", "random_forest", "hist_gradient_boosting"],
        }
        if best_name == "Soft-voting ensemble"
        else None,
        "decision_threshold": deployed_threshold,
        "threshold_selection": {
            "cost_optimal": cost_row,
            "f1_optimal": f1_row,
            "capacity_20pct": {
                "threshold": capacity_t,
                "metrics": validation_metrics_at_capacity,
            },
            "recall_at_precision_0_80": recall_precision,
        },
        "cost_matrix": {
            "false_negative": COST_FALSE_NEGATIVE,
            "false_positive": COST_FALSE_POSITIVE,
            "ratio": COST_FALSE_NEGATIVE / COST_FALSE_POSITIVE,
        },
        "risk_bands": {
            "low": f"p < {deployed_threshold * RISK_BAND_LOW_MULTIPLIER:.4f}",
            "medium": f"{deployed_threshold * RISK_BAND_LOW_MULTIPLIER:.4f} <= p < {deployed_threshold:.4f}",
            "high": f"p >= {deployed_threshold:.4f}",
            "low_multiplier": RISK_BAND_LOW_MULTIPLIER,
        },
        "validation_metrics": validation_metrics,
        "validation_metrics_at_0_50": validation_metrics_at_050,
        "test_metrics": test_metrics,
        "test_metrics_at_0_50": test_metrics_at_050,
        "test_metrics_at_capacity_20pct": test_metrics_at_capacity,
        "top_decile_lift": lift,
        "business_comparison": business,
        "cost_ratio_sensitivity": sensitivity,
        "feature_importance": importance_rows,
        "library_versions": _library_versions(),
        "git_commit": _git_commit(),
        "artifact_format": "joblib, compress=3",
    }
    METADATA_PATH.write_text(
        json.dumps(_jsonable(metadata), indent=2), encoding="utf-8"
    )

    reports = {
        "metrics": {
            "validation": validation_metrics,
            "validation_at_0_50": validation_metrics_at_050,
            "test": test_metrics,
            "test_at_0_50": test_metrics_at_050,
            "test_at_capacity_20pct": test_metrics_at_capacity,
            "top_decile_lift": lift,
            "business_comparison": business,
            "cost_ratio_sensitivity": sensitivity,
        },
        "model_comparison": [],
        "ensemble_weight_sweep": weight_variants,
        "threshold_table": threshold_rows,
        "feature_importance": importance_rows,
    }

    comparison = _assemble_comparison(dummy_metrics, heuristic, candidates)
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(weight_variants).to_csv(
        REPORT_DIR / "ensemble_weight_sweep.csv", index=False
    )
    pd.DataFrame(threshold_rows).to_csv(
        REPORT_DIR / "threshold_table.csv", index=False
    )
    pd.DataFrame(importance_rows).to_csv(
        REPORT_DIR / "feature_importance.csv", index=False
    )
    pd.DataFrame(sensitivity).to_csv(
        REPORT_DIR / "cost_sensitivity.csv", index=False
    )
    predictions = pd.DataFrame(
        {
            "customerID": test[ID_COL] if ID_COL in test.columns else np.arange(len(test)),
            "y_true": y_test.to_numpy(),
            "churn_probability": test_proba,
            "churn_prediction": (test_proba >= deployed_threshold).astype(int),
            "risk_band": [
                _risk_band(probability, deployed_threshold)
                for probability in test_proba
            ],
        }
    )
    predictions.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    # -- Figures -----------------------------------------------------------
    trajectories = {
        "Prior-only dummy": (y_val, dummy_proba),
        "Logistic regression": (y_val, candidates["Logistic regression"]["proba"]),
        "Random forest": (y_val, candidates["Random forest"]["proba"]),
        "Histogram gradient boosting": (
            y_val,
            candidates["Histogram gradient boosting"]["proba"],
        ),
        "Selected ensemble": (y_val, val_proba),
    }
    plot_pr_curves(trajectories, float(y_val.mean()), FIGURE_DIR / "pr_curves.png")
    comparison_for_plot = [
        {
            "model": name,
            "pr_auc": candidate["metrics"]["pr_auc"],
            "roc_auc": candidate["metrics"]["roc_auc"],
        }
        for name, candidate in candidates.items()
    ]
    plot_model_comparison(
        comparison_for_plot, FIGURE_DIR / "model_comparison.png"
    )
    plot_thresholds(
        threshold_rows,
        deployed_threshold,
        f1_row["threshold"],
        FIGURE_DIR / "threshold_tradeoff.png",
    )
    plot_confusion(test_metrics, FIGURE_DIR / "confusion_matrix.png")
    plot_calibration(
        y_test, test_proba, test_metrics["brier"], FIGURE_DIR / "calibration.png"
    )
    plot_feature_importance(
        importance_rows, FIGURE_DIR / "feature_importance.png", top_n=12
    )

    REPORT_DIR.joinpath("metrics.json").write_text(
        json.dumps(_jsonable(reports), indent=2), encoding="utf-8"
    )

    elapsed = time.perf_counter() - started
    LOGGER.info(
        "Done in %.1fs | test PR-AUC=%.4f ROC-AUC=%.4f F1=%.4f recall=%.4f precision=%.4f threshold=%.3f",
        elapsed,
        test_metrics["pr_auc"],
        test_metrics["roc_auc"],
        test_metrics["f1"],
        test_metrics["recall"],
        test_metrics["precision"],
        deployed_threshold,
    )
    LOGGER.info("Model: %s", MODEL_PATH)
    LOGGER.info("Metadata: %s", METADATA_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
