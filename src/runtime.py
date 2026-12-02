"""Runtime helpers shared by training and serving."""

from __future__ import annotations

from typing import Any


def force_single_thread_inference(estimator: Any, _seen: set[int] | None = None) -> Any:
    """Disable joblib parallelism for prediction on a fitted estimator tree.

    ``VotingClassifier`` and some ensemble wrappers use joblib to parallelise
    ``predict_proba``.  On Windows that spawns processes and pickles the model
    on every request, which is disastrous for API latency.  Fitting may remain
    parallel; inference should be in-process.
    """

    if _seen is None:
        _seen = set()
    if id(estimator) in _seen:
        return estimator
    _seen.add(id(estimator))

    if hasattr(estimator, "n_jobs"):
        try:
            estimator.n_jobs = 1
        except Exception:
            pass

    if hasattr(estimator, "named_steps"):
        for step in estimator.named_steps.values():
            force_single_thread_inference(step, _seen)

    for attribute in ("estimators_", "calibrated_classifiers_"):
        children = getattr(estimator, attribute, None)
        if isinstance(children, (list, tuple)):
            for child in children:
                force_single_thread_inference(child, _seen)

    for attribute in ("estimator_", "estimator"):
        child = getattr(estimator, attribute, None)
        if child is not None and child is not estimator and hasattr(child, "predict_proba"):
            force_single_thread_inference(child, _seen)

    return estimator
