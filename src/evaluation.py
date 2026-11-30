"""Shared evaluation used by every model, so the comparison is fair."""

import os
import platform
import time

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data_loader import ACTIVITY_LABELS


LABELS = list(ACTIVITY_LABELS)
TIMING_REPEATS = 7


def macro_f1(y_true, y_pred):
    """Average the F1 score of the six activities with equal weight."""

    return float(f1_score(
        y_true, y_pred, labels=LABELS,
        average="macro", zero_division=0,
    ))


def participant_scores(y_true, y_pred, subjects):
    """Score each participant separately."""

    scores = []

    for subject in np.unique(subjects):
        mask = subjects == subject

        scores.append({
            "participant": int(subject),
            "samples": int(mask.sum()),
            "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
            "macro_f1": macro_f1(y_true[mask], y_pred[mask]),
        })

    return scores


def fit_with_timing(model, X, y, repeats=3):
    """Fit fresh copies of the model and report the median training time."""

    times = []

    for _ in range(repeats):
        fitted = clone(model)

        start = time.perf_counter()
        fitted.fit(X, y)
        times.append(time.perf_counter() - start)

    return fitted, float(np.median(times))


def predict_with_timing(model, X, repeats=TIMING_REPEATS):
    """Predict several times and report the median prediction time."""

    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        predictions = model.predict(X)
        times.append(time.perf_counter() - start)

    return predictions, float(np.median(times))


def evaluate(model, X, y, subjects):
    """Evaluate an already fitted model on one dataset split."""

    predictions, predict_seconds = predict_with_timing(model, X)
    per_participant = participant_scores(y, predictions, subjects)
    participant_f1 = [row["macro_f1"] for row in per_participant]

    return {
        "samples": int(len(y)),
        "macro_f1": macro_f1(y, predictions),
        "accuracy": float(accuracy_score(y, predictions)),
        "confusion_matrix": confusion_matrix(
            y, predictions, labels=LABELS
        ).tolist(),
        "per_participant": per_participant,
        "participant_f1_mean": float(np.mean(participant_f1)),
        "participant_f1_std": float(np.std(participant_f1)),
        "participant_f1_min": float(np.min(participant_f1)),
        "predict_seconds": predict_seconds,
    }


def hardware_details():
    """Record the machine used for the timing results."""

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
