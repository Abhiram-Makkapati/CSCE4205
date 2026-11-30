"""Confidence intervals made by resampling whole participants."""

import numpy as np

from src.data_split import RANDOM_SEED
from src.evaluation import macro_f1


RESAMPLES = 2000


def participant_bootstrap(
    y, predictions, subjects, resamples=RESAMPLES, seed=RANDOM_SEED,
):
    """Macro-F1 of many resampled groups of participants.

    Rows from one person are related, so people are resampled, not rows.
    The same seed gives every model the same resampled groups.
    """

    rng = np.random.default_rng(seed)
    people = np.unique(subjects)
    rows = [np.flatnonzero(subjects == person) for person in people]
    scores = np.empty(resamples)

    for i in range(resamples):
        chosen = rng.integers(len(people), size=len(people))
        index = np.concatenate([rows[c] for c in chosen])
        scores[i] = macro_f1(y[index], predictions[index])

    return scores


def interval(scores):
    """95% percentile interval."""

    low, high = np.percentile(scores, [2.5, 97.5])

    return float(low), float(high)


def paired_differences(bootstrap_scores):
    """Interval for the score gap between every pair of models."""

    names = list(bootstrap_scores)
    rows = []

    for i, first in enumerate(names):
        for second in names[i + 1:]:
            gap = bootstrap_scores[first] - bootstrap_scores[second]
            low, high = interval(gap)
            rows.append({
                "comparison": f"{first} minus {second}",
                "ci_low": low,
                "ci_high": high,
                "includes_zero": low <= 0 <= high,
            })

    return rows
