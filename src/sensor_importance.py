"""How much does the model use each group of sensor features?"""

import numpy as np

from src.data_split import RANDOM_SEED
from src.evaluation import macro_f1


REPEATS = 5


def sensor_group(name):
    """Assign a UCI feature name to one group."""

    # Angle features mix signals, so they are checked first
    if name.startswith("angle("):
        return "Angle"
    if "Gyro" in name:
        return "Gyroscope"
    if "GravityAcc" in name:
        return "Gravity acceleration"
    if "BodyAcc" in name:
        return "Body acceleration"

    return "Other"


def group_importance(model, X, y, names, repeats=REPEATS, seed=RANDOM_SEED):
    """Two measures for each group.

    importance_share: part of the forest's impurity-based importance.
    f1_drop: loss in macro-F1 when all columns of the group are shuffled
    together on the evaluation data.
    """

    rng = np.random.default_rng(seed)
    groups = np.array([sensor_group(name) for name in names])
    baseline = macro_f1(y, model.predict(X))
    rows = []

    for group in sorted(set(groups)):
        columns = np.flatnonzero(groups == group)
        drops = []

        for _ in range(repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[:, columns] = X[order][:, columns]
            drops.append(baseline - macro_f1(y, model.predict(shuffled)))

        share = float(model.feature_importances_[columns].sum())

        rows.append({
            "group": str(group),
            "features": int(len(columns)),
            "importance_share": share,
            "importance_per_feature": share / len(columns),
            "f1_drop_mean": float(np.mean(drops)),
            "f1_drop_std": float(np.std(drops)),
        })

    return rows
