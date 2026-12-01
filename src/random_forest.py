"""Random Forest model and its hyperparameter selection."""

from itertools import product

from sklearn.ensemble import RandomForestClassifier

from src.data_split import RANDOM_SEED
from src.evaluation import macro_f1


PARAMETER_GRID = {
    "n_estimators": [100, 300],
    "max_depth": [None, 20],
    "max_features": ["sqrt", "log2"],
    "min_samples_leaf": [1, 3],
}


def make_forest(seed=RANDOM_SEED, **parameters):
    """Create a forest. One CPU core keeps timing comparable."""

    return RandomForestClassifier(
        random_state=seed, n_jobs=1, **parameters
    )


def search_parameters(data, grid=PARAMETER_GRID):
    """Try every combination: fit on training, score on validation."""

    results = []

    for values in product(*grid.values()):
        parameters = dict(zip(grid.keys(), values))

        model = make_forest(**parameters)
        model.fit(data["X_train"], data["y_train"])

        score = macro_f1(data["y_val"], model.predict(data["X_val"]))
        results.append({**parameters, "val_macro_f1": score})

    # Stable sort: a tie keeps the earlier, simpler combination first
    return sorted(results, key=lambda r: r["val_macro_f1"], reverse=True)


def best_parameters(search_results):
    return {
        key: value
        for key, value in search_results[0].items()
        if key != "val_macro_f1"
    }


def build_model(data):
    """Interface used by src.compare: return the selected, unfitted model."""

    return make_forest(**best_parameters(search_parameters(data)))
