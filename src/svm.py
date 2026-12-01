"""RBF Support Vector Machine and its hyperparameter selection."""

from itertools import product

from sklearn.svm import SVC

from src.evaluation import macro_f1


PARAMETER_GRID = {
    "C": [0.1, 1.0, 10.0, 100.0],
    "gamma": ["scale", 0.001, 0.01],
}


def make_svm(**parameters):
    """Create an RBF Support Vector Machine."""
    return SVC(
        kernel="rbf",
        cache_size=512,
        **parameters,
    )


def search_parameters(data, grid=PARAMETER_GRID):
    """Fit on training data and select settings using validation macro-F1."""
    results = []

    for values in product(*grid.values()):
        parameters = dict(zip(grid.keys(), values))
        model = make_svm(**parameters)

        model.fit(data["X_train"], data["y_train"])

        predictions = model.predict(data["X_val"])
        score = macro_f1(data["y_val"], predictions)

        results.append({
            **parameters,
            "val_macro_f1": score,
        })

        print(
            f"C={parameters['C']}, "
            f"gamma={parameters['gamma']}, "
            f"validation macro-F1={score:.4f}"
        )

    return sorted(
        results,
        key=lambda result: result["val_macro_f1"],
        reverse=True,
    )


def best_parameters(search_results):
    """Return the hyperparameters from the best validation result."""
    if not search_results:
        raise ValueError("Hyperparameter search returned no results.")

    return {
        key: value
        for key, value in search_results[0].items()
        if key != "val_macro_f1"
    }


def build_model(data):
    """Return the selected, unfitted SVM for src.compare."""
    chosen = best_parameters(search_parameters(data))
    return make_svm(**chosen)
