"""K-Nearest Neighbors model and its hyperparameter selection.

Settings are chosen with the validation participants only. The test set
is loaded only when --test is given.

    python -m src.knn           # search + validation results
    python -m src.knn --test    # final test results, after settings are frozen
"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from src.data_loader import DATASET_PATH
from src.data_split import RANDOM_SEED
from src.evaluation import (
    evaluate, fit_with_timing, hardware_details, macro_f1,
    predict_with_timing,
)
from src.pipeline import prepare_model_test_data, prepare_model_training_data


# Listed from simplest to most complex, so a tie keeps the simpler setting.
# Odd k values avoid ties between two classes in a plain majority vote.
PARAMETER_GRID = {
    "metric": ["euclidean", "manhattan", "cosine"],
    "weights": ["uniform", "distance"],
    "n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31],
}


def make_knn(**parameters):
    """Create a KNN classifier. One CPU core keeps timing comparable."""

    return KNeighborsClassifier(n_jobs=1, **parameters)


def search_parameters(data, grid=PARAMETER_GRID):
    """Try every combination: fit on training, score on validation."""

    results = []

    for values in product(*grid.values()):
        parameters = dict(zip(grid.keys(), values))

        model = make_knn(**parameters)
        model.fit(data["X_train"], data["y_train"])

        score = macro_f1(data["y_val"], model.predict(data["X_val"]))
        results.append({**parameters, "val_macro_f1": score})

    # Stable sort: a tie keeps the earlier, simpler combination first
    return sorted(results, key=lambda r: r["val_macro_f1"], reverse=True)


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
    """Interface used by src.compare: return the selected, unfitted model."""

    return make_knn(**best_parameters(search_parameters(data)))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_validation_curve(search_results, path):
    """Validation macro-F1 against k for every metric and weighting."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))

    combinations = sorted({
        (row["metric"], row["weights"]) for row in search_results
    })

    for metric, weights in combinations:
        rows = sorted(
            (r for r in search_results
             if r["metric"] == metric and r["weights"] == weights),
            key=lambda r: r["n_neighbors"],
        )
        axis.plot(
            [r["n_neighbors"] for r in rows],
            [r["val_macro_f1"] for r in rows],
            marker="o",
            linestyle="-" if weights == "uniform" else "--",
            label=f"{metric}, {weights}",
        )

    axis.set_xlabel("Number of neighbors (k)")
    axis.set_ylabel("Validation macro-F1")
    axis.set_title("KNN: validation macro-F1 by k")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true",
                        help="evaluate on the reserved test set")
    parser.add_argument("--data-dir", type=Path, default=DATASET_PATH)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    split = "test" if args.test else "validation"
    args.out.mkdir(parents=True, exist_ok=True)

    data = prepare_model_training_data(dataset_path=args.data_dir)

    search = search_parameters(data)
    chosen = best_parameters(search)
    write_csv(args.out / "knn_search.csv", search)
    plot_validation_curve(search, args.out / "knn_validation_curve.png")
    print("KNN settings chosen on validation:", chosen)

    # Fitted on the training participants only, as for the other models
    model, train_seconds = fit_with_timing(
        make_knn(**chosen), data["X_train"], data["y_train"]
    )

    if args.test:
        test = prepare_model_test_data(data, dataset_path=args.data_dir)
        X, y, subjects = test["X_test"], test["y_test"], test["subjects_test"]
    else:
        X, y, subjects = data["X_val"], data["y_val"], data["subjects_val"]

    result = evaluate(model, X, y, subjects)
    result["train_seconds"] = train_seconds
    result["parameters"] = chosen

    # scikit-learn computes KNN distances with OpenMP on every core even
    # when n_jobs=1. The Random Forest is timed on one core, so a
    # one-thread prediction time is also reported for a fair comparison.
    with threadpool_limits(limits=1):
        _, one_thread_seconds = predict_with_timing(model, X)
    result["predict_seconds_one_thread"] = one_thread_seconds

    report = {
        "split": split,
        "split_seed": RANDOM_SEED,
        "hardware": hardware_details(),
        "search_size": len(search),
        "knn": result,
    }
    (args.out / f"knn_report_{split}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(f"\nKNN {split.upper()} RESULTS")
    print(f"Macro-F1:  {result['macro_f1']:.4f}")
    print(f"Accuracy:  {result['accuracy']:.4f}")
    print(f"Lowest participant macro-F1: {result['participant_f1_min']:.4f}")
    print(f"Training time (median of 3):   {train_seconds:.4f} s")
    print(f"Prediction time (median of 7): {result['predict_seconds']:.4f} s")
    print(f"Prediction time, one thread:   {one_thread_seconds:.4f} s")
    print("Confusion matrix (rows = true, columns = predicted):")
    print(np.array(result["confusion_matrix"]))


if __name__ == "__main__":
    main()
