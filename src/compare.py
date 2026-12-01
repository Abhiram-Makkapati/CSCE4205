"""Train and compare all models under the same protocol.

Each model lives in its own module with one function:

    build_model(data) -> unfitted scikit-learn estimator

Settings are chosen with the validation data only. The test set is
loaded only when --test is given.

    python -m src.compare           # validation results
    python -m src.compare --test    # final test results
"""

import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np

from src.data_loader import ACTIVITY_LABELS, DATASET_PATH, load_feature_names
from src.data_split import RANDOM_SEED
from src.evaluation import (
    evaluate, fit_with_timing, hardware_details, macro_f1,
)
from src.pipeline import prepare_model_test_data, prepare_model_training_data
from src.random_forest import (
    best_parameters, make_forest, search_parameters,
)
from src.sensor_importance import group_importance
from src.uncertainty import (
    interval, paired_differences, participant_bootstrap,
)


MODEL_MODULES = {
    "Random Forest": "src.random_forest",
    "KNN": "src.knn",
    "RBF-SVM": "src.svm",
}

SEEDS = (RANDOM_SEED, 1, 2, 3, 4)


def load_builders(modules=MODEL_MODULES):
    """Import every model that exists and report the missing ones."""

    builders, missing = {}, []

    for name, module_name in modules.items():
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            missing.append(name)
            continue

        builders[name] = module.build_model

    return builders, missing


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion(matrix, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    figure, axis = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(
        np.array(matrix), display_labels=list(ACTIVITY_LABELS.values())
    ).plot(ax=axis, cmap="Blues", colorbar=False, xticks_rotation=45)
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_importance(model, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = np.argsort(model.feature_importances_)[::-1][:15][::-1]

    figure, axis = plt.subplots(figsize=(9, 6))
    # The column number is included because some UCI names repeat
    axis.barh(
        [f"{names[i]} (#{i + 1})" for i in top],
        model.feature_importances_[top],
    )
    axis.set_title("Random Forest: 15 most important features")
    axis.set_xlabel("Impurity-based importance")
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
    write_csv(args.out / "random_forest_search.csv", search)
    print("Random Forest settings chosen on validation:", chosen)

    builders, missing = load_builders()
    # Reuse the search above instead of running it twice
    builders["Random Forest"] = lambda _: make_forest(**chosen)

    models = {
        name: fit_with_timing(
            builder(data), data["X_train"], data["y_train"]
        )
        for name, builder in builders.items()
    }

    if args.test:
        test = prepare_model_test_data(data, dataset_path=args.data_dir)
        X, y, subjects = test["X_test"], test["y_test"], test["subjects_test"]
    else:
        X, y, subjects = data["X_val"], data["y_val"], data["subjects_val"]

    summary, details, bootstraps = [], {}, {}

    for name, (model, train_seconds) in models.items():
        result = evaluate(model, X, y, subjects)
        result["train_seconds"] = train_seconds
        result["parameters"] = {
            k: str(v) for k, v in model.get_params().items()
        }
        details[name] = result

        bootstraps[name] = participant_bootstrap(
            y, model.predict(X), subjects
        )
        low, high = interval(bootstraps[name])
        result["macro_f1_ci95"] = [low, high]

        summary.append({
            "model": name,
            "macro_f1": round(result["macro_f1"], 4),
            "macro_f1_ci_low": round(low, 4),
            "macro_f1_ci_high": round(high, 4),
            "accuracy": round(result["accuracy"], 4),
            "participant_f1_std": round(result["participant_f1_std"], 4),
            "participant_f1_min": round(result["participant_f1_min"], 4),
            "train_seconds": round(train_seconds, 3),
            "predict_seconds": round(result["predict_seconds"], 4),
        })

        slug = name.lower().replace(" ", "_").replace("-", "_")
        write_csv(args.out / f"{slug}_{split}_participants.csv",
                  result["per_participant"])
        plot_confusion(result["confusion_matrix"], f"{name} ({split})",
                       args.out / f"{slug}_{split}_confusion.png")

    write_csv(args.out / f"comparison_{split}.csv", summary)

    differences = paired_differences(bootstraps)
    if differences:
        write_csv(args.out / f"model_differences_{split}.csv", differences)

    # How much does the forest change with a different random seed?
    seed_scores = [
        macro_f1(y, make_forest(seed=seed, **chosen).fit(
            data["X_train"], data["y_train"]).predict(X))
        for seed in SEEDS
    ]

    forest = models["Random Forest"][0]
    names = load_feature_names(args.data_dir)
    plot_importance(forest, names,
                    args.out / "random_forest_importance.png")

    sensors = group_importance(forest, X, y, names)
    write_csv(args.out / f"sensor_groups_{split}.csv", sensors)

    report = {
        "split": split,
        "split_seed": RANDOM_SEED,
        "hardware": hardware_details(),
        "random_forest_seed_check": {
            "seeds": list(SEEDS),
            "macro_f1": seed_scores,
            "mean": float(np.mean(seed_scores)),
            "std": float(np.std(seed_scores)),
        },
        "models": details,
        "model_differences": differences,
        "sensor_groups": sensors,
    }
    (args.out / f"report_{split}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(f"\n{split.upper()} RESULTS")
    for row in summary:
        print(row)
    print(f"RF macro-F1 over {len(SEEDS)} seeds: "
          f"{np.mean(seed_scores):.4f} +/- {np.std(seed_scores):.4f}")

    print("\nSENSOR GROUPS")
    for row in sensors:
        print(f"{row['group']}: share {row['importance_share']:.3f}, "
              f"F1 drop when shuffled {row['f1_drop_mean']:.4f}")

    if missing:
        print("Not added yet:", ", ".join(missing))


if __name__ == "__main__":
    main()
