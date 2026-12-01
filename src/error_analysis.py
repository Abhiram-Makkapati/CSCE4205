"""Error analysis for all three models.

Answers three questions with the same data split for every model:

1. Which activities are confused, and how often?  (confusion matrices)
2. Which participants are hard, and for which activities?
3. Why might these errors happen?  (class separation, errors shared by
   all models, distance of each participant from the training data)

Models are fitted on the training participants only, using the settings
each model module selects on validation data. The test set is loaded only
when --test is given.

    python -m src.error_analysis           # validation participants
    python -m src.error_analysis --test    # test participants
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.compare import load_builders
from src.data_loader import ACTIVITY_LABELS, DATASET_PATH
from src.evaluation import LABELS, macro_f1
from src.pca import NumpyPCA
from src.pipeline import prepare_model_test_data, prepare_model_training_data


DYNAMIC = (1, 2, 3)   # Walking, Walking Upstairs, Walking Downstairs
STATIC = (4, 5, 6)    # Sitting, Standing, Laying
TOP_CONFUSIONS = 5


def activity_name(label):
    return ACTIVITY_LABELS[int(label)]


def activity_group(label):
    """Dynamic activities involve movement, static ones are postures."""

    return "Dynamic" if int(label) in DYNAMIC else "Static"


# ----------------------------------------------------------------------
# Confusion matrices
# ----------------------------------------------------------------------

def normalized_confusion(matrix):
    """Divide each row by its total, so a row shows where a class went."""

    matrix = np.asarray(matrix, dtype=float)
    totals = matrix.sum(axis=1, keepdims=True)

    return np.divide(
        matrix, totals, out=np.zeros_like(matrix), where=totals > 0
    )


def per_class_scores(y_true, y_pred):
    """Precision, recall and F1 for each activity."""

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )

    return [
        {
            "activity": activity_name(label),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(LABELS)
    ]


def top_confusions(matrix, k=TOP_CONFUSIONS):
    """The k largest off-diagonal cells of a confusion matrix."""

    matrix = np.asarray(matrix)
    rates = normalized_confusion(matrix)
    cells = []

    for i, true_label in enumerate(LABELS):
        for j, predicted_label in enumerate(LABELS):
            if i != j and matrix[i, j] > 0:
                cells.append({
                    "true": activity_name(true_label),
                    "predicted": activity_name(predicted_label),
                    "count": int(matrix[i, j]),
                    "share_of_true_class": float(rates[i, j]),
                })

    return sorted(cells, key=lambda c: c["count"], reverse=True)[:k]


def error_groups(y_true, y_pred):
    """Count errors inside the dynamic group, inside the static group,
    and between the two groups."""

    wrong = y_true != y_pred
    counts = {"within_dynamic": 0, "within_static": 0, "between_groups": 0}

    for true_label, predicted_label in zip(y_true[wrong], y_pred[wrong]):
        true_group = activity_group(true_label)

        if true_group != activity_group(predicted_label):
            counts["between_groups"] += 1
        elif true_group == "Dynamic":
            counts["within_dynamic"] += 1
        else:
            counts["within_static"] += 1

    counts["total_errors"] = int(wrong.sum())

    return counts


# ----------------------------------------------------------------------
# Errors shared between models
# ----------------------------------------------------------------------

def shared_errors(y_true, predictions):
    """For each activity, how many samples are wrong for 0, 1, 2, ... models.

    A sample that every model gets wrong is probably hard because of the
    data itself, not because of one model's weakness.
    """

    names = list(predictions)
    wrong_count = np.sum(
        [predictions[name] != y_true for name in names], axis=0
    )
    rows = []

    for label in LABELS:
        mask = y_true == label
        row = {"activity": activity_name(label), "samples": int(mask.sum())}

        for n in range(len(names) + 1):
            row[f"wrong_for_{n}_models"] = int(np.sum(wrong_count[mask] == n))

        rows.append(row)

    return rows, wrong_count


# ----------------------------------------------------------------------
# Participants
# ----------------------------------------------------------------------

def worst_confusion(y_true, y_pred):
    """The most common mistake as text, for example 'Sitting -> Standing'."""

    top = top_confusions(confusion_matrix(y_true, y_pred, labels=LABELS), 1)

    if not top:
        return "none"

    return f"{top[0]['true']} -> {top[0]['predicted']} ({top[0]['count']})"


def nearest_centroid_error(X_train, y_train, X, y):
    """Share of samples closer to another activity's training centroid.

    This does not depend on any model. A high value means a participant's
    data sits far from how the training participants performed the
    activity, so every model is likely to struggle with that person.
    """

    centroids = np.array([X_train[y_train == label].mean(axis=0)
                          for label in LABELS])
    distances = np.linalg.norm(X[:, None, :] - centroids[None], axis=2)
    nearest = np.array(LABELS)[np.argmin(distances, axis=1)]

    return float(np.mean(nearest != y))


def participant_table(y_true, predictions, subjects, X=None,
                      X_train=None, y_train=None):
    """One row per participant with every model's score side by side."""

    rows = []

    for subject in np.unique(subjects):
        mask = subjects == subject
        row = {"participant": int(subject), "samples": int(mask.sum())}
        scores = []

        for name, y_pred in predictions.items():
            score = macro_f1(y_true[mask], y_pred[mask])
            scores.append(score)
            row[f"{name} macro_f1"] = score
            row[f"{name} accuracy"] = float(
                np.mean(y_true[mask] == y_pred[mask])
            )
            row[f"{name} worst confusion"] = worst_confusion(
                y_true[mask], y_pred[mask]
            )

        row["mean macro_f1"] = float(np.mean(scores))

        if X is not None:
            row["nearest_centroid_error"] = nearest_centroid_error(
                X_train, y_train, X[mask], y_true[mask]
            )

        rows.append(row)

    return sorted(rows, key=lambda r: r["mean macro_f1"])


def participant_activity_recall(y_true, y_pred, subjects):
    """Recall of every activity for every participant (rows = people)."""

    people = np.unique(subjects)
    recall = np.full((len(people), len(LABELS)), np.nan)

    for i, subject in enumerate(people):
        for j, label in enumerate(LABELS):
            mask = (subjects == subject) & (y_true == label)
            if mask.any():
                recall[i, j] = np.mean(y_pred[mask] == label)

    return people, recall


# ----------------------------------------------------------------------
# Why are some activities hard?
# ----------------------------------------------------------------------

def class_separation(X, y):
    """How far apart each pair of activities is in the scaled features.

    separation = distance between the two class means divided by the
    average distance of a sample from its own class mean. Small values
    mean the two activities overlap, so they are harder to tell apart.
    """

    centroids = {label: X[y == label].mean(axis=0) for label in LABELS}
    spread = {
        label: float(np.mean(np.linalg.norm(
            X[y == label] - centroids[label], axis=1
        )))
        for label in LABELS
    }
    rows = []

    for a, b in combinations(LABELS, 2):
        gap = float(np.linalg.norm(centroids[a] - centroids[b]))
        rows.append({
            "pair": f"{activity_name(a)} / {activity_name(b)}",
            "same_group": activity_group(a) == activity_group(b),
            "centroid_distance": gap,
            "separation": gap / ((spread[a] + spread[b]) / 2),
        })

    return sorted(rows, key=lambda r: r["separation"])


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------

def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusions(matrices, split, path):
    """Row-normalized confusion matrices of all models side by side."""

    plt = _pyplot()
    names = list(matrices)
    labels = list(ACTIVITY_LABELS.values())
    figure, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 5.8))
    axes = np.atleast_1d(axes)

    for axis, name in zip(axes, names):
        counts = np.asarray(matrices[name])
        rates = normalized_confusion(counts)
        axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)

        for i in range(len(labels)):
            for j in range(len(labels)):
                axis.text(
                    j, i, f"{rates[i, j]:.2f}\n({counts[i, j]})",
                    ha="center", va="center", fontsize=7,
                    color="white" if rates[i, j] > 0.5 else "black",
                )

        axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        axis.set_xlabel("Predicted activity")
        axis.set_title(name)

    axes[0].set_ylabel("True activity")
    figure.suptitle(f"Confusion matrices, share of each true class ({split})")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_participants(table, model_names, split, path):
    """Macro-F1 of every participant for every model."""

    plt = _pyplot()
    rows = sorted(table, key=lambda r: r["participant"])
    people = [str(r["participant"]) for r in rows]
    x = np.arange(len(people))
    width = 0.8 / len(model_names)

    figure, axis = plt.subplots(figsize=(max(7, 1.1 * len(people)), 4.8))

    for i, name in enumerate(model_names):
        axis.bar(x + (i - (len(model_names) - 1) / 2) * width,
                 [r[f"{name} macro_f1"] for r in rows], width, label=name)

    axis.set_xticks(x, people)
    axis.set_xlabel("Participant")
    axis.set_ylabel("Macro-F1")
    lowest = min(r[f"{n} macro_f1"] for r in rows for n in model_names)
    axis.set_ylim(max(0.0, lowest - 0.1), 1.0)
    axis.set_title(f"Macro-F1 for each participant ({split})")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_participant_activity(recalls, people, split, path):
    """Heat maps of activity recall for each participant and model."""

    plt = _pyplot()
    names = list(recalls)
    labels = list(ACTIVITY_LABELS.values())
    figure, axes = plt.subplots(
        1, len(names), figsize=(5.5 * len(names), 0.45 * len(people) + 2.5)
    )
    axes = np.atleast_1d(axes)

    for axis, name in zip(axes, names):
        recall = recalls[name]
        image = axis.imshow(recall, cmap="RdYlGn", vmin=0, vmax=1,
                            aspect="auto")

        for i in range(recall.shape[0]):
            for j in range(recall.shape[1]):
                if not np.isnan(recall[i, j]):
                    axis.text(j, i, f"{recall[i, j]:.2f}", ha="center",
                              va="center", fontsize=7)

        axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        axis.set_yticks(range(len(people)), [str(p) for p in people])
        axis.set_title(name)

    axes[0].set_ylabel("Participant")
    figure.colorbar(image, ax=axes.tolist(), shrink=0.8, label="Recall")
    figure.suptitle(f"Recall of each activity by participant ({split})")
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_static_overlap(X_train, y_train, X, y, wrong_count, n_models,
                        split, path):
    """Sitting and standing projected onto two PCA directions.

    PCA is fitted on training Sitting/Standing samples only. Points that
    every model misclassifies are circled.
    """

    plt = _pyplot()
    pair = (4, 5)
    train_mask = np.isin(y_train, pair)
    pca = NumpyPCA(2).fit(X_train[train_mask])

    mask = np.isin(y, pair)
    points = pca.transform(X[mask])
    labels = y[mask]
    all_wrong = wrong_count[mask] == n_models

    figure, axis = plt.subplots(figsize=(7, 5.5))

    for label, color in zip(pair, ("tab:blue", "tab:orange")):
        chosen = labels == label
        axis.scatter(points[chosen, 0], points[chosen, 1], s=10, alpha=0.5,
                     color=color, label=activity_name(label))

    axis.scatter(points[all_wrong, 0], points[all_wrong, 1], s=40,
                 facecolors="none", edgecolors="black", linewidths=0.8,
                 label=f"Wrong for all {n_models} models")

    variance = pca.explained_variance_ratio_ * 100
    axis.set_xlabel(f"PC1 ({variance[0]:.1f}% of sit/stand variance)")
    axis.set_ylabel(f"PC2 ({variance[1]:.1f}%)")
    axis.set_title(f"Sitting vs standing overlap ({split})")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------

def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _percent(value):
    return f"{100 * value:.1f}%"


def summary_markdown(split, results, shared, participants, separation,
                     model_names):
    """Short, automatically generated summary of the main findings."""

    lines = [f"# Error analysis summary ({split})", ""]

    lines += ["## Models", "",
              "| Model | Macro-F1 | Accuracy | Errors | Within static "
              "| Within dynamic | Between groups |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name in model_names:
        r = results[name]
        g = r["error_groups"]
        lines.append(
            f"| {name} | {r['macro_f1']:.3f} | {r['accuracy']:.3f} "
            f"| {g['total_errors']} | {g['within_static']} "
            f"| {g['within_dynamic']} | {g['between_groups']} |"
        )

    lines += ["", "## Most common confusions", ""]
    for name in model_names:
        top = ", ".join(
            f"{c['true']} -> {c['predicted']} {c['count']} "
            f"({_percent(c['share_of_true_class'])})"
            for c in results[name]["top_confusions"][:3]
        )
        lines.append(f"- **{name}**: {top}")

    lines += ["", "## Activity F1 by model", "",
              "| Activity | " + " | ".join(model_names) + " |",
              "|---|" + "---:|" * len(model_names)]
    for i, label in enumerate(LABELS):
        cells = " | ".join(
            f"{results[n]['per_class'][i]['f1']:.3f}" for n in model_names
        )
        lines.append(f"| {activity_name(label)} | {cells} |")

    n = len(model_names)
    lines += ["", "## Errors shared by all models", "",
              f"| Activity | Samples | Wrong for no model "
              f"| Wrong for all {n} |",
              "|---|---:|---:|---:|"]
    for row in shared:
        lines.append(
            f"| {row['activity']} | {row['samples']} "
            f"| {row['wrong_for_0_models']} | {row[f'wrong_for_{n}_models']} |"
        )

    lines += ["", "## Participants (hardest first)", "",
              "| Participant | Samples | "
              + " | ".join(f"{m} F1" for m in model_names)
              + " | Nearest-centroid error |",
              "|---:|---:|" + "---:|" * (n + 1)]
    for row in participants:
        cells = " | ".join(f"{row[f'{m} macro_f1']:.3f}" for m in model_names)
        lines.append(
            f"| {row['participant']} | {row['samples']} | {cells} "
            f"| {_percent(row['nearest_centroid_error'])} |"
        )

    lines += ["", "## Least separated activity pairs (training data)", "",
              "| Pair | Same group | Separation |", "|---|---|---:|"]
    for row in separation[:5]:
        lines.append(
            f"| {row['pair']} | {'yes' if row['same_group'] else 'no'} "
            f"| {row['separation']:.2f} |"
        )

    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true",
                        help="analyze the reserved test set")
    parser.add_argument("--data-dir", type=Path, default=DATASET_PATH)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    split = "test" if args.test else "validation"
    args.out.mkdir(parents=True, exist_ok=True)

    data = prepare_model_training_data(dataset_path=args.data_dir)
    X_train, y_train = data["X_train"], data["y_train"]

    builders, missing = load_builders()
    if missing:
        print("Not added yet, left out of the analysis:", ", ".join(missing))

    models = {}
    for name, builder in builders.items():
        print(f"Selecting and fitting {name} ...")
        models[name] = builder(data).fit(X_train, y_train)

    if args.test:
        test = prepare_model_test_data(data, dataset_path=args.data_dir)
        X, y, subjects = test["X_test"], test["y_test"], test["subjects_test"]
    else:
        X, y, subjects = data["X_val"], data["y_val"], data["subjects_val"]

    model_names = list(models)
    predictions = {name: models[name].predict(X) for name in model_names}

    results = {}
    for name in model_names:
        matrix = confusion_matrix(y, predictions[name], labels=LABELS)
        results[name] = {
            "parameters": {
                k: str(v) for k, v in models[name].get_params().items()
            },
            "macro_f1": macro_f1(y, predictions[name]),
            "accuracy": float(np.mean(y == predictions[name])),
            "confusion_matrix": matrix.tolist(),
            "per_class": per_class_scores(y, predictions[name]),
            "top_confusions": top_confusions(matrix),
            "error_groups": error_groups(y, predictions[name]),
        }

    shared, wrong_count = shared_errors(y, predictions)
    participants = participant_table(
        y, predictions, subjects, X=X, X_train=X_train, y_train=y_train
    )
    separation = class_separation(X_train, y_train)

    # CSV tables for the report
    write_csv(args.out / f"error_per_class_{split}.csv", [
        {"model": name, **row}
        for name in model_names for row in results[name]["per_class"]
    ])
    write_csv(args.out / f"error_top_confusions_{split}.csv", [
        {"model": name, **row}
        for name in model_names for row in results[name]["top_confusions"]
    ])
    write_csv(args.out / f"error_groups_{split}.csv", [
        {"model": name, **results[name]["error_groups"]}
        for name in model_names
    ])
    write_csv(args.out / f"error_shared_{split}.csv", shared)
    write_csv(args.out / f"error_participants_{split}.csv", participants)
    write_csv(args.out / "error_class_separation.csv", separation)

    # Figures
    plot_confusions(
        {n: results[n]["confusion_matrix"] for n in model_names},
        split, args.out / f"error_confusion_{split}.png",
    )
    plot_participants(participants, model_names, split,
                      args.out / f"error_participants_{split}.png")

    recalls = {}
    for name in model_names:
        people, recalls[name] = participant_activity_recall(
            y, predictions[name], subjects
        )
    plot_participant_activity(
        recalls, people, split,
        args.out / f"error_participant_activity_{split}.png",
    )
    plot_static_overlap(
        X_train, y_train, X, y, wrong_count, len(model_names), split,
        args.out / f"error_sit_stand_{split}.png",
    )

    report = {
        "split": split,
        "models": results,
        "shared_errors": shared,
        "participants": participants,
        "class_separation": separation,
    }
    (args.out / f"error_analysis_{split}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    summary = summary_markdown(split, results, shared, participants,
                               separation, model_names)
    (args.out / f"error_analysis_{split}.md").write_text(
        summary, encoding="utf-8"
    )

    print()
    print(summary)


if __name__ == "__main__":
    main()
