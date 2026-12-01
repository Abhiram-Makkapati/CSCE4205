import numpy as np
import pytest

from src import error_analysis as ea
from src.evaluation import LABELS


# 6 activities x 4 samples, two participants with 12 samples each
Y = np.repeat(LABELS, 4)
SUBJECTS = np.tile(np.repeat([1, 2], 2), len(LABELS))


def with_mistakes(changes):
    """Copy of Y with some positions changed to another label."""

    predictions = Y.copy()
    for index, label in changes.items():
        predictions[index] = label
    return predictions


def test_activity_groups():
    assert [ea.activity_group(label) for label in LABELS] == [
        "Dynamic", "Dynamic", "Dynamic", "Static", "Static", "Static",
    ]


def test_normalized_confusion_rows_sum_to_one():
    matrix = np.array([[3, 1], [0, 0]])
    rates = ea.normalized_confusion(matrix)

    np.testing.assert_allclose(rates[0], [0.75, 0.25])
    # An empty row stays zero instead of dividing by zero
    np.testing.assert_array_equal(rates[1], [0, 0])


def test_top_confusions_ignores_diagonal_and_sorts():
    matrix = np.diag([10] * 6)
    matrix[3, 4] = 7   # Sitting -> Standing
    matrix[2, 1] = 2   # Walking Downstairs -> Walking Upstairs

    top = ea.top_confusions(matrix, k=5)

    assert len(top) == 2
    assert (top[0]["true"], top[0]["predicted"]) == ("Sitting", "Standing")
    assert top[0]["count"] == 7
    assert top[0]["share_of_true_class"] == pytest.approx(7 / 17)
    assert top[1]["count"] == 2


def test_error_groups():
    # index 12 is Sitting, 0 is Walking, 8 is Walking Downstairs
    predictions = with_mistakes({12: 5, 0: 2, 8: 6})
    groups = ea.error_groups(Y, predictions)

    assert groups == {
        "within_dynamic": 1, "within_static": 1,
        "between_groups": 1, "total_errors": 3,
    }


def test_per_class_scores():
    rows = ea.per_class_scores(Y, Y)

    assert [r["activity"] for r in rows][0] == "Walking"
    assert all(r["f1"] == 1.0 and r["support"] == 4 for r in rows)


def test_shared_errors_counts_models_per_sample():
    predictions = {
        "A": with_mistakes({12: 5, 13: 5}),
        "B": with_mistakes({12: 5}),
    }

    rows, wrong_count = ea.shared_errors(Y, predictions)
    sitting = next(r for r in rows if r["activity"] == "Sitting")

    assert wrong_count[12] == 2 and wrong_count[13] == 1
    assert sitting["wrong_for_2_models"] == 1
    assert sitting["wrong_for_1_models"] == 1
    assert sitting["wrong_for_0_models"] == 2
    assert sum(r["samples"] for r in rows) == len(Y)


def test_participant_table_is_sorted_hardest_first():
    # Participant 2 owns indexes 2, 3 of each activity
    predictions = {"A": with_mistakes({2: 2, 3: 2, 6: 3})}

    rows = ea.participant_table(Y, predictions, SUBJECTS)

    assert [r["participant"] for r in rows] == [2, 1]
    assert rows[1]["A macro_f1"] == 1.0
    assert rows[1]["A worst confusion"] == "none"
    assert rows[0]["A worst confusion"].startswith("Walking -> Walking Upstairs")


def test_participant_activity_recall():
    predictions = with_mistakes({2: 2})   # participant 2, one Walking sample

    people, recall = ea.participant_activity_recall(Y, predictions, SUBJECTS)

    assert people.tolist() == [1, 2]
    assert recall[0, 0] == 1.0
    assert recall[1, 0] == 0.5


def test_nearest_centroid_error():
    X_train = np.repeat(np.arange(6.0)[:, None], 2, axis=0) * 10
    y_train = np.repeat(LABELS, 2)

    # Samples sit on their own centroid except the last one
    X = np.arange(6.0)[:, None] * 10
    X[-1] = 0.0
    y = np.array(LABELS)

    assert ea.nearest_centroid_error(X_train, y_train, X, y) == pytest.approx(1 / 6)


def test_class_separation_finds_the_closest_pair():
    rng = np.random.default_rng(0)
    centers = np.zeros((6, 3))
    centers[:, 0] = [0, 10, 20, 30, 31, 50]   # Sitting and Standing close
    X = np.vstack([c + rng.normal(size=(20, 3)) for c in centers])
    y = np.repeat(LABELS, 20)

    rows = ea.class_separation(X, y)

    assert len(rows) == 15
    assert rows[0]["pair"] == "Sitting / Standing"
    assert rows[0]["same_group"]
    assert rows[0]["separation"] < rows[-1]["separation"]


def test_plots_and_summary(tmp_path):
    rng = np.random.default_rng(1)
    X_train = rng.normal(size=(60, 5)) + np.repeat(LABELS, 10)[:, None]
    y_train = np.repeat(LABELS, 10)
    X = rng.normal(size=(len(Y), 5)) + Y[:, None]

    predictions = {"A": with_mistakes({12: 5}), "B": Y.copy()}
    matrices = {
        name: ea.confusion_matrix(Y, p, labels=LABELS)
        for name, p in predictions.items()
    }
    results = {
        name: {
            "macro_f1": ea.macro_f1(Y, p),
            "accuracy": float(np.mean(Y == p)),
            "per_class": ea.per_class_scores(Y, p),
            "top_confusions": ea.top_confusions(matrices[name]),
            "error_groups": ea.error_groups(Y, p),
        }
        for name, p in predictions.items()
    }
    shared, wrong_count = ea.shared_errors(Y, predictions)
    participants = ea.participant_table(
        Y, predictions, SUBJECTS, X=X, X_train=X_train, y_train=y_train
    )

    ea.plot_confusions(matrices, "test", tmp_path / "c.png")
    ea.plot_participants(participants, list(predictions), "test",
                         tmp_path / "p.png")
    recalls = {}
    for name, p in predictions.items():
        people, recalls[name] = ea.participant_activity_recall(Y, p, SUBJECTS)
    ea.plot_participant_activity(recalls, people, "test", tmp_path / "r.png")
    ea.plot_static_overlap(X_train, y_train, X, Y, wrong_count, 2, "test",
                           tmp_path / "s.png")

    for name in ("c.png", "p.png", "r.png", "s.png"):
        assert (tmp_path / name).stat().st_size > 0

    text = ea.summary_markdown("test", results, shared, participants,
                               ea.class_separation(X_train, y_train),
                               list(predictions))
    assert "Sitting -> Standing" in text
    assert "| 1 |" in text or "| 2 |" in text
