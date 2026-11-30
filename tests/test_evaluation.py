import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from src.compare import load_builders
from src.evaluation import (
    evaluate, fit_with_timing, macro_f1, participant_scores,
)
from src.random_forest import best_parameters, search_parameters


def six_class_data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile(np.arange(1, 7), n // 6)
    X = rng.normal(size=(n, 8)) + y[:, None]
    return X, y


def test_macro_f1_counts_missing_classes():
    y = np.arange(1, 7)
    assert macro_f1(y, y) == 1.0
    assert macro_f1(y, np.ones(6, dtype=int)) == pytest.approx((2 / 7) / 6)


def test_participant_scores_are_separate():
    y = np.array([1, 2, 1, 2])
    predictions = np.array([1, 2, 2, 1])
    rows = participant_scores(y, predictions, np.array([7, 7, 9, 9]))
    assert [r["participant"] for r in rows] == [7, 9]
    assert [r["accuracy"] for r in rows] == [1.0, 0.0]


def test_evaluate_shapes_and_totals():
    X, y = six_class_data()
    subjects = np.repeat([1, 2], 60)
    model, seconds = fit_with_timing(DummyClassifier(), X, y)
    result = evaluate(model, X, y, subjects)
    assert seconds >= 0
    assert np.array(result["confusion_matrix"]).shape == (6, 6)
    assert np.sum(result["confusion_matrix"]) == len(y)
    assert len(result["per_participant"]) == 2


def test_search_sorts_by_validation_score():
    X_train, y_train = six_class_data(seed=1)
    X_val, y_val = six_class_data(seed=2)
    data = dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    results = search_parameters(
        data, grid={"n_estimators": [5, 10], "max_depth": [1, None]}
    )
    scores = [r["val_macro_f1"] for r in results]
    assert len(results) == 4
    assert scores == sorted(scores, reverse=True)
    assert "val_macro_f1" not in best_parameters(results)


def test_missing_model_is_reported():
    builders, missing = load_builders({
        "Random Forest": "src.random_forest",
        "Other": "src.does_not_exist",
    })
    assert list(builders) == ["Random Forest"]
    assert missing == ["Other"]
