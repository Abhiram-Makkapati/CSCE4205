import numpy as np
import pytest

from sklearn.svm import SVC

import src.svm as svm
from src.evaluation import LABELS


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(4205)

    centers = rng.normal(
        scale=4.0,
        size=(len(LABELS), 4),
    )

    X_train = np.vstack([
        centers[i] + rng.normal(
            scale=0.15,
            size=(6, 4),
        )
        for i in range(len(LABELS))
    ])

    X_val = np.vstack([
        centers[i] + rng.normal(
            scale=0.15,
            size=(2, 4),
        )
        for i in range(len(LABELS))
    ])

    return {
        "X_train": X_train,
        "y_train": np.repeat(LABELS, 6),
        "X_val": X_val,
        "y_val": np.repeat(LABELS, 2),
    }


def test_make_svm():
    model = svm.make_svm(C=10.0, gamma=0.01)

    assert isinstance(model, SVC)
    assert model.kernel == "rbf"
    assert model.C == 10.0
    assert model.gamma == 0.01


def test_search_parameters(synthetic_data):
    grid = {
        "C": [1.0, 10.0],
        "gamma": ["scale"],
    }

    results = svm.search_parameters(
        synthetic_data,
        grid=grid,
    )

    assert len(results) == 2

    scores = [row["val_macro_f1"] for row in results]

    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_best_parameters():
    results = [
        {
            "C": 10.0,
            "gamma": 0.01,
            "val_macro_f1": 0.95,
        },
        {
            "C": 1.0,
            "gamma": "scale",
            "val_macro_f1": 0.85,
        },
    ]

    assert svm.best_parameters(results) == {
        "C": 10.0,
        "gamma": 0.01,
    }


def test_best_parameters_empty_results():
    with pytest.raises(ValueError):
        svm.best_parameters([])


def test_build_model_returns_unfitted_svm(monkeypatch):
    selected = {
        "C": 10.0,
        "gamma": 0.01,
        "val_macro_f1": 0.95,
    }

    monkeypatch.setattr(
        svm,
        "search_parameters",
        lambda data: [selected],
    )

    model = svm.build_model({})

    assert isinstance(model, SVC)
    assert model.kernel == "rbf"
    assert model.C == 10.0
    assert model.gamma == 0.01
    assert not hasattr(model, "support_vectors_")
