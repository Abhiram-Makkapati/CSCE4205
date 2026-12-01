import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

import src.knn as knn
from src.compare import load_builders
from src.evaluation import LABELS


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(4205)
    centers = rng.normal(scale=4.0, size=(len(LABELS), 4))

    def sample(per_class):
        return np.vstack([
            centers[i] + rng.normal(scale=0.3, size=(per_class, 4))
            for i in range(len(LABELS))
        ])

    return {
        "X_train": sample(10),
        "y_train": np.repeat(LABELS, 10),
        "X_val": sample(4),
        "y_val": np.repeat(LABELS, 4),
    }


def test_make_knn():
    model = knn.make_knn(n_neighbors=7, weights="distance", metric="manhattan")

    assert isinstance(model, KNeighborsClassifier)
    assert model.n_neighbors == 7
    assert model.weights == "distance"
    assert model.metric == "manhattan"
    assert model.n_jobs == 1


def test_grid_uses_odd_k_only():
    assert all(k % 2 == 1 for k in knn.PARAMETER_GRID["n_neighbors"])


def test_search_tries_every_combination_and_sorts(synthetic_data):
    grid = {
        "metric": ["euclidean", "cosine"],
        "weights": ["uniform"],
        "n_neighbors": [1, 3, 5],
    }

    results = knn.search_parameters(synthetic_data, grid=grid)
    scores = [row["val_macro_f1"] for row in results]

    assert len(results) == 6
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)
    # Well separated clusters should be recognized almost perfectly
    assert scores[0] > 0.9


def test_search_tie_keeps_simpler_setting():
    # Identical training and validation data: every k = 1 setting is
    # perfect, so the first one listed in the grid must win.
    X = np.repeat(np.arange(len(LABELS), dtype=float)[:, None] * 10, 3, axis=0)
    y = np.repeat(LABELS, 3)
    data = dict(X_train=X, y_train=y, X_val=X, y_val=y)

    results = knn.search_parameters(data, grid={
        "metric": ["euclidean", "manhattan"],
        "weights": ["uniform"],
        "n_neighbors": [1],
    })

    assert results[0]["metric"] == "euclidean"


def test_best_parameters():
    results = [
        {"metric": "manhattan", "weights": "distance", "n_neighbors": 9,
         "val_macro_f1": 0.86},
        {"metric": "euclidean", "weights": "uniform", "n_neighbors": 5,
         "val_macro_f1": 0.80},
    ]

    assert knn.best_parameters(results) == {
        "metric": "manhattan", "weights": "distance", "n_neighbors": 9,
    }


def test_best_parameters_empty_results():
    with pytest.raises(ValueError):
        knn.best_parameters([])


def test_build_model_returns_unfitted_knn(monkeypatch):
    selected = {"metric": "cosine", "weights": "uniform", "n_neighbors": 11,
                "val_macro_f1": 0.9}
    monkeypatch.setattr(knn, "search_parameters", lambda data: [selected])

    model = knn.build_model({})

    assert isinstance(model, KNeighborsClassifier)
    assert model.n_neighbors == 11
    assert model.metric == "cosine"
    assert not hasattr(model, "classes_")


def test_compare_finds_knn():
    builders, missing = load_builders()

    assert "KNN" in builders
    assert "KNN" not in missing


def test_validation_curve_plot(tmp_path, synthetic_data):
    grid = {"metric": ["euclidean"], "weights": ["uniform", "distance"],
            "n_neighbors": [1, 3]}
    path = tmp_path / "curve.png"

    knn.plot_validation_curve(
        knn.search_parameters(synthetic_data, grid=grid), path
    )

    assert path.is_file() and path.stat().st_size > 0
