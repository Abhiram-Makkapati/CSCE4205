import numpy as np
import pytest

from src.data_split import prepare_training_data
from src.pipeline import (
    prepare_model_training_data,
    prepare_model_test_data,
    transform_features,
)


@pytest.fixture(scope="module")
def raw_data():
    return prepare_training_data()


@pytest.mark.parametrize(
    "n_components",
    [None, 20, 50, 100, 200],
)
def test_pipeline_configurations(
    raw_data,
    n_components,
    monkeypatch,
):
    def blocked_test_loader(*args, **kwargs):
        pytest.fail("Test data loaded during training.")

    monkeypatch.setattr(
        "src.pipeline.prepare_test_data",
        blocked_test_loader,
    )

    data = prepare_model_training_data(n_components)

    expected_features = (
        561 if n_components is None else n_components
    )

    assert data["X_train"].shape == (
        5409, expected_features
    )

    assert data["X_val"].shape == (
        1943, expected_features
    )

    assert data["n_features"] == expected_features

    assert np.isfinite(data["X_train"]).all()
    assert np.isfinite(data["X_val"]).all()

    assert data["scaler"].n_samples_seen_ == 5409

    for key in (
        "y_train",
        "y_val",
        "subjects_train",
        "subjects_val",
    ):
        np.testing.assert_array_equal(
            data[key],
            raw_data[key],
        )

    expected_val = transform_features(
        raw_data["X_val"],
        data,
    )

    np.testing.assert_allclose(
        data["X_val"],
        expected_val,
        atol=1e-10,
    )

    if n_components is None:
        assert data["pca"] is None
        assert data["explained_variance"] == 1.0
    else:
        assert data["pca"] is not None
        assert 0 < data["explained_variance"] <= 1.0 + 1e-12


@pytest.mark.parametrize("n_components", [None, 20])
def test_final_test_transformation(
    raw_data,
    n_components,
    monkeypatch,
):
    data = prepare_model_training_data(n_components)

    original_mean = data["scaler"].mean_.copy()
    original_scale = data["scaler"].scale_.copy()

    pca = data["pca"]

    if pca is not None:
        original_components = pca.components_.copy()
        original_pca_mean = pca.mean_.copy()

    fake_features = raw_data["X_val"][:10].copy()

    def fake_test_loader(dataset_path):
        return {
            "X_test": fake_features.copy(),
            "y_test": np.ones(10, dtype=int),
            "subjects_test": np.full(10, 2),
        }

    monkeypatch.setattr(
        "src.pipeline.prepare_test_data",
        fake_test_loader,
    )

    result = prepare_model_test_data(data)

    expected = (
        fake_features - original_mean
    ) / original_scale

    if pca is not None:
        expected = (
            expected - original_pca_mean
        ) @ original_components.T

        np.testing.assert_array_equal(
            pca.components_,
            original_components,
        )

        np.testing.assert_array_equal(
            pca.mean_,
            original_pca_mean,
        )

    np.testing.assert_allclose(
        result["X_test"],
        expected,
        atol=1e-10,
    )

    np.testing.assert_array_equal(
        data["scaler"].mean_,
        original_mean,
    )

    np.testing.assert_array_equal(
        data["scaler"].scale_,
        original_scale,
    )

    np.testing.assert_array_equal(
        result["subjects_test"],
        np.full(10, 2),
    )


def test_reject_overlapping_participants(monkeypatch):
    data = prepare_model_training_data()

    subject = data["subjects_train"][0]

    def fake_test_loader(dataset_path):
        return {
            "X_test": np.zeros((1, 561)),
            "y_test": np.array([1]),
            "subjects_test": np.array([subject]),
        }

    monkeypatch.setattr(
        "src.pipeline.prepare_test_data",
        fake_test_loader,
    )

    with pytest.raises(ValueError, match="overlap"):
        prepare_model_test_data(data)
