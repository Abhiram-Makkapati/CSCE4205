import numpy as np
import pytest

from src.data_split import prepare_training_data
from src.preprocessing import (
    scale_training_data,
    prepare_scaled_training_data,
    prepare_scaled_test_data,
)


@pytest.fixture(scope="module")
def raw_data():
    return prepare_training_data()


@pytest.fixture(scope="module")
def scaled_data(raw_data):
    return scale_training_data(raw_data)


def test_training_shape(scaled_data):
    assert scaled_data["X_train"].shape == (5409, 561)


def test_validation_shape(scaled_data):
    assert scaled_data["X_val"].shape == (1943, 561)


def test_training_mean(scaled_data):
    np.testing.assert_allclose(
        scaled_data["X_train"].mean(axis=0),
        np.zeros(561),
        atol=1e-10,
    )


def test_training_standard_deviation(scaled_data):
    scaler = scaled_data["scaler"]
    expected = np.sqrt(scaler.var_) / scaler.scale_

    np.testing.assert_allclose(
        scaled_data["X_train"].std(axis=0),
        expected,
        atol=1e-10,
    )


def test_scaler_fitted_only_on_training(raw_data, scaled_data):
    scaler = scaled_data["scaler"]

    assert scaler.n_samples_seen_ == len(raw_data["X_train"])

    np.testing.assert_allclose(
        scaler.mean_,
        raw_data["X_train"].mean(axis=0),
    )


def test_validation_uses_training_scaler(raw_data, scaled_data):
    scaler = scaled_data["scaler"]

    expected = (
        raw_data["X_val"] - scaler.mean_
    ) / scaler.scale_

    np.testing.assert_allclose(
        scaled_data["X_val"],
        expected,
    )


def test_labels_and_subjects_unchanged(raw_data, scaled_data):
    for key in (
        "y_train",
        "y_val",
        "subjects_train",
        "subjects_val",
        "train_indices",
        "val_indices",
    ):
        np.testing.assert_array_equal(
            raw_data[key],
            scaled_data[key],
        )


def test_no_invalid_values(scaled_data):
    assert np.isfinite(scaled_data["X_train"]).all()
    assert np.isfinite(scaled_data["X_val"]).all()


def test_constant_features():
    data = {
        "X_train": np.array([
            [1.0, 5.0],
            [2.0, 5.0],
            [3.0, 5.0],
        ]),
        "X_val": np.array([[4.0, 5.0]]),
    }

    result = scale_training_data(data)

    assert np.isfinite(result["X_train"]).all()
    assert np.isfinite(result["X_val"]).all()

    np.testing.assert_allclose(
        result["X_train"][:, 1],
        0,
    )


def test_raw_data_unchanged(raw_data):
    original_train = raw_data["X_train"].copy()
    original_val = raw_data["X_val"].copy()

    scale_training_data(raw_data)

    np.testing.assert_array_equal(
        raw_data["X_train"],
        original_train,
    )

    np.testing.assert_array_equal(
        raw_data["X_val"],
        original_val,
    )


def test_preprocessing_does_not_load_test_data(monkeypatch):
    def blocked_loader(*args, **kwargs):
        pytest.fail("Test data should not be loaded during training.")

    monkeypatch.setattr(
        "src.preprocessing.prepare_test_data",
        blocked_loader,
    )

    prepare_scaled_training_data()


def test_test_data_uses_existing_scaler(monkeypatch):
    data = {
        "X_train": np.array([
            [1.0, 10.0],
            [3.0, 20.0],
            [5.0, 30.0],
        ]),
        "X_val": np.array([[7.0, 40.0]]),
    }

    result = scale_training_data(data)
    scaler = result["scaler"]

    original_mean = scaler.mean_.copy()
    original_scale = scaler.scale_.copy()

    fake_test = np.array([[100.0, 200.0]])

    def fake_loader(dataset_path):
        return {
            "X_test": fake_test.copy(),
            "y_test": np.array([1]),
            "subjects_test": np.array([2]),
        }

    monkeypatch.setattr(
        "src.preprocessing.prepare_test_data",
        fake_loader,
    )

    transformed = prepare_scaled_test_data(scaler)

    expected = (
        fake_test - original_mean
    ) / original_scale

    np.testing.assert_allclose(
        transformed["X_test"],
        expected,
    )

    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean,
    )

    np.testing.assert_array_equal(
        scaler.scale_,
        original_scale,
    )
