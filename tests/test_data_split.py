import numpy as np
import pytest

from src.data_loader import load_split
from src.data_split import (
    prepare_training_data,
    prepare_test_data,
    split_training_data,
)


@pytest.fixture(scope="module")
def training_data():
    return prepare_training_data()


@pytest.fixture(scope="module")
def testing_data():
    return prepare_test_data()


def test_training_participant_count(training_data):
    subjects = training_data["subjects_train"]

    assert len(np.unique(subjects)) == 16


def test_validation_participant_count(training_data):
    subjects = training_data["subjects_val"]

    assert len(np.unique(subjects)) == 5


def test_testing_participant_count(testing_data):
    subjects = testing_data["subjects_test"]

    assert len(np.unique(subjects)) == 9


def test_train_validation_overlap(training_data):
    overlap = np.intersect1d(
        training_data["subjects_train"],
        training_data["subjects_val"],
    )

    assert overlap.size == 0


def test_train_test_overlap(training_data, testing_data):
    overlap = np.intersect1d(
        training_data["subjects_train"],
        testing_data["subjects_test"],
    )

    assert overlap.size == 0


def test_validation_test_overlap(training_data, testing_data):
    overlap = np.intersect1d(
        training_data["subjects_val"],
        testing_data["subjects_test"],
    )

    assert overlap.size == 0


def test_total_training_samples(training_data):
    total = (
        len(training_data["X_train"])
        + len(training_data["X_val"])
    )

    assert total == 7352


def test_original_test_size(testing_data):
    assert testing_data["X_test"].shape == (2947, 561)


def test_feature_dimensions(training_data):
    assert training_data["X_train"].shape[1] == 561
    assert training_data["X_val"].shape[1] == 561


def test_all_activity_classes(training_data):
    expected = {1, 2, 3, 4, 5, 6}

    assert set(training_data["y_train"]) == expected
    assert set(training_data["y_val"]) == expected


def test_reproducible_split(training_data):
    second_split = prepare_training_data()

    np.testing.assert_array_equal(
        training_data["train_indices"],
        second_split["train_indices"],
    )

    np.testing.assert_array_equal(
        training_data["val_indices"],
        second_split["val_indices"],
    )


def test_no_duplicate_or_missing_samples(training_data):
    indices = np.concatenate([
        training_data["train_indices"],
        training_data["val_indices"],
    ])

    np.testing.assert_array_equal(
        np.sort(indices),
        np.arange(7352),
    )


def test_original_test_set_unchanged(testing_data):
    X, y, subjects = load_split("test")

    np.testing.assert_array_equal(testing_data["X_test"], X)
    np.testing.assert_array_equal(testing_data["y_test"], y)

    np.testing.assert_array_equal(
        testing_data["subjects_test"],
        subjects,
    )


def test_invalid_input():
    X = np.zeros((10, 561))
    y = np.ones(9)
    subjects = np.ones(10)

    with pytest.raises(ValueError):
        split_training_data(X, y, subjects)


def test_training_does_not_load_test_data(monkeypatch):
    original_loader = load_split

    def checked_loader(split, dataset_path):
        assert split == "train"
        return original_loader(split, dataset_path)

    monkeypatch.setattr(
        "src.data_split.load_split",
        checked_loader,
    )

    prepare_training_data()
