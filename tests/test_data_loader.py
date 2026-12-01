import numpy as np
import pytest

from src.data_loader import (
    ACTIVITY_LABELS,
    load_dataset,
    load_split,
)


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


def test_training_shape(dataset):
    assert dataset["X_train"].shape == (7352, 561)
    assert dataset["y_train"].shape == (7352,)
    assert dataset["subjects_train"].shape == (7352,)


def test_testing_shape(dataset):
    assert dataset["X_test"].shape == (2947, 561)
    assert dataset["y_test"].shape == (2947,)
    assert dataset["subjects_test"].shape == (2947,)


def test_total_samples(dataset):
    total = len(dataset["X_train"]) + len(dataset["X_test"])
    assert total == 10299


def test_participant_counts(dataset):
    train_subjects = np.unique(dataset["subjects_train"])
    test_subjects = np.unique(dataset["subjects_test"])

    assert len(train_subjects) == 21
    assert len(test_subjects) == 9


def test_no_participant_overlap(dataset):
    train_subjects = dataset["subjects_train"]
    test_subjects = dataset["subjects_test"]

    assert np.intersect1d(train_subjects, test_subjects).size == 0


def test_activity_labels(dataset):
    expected = set(ACTIVITY_LABELS)

    assert set(dataset["y_train"]) == expected
    assert set(dataset["y_test"]) == expected


def test_valid_feature_values(dataset):
    assert np.isfinite(dataset["X_train"]).all()
    assert np.isfinite(dataset["X_test"]).all()


def test_feature_names(dataset):
    assert len(dataset["feature_names"]) == 561


def test_invalid_split():
    with pytest.raises(ValueError):
        load_split("invalid")


def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split("train", tmp_path)


def test_invalid_activity_label(tmp_path):
    train_path = tmp_path / "train"
    train_path.mkdir()

    np.savetxt(train_path / "X_train.txt", np.zeros((1, 561)))
    np.savetxt(train_path / "y_train.txt", [99], fmt="%d")
    np.savetxt(train_path / "subject_train.txt", [1], fmt="%d")

    with pytest.raises(ValueError, match="activity labels"):
        load_split("train", tmp_path)
