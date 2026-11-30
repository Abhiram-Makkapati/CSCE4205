import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.data_loader import DATASET_PATH, load_split


RANDOM_SEED = 4205
VALIDATION_PARTICIPANTS = 5


def split_training_data(
    X,
    y,
    subjects,
    validation_size=VALIDATION_PARTICIPANTS,
    random_state=RANDOM_SEED,
):
    """Split the original training data by participant."""

    if len(X) != len(y) or len(y) != len(subjects):
        raise ValueError("Features, labels and subjects must match.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state,
    )

    train_indices, val_indices = next(
        splitter.split(X, y, groups=subjects)
    )

    data = {
        "X_train": X[train_indices],
        "y_train": y[train_indices],
        "subjects_train": subjects[train_indices],
        "X_val": X[val_indices],
        "y_val": y[val_indices],
        "subjects_val": subjects[val_indices],
        "train_indices": train_indices,
        "val_indices": val_indices,
    }

    overlap = np.intersect1d(
        data["subjects_train"],
        data["subjects_val"],
    )

    if overlap.size > 0:
        raise ValueError("Training and validation participants overlap.")

    expected_classes = set(np.unique(y))

    if set(np.unique(data["y_train"])) != expected_classes:
        raise ValueError("Training set is missing activity classes.")

    if set(np.unique(data["y_val"])) != expected_classes:
        raise ValueError("Validation set is missing activity classes.")

    return data


def prepare_training_data(dataset_path=DATASET_PATH):
    """Prepare training and validation data without loading the test set."""

    X, y, subjects = load_split("train", dataset_path)

    return split_training_data(X, y, subjects)


def prepare_test_data(dataset_path=DATASET_PATH):
    """Load the original test data for final evaluation."""

    X, y, subjects = load_split("test", dataset_path)

    return {
        "X_test": X,
        "y_test": y,
        "subjects_test": subjects,
    }


def main():
    data = prepare_training_data()

    print("Participant-Based Dataset Split")
    print("-------------------------------")
    print("Random seed:", RANDOM_SEED)

    for split in ("train", "val"):
        X = data[f"X_{split}"]
        y = data[f"y_{split}"]
        subjects = data[f"subjects_{split}"]

        print(f"\n{split.upper()} DATA")
        print("Samples:", len(X))
        print("Features:", X.shape[1])
        print("Participants:", len(np.unique(subjects)))
        print("Participant IDs:", np.unique(subjects).tolist())
        print("Activity classes:", np.unique(y).tolist())

    overlap = np.intersect1d(
        data["subjects_train"],
        data["subjects_val"],
    )

    print("\nParticipant overlap:", overlap.tolist())

    total = len(data["X_train"]) + len(data["X_val"])

    print("Total training and validation samples:", total)
    print("Original test set remains unchanged.")
    print("Dataset splitting completed successfully.")


if __name__ == "__main__":
    main()
