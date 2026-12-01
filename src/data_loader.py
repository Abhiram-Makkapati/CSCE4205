from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "UCI HAR Dataset"

ACTIVITY_LABELS = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying",
}


def load_split(split, dataset_path=DATASET_PATH):
    """Load features, activity labels and participant IDs."""

    if split not in ("train", "test"):
        raise ValueError("Split must be train or test.")

    dataset_path = Path(dataset_path)
    split_path = dataset_path / split

    features_path = split_path / f"X_{split}.txt"
    labels_path = split_path / f"y_{split}.txt"
    subjects_path = split_path / f"subject_{split}.txt"

    for file_path in (features_path, labels_path, subjects_path):
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing file: {file_path}")

    X = np.loadtxt(features_path, dtype=np.float64, ndmin=2)
    y = np.loadtxt(labels_path, dtype=int, ndmin=1)
    subjects = np.loadtxt(subjects_path, dtype=int, ndmin=1)

    if X.shape[1] != 561:
        raise ValueError("Expected 561 features.")

    if X.shape[0] != len(y) or len(y) != len(subjects):
        raise ValueError("Features, labels and subjects do not match.")

    if not np.isfinite(X).all():
        raise ValueError("Dataset contains invalid values.")

    if not np.isin(y, list(ACTIVITY_LABELS)).all():
        raise ValueError("Dataset contains invalid activity labels.")

    if not np.isin(subjects, np.arange(1, 31)).all():
        raise ValueError("Dataset contains invalid participant IDs.")

    return X, y, subjects


def load_feature_names(dataset_path=DATASET_PATH):
    """Load the names of the original 561 features."""

    feature_path = Path(dataset_path) / "features.txt"

    with feature_path.open("r", encoding="utf-8") as file:
        names = [
            line.strip().split(maxsplit=1)[1]
            for line in file
            if line.strip()
        ]

    if len(names) != 561:
        raise ValueError("Expected 561 feature names.")

    return names


def load_dataset(dataset_path=DATASET_PATH):
    """Load the original UCI training and testing datasets."""

    X_train, y_train, subjects_train = load_split(
        "train", dataset_path
    )

    X_test, y_test, subjects_test = load_split(
        "test", dataset_path
    )

    if np.intersect1d(subjects_train, subjects_test).size > 0:
        raise ValueError("Training and testing participants overlap.")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "subjects_train": subjects_train,
        "X_test": X_test,
        "y_test": y_test,
        "subjects_test": subjects_test,
        "feature_names": load_feature_names(dataset_path),
        "activity_labels": ACTIVITY_LABELS.copy(),
    }


def main():
    data = load_dataset()

    print("UCI Human Activity Recognition Dataset")
    print("--------------------------------------")

    for split in ("train", "test"):
        X = data[f"X_{split}"]
        y = data[f"y_{split}"]
        subjects = data[f"subjects_{split}"]

        print(f"\n{split.upper()} DATA")
        print("Feature shape:", X.shape)
        print("Label shape:", y.shape)
        print("Number of participants:", len(np.unique(subjects)))
        print("Activity classes:", np.unique(y).tolist())

    print("\nTotal features:", len(data["feature_names"]))
    print("Participant overlap: None")
    print("Dataset loaded successfully.")


if __name__ == "__main__":
    main()
