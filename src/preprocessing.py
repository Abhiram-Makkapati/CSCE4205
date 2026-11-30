import numpy as np
from sklearn.preprocessing import StandardScaler

from src.data_loader import DATASET_PATH
from src.data_split import (
    prepare_training_data,
    prepare_test_data,
)


def scale_training_data(data):
    """Fit the scaler on training data and transform both splits."""

    scaler = StandardScaler()

    X_train = scaler.fit_transform(data["X_train"])
    X_val = scaler.transform(data["X_val"])

    scaled_data = data.copy()

    scaled_data["X_train"] = X_train
    scaled_data["X_val"] = X_val
    scaled_data["scaler"] = scaler

    return scaled_data


def prepare_scaled_training_data(dataset_path=DATASET_PATH):
    """Prepare scaled training and validation data."""

    data = prepare_training_data(dataset_path)

    return scale_training_data(data)


def prepare_scaled_test_data(scaler, dataset_path=DATASET_PATH):
    """Transform test data using the existing training scaler."""

    data = prepare_test_data(dataset_path)

    data["X_test"] = scaler.transform(data["X_test"])

    return data


def main():
    data = prepare_scaled_training_data()

    X_train = data["X_train"]
    X_val = data["X_val"]

    print("Feature Scaling Results")
    print("-----------------------")

    print("\nTRAINING DATA")
    print("Shape:", X_train.shape)
    print("Average feature mean:", X_train.mean(axis=0).mean())
    print("Average feature standard deviation:",
          X_train.std(axis=0).mean())
    print("Invalid values:", not np.isfinite(X_train).all())

    print("\nVALIDATION DATA")
    print("Shape:", X_val.shape)
    print("Invalid values:", not np.isfinite(X_val).all())

    print("\nSamples used to fit scaler:",
          data["scaler"].n_samples_seen_)

    print("Scaler fitted using training data only.")
    print("Test data was not loaded.")
    print("Feature scaling completed successfully.")


if __name__ == "__main__":
    main()
