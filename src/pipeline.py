import numpy as np

from src.data_loader import DATASET_PATH
from src.data_split import prepare_test_data
from src.preprocessing import prepare_scaled_training_data
from src.pca import NumpyPCA, PCA_COMPONENTS


def prepare_model_training_data(
    n_components=None,
    dataset_path=DATASET_PATH,
):
    """Prepare training and validation data for the models."""

    data = prepare_scaled_training_data(dataset_path)

    data["pca"] = None
    data["explained_variance"] = 1.0

    if n_components is not None:
        pca = NumpyPCA(n_components)

        data["X_train"] = pca.fit_transform(
            data["X_train"]
        )

        data["X_val"] = pca.transform(
            data["X_val"]
        )

        data["pca"] = pca

        data["explained_variance"] = float(
            pca.explained_variance_ratio_.sum()
        )

    data["n_features"] = data["X_train"].shape[1]

    return data


def transform_features(X, training_data):
    """Transform raw features using existing fitted objects."""

    X = training_data["scaler"].transform(X)

    pca = training_data["pca"]

    if pca is not None:
        X = pca.transform(X)

    return X


def prepare_model_test_data(
    training_data,
    dataset_path=DATASET_PATH,
):
    """Prepare the original test set for final evaluation."""

    test_data = prepare_test_data(dataset_path)

    development_subjects = np.concatenate([
        training_data["subjects_train"],
        training_data["subjects_val"],
    ])

    overlap = np.intersect1d(
        development_subjects,
        test_data["subjects_test"],
    )

    if overlap.size > 0:
        raise ValueError(
            "Test participants overlap with development data."
        )

    test_data["X_test"] = transform_features(
        test_data["X_test"],
        training_data,
    )

    return test_data


def main():
    print("Shared Preprocessing Pipeline")
    print("-----------------------------")

    configurations = (None,) + PCA_COMPONENTS

    for n_components in configurations:
        data = prepare_model_training_data(n_components)

        name = (
            "Original features"
            if n_components is None
            else f"PCA {n_components}"
        )

        print(f"\n{name}")
        print("Training shape:", data["X_train"].shape)
        print("Validation shape:", data["X_val"].shape)
        print("Features:", data["n_features"])

        variance = data["explained_variance"] * 100

        print(f"Explained variance: {variance:.4f}%")

    print("\nAll pipeline configurations completed.")
    print("No test data was loaded.")


if __name__ == "__main__":
    main()
