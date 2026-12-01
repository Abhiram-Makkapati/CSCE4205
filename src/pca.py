import numpy as np


PCA_COMPONENTS = (20, 50, 100, 200)


class NumpyPCA:
    def __init__(self, n_components):
        if (
            isinstance(n_components, bool)
            or not isinstance(n_components, (int, np.integer))
            or n_components < 1
        ):
            raise ValueError(
                "n_components must be a positive integer."
            )

        self.n_components = int(n_components)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)

        if (
            X.ndim != 2
            or X.shape[0] < 2
            or X.shape[1] == 0
        ):
            raise ValueError(
                "Expected a 2D matrix with at least two samples."
            )

        if not np.isfinite(X).all():
            raise ValueError("Input contains invalid values.")

        n_samples, n_features = X.shape

        if self.n_components > min(n_samples - 1, n_features):
            raise ValueError("Too many PCA components.")

        # Center the training data
        mean = X.mean(axis=0)
        centered = X - mean

        # Calculate the covariance matrix
        covariance = centered.T @ centered / (n_samples - 1)

        # Find eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        # Sort from highest to lowest variance
        order = np.argsort(eigenvalues)[::-1]

        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        eigenvectors = eigenvectors[:, order]

        total_variance = eigenvalues.sum()

        if total_variance <= 0:
            raise ValueError("PCA requires nonzero variance.")

        # Keep the requested principal components
        components = eigenvectors[
            :, :self.n_components
        ].T.copy()

        # Keep component signs consistent
        largest = np.argmax(np.abs(components), axis=1)

        signs = np.sign(
            components[np.arange(self.n_components), largest]
        )

        components *= signs[:, None]

        self.mean_ = mean
        self.components_ = components

        self.explained_variance_ = eigenvalues[
            :self.n_components
        ]

        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_variance
        )

        self.n_features_in_ = n_features

        return self

    def transform(self, X):
        if not hasattr(self, "components_"):
            raise ValueError(
                "Fit PCA before transforming data."
            )

        X = np.asarray(X, dtype=np.float64)

        if (
            X.ndim != 2
            or X.shape[1] != self.n_features_in_
        ):
            raise ValueError(
                "Input feature count does not match PCA."
            )

        if not np.isfinite(X).all():
            raise ValueError("Input contains invalid values.")

        centered = X - self.mean_

        return centered @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def main():
    from src.preprocessing import prepare_scaled_training_data

    data = prepare_scaled_training_data()

    X_train = data["X_train"]
    X_val = data["X_val"]

    print("Custom NumPy PCA")
    print("----------------")
    print("Original training shape:", X_train.shape)
    print("Original validation shape:", X_val.shape)

    for n_components in PCA_COMPONENTS:
        pca = NumpyPCA(n_components)

        train_reduced = pca.fit_transform(X_train)
        val_reduced = pca.transform(X_val)

        variance = (
            pca.explained_variance_ratio_.sum() * 100
        )

        print(f"\nPCA COMPONENTS: {n_components}")
        print("Training shape:", train_reduced.shape)
        print("Validation shape:", val_reduced.shape)
        print(f"Explained variance: {variance:.4f}%")

        assert np.isfinite(train_reduced).all()
        assert np.isfinite(val_reduced).all()

    print("\nPCA fitted using training data only.")
    print("Test data was not loaded.")
    print("All PCA configurations completed successfully.")


if __name__ == "__main__":
    main()
