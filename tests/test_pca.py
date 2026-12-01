import numpy as np
import pytest

from sklearn.decomposition import PCA

from src.pca import NumpyPCA, PCA_COMPONENTS
from src.preprocessing import prepare_scaled_training_data


@pytest.fixture(scope="module")
def synthetic_data():
    rng = np.random.default_rng(4205)

    return (
        rng.normal(size=(300, 220))
        * np.linspace(1, 3, 220)
    )


@pytest.fixture(scope="module")
def har_data():
    return prepare_scaled_training_data()


@pytest.mark.parametrize("n_components", PCA_COMPONENTS)
def test_output_dimensions(synthetic_data, n_components):
    pca = NumpyPCA(n_components)

    reduced = pca.fit_transform(synthetic_data)

    assert reduced.shape == (300, n_components)


@pytest.mark.parametrize("n_components", PCA_COMPONENTS)
def test_matches_sklearn(synthetic_data, n_components):
    custom = NumpyPCA(n_components).fit(synthetic_data)

    reference = PCA(
        n_components=n_components,
        svd_solver="full",
    ).fit(synthetic_data)

    np.testing.assert_allclose(
        custom.explained_variance_,
        reference.explained_variance_,
        rtol=1e-8,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        custom.explained_variance_ratio_,
        reference.explained_variance_ratio_,
        rtol=1e-8,
        atol=1e-10,
    )

    # Compare the projection subspaces
    np.testing.assert_allclose(
        custom.components_.T @ custom.components_,
        reference.components_.T @ reference.components_,
        atol=1e-8,
    )


def test_orthogonal_components(synthetic_data):
    pca = NumpyPCA(50).fit(synthetic_data)

    np.testing.assert_allclose(
        pca.components_ @ pca.components_.T,
        np.eye(50),
        atol=1e-10,
    )


def test_variance_sorted(synthetic_data):
    pca = NumpyPCA(100).fit(synthetic_data)

    assert np.all(
        np.diff(pca.explained_variance_) <= 0
    )


def test_explained_variance_range(synthetic_data):
    pca = NumpyPCA(100).fit(synthetic_data)

    total = pca.explained_variance_ratio_.sum()

    assert 0 < total <= 1.0 + 1e-12


def test_training_projection_mean(synthetic_data):
    pca = NumpyPCA(50)

    reduced = pca.fit_transform(synthetic_data)

    np.testing.assert_allclose(
        reduced.mean(axis=0),
        np.zeros(50),
        atol=1e-10,
    )


def test_transform_without_fit():
    pca = NumpyPCA(2)

    with pytest.raises(ValueError):
        pca.transform(np.zeros((10, 5)))


def test_invalid_component_count():
    for value in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            NumpyPCA(value)


def test_too_many_components():
    pca = NumpyPCA(10)

    with pytest.raises(ValueError):
        pca.fit(np.zeros((5, 4)))


def test_invalid_feature_count(synthetic_data):
    pca = NumpyPCA(20).fit(synthetic_data)

    with pytest.raises(ValueError):
        pca.transform(np.zeros((10, 100)))


def test_invalid_values():
    X = np.array([
        [1.0, 2.0],
        [3.0, np.nan],
    ])

    with pytest.raises(ValueError):
        NumpyPCA(1).fit(X)


def test_zero_variance():
    X = np.ones((10, 5))

    with pytest.raises(ValueError):
        NumpyPCA(2).fit(X)


def test_transform_does_not_refit(synthetic_data):
    pca = NumpyPCA(20).fit(synthetic_data)

    original_mean = pca.mean_.copy()
    original_components = pca.components_.copy()

    validation = synthetic_data[:20] + 100

    pca.transform(validation)

    np.testing.assert_array_equal(
        pca.mean_,
        original_mean,
    )

    np.testing.assert_array_equal(
        pca.components_,
        original_components,
    )


def test_actual_har_dataset(har_data):
    pca = NumpyPCA(200)

    train_reduced = pca.fit_transform(
        har_data["X_train"]
    )

    val_reduced = pca.transform(
        har_data["X_val"]
    )

    assert train_reduced.shape == (5409, 200)
    assert val_reduced.shape == (1943, 200)

    assert np.isfinite(train_reduced).all()
    assert np.isfinite(val_reduced).all()

    np.testing.assert_allclose(
        pca.mean_,
        har_data["X_train"].mean(axis=0),
        atol=1e-12,
    )


def test_actual_har_variance(har_data):
    X_train = har_data["X_train"]

    custom = NumpyPCA(200).fit(X_train)

    reference = PCA(
        n_components=200,
        svd_solver="full",
    ).fit(X_train)

    np.testing.assert_allclose(
        custom.explained_variance_ratio_,
        reference.explained_variance_ratio_,
        rtol=1e-7,
        atol=1e-10,
    )


def test_input_data_unchanged(synthetic_data):
    original = synthetic_data.copy()

    NumpyPCA(20).fit_transform(synthetic_data)

    np.testing.assert_array_equal(
        synthetic_data,
        original,
    )
