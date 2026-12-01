# Data Preparation and Preprocessing

## Dataset

The project uses the UCI Human Activity Recognition dataset. We are using the 561 engineered features provided with the dataset.

The original dataset has 7,352 training samples from 21 participants and 2,947 testing samples from 9 participants.

## Dataset Splitting

We divided the original training dataset into training and validation sets based on participant IDs.

We used GroupShuffleSplit with a random seed of 4205.

| Dataset | Samples | Participants |
|---|---:|---:|
| Training | 5409 | 16 |
| Validation | 1943 | 5 |
| Testing | 2947 | 9 |

Training participant IDs:

1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 19, 22, 23, 26, 29, 30

Validation participant IDs:

17, 21, 25, 27, 28

Testing participant IDs:

2, 4, 9, 10, 12, 13, 18, 20, 24

There is no participant overlap between the three datasets. The original UCI testing dataset was not modified.

## Feature Scaling

We used StandardScaler from scikit-learn to standardize the features.

The scaler was fitted using only the 5,409 training samples. The same scaler is used to transform validation and testing data.

This prevents information from validation and testing data from affecting the training process.

## PCA Implementation

PCA was implemented using Python and NumPy.

The implementation calculates the mean of the training data, centers the data, calculates the covariance matrix and finds its eigenvalues and eigenvectors.

The eigenvectors are sorted based on their eigenvalues. We select the required number of principal components and use them to transform the data.

PCA is fitted only on the training data.

We used scikit-learn PCA as a reference in our tests to check the correctness of our NumPy implementation. The actual preprocessing pipeline uses our custom implementation.

## Explained Variance Results

The following results were obtained using the training dataset.

| PCA Components | Explained Variance |
|---|---:|
| 20 | 77.5960% |
| 50 | 87.8099% |
| 100 | 95.0586% |
| 200 | 99.3944% |
| Original 561 features | 100% |

These results show how much variance is retained after dimensionality reduction. They do not represent classification accuracy or macro-F1 scores.

## Files

- src/data_loader.py - Loads features, labels and participant IDs.
- src/data_split.py - Creates participant-separated datasets.
- src/preprocessing.py - Standardizes the features.
- src/pca.py - Contains the NumPy PCA implementation.
- src/pipeline.py - Connects the data preparation and PCA implementations.
- tests/ - Contains automated tests for the implementations.

## Using the Pipeline

For the original 561 features without PCA:

```python
from src.pipeline import prepare_model_training_data

data = prepare_model_training_data()
```

For 100 PCA components:

```python
from src.pipeline import prepare_model_training_data

data = prepare_model_training_data(n_components=100)
```

The returned data contains:

- X_train
- y_train
- X_val
- y_val
- subjects_train
- subjects_val
- scaler
- pca
- n_features
- explained_variance

The supported experimental configurations are None, 20, 50, 100 and 200.

None represents the original 561 standardized features without PCA.

## Final Test Evaluation

The test dataset should only be used after the model settings and experiment design are finalized.

```python
from src.pipeline import prepare_model_test_data

test_data = prepare_model_test_data(data)

X_test = test_data["X_test"]
y_test = test_data["y_test"]
subjects_test = test_data["subjects_test"]
```

The test data is transformed using the existing scaler and PCA objects without fitting them again.

## Controlled Experiment

The number of PCA components is the main factor being changed.

The dataset splits, SVM hyperparameters and other experimental conditions should remain fixed.

The SVM gamma value should be fixed numerically across the configurations.

Prediction time should be measured consistently. Model-only prediction time and prediction time including preprocessing should be reported separately when possible.

## Reproducibility

Python version: 3.14.3

NumPy version: 2.5.5

scikit-learn version: 1.9.1

pytest version: 9.2.0

Dataset split random seed: 4205

## Running the Code

```bash
python -m src.data_loader
python -m src.data_split
python -m src.preprocessing
python -m src.pca
python -m src.pipeline
python -m pytest tests/ -v
```

The automated tests check dataset integrity, participant separation, feature scaling, PCA correctness and pipeline integration.
