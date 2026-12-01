
# Human Activity Recognition Using Smartphone Data

CSCE 4205 - Machine Learning
Group 16

## Project Overview

Our project is about recognizing human activities using data collected from smartphone sensors. The main goal is to compare different machine learning models and find out how well they recognize activities of people whose data was not used during training.

## Dataset

We are using the UCI Human Activity Recognition dataset. It contains 10,299 samples from 30 participants with 561 features.

The dataset contains six activities:

- Walking
- Walking upstairs
- Walking downstairs
- Sitting
- Standing
- Laying

Dataset link:
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

## Machine Learning Models

We will implement and compare three machine learning models:

- K-Nearest Neighbors (KNN)
- Random Forest
- Support Vector Machine (SVM) with an RBF kernel

All three models will use the same data splits and evaluation process to make sure the comparison is fair.

## Focused Experiment

For our focused experiment, we selected RBF-SVM. We want to understand how reducing the number of features using Principal Component Analysis (PCA) affects the model's performance and prediction time.

We will implement PCA from scratch using Python and NumPy.

We will test the following configurations:

- Original 561 features without PCA
- 200 PCA components
- 100 PCA components
- 50 PCA components
- 20 PCA components

We expect that reducing the number of features may help reduce prediction time without causing a major decrease in performance. However, using too few components may result in losing important information.

The dataset splits, SVM settings and other experimental conditions will remain the same throughout the experiment.

## Data Preparation

We will use the original training and testing datasets provided by UCI. We will also create a validation set using separate participants from the training dataset.

Scaling and PCA will be fitted only on the training data to prevent data leakage. The validation data will be used to select model settings, and the test data will be reserved for final evaluation.

## Evaluation Metrics

We will compare the models using the following metrics:

- Macro-F1 score (primary metric)
- Accuracy
- Confusion matrix
- Performance by participant
- Training time
- Prediction time

We will also analyze which activities are commonly misclassified and discuss possible reasons and limitations.

## Team Members and Responsibilities

### Abhiram Makkapati
- Data preparation
- Data preprocessing
- PCA implementation

### Achintya Yalamati
- KNN implementation
- Classification error analysis
- Participant-level performance analysis

### Hemanth Reddy Cheeruka
- SVM implementation
- Hyperparameter tuning
- SVM model testing

### Snehith Reddy Thirumalareddy
- Controlled PCA-SVM experiment
- Experimental results
- Graphs and visualizations

### Asish Kunta
- Random Forest implementation
- Performance evaluation
- Model comparison framework

All team members will contribute to coding, testing, documentation, the final report and the presentation.

## Tools and Libraries

- Python
- NumPy
- scikit-learn
- Git
- GitHub

## Random Forest and Model Comparison (Asish Kunta)

Selected settings: 100 trees, no depth limit, `max_features="log2"`, minimum leaf size 1 (seed 4205). Settings were chosen using validation macro-F1.

| Measure | Validation | Test |
|---|---:|---:|
| Macro-F1 | 0.918 | 0.920 |
| 95% interval (participant bootstrap) | 0.843 to 0.971 | 0.887 to 0.948 |
| Accuracy | 0.922 | 0.923 |
| Lowest participant macro-F1 | 0.768 | 0.797 |
| Training time (seconds) | 1.45 | 1.46 |
| Prediction time, model only (seconds) | 0.011 | 0.016 |

Timing was measured on a 10-core Apple M4 Mac, with the forest using one core.

Run `python -m src.compare` for validation results, or add `--test` for test results. See [docs/random_forest.md](docs/random_forest.md) for details.

## K-Nearest Neighbors (Achintya Yalamati)

Selected settings: Manhattan distance, distance-weighted vote, k = 9. Chosen from 54 combinations (3 metrics × 2 weightings × 9 odd values of k) using validation macro-F1.

| Measure | Validation | Test |
|---|---:|---:|
| Macro-F1 | 0.863 | 0.890 |
| 95% interval (participant bootstrap) | 0.782 to 0.931 | 0.858 to 0.915 |
| Accuracy | 0.863 | 0.895 |
| Lowest participant macro-F1 | 0.719 | 0.762 |
| Training time (seconds) | 0.001 | 0.001 |
| Prediction time, all cores (seconds) | 0.49 | 0.75 |
| Prediction time, one thread (seconds) | 2.55 | 3.86 |

scikit-learn computes KNN distances on every core even with `n_jobs=1`, so the one-thread time is the fair comparison with the single-core Random Forest. Timing was measured on a 10-core Apple M4 Mac.

Run `python -m src.knn` for the search and validation results, or add `--test` for test results. See [docs/knn.md](docs/knn.md) for details.

## Model Comparison (test set)

| Model | Macro-F1 | Accuracy | Lowest participant macro-F1 | Training (s) | Prediction (s) |
|---|---:|---:|---:|---:|---:|
| RBF-SVM | 0.942 | 0.943 | 0.855 | 0.289 | 0.542 |
| Random Forest | 0.920 | 0.923 | 0.797 | 1.458 | 0.016 |
| KNN | 0.890 | 0.895 | 0.762 | 0.001 | 0.748 |

Produced by `python -m src.compare --test`. Full results are in `results/comparison_test.csv` and `results/report_test.json`.

## Error Analysis (Achintya Yalamati)

Main findings for all three models:

- Almost every error stays inside its group. Only 3 of 1,257 errors confused a moving activity (walking, upstairs, downstairs) with a still one (sitting, standing, laying).
- The two largest confusions are the same for every model: sitting predicted as standing, and walking downstairs predicted as walking upstairs.
- Sitting and standing are the least separated pair of activities in the feature space. Some windows are misclassified by all three models, which points to overlap in the data rather than one model's weakness.
- Most downstairs errors come from a single participant in each split (25 in validation, 18 in test). Performance for one participant ranges from 0.76 to 0.99 macro-F1.
- The RBF-SVM handles unusual participants best. KNN has the lowest score on the hardest participant in each split.

Run `python -m src.error_analysis` (add `--test` for the test set). See [docs/error_analysis.md](docs/error_analysis.md) for details.

## Project Status

This project is currently under development. Setup instructions, required libraries, random seeds, dataset split details, hardware information and experimental results will be added as we complete the implementation.
