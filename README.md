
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

## Project Status

This project is currently under development. Setup instructions, required libraries, random seeds, dataset split details, hardware information and experimental results will be added as we complete the implementation.
