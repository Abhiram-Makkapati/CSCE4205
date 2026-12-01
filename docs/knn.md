# K-Nearest Neighbors (KNN)

Achintya Yalamati

## Running

```bash
python -m pip install -r requirements.txt
python -m src.knn            # hyperparameter search + validation results
python -m src.knn --test     # final test results, after settings are frozen
python -m src.compare        # all three models side by side (add --test)
```

Output is written to `results/`:

| File | Contents |
|---|---|
| `knn_search.csv` | Validation macro-F1 of all 54 settings, best first |
| `knn_validation_curve.png` | Validation macro-F1 against k for each metric and weighting |
| `knn_report_validation.json`, `knn_report_test.json` | Metrics, confusion matrix, per-participant scores, timing, hardware |
| `knn_*_confusion.png`, `knn_*_participants.csv` | Written by `src.compare` with the same protocol as the other models |

## Method

KNN predicts the activity of a new window by finding the k training windows
closest to it and taking a vote over their activities. It has no training
step beyond storing the training data, so all the work happens at prediction
time.

KNN uses the same data as the other models:

- The 561 features standardized by the shared pipeline. The scaler is fitted
  on the 16 training participants only. Scaling matters a lot for KNN,
  because otherwise features with large ranges would control the distance.
- Fitted on the 16 training participants. Settings chosen on the 5
  validation participants (17, 21, 25, 27, 28). The 9 test participants were
  used once, after the settings were frozen.
- `n_jobs=1` and the same timing functions as the other models (median of 3
  fits, median of 7 predictions).

## Hyperparameter search

All 54 combinations of the grid below were fitted on the training
participants and scored with validation macro-F1.

| Setting | Values |
|---|---|
| Distance metric | euclidean, manhattan, cosine |
| Vote weighting | uniform, distance (closer neighbors count more) |
| Number of neighbors k | 1, 3, 5, 7, 9, 11, 15, 21, 31 |

Only odd k values were used, so a vote between two activities cannot tie.
The grid is listed from simplest to most complex, and a tie in macro-F1
keeps the simpler setting.

Best validation macro-F1 for each metric and weighting:

| Metric | Weighting | Best k | Validation macro-F1 | k = 1 | k = 31 |
|---|---|---:|---:|---:|---:|
| Manhattan | distance | 9 | **0.863** | 0.850 | 0.852 |
| Manhattan | uniform | 9 | 0.862 | 0.850 | 0.851 |
| Cosine | distance | 11 | 0.852 | 0.844 | 0.848 |
| Cosine | uniform | 11 | 0.851 | 0.844 | 0.847 |
| Euclidean | distance | 7 | 0.844 | 0.837 | 0.837 |
| Euclidean | uniform | 7 | 0.841 | 0.837 | 0.836 |

**Selected: Manhattan distance, distance weighting, k = 9.**

Observations:

- The distance metric mattered more than k. Manhattan was about 0.02 better
  than Euclidean for every k. Euclidean distance squares each difference, so
  a few features with large differences dominate it. Manhattan adds the
  absolute differences, so it is less sensitive to those few features.
- The validation curve is flat. Every k between 1 and 31 stays within about
  0.015 of the best score for the same metric. The choice of k is not a
  sensitive decision for this dataset.
- Distance weighting helped only slightly (at most 0.003).

## Results

| Measure | Validation | Test |
|---|---:|---:|
| Macro-F1 | 0.863 | 0.890 |
| 95% interval (participant bootstrap) | 0.782 to 0.931 | 0.858 to 0.915 |
| Accuracy | 0.863 | 0.895 |
| Lowest participant macro-F1 | 0.719 (participant 25) | 0.762 (participant 18) |
| Participant macro-F1 std | 0.085 | 0.051 |
| Training time (seconds) | 0.001 | 0.001 |
| Prediction time, all cores (seconds) | 0.49 | 0.75 |
| Prediction time, one thread (seconds) | 2.55 | 3.86 |

Validation has 1,943 windows and test has 2,947, so prediction time is
higher on the test set. Timing was measured on a 10-core Apple M4 Mac
(Python 3.14, NumPy 2.5.5, scikit-learn 1.9.1).

**Timing note.** scikit-learn computes KNN distances with OpenMP on every
CPU core, even when `n_jobs=1`. The "all cores" time is what `src.compare`
reports. The Random Forest is timed on one core, so the one-thread time is
the fair number when comparing the two.

## Comparison with the other models (test set)

| Model | Macro-F1 | Accuracy | Lowest participant | Train (s) | Predict (s) |
|---|---:|---:|---:|---:|---:|
| RBF-SVM | **0.942** | **0.943** | **0.855** | 0.289 | 0.542 |
| Random Forest | 0.920 | 0.923 | 0.797 | 1.458 | **0.016** |
| KNN | 0.890 | 0.895 | 0.762 | **0.001** | 0.748 (3.86 on one thread) |

The participant bootstrap interval for the gap in macro-F1 does not include
zero for KNN against either model (RF minus KNN: 0.027 to 0.083; SVM minus
KNN: 0.036 to 0.096). With only 9 test participants these intervals are
rough, but they show KNN is clearly the weakest of the three models here.

KNN has the opposite cost profile to the other two models. Training is
almost free because it only stores 5,409 rows. Every prediction, however,
compares the new window with all 5,409 training windows across 561
features, so prediction is the slowest of the three models and grows with
the size of the training set.

## Why KNN is weaker on this dataset

1. **All 561 features count equally.** The distance gives every feature the
   same weight, including the many features that are redundant or carry
   little information about the activity. The Random Forest chooses useful
   features at each split and the SVM learns a weighted boundary, but KNN
   cannot ignore a feature.
2. **High dimension.** In 561 dimensions, distances between points become
   similar to each other, so the "nearest" neighbors are less meaningful.
3. **Differences between people.** A window's nearest neighbors are often
   windows from a training participant who moves in a similar way, not
   windows of the same activity. For a new participant who sits, stands or
   walks downstairs differently, the neighbors can come from the wrong
   activity. This is why KNN has the largest drop on the hardest
   participants (see the error analysis).
4. **Sitting versus standing.** KNN misclassified 37% of validation sitting
   windows and 25% of test sitting windows as standing, the worst of the
   three models. These two postures are the least separated pair of
   activities in the feature space (see `docs/error_analysis.md`). A local
   vote over overlapping neighbors handles this worse than a learned
   boundary.

## Limitations

- Only 5 validation participants were used to choose the settings, and one
  of them (25) is very different from the others. The test macro-F1 (0.890)
  is higher than the validation macro-F1 (0.863), which suggests the
  validation set was harder, not that the model improved.
- KNN was tested on the 561 original features only. Reducing the dimension
  with PCA, or selecting features, might help KNN more than the other models.
  This was not part of our planned experiment.
- Timing depends on the machine and on the number of threads. The numbers
  are useful for comparing the models with each other on the same machine.
