# Random Forest, Evaluation and Model Comparison

## Running

```bash
python -m pip install -r requirements.txt
python -m src.compare          # validation results
python -m src.compare --test   # final test results, after settings are frozen
```

Output is written to `results/`.

## Random Forest

- Uses the 561 features from the shared pipeline.
- 16 combinations of n_estimators, max_depth, max_features and
  min_samples_leaf are trained on the training participants.
- The combination with the highest validation macro-F1 is selected.
- Seed 4205. One CPU core, so timing is comparable.
- A 5-seed check shows how much the score depends on randomness.

## Evaluation

Every model gets the same measurements: macro-F1 (primary), accuracy,
confusion matrix, scores per participant, median training time (3 fits),
median prediction time (7 runs) and hardware details.

Models are fitted on the training participants only, including for the
final test evaluation. Prediction time is model-only (no preprocessing).

## Adding a model

Create `src/knn.py` or `src/svm.py` with:

```python
def build_model(data):
    # choose settings using data["X_val"] and data["y_val"] only
    return estimator  # unfitted scikit-learn estimator
```

`src.compare` picks it up automatically.

## Confidence intervals

Whole participants are resampled with replacement 2,000 times (seed 4205)
to get a 95% percentile interval for macro-F1, and for the gap between
each pair of models. With 5 validation and 9 test participants these
intervals are rough. They do not include uncertainty from the training data.
A gap interval that includes zero means no clear difference was shown.

## Sensor groups

Features are grouped by name: body acceleration, gravity acceleration,
gyroscope and angle. Both acceleration groups come from the accelerometer.
For each group we report its share of forest importance and the drop in
macro-F1 when its columns are shuffled together. Groups differ in size and
are correlated, so this shows what the model used, not which sensor is
better in general.
