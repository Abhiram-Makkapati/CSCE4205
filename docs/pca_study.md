# Focused study: PCA dimensionality and RBF-SVM

Reference implementation for review and adaptation by Group 16. This add-on uses the existing `Achintya` branch (commit `14923c7a93db332a176e1e613bae96f779454729`), which includes the data pipeline, custom NumPy PCA, and all three classifiers. Do not overwrite teammates' modules. Disclose AI assistance according to course policy, and record actual individual contributions.

## Fixed experimental design

Hypothesis (from the proposal): dimensionality reduction may reduce prediction time while retaining similar macro-F1; very aggressive reduction may discard information needed to distinguish activities.

- Factor: original 561 standardized features versus 200, 100, 50, and 20 unwhitened principal components.
- Fixed: original participant-separated UCI test set, five validation participants selected from UCI training subjects by `GroupShuffleSplit` with seed 4205, the remaining 16 subjects for model fitting, RBF kernel, C=100, numeric gamma=0.001 (top entry of the existing validation-only SVM search), same evaluation samples, machine, and timing repeats. Do not change these after seeing test results. Numeric gamma matters because `gamma='scale'` would recalculate gamma at each dimension.
- Scaling and PCA fit only on the fitting participants. Fit all five configurations before loading test data. No test-based selection. The team's earlier test results are already visible, so document that history; do not describe the test set as never previously inspected.
- Primary endpoint: six-class macro-F1; secondary: accuracy, participant performance, confusion matrices, support-vector count, retained variance, and fit/prediction time.
- Timing: single-thread limit for supported BLAS/OpenMP pools; median of three full training fits and seven prediction runs. Report model-only and full preprocessing-plus-model batch prediction separately. Timing includes transformation of already engineered features, not raw sensor feature extraction. Hardware and library information recorded in JSON. Compare speed within this run, not across machines.
- Uncertainty: percentile participant bootstrap (2,000 draws, fixed seed). Paired differences use the same sampled participants for each dimension. Intervals describe variation among observed participants and are not guarantees about future users; nine held-out participants are a small sample.

## Run from the repository root

```bash
python -m pytest -q tests/test_pca_experiment.py
python -m src.pca_experiment
python -m src.pca_experiment --test
```

The data directory defaults to `data/raw/UCI HAR Dataset`. Use `--data-dir '/path/to/UCI HAR Dataset'` if needed. See `data/README.md` for download instructions. `--train-repeats` and `--predict-repeats` are for diagnostics; retain defaults for final results.

Outputs under `results/pca_study/{validation,test}/`:

- `summary.csv`: five configurations with metrics, times, paired confidence intervals, speedups and F1 change relative to the baseline
- `participants.csv`: each configuration and participant
- `report.json`: exact splits, settings, environment, hypothesis and confusion matrices
- `performance.png`, `prediction_time.png`, `variance.png`, `confusion_561.png`, `confusion_200.png`, `confusion_100.png`, `confusion_50.png`, `confusion_20.png`

## Interpret after the run

Record the observed F1 change and end-to-end speedup for every dimension. Check whether the paired intervals span zero, and do not infer statistical equivalence from that alone. Explain whether the 20-component condition loses accuracy and whether PCA's transform cost offsets the SVM-only benefit. Compare sitting/standing and stair confusions against the baseline, and check participant scores. Avoid choosing a deployment configuration based on held-out scores; describe the prespecified trade-off or use the validation study for that choice. Explain overlap among sensor windows, small number of test participants, timing dependence on machine, and fixed gamma's interaction with reduced distances.

## Local verification scope

Four focused tests passed in the assistant's environment using synthetic 561-feature arrays, an independently staged copy of the repository's PCA math and SVM factory, and mocked data loader functions. The real dataset was unavailable (DNS/download failure), and the full repository was not cloned into that environment. No real PCA results have been generated here. Run the full repository test suite and both real-data commands locally before reporting results. No GitHub writes were made.
