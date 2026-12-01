"""Reference implementation of the fixed-parameter PCA–SVM experiment.
Run from repository root: python -m src.pca_experiment [--test].
"""
import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits, threadpool_info

from src.data_loader import DATASET_PATH, ACTIVITY_LABELS
from src.data_split import prepare_training_data, prepare_test_data, RANDOM_SEED
from src.pca import NumpyPCA
from src.svm import make_svm

DIMENSIONS = (561, 200, 100, 50, 20)
PARAMETERS = {'C': 100.0, 'gamma': 0.001}
LABELS = list(ACTIVITY_LABELS)
HYPOTHESIS = ('PCA may reduce prediction time while retaining similar macro-F1; '
              'too few components may discard discriminative information.')


def score(y, pred):
    return float(f1_score(y, pred, labels=LABELS, average='macro', zero_division=0))


def median_run(fn, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        value = fn()
        times.append(perf_counter() - start)
    return value, float(np.median(times))


def ensure_disjoint(*groups):
    for i, a in enumerate(groups):
        for b in groups[i+1:]:
            if np.intersect1d(a, b).size:
                raise ValueError('Participant leakage: overlapping splits')


def fit_configuration(X, y, dimension, repeats):
    def fit():
        scaler = StandardScaler().fit(X)
        features = scaler.transform(X)
        pca = None if dimension == X.shape[1] else NumpyPCA(dimension)
        if pca is not None:
            features = pca.fit_transform(features)
        start = perf_counter()
        model = make_svm(**PARAMETERS).fit(features, y)
        return scaler, pca, model, perf_counter() - start
    # Time the entire pipeline and the classifier fit on the same repetitions.
    total, classifier = [], []
    for _ in range(repeats):
        start = perf_counter()
        scaler, pca, model, svm_time = fit()
        total.append(perf_counter() - start)
        classifier.append(svm_time)
    return scaler, pca, model, float(np.median(total)), float(np.median(classifier))


def transform(X, scaler, pca):
    scaled = scaler.transform(X)
    return scaled if pca is None else pca.transform(scaled)


def bootstrap_scores(y, pred, subjects, n=2000):
    # Aggregate participant confusion matrices; resample participants, not windows.
    matrices = np.array([confusion_matrix(y[subjects == p], pred[subjects == p], labels=LABELS)
                         for p in np.unique(subjects)])
    rng = np.random.default_rng(RANDOM_SEED)
    draws = rng.integers(len(matrices), size=(n, len(matrices)))
    cm = matrices[draws].sum(axis=1)
    denominator = cm.sum(axis=1) + cm.sum(axis=2)
    diagonal = np.diagonal(cm, axis1=1, axis2=2)
    return np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal, dtype=float),
                     where=denominator != 0).mean(axis=1)


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def evaluate_configuration(fitted, X, y, subjects, dimension, repeats):
    scaler, pca, model, train_total, train_model = fitted
    reduced = transform(X, scaler, pca)
    model.predict(reduced)  # warm-up, not timed
    model.predict(transform(X, scaler, pca))
    pred, model_time = median_run(lambda: model.predict(reduced), repeats)
    end_pred, end_time = median_run(lambda: model.predict(transform(X, scaler, pca)), repeats)
    if not np.array_equal(pred, end_pred):
        raise RuntimeError('Prediction paths disagree')
    participants = []
    for person in np.unique(subjects):
        mask = subjects == person
        participants.append({'dimension': dimension, 'participant': int(person),
                             'samples': int(mask.sum()), 'macro_f1': score(y[mask], pred[mask]),
                             'accuracy': float(accuracy_score(y[mask], pred[mask]))})
    boots = bootstrap_scores(y, pred, subjects)
    low, high = interval(boots)
    row = {'dimension': dimension, 'macro_f1': score(y, pred),
           'accuracy': float(accuracy_score(y, pred)), 'ci_low': low, 'ci_high': high,
           'variance_retained': 1.0 if pca is None else float(pca.explained_variance_ratio_.sum()),
           'train_pipeline_seconds': train_total, 'train_svm_seconds': train_model,
           'predict_pipeline_seconds': end_time, 'predict_svm_seconds': model_time,
           'support_vectors': int(model.n_support_.sum()),
           'participant_f1_min': min(p['macro_f1'] for p in participants),
           'participant_f1_std': float(np.std([p['macro_f1'] for p in participants]))}
    return row, participants, confusion_matrix(y, pred, labels=LABELS), boots


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(out, rows, matrices, split):
    xs = [r['dimension'] for r in rows]
    names = ['561 (no PCA)' if x == 561 else str(x) for x in xs]
    x = np.arange(len(xs))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    f1 = np.array([r['macro_f1'] for r in rows])
    ax.plot(x, f1, 'o-', label='Macro-F1')
    ax.plot(x, [r['accuracy'] for r in rows], 's--', label='Accuracy')
    ax.fill_between(x, [r['ci_low'] for r in rows], [r['ci_high'] for r in rows], alpha=.15, label='Participant bootstrap 95% interval')
    ax.set(xticks=x, xticklabels=names, xlabel='Input dimensions', ylabel='Score', ylim=(0,1.02), title=f'PCA–SVM performance ({split})')
    ax.legend(loc='lower left'); fig.tight_layout(); fig.savefig(out/'performance.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x-.18, [r['predict_svm_seconds'] for r in rows], .36, label='SVM only')
    ax.bar(x+.18, [r['predict_pipeline_seconds'] for r in rows], .36, label='Scaling + PCA + SVM')
    ax.set(xticks=x, xticklabels=names, xlabel='Input dimensions', ylabel='Median batch prediction (s)', title=f'Prediction time ({split})')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'prediction_time.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, [r['variance_retained'] for r in rows], 'o-')
    ax.set(xticks=x, xticklabels=names, xlabel='Input dimensions', ylabel='Fraction of training variance', ylim=(0,1.02), title='Explained variance')
    fig.tight_layout(); fig.savefig(out/'variance.png', dpi=180); plt.close(fig)
    for dim, matrix in matrices.items():
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay(matrix, display_labels=list(ACTIVITY_LABELS.values())).plot(ax=ax, colorbar=False, xticks_rotation=45)
        ax.set_title(f'{dim} dimensions ({split})'); fig.tight_layout(); fig.savefig(out/f'confusion_{dim}.png', dpi=160); plt.close(fig)


def run(dataset_path, out, test=False, train_repeats=3, predict_repeats=7):
    if min(train_repeats, predict_repeats) < 1:
        raise ValueError('Timing repeats must be positive')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        data = prepare_training_data(dataset_path)
        ensure_disjoint(data['subjects_train'], data['subjects_val'])
        X, y = data['X_train'], data['y_train']
        if X.shape[1] != 561:
            raise ValueError('Expected 561 original features')
        # Fit all configurations before even loading the held-out test set.
        fitted = {}
        for dim in DIMENSIONS:
            print(f'Fitting {dim} dimensions...', flush=True)
            fitted[dim] = fit_configuration(X, y, dim, train_repeats)
        if test:
            evaluation = prepare_test_data(dataset_path)
            ensure_disjoint(data['subjects_train'], data['subjects_val'], evaluation['subjects_test'])
            X_eval, y_eval, groups = (evaluation[k] for k in ('X_test','y_test','subjects_test'))
        else:
            X_eval, y_eval, groups = (data[k] for k in ('X_val','y_val','subjects_val'))
        rows, participants, matrices, bootstraps = [], [], {}, {}
        for dim in DIMENSIONS:
            row, people, matrix, boots = evaluate_configuration(fitted[dim], X_eval, y_eval, groups, dim, predict_repeats)
            rows.append(row); participants.extend(people); matrices[dim] = matrix; bootstraps[dim] = boots
            print(f"{dim}: F1={row['macro_f1']:.4f}; pipeline prediction={row['predict_pipeline_seconds']:.4f}s", flush=True)
        baseline = rows[0]
        for r in rows:
            r['f1_change_vs_baseline'] = r['macro_f1'] - baseline['macro_f1']
            r['pipeline_speedup'] = baseline['predict_pipeline_seconds'] / r['predict_pipeline_seconds']
            r['svm_speedup'] = baseline['predict_svm_seconds'] / r['predict_svm_seconds']
            r['paired_f1_ci_low'], r['paired_f1_ci_high'] = interval(bootstraps[r['dimension']] - bootstraps[561])
        hardware = {'platform': platform.platform(), 'machine': platform.machine(), 'processor': platform.processor(), 'cpu_count': os.cpu_count(), 'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__, 'matplotlib': matplotlib.__version__, 'threadpools': threadpool_info()}
    split = 'test' if test else 'validation'
    write_csv(out/'summary.csv', rows); write_csv(out/'participants.csv', participants)
    report = {'split': split, 'seed': RANDOM_SEED, 'hypothesis': HYPOTHESIS, 'svm_parameters': {'kernel':'rbf', **PARAMETERS},
              'train_participants': np.unique(data['subjects_train']).tolist(), 'validation_participants': np.unique(data['subjects_val']).tolist(),
              'evaluation_participants': np.unique(groups).tolist(), 'train_samples': len(y), 'evaluation_samples': len(y_eval),
              'train_repeats': train_repeats, 'prediction_repeats': predict_repeats, 'hardware': hardware,
              'results': rows, 'confusion_matrices': {str(k): v.tolist() for k,v in matrices.items()}}
    (out/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    plot_results(out, rows, matrices, split)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATASET_PATH)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--test', action='store_true', help='Use held-out UCI test set after design is frozen')
    parser.add_argument('--train-repeats', type=int, default=3)
    parser.add_argument('--predict-repeats', type=int, default=7)
    args = parser.parse_args()
    out = args.out or Path('results/pca_study') / ('test' if args.test else 'validation')
    run(args.data_dir, out, args.test, args.train_repeats, args.predict_repeats)


if __name__ == '__main__':
    main()
