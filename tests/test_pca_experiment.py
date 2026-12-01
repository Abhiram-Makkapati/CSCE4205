import numpy as np
import pytest
from src import pca_experiment as exp


def test_leakage_check():
    exp.ensure_disjoint([1,2], [3], [4])
    with pytest.raises(ValueError, match='leakage'):
        exp.ensure_disjoint([1,2], [3], [2])


def test_bootstrap_perfect_predictions():
    y = np.tile(np.arange(1,7), 3)
    subjects = np.repeat([1,2,3], 6)
    assert np.allclose(exp.bootstrap_scores(y, y, subjects, n=20), 1)


def test_bootstrap_matches_fixed_labels():
    y = np.array([1,1,2,2]); pred = np.array([1,2,2,2]); groups = np.ones(4)
    assert np.allclose(exp.bootstrap_scores(y,pred,groups,n=10), exp.score(y,pred))


def test_complete_synthetic_pipeline(tmp_path, monkeypatch):
    # Synthetic features test plumbing only; never use these numbers in the report.
    rng = np.random.default_rng(4205)
    def make(ids):
        y = np.tile(np.arange(1,7), len(ids)*6)
        s = np.repeat(ids,36)
        X = rng.normal(size=(len(y),561)); X[:,0] += y*2
        return X,y,s
    X,y,s = make(range(1,8)); V,v,vs = make([8,9]); T,t,ts = make([10,11])
    data = dict(X_train=X,y_train=y,subjects_train=s,X_val=V,y_val=v,subjects_val=vs)
    monkeypatch.setattr(exp,'prepare_training_data',lambda _: data)
    calls = []
    original_fit = exp.fit_configuration
    def wrapped(*args):
        calls.append('fit'); return original_fit(*args)
    monkeypatch.setattr(exp,'fit_configuration',wrapped)
    def get_test(_):
        assert calls == ['fit']*5
        return dict(X_test=T,y_test=t,subjects_test=ts)
    monkeypatch.setattr(exp,'prepare_test_data',get_test)
    report = exp.run(tmp_path,tmp_path/'test',True,1,1)
    assert [r['dimension'] for r in report['results']] == list(exp.DIMENSIONS)
    assert report['svm_parameters']['gamma'] == .001
    assert len(report['confusion_matrices']) == 5
    assert all(np.array(m).sum()==len(t) for m in report['confusion_matrices'].values())
    assert len(list((tmp_path/'test').glob('*.png'))) == 8
    assert report['results'][0]['f1_change_vs_baseline']==0
    assert report['results'][0]['pipeline_speedup']==1
    assert (tmp_path/'test'/'summary.csv').is_file()
    calls.clear()
    monkeypatch.setattr(exp,'prepare_test_data',lambda _: pytest.fail('Validation accessed test data'))
    report = exp.run(tmp_path,tmp_path/'validation',False,1,1)
    assert report['split']=='validation'
