import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.sensor_importance import group_importance, sensor_group
from src.uncertainty import (
    interval, paired_differences, participant_bootstrap,
)


Y = np.tile(np.arange(1, 7), 8)
SUBJECTS = np.repeat([1, 2, 3, 4], 12)


def test_perfect_predictions_have_no_spread():
    scores = participant_bootstrap(Y, Y, SUBJECTS, resamples=50)
    assert interval(scores) == (1.0, 1.0)


def test_bootstrap_is_reproducible_and_paired():
    wrong = Y.copy()
    wrong[:12] = 1
    first = participant_bootstrap(Y, wrong, SUBJECTS, resamples=100)
    second = participant_bootstrap(Y, wrong, SUBJECTS, resamples=100)
    np.testing.assert_array_equal(first, second)
    rows = paired_differences({"A": first, "B": second})
    assert (rows[0]["ci_low"], rows[0]["ci_high"]) == (0.0, 0.0)
    assert rows[0]["includes_zero"]


def test_sensor_group_names():
    assert sensor_group("tBodyAcc-mean()-X") == "Body acceleration"
    assert sensor_group("tGravityAcc-mean()-X") == "Gravity acceleration"
    assert sensor_group("fBodyBodyGyroMag-std()") == "Gyroscope"
    assert sensor_group("angle(tBodyGyroMean,gravityMean)") == "Angle"


def test_useful_group_has_the_larger_drop():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(Y), 2))
    X[:, 0] += 5 * Y
    model = RandomForestClassifier(
        n_estimators=20, max_features=None, random_state=0
    ).fit(X, Y)
    before = X.copy()
    rows = group_importance(
        model, X, Y, ["tBodyAcc-mean()-X", "tBodyGyro-mean()-X"]
    )
    drops = {row["group"]: row["f1_drop_mean"] for row in rows}
    assert drops["Body acceleration"] > drops["Gyroscope"]
    np.testing.assert_array_equal(X, before)
