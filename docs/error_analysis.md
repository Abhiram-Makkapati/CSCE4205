# Error Analysis

Achintya Yalamati

## Running

```bash
python -m src.error_analysis           # validation participants
python -m src.error_analysis --test    # test participants
```

Each model is fitted on the 16 training participants with the settings its
own module selects on validation data. The models are then compared on the
same windows. Output is written to `results/`:

| File | Contents |
|---|---|
| `error_confusion_<split>.png` | Row-normalized confusion matrices of the three models side by side |
| `error_per_class_<split>.csv` | Precision, recall and F1 for every activity and model |
| `error_top_confusions_<split>.csv` | The five most common mistakes of each model |
| `error_groups_<split>.csv` | Errors inside the dynamic group, inside the static group, and between groups |
| `error_shared_<split>.csv` | For each activity, how many windows 0, 1, 2 or all 3 models get wrong |
| `error_participants_<split>.csv` / `.png` | Macro-F1, accuracy and most common mistake per participant and model |
| `error_participant_activity_<split>.png` | Recall of every activity for every participant (heat maps) |
| `error_sit_stand_<split>.png` | Sitting and standing windows on two PCA directions, with windows all models miss circled |
| `error_class_separation.csv` | How well separated each pair of activities is in the training data |
| `error_analysis_<split>.md` / `.json` | Generated summary and all numbers |

Numbers below are from the test set (9 participants, 2,947 windows) unless
marked as validation (5 participants, 1,943 windows).

## 1. Confusion matrices

![Test confusion matrices](../results/error_confusion_test.png)

| Model | Macro-F1 | Errors | Within static | Within dynamic | Between groups |
|---|---:|---:|---:|---:|---:|
| RBF-SVM | 0.942 | 167 | 87 | 80 | 0 |
| Random Forest | 0.920 | 227 | 95 | 132 | 0 |
| KNN | 0.890 | 311 | 151 | 160 | 0 |

**Almost every error stays inside its group.** We split the activities into
dynamic (walking, upstairs, downstairs) and static (sitting, standing,
laying). Across all three models and both splits there were 1,257 errors.
Only 3 of them (all on validation) confused a dynamic activity with a static
one. The models separate movement from no movement almost perfectly. The
difficult part is telling similar activities apart inside each group.

The two largest confusions are the same for every model:

| Mistake | Random Forest | KNN | RBF-SVM |
|---|---:|---:|---:|
| Sitting → Standing | 83 (16.9% of sitting) | 123 (25.1%) | 77 (15.7%) |
| Walking Downstairs → Walking Upstairs | 59 (14.0% of downstairs) | 76 (18.1%) | 45 (10.7%) |
| Walking Downstairs → Walking | 28 (6.7%) | 41 (9.8%) | 10 (2.4%) |

Activity F1 on the test set:

| Activity | Random Forest | KNN | RBF-SVM |
|---|---:|---:|---:|
| Walking | 0.932 | 0.922 | 0.966 |
| Walking Upstairs | 0.901 | 0.881 | 0.931 |
| Walking Downstairs | 0.874 | 0.836 | 0.925 |
| Sitting | 0.895 | 0.837 | 0.905 |
| Standing | 0.917 | 0.880 | 0.924 |
| Laying | 0.999 | 0.984 | 0.999 |

Laying is nearly perfect for every model. Walking downstairs and sitting are
the hardest activities. Validation shows the same pattern. The one
difference is that KNN also confused 44 laying windows with standing (31)
or sitting (13). Thirty of them came from participant 28 and thirteen from
participant 25. The other two models made at most 4 such errors.

The errors are one-directional. Sitting is often predicted as standing, but
standing is rarely predicted as sitting (9 to 11 windows on test). In the
same way, downstairs is predicted as upstairs far more often than the
reverse. Each model has learned a "standing" and an "upstairs" region that
also captures some sitting and downstairs windows.

## 2. Participant performance

![Test macro-F1 per participant](../results/error_participants_test.png)

| Participant | Random Forest | KNN | RBF-SVM | Main mistake (all three models) |
|---:|---:|---:|---:|---|
| 18 | 0.797 | 0.762 | 0.930 | Walking Downstairs → Walking Upstairs |
| 20 | 0.861 | 0.863 | 0.855 | Walking Downstairs / Walking → Walking Upstairs |
| 10 | 0.932 | 0.865 | 0.897 | Sitting → Standing |
| 9 | 0.905 | 0.911 | 0.920 | |
| 12 | 0.940 | 0.870 | 0.943 | |
| 13 | 0.934 | 0.903 | 0.960 | |
| 4 | 0.933 | 0.918 | 0.978 | |
| 2 | 0.935 | 0.938 | 0.980 | |
| 24 | 0.991 | 0.927 | 0.989 | |

![Test recall by participant and activity](../results/error_participant_activity_test.png)

- **One person can cause most of a confusion.** On the test set,
  participant 18's downstairs windows were recognized only 9% of the time by
  the Random Forest and 5% by KNN. Participant 18 accounts for 45 of the
  Random Forest's 59 downstairs → upstairs errors. Validation shows the same
  thing with participant 25: downstairs recall was 16% (RF), 7% (KNN) and
  34% (SVM), and participant 25 accounts for 48 of the Random Forest's 58
  downstairs → upstairs errors. Every other validation participant had
  downstairs recall of 83% or higher with every model.
- **The RBF-SVM handles unusual participants best.** It raised participant
  18 from 0.80 (RF) and 0.76 (KNN) to 0.93, and had the highest lowest-
  participant macro-F1 on both splits (0.846 validation, 0.855 test).
- **Sitting is weak for almost everyone.** The sitting → standing error is
  not caused by one person. Sitting recall is below 0.80 for at least one
  model for every test participant except 13 and 18.
- **Overall scores hide large differences.** Test macro-F1 ranges from
  0.76 to 0.99 between participants for the same model. A single average
  score would overstate how well the system works for a new user.

## 3. Possible reasons for the errors

**Sitting and standing look alike in the features.** For each pair of
activities we divided the distance between the two class means by the
average spread of the windows around their own mean (training data, 561
scaled features). Smaller values mean more overlap.

| Pair | Separation |
|---|---:|
| Sitting / Standing | **0.34** |
| Walking / Walking Downstairs | 0.60 |
| Sitting / Laying | 0.61 |
| Walking / Walking Upstairs | 0.62 |
| Standing / Laying | 0.80 |

Sitting and standing are by far the closest pair. Both are still postures
with the phone at the waist, so the body acceleration is near zero for both.
The only difference is a small change in the angle of the phone relative to
gravity, and that angle differs from person to person. Laying is easy
because the phone is rotated about 90 degrees, which changes the gravity
features completely.

![Sitting vs standing](../results/error_sit_stand_test.png)

On the test set, 25 sitting windows were misclassified by **all three**
models, and so were 33 downstairs windows. On validation the numbers were 37
and 37. Three very different models (distance-based, tree-based and kernel-
based) make the same mistakes on these windows, which suggests the problem
is in the data, not in one model. These windows sit inside the other class
in feature space (circled points in the figure above).

**Downstairs depends on how each person walks.** Walking downstairs is a
walking pattern plus a small vertical component. Participants 18 and 25 seem
to walk downstairs in a way that looks like the training participants'
upstairs walking (for example, slow and careful steps). With only 16
training participants, the models have not seen enough walking styles.

**Distance from the training participants explains some, but not all, of
the participant differences.** For each participant we measured the share
of windows that are closer to the mean of a different activity in the
training data. This "nearest-centroid error" does not use any of the
models. On validation it was strongly related to model performance
(correlation with mean macro-F1 of −0.98; participant 25 had 45%). On the
test set the relationship was much weaker (−0.41). For example, participant
24 had a 21% nearest-centroid error but a macro-F1 of 0.99. Being far from
the training data is therefore a warning sign, not a complete explanation.

**Model-specific reasons.**

- KNN has the most errors in both groups. Its distance treats all 561
  features equally, so the small posture signal that separates sitting from
  standing is mixed with hundreds of other features (see `docs/knn.md`).
- The Random Forest has the most trouble with participant-specific walking
  styles. Its splits are axis-aligned thresholds on single features
  learned from 16 people, and these do not shift well to a new person's
  walking.
- The RBF-SVM's smooth boundary generalizes best to new participants, but it
  still has the sitting → standing problem as often as the Random Forest,
  because that overlap exists in the features themselves.

## Limitations

- There are only 5 validation and 9 test participants. One unusual person
  (25 or 18) can change an activity's F1 by several points, so per-activity
  results are sensitive to which participants were held out.
- The windows overlap by 50% in the original dataset, so neighboring windows
  are not independent and the effective number of samples is smaller than
  the count suggests.
- The "possible reasons" are supported by the measurements above but are
  not proven causes. We did not have extra information about the
  participants (age, height, phone position) to check them.
- The separation measure and nearest-centroid error are simple summaries in
  561 dimensions. They show overlap of class means, not the exact shape of
  the class boundaries.
