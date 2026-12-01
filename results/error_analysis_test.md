# Error analysis summary (test)

## Models

| Model | Macro-F1 | Accuracy | Errors | Within static | Within dynamic | Between groups |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.920 | 0.923 | 227 | 95 | 132 | 0 |
| KNN | 0.890 | 0.894 | 311 | 151 | 160 | 0 |
| RBF-SVM | 0.942 | 0.943 | 167 | 87 | 80 | 0 |

## Most common confusions

- **Random Forest**: Sitting -> Standing 83 (16.9%), Walking Downstairs -> Walking Upstairs 59 (14.0%), Walking Downstairs -> Walking 28 (6.7%)
- **KNN**: Sitting -> Standing 123 (25.1%), Walking Downstairs -> Walking Upstairs 76 (18.1%), Walking Downstairs -> Walking 41 (9.8%)
- **RBF-SVM**: Sitting -> Standing 77 (15.7%), Walking Downstairs -> Walking Upstairs 45 (10.7%), Walking Upstairs -> Walking 16 (3.4%)

## Activity F1 by model

| Activity | Random Forest | KNN | RBF-SVM |
|---|---:|---:|---:|
| Walking | 0.932 | 0.922 | 0.966 |
| Walking Upstairs | 0.901 | 0.881 | 0.931 |
| Walking Downstairs | 0.874 | 0.836 | 0.925 |
| Sitting | 0.895 | 0.837 | 0.905 |
| Standing | 0.917 | 0.880 | 0.924 |
| Laying | 0.999 | 0.984 | 0.999 |

## Errors shared by all models

| Activity | Samples | Wrong for no model | Wrong for all 3 |
|---|---:|---:|---:|
| Walking | 496 | 465 | 1 |
| Walking Upstairs | 471 | 415 | 4 |
| Walking Downstairs | 420 | 283 | 33 |
| Sitting | 491 | 315 | 25 |
| Standing | 532 | 503 | 0 |
| Laying | 537 | 521 | 0 |

## Participants (hardest first)

| Participant | Samples | Random Forest F1 | KNN F1 | RBF-SVM F1 | Nearest-centroid error |
|---:|---:|---:|---:|---:|---:|
| 18 | 364 | 0.797 | 0.762 | 0.930 | 25.8% |
| 20 | 354 | 0.861 | 0.863 | 0.855 | 18.6% |
| 10 | 294 | 0.932 | 0.865 | 0.897 | 15.6% |
| 9 | 288 | 0.905 | 0.911 | 0.920 | 21.2% |
| 12 | 320 | 0.940 | 0.870 | 0.943 | 15.0% |
| 13 | 327 | 0.934 | 0.903 | 0.960 | 8.9% |
| 4 | 317 | 0.933 | 0.918 | 0.978 | 23.3% |
| 2 | 302 | 0.935 | 0.938 | 0.980 | 9.9% |
| 24 | 381 | 0.991 | 0.927 | 0.989 | 20.7% |

## Least separated activity pairs (training data)

| Pair | Same group | Separation |
|---|---|---:|
| Sitting / Standing | yes | 0.34 |
| Walking / Walking Downstairs | yes | 0.60 |
| Sitting / Laying | yes | 0.61 |
| Walking / Walking Upstairs | yes | 0.62 |
| Standing / Laying | yes | 0.80 |
