# Error analysis summary (validation)

## Models

| Model | Macro-F1 | Accuracy | Errors | Within static | Within dynamic | Between groups |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.918 | 0.922 | 151 | 84 | 66 | 1 |
| KNN | 0.863 | 0.863 | 266 | 187 | 79 | 0 |
| RBF-SVM | 0.931 | 0.931 | 135 | 95 | 38 | 2 |

## Most common confusions

- **Random Forest**: Walking Downstairs -> Walking Upstairs 58 (24.3%), Sitting -> Standing 52 (14.6%), Standing -> Sitting 31 (7.8%)
- **KNN**: Sitting -> Standing 130 (36.5%), Walking Downstairs -> Walking Upstairs 58 (24.3%), Laying -> Standing 31 (8.0%)
- **RBF-SVM**: Sitting -> Standing 77 (21.6%), Walking Downstairs -> Walking Upstairs 32 (13.4%), Standing -> Sitting 14 (3.5%)

## Activity F1 by model

| Activity | Random Forest | KNN | RBF-SVM |
|---|---:|---:|---:|
| Walking | 0.988 | 0.967 | 0.990 |
| Walking Upstairs | 0.887 | 0.884 | 0.942 |
| Walking Downstairs | 0.857 | 0.830 | 0.910 |
| Sitting | 0.880 | 0.742 | 0.858 |
| Standing | 0.897 | 0.819 | 0.891 |
| Laying | 0.999 | 0.937 | 0.992 |

## Errors shared by all models

| Activity | Samples | Wrong for no model | Wrong for all 3 |
|---|---:|---:|---:|
| Walking | 298 | 285 | 0 |
| Walking Upstairs | 262 | 257 | 0 |
| Walking Downstairs | 239 | 166 | 37 |
| Sitting | 356 | 209 | 37 |
| Standing | 400 | 363 | 6 |
| Laying | 388 | 342 | 0 |

## Participants (hardest first)

| Participant | Samples | Random Forest F1 | KNN F1 | RBF-SVM F1 | Nearest-centroid error |
|---:|---:|---:|---:|---:|---:|
| 25 | 409 | 0.768 | 0.719 | 0.846 | 45.0% |
| 28 | 382 | 0.933 | 0.831 | 0.916 | 25.4% |
| 21 | 408 | 0.934 | 0.884 | 0.944 | 15.0% |
| 17 | 368 | 0.961 | 0.885 | 0.963 | 19.6% |
| 27 | 376 | 0.988 | 0.979 | 0.991 | 4.8% |

## Least separated activity pairs (training data)

| Pair | Same group | Separation |
|---|---|---:|
| Sitting / Standing | yes | 0.34 |
| Walking / Walking Downstairs | yes | 0.60 |
| Sitting / Laying | yes | 0.61 |
| Walking / Walking Upstairs | yes | 0.62 |
| Standing / Laying | yes | 0.80 |
