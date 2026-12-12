# Model comparison (validation period)

| model | precision | recall | f1 | roc_auc | pr_auc | brier | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression (unweighted) | 0.433 | 0.506 | 0.466 | 0.830 | 0.453 | 0.083 | 0.863 |
| LogisticRegression (balanced) | 0.433 | 0.506 | 0.466 | 0.831 | 0.442 | 0.167 | 0.863 |
| RandomForest (balanced) | 0.416 | 0.528 | 0.465 | 0.816 | 0.440 | 0.155 | 0.856 |
| HistGradientBoosting (unweighted) | 0.449 | 0.449 | 0.449 | 0.812 | 0.434 | 0.085 | 0.870 |
| HistGradientBoosting (balanced) | 0.389 | 0.472 | 0.426 | 0.807 | 0.424 | 0.144 | 0.850 |
| RandomForest (unweighted) | 0.376 | 0.562 | 0.450 | 0.810 | 0.415 | 0.087 | 0.838 |

Selected on PR-AUC (suits imbalanced data): **LogisticRegression (unweighted)**.

Class imbalance: each algorithm was trained with and without balanced class weights. The decision
threshold (0.264) is tuned for F1 on validation instead of using 0.5.
