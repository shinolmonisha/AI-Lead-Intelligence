# Model evaluation and error analysis

Final model: **LogisticRegression (unweighted)**, sigmoid-calibrated. Test period was not used for any choice.

## Test results
| precision | recall | f1 | roc_auc | pr_auc | brier | accuracy | ece | accuracy_at_0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.463 | 0.566 | 0.509 | 0.840 | 0.490 | 0.078 | 0.874 | 0.011 | 0.895 |

- ROC-AUC 95% bootstrap interval: 0.807 to 0.869
- Manual lead score ROC-AUC on the same leads: 0.617
- Predicting "nobody converts" already gets accuracy 0.885, so accuracy alone is misleading.

![curves](evaluation_curves.png)

## Confusion matrix
| | predicted no | predicted yes |
| --- | --- | --- |
| actual no | 1165 | 109 |
| actual yes | 72 | 94 |

## What the errors look like (average feature values)
| outcome | call_answer_rate | reply_rate | avg_response_time_hrs | unanswered_streak | days_since_last_response | n_followups |
| --- | --- | --- | --- | --- | --- | --- |
| false negative | 0.56 | 0.48 | 2.50 | 1.24 | 15.88 | 6.50 |
| false positive | 0.90 | 0.72 | 1.28 | 0.16 | 4.60 | 7.58 |
| true negative | 0.45 | 0.25 | 3.26 | 2.28 | 24.31 | 5.89 |
| true positive | 0.88 | 0.75 | 0.92 | 0.21 | 5.31 | 8.78 |

False positives are leads that behaved like buyers but did not buy. False negatives are buyers who
showed little engagement before the snapshot.

## Performance by segment
| slice | n | actual_rate | predicted_rate | precision | recall | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| history=short | 210 | 0.038 | 0.055 | 0.500 | 0.250 | 0.880 |
| history=medium | 737 | 0.077 | 0.093 | 0.324 | 0.386 | 0.803 |
| history=long | 493 | 0.205 | 0.184 | 0.534 | 0.693 | 0.829 |
| enquiry_category=course | 497 | 0.095 | 0.117 | 0.400 | 0.638 | 0.851 |
| enquiry_category=demo | 315 | 0.159 | 0.134 | 0.589 | 0.660 | 0.846 |
| enquiry_category=partnership | 106 | 0.104 | 0.107 | 0.333 | 0.273 | 0.773 |
| enquiry_category=pricing | 348 | 0.141 | 0.141 | 0.431 | 0.510 | 0.825 |
| enquiry_category=support | 174 | 0.052 | 0.057 | 0.600 | 0.333 | 0.799 |
| source=ads | 308 | 0.094 | 0.120 | 0.400 | 0.621 | 0.866 |
| source=event | 127 | 0.110 | 0.096 | 0.417 | 0.357 | 0.879 |
| source=referral | 172 | 0.169 | 0.170 | 0.524 | 0.759 | 0.872 |
| source=social | 294 | 0.119 | 0.111 | 0.568 | 0.714 | 0.898 |
| source=unknown | 56 | 0.089 | 0.142 | 0.333 | 0.600 | 0.851 |
| source=website | 483 | 0.112 | 0.108 | 0.412 | 0.389 | 0.765 |
| city_tier=tier1 | 628 | 0.131 | 0.121 | 0.494 | 0.537 | 0.830 |
| city_tier=tier2 | 473 | 0.095 | 0.118 | 0.435 | 0.667 | 0.867 |
| city_tier=tier3 | 339 | 0.115 | 0.116 | 0.444 | 0.513 | 0.828 |

Small segments have noisy metrics. Compare `actual_rate` with `predicted_rate` to spot over- or under-scoring.

## Incomplete history stress test
| history_removed | roc_auc | brier | mean_predicted | actual |
| --- | --- | --- | --- | --- |
| 0% | 0.840 | 0.078 | 0.119 | 0.115 |
| 25% | 0.838 | 0.078 | 0.108 | 0.115 |
| 50% | 0.809 | 0.083 | 0.093 | 0.115 |
| 75% | 0.755 | 0.092 | 0.072 | 0.115 |

As history is removed, ranking quality and probability accuracy change as shown. This is why every
prediction carries a confidence flag.
