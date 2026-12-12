# Explainability report

## Global drivers
| feature | pr_auc_drop |
| --- | --- |
| avg_call_duration | 0.0558 |
| enquiry_category | 0.0419 |
| avg_response_time_hrs | 0.0419 |
| call_answer_rate | 0.0342 |
| source | 0.0265 |
| reply_rate | 0.0195 |
| n_messages | 0.0134 |
| click_rate | 0.0115 |
| n_enquiries | 0.0090 |
| lead_age_days | 0.0079 |

![importance](feature_importance.png)

Correlated features (several measure engagement) share credit, so a small value does not mean a
feature is useless. An overall follow-up response rate was removed because it duplicated the call
answer and message reply rates and made explanations contradictory (validation PR-AUC did not drop).

## Per-prediction explanations
Every prediction returns its top factors, computed with SHAP on the underlying model (before
calibration, which is monotonic here and does not change the direction of a factor). A factor shows
what moved the model's score; it is not proof of cause.
