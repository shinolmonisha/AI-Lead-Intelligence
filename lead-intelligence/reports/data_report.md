# Data cleaning and feature engineering

| Step | Before | After |
| --- | --- | --- |
| Lead rows (duplicates removed) | 8,120 | 8,000 |
| Interaction rows (duplicates removed) | 61,178 | 60,578 |
| Distinct category spellings | 10 | 5 |
| Negative call durations | 197 | 0 |
| Missing lead source (kept as "unknown") | 321 | 0 |

Positive (converted) rate: **11.9%**, so the classes are imbalanced.

## Features (17)
- `lead_age_days`
- `n_enquiries`
- `n_calls`
- `call_answer_rate`
- `avg_call_duration`
- `n_messages`
- `read_rate`
- `reply_rate`
- `click_rate`
- `avg_response_time_hrs`
- `n_followups`
- `unanswered_streak`
- `days_since_last_response`
- `responses_14d`
- `recent_response_share`
- `enquiry_category`
- `source`

## Leakage controls
- Only events at or before each lead's `snapshot_date` are used. The label covers the 30 days after it.
- Time-ordered split with a 30-day gap: train 4,578, validation 752, test 1,440. Leads dated inside a gap are left out.
- Call durations are capped at 600 seconds so single outliers cannot dominate.
- Imputation and scaling are fitted on train only (inside the pipeline).
- `post_sale_calls` is excluded: it is filled in after the outcome. Including it gives ROC-AUC 0.987, against 0.840 without it.
- `manual_lead_score` is not a feature; it is only the baseline to beat.
- `city_tier` is not a feature; it is only used to check for uneven errors.
