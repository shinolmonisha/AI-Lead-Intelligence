# Interview notes

**One-minute pitch.** I predict 30-day conversion from interaction history up to a snapshot date, calibrate the
probability, derive engagement status from rules on observed silence, explain each score with SHAP, and use an LLM
only to draft messages, with guardrails. The score ranks the work queue; people make the decisions.

**Why logistic regression won.** It topped validation PR-AUC against random forest and gradient boosting, is
well calibrated, and is easy to explain. With synthetic data built from smooth relationships this is expected.
On real data I would expect gradient boosting to compete, and I would re-run the same comparison.

**Why not accuracy?** About 88% of leads do not convert, so "nobody converts" scores 88%. I use PR-AUC, recall,
precision, F1 and calibration.

**Leakage, concretely.** (1) Features only use events at or before the snapshot. (2) Time split with a gap equal to the
label window. (3) `post_sale_calls` is filled in after the sale: adding it gives AUC about 0.99, which is
the warning sign. (4) Imputation fitted on train only.

**Advanced challenge.** A lead scoring High goes silent. Each ignored follow-up lowers the recomputed probability and
raises the unanswered streak; status moves Active, Cooling, Disengaged, Dormant; a silent lead cannot stay High; the strategy
changes from "call within 24 hours" to "stop repeating, change channel" to a reactivation check-in.

**Fairness with incomplete history.** Missing is not zero; confidence flag; "Needs data" instead of "Low";
no sensitive attributes; per-segment checks; stress test deleting history; human review.

**Weaknesses to admit.** Synthetic data. Precision about 46% at the chosen threshold. Ranking quality drops when
much history is missing (see stress test). Engagement thresholds (30 days, 3 ignored) are business rules to tune.
The in-memory API store resets on restart; production would use a database.

**Likely questions.** Why a sigmoid calibrator? Small validation set, fewer parameters than isotonic.
Why SHAP on the base model? Calibration is a monotonic mapping, so factor direction is unchanged.
How would you monitor drift? Track score distribution, calibration and conversion rate by month, retrain on a schedule.
