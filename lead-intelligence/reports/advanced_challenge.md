# Advanced challenge

## A strong lead goes silent (lead L06253, simulated follow-ups)
| day | probability | ignored_in_a_row | status | priority | strategy |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.517 | 0 | Active | High | Call within 24 hours and propose a concrete next step. |
| 6 | 0.405 | 1 | Active | High | Call within 24 hours and propose a concrete next step. |
| 11 | 0.355 | 2 | Cooling | Medium | Send one value-led message on the channel they used most; avoid repeated calls. |
| 16 | 0.282 | 3 | Disengaged | Medium | Stop repeating the same follow-up. Wait 3-5 days, then send a short message with one new, useful item. |
| 21 | 0.257 | 4 | Disengaged | Medium | Stop repeating the same follow-up. Wait 3-5 days, then send a short message with one new, useful item. |
| 31 | 0.195 | 6 | Dormant | Medium | Add to a reactivation campaign: one check-in via a short message; if ignored, pause for 60 days. |
| 36 | 0.162 | 7 | Dormant | Low | Add to a reactivation campaign: one check-in via a short message; if ignored, pause for 60 days. |

The probability is recalculated from the new history, the status changes from rules on observed
silence, and a silent lead cannot stay "High". The strategy changes with the status.

## Avoiding unfair or misleading predictions when history is incomplete
1. **Missing is not zero.** Unknown rates stay empty, are imputed with train medians and flagged to the model.
2. **Confidence is shown.** Every score has High / Medium / Low data confidence.
3. **No silent write-offs.** A low-confidence, active lead is marked "Needs data" instead of "Low".
4. **No sensitive inputs.** No age, gender, religion or name. `city_tier` is kept out of the model and only audited.
5. **Segment checks.** Predicted and actual rates are compared per segment (see error analysis).
6. **Stress test.** Performance is measured after deleting parts of the history (see error analysis).
7. **Human in the loop.** Scores order the work queue; they do not reject anyone. Opt-outs are never contacted.
8. **Honest limit.** The data is synthetic. Before real use, retrain and re-validate on real CRM data and monitor drift.

Known gaps: sources and categories with few examples are less reliable, and leads that were never
contacted look "silent" only because nobody tried.
