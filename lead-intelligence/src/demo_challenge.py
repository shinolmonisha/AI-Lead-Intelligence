"""Advanced challenge: a high-probability lead stops responding. Run: python -m src.demo_challenge"""
import pandas as pd

from . import engine
from .config import REPORTS


def pick_lead(leads, events):
    scored = engine.score(leads, events, with_factors=False)
    good = scored[(scored.priority == "High") & (scored.engagement_status == "Active")
                  & (scored.data_confidence == "High")]
    # a typical strong lead, not the most extreme one
    good = good.sort_values("conversion_probability")
    return good.iloc[len(good) // 2]["lead_id"]


def timeline(leads, events, lead_id):
    lead = leads[leads.lead_id == lead_id]
    start = lead["snapshot_date"].iloc[0]
    ev = events[(events.lead_id == lead_id) & (events.timestamp <= start)]
    full = engine.silent_followups(ev, lead_id, start, attempts=7)
    rows = []
    for days in (0, 6, 11, 16, 21, 31, 36):
        r = engine.score(lead, full, as_of=start + pd.Timedelta(days=days)).iloc[0]
        rows.append(dict(day=days, probability=r.conversion_probability, ignored_in_a_row=r.unanswered_streak,
                         status=r.engagement_status, priority=r.priority, strategy=r.strategy))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from .train import table
    leads, events = engine.load_data()
    lead_id = pick_lead(leads, events)
    t = timeline(leads, events, lead_id)
    print(lead_id)
    print(t.drop(columns="strategy").to_string(index=False))
    (REPORTS / "advanced_challenge.md").write_text(f"""# Advanced challenge

## A strong lead goes silent (lead {lead_id}, simulated follow-ups)
{table(t)}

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
""")
