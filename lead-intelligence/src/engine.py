"""Scoring: probability + engagement status -> priority, explanation, strategy."""
import functools

import joblib
import numpy as np
import pandas as pd
import shap

from . import config as C
from .features import CATEGORICAL, build_features, clean_events, completeness

LABELS = {
    "lead_age_days": "Days since lead was created", "n_enquiries": "Enquiries made",
    "n_calls": "Calls made", "call_answer_rate": "Share of calls answered",
    "avg_call_duration": "Average call length (sec)", "n_messages": "Messages sent",
    "read_rate": "Share of messages read", "reply_rate": "Share of messages replied to",
    "click_rate": "Share of messages clicked", "avg_response_time_hrs": "Average reply time (hours)",
    "n_followups": "Follow-ups made", "unanswered_streak": "Follow-ups ignored in a row",
    "days_since_last_response": "Days since customer last responded",
    "responses_14d": "Responses in last 14 days", "recent_response_share": "Share of responses that are recent",
    "enquiry_category": "Enquiry category", "source": "Lead source",
}


@functools.lru_cache(maxsize=1)
def bundle():
    path = C.MODELS / "lead_model.joblib"
    if not path.exists():
        raise FileNotFoundError("Model not found. Run: python -m src.train")
    b = joblib.load(path)
    prep, est = b["base"].named_steps["prep"], b["base"].named_steps["model"]
    names = list(prep.get_feature_names_out())
    bg = prep.transform(b["background"])
    if hasattr(est, "coef_"):
        explainer = shap.LinearExplainer(est, shap.maskers.Independent(bg, max_samples=len(bg)))
    else:
        explainer = shap.TreeExplainer(est)
    return {**b, "prep": prep, "names": names, "explainer": explainer}


def _source_feature(name):
    """Map a transformed column (one-hot / missing flag) back to its raw feature."""
    name = name.split("__", 1)[1].replace("missingindicator_", "")
    for c in CATEGORICAL:
        if name.startswith(c + "_"):
            return c
    return name


def explain(X, top=5):
    b = bundle()
    values = b["explainer"].shap_values(b["prep"].transform(X))
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    groups = [_source_feature(n) for n in b["names"]]
    out = []
    for i, row in enumerate(values):
        total = pd.Series(row).groupby(groups).sum()
        factors = []
        for feat in total.abs().sort_values(ascending=False).index[:top]:
            raw = X.iloc[i][feat]
            shown = "not available" if pd.isna(raw) else (raw if isinstance(raw, str) else round(float(raw), 2))
            factors.append(dict(factor=LABELS.get(feat, feat), value=shown,
                                effect="raises" if total[feat] > 0 else "lowers",
                                impact=round(float(total[feat]), 3)))
        out.append(factors)
    return out


def engagement_status(row):
    days, streak = row["days_since_last_response"], row["unanswered_streak"]
    if days >= C.DORMANT_DAYS:
        return "Dormant"
    if streak >= C.DISENGAGED_STREAK and days >= 7:
        return "Disengaged"
    if days >= C.COOLING_DAYS or streak >= C.COOLING_STREAK:
        return "Cooling"
    return "Active"


def priority(prob, status, confidence):
    """Probability sets the band; observed silence can only pull it down."""
    level = 2 if prob >= C.HIGH_PROB else 1 if prob >= C.MEDIUM_PROB else 0
    if status in ("Disengaged", "Dormant"):
        level = min(level, 1)          # a silent lead is never "High"
    if confidence == "Low" and level == 0 and status == "Active":
        return "Needs data"            # do not write off a lead we barely know
    return ["Low", "Medium", "High"][level]


def strategy(row, prob, status, opted_out=False):
    if opted_out:
        return "Do not contact: customer has opted out."
    if status == "Active":
        return ("Call within 24 hours and propose a concrete next step." if prob >= C.HIGH_PROB
                else "Continue the normal nurture sequence; share relevant material.")
    if status == "Cooling":
        return "Send one value-led message on the channel they used most; avoid repeated calls."
    read = 0 if pd.isna(row["read_rate"]) else row["read_rate"]
    channel = "a short message" if read >= .4 else "a different channel (e.g. email) at a different time of day"
    if status == "Disengaged":
        return f"Stop repeating the same follow-up. Wait 3-5 days, then send {channel} with one new, useful item."
    return f"Add to a reactivation campaign: one check-in via {channel}; if ignored, pause for 60 days."


def score(leads, events, as_of=None, with_factors=True):
    """leads: lead_id, enquiry_category, source, created_at (+ opted_out). Returns one row per lead."""
    leads = leads.copy()
    if as_of is not None:
        leads["snapshot_date"] = pd.Timestamp(as_of)
    elif "snapshot_date" not in leads:
        leads["snapshot_date"] = pd.Timestamp.now()
    leads = leads.drop_duplicates("lead_id").reset_index(drop=True)
    X = build_features(leads, events).reset_index(drop=True)
    prob = bundle()["model"].predict_proba(X)[:, 1]
    factors = explain(X) if with_factors else [None] * len(X)
    results = []
    for i, (_, row) in enumerate(X.iterrows()):
        status, conf = engagement_status(row), completeness(row)
        opted = bool(leads.get("opted_out", pd.Series(0, index=leads.index)).fillna(0).iloc[i])
        results.append(dict(
            lead_id=leads["lead_id"].iloc[i], conversion_probability=round(float(prob[i]), 4),
            priority=priority(prob[i], status, conf), engagement_status=status, data_confidence=conf,
            reactivation_candidate=status in ("Disengaged", "Dormant") and not opted,
            strategy=strategy(row, prob[i], status, opted),
            days_since_last_response=round(float(row["days_since_last_response"]), 1),
            unanswered_streak=int(row["unanswered_streak"]),
            enquiry_category=row["enquiry_category"], source=row["source"], factors=factors[i]))
    return pd.DataFrame(results)


def load_data():
    leads = pd.read_csv(C.DATA / "clean_leads.csv", parse_dates=["created_at", "snapshot_date"])
    events = clean_events(pd.read_csv(C.DATA / "clean_interactions.csv"))
    return leads, events


def silent_followups(events, lead_id, start, attempts=4, gap_days=5):
    """Simulate the advanced challenge: outbound attempts that get no response."""
    rows = []
    for k in range(1, attempts + 1):
        kind = "call" if k % 2 else "message"
        rows.append(dict(lead_id=lead_id, timestamp=pd.Timestamp(start) + pd.Timedelta(days=gap_days * k),
                         type=kind, direction="outbound", responded=0,
                         duration_sec=0 if kind == "call" else None,
                         read=0 if kind == "message" else None, clicked=0 if kind == "message" else None))
    return pd.concat([events[events["lead_id"] == lead_id], pd.DataFrame(rows)], ignore_index=True)
