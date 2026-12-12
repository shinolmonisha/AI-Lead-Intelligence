"""Cleaning + feature engineering. The SAME code serves training, API and dashboard."""
import numpy as np
import pandas as pd

from .config import CATEGORIES, SOURCES

NUMERIC = [
    "lead_age_days", "n_enquiries",
    "n_calls", "call_answer_rate", "avg_call_duration",
    "n_messages", "read_rate", "reply_rate", "click_rate", "avg_response_time_hrs",
    "n_followups", "unanswered_streak",
    "days_since_last_response", "responses_14d", "recent_response_share",
]
CATEGORICAL = ["enquiry_category", "source"]
FEATURES = NUMERIC + CATEGORICAL
MAX_CALL_SEC = 600          # cap outliers so one very long call cannot dominate a score
EVENT_COLS = ["lead_id", "timestamp", "type", "direction", "duration_sec",
              "responded", "read", "clicked", "response_time_min"]


def clean_leads(leads):
    df = leads.copy()
    df["enquiry_category"] = df["enquiry_category"].astype("string").str.strip().str.lower()
    df["enquiry_category"] = df["enquiry_category"].where(df["enquiry_category"].isin(CATEGORIES), "unknown").astype(object)
    df["source"] = df["source"].astype("string").str.strip().str.lower()
    df["source"] = df["source"].where(df["source"].isin(SOURCES), "unknown").astype(object)
    for c in ("created_at", "snapshot_date"):
        if c in df:
            df[c] = pd.to_datetime(df[c], format="ISO8601")
    return df.drop_duplicates("lead_id").reset_index(drop=True)


def clean_events(events):
    df = events.reindex(columns=EVENT_COLS).drop_duplicates().copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    for c in ["duration_sec", "responded", "read", "clicked", "response_time_min"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df["duration_sec"] < 0, "duration_sec"] = np.nan   # impossible -> missing
    return df


def build_features(leads, events):
    """One row per lead, using ONLY events at or before that lead's snapshot_date."""
    leads = clean_leads(leads)
    ev = clean_events(events).merge(leads[["lead_id", "snapshot_date"]], on="lead_id")
    ev = ev[ev["timestamp"] <= ev["snapshot_date"]].sort_values(["lead_id", "timestamp"])

    key = ev["lead_id"]
    out = ev["direction"] == "outbound"
    call, msg = (ev["type"] == "call") & out, (ev["type"] == "message") & out
    inbound = ev["type"] == "enquiry"
    response = inbound | (out & (ev["responded"] == 1))
    age = (ev["snapshot_date"] - ev["timestamp"]).dt.total_seconds() / 86400

    def total(s):
        return s.astype(float).groupby(key).sum()

    f = pd.DataFrame(index=pd.Index(leads["lead_id"], name="lead_id"))
    f["n_enquiries"] = total(inbound)
    f["n_calls"] = total(call)
    f["call_answer_rate"] = total(call & (ev["responded"] == 1)) / f["n_calls"]
    f["avg_call_duration"] = ev["duration_sec"].clip(upper=MAX_CALL_SEC).where(call & (ev["responded"] == 1)).groupby(key).mean()
    f["n_messages"] = total(msg)
    f["read_rate"] = total(msg & (ev["read"] == 1)) / f["n_messages"]
    f["reply_rate"] = total(msg & (ev["responded"] == 1)) / f["n_messages"]
    f["click_rate"] = total(msg & (ev["clicked"] == 1)) / f["n_messages"]
    f["avg_response_time_hrs"] = ev["response_time_min"].where(msg).groupby(key).mean() / 60
    f["n_followups"] = total(out)

    # trailing run of ignored outbound attempts
    block = response.astype(int).groupby(key).cumsum()
    last_block = block.groupby(key).transform("max")
    f["unanswered_streak"] = total(out & ~response & (block == last_block))

    f["days_since_last_response"] = age.where(response).groupby(key).min()
    f["responses_14d"] = total(response & (age <= 14))
    f["recent_response_share"] = f["responses_14d"] / total(response)

    meta = leads.set_index("lead_id")
    created = meta.get("created_at", ev.groupby("lead_id")["timestamp"].min())
    f["lead_age_days"] = (meta["snapshot_date"] - created.reindex(f.index)).dt.total_seconds() / 86400
    for c in CATEGORICAL:
        f[c] = meta[c]

    # counts are truly zero when absent; rates stay NaN ("we don't know")
    counts = ["n_enquiries", "n_calls", "n_messages", "n_followups", "unanswered_streak", "responses_14d"]
    f[counts] = f[counts].fillna(0)
    f["days_since_last_response"] = f["days_since_last_response"].fillna(f["lead_age_days"])
    return f[FEATURES]


def completeness(row):
    """How much evidence do we have? Drives the confidence flag, never the score."""
    touches = row["n_followups"] + row["n_enquiries"]
    missing = sum(pd.isna(row[c]) for c in ["call_answer_rate", "reply_rate", "source", "enquiry_category"])
    missing += sum(row[c] == "unknown" for c in CATEGORICAL)
    if touches < 3 or missing >= 3:
        return "Low"
    return "Medium" if touches < 6 or missing else "High"
