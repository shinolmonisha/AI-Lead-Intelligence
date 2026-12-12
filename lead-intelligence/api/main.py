"""Prediction API. Run: uvicorn api.main:app --reload   (docs at /docs)"""
from datetime import datetime
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import engine, llm
from src.features import EVENT_COLS

app = FastAPI(title="Lead Intelligence API", version="1.0")
_store = {}


def store():
    if not _store:
        _store["leads"], _store["events"] = engine.load_data()
    return _store


class Event(BaseModel):
    timestamp: datetime
    type: Literal["call", "message", "enquiry"]
    direction: Literal["inbound", "outbound"]
    duration_sec: Optional[float] = Field(None, ge=0)
    responded: Optional[bool] = None
    read: Optional[bool] = None
    clicked: Optional[bool] = None
    response_time_min: Optional[float] = Field(None, ge=0)


class LeadIn(BaseModel):
    lead_id: str = "new-lead"
    enquiry_category: Optional[str] = None
    source: Optional[str] = None
    created_at: datetime
    opted_out: bool = False
    as_of: Optional[datetime] = None
    events: list[Event] = []


def naive(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_convert(None) if ts.tzinfo else ts


def to_frame(lead_id, events):
    rows = [{**e.model_dump(), "lead_id": lead_id, "timestamp": naive(e.timestamp)} for e in events]
    return pd.DataFrame(rows, columns=EVENT_COLS)


def stored(lead_id):
    s = store()
    lead = s["leads"][s["leads"]["lead_id"] == lead_id]
    if lead.empty:
        raise HTTPException(404, "lead not found")
    return lead, s["events"][s["events"]["lead_id"] == lead_id]


def current(lead_id):
    """Score a stored lead as of its snapshot, or as of its newest event if later."""
    lead, ev = stored(lead_id)
    as_of = max(lead["snapshot_date"].iloc[0], ev["timestamp"].max())
    return engine.score(lead, ev, as_of=as_of).iloc[0].to_dict()


@app.get("/health")
def health():
    return {"status": "ok", "model": engine.bundle()["name"]}


@app.post("/predict")
def predict(lead: LeadIn):
    as_of = naive(lead.as_of or datetime.now())
    if naive(lead.created_at) > as_of:
        raise HTTPException(422, "created_at is after as_of")
    frame = pd.DataFrame([dict(lead_id=lead.lead_id, enquiry_category=lead.enquiry_category,
                               source=lead.source, created_at=naive(lead.created_at),
                               opted_out=int(lead.opted_out))])
    return engine.score(frame, to_frame(lead.lead_id, lead.events), as_of=as_of).iloc[0].to_dict()


@app.get("/leads/{lead_id}")
def get_lead(lead_id: str):
    return current(lead_id)


@app.post("/leads/{lead_id}/events")
def add_events(lead_id: str, events: list[Event]):
    """New interactions (or ignored follow-ups) arrive: update status, priority and strategy."""
    before = current(lead_id)
    s = store()
    s["events"] = pd.concat([s["events"], to_frame(lead_id, events)], ignore_index=True)
    return {"before": before, "after": current(lead_id)}


@app.get("/leads/{lead_id}/recommendation")
def recommendation(lead_id: str):
    result = current(lead_id)
    return {"lead": result, "recommendation": llm.recommend(result)}
