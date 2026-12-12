import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import engine, llm
from src.features import build_features

client = TestClient(app)


@pytest.fixture(scope="module")
def data():
    return engine.load_data()


def test_dataset_size(data):
    leads, events = data
    assert len(leads) >= 5000 and len(events) >= 5000
    assert leads.lead_id.is_unique


def test_future_events_do_not_change_features(data):
    leads, events = data
    lead = leads.head(20)
    ev = events[events.lead_id.isin(lead.lead_id)]
    future = ev.assign(timestamp=ev.timestamp + pd.Timedelta(days=1000))
    pd.testing.assert_frame_equal(build_features(lead, ev), build_features(lead, pd.concat([ev, future])))


def test_predict_endpoint():
    body = dict(created_at="2026-11-01T10:00:00", as_of="2026-11-20T10:00:00", enquiry_category="demo",
                source="referral",
                events=[dict(timestamp="2026-11-18T10:00:00", type="call", direction="outbound",
                             duration_sec=300, responded=True)])
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert 0 <= r.json()["conversion_probability"] <= 1 and r.json()["factors"]


def test_predict_with_no_history():
    r = client.post("/predict", json=dict(created_at="2026-11-19T10:00:00", as_of="2026-11-20T10:00:00"))
    assert r.status_code == 200
    assert r.json()["data_confidence"] == "Low" and r.json()["priority"] != "Low"


def test_bad_input_rejected():
    assert client.post("/predict", json={"created_at": "not-a-date"}).status_code == 422
    assert client.get("/leads/NOPE").status_code == 404


def test_silence_lowers_priority(data):
    from src.demo_challenge import pick_lead
    lead_id = pick_lead(*data)
    before_after = client.post(f"/leads/{lead_id}/events", json=[
        dict(timestamp=f"2027-01-{d:02d}T10:00:00", type="message", direction="outbound",
             responded=False, read=False) for d in (2, 7, 12, 17)]).json()
    before, after = before_after["before"], before_after["after"]
    assert after["conversion_probability"] < before["conversion_probability"]
    assert after["priority"] != "High" and after["engagement_status"] != "Active"


def test_opt_out_never_contacted():
    rec = llm.recommend({"strategy": "Do not contact: customer has opted out."})
    assert rec["channel"] == "none" and rec["message"] == ""


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


RESULT = dict(enquiry_category="demo", source="referral", engagement_status="Dormant",
              days_since_last_response=40, strategy="Check in once.", factors=[])


@pytest.mark.parametrize("message,used_llm", [("Hi {name}, shall we set up your demo?", True),
                                             ("Hi {name}, get 50% discount today!", False)])
def test_llm_output_is_checked(monkeypatch, message, used_llm):
    import json
    monkeypatch.setenv("LLM_API_KEY", "test")
    reply = json.dumps(dict(channel="email", subject="Demo", message=message, reason="r"))
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResponse(reply))
    assert llm.recommend(RESULT)["source"].startswith("llm:") is used_llm
