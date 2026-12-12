"""LLM reactivation messages. Works with any OpenAI-compatible endpoint (Groq, Gemini, OpenAI, Ollama)."""
import json
import os
import re

import requests

DEFAULT_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
BANNED = re.compile(r"\d+\s*%|discount|free\b|guarantee|last chance|offer expires|cashback", re.I)

SYSTEM = """You write re-engagement messages for a sales team.
Rules: use only the facts given. Never invent prices, discounts, deadlines or guarantees.
Never mention scores, tracking, or that the person ignored us. Be warm, short and give an easy way to say no.
Reply with JSON only: {"channel": "...", "subject": "...", "message": "...", "reason": "..."}
"message" is at most 70 words and starts with "Hi {name},"."""


def context(result):
    """Only non-identifying facts leave the system: no name, phone, email or lead id."""
    return dict(enquiry_category=result["enquiry_category"], lead_source=result["source"],
                engagement_status=result["engagement_status"],
                days_since_last_response=result["days_since_last_response"],
                recommended_strategy=result["strategy"],
                main_factors=[f"{f['factor']}: {f['value']}" for f in (result.get("factors") or [])[:3]])


def template(result, note):
    topic = result["enquiry_category"] if result["enquiry_category"] != "unknown" else "our services"
    return dict(channel="message", subject=f"Following up on your {topic} enquiry",
                message=(f"Hi {{name}}, you asked us about {topic} a while ago. If it is still useful, "
                         "we are happy to answer questions or set up a short call. If not, just reply "
                         "'stop' and we will not follow up."),
                reason=result["strategy"], source="template", note=note)


def recommend(result, timeout=30):
    if result["strategy"].startswith("Do not contact"):
        return dict(channel="none", subject="", message="", reason=result["strategy"], source="rule", note="")
    url = os.getenv("LLM_BASE_URL", DEFAULT_URL).rstrip("/")
    key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
    if not key:
        return template(result, "LLM_API_KEY not set, so no LLM was called.")
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    try:
        r = requests.post(f"{url}/chat/completions", timeout=timeout,
                          headers={"Authorization": f"Bearer {key}"},
                          json=dict(model=model, temperature=.4, messages=[
                              {"role": "system", "content": SYSTEM},
                              {"role": "user", "content": json.dumps(context(result))}]))
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        data = json.loads(text[text.index("{"):text.rindex("}") + 1])
        out = {k: str(data[k]) for k in ("channel", "subject", "message", "reason")}
    except Exception as exc:                      # network, quota, bad JSON
        return template(result, f"LLM call failed ({type(exc).__name__}); template used.")
    if BANNED.search(out["message"] + " " + out["subject"]):
        return template(result, "LLM draft rejected: it made a promise or offer not present in the data.")
    return {**out, "source": f"llm:{model}", "note": "Draft only. A person should review before sending."}
