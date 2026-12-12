"""Paths and business rules kept in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"
SEED = 42
LABEL_WINDOW_DAYS = 30      # target: converts within 30 days AFTER the snapshot

# Priority bands on the CALIBRATED probability
HIGH_PROB, MEDIUM_PROB = 0.40, 0.18

# Engagement rules
DORMANT_DAYS = 30           # no customer response for this long
DISENGAGED_STREAK = 3       # outbound attempts ignored in a row
COOLING_DAYS, COOLING_STREAK = 10, 2

CATEGORIES = ["course", "demo", "pricing", "partnership", "support"]
SOURCES = ["website", "referral", "social", "ads", "event"]
