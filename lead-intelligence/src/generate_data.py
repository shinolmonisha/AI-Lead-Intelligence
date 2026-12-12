"""Synthetic CRM data: one lead table + one time-stamped interaction log.

A hidden 'intent' drives both behaviour and conversion; the model never sees it.
Data is deliberately dirty so that cleaning has something real to do.
"""
import numpy as np
import pandas as pd

from .config import CATEGORIES, DATA, SEED, SOURCES

N_LEADS = 8000


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n=N_LEADS, seed=SEED):
    rng = np.random.default_rng(seed)
    leads, events = [], []
    start = pd.Timestamp("2025-09-01")
    for i in range(n):
        lid = f"L{i:05d}"
        category = rng.choice(CATEGORIES, p=[.32, .22, .24, .08, .14])
        source = rng.choice(SOURCES, p=[.35, .12, .22, .22, .09])
        intent = rng.normal()
        snapshot = start + pd.Timedelta(days=int(rng.integers(0, 390)), hours=18)
        age = int(rng.integers(5, 91))
        created = snapshot - pd.Timedelta(days=age)

        # some leads go quiet part-way through; low intent makes this more likely
        silent = rng.random() < sigmoid(-0.9 - 0.9 * intent)
        quiet_after = age * rng.uniform(.15, .75) if silent else age + 1

        n_touch = 1 + rng.poisson(np.clip(4 + 1.4 * intent + age / 25, 1, 14))
        days = np.sort(rng.uniform(0, age, n_touch))
        events.append(dict(lead_id=lid, timestamp=created, type="enquiry", direction="inbound"))
        for d in days:
            ts = created + pd.Timedelta(days=float(d))
            engaged = d <= quiet_after
            kind = rng.choice(["call", "message", "enquiry"], p=[.35, .55, .10])
            if kind == "enquiry":
                if engaged and rng.random() < sigmoid(intent):
                    events.append(dict(lead_id=lid, timestamp=ts, type="enquiry", direction="inbound"))
                continue
            e = dict(lead_id=lid, timestamp=ts, type=kind, direction="outbound")
            if kind == "call":
                ok = engaged and rng.random() < sigmoid(.5 + .9 * intent)
                e["responded"] = int(ok)
                e["duration_sec"] = round(float(rng.lognormal(4.9 + .45 * intent, .5))) if ok else 0
            else:
                read = engaged and rng.random() < sigmoid(1.0 + .8 * intent)
                ok = read and rng.random() < sigmoid(-.1 + 1.0 * intent)
                e.update(read=int(read), responded=int(ok),
                         clicked=int(read and rng.random() < sigmoid(-1.4 + .9 * intent)))
                if ok:
                    e["response_time_min"] = round(float(rng.lognormal(5.0 - .8 * intent, .8)), 1)
            events.append(e)

        cat_effect = {"demo": .55, "pricing": .45, "course": 0, "partnership": -.2, "support": -.9}[category]
        src_effect = {"referral": .6, "event": .2, "website": 0, "social": -.2, "ads": -.3}[source]
        logit = -2.75 + 1.65 * intent + cat_effect + src_effect - 1.8 * silent + rng.normal(0, .35)
        converted = int(rng.random() < sigmoid(logit))

        leads.append(dict(
            lead_id=lid, created_at=created, snapshot_date=snapshot,
            source=source, enquiry_category=category,
            city_tier=rng.choice(["tier1", "tier2", "tier3"], p=[.45, .33, .22]),
            opted_out=int(rng.random() < .03),
            # weak, subjective score a salesperson typed in: baseline only
            manual_lead_score=int(np.clip(50 + 10 * intent + rng.normal(0, 22), 0, 100)),
            # LEAKY on purpose: only filled in after the outcome is known
            post_sale_calls=int(rng.poisson(2.5)) if converted else int(rng.random() < .04),
            converted=converted,
        ))
    leads, events = pd.DataFrame(leads), pd.DataFrame(events)

    # ---- inject real-world mess ----
    idx = rng.choice(len(leads), int(.04 * len(leads)), replace=False)
    leads.loc[idx, "source"] = None
    idx = rng.choice(len(leads), int(.05 * len(leads)), replace=False)
    leads.loc[idx, "enquiry_category"] = "  " + leads.loc[idx, "enquiry_category"].str.upper()
    leads = pd.concat([leads, leads.sample(120, random_state=seed)], ignore_index=True)

    calls = events.index[events.type == "call"]
    events.loc[rng.choice(calls, int(.01 * len(calls)), replace=False), "duration_sec"] = -1
    events.loc[rng.choice(calls, int(.02 * len(calls)), replace=False), "duration_sec"] = np.nan
    events = pd.concat([events, events.sample(600, random_state=seed)], ignore_index=True)
    return leads, events.sort_values(["lead_id", "timestamp"]).reset_index(drop=True)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    leads, events = generate()
    leads.to_csv(DATA / "raw_leads.csv", index=False)
    events.to_csv(DATA / "raw_interactions.csv", index=False)
    print(f"raw leads: {len(leads):,} | raw interactions: {len(events):,}")
