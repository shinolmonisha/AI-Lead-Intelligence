"""Run: streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from src import engine, llm
from src.config import REPORTS
from src.demo_challenge import timeline

st.set_page_config(page_title="Lead Intelligence", layout="wide")


@st.cache_data
def scored_leads():
    leads, events = engine.load_data()
    scored = engine.score(leads, events, with_factors=False).drop(columns="factors")
    scored["converted"] = leads["converted"].to_numpy()
    return leads, events, scored


leads, events, scored = scored_leads()
st.title("Lead Intelligence Dashboard")
st.caption("Synthetic data. Each lead is scored as of its own snapshot date.")

priorities = st.sidebar.multiselect("Priority", ["High", "Medium", "Low", "Needs data"])
statuses = st.sidebar.multiselect("Engagement status", ["Active", "Cooling", "Disengaged", "Dormant"])
categories = st.sidebar.multiselect("Enquiry category", sorted(scored.enquiry_category.unique()))
view = scored
for column, chosen in [("priority", priorities), ("engagement_status", statuses), ("enquiry_category", categories)]:
    if chosen:
        view = view[view[column].isin(chosen)]
if view.empty:
    st.warning("No leads match these filters.")
    st.stop()

overview, table_tab, detail, dormant, campaigns, performance = st.tabs(
    ["Segmentation", "Lead list", "Lead detail", "Dormant customers", "Reactivation campaigns", "Model performance"])

with overview:
    a, b, c, d = st.columns(4)
    a.metric("Leads", f"{len(view):,}")
    b.metric("High priority", f"{(view.priority == 'High').sum():,}")
    c.metric("Reactivation candidates", f"{view.reactivation_candidate.sum():,}")
    d.metric("Average conversion probability", f"{view.conversion_probability.mean():.1%}")
    left, right = st.columns(2)
    seg = view.groupby(["engagement_status", "priority"]).size().reset_index(name="leads")
    left.plotly_chart(px.bar(seg, x="engagement_status", y="leads", color="priority",
                             title="Engagement status by priority"), width="stretch")
    right.plotly_chart(px.histogram(view, x="conversion_probability", nbins=40,
                                    title="Predicted conversion probability"), width="stretch")
    by_cat = view.groupby("enquiry_category")[["conversion_probability", "converted"]].mean().reset_index()
    st.plotly_chart(px.bar(by_cat, x="enquiry_category", y=["conversion_probability", "converted"],
                           barmode="group", title="Predicted vs actual conversion rate (all periods)"),
                    width="stretch")

with table_tab:
    cols = ["lead_id", "conversion_probability", "priority", "engagement_status", "data_confidence",
            "days_since_last_response", "unanswered_streak", "enquiry_category", "source", "strategy"]
    ordered = view[cols].sort_values("conversion_probability", ascending=False)
    st.dataframe(ordered, width="stretch", hide_index=True)
    st.download_button("Download CSV", ordered.to_csv(index=False), "scored_leads.csv")

with detail:
    ranked = view.sort_values("conversion_probability", ascending=False)["lead_id"]
    lead_id = st.selectbox("Lead", ranked)
    lead = leads[leads.lead_id == lead_id]
    result = engine.score(lead, events[events.lead_id == lead_id]).iloc[0].to_dict()
    a, b, c, d = st.columns(4)
    a.metric("Probability", f"{result['conversion_probability']:.1%}")
    b.metric("Priority", result["priority"])
    c.metric("Status", result["engagement_status"])
    d.metric("Data confidence", result["data_confidence"])
    st.info(result["strategy"])

    st.subheader("Why this score")
    f = pd.DataFrame(result["factors"])
    st.plotly_chart(px.bar(f, x="impact", y="factor", orientation="h", color="effect",
                           hover_data=["value"]), width="stretch")
    st.dataframe(f.astype({"value": str}), hide_index=True, width="stretch")

    st.subheader("Reactivation message")
    if st.button("Generate recommendation"):
        st.session_state["rec"] = (lead_id, llm.recommend(result))
    saved = st.session_state.get("rec")
    if saved and saved[0] == lead_id:      # keep the draft visible when other widgets change
        rec = saved[1]
        st.write(f"**Channel:** {rec['channel']}  |  **Source:** {rec['source']}")
        st.write(f"**Subject:** {rec['subject']}")
        st.text_area("Draft message", rec["message"], height=110)
        st.caption(f"{rec['reason']} {rec['note']}")

    st.subheader("What if this lead stops responding?")
    if st.toggle("Simulate ignored follow-ups"):
        t = timeline(leads, events, lead_id)
        st.plotly_chart(px.line(t, x="day", y="probability", markers=True), width="stretch")
        st.dataframe(t, hide_index=True, width="stretch")

with dormant:
    silent = view[view.engagement_status.isin(["Dormant", "Disengaged"])]
    st.caption("Dormant: no response for 30+ days. Disengaged: 3+ follow-ups ignored in a row.")
    a, b, c, d = st.columns(4)
    a.metric("Dormant / disengaged", f"{len(silent):,}")
    b.metric("Share of leads", f"{len(silent) / len(view):.0%}")
    c.metric("Still promising (probability 18%+)", f"{(silent.conversion_probability >= 0.18).sum():,}")
    d.metric("Opted out", f"{len(silent) - silent.reactivation_candidate.sum():,}")
    if silent.empty:
        st.info("No dormant or disengaged leads for these filters.")
    else:
        left, right = st.columns(2)
        left.plotly_chart(px.histogram(silent, x="days_since_last_response", color="engagement_status", nbins=30,
                                       title="Days since last response"), width="stretch")
        by_cat = silent.groupby("enquiry_category").size().reset_index(name="leads")
        right.plotly_chart(px.bar(by_cat, x="enquiry_category", y="leads",
                                  title="Dormant / disengaged by enquiry category"), width="stretch")
        cols = ["lead_id", "engagement_status", "conversion_probability", "priority", "days_since_last_response",
                "unanswered_streak", "enquiry_category", "source", "strategy"]
        st.dataframe(silent[cols].sort_values("conversion_probability", ascending=False),
                     width="stretch", hide_index=True)

with campaigns:
    pool = view[view.reactivation_candidate].sort_values("conversion_probability", ascending=False)
    st.caption("Best reactivation targets first: silent leads with the highest conversion probability. "
               "Opted-out leads are excluded. Drafts need human review before sending.")
    st.metric("Reactivation candidates", f"{len(pool):,}")
    if pool.empty:
        st.info("No reactivation candidates for these filters.")
    else:
        n = st.slider("Number of drafts to generate", 1, min(10, len(pool)), min(5, len(pool)))
        if st.button("Generate campaign drafts"):
            ids = pool.head(n).lead_id
            batch = engine.score(leads[leads.lead_id.isin(ids)], events[events.lead_id.isin(ids)])
            drafts = []
            for _, r in batch.iterrows():
                rec = llm.recommend(r.to_dict())
                drafts.append(dict(lead_id=r.lead_id, status=r.engagement_status,
                                   probability=r.conversion_probability, channel=rec["channel"],
                                   subject=rec["subject"], message=rec["message"], source=rec["source"]))
            st.session_state["campaign"] = pd.DataFrame(drafts)
        if "campaign" in st.session_state:
            drafts = st.session_state["campaign"]
            st.dataframe(drafts, width="stretch", hide_index=True)
            st.download_button("Download drafts CSV", drafts.to_csv(index=False), "campaign_drafts.csv")
            if (drafts.source == "template").any():
                st.caption("Template messages used: set LLM_API_KEY to generate them with an LLM.")

with performance:
    m = json.loads((REPORTS / "metrics.json").read_text())
    st.write(f"**Model:** {m['best_model']} (calibrated), test period of {m['split']['test']:,} leads")
    cols = st.columns(5)
    for col, key in zip(cols, ["roc_auc", "pr_auc", "precision", "recall", "f1"]):
        col.metric(key.upper(), f"{m['test'][key]:.3f}")
    st.dataframe(pd.read_csv(REPORTS / "model_comparison.csv").round(3), hide_index=True, width="stretch")
    st.image(str(REPORTS / "evaluation_curves.png"))
    st.image(str(REPORTS / "feature_importance.png"), width=700)
