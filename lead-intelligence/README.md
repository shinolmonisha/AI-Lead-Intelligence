# AI-Based Lead Scoring, Conversion Prediction and Reactivation System

Predicts which leads will convert in the next 30 days, flags dormant or disengaged leads,
explains every score, and drafts personalised reactivation messages with an LLM.
All data is synthetic.

## Run it (Python 3.11+)
```bash
pip install -r requirements.txt
python -m src.generate_data      # raw CSVs with deliberate mess (8,120 leads, ~61k interactions)
python -m src.train              # clean, features, compare models, calibrate, explain, reports
python -m src.demo_challenge     # advanced challenge: strong lead goes silent
python -m pytest -q              # 9 tests
uvicorn api.main:app --reload    # API, docs at http://localhost:8000/docs
streamlit run dashboard/app.py   # dashboard
```
Optional real LLM (any OpenAI-compatible endpoint; Groq by default):
```bash
export LLM_API_KEY=...   # optional: LLM_BASE_URL, LLM_MODEL
```
Without a key a safe template message is used and the output says so.

## Requirement map
| # | Requirement | Where |
| --- | --- | --- |
| 1 | 5,000+ synthetic records | `src/generate_data.py` (8,000 unique leads after cleaning, ~61k interactions) |
| 2 | Features: call duration, response time, message engagement, category, follow-up history | `src/features.py` |
| 3 | At least two models | `src/train.py`: logistic regression, random forest, gradient boosting, each with and without class weights |
| 4 | Conversion probability and priority | `src/engine.py` (`priority`) |
| 5 | Dormant / disengaged | `src/engine.py` (`engagement_status`) |
| 6 | LLM reactivation | `src/llm.py` |
| 7 | Per-prediction factors | SHAP in `src/engine.py` (`explain`) |
| 8 | Precision, recall, F1, ROC-AUC, calibration | `reports/evaluation_and_error_analysis.md` |
| 9 | Imbalance and leakage | `reports/data_report.md`, `reports/model_comparison.md` |
| 10 | Dashboard | `dashboard/app.py` |
| Adv. | Lead goes silent, fairness with incomplete data | `src/demo_challenge.py`, `reports/advanced_challenge.md` |

Deliverables: cleaned data `data/`, models `models/`, comparison `reports/model_comparison.md`,
API `api/main.py`, explainability `reports/explainability_report.md`, recommendation engine
`src/llm.py`, dashboard `dashboard/`, evaluation and errors `reports/evaluation_and_error_analysis.md`.

## Key design choices
- **Target:** converts within 30 days after a lead's snapshot date. Features use only events up to the snapshot.
- **Leakage:** time-ordered split with a 30-day gap; preprocessing fitted on train only; `post_sale_calls` (a
  post-outcome field) excluded. A test shows future events never change features.
- **Imbalance (about 12% positive):** class weights compared against none, PR-AUC used for selection,
  F1-tuned threshold on validation, and accuracy not trusted (predicting "nobody converts" gives 88%).
- **Calibration:** sigmoid calibration on validation, so a 0.4 means about 40%.
- **Priority:** the probability sets the band; observed silence can only lower it.
- **Dashboard tabs:** Segmentation, Lead list, Lead detail, Dormant customers, Reactivation campaigns, Model performance.
- **LLM safety:** no personal identifiers are sent, drafts that promise discounts are rejected, opted-out leads are never contacted.
- **Honest limit:** the data is synthetic, so real-world accuracy is unknown until validated on real CRM data.

## Results
Exact numbers are in `reports/metrics.json` (regenerated on each training run).
