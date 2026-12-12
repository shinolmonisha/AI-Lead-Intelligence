"""Train, compare, calibrate, explain and stress-test. Writes models/ and reports/."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DATA, LABEL_WINDOW_DAYS, MODELS, REPORTS, SEED
from .features import CATEGORICAL, FEATURES, NUMERIC, build_features, clean_events, clean_leads


def make_pipeline(model):
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler())])
    pre = ColumnTransformer([("num", num, NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    return Pipeline([("prep", pre), ("model", model)])


def candidates():
    for w in (None, "balanced"):
        tag = "balanced" if w else "unweighted"
        yield f"LogisticRegression ({tag})", LogisticRegression(C=.5, max_iter=3000, class_weight=w)
        yield f"RandomForest ({tag})", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=15, class_weight=w, random_state=SEED, n_jobs=-1)
        yield f"HistGradientBoosting ({tag})", HistGradientBoostingClassifier(
            learning_rate=.03, max_iter=250, max_leaf_nodes=15, min_samples_leaf=60,
            l2_regularization=1.0, class_weight=w, random_state=SEED)


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return dict(precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred),
                f1=f1_score(y, pred), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                brier=brier_score_loss(y, p), accuracy=accuracy_score(y, pred))


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean()
                     for i in range(bins) if (b == i).any()))


def table(df, floats=3):
    df = df.copy()
    for c in df.select_dtypes("float"):
        df[c] = df[c].map(lambda v: f"{v:.{floats}f}")
    rows = [list(df.columns), ["---"] * df.shape[1]] + df.astype(str).values.tolist()
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def main():
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    raw_leads = pd.read_csv(DATA / "raw_leads.csv")
    raw_events = pd.read_csv(DATA / "raw_interactions.csv")
    leads, events = clean_leads(raw_leads), clean_events(raw_events)
    X = build_features(raw_leads, raw_events).reset_index(drop=True)
    y = leads["converted"].to_numpy()

    leads.to_csv(DATA / "clean_leads.csv", index=False)
    events.to_csv(DATA / "clean_interactions.csv", index=False)
    X.assign(lead_id=leads["lead_id"], snapshot_date=leads["snapshot_date"], converted=y).to_csv(
        DATA / "model_features.csv", index=False)

    # ---- time-based split with a 30-day gap so no label window overlaps the next period ----
    snap = leads["snapshot_date"]
    val_start, test_start = snap.quantile(.65), snap.quantile(.82)
    gap = pd.Timedelta(days=LABEL_WINDOW_DAYS)
    tr = (snap < val_start - gap).to_numpy()
    va = ((snap >= val_start) & (snap < test_start - gap)).to_numpy()
    te = (snap >= test_start).to_numpy()
    Xtr, Xva, Xte, ytr, yva, yte = X[tr], X[va], X[te], y[tr], y[va], y[te]

    # ---- compare on validation only ----
    fitted, rows = {}, []
    for name, model in candidates():
        pipe = make_pipeline(model).fit(Xtr, ytr)
        p = pipe.predict_proba(Xva)[:, 1]
        fitted[name] = pipe
        rows.append(dict(model=name, **metrics(yva, p, best_threshold(yva, p))))
    comparison = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    best_name = comparison.loc[0, "model"]
    base = fitted[best_name]

    # ---- calibrate on validation, pick threshold on validation ----
    model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(Xva, yva)
    thr = best_threshold(yva, model.predict_proba(Xva)[:, 1])

    # ---- one final look at the untouched test period ----
    p_raw, p_te = base.predict_proba(Xte)[:, 1], model.predict_proba(Xte)[:, 1]
    test = metrics(yte, p_te, thr)
    test["ece"] = ece(yte, p_te)
    test["accuracy_at_0.5"] = accuracy_score(yte, p_te >= .5)
    rng = np.random.default_rng(SEED)
    boot = [roc_auc_score(yte[i], p_te[i]) for i in
            (rng.integers(0, len(yte), len(yte)) for _ in range(1000))]
    ci = np.percentile(boot, [2.5, 97.5])

    manual = leads["manual_lead_score"].to_numpy()[te]
    leaky = make_pipeline(LogisticRegression(max_iter=3000))
    leaky.set_params(prep__transformers=leaky.named_steps["prep"].transformers
                     + [("leak", "passthrough", ["post_sale_calls"])])
    Xl = X.assign(post_sale_calls=leads["post_sale_calls"].to_numpy())
    leak_auc = roc_auc_score(yte, leaky.fit(Xl[tr], ytr).predict_proba(Xl[te])[:, 1])

    # ---- plots ----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for label, p in [("model", p_te), ("manual score", manual / 100)]:
        fpr, tpr, _ = roc_curve(yte, p)
        ax[0].plot(fpr, tpr, label=f"{label} ({roc_auc_score(yte, p):.3f})")
        pr, rc, _ = precision_recall_curve(yte, p)
        ax[1].plot(rc, pr, label=label)
    for label, p in [("before calibration", p_raw), ("after calibration", p_te)]:
        frac, mean = calibration_curve(yte, p, n_bins=8, strategy="quantile")
        ax[2].plot(mean, frac, "o-", label=label)
    for a, t in zip(ax, ["ROC", "Precision-Recall", "Calibration"]):
        a.set_title(t)
    for a in (ax[0], ax[2]):
        a.plot([0, 1], [0, 1], "k:", lw=1)
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "evaluation_curves.png", dpi=130)
    plt.close(fig)

    # ---- global explainability ----
    imp = permutation_importance(model, Xte, yte, scoring="average_precision",
                                 n_repeats=10, random_state=SEED)
    importance = (pd.DataFrame({"feature": FEATURES, "pr_auc_drop": imp.importances_mean})
                  .sort_values("pr_auc_drop", ascending=False).reset_index(drop=True))
    fig, a = plt.subplots(figsize=(8, 6))
    a.barh(importance["feature"][::-1], importance["pr_auc_drop"][::-1])
    a.set_title("Permutation importance (drop in PR-AUC on test)")
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=130)
    plt.close(fig)

    # ---- error analysis ----
    pred = (p_te >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    groups = Xte.assign(y=yte, pred=pred, p=p_te, city_tier=leads["city_tier"].to_numpy()[te],
                        history=pd.cut(Xte["n_followups"] + Xte["n_enquiries"],
                                       [-1, 4, 8, 1e9], labels=["short", "medium", "long"]))
    slices = []
    for col in ["history", "enquiry_category", "source", "city_tier"]:
        for key, g in groups.groupby(col, observed=True):
            if len(g) >= 40 and g["y"].nunique() == 2:
                slices.append(dict(slice=f"{col}={key}", n=len(g), actual_rate=g["y"].mean(),
                                   predicted_rate=g["p"].mean(),
                                   precision=precision_score(g["y"], g["pred"], zero_division=0),
                                   recall=recall_score(g["y"], g["pred"]),
                                   roc_auc=roc_auc_score(g["y"], g["p"])))
    slices = pd.DataFrame(slices)
    outcome = np.select([(yte == 1) & (pred == 1), (yte == 0) & (pred == 1), (yte == 1) & (pred == 0)],
                        ["true positive", "false positive", "false negative"], "true negative")
    profile_cols = ["call_answer_rate", "reply_rate", "avg_response_time_hrs", "unanswered_streak",
                    "days_since_last_response", "n_followups"]
    profile = Xte[profile_cols].groupby(outcome).mean().rename_axis("outcome").reset_index()

    # ---- incomplete-history stress test: delete part of the log and rescore ----
    test_ids = set(leads.loc[te, "lead_id"])
    test_events = raw_events[raw_events["lead_id"].isin(test_ids)]
    test_leads = raw_leads[raw_leads["lead_id"].isin(test_ids)]
    y_by_id = leads.set_index("lead_id")["converted"]
    robustness = []
    for drop in (0, .25, .5, .75):
        Xm = build_features(test_leads, test_events.sample(frac=1 - drop, random_state=SEED))
        yy, p = y_by_id.loc[Xm.index].to_numpy(), model.predict_proba(Xm)[:, 1]
        robustness.append(dict(history_removed=f"{drop:.0%}", roc_auc=roc_auc_score(yy, p),
                               brier=brier_score_loss(yy, p), mean_predicted=p.mean(), actual=yy.mean()))
    robustness = pd.DataFrame(robustness)

    background = Xtr.sample(200, random_state=SEED)
    joblib.dump(dict(model=model, base=base, background=background, threshold=thr,
                     name=best_name), MODELS / "lead_model.joblib")
    summary = dict(best_model=best_name, threshold=thr, test=test, roc_auc_ci=list(ci),
                   manual_score_auc=roc_auc_score(yte, manual), leaky_auc=leak_auc,
                   split=dict(train=int(tr.sum()), validation=int(va.sum()), test=int(te.sum())),
                   positive_rate=float(y.mean()),
                   all_negative_accuracy=float(1 - yte.mean()),
                   confusion=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)))
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2))
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)

    (REPORTS / "data_report.md").write_text(f"""# Data cleaning and feature engineering

| Step | Before | After |
| --- | --- | --- |
| Lead rows (duplicates removed) | {len(raw_leads):,} | {len(leads):,} |
| Interaction rows (duplicates removed) | {len(raw_events):,} | {len(events):,} |
| Distinct category spellings | {raw_leads.enquiry_category.nunique()} | {leads.enquiry_category.nunique()} |
| Negative call durations | {(raw_events.duration_sec < 0).sum()} | 0 |
| Missing lead source (kept as "unknown") | {raw_leads.source.isna().sum()} | 0 |

Positive (converted) rate: **{y.mean():.1%}**, so the classes are imbalanced.

## Features ({len(FEATURES)})
{chr(10).join('- `' + f + '`' for f in FEATURES)}

## Leakage controls
- Only events at or before each lead's `snapshot_date` are used. The label covers the {LABEL_WINDOW_DAYS} days after it.
- Time-ordered split with a {LABEL_WINDOW_DAYS}-day gap: train {tr.sum():,}, validation {va.sum():,}, test {te.sum():,}. Leads dated inside a gap are left out.
- Call durations are capped at 600 seconds so single outliers cannot dominate.
- Imputation and scaling are fitted on train only (inside the pipeline).
- `post_sale_calls` is excluded: it is filled in after the outcome. Including it gives ROC-AUC {leak_auc:.3f}, against {test['roc_auc']:.3f} without it.
- `manual_lead_score` is not a feature; it is only the baseline to beat.
- `city_tier` is not a feature; it is only used to check for uneven errors.
""")

    (REPORTS / "model_comparison.md").write_text(f"""# Model comparison (validation period)

{table(comparison)}

Selected on PR-AUC (suits imbalanced data): **{best_name}**.

Class imbalance: each algorithm was trained with and without balanced class weights. The decision
threshold ({thr:.3f}) is tuned for F1 on validation instead of using 0.5.
""")

    (REPORTS / "evaluation_and_error_analysis.md").write_text(f"""# Model evaluation and error analysis

Final model: **{best_name}**, sigmoid-calibrated. Test period was not used for any choice.

## Test results
{table(pd.DataFrame([test]))}

- ROC-AUC 95% bootstrap interval: {ci[0]:.3f} to {ci[1]:.3f}
- Manual lead score ROC-AUC on the same leads: {summary['manual_score_auc']:.3f}
- Predicting "nobody converts" already gets accuracy {1 - yte.mean():.3f}, so accuracy alone is misleading.

![curves](evaluation_curves.png)

## Confusion matrix
| | predicted no | predicted yes |
| --- | --- | --- |
| actual no | {tn} | {fp} |
| actual yes | {fn} | {tp} |

## What the errors look like (average feature values)
{table(profile, 2)}

False positives are leads that behaved like buyers but did not buy. False negatives are buyers who
showed little engagement before the snapshot.

## Performance by segment
{table(slices)}

Small segments have noisy metrics. Compare `actual_rate` with `predicted_rate` to spot over- or under-scoring.

## Incomplete history stress test
{table(robustness)}

As history is removed, ranking quality and probability accuracy change as shown. This is why every
prediction carries a confidence flag.
""")

    (REPORTS / "explainability_report.md").write_text(f"""# Explainability report

## Global drivers
{table(importance.head(10), 4)}

![importance](feature_importance.png)

Correlated features (several measure engagement) share credit, so a small value does not mean a
feature is useless. An overall follow-up response rate was removed because it duplicated the call
answer and message reply rates and made explanations contradictory (validation PR-AUC did not drop).

## Per-prediction explanations
Every prediction returns its top factors, computed with SHAP on the underlying model (before
calibration, which is monotonic here and does not change the direction of a factor). A factor shows
what moved the model's score; it is not proof of cause.
""")
    print(comparison.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(robustness.round(3).to_string(index=False))
    print(importance.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
