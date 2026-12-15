"""Explainable loan decisions: scorecard decision + reason codes + RBI-style rejection letter.

Run:  ..\\venv\\Scripts\\streamlit run app.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from letter import generate  # noqa: E402
from prepare import FEATURES  # noqa: E402

st.set_page_config(page_title="Explainable Loan Decisions", page_icon="🏦", layout="wide")


@st.cache_resource
def load_models():
    import models  # noqa: F401  (needed so pickle can find the Scorecard/Binner classes)
    with (ROOT / "artifacts" / "models.pkl").open("rb") as f:
        return pickle.load(f)


@st.cache_data
def load_test():
    p = ROOT / "data" / "model_table.parquet"
    if not p.exists():          # data not downloaded: the app still works in "Enter details" mode
        return None
    df = pd.read_parquet(p)
    return df[df.split == "test"].reset_index(drop=True)


CATEGORIES = {"income_type": ["Business", "Government", "Other", "Pensioner", "Working"],
              "owns_property": ["No", "Yes"], "owns_car": ["No", "Yes"]}


@st.cache_resource
def shap_explainer(_gbm):
    import shap
    return shap.TreeExplainer(_gbm)


def gbm_frame(d: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    x = d[feats].copy()
    for c, cats in CATEGORIES.items():
        x[c] = pd.Categorical(x[c], categories=cats)
    return x


m = load_models()
sc, gbm, feats = m["scorecard"], m["gbm"], m["features"]
cutoff = int(np.ceil(m["cutoff"]))   # whole-number cut-off: approve if score >= cutoff
report = json.loads((ROOT / "artifacts" / "report.json").read_text())
test = load_test()

st.title("🏦 Explainable loan decisions")
st.caption("A points-based scorecard decides; every rejection gets specific, actionable reasons and a letter "
           "in the spirit of RBI's Fair Practices Code. A LightGBM challenger shows what that transparency costs.")

tab1, tab2, tab3, tab4 = st.tabs(["Decide an application", "Champion vs challenger", "Fairness audit", "The scorecard"])

with tab1:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Applicant")
        options = ["Sample from test set", "Enter details"] if test is not None else ["Enter details"]
        source = st.radio("Choose", options, horizontal=True)
        if source == "Sample from test set":
            kind = st.selectbox("Kind of applicant", ["Declined", "Approved", "Thin-file (no bureau history)", "Any"])
            scores = sc.score_rows(test)["score"]
            pool = {"Declined": test[scores < cutoff], "Approved": test[scores >= cutoff],
                    "Thin-file (no bureau history)": test[test.thin_file], "Any": test}[kind]
            i = st.number_input("Applicant #", 0, len(pool) - 1, 0, help=f"{len(pool):,} applicants of this kind")
            row = pool.iloc[int(i)].copy()
            ref = f"HC-{int(row['id'])}"
            st.caption(f"Actually defaulted later: **{'yes' if row['target'] == 1 else 'no'}** (hidden from the model)")
        else:
            row = pd.Series({f: np.nan for f in feats})
            row["bureau_score"] = st.slider("Credit bureau score (0-1)", 0.0, 1.0, 0.45, 0.01)
            income = st.number_input("Annual income (₹)", 50_000, 10_000_000, 600_000, 10_000)
            loan = st.number_input("Loan amount (₹)", 10_000, 10_000_000, 900_000, 10_000)
            emi = st.number_input("Monthly EMI (₹)", 500, 1_000_000, 18_000, 500)
            row["credit_to_income"] = loan / income
            row["emi_to_income"] = emi / (income / 12)
            row["loan_to_value"] = st.slider("Loan-to-value", 0.5, 1.5, 1.1, 0.01)
            row["employment_years"] = st.slider("Years in current job", 0.0, 30.0, 3.0, 0.5)
            row["id_years"] = st.slider("Years since ID document updated", 0.0, 20.0, 8.0, 0.5)
            row["phone_years"] = st.slider("Years with current mobile number", 0.0, 10.0, 2.0, 0.5)
            row["income_type"] = st.selectbox("Income source", ["Working", "Business", "Government", "Pensioner", "Other"])
            row["owns_property"] = st.selectbox("Owns property", ["Yes", "No"])
            row["owns_car"] = st.selectbox("Owns car", ["No", "Yes"])
            thin = st.checkbox("No credit bureau history (thin-file)", False)
            row["bureau_loans"] = 0 if thin else st.number_input("Past loans on bureau", 0, 50, 4)
            row["bureau_active"] = 0 if thin else st.number_input("Active loans elsewhere", 0, 20, 2)
            row["bureau_overdue_amt"] = np.nan if thin else st.number_input("Overdue amount elsewhere (₹)", 0, 1_000_000, 0)
            row["bureau_max_dpd"] = np.nan if thin else st.number_input("Worst current days overdue", 0, 3000, 0)
            row["bureau_debt_ratio"] = np.nan if thin else st.slider("Utilisation of other loans", 0.0, 2.0, 0.4, 0.05)
            row["recent_enquiries"] = st.number_input("Credit enquiries in last year", 0, 30, 1)
            ref = "HC-DEMO"

    frame = row.to_frame().T
    for c in feats:
        if c not in ("income_type", "owns_property", "owns_car"):
            frame[c] = pd.to_numeric(frame[c])
    pts = sc.score_rows(frame).iloc[0]
    score = int(pts["score"])
    approved = score >= cutoff
    p_sc = float(sc.p_bad(frame)[0])
    x_gbm = gbm_frame(frame, feats)
    p_gbm = float(gbm.predict_proba(x_gbm)[0, 1])

    with right:
        c = st.columns(4)
        c[0].metric("Decision", "✅ Approve" if approved else "❌ Decline")
        c[1].metric("Score", score, f"{score - cutoff:+d} vs cut-off {cutoff}")
        c[2].metric("Risk (scorecard)", f"{p_sc:.1%}", help="Probability of payment difficulty")
        c[3].metric("Risk (LightGBM)", f"{p_gbm:.1%}")

        bars = pd.DataFrame([{"feature": FEATURES[f][0], "points": pts[f],
                              "best": max(sc.points[f].values())} for f in sc.features])
        bars["lost"] = bars["best"] - bars["points"]
        bars = bars.sort_values("lost")
        fig = go.Figure()
        fig.add_bar(y=bars["feature"], x=bars["points"], orientation="h", name="points earned", marker_color="#0d9488")
        fig.add_bar(y=bars["feature"], x=bars["lost"], orientation="h", name="points missed", marker_color="#f59e0b")
        fig.update_layout(barmode="stack", height=380, margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=-0.12), xaxis_title="points")
        st.plotly_chart(fig, width="stretch")

        reasons = sc.explain(row)
        if not approved:
            st.subheader("Reasons for the decision")
            for r in reasons:
                v = r["value"]
                shown = "missing" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, (float, np.floating)) else v)
                st.markdown(f"- **{r['label']}** — value {shown} (band *{r['bin']}*), "
                            f"{r['points']} of {r['best']} possible points")
            out = generate(ref, reasons)
            st.subheader("Letter to the applicant")
            st.caption(f"Written by {'Gemini, then passed all safety checks' if out['source'] == 'gemini' else 'the fixed template'}"
                       + (f" · fallback because: {', '.join(out['problems'])}" if out["problems"] else ""))
            st.text_area("letter", out["letter"].body, height=330, label_visibility="collapsed")
        else:
            st.success("Approved. Points were lost mainly on: " + ", ".join(r["label"] for r in reasons[:3]))

        with st.expander("Compare with the black-box explanation (SHAP on LightGBM)"):
            sv = shap_explainer(gbm).shap_values(x_gbm)
            sv = sv[1] if isinstance(sv, list) else sv
            s = pd.Series(sv[0], index=[FEATURES[f][0] for f in feats]).sort_values(ascending=False)
            st.write("Features that pushed LightGBM's risk **up** the most:")
            st.dataframe(s.head(5).rename("SHAP (log-odds)").round(3), width="stretch")
            top_sc = {r["label"] for r in reasons}
            st.caption(f"Overlap with the scorecard's reasons: {len(top_sc & set(s.head(3).index))} of 3. "
                       "SHAP values are approximations from hundreds of trees; scorecard points are exact.")

with tab2:
    rows = []
    for name, r in report["models"].items():
        for split in ("train", "valid", "test", "test_thin_file", "test_thick_file"):
            rows.append({"model": name, "data": split, **r[split]})
    df = pd.DataFrame(rows)
    st.dataframe(df.pivot(index="data", columns="model", values="gini").rename_axis(None).style.format("{:.3f}"),
                 width="stretch")
    st.caption("Gini = 2·AUC − 1: how well the model ranks risky applicants above safe ones (0 = random, 1 = perfect). "
               "Thin-file = applicants with no credit bureau history.")
    sc_t, gb_t = report["models"]["scorecard"]["test"], report["models"]["lightgbm"]["test"]
    st.metric("Accuracy given up for full explainability", f"{(gb_t['gini'] - sc_t['gini']):.3f} Gini",
              help="LightGBM Gini minus scorecard Gini on the test set")
    cut = report["cutoff"]
    st.subheader("Business impact at the cut-off")
    st.write(f"Cut-off **{cut['score']}** approves **{cut['test_approval_rate']:.0%}** of applicants. "
             f"Default rate: **{cut['bad_rate_all']:.2%}** across everyone → **{cut['bad_rate_approved']:.2%}** among approved, "
             f"**{cut['bad_rate_declined']:.2%}** among declined.")

with tab3:
    st.write("Gender and age are **not** model inputs. We still check whether outcomes differ across groups, and whether "
             "any difference matches a real difference in default rates.")
    for col, title in (("gender", "By gender"), ("age_band", "By age band"), ("thin_file", "Thin-file vs thick-file")):
        st.markdown(f"**{title}**")
        st.dataframe(pd.DataFrame(report["fairness"][col]).T.style.format(
            {"applicants": "{:,.0f}", "approval_rate": "{:.1%}", "actual_default_rate": "{:.2%}"}), width="stretch")

with tab4:
    st.write("Every feature, its bands and the points each band earns. Information Value (IV) measures how strongly a feature separates good from bad borrowers.")
    for f in sc.features:
        st.markdown(f"**{FEATURES[f][0]}** — {FEATURES[f][1]} · IV {report['iv'][f]:.3f}")
        st.dataframe(pd.Series(sc.points[f], name="points").rename_axis("band").to_frame().T, width="stretch")
    dropped = [FEATURES[f][0] for f in FEATURES if f not in sc.features]
    st.caption("Not used (IV below 0.02 or wrong-direction effect): " + ", ".join(dropped))
