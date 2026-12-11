import json
from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from utils import ADDONS, FEATURES, engineer, explain_local, tier

ART = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="ChurnSense", page_icon="📉", layout="wide")

if not (ART / "model.pkl").exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(ART / "model.pkl"), joblib.load(ART / "segmenter.pkl")


@st.cache_data
def load_tables():
    return dict(
        df=pd.read_csv(ART / "customers_clean.csv"),
        results=pd.read_csv(ART / "results.csv", index_col=0),
        test=pd.read_csv(ART / "test_predictions.csv"),
        imp=pd.read_csv(ART / "importance.csv"),
        meta=json.loads((ART / "meta.json").read_text()),
        ref=json.loads((ART / "reference.json").read_text()),
        sample=pd.read_csv(ART / "sample_batch.csv"),
    )


model, seg = load_model()
T = load_tables()
df, results, test, imp, meta, ref = (T[k] for k in ["df", "results", "test", "imp", "meta", "ref"])
THR = meta["threshold"]

st.title("ChurnSense")
st.caption(f"Customer churn prediction & retention analytics · model: **{meta['final_model']}** · "
           f"{meta['n_customers']:,} customers · trained {meta['trained_at']}")

tabs = st.tabs(["Overview", "Predict", "Batch scoring", "Model lab", "Business impact", "Segments"])

# ============================================================ OVERVIEW
with tabs[0]:
    churned = df[df.Churn == 1]
    k = st.columns(5)
    k[0].metric("Customers", f"{len(df):,}")
    k[1].metric("Churn rate", f"{df.Churn.mean():.1%}")
    k[2].metric("Avg tenure", f"{df.tenure.mean():.0f} mo")
    k[3].metric("Avg monthly bill", f"${df.MonthlyCharges.mean():.0f}")
    k[4].metric("Monthly revenue lost", f"${churned.MonthlyCharges.sum():,.0f}",
                f"{churned.MonthlyCharges.sum() / df.MonthlyCharges.sum():.0%} of total", delta_color="off")

    c1, c2 = st.columns(2)
    dims = ["Contract", "InternetService", "PaymentMethod", "TenureGroup", "TechSupport",
            "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Dependents", "NumServices"]
    dim = c1.selectbox("Churn rate by", dims)
    g = df.groupby(dim).agg(rate=("Churn", "mean"), customers=("Churn", "size")).reset_index()
    c1.altair_chart(alt.Chart(g).mark_bar().encode(
        x=alt.X(f"{dim}:N", sort="-y", title=None), y=alt.Y("rate:Q", axis=alt.Axis(format="%"), title="Churn rate"),
        color=alt.Color("rate:Q", scale=alt.Scale(scheme="reds"), legend=None),
        tooltip=[dim, alt.Tooltip("rate:Q", format=".1%"), "customers"]).properties(height=320))

    d2 = df.assign(bucket=(df.tenure // 6) * 6).groupby("bucket").Churn.mean().reset_index()
    c2.markdown("**Churn rate by tenure (6-month buckets)**")
    c2.altair_chart(alt.Chart(d2).mark_line(point=True).encode(
        x=alt.X("bucket:Q", title="Tenure (months)"), y=alt.Y("Churn:Q", axis=alt.Axis(format="%"), title="Churn rate"),
        tooltip=["bucket", alt.Tooltip("Churn:Q", format=".1%")]).properties(height=320))

    st.markdown("**Contract × Internet service: where does churn concentrate?**")
    hm = df.groupby(["Contract", "InternetService"]).agg(rate=("Churn", "mean"), n=("Churn", "size")).reset_index()
    base = alt.Chart(hm).encode(x=alt.X("InternetService:N", title=None), y=alt.Y("Contract:N", title=None))
    heat = base.mark_rect().encode(color=alt.Color("rate:Q", scale=alt.Scale(scheme="reds"), legend=None),
                                   tooltip=["Contract", "InternetService", alt.Tooltip("rate:Q", format=".1%"), "n"])
    txt = base.mark_text(fontSize=15).encode(
        text=alt.Text("rate:Q", format=".0%"),
        color=alt.condition(alt.datum.rate > 0.3, alt.value("white"), alt.value("black")))
    st.altair_chart((heat + txt).properties(height=200))

# ============================================================ PREDICT
ACTIONS = {
    "Contract": "Offer a discounted 1- or 2-year contract.",
    "tenure": "Run an early-life onboarding and check-in programme.",
    "MonthlyCharges": "Offer a loyalty discount or move to a right-sized cheaper plan.",
    "PaymentMethod": "Move the customer to auto-pay (card or bank transfer).",
    "TechSupport": "Bundle free Tech Support for 3 months.",
    "OnlineSecurity": "Bundle free Online Security for 3 months.",
    "OnlineBackup": "Offer a free Online Backup trial.",
    "DeviceProtection": "Offer a free Device Protection trial.",
    "InternetService": "Proactively check network quality and review the plan.",
    "PaperlessBilling": "Follow up on billing clarity; offer a billing walkthrough.",
    "StreamingTV": "Offer a streaming bundle trial.",
    "StreamingMovies": "Offer a streaming bundle trial.",
    "Dependents": "Pitch a family / multi-line plan.",
    "Partner": "Pitch a family / multi-line plan.",
    "SeniorCitizen": "Assign a dedicated support contact.",
}

with tabs[1]:
    st.subheader("Score a single customer")
    c1, c2, c3 = st.columns(3)
    with c1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 70.0, 0.5)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    with c2:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multi = (st.selectbox("Multiple lines", ["No", "Yes"]) if phone == "Yes" else "No phone service")
    with c3:
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        addon_vals = {}
        for a in ADDONS:
            addon_vals[a] = (st.selectbox(a, ["No", "Yes"], key="ad_" + a) if internet != "No"
                             else "No internet service")
        if internet == "No":
            st.caption("No internet: add-on services are not applicable.")

    raw = dict(gender=gender, SeniorCitizen=senior, Partner=partner, Dependents=dependents, tenure=tenure,
               PhoneService=phone, MultipleLines=multi, InternetService=internet, **addon_vals,
               Contract=contract, PaperlessBilling=paperless, PaymentMethod=payment,
               MonthlyCharges=monthly, TotalCharges=tenure * monthly)

    p, contrib = explain_local(model, raw, ref)
    t = tier(p)
    st.divider()
    l, r = st.columns([1, 2])
    with l:
        st.metric("Churn probability", f"{p:.1%}", f"{p - meta['base_rate']:+.1%} vs average customer",
                  delta_color="inverse")
        st.progress(float(min(p, 1.0)))
        {"High": st.error, "Medium": st.warning, "Low": st.success}[t](f"{t} risk")
        st.write("**Flag for retention outreach:** " + ("✅ Yes" if p >= THR else "No") +
                 f"  \n_(decision threshold {THR:.2f})_")
        s = seg["labels"][int(seg["kmeans"].predict(seg["scaler"].transform(
            pd.DataFrame([[tenure, monthly, engineer(pd.DataFrame([raw])).NumServices.iloc[0]]],
                         columns=seg["cols"])))[0])]
        st.write(f"**Segment:** {s}")
    with r:
        st.markdown("**What is driving this prediction?** (vs. a typical customer)")
        top = contrib.head(8).reset_index()
        top.columns = ["Feature", "Effect"]
        st.altair_chart(alt.Chart(top).mark_bar().encode(
            x=alt.X("Effect:Q", axis=alt.Axis(format="+.0%"), title="Change in churn probability"),
            y=alt.Y("Feature:N", sort=alt.EncodingSortField("Effect", order="descending"), title=None),
            color=alt.condition(alt.datum.Effect > 0, alt.value("#ff4b4b"), alt.value("#2ecc71")),
            tooltip=["Feature", alt.Tooltip("Effect:Q", format="+.1%")]).properties(height=280))

    # what-if simulator
    scen = []
    if contract == "Month-to-month":
        scen.append(("Switch to 1-year contract", {"Contract": "One year"}))
    if payment in ("Electronic check", "Mailed check"):
        scen.append(("Move to auto-pay (bank transfer)", {"PaymentMethod": "Bank transfer (automatic)"}))
    if internet != "No" and raw["TechSupport"] == "No":
        scen.append(("Add Tech Support", {"TechSupport": "Yes"}))
    if internet != "No" and raw["OnlineSecurity"] == "No":
        scen.append(("Add Online Security", {"OnlineSecurity": "Yes"}))
    scen.append(("10% price discount", {"MonthlyCharges": round(monthly * 0.9, 2)}))
    rows = []
    for name, ch in scen:
        rr = {**raw, **ch}
        rr["TotalCharges"] = rr["tenure"] * rr["MonthlyCharges"]
        rows.append(rr)
    newp = model.predict_proba(engineer(pd.DataFrame(rows))[FEATURES])[:, 1]
    wi = pd.DataFrame({"Intervention": [s[0] for s in scen], "New churn probability": newp,
                       "Change (pp)": (newp - p) * 100}).sort_values("Change (pp)")
    a, b = st.columns(2)
    a.markdown("**What-if simulator: which intervention helps most?**")
    a.dataframe(wi.style.format({"New churn probability": "{:.1%}", "Change (pp)": "{:+.1f}"}),
                hide_index=True)
    a.caption("Model-based estimate of association, not a guaranteed causal effect.")
    b.markdown("**Suggested retention actions**")
    acts = [ACTIONS[f] for f, v in contrib.items() if v >= 0.02 and f in ACTIONS][:4]
    for x in (acts or ["No major risk drivers. Keep engaging as usual."]):
        b.write("• " + x)

# ============================================================ BATCH
with tabs[2]:
    st.subheader("Score a whole customer file")
    st.write("Upload a CSV with the standard Telco columns (see the template). Extra columns are ignored.")
    st.download_button("Download CSV template", T["sample"].to_csv(index=False).encode(), "churnsense_template.csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        raw_b = pd.read_csv(up)
        need = [c for c in ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
                            "MultipleLines", "InternetService", *ADDONS, "Contract", "PaperlessBilling",
                            "PaymentMethod", "MonthlyCharges"] if c not in raw_b.columns]
        if need:
            st.error(f"Missing columns: {', '.join(need)}")
        else:
            e = engineer(raw_b)
            e["churn_probability"] = model.predict_proba(e[FEATURES])[:, 1]
            e["risk_tier"] = e["churn_probability"].map(tier)
            e["flag_for_retention"] = e["churn_probability"] >= THR
            idc = [c for c in ["customerID"] if c in e.columns]
            out = e[idc + ["tenure", "Contract", "MonthlyCharges", "churn_probability", "risk_tier",
                           "flag_for_retention"]].sort_values("churn_probability", ascending=False)
            m = st.columns(4)
            m[0].metric("Customers scored", f"{len(out):,}")
            m[1].metric("High risk", int((out.risk_tier == "High").sum()))
            m[2].metric("Flagged for outreach", int(out.flag_for_retention.sum()))
            m[3].metric("Monthly revenue at risk", f"${out.loc[out.flag_for_retention, 'MonthlyCharges'].sum():,.0f}")
            st.dataframe(out.style.format({"churn_probability": "{:.1%}"}), hide_index=True)
            st.download_button("Download scored file", out.to_csv(index=False).encode(), "churnsense_scored.csv")

# ============================================================ MODEL LAB
with tabs[3]:
    st.subheader("Model comparison")
    st.caption("CV = 5-fold out-of-fold on the training set. Test = held-out 20%. Threshold chosen on training "
               "OOF predictions only (no leakage). Final model is picked by CV ROC-AUC, not test score.")
    show = results.copy()
    show.index = [f"⭐ {i}" if i == meta["final_model"] else i for i in show.index]
    st.dataframe(show.style.format("{:.3f}").highlight_max(axis=0, color="#1f4d2b",
                                                           subset=["CV ROC-AUC", "Test ROC-AUC", "Test PR-AUC", "F1"]))
    with st.expander("Best hyperparameters found by tuning"):
        st.json(meta["best_params"])

    models = [c[2:] for c in test.columns if c.startswith("p_")]
    yt = test.y_true.values
    roc_rows, pr_rows = [], []
    for m_ in models:
        fpr, tpr, _ = roc_curve(yt, test["p_" + m_])
        roc_rows.append(pd.DataFrame({"x": fpr, "y": tpr, "Model": m_}))
        pr, rc, _ = precision_recall_curve(yt, test["p_" + m_])
        pr_rows.append(pd.DataFrame({"x": rc, "y": pr, "Model": m_}))
    c1, c2 = st.columns(2)
    for col, rows_, title, xl, yl in [(c1, roc_rows, "ROC curves (test)", "False positive rate", "True positive rate"),
                                      (c2, pr_rows, "Precision-recall curves (test)", "Recall", "Precision")]:
        col.markdown(f"**{title}**")
        col.altair_chart(alt.Chart(pd.concat(rows_)).mark_line().encode(
            x=alt.X("x:Q", title=xl), y=alt.Y("y:Q", title=yl), color="Model:N",
            tooltip=["Model"]).properties(height=330))

    c3, c4 = st.columns(2)
    thr = c3.slider("Decision threshold", 0.05, 0.95, float(round(THR, 2)), 0.01)
    p_f = test.proba.values
    cm = confusion_matrix(yt, (p_f >= thr).astype(int))
    cmd = pd.DataFrame({"Actual": ["Stayed", "Stayed", "Churned", "Churned"],
                        "Predicted": ["Stay", "Churn", "Stay", "Churn"], "Count": cm.ravel()})
    b_ = alt.Chart(cmd).encode(x=alt.X("Predicted:N", title="Predicted"), y=alt.Y("Actual:N", title="Actual"))
    c3.altair_chart((b_.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None))
                     + b_.mark_text(fontSize=22).encode(text="Count:Q", color=alt.value("white"))
                     ).properties(height=260))
    tn, fp, fn, tp = cm.ravel()
    c3.caption(f"Precision {tp / max(tp + fp, 1):.2f} · Recall {tp / max(tp + fn, 1):.2f} · "
               f"Flags {tp + fp} customers to catch {tp} of {tp + fn} churners")

    fy, fx = calibration_curve(yt, p_f, n_bins=8, strategy="quantile")
    cal = pd.DataFrame({"Predicted": fx, "Actual": fy})
    c4.markdown("**Calibration: do predicted probabilities match reality?**")
    c4.altair_chart((alt.Chart(cal).mark_line(point=True).encode(
        x=alt.X("Predicted:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("Actual:Q", scale=alt.Scale(domain=[0, 1])))
        + alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray")
        .encode(x="x:Q", y="y:Q")).properties(height=260))

    st.markdown("**Global feature importance (permutation, drop in test ROC-AUC)**")
    ti = imp.head(12)
    st.altair_chart(alt.Chart(ti).mark_bar().encode(
        x=alt.X("Importance:Q", title="Drop in ROC-AUC when shuffled"),
        y=alt.Y("Feature:N", sort="-x", title=None), tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")]
    ).properties(height=340))

# ============================================================ BUSINESS
with tabs[4]:
    st.subheader("Business impact: who should we actually call?")
    st.write("A model is only useful if it makes money. Set your retention economics and find the profit-maximising "
             "threshold on the held-out test customers.")
    a, b, c = st.columns(3)
    months = a.slider("Value of a saved customer (months of revenue)", 3, 36, 12)
    cost = b.slider("Cost per retention offer ($)", 1, 100, 20)
    succ = c.slider("Offer success rate (%)", 5, 80, 30) / 100

    tt = test.copy()
    tt["value"] = tt.MonthlyCharges * months
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    res = []
    for g_ in grid:
        tg = tt.proba >= g_
        res.append({"threshold": g_, "targeted": int(tg.sum()),
                    "saved": float((tt.y_true[tg] == 1).sum() * succ),
                    "profit": float((tt.value[tg & (tt.y_true == 1)].sum() * succ) - cost * tg.sum())})
    R = pd.DataFrame(res)
    best = R.loc[R.profit.idxmax()]
    all_profit = float(tt.value[tt.y_true == 1].sum() * succ - cost * len(tt))
    scale = 1000 / len(tt)

    m = st.columns(4)
    m[0].metric("Optimal threshold", f"{best.threshold:.2f}")
    m[1].metric("Customers contacted (per 1,000)", f"{best.targeted * scale:,.0f}")
    m[2].metric("Net profit (per 1,000 customers)", f"${best.profit * scale:,.0f}")
    m[3].metric("vs. contacting everyone", f"${(best.profit - all_profit) * scale:+,.0f}")
    st.altair_chart((alt.Chart(R).mark_line().encode(
        x=alt.X("threshold:Q", title="Probability threshold for contacting a customer"),
        y=alt.Y("profit:Q", title="Net profit on test set ($)"))
        + alt.Chart(pd.DataFrame({"x": [best.threshold]})).mark_rule(color="#ff4b4b", strokeDash=[5, 4]).encode(x="x:Q")
        ).properties(height=320))
    st.caption("Profit = (saved churners × value) − (offers sent × cost). Contacting nobody = $0.")

    st.markdown("**Retention call list: highest expected value first**")
    cl = df[df.Proba >= best.threshold].copy()
    cl["Expected value ($)"] = cl.Proba * succ * cl.MonthlyCharges * months - cost
    cl = cl.sort_values("Expected value ($)", ascending=False)
    n_show = st.slider("Rows to show", 10, 200, 25, 5)
    cols = ["customerID", "Segment", "Contract", "tenure", "MonthlyCharges", "Proba", "RiskTier", "Expected value ($)"]
    st.dataframe(cl[cols].head(n_show).rename(columns={"Proba": "Churn prob"}).style.format(
        {"Churn prob": "{:.1%}", "Expected value ($)": "{:.0f}", "MonthlyCharges": "{:.2f}"}), hide_index=True)
    st.download_button("Download call list", cl[cols].to_csv(index=False).encode(), "retention_call_list.csv")
    st.caption("Scores here cover the full customer base, including customers the model was trained on.")

# ============================================================ SEGMENTS
with tabs[5]:
    st.subheader("Customer segments (KMeans on tenure, spend, services)")
    sp = df.groupby("Segment").agg(Customers=("Churn", "size"), Churn_rate=("Churn", "mean"),
                                   Avg_tenure=("tenure", "mean"), Avg_monthly=("MonthlyCharges", "mean"),
                                   Avg_services=("NumServices", "mean"), Avg_predicted_risk=("Proba", "mean")
                                   ).sort_values("Churn_rate", ascending=False)
    st.dataframe(sp.style.format({"Churn_rate": "{:.1%}", "Avg_tenure": "{:.0f}", "Avg_monthly": "${:.0f}",
                                  "Avg_services": "{:.1f}", "Avg_predicted_risk": "{:.1%}"}))
    c1, c2 = st.columns(2)
    smp = df.sample(min(2500, len(df)), random_state=1)
    c1.markdown("**Segments in tenure × spend space**")
    c1.altair_chart(alt.Chart(smp).mark_circle(size=40, opacity=0.6).encode(
        x=alt.X("tenure:Q", title="Tenure (months)"), y=alt.Y("MonthlyCharges:Q", title="Monthly charges ($)"),
        color="Segment:N", tooltip=["Segment", "tenure", "MonthlyCharges"]).properties(height=340))
    c2.markdown("**Churn rate per segment**")
    c2.altair_chart(alt.Chart(sp.reset_index()).mark_bar().encode(
        x=alt.X("Churn_rate:Q", axis=alt.Axis(format="%"), title="Churn rate"), y=alt.Y("Segment:N", sort="-x", title=None),
        color=alt.Color("Churn_rate:Q", scale=alt.Scale(scheme="reds"), legend=None),
        tooltip=["Segment", alt.Tooltip("Churn_rate:Q", format=".1%"), "Customers"]).properties(height=340))
