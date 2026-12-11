"""Shared config + feature engineering for ChurnSense (used by train.py and app.py)."""
import os
import numpy as np
import pandas as pd

DB_URL = os.getenv("CHURN_DB_URL", "mysql+pymysql://root:@localhost/churn_db")

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]
RAW_COLS = (["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
             "PhoneService", "MultipleLines", "InternetService"] + ADDONS +
            ["Contract", "PaperlessBilling", "PaymentMethod",
             "MonthlyCharges", "TotalCharges"])
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges",
            "NumServices", "AvgMonthlySpend", "ChargeDelta"]
CAT_COLS = ([c for c in RAW_COLS if c not in ("tenure", "MonthlyCharges", "TotalCharges")]
            + ["TenureGroup", "IsAutoPay", "HasProtection", "FamilyFlag"])
FEATURES = NUM_COLS + CAT_COLS


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco columns and create engineered features."""
    d = df.copy()
    d["tenure"] = pd.to_numeric(d["tenure"], errors="coerce").fillna(0)
    d["MonthlyCharges"] = pd.to_numeric(d["MonthlyCharges"], errors="coerce")
    if "TotalCharges" not in d.columns:
        d["TotalCharges"] = np.nan
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
    d["TotalCharges"] = d["TotalCharges"].fillna(d["MonthlyCharges"] * d["tenure"])
    d["SeniorCitizen"] = (d["SeniorCitizen"].astype(str)
                          .map({"0": "No", "1": "Yes", "0.0": "No", "1.0": "Yes",
                                "No": "No", "Yes": "Yes"}).fillna("No"))

    d["NumServices"] = ((d["PhoneService"] == "Yes").astype(int)
                        + (d["InternetService"] != "No").astype(int)
                        + sum((d[a] == "Yes").astype(int) for a in ADDONS))
    d["AvgMonthlySpend"] = np.where(d["tenure"] > 0, d["TotalCharges"] / d["tenure"].replace(0, 1),
                                    d["MonthlyCharges"])
    d["ChargeDelta"] = d["MonthlyCharges"] - d["AvgMonthlySpend"]
    d["TenureGroup"] = pd.cut(d["tenure"], [-1, 6, 12, 24, 48, np.inf],
                              labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"]).astype(str)
    d["IsAutoPay"] = np.where(d["PaymentMethod"].str.contains("automatic", case=False), "Yes", "No")
    d["HasProtection"] = np.where((d[["OnlineSecurity", "OnlineBackup",
                                      "DeviceProtection", "TechSupport"]] == "Yes").any(axis=1), "Yes", "No")
    d["FamilyFlag"] = np.where((d["Partner"] == "Yes") | (d["Dependents"] == "Yes"), "Yes", "No")
    return d


def make_preprocessor():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    return ColumnTransformer(
        [("num", StandardScaler(), NUM_COLS),
         ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
        sparse_threshold=0)


def tier(p: float) -> str:
    return "High" if p >= 0.5 else "Medium" if p >= 0.25 else "Low"


def explain_local(model, raw: dict, ref: dict):
    """Occlusion-style explanation: how much does each raw feature move this
    customer's churn probability versus a 'typical' customer value?
    Works with any sklearn pipeline (no extra libraries)."""
    rows, names = [dict(raw)], []
    for c in RAW_COLS:
        if c == "TotalCharges":
            continue
        r = dict(raw)
        r[c] = ref[c]
        if c in ("tenure", "MonthlyCharges"):
            r["TotalCharges"] = r["tenure"] * r["MonthlyCharges"]
        rows.append(r)
        names.append(c)
    probs = model.predict_proba(engineer(pd.DataFrame(rows))[FEATURES])[:, 1]
    contrib = pd.Series(probs[0] - probs[1:], index=names)
    return float(probs[0]), contrib.sort_values(key=abs, ascending=False)
