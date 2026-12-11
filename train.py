"""ChurnSense training pipeline.
MySQL -> feature engineering -> 4 models (CV) -> tuning -> threshold selection
-> permutation importance -> customer segmentation -> scores written back to MySQL.
"""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy.stats import randint, uniform
from sqlalchemy import create_engine
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils import DB_URL, FEATURES, RAW_COLS, engineer, make_preprocessor, tier

warnings.filterwarnings("ignore")
ART = Path("artifacts")
ART.mkdir(exist_ok=True)
SEED = 42
t0 = time.time()

# ---------------------------------------------------------------- 1. load
print("1/7 Loading data from database...")
engine = create_engine(DB_URL)
raw = pd.read_sql("SELECT * FROM customers", engine)
df = engineer(raw)
df["Churn"] = (raw["Churn"] == "Yes").astype(int)
X, y = df[FEATURES], df["Churn"]
print(f"    {len(df)} customers | churn rate {y.mean():.1%}")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipe(model):
    return Pipeline([("pre", make_preprocessor()), ("model", model)])


def best_f1_threshold(y_true, p):
    pr, rc, th = precision_recall_curve(y_true, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
    return float(th[np.argmax(f1)])


# ---------------------------------------------------------------- 2. baselines
print("2/7 Cross-validating baseline models...")
candidates = {
    "Logistic Regression": pipe(LogisticRegression(max_iter=2000)),
    "Decision Tree": pipe(DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=SEED)),
    "Random Forest": pipe(RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                                 random_state=SEED, n_jobs=-1)),
    "Gradient Boosting": pipe(GradientBoostingClassifier(random_state=SEED)),
}

# ---------------------------------------------------------------- 3. tuning
print("3/7 Hyperparameter tuning (this takes a couple of minutes)...")
best_params = {}
lr_search = GridSearchCV(pipe(LogisticRegression(max_iter=2000)),
                         {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3]},
                         scoring="roc_auc", cv=skf, n_jobs=-1).fit(X_tr, y_tr)
candidates["Logistic Regression (tuned)"] = lr_search.best_estimator_
best_params["Logistic Regression (tuned)"] = lr_search.best_params_

gb_search = RandomizedSearchCV(
    pipe(GradientBoostingClassifier(random_state=SEED)),
    {"model__n_estimators": randint(80, 350), "model__learning_rate": uniform(0.02, 0.13),
     "model__max_depth": randint(2, 5), "model__subsample": uniform(0.6, 0.4),
     "model__min_samples_leaf": randint(5, 40)},
    n_iter=14, scoring="roc_auc", cv=3, random_state=SEED, n_jobs=-1).fit(X_tr, y_tr)
candidates["Gradient Boosting (tuned)"] = gb_search.best_estimator_
best_params["Gradient Boosting (tuned)"] = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v))
                                            for k, v in gb_search.best_params_.items()}
best_params["Logistic Regression (tuned)"] = {k.replace("model__", ""): v
                                              for k, v in best_params["Logistic Regression (tuned)"].items()}

# ---------------------------------------------------------------- 4. evaluate
print("4/7 Evaluating (out-of-fold CV + hold-out test)...")
rows, fitted = [], {}
test_pred = pd.DataFrame({"customerID": raw.loc[X_te.index, "customerID"].values,
                          "MonthlyCharges": df.loc[X_te.index, "MonthlyCharges"].values,
                          "y_true": y_te.values})
for name, model in candidates.items():
    oof = cross_val_predict(clone(model), X_tr, y_tr, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
    thr = best_f1_threshold(y_tr, oof)          # threshold chosen on train OOF only (no leakage)
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    pred = (p >= thr).astype(int)
    rows.append({"Model": name,
                 "CV ROC-AUC": roc_auc_score(y_tr, oof), "CV PR-AUC": average_precision_score(y_tr, oof),
                 "Threshold": thr,
                 "Test ROC-AUC": roc_auc_score(y_te, p), "Test PR-AUC": average_precision_score(y_te, p),
                 "Precision": precision_score(y_te, pred), "Recall": recall_score(y_te, pred),
                 "F1": f1_score(y_te, pred)})
    fitted[name] = model
    test_pred["p_" + name] = p
    print(f"    {name:30s} CV AUC {rows[-1]['CV ROC-AUC']:.3f} | test AUC {rows[-1]['Test ROC-AUC']:.3f} "
          f"| P {rows[-1]['Precision']:.2f} R {rows[-1]['Recall']:.2f} F1 {rows[-1]['F1']:.2f}")

results = pd.DataFrame(rows).set_index("Model").round(4)
final_name = results["CV ROC-AUC"].idxmax()            # selected on CV, not on the test set
final = fitted[final_name]
final_thr = float(results.loc[final_name, "Threshold"])
test_pred["proba"] = test_pred["p_" + final_name]
results.to_csv(ART / "results.csv")
test_pred.to_csv(ART / "test_predictions.csv", index=False)
print(f"    >> Final model (best CV ROC-AUC): {final_name}")

# ---------------------------------------------------------------- 5. importance
print("5/7 Permutation importance on test set...")
pi = permutation_importance(final, X_te, y_te, scoring="roc_auc", n_repeats=8,
                            random_state=SEED, n_jobs=-1)
imp = pd.DataFrame({"Feature": FEATURES, "Importance": pi.importances_mean,
                    "Std": pi.importances_std}).sort_values("Importance", ascending=False)
imp.to_csv(ART / "importance.csv", index=False)

# ---------------------------------------------------------------- 6. segments
print("6/7 Customer segmentation (KMeans)...")
seg_cols = ["tenure", "MonthlyCharges", "NumServices"]
scaler = StandardScaler().fit(df[seg_cols])
km = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(scaler.transform(df[seg_cols]))
centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=seg_cols)
med = df[seg_cols].median()
labels = {i: f"Seg {i}: {'Loyal' if c.tenure > med.tenure else 'New'} / "
             f"{'high' if c.MonthlyCharges > med.MonthlyCharges else 'low'} spend"
          for i, c in centers.iterrows()}
df["Segment"] = [labels[i] for i in km.predict(scaler.transform(df[seg_cols]))]
joblib.dump({"scaler": scaler, "kmeans": km, "labels": labels, "cols": seg_cols}, ART / "segmenter.pkl")

# ---------------------------------------------------------------- 7. save + score
print("7/7 Saving artifacts and writing scores back to the database...")
df["Proba"] = final.predict_proba(X)[:, 1]
df["RiskTier"] = df["Proba"].map(tier)
df["customerID"] = raw["customerID"].values
df.to_csv(ART / "customers_clean.csv", index=False)
raw[["customerID"] + RAW_COLS].head(25).to_csv(ART / "sample_batch.csv", index=False)

reference = {c: (float(df[c].median()) if c in ("tenure", "MonthlyCharges", "TotalCharges")
                 else str(df[c].mode().iloc[0])) for c in RAW_COLS}
meta = {"final_model": final_name, "threshold": final_thr, "base_rate": float(y.mean()),
        "n_customers": int(len(df)), "n_test": int(len(y_te)), "best_params": best_params,
        "trained_at": time.strftime("%Y-%m-%d %H:%M")}
(ART / "reference.json").write_text(json.dumps(reference, indent=2))
(ART / "meta.json").write_text(json.dumps(meta, indent=2))
joblib.dump(final, ART / "model.pkl")

scores = df[["customerID", "Proba", "RiskTier", "Segment"]].rename(
    columns={"Proba": "churn_probability", "RiskTier": "risk_tier", "Segment": "segment"})
scores["churn_probability"] = scores["churn_probability"].round(4)
scores.to_sql("churn_scores", engine, if_exists="replace", index=False)

print(f"\nDone in {time.time() - t0:.0f}s.  Table `churn_scores` written ({len(scores)} rows).")
print("\n=== RESULTS (copy these) ===")
print(results[["CV ROC-AUC", "Test ROC-AUC", "Test PR-AUC", "Precision", "Recall", "F1"]].round(3).to_string())
print(f"\nFinal model: {final_name} | decision threshold {final_thr:.2f}")
