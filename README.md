# ChurnSense — Customer Churn Prediction & Retention Analytics

End-to-end churn project: **MySQL → feature engineering → model comparison & tuning → business-driven
thresholding → interactive Streamlit app.**

## What it does
| Layer | Details |
|---|---|
| **SQL (MySQL)** | Data loaded into MySQL; `analysis.sql` has CTEs, window functions (RANK, NTILE, running totals), a feature view and a decile-lift query. Model scores are written back to a `churn_scores` table. |
| **Feature engineering** | Number of services, average historical spend, charge delta (price change vs history), tenure groups, auto-pay, protection bundle, family flag. |
| **Modelling** | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting; 5-fold stratified CV (out-of-fold ROC-AUC & PR-AUC); GridSearch / RandomizedSearch tuning; final model chosen on CV, not on the test set. |
| **Imbalance** | Handled with threshold tuning (F1-optimal threshold picked on training OOF predictions) instead of class weights, which keeps probabilities well calibrated. |
| **Evaluation** | Hold-out test set: ROC-AUC, PR-AUC, Precision, Recall, F1, confusion matrix, calibration curve, permutation importance. |
| **Segmentation** | KMeans on tenure / spend / services → segment profiles with churn rates. |
| **Business layer** | Profit-vs-threshold curve from retention cost, offer success rate and customer value; ranked retention call list. |
| **App** | Overview dashboard · single-customer prediction with per-feature explanation and what-if simulator · batch CSV scoring · model lab · business impact · segments. |

## Run
```bash
bash setup.sh                       # first time (venv, MySQL, load data, train)
source venv/bin/activate
streamlit run app.py
```
Re-train any time with `python train.py`.

## Files
`utils.py` shared feature engineering · `load_db.py` CSV → MySQL · `train.py` full pipeline ·
`app.py` Streamlit app · `analysis.sql` SQL analysis · `artifacts/` saved model, metrics, data.

## Dataset
IBM Telco Customer Churn (Kaggle), 7,043 customers, 20 raw features.
