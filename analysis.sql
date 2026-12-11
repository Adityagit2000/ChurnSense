-- ChurnSense: SQL analysis (MySQL 8+). Run after load_db.py (and train.py for sections 6-7).
USE churn_db;

-- 1. Headline KPIs -----------------------------------------------------------
SELECT COUNT(*)                                        AS customers,
       SUM(Churn = 'Yes')                              AS churned,
       ROUND(100 * AVG(Churn = 'Yes'), 1)              AS churn_rate_pct,
       ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges END), 0)  AS monthly_revenue_lost,
       ROUND(100 * SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges END) / SUM(MonthlyCharges), 1) AS pct_revenue_lost
FROM customers;

-- 2. Churn by contract x internet service, ranked (CTE + RANK window) ---------
WITH seg AS (
    SELECT Contract, InternetService,
           COUNT(*) AS customers,
           ROUND(100 * AVG(Churn = 'Yes'), 1) AS churn_rate
    FROM customers
    GROUP BY Contract, InternetService
)
SELECT *, RANK() OVER (ORDER BY churn_rate DESC) AS risk_rank
FROM seg
WHERE customers >= 50
ORDER BY risk_rank;

-- 3. Tenure cohorts with running churn total (window function) ----------------
WITH cohort AS (
    SELECT CASE WHEN tenure <= 6  THEN '1) 0-6m'
                WHEN tenure <= 12 THEN '2) 6-12m'
                WHEN tenure <= 24 THEN '3) 1-2y'
                WHEN tenure <= 48 THEN '4) 2-4y'
                ELSE '5) 4y+' END AS tenure_cohort,
           COUNT(*) AS customers,
           SUM(Churn = 'Yes') AS churned
    FROM customers
    GROUP BY tenure_cohort
)
SELECT tenure_cohort, customers, churned,
       ROUND(100 * churned / customers, 1)                              AS churn_rate_pct,
       SUM(churned) OVER (ORDER BY tenure_cohort)                       AS cumulative_churned,
       ROUND(100 * SUM(churned) OVER (ORDER BY tenure_cohort)
                 / SUM(churned) OVER (), 1)                             AS cumulative_pct_of_all_churn
FROM cohort
ORDER BY tenure_cohort;

-- 4. Revenue at risk by contract type ------------------------------------------
SELECT Contract,
       ROUND(SUM(MonthlyCharges), 0)                                         AS total_monthly_revenue,
       ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges END), 0)        AS revenue_lost,
       ROUND(100 * SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges END)
                 / SUM(MonthlyCharges), 1)                                   AS pct_lost
FROM customers
GROUP BY Contract
ORDER BY pct_lost DESC;

-- 5. Reusable feature view + churn vs number of services ----------------------
CREATE OR REPLACE VIEW v_customer_features AS
SELECT c.*,
       (PhoneService = 'Yes') + (InternetService <> 'No')
         + (OnlineSecurity = 'Yes') + (OnlineBackup = 'Yes') + (DeviceProtection = 'Yes')
         + (TechSupport = 'Yes') + (StreamingTV = 'Yes') + (StreamingMovies = 'Yes') AS num_services,
       CASE WHEN PaymentMethod LIKE '%automatic%' THEN 1 ELSE 0 END               AS is_autopay
FROM customers c;

SELECT num_services, COUNT(*) AS customers,
       ROUND(100 * AVG(Churn = 'Yes'), 1) AS churn_rate_pct
FROM v_customer_features
GROUP BY num_services
ORDER BY num_services;

-- 6. Model lift: churn rate by predicted-risk decile (needs churn_scores) -----
WITH scored AS (
    SELECT s.customerID, s.churn_probability, (c.Churn = 'Yes') AS churned,
           NTILE(10) OVER (ORDER BY s.churn_probability DESC) AS decile
    FROM churn_scores s
    JOIN customers c USING (customerID)
)
SELECT decile, COUNT(*) AS customers,
       ROUND(100 * AVG(churned), 1) AS actual_churn_pct,
       ROUND(AVG(churn_probability) * 100, 1) AS avg_predicted_pct,
       ROUND(AVG(churned) / (SELECT AVG(churned) FROM scored), 2) AS lift
FROM scored
GROUP BY decile
ORDER BY decile;

-- 7. Retention call list: high-risk customers ranked by revenue exposure ------
SELECT c.customerID, c.Contract, c.tenure, c.MonthlyCharges,
       s.churn_probability, s.risk_tier, s.segment,
       ROUND(s.churn_probability * c.MonthlyCharges * 12, 0) AS expected_annual_loss
FROM churn_scores s
JOIN customers c USING (customerID)
WHERE s.risk_tier = 'High'
ORDER BY expected_annual_loss DESC
LIMIT 50;
