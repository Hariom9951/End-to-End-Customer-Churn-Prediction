-- PostgreSQL Analytical Queries for Telco Customer Churn
-- Demonstrates JOINs, CTEs, Window Functions, GROUP BY, CASE WHEN, Subqueries, and Conditional Aggregation

-- ============================================================================
-- 1. DATA VALIDATION QUERIES
-- ============================================================================
SELECT
    COUNT(*) AS total_customers,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) FILTER (WHERE total_charges IS NULL) AS missing_total_charges,
    COUNT(*) FILTER (WHERE tenure = 0) AS zero_tenure_customers,
    COUNT(*) FILTER (WHERE monthly_charges < 0 OR tenure < 0) AS invalid_numeric_rows,
    ROUND(100.0 * AVG(churn), 2) AS overall_churn_rate_pct
FROM customers;

-- Check 1:1 referential integrity between customers and customer_services
SELECT
    (SELECT COUNT(*) FROM customers) AS customers_count,
    (SELECT COUNT(*) FROM customer_services) AS services_count,
    COUNT(*) AS orphan_records
FROM customers c
LEFT JOIN customer_services s ON c.customer_id = s.customer_id
WHERE s.customer_id IS NULL;


-- ============================================================================
-- 2. OVERALL CUSTOMER CHURN & REVENUE SUMMARY (Conditional Aggregation)
-- ============================================================================
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN churn = 1 THEN 1 ELSE 0 END) AS churned_customers,
    SUM(CASE WHEN churn = 0 THEN 1 ELSE 0 END) AS retained_customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
    ROUND(SUM(monthly_charges), 2) AS total_monthly_revenue,
    ROUND(SUM(monthly_charges) FILTER (WHERE churn = 1), 2) AS churned_monthly_revenue,
    ROUND(100.0 * SUM(monthly_charges) FILTER (WHERE churn = 1) / NULLIF(SUM(monthly_charges), 0), 2)
        AS pct_monthly_revenue_lost,
    ROUND(AVG(monthly_charges) FILTER (WHERE churn = 1), 2) AS avg_churner_arpu,
    ROUND(AVG(monthly_charges) FILTER (WHERE churn = 0), 2) AS avg_retained_arpu
FROM customers;


-- ============================================================================
-- 3. CHURN RATE & REVENUE IMPACT BY CONTRACT TYPE (CTE + Window Functions)
-- ============================================================================
WITH contract_metrics AS (
    SELECT
        contract_type,
        COUNT(*) AS customer_count,
        SUM(churn) AS churned_count,
        ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
        ROUND(AVG(tenure), 1) AS avg_tenure_months,
        ROUND(SUM(monthly_charges), 2) AS total_mrr,
        ROUND(SUM(monthly_charges) FILTER (WHERE churn = 1), 2) AS lost_mrr
    FROM customers
    GROUP BY contract_type
)
SELECT
    contract_type,
    customer_count,
    ROUND(100.0 * customer_count / SUM(customer_count) OVER (), 2) AS customer_share_pct,
    churned_count,
    churn_rate_pct,
    avg_tenure_months,
    total_mrr,
    lost_mrr,
    ROUND(100.0 * lost_mrr / NULLIF(SUM(lost_mrr) OVER (), 0), 2) AS share_of_total_lost_mrr_pct,
    RANK() OVER (ORDER BY churn_rate_pct DESC) AS churn_risk_rank
FROM contract_metrics
ORDER BY churn_rate_pct DESC;


-- ============================================================================
-- 4. CUSTOMER REVENUE & SERVICE CHURN ANALYSIS (JOIN + CTE + Window Ranking)
-- ============================================================================
WITH service_summary AS (
    SELECT
        s.internet_service,
        c.payment_method,
        COUNT(*) AS customers,
        SUM(c.churn) AS churners,
        ROUND(100.0 * AVG(c.churn), 2) AS churn_rate_pct,
        ROUND(AVG(c.monthly_charges), 2) AS avg_monthly_charges,
        ROUND(SUM(c.monthly_charges) FILTER (WHERE c.churn = 1), 2) AS mrr_at_risk
    FROM customers c
    INNER JOIN customer_services s ON c.customer_id = s.customer_id
    GROUP BY s.internet_service, c.payment_method
)
SELECT
    internet_service,
    payment_method,
    customers,
    churners,
    churn_rate_pct,
    avg_monthly_charges,
    mrr_at_risk,
    DENSE_RANK() OVER (PARTITION BY internet_service ORDER BY churn_rate_pct DESC) AS payment_risk_rank
FROM service_summary
ORDER BY mrr_at_risk DESC;


-- ============================================================================
-- 5. CUSTOMER TENURE COHORT ANALYSIS (CASE WHEN + Cumulative Window Sum)
-- ============================================================================
WITH tenure_cohorts AS (
    SELECT
        CASE
            WHEN tenure <= 6 THEN '01. 0-6 Months (Onboarding)'
            WHEN tenure <= 12 THEN '02. 7-12 Months (Early)'
            WHEN tenure <= 24 THEN '03. 13-24 Months (Developing)'
            WHEN tenure <= 48 THEN '04. 25-48 Months (Established)'
            ELSE '05. 49+ Months (Mature)'
        END AS tenure_cohort,
        churn,
        monthly_charges
    FROM customers
),
cohort_agg AS (
    SELECT
        tenure_cohort,
        COUNT(*) AS cohort_size,
        SUM(churn) AS churners,
        ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
        ROUND(AVG(monthly_charges), 2) AS avg_arpu,
        ROUND(SUM(monthly_charges) FILTER (WHERE churn = 1), 2) AS churned_mrr
    FROM tenure_cohorts
    GROUP BY tenure_cohort
)
SELECT
    tenure_cohort,
    cohort_size,
    churners,
    churn_rate_pct,
    avg_arpu,
    churned_mrr,
    SUM(churners) OVER (ORDER BY tenure_cohort) AS cumulative_churners,
    ROUND(
        100.0 * SUM(churners) OVER (ORDER BY tenure_cohort) / NULLIF(SUM(churners) OVER (), 0),
        2
    ) AS cumulative_pct_of_all_churn
FROM cohort_agg
ORDER BY tenure_cohort;


-- ============================================================================
-- 6. CUSTOMER SEGMENTATION ANALYSIS (JOIN + Conditional Aggregation)
-- ============================================================================
SELECT
    seg.cluster_id,
    seg.segment_name,
    COUNT(*) AS segment_size,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS segment_share_pct,
    ROUND(100.0 * AVG(c.churn), 2) AS observed_churn_rate_pct,
    ROUND(AVG(c.tenure), 1) AS avg_tenure_months,
    ROUND(AVG(c.monthly_charges), 2) AS avg_monthly_charges,
    ROUND(SUM(c.monthly_charges), 2) AS segment_total_mrr,
    ROUND(SUM(c.monthly_charges) FILTER (WHERE c.churn = 1), 2) AS segment_lost_mrr,
    ROUND(100.0 * AVG(CASE WHEN c.contract_type = 'Month-to-month' THEN 1 ELSE 0 END), 2)
        AS month_to_month_pct
FROM customers c
INNER JOIN customer_segments seg ON c.customer_id = seg.customer_id
GROUP BY seg.cluster_id, seg.segment_name
ORDER BY observed_churn_rate_pct DESC;


-- ============================================================================
-- 7. HIGH-RISK CUSTOMER IDENTIFICATION (Subquery + Window NTILE + Multi-Factor)
-- ============================================================================
WITH scored_customers AS (
    SELECT
        c.customer_id,
        c.contract_type,
        c.tenure,
        c.payment_method,
        c.monthly_charges,
        s.internet_service,
        s.online_security,
        s.tech_support,
        COALESCE(seg.segment_name, 'Unassigned') AS segment_name,
        seg.predicted_churn_prob,
        c.churn AS actual_churn,
        (
            CASE WHEN c.contract_type = 'Month-to-month' THEN 3 ELSE 0 END +
            CASE WHEN c.tenure <= 12 THEN 2 ELSE 0 END +
            CASE WHEN s.internet_service = 'Fiber optic' THEN 2 ELSE 0 END +
            CASE WHEN c.payment_method = 'Electronic check' THEN 1 ELSE 0 END +
            CASE WHEN s.online_security = 'No' AND s.tech_support = 'No' THEN 1 ELSE 0 END
        ) AS heuristic_risk_score
    FROM customers c
    INNER JOIN customer_services s ON c.customer_id = s.customer_id
    LEFT JOIN customer_segments seg ON c.customer_id = seg.customer_id
)
SELECT
    customer_id,
    segment_name,
    contract_type,
    tenure,
    internet_service,
    payment_method,
    monthly_charges,
    ROUND(monthly_charges * 12, 2) AS annualized_revenue_at_risk,
    heuristic_risk_score,
    predicted_churn_prob,
    NTILE(10) OVER (ORDER BY COALESCE(predicted_churn_prob, heuristic_risk_score / 9.0) DESC) AS risk_decile
FROM scored_customers
WHERE monthly_charges > (SELECT AVG(monthly_charges) FROM customers)
  AND (predicted_churn_prob >= 0.50 OR heuristic_risk_score >= 6)
ORDER BY annualized_revenue_at_risk DESC, heuristic_risk_score DESC
LIMIT 50;
