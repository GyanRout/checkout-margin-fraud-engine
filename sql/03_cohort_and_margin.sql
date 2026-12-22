-- 03_cohort_and_margin.sql
-- Dialect: DuckDB SQL
-- Purpose: Signup cohort retention and net contribution margin after promos,
--          refunds, and chargebacks.

WITH user_cohorts AS (
    SELECT
        user_id,
        acquisition_channel,
        city_tier,
        device_os,
        DATE_TRUNC('week', CAST(signup_date AS TIMESTAMP)) AS cohort_week
    FROM analytics.dim_users
),

order_economics AS (
    SELECT
        o.order_id,
        o.user_id,
        u.acquisition_channel,
        u.city_tier,
        u.device_os,
        u.cohort_week,
        DATE_TRUNC('week', o.order_ts) AS order_week,
        CAST(DATE_DIFF('day', u.cohort_week, DATE_TRUNC('week', o.order_ts)) / 7 AS INT) AS weeks_since_cohort,
        o.gross_amount,
        o.discount_amount,
        (o.gross_amount - o.discount_amount) AS net_revenue_inr,
        o.cogs,
        o.shipping_cost,
        o.is_refunded,
        o.is_chargeback,
        -- Refunds reverse net revenue; chargebacks reverse net revenue and add dispute exposure.
        CASE
            WHEN o.is_chargeback = 1 THEN -250.0 - o.cogs - o.shipping_cost
            WHEN o.is_refunded = 1 THEN -o.cogs - o.shipping_cost
            ELSE (o.gross_amount - o.discount_amount) - o.cogs - o.shipping_cost
        END AS net_contribution_margin_inr
    FROM analytics.fact_orders AS o
    INNER JOIN user_cohorts AS u
        ON o.user_id = u.user_id
),

-- Query 1: Weekly signup cohort retention matrix (orders placed in cohort_week or later).
cohort_activity AS (
    SELECT
        cohort_week,
        weeks_since_cohort,
        COUNT(DISTINCT user_id) AS active_buyers
    FROM order_economics
    WHERE weeks_since_cohort >= 0
    GROUP BY cohort_week, weeks_since_cohort
),

cohort_retention AS (
    SELECT
        cohort_week,
        weeks_since_cohort,
        active_buyers,
        FIRST_VALUE(active_buyers) OVER (
            PARTITION BY cohort_week
            ORDER BY weeks_since_cohort ASC
        ) AS cohort_base_buyers,
        ROUND(
            100.0 * active_buyers / NULLIF(
                FIRST_VALUE(active_buyers) OVER (
                    PARTITION BY cohort_week
                    ORDER BY weeks_since_cohort ASC
                ),
                0
            ),
            2
        ) AS retention_pct
    FROM cohort_activity
),

-- Query 2: Weekly contribution margin, promo intensity, and loss drag (Weeks 7-10 highlight).
weekly_margin_summary AS (
    SELECT
        order_week,
        acquisition_channel,
        COUNT(*) AS orders_count,
        ROUND(SUM(gross_amount), 2) AS gross_revenue_inr,
        ROUND(SUM(discount_amount), 2) AS total_discounts_inr,
        ROUND(100.0 * SUM(discount_amount) / NULLIF(SUM(gross_amount), 0), 2) AS discount_rate_pct,
        ROUND(SUM(net_revenue_inr), 2) AS net_revenue_inr,
        ROUND(SUM(CASE WHEN is_refunded = 1 THEN net_revenue_inr ELSE 0.0 END), 2) AS refunded_revenue_inr,
        ROUND(SUM(CASE WHEN is_chargeback = 1 THEN gross_amount + 250.0 ELSE 0.0 END), 2) AS chargeback_exposure_inr,
        ROUND(SUM(net_contribution_margin_inr), 2) AS net_contribution_margin_inr,
        ROUND(
            100.0 * SUM(net_contribution_margin_inr) / NULLIF(SUM(gross_amount), 0),
            2
        ) AS cm_margin_pct_of_gross
    FROM order_economics
    GROUP BY order_week, acquisition_channel
)

SELECT
    order_week,
    acquisition_channel,
    orders_count,
    gross_revenue_inr,
    total_discounts_inr,
    discount_rate_pct,
    net_revenue_inr,
    refunded_revenue_inr,
    chargeback_exposure_inr,
    net_contribution_margin_inr,
    cm_margin_pct_of_gross,
    ROUND(
        net_contribution_margin_inr - LAG(net_contribution_margin_inr, 1) OVER (
            PARTITION BY acquisition_channel
            ORDER BY order_week
        ),
        2
    ) AS wow_cm_delta_inr
FROM weekly_margin_summary
ORDER BY order_week, acquisition_channel;