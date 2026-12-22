-- 02_funnel_and_rca.sql
-- Dialect: DuckDB SQL
-- Purpose: Stepwise checkout funnel, latency bucketing, and Week 11 UPI + v4.12.0 RCA.

WITH base_events AS (
    SELECT
        e.session_id,
        e.user_id,
        u.device_os,
        u.city_tier,
        e.gateway,
        e.app_version,
        e.ts,
        DATE_TRUNC('week', e.ts) AS week_start,
        CAST(FLOOR(DATE_DIFF('day', MIN(e.ts) OVER (), e.ts) / 7) + 1 AS INT) AS week_num,
        e.step,
        e.latency_ms
    FROM analytics.fact_checkout_events AS e
    INNER JOIN analytics.dim_users AS u
        ON e.user_id = u.user_id
),

session_funnel AS (
    SELECT
        session_id,
        user_id,
        device_os,
        city_tier,
        gateway,
        app_version,
        MIN(week_start) AS week_start,
        MIN(week_num) AS week_num,
        MAX(CASE WHEN step = 'view' THEN 1 ELSE 0 END) AS reached_view,
        MAX(CASE WHEN step = 'cart' THEN 1 ELSE 0 END) AS reached_cart,
        MAX(CASE WHEN step = 'checkout' THEN 1 ELSE 0 END) AS reached_checkout,
        MAX(CASE WHEN step = 'payment_attempt' THEN 1 ELSE 0 END) AS reached_attempt,
        MAX(CASE WHEN step = 'paid' THEN 1 ELSE 0 END) AS reached_paid,
        MAX(CASE WHEN step IN ('checkout', 'payment_attempt', 'paid') THEN latency_ms END) AS checkout_latency_ms
    FROM base_events
    GROUP BY
        session_id,
        user_id,
        device_os,
        city_tier,
        gateway,
        app_version
),

-- Query 1: Stepwise funnel & conversion rates by gateway and OS.
funnel_by_gateway_os AS (
    SELECT
        gateway,
        device_os,
        COUNT(*) AS sessions_total,
        SUM(reached_view) AS views,
        SUM(reached_cart) AS carts,
        SUM(reached_checkout) AS checkouts,
        SUM(reached_attempt) AS payment_attempts,
        SUM(reached_paid) AS paid_orders,
        ROUND(100.0 * SUM(reached_cart) / NULLIF(SUM(reached_view), 0), 2) AS view_to_cart_pct,
        ROUND(100.0 * SUM(reached_checkout) / NULLIF(SUM(reached_cart), 0), 2) AS cart_to_checkout_pct,
        ROUND(100.0 * SUM(reached_attempt) / NULLIF(SUM(reached_checkout), 0), 2) AS checkout_to_attempt_pct,
        ROUND(100.0 * SUM(reached_paid) / NULLIF(SUM(reached_checkout), 0), 2) AS checkout_to_paid_pct
    FROM session_funnel
    GROUP BY gateway, device_os
),

-- Query 2: Latency buckets & checkout-to-paid conversion.
latency_bucketed AS (
    SELECT
        gateway,
        app_version,
        week_num,
        CASE
            WHEN checkout_latency_ms < 400 THEN '01_fast_lt_400ms'
            WHEN checkout_latency_ms < 900 THEN '02_moderate_400_900ms'
            WHEN checkout_latency_ms < 2000 THEN '03_slow_900_2000ms'
            ELSE '04_severe_gte_2000ms'
        END AS latency_bucket,
        COUNT(*) AS checkout_sessions,
        SUM(reached_paid) AS paid_sessions,
        ROUND(100.0 * SUM(reached_paid) / NULLIF(COUNT(*), 0), 2) AS paid_conv_pct,
        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY checkout_latency_ms), 1) AS p50_ms,
        ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY checkout_latency_ms), 1) AS p95_ms,
        ROUND(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY checkout_latency_ms), 1) AS p99_ms
    FROM session_funnel
    WHERE reached_checkout = 1
    GROUP BY
        gateway,
        app_version,
        week_num,
        latency_bucket
),

-- Query 3: Weekly slice RCA with trailing 4-week baseline (excludes current week).
weekly_slice_metrics AS (
    SELECT
        gateway,
        app_version,
        week_num,
        COUNT(*) AS checkouts,
        SUM(reached_paid) AS paid_orders,
        1.0 * SUM(reached_paid) / NULLIF(COUNT(*), 0) AS paid_conv_rate,
        PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY checkout_latency_ms) AS p99_latency_ms
    FROM session_funnel
    WHERE reached_checkout = 1
    GROUP BY gateway, app_version, week_num
),

rca_comparison AS (
    SELECT
        gateway,
        app_version,
        week_num,
        checkouts,
        paid_orders,
        ROUND(100.0 * paid_conv_rate, 2) AS paid_conv_pct,
        ROUND(p99_latency_ms, 1) AS p99_latency_ms,
        ROUND(
            100.0 * AVG(paid_conv_rate) OVER (
                PARTITION BY gateway, app_version
                ORDER BY week_num
                ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
            ),
            2
        ) AS baseline_4w_conv_pct,
        ROUND(
            AVG(p99_latency_ms) OVER (
                PARTITION BY gateway, app_version
                ORDER BY week_num
                ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
            ),
            1
        ) AS baseline_4w_p99_ms,
        ROUND(
            100.0 * (
                paid_conv_rate - AVG(paid_conv_rate) OVER (
                    PARTITION BY gateway, app_version
                    ORDER BY week_num
                    ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
                )
            ),
            2
        ) AS conv_delta_pp_vs_4w
    FROM weekly_slice_metrics
)

SELECT
    gateway,
    app_version,
    week_num,
    checkouts,
    paid_orders,
    paid_conv_pct,
    baseline_4w_conv_pct,
    conv_delta_pp_vs_4w,
    p99_latency_ms,
    baseline_4w_p99_ms
FROM rca_comparison
WHERE week_num = 11
ORDER BY conv_delta_pp_vs_4w ASC, p99_latency_ms DESC;