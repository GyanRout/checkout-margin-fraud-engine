-- 04_ab_srm_diagnostics.sql
-- Dialect: DuckDB SQL
-- Purpose: A/B variant split counts, SRM ratio checks, guardrails, and pre/early-window balance.

WITH session_agg AS (
    SELECT
        e.session_id,
        e.user_id,
        u.device_os,
        u.city_tier,
        u.acquisition_channel,
        u.signup_date,
        e.gateway,
        e.app_version,
        e.ab_variant,
        MIN(e.ts) AS exposure_ts,
        MAX(CASE WHEN e.step = 'checkout' THEN 1 ELSE 0 END) AS reached_checkout,
        MAX(CASE WHEN e.step = 'payment_attempt' THEN 1 ELSE 0 END) AS reached_attempt,
        MAX(CASE WHEN e.step = 'paid' THEN 1 ELSE 0 END) AS converted_paid,
        MAX(CASE WHEN e.step IN ('checkout', 'payment_attempt', 'paid') THEN e.latency_ms END) AS latency_ms
    FROM analytics.fact_checkout_events AS e
    INNER JOIN analytics.dim_users AS u
        ON e.user_id = u.user_id
    WHERE e.ab_variant IN ('control', 'treatment')
    GROUP BY
        e.session_id,
        e.user_id,
        u.device_os,
        u.city_tier,
        u.acquisition_channel,
        u.signup_date,
        e.gateway,
        e.app_version,
        e.ab_variant
),

session_exposure AS (
    SELECT
        session_id,
        user_id,
        device_os,
        city_tier,
        acquisition_channel,
        signup_date,
        gateway,
        app_version,
        ab_variant,
        exposure_ts,
        CAST(FLOOR(DATE_DIFF('day', MIN(exposure_ts) OVER (), exposure_ts) / 7) + 1 AS INT) AS experiment_week,
        reached_checkout,
        reached_attempt,
        converted_paid,
        latency_ms
    FROM session_agg
),

-- Check 1: Variant split counts & deviation from 50/50 by device_os.
srm_by_os AS (
    SELECT
        device_os,
        COUNT(*) FILTER (WHERE ab_variant = 'control') AS control_sessions,
        COUNT(*) FILTER (WHERE ab_variant = 'treatment') AS treatment_sessions,
        COUNT(*) AS total_sessions,
        ROUND(
            100.0 * COUNT(*) FILTER (WHERE ab_variant = 'treatment') / NULLIF(COUNT(*), 0),
            2
        ) AS observed_treatment_pct,
        ROUND(
            ABS(
                (1.0 * COUNT(*) FILTER (WHERE ab_variant = 'treatment') / NULLIF(COUNT(*), 0)) - 0.50
            ) * 100.0,
            2
        ) AS abs_deviation_from_50_pp,
        -- Pearson chi-square contribution for 50/50 expected split (df = 1).
        ROUND(
            POWER(COUNT(*) FILTER (WHERE ab_variant = 'control') - 0.5 * COUNT(*), 2)
                / NULLIF(0.5 * COUNT(*), 0)
            + POWER(COUNT(*) FILTER (WHERE ab_variant = 'treatment') - 0.5 * COUNT(*), 2)
                / NULLIF(0.5 * COUNT(*), 0),
            4
        ) AS chi2_stat_df1
    FROM session_exposure
    WHERE reached_checkout = 1
    GROUP BY device_os
),

-- Check 2: Guardrail metrics (conversion, attempt rate, p99 latency) by variant & OS.
guardrails_by_variant_os AS (
    SELECT
        ab_variant,
        device_os,
        COUNT(*) AS checkout_sessions,
        ROUND(100.0 * AVG(reached_attempt), 2) AS attempt_rate_pct,
        ROUND(100.0 * AVG(converted_paid), 2) AS paid_conv_pct,
        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms), 1) AS p50_latency_ms,
        ROUND(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms), 1) AS p99_latency_ms
    FROM session_exposure
    WHERE reached_checkout = 1
    GROUP BY ab_variant, device_os
),

-- Check 3: Early-window vs post-Week-1 balance check (flags novelty / logging shifts).
window_balance AS (
    SELECT
        CASE WHEN experiment_week = 1 THEN 'week_1_early' ELSE 'week_2_plus' END AS period_bucket,
        ab_variant,
        COUNT(*) AS checkout_sessions,
        ROUND(100.0 * AVG(converted_paid), 2) AS paid_conv_pct,
        ROUND(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms), 1) AS p99_latency_ms
    FROM session_exposure
    WHERE reached_checkout = 1
    GROUP BY
        CASE WHEN experiment_week = 1 THEN 'week_1_early' ELSE 'week_2_plus' END,
        ab_variant
)

SELECT
    s.device_os,
    s.control_sessions,
    s.treatment_sessions,
    s.total_sessions,
    s.observed_treatment_pct,
    s.abs_deviation_from_50_pp,
    s.chi2_stat_df1,
    CASE WHEN s.chi2_stat_df1 >= 10.828 THEN 'SRM_BLOCK (p<0.001)' ELSE 'PASS' END AS srm_gate,
    g_c.paid_conv_pct AS control_conv_pct,
    g_t.paid_conv_pct AS treatment_conv_pct,
    ROUND(g_t.paid_conv_pct - g_c.paid_conv_pct, 2) AS naive_conv_diff_pp,
    g_c.p99_latency_ms AS control_p99_ms,
    g_t.p99_latency_ms AS treatment_p99_ms
FROM srm_by_os AS s
LEFT JOIN guardrails_by_variant_os AS g_c
    ON s.device_os = g_c.device_os AND g_c.ab_variant = 'control'
LEFT JOIN guardrails_by_variant_os AS g_t
    ON s.device_os = g_t.device_os AND g_t.ab_variant = 'treatment'
ORDER BY s.chi2_stat_df1 DESC;
