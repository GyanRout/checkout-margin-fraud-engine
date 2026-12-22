-- 01_schema_and_load.sql
-- Dialect: DuckDB SQL
-- Purpose: Create star-schema tables, load raw Parquet extracts idempotently,
--          and run post-load grain, null, and referential-integrity audits.

CREATE SCHEMA IF NOT EXISTS analytics;

CREATE TABLE IF NOT EXISTS analytics.dim_users (
    user_id             BIGINT PRIMARY KEY,
    signup_date         DATE NOT NULL,
    city_tier           VARCHAR NOT NULL,
    device_os           VARCHAR NOT NULL,
    acquisition_channel VARCHAR NOT NULL,
    is_repeat_buyer     SMALLINT NOT NULL CHECK (is_repeat_buyer IN (0, 1))
);

CREATE TABLE IF NOT EXISTS analytics.fact_checkout_events (
    event_id        BIGINT PRIMARY KEY,
    session_id      BIGINT NOT NULL,
    user_id         BIGINT NOT NULL,
    ts              TIMESTAMP NOT NULL,
    step            VARCHAR NOT NULL,
    gateway         VARCHAR NOT NULL,
    app_version     VARCHAR NOT NULL,
    latency_ms      DOUBLE NOT NULL CHECK (latency_ms >= 0),
    ab_variant      VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS analytics.fact_orders (
    order_id        BIGINT PRIMARY KEY,
    user_id         BIGINT NOT NULL,
    order_ts        TIMESTAMP NOT NULL,
    gross_amount    DOUBLE NOT NULL CHECK (gross_amount >= 0),
    discount_amount DOUBLE NOT NULL CHECK (discount_amount >= 0),
    cogs            DOUBLE NOT NULL CHECK (cogs >= 0),
    shipping_cost   DOUBLE NOT NULL CHECK (shipping_cost >= 0),
    payment_status  VARCHAR NOT NULL,
    is_refunded     SMALLINT NOT NULL CHECK (is_refunded IN (0, 1)),
    is_chargeback   SMALLINT NOT NULL CHECK (is_chargeback IN (0, 1))
);

-- Reload cleanly so re-running the script stays idempotent (no duplicate PKs).
TRUNCATE TABLE analytics.fact_checkout_events;
TRUNCATE TABLE analytics.fact_orders;
TRUNCATE TABLE analytics.dim_users;

INSERT INTO analytics.dim_users
SELECT
    CAST(user_id AS BIGINT),
    CAST(signup_date AS DATE),
    CAST(city_tier AS VARCHAR),
    CAST(device_os AS VARCHAR),
    CAST(acquisition_channel AS VARCHAR),
    CAST(is_repeat_buyer AS SMALLINT)
FROM read_parquet('data/raw/dim_users.parquet');

INSERT INTO analytics.fact_checkout_events
SELECT
    CAST(event_id AS BIGINT),
    CAST(session_id AS BIGINT),
    CAST(user_id AS BIGINT),
    CAST(ts AS TIMESTAMP),
    CAST(step AS VARCHAR),
    CAST(gateway AS VARCHAR),
    CAST(app_version AS VARCHAR),
    CAST(latency_ms AS DOUBLE),
    CAST(ab_variant AS VARCHAR)
FROM read_parquet('data/raw/fact_checkout_events.parquet');

INSERT INTO analytics.fact_orders
SELECT
    CAST(order_id AS BIGINT),
    CAST(user_id AS BIGINT),
    CAST(order_ts AS TIMESTAMP),
    CAST(gross_amount AS DOUBLE),
    CAST(discount_amount AS DOUBLE),
    CAST(cogs AS DOUBLE),
    CAST(shipping_cost AS DOUBLE),
    CAST(payment_status AS VARCHAR),
    CAST(is_refunded AS SMALLINT),
    CAST(is_chargeback AS SMALLINT)
FROM read_parquet('data/raw/fact_orders.parquet');

-- Post-load data-quality gate (should return 0 orphan rows).
SELECT
    (SELECT COUNT(*) FROM analytics.fact_checkout_events e
     LEFT JOIN analytics.dim_users u ON e.user_id = u.user_id
     WHERE u.user_id IS NULL) AS orphan_event_users,
    (SELECT COUNT(*) FROM analytics.fact_orders o
     LEFT JOIN analytics.dim_users u ON o.user_id = u.user_id
     WHERE u.user_id IS NULL) AS orphan_order_users,
    (SELECT COUNT(*) FROM analytics.fact_orders
     WHERE discount_amount > gross_amount) AS invalid_discount_orders;