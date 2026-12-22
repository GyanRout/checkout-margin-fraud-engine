from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def generate_users(rng: np.random.Generator, n_users: int, start_ts: pd.Timestamp) -> pd.DataFrame:
    user_ids = np.arange(1, n_users + 1, dtype=np.int64)
    signup_offsets_days = rng.integers(0, 180, size=n_users)
    signup_dates = (start_ts + pd.to_timedelta(signup_offsets_days, unit="D")).normalize()

    city_tiers = rng.choice(["Tier-1", "Tier-2", "Tier-3"], size=n_users, p=[0.45, 0.35, 0.20])
    device_os = rng.choice(["Android", "iOS", "Web"], size=n_users, p=[0.62, 0.23, 0.15])
    acq_channels = rng.choice(
        ["Organic", "Paid_Search", "Paid_Social", "Referral", "Influencer"],
        size=n_users,
        p=[0.30, 0.25, 0.25, 0.12, 0.08],
    )
    is_repeat_buyer = (rng.random(n_users) < 0.38).astype(np.int8)

    return pd.DataFrame(
        {
            "user_id": user_ids,
            "signup_date": signup_dates,
            "city_tier": city_tiers,
            "device_os": device_os,
            "acquisition_channel": acq_channels,
            "is_repeat_buyer": is_repeat_buyer,
        }
    )


def generate_checkout_and_orders(
    rng: np.random.Generator,
    users_df: pd.DataFrame,
    n_checkouts: int,
    start_ts: pd.Timestamp,
    horizon_days: int = 182,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_users = len(users_df)
    user_idx = rng.integers(0, n_users, size=n_checkouts)
    user_ids = users_df["user_id"].to_numpy()[user_idx]
    user_os = users_df["device_os"].to_numpy()[user_idx]
    user_tier = users_df["city_tier"].to_numpy()[user_idx]
    user_repeat = users_df["is_repeat_buyer"].to_numpy()[user_idx]

    # Inject velocity bursts: ~4% of checkouts belong to short 15-minute user clusters.
    burst_mask = rng.random(n_checkouts) < 0.04
    base_seconds = rng.integers(0, horizon_days * 86400, size=n_checkouts)
    checkout_ts = start_ts + pd.to_timedelta(base_seconds, unit="s")
    checkout_ts = pd.to_datetime(checkout_ts)
    burst_jitter = pd.to_timedelta(rng.integers(5, 840, size=burst_mask.sum()), unit="s")
    checkout_ts_arr = checkout_ts.to_numpy(dtype="datetime64[ns]").copy()
    burst_indices = np.flatnonzero(burst_mask)
    if len(burst_indices) > 1:
        anchor_ts = checkout_ts_arr[burst_indices[:-1]]
        checkout_ts_arr[burst_indices[1:]] = anchor_ts + burst_jitter[:-1].to_numpy(dtype="timedelta64[ns]")
    checkout_ts = pd.DatetimeIndex(checkout_ts_arr)

    week_num = ((checkout_ts - start_ts).days // 7) + 1
    hour_of_day = checkout_ts.hour

    gateways = rng.choice(["UPI", "Card", "COD", "Wallet"], size=n_checkouts, p=[0.52, 0.22, 0.16, 0.10])
    app_versions = rng.choice(["v4.10.0", "v4.11.0", "v4.12.0"], size=n_checkouts, p=[0.20, 0.35, 0.45])
    ab_variant = np.where(rng.random(n_checkouts) < 0.50, "control", "treatment")

    # Anomaly 2: SRM (~3.5% drop in treatment Android checkouts) + Week 1 novelty.
    srm_drop_mask = (ab_variant == "treatment") & (user_os == "Android") & (rng.random(n_checkouts) < 0.035)
    keep_mask = ~srm_drop_mask

    user_ids = user_ids[keep_mask]
    user_os = user_os[keep_mask]
    user_tier = user_tier[keep_mask]
    user_repeat = user_repeat[keep_mask]
    checkout_ts = checkout_ts[keep_mask]
    week_num = week_num[keep_mask]
    hour_of_day = hour_of_day[keep_mask]
    gateways = gateways[keep_mask]
    app_versions = app_versions[keep_mask]
    ab_variant = ab_variant[keep_mask]
    burst_mask = burst_mask[keep_mask]

    n_kept = len(user_ids)

    # Base latency (ms) + Anomaly 1 (Week 11 UPI + v4.12.0 p99 spike).
    base_latency = rng.lognormal(mean=np.log(420), sigma=0.45, size=n_kept)
    rca_bug_mask = (week_num == 11) & (gateways == "UPI") & (app_versions == "v4.12.0")
    base_latency = np.where(rca_bug_mask, base_latency * rng.uniform(3.2, 5.5, size=n_kept), base_latency)
    latency_ms = np.clip(base_latency, 80, 15000).round(1)

    # Conversion probability from checkout -> paid.
    conv_prob = np.full(n_kept, 0.44)
    conv_prob = np.where(gateways == "COD", conv_prob - 0.07, conv_prob)
    conv_prob = np.where(week_num == 1, conv_prob + 0.04, conv_prob)  # Novelty spike
    conv_prob = np.where(week_num == 9, conv_prob - 0.05, conv_prob)  # Anomaly 3: promo hangover
    conv_prob = np.where(rca_bug_mask, conv_prob * 0.82, conv_prob)  # Anomaly 1: ~18% drop
    conv_prob = np.clip(conv_prob, 0.05, 0.85)
    is_paid = rng.random(n_kept) < conv_prob

    # Build step-level checkout events (view -> cart -> checkout -> [payment_attempt] -> [paid]).
    session_ids = np.arange(1, n_kept + 1, dtype=np.int64)
    event_rows: list[pd.DataFrame] = []

    steps_offsets = [
        ("view", -95, 0.55),
        ("cart", -55, 0.72),
        ("checkout", 0, 1.00),
    ]
    for step_name, delta_s, lat_mult in steps_offsets:
        event_rows.append(
            pd.DataFrame(
                {
                    "session_id": session_ids,
                    "user_id": user_ids,
                    "ts": checkout_ts + pd.to_timedelta(delta_s, unit="s"),
                    "step": step_name,
                    "gateway": gateways,
                    "app_version": app_versions,
                    "latency_ms": (latency_ms * lat_mult).round(1),
                    "ab_variant": ab_variant,
                }
            )
        )

    attempt_mask = rng.random(n_kept) < np.where(is_paid, 1.0, 0.65)
    if attempt_mask.any():
        event_rows.append(
            pd.DataFrame(
                {
                    "session_id": session_ids[attempt_mask],
                    "user_id": user_ids[attempt_mask],
                    "ts": checkout_ts[attempt_mask] + pd.to_timedelta(12, unit="s"),
                    "step": "payment_attempt",
                    "gateway": gateways[attempt_mask],
                    "app_version": app_versions[attempt_mask],
                    "latency_ms": latency_ms[attempt_mask],
                    "ab_variant": ab_variant[attempt_mask],
                }
            )
        )

    if is_paid.any():
        event_rows.append(
            pd.DataFrame(
                {
                    "session_id": session_ids[is_paid],
                    "user_id": user_ids[is_paid],
                    "ts": checkout_ts[is_paid] + pd.to_timedelta(25, unit="s"),
                    "step": "paid",
                    "gateway": gateways[is_paid],
                    "app_version": app_versions[is_paid],
                    "latency_ms": (latency_ms[is_paid] * 0.9).round(1),
                    "ab_variant": ab_variant[is_paid],
                }
            )
        )

    events_df = pd.concat(event_rows, ignore_index=True).sort_values("ts", kind="mergesort").reset_index(drop=True)
    events_df.insert(0, "event_id", np.arange(1, len(events_df) + 1, dtype=np.int64))

    # Build fact_orders for paid checkouts.
    paid_idx = np.flatnonzero(is_paid)
    n_orders = len(paid_idx)
    paid_weeks = week_num[paid_idx]
    paid_hours = hour_of_day[paid_idx]
    paid_tier = user_tier[paid_idx]
    paid_repeat = user_repeat[paid_idx]
    paid_burst = burst_mask[paid_idx]
    paid_gateway = gateways[paid_idx]

    gross_amount = np.round(rng.lognormal(mean=np.log(1450), sigma=0.65, size=n_orders), 2)
    # Anomaly 3: Week 8 10% sitewide promo banner.
    promo_active = paid_weeks == 8
    discount_rate = np.where(promo_active, 0.10, rng.uniform(0.0, 0.04, size=n_orders))
    discount_amount = np.round(gross_amount * discount_rate, 2)
    cogs = np.round(gross_amount * rng.uniform(0.46, 0.58, size=n_orders), 2)
    shipping_cost = np.round(np.where(paid_tier == "Tier-1", 65.0, 110.0) + rng.normal(0, 10, size=n_orders).clip(-15, 30), 2)

    # Anomaly 4: Fraud odds (~1.2% overall).
    logit = (
        -4.85
        + 0.70 * (gross_amount > 2800).astype(float)
        + 0.65 * (paid_repeat == 0).astype(float)
        + 0.75 * ((paid_hours <= 4) | (paid_hours >= 23)).astype(float)
        + 0.55 * (paid_tier == "Tier-3").astype(float)
        + 1.35 * paid_burst.astype(float)
        + 0.35 * (paid_gateway == "COD").astype(float)
    )
    fraud_prob = 1.0 / (1.0 + np.exp(-logit))
    is_chargeback = (rng.random(n_orders) < fraud_prob).astype(np.int8)
    is_refunded = np.where(is_chargeback == 1, 0, (rng.random(n_orders) < 0.06).astype(np.int8))

    orders_df = pd.DataFrame(
        {
            "order_id": np.arange(1, n_orders + 1, dtype=np.int64),
            "user_id": user_ids[paid_idx],
            "order_ts": checkout_ts[paid_idx] + pd.to_timedelta(25, unit="s"),
            "gross_amount": gross_amount,
            "discount_amount": discount_amount,
            "cogs": cogs,
            "shipping_cost": shipping_cost,
            "payment_status": np.where(is_chargeback == 1, "chargeback", "captured"),
            "is_refunded": is_refunded,
            "is_chargeback": is_chargeback,
        }
    )

    return events_df, orders_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic checkout, order, and user tables.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--users", type=int, default=85000)
    parser.add_argument("--checkouts", type=int, default=250000)
    parser.add_argument("--start-date", type=str, default="2026-06-01")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    start_ts = pd.Timestamp(args.start_date)

    raw_dir = _resolve_repo_root() / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    users_df = generate_users(rng, n_users=args.users, start_ts=start_ts)
    events_df, orders_df = generate_checkout_and_orders(
        rng=rng,
        users_df=users_df,
        n_checkouts=args.checkouts,
        start_ts=start_ts,
    )

    for name, df in [("dim_users", users_df), ("fact_checkout_events", events_df), ("fact_orders", orders_df)]:
        df.to_parquet(raw_dir / f"{name}.parquet", index=False)
        df.to_csv(raw_dir / f"{name}.csv", index=False)

    print(
        f"Generated users={len(users_df):,}, events={len(events_df):,}, "
        f"orders={len(orders_df):,} (chargeback_rate={orders_df['is_chargeback'].mean():.2%}) in {raw_dir}"
    )


if __name__ == "__main__":
    main()