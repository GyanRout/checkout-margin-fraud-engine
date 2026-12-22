from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def compute_point_in_time_features(
    users_df: pd.DataFrame,
    events_df: pd.DataFrame,
    orders_df: pd.DataFrame,
) -> pd.DataFrame:
    orders = orders_df.copy()
    users = users_df.copy()
    events = events_df.copy()

    orders["order_ts"] = pd.to_datetime(orders["order_ts"])
    events["ts"] = pd.to_datetime(events["ts"])

    # Merge static user attributes (low-cardinality dimension attributes).
    df = orders.merge(
        users[["user_id", "signup_date", "city_tier", "device_os", "acquisition_channel", "is_repeat_buyer"]],
        on="user_id",
        how="left",
    )
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["days_since_signup"] = (df["order_ts"].dt.normalize() - df["signup_date"]).dt.days.clip(lower=0)

    # Sort chronologically so every rolling window is strictly causal in time.
    df = df.sort_values(["order_ts", "order_id"], kind="mergesort").reset_index(drop=True)

    # Attach checkout-level telemetry (gateway, app_version, latency_ms) using backward asof join
    # so we never read future events after order_ts.
    checkout_events = (
        events[events["step"].isin(["checkout", "payment_attempt", "paid"])]
        .sort_values(["ts", "event_id"], kind="mergesort")
        .copy()
    )
    checkout_events["event_ts_num"] = checkout_events["ts"].astype("int64")
    df["order_ts_num"] = df["order_ts"].astype("int64")

    # Aggregate latest pre-order checkout latency per user via merge_asof on int64 timestamps.
    df_user_sorted = df.sort_values(["order_ts_num", "user_id"], kind="mergesort")
    ev_user_sorted = checkout_events.sort_values(["event_ts_num", "user_id"], kind="mergesort")

    asof_merged = pd.merge_asof(
        df_user_sorted[["order_id", "user_id", "order_ts_num"]],
        ev_user_sorted[["user_id", "event_ts_num", "latency_ms", "gateway", "app_version"]],
        left_on="order_ts_num",
        right_on="event_ts_num",
        by="user_id",
        direction="backward",
        allow_exact_matches=True,
    )
    df = df.merge(
        asof_merged[["order_id", "latency_ms", "gateway", "app_version"]],
        on="order_id",
        how="left",
    )

    # Point-in-time user order velocity & spend windows (strictly prior orders via closed="left").
    # Note: pandas rolling with a DatetimeIndex supports time offsets cleanly per user.
    df_indexed = df.set_index("order_ts").sort_index()
    prior_15m_count = np.zeros(len(df), dtype=np.float32)
    prior_24h_count = np.zeros(len(df), dtype=np.float32)
    prior_7d_spend = np.zeros(len(df), dtype=np.float32)
    prior_order_count = np.zeros(len(df), dtype=np.float32)

    # Map back to original positional order using order_id lookup.
    pos_map = pd.Series(np.arange(len(df)), index=df["order_id"].to_numpy())

    for _, grp in df_indexed.groupby("user_id", sort=False):
        grp_sorted = grp.sort_index()
        idx_pos = pos_map.loc[grp_sorted["order_id"].to_numpy()].to_numpy()

        # closed="left" excludes the current order_ts row, preventing self-leakage.
        c_15m = grp_sorted["order_id"].rolling("15min", closed="left").count().to_numpy(dtype=np.float32)
        c_24h = grp_sorted["order_id"].rolling("24h", closed="left").count().to_numpy(dtype=np.float32)
        s_7d = grp_sorted["gross_amount"].rolling("7D", closed="left").sum().fillna(0.0).to_numpy(dtype=np.float32)
        hist_n = np.arange(len(grp_sorted), dtype=np.float32)

        prior_15m_count[idx_pos] = c_15m
        prior_24h_count[idx_pos] = c_24h
        prior_7d_spend[idx_pos] = s_7d
        prior_order_count[idx_pos] = hist_n

    df["user_prior_orders_15m"] = np.nan_to_num(prior_15m_count, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    df["user_prior_orders_24h"] = np.nan_to_num(prior_24h_count, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    df["user_prior_spend_7d"] = np.nan_to_num(prior_7d_spend, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    df["user_prior_order_count"] = np.nan_to_num(prior_order_count, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Calendar, margin, and interaction features available at checkout time.
    df["order_hour"] = df["order_ts"].dt.hour.astype(np.int16)
    df["order_dayofweek"] = df["order_ts"].dt.dayofweek.astype(np.int16)
    df["is_odd_hour"] = ((df["order_hour"] <= 4) | (df["order_hour"] >= 23)).astype(np.int8)
    df["net_revenue"] = (df["gross_amount"] - df["discount_amount"]).clip(lower=0.0)
    df["contribution_margin_inr"] = df["net_revenue"] - df["cogs"] - df["shipping_cost"]
    df["discount_rate"] = np.where(df["gross_amount"] > 0, df["discount_amount"] / df["gross_amount"], 0.0)
    df["amount_to_prior_7d_ratio"] = df["gross_amount"] / (df["user_prior_spend_7d"] + 1.0)
    df["is_high_value_first_order"] = ((df["gross_amount"] > 2800.0) & (df["user_prior_order_count"] == 0)).astype(np.int8)

    # Clean missing telemetry without dropping rows (preserve auditability).
    df["latency_ms"] = df["latency_ms"].fillna(df["latency_ms"].median())
    df["gateway"] = df["gateway"].fillna("UNKNOWN")
    df["app_version"] = df["app_version"].fillna("UNKNOWN")

    # Drop helper epoch columns.
    df = df.drop(columns=["order_ts_num"])
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free point-in-time fraud feature table.")
    parser.add_argument("--input-dir", type=str, default="data/raw")
    parser.add_argument("--output-path", type=str, default="data/processed/fraud_features.parquet")
    args = parser.parse_args()

    root = _resolve_repo_root()
    in_dir = root / args.input_dir
    out_path = root / args.output_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    users_df = pd.read_parquet(in_dir / "dim_users.parquet")
    events_df = pd.read_parquet(in_dir / "fact_checkout_events.parquet")
    orders_df = pd.read_parquet(in_dir / "fact_orders.parquet")

    features_df = compute_point_in_time_features(users_df, events_df, orders_df)
    features_df.to_parquet(out_path, index=False)
    print(f"Wrote {len(features_df):,} rows x {features_df.shape[1]} cols to {out_path}")


if __name__ == "__main__":
    main()