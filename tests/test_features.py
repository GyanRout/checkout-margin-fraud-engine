from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import compute_point_in_time_features  # noqa: E402


def _make_synthetic_slice() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.DataFrame(
        {
            "user_id": [101, 102],
            "signup_date": pd.to_datetime(["2026-05-01", "2026-05-15"]),
            "city_tier": ["Tier-1", "Tier-2"],
            "device_os": ["Android", "iOS"],
            "acquisition_channel": ["Organic", "Paid_Search"],
            "is_repeat_buyer": [0, 1],
        }
    )

    t0 = pd.Timestamp("2026-06-10 10:00:00")
    t1 = pd.Timestamp("2026-06-10 10:05:00")
    t_future = pd.Timestamp("2026-06-10 11:00:00")

    events = pd.DataFrame(
        {
            "event_id": [1, 2, 3, 4],
            "session_id": [1, 1, 2, 3],
            "user_id": [101, 101, 101, 102],
            "ts": [t0, t_future, t1, t0],
            "step": ["checkout", "payment_attempt", "checkout", "checkout"],
            "gateway": ["UPI", "Card", "UPI", "COD"],
            "app_version": ["v4.12.0", "v9.9.9", "v4.12.0", "v4.11.0"],
            "latency_ms": [450.0, 9999.0, 620.0, 500.0],
            "ab_variant": ["control", "control", "control", "treatment"],
        }
    )

    orders = pd.DataFrame(
        {
            "order_id": [10, 11, 12],
            "user_id": [101, 101, 102],
            "order_ts": [t0, t1, t0],
            "gross_amount": [1500.0, 3200.0, 900.0],
            "discount_amount": [150.0, 0.0, 45.0],
            "cogs": [750.0, 1600.0, 450.0],
            "shipping_cost": [65.0, 65.0, 110.0],
            "payment_status": ["chargeback", "captured", "captured"],
            "is_refunded": [0, 0, 0],
            "is_chargeback": [1, 0, 0],
        }
    )
    return users, events, orders


def test_point_in_time_velocity_has_no_self_or_future_leakage() -> None:
    users, events, orders = _make_synthetic_slice()
    out = compute_point_in_time_features(users, events, orders).set_index("order_id")

    assert len(out) == len(orders)
    assert out.loc[10, "user_prior_order_count"] == 0.0
    assert out.loc[10, "user_prior_orders_15m"] == 0.0
    assert out.loc[11, "user_prior_order_count"] == 1.0
    assert out.loc[11, "user_prior_orders_15m"] == 1.0
    assert out.loc[11, "user_prior_spend_7d"] == 1500.0


def test_asof_join_ignores_future_latency_spike() -> None:
    users, events, orders = _make_synthetic_slice()
    out = compute_point_in_time_features(users, events, orders).set_index("order_id")

    # Event 2 (latency 9999.0, v9.9.9) occurs at 11:00, strictly after order 10 (10:00).
    assert out.loc[10, "latency_ms"] == 450.0
    assert out.loc[10, "app_version"] == "v4.12.0"


def test_no_nan_explosion_and_valid_margin_bounds() -> None:
    users, events, orders = _make_synthetic_slice()
    out = compute_point_in_time_features(users, events, orders)

    engineered_cols = [
        "days_since_signup",
        "latency_ms",
        "user_prior_orders_15m",
        "user_prior_orders_24h",
        "user_prior_spend_7d",
        "user_prior_order_count",
        "net_revenue",
        "contribution_margin_inr",
        "discount_rate",
        "amount_to_prior_7d_ratio",
    ]
    assert not out[engineered_cols].isna().any().any()
    assert np.isfinite(out[engineered_cols].to_numpy()).all()
    assert ((out["discount_rate"] >= 0.0) & (out["discount_rate"] <= 1.0)).all()