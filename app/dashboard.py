from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ab_diagnostics import compute_mde_two_proportions, srm_chi_square, two_prop_diff_ci  # noqa: E402
from cost_threshold import build_three_tier_policy_summary, compute_expected_loss_curve  # noqa: E402


st.set_page_config(
    page_title="Checkout Conversion, Margin & Fraud Triage",
    page_icon="📉",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict[str, object]:
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    reports_dir = ROOT / "reports"

    users = pd.read_parquet(raw_dir / "dim_users.parquet")
    events = pd.read_parquet(raw_dir / "fact_checkout_events.parquet")
    orders = pd.read_parquet(raw_dir / "fact_orders.parquet")
    preds_path = proc_dir / "fraud_oof_predictions.parquet"
    preds = pd.read_parquet(preds_path) if preds_path.exists() else pd.DataFrame()

    metrics_path = reports_dir / "model_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    return {
        "users": users,
        "events": events,
        "orders": orders,
        "preds": preds,
        "metrics": metrics,
    }


def main() -> None:
    st.title("Checkout Conversion, Margin & Fraud Triage Engine")
    st.caption("Simulated telemetry (250k checkouts, 6 months) — RCA, A/B integrity audit, and ₹ cost-calibrated risk triage.")

    data = load_artifacts()
    users: pd.DataFrame = data["users"]  # type: ignore[assignment]
    events: pd.DataFrame = data["events"]  # type: ignore[assignment]
    orders: pd.DataFrame = data["orders"]  # type: ignore[assignment]
    preds: pd.DataFrame = data["preds"]  # type: ignore[assignment]
    metrics: dict = data["metrics"]  # type: ignore[assignment]

    events_merged = events.copy()
    events_merged["ts"] = pd.to_datetime(events_merged["ts"])
    start_ts = events_merged["ts"].min().normalize()
    events_merged["week"] = ((events_merged["ts"] - start_ts).dt.days // 7) + 1
    events_merged = events_merged.merge(users[["user_id", "device_os", "city_tier"]], on="user_id", how="left")

    tab_rca, tab_ab, tab_fraud = st.tabs(
        ["Tab 1 — Funnel & Margin RCA", "Tab 2 — Experiment Audit", "Tab 3 — Fraud Cost Simulator"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Funnel & Margin RCA
    # ------------------------------------------------------------------
    with tab_rca:
        col_f1, col_f2, col_f3 = st.columns(3)
        gateway_opts = ["All"] + sorted(events_merged["gateway"].dropna().unique().tolist())
        os_opts = ["All"] + sorted(events_merged["device_os"].dropna().unique().tolist())
        week_min, week_max = int(events_merged["week"].min()), int(events_merged["week"].max())

        sel_gateway = col_f1.selectbox("Payment Gateway", gateway_opts, index=0)
        sel_os = col_f2.selectbox("Device OS", os_opts, index=0)
        sel_weeks = col_f3.slider("Week Range", min_value=week_min, max_value=week_max, value=(week_min, week_max))

        filtered = events_merged[
            (events_merged["week"] >= sel_weeks[0]) & (events_merged["week"] <= sel_weeks[1])
        ]
        if sel_gateway != "All":
            filtered = filtered[filtered["gateway"] == sel_gateway]
        if sel_os != "All":
            filtered = filtered[filtered["device_os"] == sel_os]

        checkout_sessions = set(filtered.loc[filtered["step"] == "checkout", "session_id"].unique())
        paid_sessions = set(filtered.loc[filtered["step"] == "paid", "session_id"].unique())
        conv_rate = (len(paid_sessions & checkout_sessions) / len(checkout_sessions) * 100.0) if checkout_sessions else 0.0

        pay_events = filtered[filtered["step"].isin(["checkout", "payment_attempt", "paid"])]
        p99_latency = float(np.percentile(pay_events["latency_ms"], 99)) if len(pay_events) else 0.0

        orders_copy = orders.copy()
        orders_copy["order_ts"] = pd.to_datetime(orders_copy["order_ts"])
        orders_copy["week"] = ((orders_copy["order_ts"] - start_ts).dt.days // 7) + 1
        orders_copy["cm_inr"] = (orders_copy["gross_amount"] - orders_copy["discount_amount"]) - orders_copy["cogs"] - orders_copy["shipping_cost"]
        orders_win = orders_copy[(orders_copy["week"] >= sel_weeks[0]) & (orders_copy["week"] <= sel_weeks[1])]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Checkout Sessions", f"{len(checkout_sessions):,}")
        m2.metric("Checkout → Paid Rate", f"{conv_rate:.2f}%")
        m3.metric("p99 Latency (ms)", f"{p99_latency:,.0f}")
        m4.metric("Net Contribution Margin (₹)", f"{orders_win['cm_inr'].sum():,.0f}")

        weekly_conv = (
            filtered[filtered["step"].isin(["checkout", "paid"])]
            .groupby(["week", "step"])["session_id"]
            .nunique()
            .unstack(fill_value=0)
        )
        if {"checkout", "paid"}.issubset(weekly_conv.columns):
            weekly_conv["paid_conv_pct"] = np.where(
                weekly_conv["checkout"] > 0,
                weekly_conv["paid"] / weekly_conv["checkout"] * 100.0,
                0.0,
            )
            st.subheader("Weekly Checkout → Paid Conversion (%)")
            st.line_chart(weekly_conv[["paid_conv_pct"]])

        weekly_cm = orders_copy.groupby("week")[["gross_amount", "discount_amount", "cm_inr"]].sum()
        st.subheader("Weekly Gross Revenue, Discounts & Contribution Margin (₹)")
        st.bar_chart(weekly_cm[["gross_amount", "cm_inr"]])

    # ------------------------------------------------------------------
    # Tab 2: Experiment Audit
    # ------------------------------------------------------------------
    with tab_ab:
        exposure = (
            events_merged[events_merged["step"] == "checkout"]
            .sort_values("ts")
            .drop_duplicates(subset=["session_id"], keep="first")
            .copy()
        )
        paid_ids = set(events_merged.loc[events_merged["step"] == "paid", "session_id"].unique())
        exposure["converted"] = exposure["session_id"].isin(paid_ids).astype(int)

        counts = exposure["ab_variant"].value_counts().reindex(["control", "treatment"]).fillna(0).to_numpy()
        srm = srm_chi_square(counts, np.array([0.5, 0.5]))

        ctrl = exposure[exposure["ab_variant"] == "control"]
        trt = exposure[exposure["ab_variant"] == "treatment"]
        ci = two_prop_diff_ci(int(trt["converted"].sum()), len(trt), int(ctrl["converted"].sum()), len(ctrl))
        mde = compute_mde_two_proportions(float(ctrl["converted"].mean()), float(min(len(ctrl), len(trt))))

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Treatment Share", f"{srm['observed_treatment_share'] * 100:.2f}%", delta="Target: 50.00%")
        a2.metric("SRM χ² p-value", f"{srm['p_value']:.2e}")
        a3.metric("SRM Gate Status", "BLOCK (SRM)" if srm["srm_flag"] else "PASS")
        a4.metric("Approx. MDE (abs)", f"{mde['abs_mde'] * 100:.2f} pp")

        st.info(
            f"Naive diff (Treatment - Control): {ci['diff'] * 100:+.2f} pp "
            f"(95% CI: [{ci['ci_low'] * 100:+.2f} pp, {ci['ci_high'] * 100:+.2f} pp]). "
            "Do NOT ship based on this lift while SRM is triggered."
        )

        slice_rows = []
        for os_name, grp in exposure.groupby("device_os"):
            c_arr = grp["ab_variant"].value_counts().reindex(["control", "treatment"]).fillna(0).to_numpy()
            res = srm_chi_square(c_arr, np.array([0.5, 0.5]))
            slice_rows.append(
                {
                    "device_os": os_name,
                    "control_n": int(c_arr[0]),
                    "treatment_n": int(c_arr[1]),
                    "treatment_share_pct": round(float(res["observed_treatment_share"]) * 100.0, 2),
                    "chi2_p_value": float(res["p_value"]),
                    "srm_flag": bool(res["srm_flag"]),
                }
            )
        st.subheader("SRM Diagnostic by Device OS")
        st.dataframe(pd.DataFrame(slice_rows), use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 3: Fraud Cost Simulator
    # ------------------------------------------------------------------
    with tab_fraud:
        if preds.empty:
            st.warning("Run `python src/train_evaluate.py` first to generate `data/processed/fraud_oof_predictions.parquet`.")
            return

        if metrics:
            backends = ", ".join(metrics.get("model_backends_used", ["unknown"]))
            st.caption(f"Model backends recorded: `{backends}`")
            m_cols = st.columns(3)
            m_cols[0].metric("OOF PR-AUC (Calibrated GBDT)", f"{metrics.get('oof_lgbm_calibrated', {}).get('pr_auc', 0.0):.3f}")
            m_cols[1].metric("OOF PR-AUC (LogReg Baseline)", f"{metrics.get('oof_logreg', {}).get('pr_auc', 0.0):.3f}")
            m_cols[2].metric("Brier Score (Calibrated)", f"{metrics.get('oof_lgbm_calibrated', {}).get('brier_score', 0.0):.4f}")

        s1, s2, s3 = st.columns(3)
        cb_fee = s1.slider("Chargeback Fee (₹)", min_value=50.0, max_value=1000.0, value=250.0, step=25.0)
        review_cost = s2.slider("Manual Review Cost (₹)", min_value=5.0, max_value=200.0, value=35.0, step=5.0)
        haircut = s3.slider("False-Block Margin Haircut", min_value=0.0, max_value=1.0, value=0.25, step=0.05)

        curve_df = compute_expected_loss_curve(
            df=preds,
            chargeback_fee_inr=cb_fee,
            manual_review_cost_inr=review_cost,
            false_block_margin_haircut=haircut,
        )
        opt_row = curve_df.loc[curve_df["total_loss_inr"].idxmin()]
        def_row = curve_df.iloc[(curve_df["threshold"] - 0.50).abs().argsort().iloc[0]]

        opt_t = float(opt_row["threshold"])
        ref_row = curve_df.iloc[(curve_df["threshold"] - 0.50).abs().argsort().iloc[0]]
        ref_t = float(ref_row["threshold"])
        block_t = float(max(opt_t, np.quantile(preds["prob_lgbm_calibrated"].to_numpy(dtype=np.float64), 0.995)))
        savings_vs_ref = float(ref_row["total_loss_inr"] - opt_row["total_loss_inr"])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Optimal Threshold", f"{opt_t:.2f}")
        k2.metric("Expected Loss @ Optimal (₹)", f"{opt_row['total_loss_inr']:,.0f}")
        k3.metric(f"Savings vs {ref_t:.2f} Cutoff (₹)", f"{savings_vs_ref:+,.2f}")
        k4.metric("Recall @ Optimal", f"{opt_row['recall'] * 100:.1f}%")

        st.subheader("Expected Rupee Loss Across Thresholds")
        st.line_chart(curve_df.set_index("threshold")[["total_loss_inr"]])

        tier_summary = build_three_tier_policy_summary(preds, review_threshold=opt_t, block_threshold=block_t)
        st.subheader("3-Tier Risk Triage Policy Breakdown")
        st.json(tier_summary)


if __name__ == "__main__":
    main()