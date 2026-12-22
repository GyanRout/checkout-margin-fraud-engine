from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def compute_expected_loss_curve(
    df: pd.DataFrame,
    prob_col: str = "prob_lgbm_calibrated",
    chargeback_fee_inr: float = 250.0,
    manual_review_cost_inr: float = 35.0,
    false_block_margin_haircut: float = 0.25,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    if thresholds is None:
        p_max = float(np.nanmax(df[prob_col].to_numpy(dtype=np.float64)))
        upper = min(0.90, max(0.12, np.ceil(p_max * 100.0) / 100.0 + 0.02))
        thresholds = np.round(np.linspace(0.005, upper, 120), 4)

    probs = df[prob_col].to_numpy(dtype=np.float64)
    y_true = df["is_chargeback"].to_numpy(dtype=np.int64)
    gross = df["gross_amount"].to_numpy(dtype=np.float64)
    margin = np.maximum(df["contribution_margin_inr"].to_numpy(dtype=np.float64), 0.0)

    # Loss when a true chargeback slips through unflagged.
    fn_loss = gross + chargeback_fee_inr
    # Friction/opportunity cost when a genuine order is flagged for review/step-up.
    fp_loss = manual_review_cost_inr + false_block_margin_haircut * margin

    rows: list[dict[str, float]] = []
    baseline_loss = float((y_true * fn_loss).sum())

    for t in thresholds:
        pred = (probs >= t).astype(np.int64)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())

        # True positives still pay manual review cost, avoiding the much larger FN chargeback loss.
        total_loss = float(tp * manual_review_cost_inr + fp * fp_loss[pred == 1].sum() + fn * fn_loss[y_true == 1][pred[y_true == 1] == 0].sum())
        # Compute exact per-row loss cleanly using masks.
        row_loss = np.where(
            y_true == 1,
            np.where(pred == 1, manual_review_cost_inr, fn_loss),
            np.where(pred == 1, fp_loss, 0.0),
        )
        total_loss = float(row_loss.sum())
        savings_vs_no_model = baseline_loss - total_loss

        prec = float(precision_score(y_true, pred, zero_division=0))
        rec = float(recall_score(y_true, pred, zero_division=0))
        review_rate = float(pred.mean())

        rows.append(
            {
                "threshold": float(t),
                "total_loss_inr": total_loss,
                "baseline_no_model_loss_inr": baseline_loss,
                "savings_vs_no_model_inr": float(savings_vs_no_model),
                "precision": prec,
                "recall": rec,
                "review_rate": review_rate,
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "tn": float(tn),
            }
        )

    return pd.DataFrame(rows)


def build_three_tier_policy_summary(
    df: pd.DataFrame,
    prob_col: str = "prob_lgbm_calibrated",
    review_threshold: float = 0.24,
    block_threshold: float = 0.72,
) -> dict[str, float | int]:
    probs = df[prob_col].to_numpy(dtype=np.float64)
    y_true = df["is_chargeback"].to_numpy(dtype=np.int64)

    tiers = np.where(probs >= block_threshold, "BLOCK_STEPUP", np.where(probs >= review_threshold, "MANUAL_REVIEW", "AUTO_APPROVE"))
    n_total = len(df)
    n_approve = int((tiers == "AUTO_APPROVE").sum())
    n_review = int((tiers == "MANUAL_REVIEW").sum())
    n_block = int((tiers == "BLOCK_STEPUP").sum())

    cb_in_block = int(y_true[tiers == "BLOCK_STEPUP"].sum())
    cb_in_review = int(y_true[tiers == "MANUAL_REVIEW"].sum())
    cb_in_approve = int(y_true[tiers == "AUTO_APPROVE"].sum())
    total_cb = max(int(y_true.sum()), 1)

    return {
        "review_threshold": float(review_threshold),
        "block_threshold": float(block_threshold),
        "orders_evaluated": int(n_total),
        "auto_approve_share": float(n_approve / max(n_total, 1)),
        "manual_review_share": float(n_review / max(n_total, 1)),
        "block_stepup_share": float(n_block / max(n_total, 1)),
        "chargebacks_captured_share": float((cb_in_block + cb_in_review) / total_cb),
        "chargebacks_missed_share": float(cb_in_approve / total_cb),
    }


def save_cost_curve_plot(curve_df: pd.DataFrame, optimal_t: float, default_t: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))

    ax1.plot(curve_df["threshold"], curve_df["total_loss_inr"], color="#1D4ED8", linewidth=2.2, label="Expected Loss (₹)")
    ax1.axvline(optimal_t, color="#059669", linestyle="--", linewidth=1.8, label=f"Optimal Threshold ({optimal_t:.2f})")
    ax1.axvline(default_t, color="#DC2626", linestyle=":", linewidth=1.8, label=f"Default Threshold ({default_t:.2f})")
    ax1.set_xlabel("Fraud Probability Threshold")
    ax1.set_ylabel("Expected OOF Loss (₹)", color="#1D4ED8")
    ax1.tick_params(axis="y", labelcolor="#1D4ED8")

    ax2 = ax1.twinx()
    ax2.plot(curve_df["threshold"], curve_df["recall"] * 100.0, color="#D97706", linewidth=1.6, alpha=0.85, label="Recall (%)")
    ax2.set_ylabel("Recall (%)", color="#D97706")
    ax2.tick_params(axis="y", labelcolor="#D97706")

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper center", ncol=2)
    ax1.set_title("Expected Rupee Loss & Recall Across Classification Thresholds")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize fraud triage thresholds against expected rupee loss.")
    parser.add_argument("--preds-path", type=str, default="data/processed/fraud_oof_predictions.parquet")
    parser.add_argument("--report-path", type=str, default="reports/cost_policy.json")
    parser.add_argument("--fig-path", type=str, default="reports/figures/cost_threshold_curve.png")
    parser.add_argument("--chargeback-fee", type=float, default=250.0)
    parser.add_argument("--review-cost", type=float, default=35.0)
    parser.add_argument("--haircut", type=float, default=0.25)
    args = parser.parse_args()

    root = _resolve_repo_root()
    preds_df = pd.read_parquet(root / args.preds_path)

    curve_df = compute_expected_loss_curve(
        df=preds_df,
        chargeback_fee_inr=args.chargeback_fee,
        manual_review_cost_inr=args.review_cost,
        false_block_margin_haircut=args.haircut,
    )

    best_idx = int(curve_df["total_loss_inr"].idxmin())
    opt_row = curve_df.loc[best_idx]
    def_row = curve_df.iloc[(curve_df["threshold"] - 0.50).abs().argsort().iloc[0]]

    opt_t = float(opt_row["threshold"])
    block_t = float(min(0.90, max(opt_t + 0.35, 0.72)))
    three_tier = build_three_tier_policy_summary(preds_df, review_threshold=opt_t, block_threshold=block_t)

    summary = {
        "assumptions": {
            "chargeback_fee_inr": args.chargeback_fee,
            "manual_review_cost_inr": args.review_cost,
            "false_block_margin_haircut": args.haircut,
        },
        "optimal_threshold_summary": opt_row.to_dict(),
        "default_050_summary": def_row.to_dict(),
        "net_savings_optimal_vs_050_inr": float(def_row["total_loss_inr"] - opt_row["total_loss_inr"]),
        "three_tier_policy": three_tier,
    }

    out_path = root / args.report_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_cost_curve_plot(curve_df, optimal_t=opt_t, default_t=0.50, out_path=root / args.fig_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()