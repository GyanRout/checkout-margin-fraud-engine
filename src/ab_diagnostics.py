from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chisquare, norm


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def srm_chi_square(counts: np.ndarray, expected_ratios: np.ndarray) -> dict[str, float | bool]:
    total = float(counts.sum())
    expected = total * (expected_ratios / expected_ratios.sum())
    stat, p_value = chisquare(f_obs=counts, f_exp=expected)
    observed_ratio = float(counts[1] / total) if len(counts) >= 2 and total > 0 else np.nan
    target_ratio = float(expected_ratios[1] / expected_ratios.sum()) if len(expected_ratios) >= 2 else np.nan
    return {
        "total": total,
        "chi2_stat": float(stat),
        "p_value": float(p_value),
        "srm_flag": bool(p_value < 0.001),
        "observed_treatment_share": observed_ratio,
        "expected_treatment_share": target_ratio,
    }


def compute_mde_two_proportions(
    baseline_rate: float,
    n_per_arm: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, float]:
    z_alpha = norm.ppf(1.0 - alpha / 2.0)
    z_beta = norm.ppf(power)
    # Conservative variance bound using baseline proportion across two equal arms.
    se_factor = np.sqrt(2.0 * baseline_rate * (1.0 - baseline_rate) / n_per_arm)
    abs_mde = (z_alpha + z_beta) * se_factor
    rel_mde = abs_mde / baseline_rate if baseline_rate > 0 else np.nan
    return {
        "baseline_rate": float(baseline_rate),
        "n_per_arm": float(n_per_arm),
        "abs_mde": float(abs_mde),
        "rel_mde": float(rel_mde),
    }


def two_prop_diff_ci(
    conv_t: int,
    n_t: int,
    conv_c: int,
    n_c: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    p_t = conv_t / n_t
    p_c = conv_c / n_c
    diff = p_t - p_c
    se = np.sqrt(p_t * (1.0 - p_t) / n_t + p_c * (1.0 - p_c) / n_c)
    z = norm.ppf(1.0 - alpha / 2.0)
    return {
        "p_treatment": float(p_t),
        "p_control": float(p_c),
        "diff": float(diff),
        "ci_low": float(diff - z * se),
        "ci_high": float(diff + z * se),
    }


def simulate_peeking_false_positive_rate(
    n_per_arm: int = 40000,
    baseline_rate: float = 0.44,
    n_looks: int = 20,
    n_sims: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    z_crit = norm.ppf(1.0 - alpha / 2.0)
    chunk = max(1, n_per_arm // n_looks)

    # Simulate A/A runs (true effect = 0) so any rejection is a false positive.
    c_stream = rng.binomial(1, baseline_rate, size=(n_sims, chunk * n_looks))
    t_stream = rng.binomial(1, baseline_rate, size=(n_sims, chunk * n_looks))

    c_cum = np.cumsum(c_stream, axis=1)[:, chunk - 1 :: chunk]
    t_cum = np.cumsum(t_stream, axis=1)[:, chunk - 1 :: chunk]
    n_cum = np.arange(1, n_looks + 1) * chunk

    p_c = c_cum / n_cum
    p_t = t_cum / n_cum
    p_pool = (c_cum + t_cum) / (2.0 * n_cum)
    se = np.sqrt(np.maximum(2.0 * p_pool * (1.0 - p_pool) / n_cum, 1e-12))
    z_stats = np.abs(p_t - p_c) / se

    final_reject = z_stats[:, -1] > z_crit
    peek_reject = (z_stats > z_crit).any(axis=1)

    return {
        "n_looks": float(n_looks),
        "nominal_alpha": float(alpha),
        "fixed_horizon_fpr": float(final_reject.mean()),
        "uncorrected_peeking_fpr": float(peek_reject.mean()),
    }


def run_ab_diagnostics(events_df: pd.DataFrame, users_df: pd.DataFrame, fig_out: Path) -> dict:
    df = events_df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.merge(users_df[["user_id", "device_os"]], on="user_id", how="left")

    # Deduplicate to checkout-level exposure per session (prevents multi-step inflation).
    exposure = (
        df[df["step"] == "checkout"]
        .sort_values("ts")
        .drop_duplicates(subset=["session_id"], keep="first")
        .copy()
    )
    paid_sessions = set(df.loc[df["step"] == "paid", "session_id"].unique())
    exposure["converted"] = exposure["session_id"].isin(paid_sessions).astype(int)

    expected_ratios = np.array([0.5, 0.5])
    arm_counts = exposure["ab_variant"].value_counts().reindex(["control", "treatment"]).fillna(0).to_numpy()
    overall_srm = srm_chi_square(arm_counts, expected_ratios)

    srm_by_os: dict[str, dict] = {}
    for os_name, grp in exposure.groupby("device_os"):
        counts = grp["ab_variant"].value_counts().reindex(["control", "treatment"]).fillna(0).to_numpy()
        srm_by_os[str(os_name)] = srm_chi_square(counts, expected_ratios)

    ctrl = exposure[exposure["ab_variant"] == "control"]
    trt = exposure[exposure["ab_variant"] == "treatment"]
    effect_ci = two_prop_diff_ci(
        conv_t=int(trt["converted"].sum()),
        n_t=int(len(trt)),
        conv_c=int(ctrl["converted"].sum()),
        n_c=int(len(ctrl)),
    )

    mde_info = compute_mde_two_proportions(
        baseline_rate=float(ctrl["converted"].mean()),
        n_per_arm=float(min(len(ctrl), len(trt))),
    )
    peeking_sim = simulate_peeking_false_positive_rate()

    # Daily cumulative conversion trajectory (guards against Week 1 novelty illusions).
    exposure["date"] = exposure["ts"].dt.floor("D")
    daily = (
        exposure.groupby(["date", "ab_variant"])["converted"]
        .agg(["count", "sum"])
        .unstack(fill_value=0)
        .sort_index()
    )
    cum_rate_c = daily["sum"]["control"].cumsum() / daily["count"]["control"].cumsum().replace(0, np.nan)
    cum_rate_t = daily["sum"]["treatment"].cumsum() / daily["count"]["treatment"].cumsum().replace(0, np.nan)

    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: SRM share by OS vs 50% target.
    os_names = list(srm_by_os.keys())
    trt_shares = [srm_by_os[k]["observed_treatment_share"] * 100.0 for k in os_names]
    axes[0].bar(os_names, trt_shares, color="#2563EB")
    axes[0].axhline(50.0, color="#DC2626", linestyle="--", linewidth=1.5, label="Expected 50%")
    axes[0].set_ylim(44, 52)
    axes[0].set_ylabel("Treatment Share (%)")
    axes[0].set_title("SRM Check: Treatment Allocation by OS")
    axes[0].legend()

    # Panel 2: Cumulative conversion rate over time.
    axes[1].plot(cum_rate_c.index, cum_rate_c.values * 100.0, label="Control", linewidth=2)
    axes[1].plot(cum_rate_t.index, cum_rate_t.values * 100.0, label="Treatment", linewidth=2)
    axes[1].set_ylabel("Cumulative Paid Rate (%)")
    axes[1].set_title("Cumulative Conversion Trajectory")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(fig_out, dpi=150)
    plt.close(fig)

    return {
        "overall_srm": overall_srm,
        "srm_by_os": srm_by_os,
        "effect_ci": effect_ci,
        "mde_info": mde_info,
        "peeking_sim": peeking_sim,
        "figure_path": str(fig_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A/B SRM, MDE, and peeking diagnostics.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--report-path", type=str, default="reports/ab_diagnostics.json")
    parser.add_argument("--fig-path", type=str, default="reports/figures/ab_diagnostics.png")
    args = parser.parse_args()

    root = _resolve_repo_root()
    raw_dir = root / args.raw_dir
    events_df = pd.read_parquet(raw_dir / "fact_checkout_events.parquet")
    users_df = pd.read_parquet(raw_dir / "dim_users.parquet")

    results = run_ab_diagnostics(events_df, users_df, root / args.fig_path)
    out_path = root / args.report_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()