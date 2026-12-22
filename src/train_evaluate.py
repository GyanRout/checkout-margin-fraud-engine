from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "gross_amount",
    "discount_amount",
    "cogs",
    "shipping_cost",
    "days_since_signup",
    "latency_ms",
    "user_prior_orders_15m",
    "user_prior_orders_24h",
    "user_prior_spend_7d",
    "user_prior_order_count",
    "order_hour",
    "order_dayofweek",
    "is_odd_hour",
    "net_revenue",
    "contribution_margin_inr",
    "discount_rate",
    "amount_to_prior_7d_ratio",
    "is_high_value_first_order",
    "is_repeat_buyer",
]

CATEGORICAL_FEATURES = [
    "city_tier",
    "device_os",
    "acquisition_channel",
    "gateway",
    "app_version",
]

TARGET_COL = "is_chargeback"


class _LogitPlattCalibrator:
    """Version-safe Platt (sigmoid) calibrator over a pre-fitted binary estimator."""

    def __init__(self, estimator: Pipeline) -> None:
        self.estimator = estimator
        self.lr = LogisticRegression(C=1.0, solver="lbfgs")

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def fit(self, X_cal: pd.DataFrame, y_cal: np.ndarray) -> "_LogitPlattCalibrator":
        raw_probs = self.estimator.predict_proba(X_cal)[:, 1]
        self.lr.fit(self._to_logits(raw_probs), y_cal.astype(np.int64))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw_probs = self.estimator.predict_proba(X)[:, 1]
        return self.lr.predict_proba(self._to_logits(raw_probs))


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_preprocessor() -> ColumnTransformer:
    # Fit imputers and scalers strictly inside each CV training fold.
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _build_lgbm_pipeline(scale_pos_weight: float, seed: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            (
                "model",
                LGBMClassifier(
                    n_estimators=350,
                    learning_rate=0.04,
                    num_leaves=31,
                    subsample_for_bin=50000,
                    colsample_bytree=0.8,
                    subsample=0.8,
                    subsample_freq=1,
                    min_child_samples=40,
                    scale_pos_weight=scale_pos_weight,
                    random_state=seed,
                    n_jobs=1,
                    verbose=-1,
                ),
            ),
        ]
    )


def _build_hgb_fallback_pipeline(seed: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=40,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, clipped)),
    }


def run_training_and_evaluation(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> tuple[dict, pd.DataFrame]:
    data = df.sort_values(["order_ts", "order_id"], kind="mergesort").reset_index(drop=True).copy()
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET_COL].to_numpy(dtype=np.int64)

    tscv = TimeSeriesSplit(n_splits=n_splits)

    oof_logreg = np.full(len(data), np.nan, dtype=np.float64)
    oof_lgbm = np.full(len(data), np.nan, dtype=np.float64)
    oof_lgbm_cal = np.full(len(data), np.nan, dtype=np.float64)

    fold_records: list[dict] = []
    backends_used: set[str] = {"LogisticRegression"}

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]
        y_train_f = np.ascontiguousarray(y_train, dtype=np.float32)

        # 1. Interpretable scaled Logistic Regression baseline.
        logreg_clf = Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        C=0.5,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        logreg_clf.fit(X_train, y_train_f)
        val_prob_lr = logreg_clf.predict_proba(X_val)[:, 1]
        oof_logreg[val_idx] = val_prob_lr

        # 2. Non-linear LightGBM candidate (with HistGradientBoosting fallback on DLL OSError).
        pos_count = max(int(y_train.sum()), 1)
        neg_count = max(int((y_train == 0).sum()), 1)
        scale_pos_weight = neg_count / pos_count

        lgbm_base = _build_lgbm_pipeline(scale_pos_weight=scale_pos_weight, seed=seed + fold)
        raw_backend = "LightGBM"
        try:
            lgbm_base.fit(X_train, y_train_f)
            val_prob_lgb = lgbm_base.predict_proba(X_val)[:, 1]
        except OSError:
            raw_backend = "HistGradientBoostingClassifier_fallback"
            hgb_base = _build_hgb_fallback_pipeline(seed=seed + fold)
            hgb_base.fit(X_train, y_train_f)
            val_prob_lgb = hgb_base.predict_proba(X_val)[:, 1]
        backends_used.add(raw_backend)
        oof_lgbm[val_idx] = val_prob_lgb

        # 3. Calibrate on a chronological inner split (no future leakage into val).
        split_inner = int(len(train_idx) * 0.85)
        X_cal_train, y_cal_train = X_train.iloc[:split_inner], y_train_f[:split_inner]
        X_cal_hold, y_cal_hold = X_train.iloc[split_inner:], y_train_f[split_inner:]

        cal_backend = "LightGBM_calibrated"
        try:
            cal_estimator = _build_lgbm_pipeline(scale_pos_weight=scale_pos_weight, seed=seed + fold)
            cal_estimator.fit(X_cal_train, y_cal_train)
            calibrator = _LogitPlattCalibrator(cal_estimator).fit(X_cal_hold, y_cal_hold)
            val_prob_cal = calibrator.predict_proba(X_val)[:, 1]
        except OSError:
            cal_backend = "HistGradientBoostingClassifier_fallback_calibrated"
            cal_estimator = _build_hgb_fallback_pipeline(seed=seed + fold)
            cal_estimator.fit(X_cal_train, y_cal_train)
            calibrator = _LogitPlattCalibrator(cal_estimator).fit(X_cal_hold, y_cal_hold)
            val_prob_cal = calibrator.predict_proba(X_val)[:, 1]
        backends_used.add(cal_backend)
        oof_lgbm_cal[val_idx] = val_prob_cal

        fold_records.append(
            {
                "fold": fold,
                "val_start": str(data.loc[val_idx[0], "order_ts"]),
                "val_end": str(data.loc[val_idx[-1], "order_ts"]),
                "val_n": int(len(val_idx)),
                "val_pos_rate": float(y_val.mean()),
                "raw_backend": raw_backend,
                "cal_backend": cal_backend,
                "logreg": _compute_metrics(y_val, val_prob_lr),
                "lgbm_raw": _compute_metrics(y_val, val_prob_lgb),
                "lgbm_calibrated": _compute_metrics(y_val, val_prob_cal),
            }
        )

    valid_mask = ~np.isnan(oof_lgbm_cal)
    y_eval = y[valid_mask]
    summary = {
        "n_splits": n_splits,
        "oof_rows_evaluated": int(valid_mask.sum()),
        "model_backends_used": sorted(backends_used),
        "oof_logreg": _compute_metrics(y_eval, oof_logreg[valid_mask]),
        "oof_lgbm_raw": _compute_metrics(y_eval, oof_lgbm[valid_mask]),
        "oof_lgbm_calibrated": _compute_metrics(y_eval, oof_lgbm_cal[valid_mask]),
        "folds": fold_records,
    }

    preds_df = data.loc[
        valid_mask,
        [
            "order_id",
            "user_id",
            "order_ts",
            "gross_amount",
            "discount_amount",
            "cogs",
            "shipping_cost",
            "contribution_margin_inr",
            "gateway",
            "device_os",
            "is_chargeback",
        ],
    ].copy()
    preds_df["prob_logreg"] = oof_logreg[valid_mask]
    preds_df["prob_lgbm_raw"] = oof_lgbm[valid_mask]
    preds_df["prob_lgbm_calibrated"] = oof_lgbm_cal[valid_mask]

    return summary, preds_df


def save_diagnostic_plots(y_true: np.ndarray, probs: dict[str, np.ndarray], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Panel 1: Precision-Recall curves.
    for label, p in probs.items():
        prec, rec, _ = precision_recall_curve(y_true, p)
        ap = average_precision_score(y_true, p)
        axes[0].plot(rec, prec, linewidth=2, label=f"{label} (AP={ap:.3f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curves (Out-of-Fold)")
    axes[0].legend(loc="upper right")

    # Panel 2: Calibration reliability curves.
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#6B7280", label="Perfect Calibration")
    for label, p in probs.items():
        prob_true, prob_pred = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        axes[1].plot(prob_pred, prob_true, marker="o", linewidth=2, label=label)
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Chargeback Fraction")
    axes[1].set_title("Reliability Diagram (Quantile Bins)")
    axes[1].legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate fraud triage models with TimeSeriesSplit.")
    parser.add_argument("--features-path", type=str, default="data/processed/fraud_features.parquet")
    parser.add_argument("--preds-path", type=str, default="data/processed/fraud_oof_predictions.parquet")
    parser.add_argument("--metrics-path", type=str, default="reports/model_metrics.json")
    parser.add_argument("--fig-path", type=str, default="reports/figures/pr_calibration_curves.png")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = _resolve_repo_root()
    features_df = pd.read_parquet(root / args.features_path)

    summary, preds_df = run_training_and_evaluation(features_df, n_splits=args.splits, seed=args.seed)

    preds_out = root / args.preds_path
    preds_out.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_parquet(preds_out, index=False)

    metrics_out = root / args.metrics_path
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_diagnostic_plots(
        y_true=preds_df[TARGET_COL].to_numpy(dtype=np.int64),
        probs={
            "LogisticRegression": preds_df["prob_logreg"].to_numpy(),
            "LightGBM (Raw)": preds_df["prob_lgbm_raw"].to_numpy(),
            "LightGBM (Calibrated)": preds_df["prob_lgbm_calibrated"].to_numpy(),
        },
        out_path=root / args.fig_path,
    )

    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=2))


if __name__ == "__main__":
    main()