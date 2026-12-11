"""XGBoost & LightGBM Volatility Ensemble, SMOTENC Balancing, Calibration & SHAP Attribution."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTENC
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sqlalchemy import text
from xgboost import XGBClassifier

from src.config import (
    DATA_PROCESSED_DIR,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_PATH,
    LGB_MODEL_PATH,
    LSTM_SIGNALS_PATH,
    METRICS_PATH,
    RANDOM_STATE,
    XGB_MODEL_PATH,
    classify_risk_tier,
    get_engine,
    get_logger,
)

logger = get_logger(__name__)
XGB_BASE_MODEL_PATH = DATA_PROCESSED_DIR / "xgb_base_model.pkl"


def _normalize_shap_array(shap_values: Any) -> np.ndarray:
    """Normalize SHAP TreeExplainer outputs across SHAP versions into 2D (N, F)."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def extract_top_shap_drivers(
    shap_row: np.ndarray,
    feature_row: np.ndarray,
    feature_names: List[str],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Extract top-k feature contributions sorted by absolute SHAP magnitude."""
    abs_order = np.argsort(np.abs(shap_row))[::-1][:top_k]
    drivers: List[Dict[str, Any]] = []
    for idx in abs_order:
        s_val = float(shap_row[idx])
        f_val = float(feature_row[idx])
        drivers.append(
            {
                "feature": feature_names[idx],
                "value": round(f_val, 4),
                "shap_value": round(s_val, 4),
                "impact": "increases_risk" if s_val >= 0 else "decreases_risk",
            }
        )
    return drivers


def _evaluate_classifier(
    name: str, model: Any, X_test: pd.DataFrame, y_test: np.ndarray, threshold: float = 0.50
) -> Dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, F1, Precision, Recall, Accuracy, Brier Score & Confusion Matrix."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "confusion_matrix": cm.tolist(),
    }


def _find_optimal_f1_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Tune binary alert threshold on calibration split without touching held-out test set."""
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.linspace(0.25, 0.65, 41):
        preds = (probs >= thresh).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def run_ml_pipeline() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Merge SQL features + NLP + LSTM, run SMOTENC + calibration + SHAP attribution."""
    if not LSTM_SIGNALS_PATH.exists():
        raise FileNotFoundError(
            f"LSTM signals missing at {LSTM_SIGNALS_PATH}. Run lstm_volatility.py first."
        )

    engine = get_engine(include_db=True)
    try:
        mart_df = pd.read_sql(
            text(
                """
                SELECT
                    ticker, trade_date,
                    daily_return_pct, intraday_spread_pct, body_return_pct,
                    close_position_in_range, rolling_vol_7d, rolling_vol_21d,
                    rolling_return_7d, vol_regime_ratio, volume_ratio, volume_ratio_21d,
                    is_volatility_spike, headline_id, headline, lda_topic,
                    lda_topic_label, finbert_neg_prob, finbert_pos_prob, net_sentiment
                FROM vw_market_feature_mart
                WHERE headline_id IS NOT NULL
                  AND is_volatility_spike IS NOT NULL
                ORDER BY trade_date, ticker
                """
            ),
            engine,
        )
    finally:
        engine.dispose()

    if mart_df.empty:
        raise ValueError("No headline-aligned training rows returned from vw_market_feature_mart.")

    mart_df["trade_date"] = pd.to_datetime(mart_df["trade_date"]).dt.strftime("%Y-%m-%d")
    lstm_df = pd.read_csv(LSTM_SIGNALS_PATH)
    lstm_df["trade_date"] = pd.to_datetime(lstm_df["trade_date"]).dt.strftime("%Y-%m-%d")

    merged = mart_df.merge(lstm_df, on=["ticker", "trade_date"], how="left")
    merged["lstm_volatility_signal"] = merged["lstm_volatility_signal"].fillna(0.5)
    for col in FEATURE_COLUMNS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
    merged["is_volatility_spike"] = merged["is_volatility_spike"].astype(int)
    merged = merged.sort_values(["trade_date", "ticker"]).reset_index(drop=True)

    # Chronological 65% train / 15% calibration / 20% out-of-sample test split
    unique_dates = sorted(merged["trade_date"].unique())
    train_end_idx = max(1, int(len(unique_dates) * 0.65))
    cal_end_idx = max(train_end_idx + 1, int(len(unique_dates) * 0.80))
    train_cutoff = unique_dates[train_end_idx - 1]
    cal_cutoff = unique_dates[cal_end_idx - 1]

    train_mask = merged["trade_date"] <= train_cutoff
    cal_mask = (merged["trade_date"] > train_cutoff) & (merged["trade_date"] <= cal_cutoff)
    test_mask = merged["trade_date"] > cal_cutoff

    X_all = merged[FEATURE_COLUMNS].astype(float)
    y_all = merged["is_volatility_spike"].to_numpy()

    X_train, y_train = X_all.loc[train_mask], y_all[train_mask]
    X_cal, y_cal = X_all.loc[cal_mask], y_all[cal_mask]
    X_test, y_test = X_all.loc[test_mask], y_all[test_mask]

    # Balance ONLY training set using SMOTENC so categorical lda_topic stays discrete
    pre_pos = int((y_train == 1).sum())
    pre_neg = int((y_train == 0).sum())
    if pre_pos >= 6 and pre_neg >= 6:
        lda_col_idx = [FEATURE_COLUMNS.index("lda_topic")]
        smote = SMOTENC(categorical_features=lda_col_idx, random_state=RANDOM_STATE)
        X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
        X_train_bal = pd.DataFrame(X_train_bal, columns=FEATURE_COLUMNS)
        X_train_bal["lda_topic"] = X_train_bal["lda_topic"].round().astype(int)
    else:
        X_train_bal, y_train_bal = X_train, y_train

    logger.info(
        "Training set before SMOTENC: %d rows (%d pos / %d neg); after SMOTENC: %d rows (%d pos / %d neg).",
        len(y_train),
        pre_pos,
        pre_neg,
        len(y_train_bal),
        int((y_train_bal == 1).sum()),
        int((y_train_bal == 0).sum()),
    )

    xgb_base = XGBClassifier(
        n_estimators=260,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_base.fit(X_train_bal, y_train_bal)

    # Calibrate probabilities on unbalanced chronological validation slice (Platt scaling)
    xgb_calibrated = CalibratedClassifierCV(FrozenEstimator(xgb_base), method="sigmoid")
    xgb_calibrated.fit(X_cal, y_cal)

    # Comparator 1: Native scale_pos_weight XGBoost (no oversampling)
    spw = max(1.0, pre_neg / max(1, pre_pos))
    xgb_spw = XGBClassifier(
        n_estimators=260,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_spw.fit(X_train, y_train)

    # Comparator 2: LightGBM + SMOTENC + Calibration
    lgb_base = LGBMClassifier(
        n_estimators=260,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_base.fit(X_train_bal, y_train_bal)
    lgb_calibrated = CalibratedClassifierCV(FrozenEstimator(lgb_base), method="sigmoid")
    lgb_calibrated.fit(X_cal, y_cal)

    cal_probs = xgb_calibrated.predict_proba(X_cal)[:, 1]
    optimal_thresh = _find_optimal_f1_threshold(cal_probs, y_cal)

    xgb_metrics = _evaluate_classifier(
        "XGBoost (SMOTENC + Calibrated)", xgb_calibrated, X_test, y_test, threshold=optimal_thresh
    )
    xgb_spw_metrics = _evaluate_classifier(
        "XGBoost (scale_pos_weight)", xgb_spw, X_test, y_test, threshold=0.50
    )
    lgb_metrics = _evaluate_classifier(
        "LightGBM (SMOTENC + Calibrated)", lgb_calibrated, X_test, y_test, threshold=optimal_thresh
    )

    logger.info("Optimal validation F1 threshold: %.3f", optimal_thresh)
    logger.info("XGBoost (SMOTENC + Calibrated): %s", xgb_metrics)
    logger.info("XGBoost (scale_pos_weight): %s", xgb_spw_metrics)
    logger.info("LightGBM (SMOTENC + Calibrated): %s", lgb_metrics)

    # Persist calibrated primary model, base TreeExplainer model, LightGBM comparator & schema
    joblib.dump(xgb_calibrated, XGB_MODEL_PATH)
    joblib.dump(xgb_base, XGB_BASE_MODEL_PATH)
    joblib.dump(lgb_calibrated, LGB_MODEL_PATH)
    FEATURE_COLUMNS_PATH.write_text(json.dumps(FEATURE_COLUMNS, indent=2), encoding="utf-8")

    # SHAP TreeExplainer runs on underlying tree ensemble for exact feature attribution
    logger.info("Computing SHAP TreeExplainer attributions for %d records...", len(X_all))
    explainer = shap.TreeExplainer(xgb_base)
    raw_shap = explainer.shap_values(X_all)
    shap_matrix = _normalize_shap_array(raw_shap)

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    global_importance = sorted(
        [
            {"feature": feat, "mean_abs_shap": round(float(val), 6)}
            for feat, val in zip(FEATURE_COLUMNS, mean_abs_shap)
        ],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )

    spike_probs = xgb_calibrated.predict_proba(X_all)[:, 1]
    X_np = X_all.to_numpy(dtype=float)

    top_drivers_json: List[str] = []
    for row_idx in range(len(merged)):
        drivers = extract_top_shap_drivers(
            shap_row=shap_matrix[row_idx],
            feature_row=X_np[row_idx],
            feature_names=FEATURE_COLUMNS,
            top_k=3,
        )
        top_drivers_json.append(json.dumps(drivers))

    scored_df = merged.copy()
    scored_df["spike_probability"] = np.round(spike_probs, 6)
    scored_df["predicted_spike"] = (spike_probs >= optimal_thresh).astype(int)
    scored_df["actual_spike"] = scored_df["is_volatility_spike"].astype(int)
    scored_df["risk_tier"] = [classify_risk_tier(p) for p in spike_probs]
    scored_df["top_shap_drivers"] = top_drivers_json
    scored_df["model_name"] = "XGBoost (Calibrated)"

    metrics_payload: Dict[str, Any] = {
        "primary_model": "XGBoost",
        "decision_threshold": optimal_thresh,
        "models": {
            "XGBoost": xgb_metrics,
            "XGBoost_SPW": xgb_spw_metrics,
            "LightGBM": lgb_metrics,
        },
        "global_shap_importance": global_importance,
        "dataset_summary": {
            "total_scored_rows": int(len(scored_df)),
            "train_rows_pre_smote": int(len(y_train)),
            "train_rows_post_smote": int(len(y_train_bal)),
            "calibration_rows": int(len(y_cal)),
            "test_rows": int(len(y_test)),
            "test_positive_rate": round(float(y_test.mean()), 4),
            "cutoff_date": cal_cutoff,
            "date_min": str(scored_df["trade_date"].min()),
            "date_max": str(scored_df["trade_date"].max()),
            "n_tickers": int(scored_df["ticker"].nunique()),
            "risk_tier_counts": scored_df["risk_tier"].value_counts().to_dict(),
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Saved model artifacts and metrics to %s", METRICS_PATH)
    return scored_df, metrics_payload


if __name__ == "__main__":
    preds_df, metrics = run_ml_pipeline()
    logger.info("ML pipeline complete. Tier counts: %s", metrics["dataset_summary"]["risk_tier_counts"])
