"""Master Batch Orchestrator for NewsPulse AI End-to-End Pipeline."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import (
    GEMINI_API_KEY,
    MAX_BATCH_GENAI_ALERTS,
    PREDICTIONS_PATH,
    get_engine,
    get_logger,
)
from src.genai_analyst import _deterministic_fallback_briefing, generate_risk_briefing
from src.ingest_data import run_ingestion
from src.lstm_volatility import run_lstm_pipeline
from src.ml_volatility_model import run_ml_pipeline
from src.nlp_finbert import run_nlp_pipeline

logger = get_logger(__name__)


def upsert_volatility_forecasts(
    engine: Engine, df: pd.DataFrame, batch_size: int = 1000
) -> int:
    """Parameterized MySQL UPSERT into volatility_forecasts table."""
    sql = text(
        """
        INSERT INTO volatility_forecasts (
            ticker, trade_date, headline_id, headline, spike_probability,
            predicted_spike, actual_spike, risk_tier, finbert_neg_prob,
            finbert_pos_prob, net_sentiment, lda_topic, lstm_volatility_signal,
            intraday_spread_pct, rolling_vol_7d, top_shap_drivers,
            genai_risk_briefing, model_name, prediction_source
        ) VALUES (
            :ticker, :trade_date, :headline_id, :headline, :spike_probability,
            :predicted_spike, :actual_spike, :risk_tier, :finbert_neg_prob,
            :finbert_pos_prob, :net_sentiment, :lda_topic, :lstm_volatility_signal,
            :intraday_spread_pct, :rolling_vol_7d, :top_shap_drivers,
            :genai_risk_briefing, :model_name, :prediction_source
        )
        ON DUPLICATE KEY UPDATE
            headline_id = VALUES(headline_id),
            headline = VALUES(headline),
            spike_probability = VALUES(spike_probability),
            predicted_spike = VALUES(predicted_spike),
            actual_spike = VALUES(actual_spike),
            risk_tier = VALUES(risk_tier),
            finbert_neg_prob = VALUES(finbert_neg_prob),
            finbert_pos_prob = VALUES(finbert_pos_prob),
            net_sentiment = VALUES(net_sentiment),
            lda_topic = VALUES(lda_topic),
            lstm_volatility_signal = VALUES(lstm_volatility_signal),
            intraday_spread_pct = VALUES(intraday_spread_pct),
            rolling_vol_7d = VALUES(rolling_vol_7d),
            top_shap_drivers = VALUES(top_shap_drivers),
            genai_risk_briefing = VALUES(genai_risk_briefing),
            model_name = VALUES(model_name),
            prediction_source = VALUES(prediction_source)
        """
    )

    records: List[dict] = []
    for _, row in df.iterrows():
        records.append(
            {
                "ticker": str(row["ticker"]),
                "trade_date": str(row["trade_date"]),
                "headline_id": int(row["headline_id"]) if pd.notna(row.get("headline_id")) else None,
                "headline": str(row["headline"]) if pd.notna(row.get("headline")) else None,
                "spike_probability": float(row["spike_probability"]),
                "predicted_spike": int(row["predicted_spike"]),
                "actual_spike": int(row["actual_spike"]) if pd.notna(row.get("actual_spike")) else None,
                "risk_tier": str(row["risk_tier"]),
                "finbert_neg_prob": float(row["finbert_neg_prob"]),
                "finbert_pos_prob": float(row["finbert_pos_prob"]),
                "net_sentiment": float(row["net_sentiment"]),
                "lda_topic": int(row["lda_topic"]),
                "lstm_volatility_signal": float(row["lstm_volatility_signal"]),
                "intraday_spread_pct": float(row["intraday_spread_pct"])
                if pd.notna(row.get("intraday_spread_pct"))
                else None,
                "rolling_vol_7d": float(row["rolling_vol_7d"])
                if pd.notna(row.get("rolling_vol_7d"))
                else None,
                "top_shap_drivers": str(row["top_shap_drivers"]),
                "genai_risk_briefing": row.get("genai_risk_briefing")
                if pd.notna(row.get("genai_risk_briefing"))
                else None,
                "model_name": str(row.get("model_name", "XGBoost")),
                "prediction_source": str(row.get("prediction_source", "batch_pipeline")),
            }
        )

    with engine.begin() as conn:
        for start in range(0, len(records), batch_size):
            conn.execute(sql, records[start : start + batch_size])
    logger.info("Upserted %d rows into MySQL volatility_forecasts.", len(records))
    return len(records)


def _attach_genai_briefings(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Attach 4-bullet GenAI briefings ONLY to HIGH and EXTREME risk rows."""
    df = scored_df.copy()
    df["genai_risk_briefing"] = None

    alert_indices = (
        df[df["risk_tier"].isin(["HIGH", "EXTREME"])]
        .sort_values(["trade_date", "spike_probability"], ascending=[False, False])
        .index.tolist()
    )
    logger.info(
        "Generating risk briefings for %d HIGH/EXTREME alerts (live Gemini cap=%d).",
        len(alert_indices),
        MAX_BATCH_GENAI_ALERTS,
    )

    live_calls_used = 0
    for idx in alert_indices:
        row = df.loc[idx]
        drivers = json.loads(row["top_shap_drivers"])
        if GEMINI_API_KEY and live_calls_used < MAX_BATCH_GENAI_ALERTS:
            briefing = generate_risk_briefing(
                ticker=str(row["ticker"]),
                trade_date=str(row["trade_date"]),
                risk_tier=str(row["risk_tier"]),
                spike_probability=float(row["spike_probability"]),
                headline=str(row["headline"]),
                finbert_neg_prob=float(row["finbert_neg_prob"]),
                finbert_pos_prob=float(row["finbert_pos_prob"]),
                net_sentiment=float(row["net_sentiment"]),
                lstm_volatility_signal=float(row["lstm_volatility_signal"]),
                top_shap_drivers=drivers,
            )
            live_calls_used += 1
        else:
            briefing = _deterministic_fallback_briefing(
                ticker=str(row["ticker"]),
                trade_date=str(row["trade_date"]),
                risk_tier=str(row["risk_tier"]),
                spike_probability=float(row["spike_probability"]),
                headline=str(row["headline"]),
                finbert_neg_prob=float(row["finbert_neg_prob"]),
                finbert_pos_prob=float(row["finbert_pos_prob"]),
                net_sentiment=float(row["net_sentiment"]),
                lstm_volatility_signal=float(row["lstm_volatility_signal"]),
                top_shap_drivers=drivers,
                reason="Batch alert synthesis"
                if GEMINI_API_KEY
                else "Quantitative fallback — set GEMINI_API_KEY for live Gemini synthesis",
            )
        df.at[idx, "genai_risk_briefing"] = briefing

    return df


def run_full_pipeline() -> Dict[str, object]:
    """Execute full NewsPulse AI batch pipeline end-to-end."""
    logger.info("=== [1/5] Data Ingestion & MySQL Schema Initialization ===")
    ingest_summary = run_ingestion()

    logger.info("=== [2/5] NLP Topic Modeling (TF-IDF + LDA) & FinBERT Sentiment ===")
    nlp_df = run_nlp_pipeline()

    logger.info("=== [3/5] PyTorch 10-Day LSTM Volatility Sequence Modeling ===")
    lstm_df = run_lstm_pipeline()

    logger.info("=== [4/5] XGBoost + LightGBM + SMOTE + SHAP Attribution ===")
    scored_df, metrics_payload = run_ml_pipeline()

    logger.info("=== [5/5] GenAI Risk Analyst & MySQL Forecast Persistence ===")
    final_df = _attach_genai_briefings(scored_df)
    final_df["prediction_source"] = "batch_pipeline"
    final_df.to_csv(PREDICTIONS_PATH, index=False)

    engine = get_engine(include_db=True)
    try:
        upserted_count = upsert_volatility_forecasts(engine, final_df)
    finally:
        engine.dispose()

    summary = {
        "ingestion": ingest_summary,
        "nlp_rows": len(nlp_df),
        "lstm_signals": len(lstm_df),
        "forecasts_upserted": upserted_count,
        "xgb_metrics": metrics_payload["models"]["XGBoost"],
        "lgb_metrics": metrics_payload["models"]["LightGBM"],
        "risk_tier_counts": metrics_payload["dataset_summary"]["risk_tier_counts"],
    }
    logger.info("Full NewsPulse AI pipeline completed successfully.")
    return summary


if __name__ == "__main__":
    result = run_full_pipeline()
    print(json.dumps(result, indent=2))
