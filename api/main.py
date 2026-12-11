"""FastAPI Inference Server for NewsPulse AI."""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, File, HTTPException, UploadFile
from sqlalchemy import text
from sqlalchemy.engine import Engine

from api.schemas import (
    BatchResponse,
    BatchRowPrediction,
    MarketHeadlineRequest,
    MetricsResponse,
    RecentAlertItem,
    ShapDriver,
    VolatilityPredictionResponse,
)
from src.config import (
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_PATH,
    GEMINI_API_KEY,
    LSTM_FEATURE_COLUMNS,
    LSTM_SEQ_LEN,
    MAX_BATCH_GENAI_ALERTS,
    METRICS_PATH,
    XGB_MODEL_PATH,
    classify_risk_tier,
    get_engine,
    get_logger,
)
from src.genai_analyst import _deterministic_fallback_briefing, generate_risk_briefing
from src.ingest_data import compute_headline_hash
from src.lstm_volatility import LSTMVolatilityScorer
from src.ml_volatility_model import (
    XGB_BASE_MODEL_PATH,
    _normalize_shap_array,
    extract_top_shap_drivers,
)
from src.nlp_finbert import FinBERTNLPPipeline

logger = get_logger(__name__)


class AppState:
    """In-memory model & DB registry loaded once during FastAPI lifespan."""

    nlp: Optional[FinBERTNLPPipeline] = None
    lstm: Optional[LSTMVolatilityScorer] = None
    xgb_model: Any = None
    xgb_base_model: Any = None
    shap_explainer: Any = None
    feature_columns: List[str] = FEATURE_COLUMNS
    decision_threshold: float = 0.50
    metrics_payload: Dict[str, Any] = {}
    engine: Optional[Engine] = None


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load ML, DL, NLP artifacts and MySQL connection pool on startup."""
    logger.info("Loading NewsPulse AI serving artifacts...")
    state.nlp = FinBERTNLPPipeline.load_from_artifacts()
    state.lstm = LSTMVolatilityScorer.load_from_artifacts()
    state.xgb_model = joblib.load(XGB_MODEL_PATH)
    if XGB_BASE_MODEL_PATH.exists():
        state.xgb_base_model = joblib.load(XGB_BASE_MODEL_PATH)
    elif hasattr(state.xgb_model, "calibrated_classifiers_"):
        state.xgb_base_model = state.xgb_model.calibrated_classifiers_[0].estimator.estimator
    else:
        state.xgb_base_model = state.xgb_model
    state.shap_explainer = shap.TreeExplainer(state.xgb_base_model)
    if FEATURE_COLUMNS_PATH.exists():
        state.feature_columns = json.loads(FEATURE_COLUMNS_PATH.read_text(encoding="utf-8"))
    if METRICS_PATH.exists():
        state.metrics_payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        state.decision_threshold = float(state.metrics_payload.get("decision_threshold", 0.50))
    state.engine = get_engine(include_db=True)
    logger.info("NewsPulse AI FastAPI artifacts loaded and ready.")
    try:
        yield
    finally:
        if state.engine is not None:
            state.engine.dispose()
            logger.info("Disposed MySQL engine.")


app = FastAPI(
    title="NewsPulse AI: Market Sentiment & Volatility Forecaster API",
    version="1.0.0",
    description="Real-time & batch financial sentiment + volatility forecasting with FinBERT, PyTorch LSTM, XGBoost, SHAP, and Gemini 2.5 Flash.",
    lifespan=lifespan,
)


def _require_ready() -> None:
    if state.nlp is None or state.lstm is None or state.xgb_model is None or state.shap_explainer is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded. Run `python -m src.run_pipeline` first.",
        )


def _fetch_prior_ticker_history(
    engine: Engine, ticker: str, ref_date: str, limit: int = LSTM_SEQ_LEN - 1
) -> pd.DataFrame:
    """Retrieve preceding trading days for a ticker using indexed table lookups."""
    fetch_limit = max(limit + 22, 32)
    query = text(
        """
        SELECT
            sp.ticker,
            sp.trade_date,
            CAST(sp.open_price AS DOUBLE) AS open_price,
            CAST(sp.high_price AS DOUBLE) AS high_price,
            CAST(sp.low_price AS DOUBLE) AS low_price,
            CAST(sp.close_price AS DOUBLE) AS close_price,
            CAST(sp.volume AS DOUBLE) AS volume,
            COALESCE(nh.finbert_neg_prob, 0.0) AS finbert_neg_prob,
            COALESCE(nh.finbert_pos_prob, 0.0) AS finbert_pos_prob,
            COALESCE(nh.net_sentiment, 0.0) AS net_sentiment
        FROM stock_prices sp
        LEFT JOIN (
            SELECT
                ticker,
                trade_date,
                AVG(finbert_neg_prob) AS finbert_neg_prob,
                AVG(finbert_pos_prob) AS finbert_pos_prob,
                AVG(net_sentiment) AS net_sentiment
            FROM news_headlines
            WHERE ticker = :ticker
              AND trade_date < :ref_date
            GROUP BY ticker, trade_date
        ) nh
            ON sp.ticker = nh.ticker
           AND sp.trade_date = nh.trade_date
        WHERE sp.ticker = :ticker
          AND sp.trade_date < :ref_date
        ORDER BY sp.trade_date DESC
        LIMIT :limit_n
        """
    )
    try:
        with engine.connect() as conn:
            df = pd.read_sql(
                query, conn, params={"ticker": ticker, "ref_date": ref_date, "limit_n": fetch_limit}
            )
        if df.empty:
            return df
        df = df.sort_values("trade_date").reset_index(drop=True)
        prev_close = df["close_price"].shift(1)
        df["daily_return_pct"] = np.where(
            prev_close.notna() & (prev_close > 0),
            ((df["close_price"] - prev_close) / prev_close) * 100.0,
            ((df["close_price"] - df["open_price"]) / np.maximum(df["open_price"], 1e-6)) * 100.0,
        )
        df["intraday_spread_pct"] = (
            (df["high_price"] - df["low_price"]) / np.maximum(df["open_price"], 1e-6)
        ) * 100.0
        df["body_return_pct"] = (
            (df["close_price"] - df["open_price"]) / np.maximum(df["open_price"], 1e-6)
        ) * 100.0
        hl_span = df["high_price"] - df["low_price"]
        df["close_position_in_range"] = np.where(
            hl_span > 0,
            (df["close_price"] - df["low_price"]) / hl_span,
            0.5,
        )
        df["rolling_vol_7d"] = df["daily_return_pct"].rolling(7, min_periods=2).std().fillna(0.0)
        df["rolling_vol_21d"] = df["daily_return_pct"].rolling(21, min_periods=2).std().fillna(0.0)
        df["vol_regime_ratio"] = np.where(
            df["rolling_vol_21d"] > 0,
            df["rolling_vol_7d"] / df["rolling_vol_21d"],
            1.0,
        )
        avg_vol_7d = df["volume"].rolling(7, min_periods=1).mean()
        avg_vol_21d = df["volume"].rolling(21, min_periods=1).mean()
        df["volume_ratio"] = df["volume"] / np.maximum(avg_vol_7d, 1.0)
        df["volume_ratio_21d"] = df["volume"] / np.maximum(avg_vol_21d, 1.0)
        return df.tail(max(limit, 20)).reset_index(drop=True)
    except Exception as exc:
        logger.warning("Could not query prior history for %s: %s", ticker, exc)
        return pd.DataFrame()


def _fetch_latest_ohlcv(engine: Engine, ticker: str) -> Dict[str, Any]:
    """Fetch latest known OHLCV snapshot for a ticker (or overall market fallback)."""
    query_ticker = text(
        """
        SELECT open_price, high_price, low_price, close_price, volume
        FROM stock_prices
        WHERE ticker = :ticker
        ORDER BY trade_date DESC
        LIMIT 1
        """
    )
    query_any = text(
        """
        SELECT open_price, high_price, low_price, close_price, volume
        FROM stock_prices
        ORDER BY trade_date DESC
        LIMIT 1
        """
    )
    try:
        with engine.connect() as conn:
            row = conn.execute(query_ticker, {"ticker": ticker}).mappings().first()
            if row is None:
                row = conn.execute(query_any).mappings().first()
        if row is not None:
            return {
                "open_price": float(row["open_price"]),
                "high_price": float(row["high_price"]),
                "low_price": float(row["low_price"]),
                "close_price": float(row["close_price"]),
                "volume": int(row["volume"]),
            }
    except Exception as exc:
        logger.warning("Fallback OHLCV lookup failed for %s: %s", ticker, exc)
    return {
        "open_price": 150.0,
        "high_price": 152.0,
        "low_price": 148.5,
        "close_price": 150.5,
        "volume": 25000000,
    }


def _compute_technical_features_and_lstm(
    ticker: str,
    trade_date_str: str,
    open_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
    volume: int,
    finbert_neg_prob: float,
    finbert_pos_prob: float,
    net_sentiment: float,
) -> Tuple[Dict[str, float], float]:
    """Compute scale-invariant microstructure features + 10-day PyTorch LSTM signal."""
    hist_df = (
        _fetch_prior_ticker_history(state.engine, ticker, trade_date_str)
        if state.engine is not None
        else pd.DataFrame()
    )

    intraday_spread_pct = ((high_price - low_price) / max(open_price, 1e-6)) * 100.0
    body_return_pct = ((close_price - open_price) / max(open_price, 1e-6)) * 100.0
    hl_span = high_price - low_price
    close_position_in_range = (close_price - low_price) / hl_span if hl_span > 0 else 0.5

    use_prior_context = False
    if not hist_df.empty:
        last_hist_dt = pd.to_datetime(hist_df["trade_date"].iloc[-1]).date()
        cur_dt = pd.to_datetime(trade_date_str).date()
        use_prior_context = abs((cur_dt - last_hist_dt).days) <= 14

    if use_prior_context:
        prev_close = float(hist_df["close_price"].iloc[-1])
        daily_return_pct = ((close_price - prev_close) / max(prev_close, 1e-6)) * 100.0
        ret_7d = pd.concat(
            [hist_df["daily_return_pct"].tail(6).astype(float), pd.Series([daily_return_pct])],
            ignore_index=True,
        )
        ret_21d = pd.concat(
            [hist_df["daily_return_pct"].tail(20).astype(float), pd.Series([daily_return_pct])],
            ignore_index=True,
        )
        rolling_vol_7d = float(ret_7d.std(ddof=1)) if len(ret_7d) > 1 else abs(daily_return_pct)
        rolling_vol_21d = float(ret_21d.std(ddof=1)) if len(ret_21d) > 1 else rolling_vol_7d
        rolling_return_7d = float(ret_7d.mean())
        vol_regime_ratio = rolling_vol_7d / rolling_vol_21d if rolling_vol_21d > 0 else 1.0

        vol_7d = pd.concat(
            [hist_df["volume"].tail(6).astype(float), pd.Series([float(volume)])],
            ignore_index=True,
        )
        vol_21d = pd.concat(
            [hist_df["volume"].tail(20).astype(float), pd.Series([float(volume)])],
            ignore_index=True,
        )
        volume_ratio = float(volume) / max(float(vol_7d.mean()), 1.0)
        volume_ratio_21d = float(volume) / max(float(vol_21d.mean()), 1.0)
    else:
        daily_return_pct = body_return_pct
        rolling_vol_7d = max(abs(body_return_pct), intraday_spread_pct * 0.65)
        if not hist_df.empty:
            hist_vol_21 = float(hist_df["rolling_vol_21d"].iloc[-1])
            rolling_vol_21d = max(hist_vol_21, rolling_vol_7d * 0.5, 0.5)
            avg_vol_7 = float(hist_df["volume"].tail(7).astype(float).mean())
            avg_vol_21 = float(hist_df["volume"].tail(21).astype(float).mean())
            volume_ratio = float(volume) / max(avg_vol_7, 1.0)
            volume_ratio_21d = float(volume) / max(avg_vol_21, 1.0)
        else:
            rolling_vol_21d = max(rolling_vol_7d * 0.75, 0.5)
            volume_ratio = 1.0
            volume_ratio_21d = 1.0
        rolling_return_7d = body_return_pct
        vol_regime_ratio = rolling_vol_7d / rolling_vol_21d if rolling_vol_21d > 0 else 1.0

    current_seq_row = pd.DataFrame(
        [
            {
                "daily_return_pct": daily_return_pct,
                "intraday_spread_pct": intraday_spread_pct,
                "body_return_pct": body_return_pct,
                "close_position_in_range": close_position_in_range,
                "rolling_vol_7d": rolling_vol_7d,
                "rolling_vol_21d": rolling_vol_21d,
                "vol_regime_ratio": vol_regime_ratio,
                "volume_ratio": volume_ratio,
                "volume_ratio_21d": volume_ratio_21d,
                "finbert_neg_prob": finbert_neg_prob,
                "finbert_pos_prob": finbert_pos_prob,
                "net_sentiment": net_sentiment,
            }
        ]
    )

    if use_prior_context and not hist_df.empty:
        seq_df = pd.concat(
            [hist_df.tail(LSTM_SEQ_LEN - 1)[LSTM_FEATURE_COLUMNS], current_seq_row[LSTM_FEATURE_COLUMNS]],
            ignore_index=True,
        )
    else:
        seq_df = current_seq_row[LSTM_FEATURE_COLUMNS]

    lstm_signal = state.lstm.score_single_dataframe(seq_df)
    tech = {
        "daily_return_pct": round(daily_return_pct, 4),
        "intraday_spread_pct": round(intraday_spread_pct, 4),
        "body_return_pct": round(body_return_pct, 4),
        "close_position_in_range": round(close_position_in_range, 4),
        "rolling_vol_7d": round(rolling_vol_7d, 4),
        "rolling_vol_21d": round(rolling_vol_21d, 4),
        "rolling_return_7d": round(rolling_return_7d, 4),
        "vol_regime_ratio": round(vol_regime_ratio, 4),
        "volume_ratio": round(volume_ratio, 4),
        "volume_ratio_21d": round(volume_ratio_21d, 4),
    }
    return tech, lstm_signal


def _persist_predictions_to_mysql(records: List[Dict[str, Any]], source: str) -> int:
    """Upsert stock_prices -> news_headlines -> volatility_forecasts maintaining FKs."""
    if state.engine is None or not records:
        return 0

    upsert_stock_sql = text(
        """
        INSERT INTO stock_prices (
            ticker, trade_date, open_price, high_price, low_price, close_price, volume
        ) VALUES (
            :ticker, :trade_date, :open_price, :high_price, :low_price, :close_price, :volume
        )
        ON DUPLICATE KEY UPDATE
            open_price = VALUES(open_price),
            high_price = VALUES(high_price),
            low_price = VALUES(low_price),
            close_price = VALUES(close_price),
            volume = VALUES(volume)
        """
    )
    upsert_news_sql = text(
        """
        INSERT INTO news_headlines (
            ticker, trade_date, headline, headline_hash, original_sentiment,
            lda_topic, lda_topic_label, finbert_neg_prob, finbert_pos_prob,
            finbert_neu_prob, net_sentiment
        ) VALUES (
            :ticker, :trade_date, :headline, :headline_hash, NULL,
            :lda_topic, :lda_topic_label, :finbert_neg_prob, :finbert_pos_prob,
            :finbert_neu_prob, :net_sentiment
        )
        ON DUPLICATE KEY UPDATE
            lda_topic = VALUES(lda_topic),
            lda_topic_label = VALUES(lda_topic_label),
            finbert_neg_prob = VALUES(finbert_neg_prob),
            finbert_pos_prob = VALUES(finbert_pos_prob),
            finbert_neu_prob = VALUES(finbert_neu_prob),
            net_sentiment = VALUES(net_sentiment)
        """
    )
    select_news_id_sql = text(
        """
        SELECT id FROM news_headlines
        WHERE ticker = :ticker AND trade_date = :trade_date AND headline_hash = :headline_hash
        LIMIT 1
        """
    )
    upsert_forecast_sql = text(
        """
        INSERT INTO volatility_forecasts (
            ticker, trade_date, headline_id, headline, spike_probability,
            predicted_spike, actual_spike, risk_tier, finbert_neg_prob,
            finbert_pos_prob, net_sentiment, lda_topic, lstm_volatility_signal,
            intraday_spread_pct, rolling_vol_7d, top_shap_drivers,
            genai_risk_briefing, model_name, prediction_source
        ) VALUES (
            :ticker, :trade_date, :headline_id, :headline, :spike_probability,
            :predicted_spike, NULL, :risk_tier, :finbert_neg_prob,
            :finbert_pos_prob, :net_sentiment, :lda_topic, :lstm_volatility_signal,
            :intraday_spread_pct, :rolling_vol_7d, :top_shap_drivers,
            :genai_risk_briefing, 'XGBoost (Calibrated)', :prediction_source
        )
        ON DUPLICATE KEY UPDATE
            headline_id = VALUES(headline_id),
            headline = VALUES(headline),
            spike_probability = VALUES(spike_probability),
            predicted_spike = VALUES(predicted_spike),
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
            prediction_source = VALUES(prediction_source)
        """
    )

    with state.engine.begin() as conn:
        for rec in records:
            conn.execute(
                upsert_stock_sql,
                {
                    "ticker": rec["ticker"],
                    "trade_date": rec["trade_date"],
                    "open_price": rec["open_price"],
                    "high_price": rec["high_price"],
                    "low_price": rec["low_price"],
                    "close_price": rec["close_price"],
                    "volume": rec["volume"],
                },
            )
            h_hash = compute_headline_hash(rec["ticker"], rec["trade_date"], rec["headline"])
            conn.execute(
                upsert_news_sql,
                {
                    "ticker": rec["ticker"],
                    "trade_date": rec["trade_date"],
                    "headline": rec["headline"],
                    "headline_hash": h_hash,
                    "lda_topic": rec["lda_topic"],
                    "lda_topic_label": rec["lda_topic_label"],
                    "finbert_neg_prob": rec["finbert_neg_prob"],
                    "finbert_pos_prob": rec["finbert_pos_prob"],
                    "finbert_neu_prob": rec["finbert_neu_prob"],
                    "net_sentiment": rec["net_sentiment"],
                },
            )
            news_id = conn.execute(
                select_news_id_sql,
                {"ticker": rec["ticker"], "trade_date": rec["trade_date"], "headline_hash": h_hash},
            ).scalar_one_or_none()
            conn.execute(
                upsert_forecast_sql,
                {
                    "ticker": rec["ticker"],
                    "trade_date": rec["trade_date"],
                    "headline_id": news_id,
                    "headline": rec["headline"],
                    "spike_probability": rec["spike_probability"],
                    "predicted_spike": rec["predicted_spike"],
                    "risk_tier": rec["risk_tier"],
                    "finbert_neg_prob": rec["finbert_neg_prob"],
                    "finbert_pos_prob": rec["finbert_pos_prob"],
                    "net_sentiment": rec["net_sentiment"],
                    "lda_topic": rec["lda_topic"],
                    "lstm_volatility_signal": rec["lstm_volatility_signal"],
                    "intraday_spread_pct": rec["intraday_spread_pct"],
                    "rolling_vol_7d": rec["rolling_vol_7d"],
                    "top_shap_drivers": json.dumps(rec["top_shap_drivers"]),
                    "genai_risk_briefing": rec["genai_risk_briefing"],
                    "prediction_source": source,
                },
            )
    return len(records)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Readiness probe verifying model artifacts and MySQL connectivity."""
    db_ok = False
    if state.engine is not None:
        try:
            with state.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False
    return {
        "status": "ok",
        "models_loaded": state.xgb_model is not None and state.nlp is not None and state.lstm is not None,
        "mysql_connected": db_ok,
    }


@app.post("/predict-headline", response_model=VolatilityPredictionResponse)
def predict_headline(payload: MarketHeadlineRequest) -> VolatilityPredictionResponse:
    """Score a live breaking news headline + stock metrics and log to MySQL."""
    _require_ready()
    trade_date_str = (payload.trade_date or date.today()).strftime("%Y-%m-%d")

    nlp_df = state.nlp.score_texts([payload.headline], batch_size=1)
    nlp_row = nlp_df.iloc[0]

    tech, lstm_signal = _compute_technical_features_and_lstm(
        ticker=payload.ticker,
        trade_date_str=trade_date_str,
        open_price=payload.open_price,
        high_price=payload.high_price,
        low_price=payload.low_price,
        close_price=payload.close_price,
        volume=payload.volume,
        finbert_neg_prob=float(nlp_row["finbert_neg_prob"]),
        finbert_pos_prob=float(nlp_row["finbert_pos_prob"]),
        net_sentiment=float(nlp_row["net_sentiment"]),
    )

    feature_dict = {
        **tech,
        "lda_topic": int(nlp_row["lda_topic"]),
        "finbert_neg_prob": float(nlp_row["finbert_neg_prob"]),
        "finbert_pos_prob": float(nlp_row["finbert_pos_prob"]),
        "net_sentiment": float(nlp_row["net_sentiment"]),
        "lstm_volatility_signal": lstm_signal,
    }
    X_row = pd.DataFrame([[feature_dict[c] for c in state.feature_columns]], columns=state.feature_columns)
    spike_prob = float(state.xgb_model.predict_proba(X_row)[0, 1])
    predicted_spike = int(spike_prob >= state.decision_threshold)
    risk_tier = classify_risk_tier(spike_prob)

    raw_shap = state.shap_explainer.shap_values(X_row)
    shap_arr = _normalize_shap_array(raw_shap)
    drivers_raw = extract_top_shap_drivers(
        shap_row=shap_arr[0],
        feature_row=X_row.to_numpy(dtype=float)[0],
        feature_names=state.feature_columns,
        top_k=3,
    )

    briefing = generate_risk_briefing(
        ticker=payload.ticker,
        trade_date=trade_date_str,
        risk_tier=risk_tier,
        spike_probability=spike_prob,
        headline=payload.headline,
        finbert_neg_prob=float(nlp_row["finbert_neg_prob"]),
        finbert_pos_prob=float(nlp_row["finbert_pos_prob"]),
        net_sentiment=float(nlp_row["net_sentiment"]),
        lstm_volatility_signal=lstm_signal,
        top_shap_drivers=drivers_raw,
    )

    logged = False
    try:
        _persist_predictions_to_mysql(
            [
                {
                    "ticker": payload.ticker,
                    "trade_date": trade_date_str,
                    "open_price": payload.open_price,
                    "high_price": payload.high_price,
                    "low_price": payload.low_price,
                    "close_price": payload.close_price,
                    "volume": payload.volume,
                    "headline": payload.headline,
                    "lda_topic": int(nlp_row["lda_topic"]),
                    "lda_topic_label": str(nlp_row["lda_topic_label"]),
                    "finbert_neg_prob": float(nlp_row["finbert_neg_prob"]),
                    "finbert_pos_prob": float(nlp_row["finbert_pos_prob"]),
                    "finbert_neu_prob": float(nlp_row["finbert_neu_prob"]),
                    "net_sentiment": float(nlp_row["net_sentiment"]),
                    "lstm_volatility_signal": round(lstm_signal, 6),
                    "intraday_spread_pct": tech["intraday_spread_pct"],
                    "rolling_vol_7d": tech["rolling_vol_7d"],
                    "spike_probability": round(spike_prob, 6),
                    "predicted_spike": predicted_spike,
                    "risk_tier": risk_tier,
                    "top_shap_drivers": drivers_raw,
                    "genai_risk_briefing": briefing,
                }
            ],
            source="live_api",
        )
        logged = True
    except Exception as exc:
        logger.error("Failed to log live prediction to MySQL: %s", exc)

    return VolatilityPredictionResponse(
        ticker=payload.ticker,
        trade_date=trade_date_str,
        headline=payload.headline,
        spike_probability=round(spike_prob, 6),
        predicted_spike=predicted_spike,
        risk_tier=risk_tier,
        finbert_neg_prob=float(nlp_row["finbert_neg_prob"]),
        finbert_pos_prob=float(nlp_row["finbert_pos_prob"]),
        finbert_neu_prob=float(nlp_row["finbert_neu_prob"]),
        net_sentiment=float(nlp_row["net_sentiment"]),
        lda_topic=int(nlp_row["lda_topic"]),
        lda_topic_label=str(nlp_row["lda_topic_label"]),
        lstm_volatility_signal=round(lstm_signal, 6),
        daily_return_pct=tech["daily_return_pct"],
        intraday_spread_pct=tech["intraday_spread_pct"],
        rolling_vol_7d=tech["rolling_vol_7d"],
        volume_ratio=tech["volume_ratio"],
        top_shap_drivers=[ShapDriver(**d) for d in drivers_raw],
        genai_risk_briefing=briefing,
        logged_to_mysql=logged,
    )


@app.post("/predict-batch", response_model=BatchResponse)
async def predict_batch(file: UploadFile = File(...)) -> BatchResponse:
    """Score an uploaded CSV of headlines/tickers and upsert forecasts to MySQL."""
    _require_ready()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains zero rows.")

    col_map = {c.lower().strip(): c for c in df.columns}
    ticker_col = col_map.get("ticker") or col_map.get("name") or col_map.get("symbol")
    headline_col = col_map.get("headline") or col_map.get("sentence") or col_map.get("text")
    if not ticker_col or not headline_col:
        raise HTTPException(
            status_code=400,
            detail="CSV must include 'ticker' (or 'Name') and 'headline' (or 'Sentence') columns.",
        )

    date_col = col_map.get("trade_date") or col_map.get("date")
    open_col = col_map.get("open_price") or col_map.get("open")
    high_col = col_map.get("high_price") or col_map.get("high")
    low_col = col_map.get("low_price") or col_map.get("low")
    close_col = col_map.get("close_price") or col_map.get("close")
    vol_col = col_map.get("volume")

    df = df.dropna(subset=[ticker_col, headline_col]).reset_index(drop=True)
    if df.empty:
        raise HTTPException(status_code=400, detail="No valid rows after dropping missing ticker/headline.")

    headlines = df[headline_col].astype(str).str.strip().tolist()
    nlp_df = state.nlp.score_texts(headlines, batch_size=32)

    today_str = date.today().strftime("%Y-%m-%d")
    feature_rows: List[List[float]] = []
    enriched_records: List[Dict[str, Any]] = []
    ohlcv_cache: Dict[str, Dict[str, Any]] = {}

    for idx, row in df.iterrows():
        ticker = str(row[ticker_col]).strip().upper()
        headline = str(row[headline_col]).strip()
        if date_col and pd.notna(row[date_col]):
            trade_date_str = pd.to_datetime(row[date_col]).strftime("%Y-%m-%d")
        else:
            trade_date_str = today_str

        if ticker not in ohlcv_cache:
            ohlcv_cache[ticker] = (
                _fetch_latest_ohlcv(state.engine, ticker)
                if state.engine is not None
                else {"open_price": 150.0, "high_price": 152.0, "low_price": 148.5, "close_price": 150.5, "volume": 25000000}
            )
        fallback = ohlcv_cache[ticker]

        open_p = float(row[open_col]) if open_col and pd.notna(row[open_col]) else fallback["open_price"]
        close_p = float(row[close_col]) if close_col and pd.notna(row[close_col]) else fallback["close_price"]
        high_p = float(row[high_col]) if high_col and pd.notna(row[high_col]) else max(open_p, close_p, fallback["high_price"])
        low_p = float(row[low_col]) if low_col and pd.notna(row[low_col]) else min(open_p, close_p, fallback["low_price"])
        high_p = max(high_p, low_p)
        vol = int(float(row[vol_col])) if vol_col and pd.notna(row[vol_col]) else fallback["volume"]

        nlp_r = nlp_df.iloc[idx]
        tech, lstm_sig = _compute_technical_features_and_lstm(
            ticker=ticker,
            trade_date_str=trade_date_str,
            open_price=open_p,
            high_price=high_p,
            low_price=low_p,
            close_price=close_p,
            volume=vol,
            finbert_neg_prob=float(nlp_r["finbert_neg_prob"]),
            finbert_pos_prob=float(nlp_r["finbert_pos_prob"]),
            net_sentiment=float(nlp_r["net_sentiment"]),
        )

        f_map = {
            **tech,
            "lda_topic": int(nlp_r["lda_topic"]),
            "finbert_neg_prob": float(nlp_r["finbert_neg_prob"]),
            "finbert_pos_prob": float(nlp_r["finbert_pos_prob"]),
            "net_sentiment": float(nlp_r["net_sentiment"]),
            "lstm_volatility_signal": lstm_sig,
        }
        feature_rows.append([f_map[c] for c in state.feature_columns])
        enriched_records.append(
            {
                "ticker": ticker,
                "trade_date": trade_date_str,
                "open_price": open_p,
                "high_price": high_p,
                "low_price": low_p,
                "close_price": close_p,
                "volume": vol,
                "headline": headline,
                "lda_topic": int(nlp_r["lda_topic"]),
                "lda_topic_label": str(nlp_r["lda_topic_label"]),
                "finbert_neg_prob": float(nlp_r["finbert_neg_prob"]),
                "finbert_pos_prob": float(nlp_r["finbert_pos_prob"]),
                "finbert_neu_prob": float(nlp_r["finbert_neu_prob"]),
                "net_sentiment": float(nlp_r["net_sentiment"]),
                "lstm_volatility_signal": round(lstm_sig, 6),
                "intraday_spread_pct": tech["intraday_spread_pct"],
                "rolling_vol_7d": tech["rolling_vol_7d"],
            }
        )

    X_batch = pd.DataFrame(feature_rows, columns=state.feature_columns)
    probs = state.xgb_model.predict_proba(X_batch)[:, 1]
    shap_arr = _normalize_shap_array(state.shap_explainer.shap_values(X_batch))
    X_np = X_batch.to_numpy(dtype=float)

    tier_counts: Dict[str, int] = {"LOW": 0, "MODERATE": 0, "HIGH": 0, "EXTREME": 0}
    live_gemini_used = 0

    for idx, rec in enumerate(enriched_records):
        prob = float(probs[idx])
        tier = classify_risk_tier(prob)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        drivers_raw = extract_top_shap_drivers(
            shap_row=shap_arr[idx],
            feature_row=X_np[idx],
            feature_names=state.feature_columns,
            top_k=3,
        )
        if tier in ("HIGH", "EXTREME"):
            if GEMINI_API_KEY and live_gemini_used < MAX_BATCH_GENAI_ALERTS:
                briefing = generate_risk_briefing(
                    ticker=rec["ticker"],
                    trade_date=rec["trade_date"],
                    risk_tier=tier,
                    spike_probability=prob,
                    headline=rec["headline"],
                    finbert_neg_prob=rec["finbert_neg_prob"],
                    finbert_pos_prob=rec["finbert_pos_prob"],
                    net_sentiment=rec["net_sentiment"],
                    lstm_volatility_signal=rec["lstm_volatility_signal"],
                    top_shap_drivers=drivers_raw,
                )
                live_gemini_used += 1
            else:
                briefing = _deterministic_fallback_briefing(
                    ticker=rec["ticker"],
                    trade_date=rec["trade_date"],
                    risk_tier=tier,
                    spike_probability=prob,
                    headline=rec["headline"],
                    finbert_neg_prob=rec["finbert_neg_prob"],
                    finbert_pos_prob=rec["finbert_pos_prob"],
                    net_sentiment=rec["net_sentiment"],
                    lstm_volatility_signal=rec["lstm_volatility_signal"],
                    top_shap_drivers=drivers_raw,
                    reason="Batch alert synthesis",
                )
        else:
            briefing = None

        rec["spike_probability"] = round(prob, 6)
        rec["predicted_spike"] = int(prob >= state.decision_threshold)
        rec["risk_tier"] = tier
        rec["top_shap_drivers"] = drivers_raw
        rec["genai_risk_briefing"] = briefing

    upserted = 0
    try:
        upserted = _persist_predictions_to_mysql(enriched_records, source="batch_api")
    except Exception as exc:
        logger.error("Failed to persist batch predictions to MySQL: %s", exc)

    predictions_out = [
        BatchRowPrediction(
            ticker=r["ticker"],
            trade_date=r["trade_date"],
            headline=r["headline"],
            spike_probability=r["spike_probability"],
            predicted_spike=r["predicted_spike"],
            risk_tier=r["risk_tier"],
            finbert_neg_prob=r["finbert_neg_prob"],
            finbert_pos_prob=r["finbert_pos_prob"],
            net_sentiment=r["net_sentiment"],
            lda_topic=r["lda_topic"],
            lda_topic_label=r["lda_topic_label"],
            lstm_volatility_signal=r["lstm_volatility_signal"],
            intraday_spread_pct=r["intraday_spread_pct"],
            rolling_vol_7d=r["rolling_vol_7d"],
            top_shap_drivers=[ShapDriver(**d) for d in r["top_shap_drivers"]],
            genai_risk_briefing=r["genai_risk_briefing"],
        )
        for r in enriched_records
    ]

    return BatchResponse(
        total_rows=len(predictions_out),
        upserted_to_mysql=upserted,
        risk_tier_breakdown=tier_counts,
        predictions=predictions_out,
    )


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics() -> MetricsResponse:
    """Return metrics.json plus recent HIGH/EXTREME MySQL alerts and portfolio KPIs."""
    metrics_data = state.metrics_payload
    if not metrics_data and METRICS_PATH.exists():
        metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if not metrics_data:
        raise HTTPException(
            status_code=404,
            detail="metrics.json not found. Run `python -m src.run_pipeline` first.",
        )

    recent_alerts: List[RecentAlertItem] = []
    portfolio_kpis: Dict[str, Any] = {
        "total_forecasts": 0,
        "high_volatility_alert_rate": 0.0,
        "avg_net_sentiment": 0.0,
        "extreme_risk_ticker_count": 0,
        "avg_intraday_spread_pct": 0.0,
        "top_volatile_tickers": [],
    }

    if state.engine is not None:
        try:
            with state.engine.connect() as conn:
                alerts_rows = conn.execute(
                    text(
                        """
                        SELECT
                            ticker, trade_date, headline, spike_probability, risk_tier,
                            net_sentiment, lstm_volatility_signal, intraday_spread_pct,
                            top_shap_drivers, genai_risk_briefing
                        FROM volatility_forecasts
                        WHERE risk_tier IN ('HIGH', 'EXTREME')
                        ORDER BY updated_at DESC, trade_date DESC, spike_probability DESC
                        LIMIT 25
                        """
                    )
                ).mappings().all()

                for row in alerts_rows:
                    raw_drivers = row["top_shap_drivers"]
                    parsed_drivers = (
                        json.loads(raw_drivers) if isinstance(raw_drivers, str) else raw_drivers
                    )
                    recent_alerts.append(
                        RecentAlertItem(
                            ticker=str(row["ticker"]),
                            trade_date=str(row["trade_date"]),
                            headline=row["headline"],
                            spike_probability=float(row["spike_probability"]),
                            risk_tier=str(row["risk_tier"]),
                            net_sentiment=float(row["net_sentiment"]),
                            lstm_volatility_signal=float(row["lstm_volatility_signal"]),
                            intraday_spread_pct=float(row["intraday_spread_pct"])
                            if row["intraday_spread_pct"] is not None
                            else None,
                            top_shap_drivers=parsed_drivers or [],
                            genai_risk_briefing=row["genai_risk_briefing"],
                        )
                    )

                kpi_row = conn.execute(
                    text(
                        """
                        SELECT
                            COUNT(*) AS total_forecasts,
                            COALESCE(AVG(CASE WHEN risk_tier IN ('HIGH', 'EXTREME') THEN 1.0 ELSE 0.0 END), 0.0) AS high_alert_rate,
                            COALESCE(AVG(net_sentiment), 0.0) AS avg_net_sentiment,
                            COUNT(DISTINCT CASE WHEN risk_tier = 'EXTREME' THEN ticker END) AS extreme_ticker_count,
                            COALESCE(AVG(intraday_spread_pct), 0.0) AS avg_intraday_spread_pct
                        FROM volatility_forecasts
                        """
                    )
                ).mappings().first()

                top_tickers = conn.execute(
                    text(
                        """
                        SELECT
                            ticker,
                            COUNT(*) AS forecast_count,
                            ROUND(AVG(spike_probability), 4) AS avg_spike_prob,
                            SUM(CASE WHEN risk_tier IN ('HIGH', 'EXTREME') THEN 1 ELSE 0 END) AS high_extreme_alerts,
                            ROUND(AVG(net_sentiment), 4) AS avg_sentiment
                        FROM volatility_forecasts
                        GROUP BY ticker
                        ORDER BY avg_spike_prob DESC
                        LIMIT 10
                        """
                    )
                ).mappings().all()

                if kpi_row is not None:
                    portfolio_kpis = {
                        "total_forecasts": int(kpi_row["total_forecasts"]),
                        "high_volatility_alert_rate": round(float(kpi_row["high_alert_rate"]), 4),
                        "avg_net_sentiment": round(float(kpi_row["avg_net_sentiment"]), 4),
                        "extreme_risk_ticker_count": int(kpi_row["extreme_ticker_count"]),
                        "avg_intraday_spread_pct": round(float(kpi_row["avg_intraday_spread_pct"]), 4),
                        "top_volatile_tickers": [dict(r) for r in top_tickers],
                    }
        except Exception as exc:
            logger.warning("Could not fetch MySQL alerts/KPIs for /metrics: %s", exc)

    return MetricsResponse(
        primary_model=metrics_data.get("primary_model", "XGBoost"),
        models=metrics_data.get("models", {}),
        global_shap_importance=metrics_data.get("global_shap_importance", []),
        dataset_summary=metrics_data.get("dataset_summary", {}),
        recent_alerts=recent_alerts,
        portfolio_kpis=portfolio_kpis,
    )
