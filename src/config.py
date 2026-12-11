"""Centralized configuration and shared utilities for NewsPulse AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from urllib.parse import quote_plus

import mysql.connector
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
SQL_DIR = BASE_DIR / "sql"

DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Database configuration
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "newspulse_db")

# External services & UI endpoints
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
POWERBI_EMBED_URL = os.getenv("POWERBI_EMBED_URL", "").strip()

# Pipeline constants
TOP_N_TICKERS = 25
FINBERT_MODEL_NAME = "ProsusAI/finbert"
FINBERT_BATCH_SIZE = 32
FINBERT_MAX_LENGTH = 128
LDA_N_TOPICS = 6
LSTM_SEQ_LEN = 10
GEMINI_MODEL_NAME = "gemini-2.5-flash"
MAX_BATCH_GENAI_ALERTS = int(os.getenv("MAX_BATCH_GENAI_ALERTS", "15"))
RANDOM_STATE = 42

# Volatility risk tier thresholds
RISK_TIER_THRESHOLDS = {
    "LOW_MAX": 0.30,
    "MODERATE_MAX": 0.60,
    "HIGH_MAX": 0.80,
}

# Canonical scale-invariant feature vectors shared across training, batch, and live API inference
LSTM_FEATURE_COLUMNS = [
    "daily_return_pct",
    "intraday_spread_pct",
    "body_return_pct",
    "close_position_in_range",
    "rolling_vol_7d",
    "rolling_vol_21d",
    "vol_regime_ratio",
    "volume_ratio",
    "volume_ratio_21d",
    "finbert_neg_prob",
    "finbert_pos_prob",
    "net_sentiment",
]

FEATURE_COLUMNS = [
    "daily_return_pct",
    "intraday_spread_pct",
    "body_return_pct",
    "close_position_in_range",
    "rolling_vol_7d",
    "rolling_vol_21d",
    "rolling_return_7d",
    "vol_regime_ratio",
    "volume_ratio",
    "volume_ratio_21d",
    "lda_topic",
    "finbert_neg_prob",
    "finbert_pos_prob",
    "net_sentiment",
    "lstm_volatility_signal",
]

# Artifact paths
TFIDF_MODEL_PATH = DATA_PROCESSED_DIR / "tfidf_vectorizer.pkl"
LDA_MODEL_PATH = DATA_PROCESSED_DIR / "lda_model.pkl"
LDA_LABELS_PATH = DATA_PROCESSED_DIR / "lda_topic_labels.json"
NLP_ENRICHED_PATH = DATA_PROCESSED_DIR / "nlp_enriched_news.csv"

LSTM_MODEL_PATH = DATA_PROCESSED_DIR / "lstm_vol.pt"
SEQ_SCALER_PATH = DATA_PROCESSED_DIR / "seq_scaler.pkl"
LSTM_SIGNALS_PATH = DATA_PROCESSED_DIR / "lstm_signals.csv"

XGB_MODEL_PATH = DATA_PROCESSED_DIR / "xgb_vol_model.pkl"
LGB_MODEL_PATH = DATA_PROCESSED_DIR / "lgb_vol_model.pkl"
FEATURE_COLUMNS_PATH = DATA_PROCESSED_DIR / "feature_columns.json"
METRICS_PATH = DATA_PROCESSED_DIR / "metrics.json"
PREDICTIONS_PATH = DATA_PROCESSED_DIR / "volatility_predictions.csv"


def get_logger(name: str) -> logging.Logger:
    """Return a consistently formatted logger."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger(name)


def classify_risk_tier(spike_probability: float) -> str:
    """Map predicted spike probability in [0, 1] to institutional risk tier."""
    prob = float(spike_probability)
    if prob < RISK_TIER_THRESHOLDS["LOW_MAX"]:
        return "LOW"
    if prob < RISK_TIER_THRESHOLDS["MODERATE_MAX"]:
        return "MODERATE"
    if prob < RISK_TIER_THRESHOLDS["HIGH_MAX"]:
        return "HIGH"
    return "EXTREME"


def resolve_raw_stocks_path() -> Path:
    """Resolve S&P 500 stock CSV path from data/raw with dataset/ fallback."""
    primary = DATA_RAW_DIR / "all_stocks_5yr.csv"
    fallback = BASE_DIR / "dataset" / "S&P 500 stock data" / "all_stocks_5yr.csv"
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"S&P 500 dataset not found at {primary} or {fallback}."
    )


def resolve_raw_news_path() -> Path:
    """Resolve Financial Sentiment CSV path from data/raw with dataset/ fallback."""
    primary = DATA_RAW_DIR / "data.csv"
    fallback = BASE_DIR / "dataset" / "Financial Sentiment Analysis" / "data.csv"
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"Financial sentiment dataset not found at {primary} or {fallback}."
    )


def get_db_url(include_db: bool = True) -> str:
    """Build a SQLAlchemy MySQL connector URI safely encoding credentials."""
    encoded_user = quote_plus(DB_USER)
    encoded_pw = quote_plus(DB_PASSWORD)
    auth = f"{encoded_user}:{encoded_pw}" if DB_PASSWORD else encoded_user
    db_suffix = f"/{DB_NAME}" if include_db else ""
    return f"mysql+mysqlconnector://{auth}@{DB_HOST}:{DB_PORT}{db_suffix}?charset=utf8mb4"


def get_engine(include_db: bool = True) -> Engine:
    """Create a pooled SQLAlchemy engine for MySQL 8.0."""
    return create_engine(
        get_db_url(include_db=include_db),
        pool_pre_ping=True,
        pool_recycle=3600,
        future=True,
    )


def get_mysql_connection(include_db: bool = True) -> mysql.connector.MySQLConnection:
    """Create a direct mysql-connector connection."""
    kwargs = {
        "host": DB_HOST,
        "port": DB_PORT,
        "user": DB_USER,
        "password": DB_PASSWORD,
        "charset": "utf8mb4",
        "use_unicode": True,
    }
    if include_db:
        kwargs["database"] = DB_NAME
    return mysql.connector.connect(**kwargs)
