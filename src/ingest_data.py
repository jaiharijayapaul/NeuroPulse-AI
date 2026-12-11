"""ETL pipeline: loads S&P 500 prices and financial news into MySQL 8.0."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import (
    DB_NAME,
    SQL_DIR,
    TOP_N_TICKERS,
    get_engine,
    get_logger,
    get_mysql_connection,
    resolve_raw_news_path,
    resolve_raw_stocks_path,
)

logger = get_logger(__name__)

# Common ticker-to-company keyword hints for deterministic entity alignment
TICKER_KEYWORDS: Dict[str, List[str]] = {
    "AAPL": ["apple", "$aapl", "iphone", "ipad", "macbook"],
    "MSFT": ["microsoft", "$msft", "azure", "windows", "office 365"],
    "AMZN": ["amazon", "$amzn", "aws", "prime"],
    "FB": ["facebook", "$fb", "meta", "instagram"],
    "GOOGL": ["google", "alphabet", "$googl", "$goog", "youtube"],
    "GOOG": ["google", "alphabet", "$goog"],
    "BAC": ["bank of america", "$bac", "merrill lynch"],
    "JPM": ["jpmorgan", "jp morgan", "$jpm", "chase"],
    "C": ["citigroup", "citibank", "$c"],
    "WFC": ["wells fargo", "$wfc"],
    "INTC": ["intel", "$intc"],
    "AMD": ["amd", "advanced micro", "$amd", "ryzen", "radeon"],
    "MU": ["micron", "$mu"],
    "CSCO": ["cisco", "$csco"],
    "NFLX": ["netflix", "$nflx"],
    "ORCL": ["oracle", "$orcl"],
    "PFE": ["pfizer", "$pfe"],
    "GE": ["general electric", "$ge"],
    "F": ["ford motor", "$f"],
    "GM": ["general motors", "$gm", "chevrolet"],
    "VZ": ["verizon", "$vz"],
    "T": ["at&t", "$t"],
    "KO": ["coca-cola", "coke", "$ko"],
    "XOM": ["exxon", "exxonmobil", "$xom"],
    "CMCSA": ["comcast", "nbcuniversal", "$cmcsa"],
    "NVDA": ["nvidia", "$nvda", "geforce"],
    "TSLA": ["tesla", "$tsla", "elon musk"],
    "BA": ["boeing", "$ba"],
    "DIS": ["disney", "$dis"],
    "PYPL": ["paypal", "$pypl"],
    "ADBE": ["adobe", "$adbe"],
    "V": ["visa", "$v"],
    "MA": ["mastercard", "$ma"],
    "WMT": ["walmart", "$wmt"],
    "HD": ["home depot", "$hd"],
}


def compute_headline_hash(ticker: str, trade_date: str, headline: str) -> str:
    """Compute stable SHA-256 hash for idempotent headline deduplication."""
    payload = f"{ticker.upper()}|{trade_date}|{headline.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _execute_sql_script(sql_path: Path, include_db: bool) -> None:
    """Execute semicolon-delimited SQL statements cleanly against MySQL."""
    raw_sql = sql_path.read_text(encoding="utf-8")
    cleaned_lines = [
        line for line in raw_sql.splitlines() if not line.strip().startswith("--")
    ]
    statements = [
        stmt.strip()
        for stmt in "\n".join(cleaned_lines).split(";")
        if stmt.strip()
    ]
    conn = get_mysql_connection(include_db=include_db)
    try:
        cursor = conn.cursor()
        for stmt in statements:
            cursor.execute(stmt)
        conn.commit()
        cursor.close()
    finally:
        conn.close()


def initialize_database() -> None:
    """Ensure database, schema tables, and feature views exist in MySQL."""
    schema_path = SQL_DIR / "01_schema.sql"
    views_path = SQL_DIR / "02_feature_views.sql"
    logger.info("Initializing MySQL schema from %s", schema_path)
    _execute_sql_script(schema_path, include_db=False)
    logger.info("Creating/updating MySQL views from %s", views_path)
    _execute_sql_script(views_path, include_db=True)


def load_and_clean_stocks(top_n: int = TOP_N_TICKERS) -> Tuple[pd.DataFrame, List[str]]:
    """Load S&P 500 CSV, clean OHLCV gaps, and select top N liquid tickers."""
    stocks_path = resolve_raw_stocks_path()
    logger.info("Reading stock prices from %s", stocks_path)
    df = pd.read_csv(stocks_path)
    df = df.rename(
        columns={
            "date": "trade_date",
            "open": "open_price",
            "high": "high_price",
            "low": "low_price",
            "close": "close_price",
            "Name": "ticker",
        }
    )
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df.dropna(subset=["ticker", "trade_date", "close_price", "volume"])
    df = df.sort_values(["ticker", "trade_date"]).reset_index(drop=True)

    # Fill isolated missing intraday OHLC points per ticker using close price
    for col in ("open_price", "high_price", "low_price"):
        df[col] = df.groupby("ticker")[col].ffill().bfill()
        df[col] = df[col].fillna(df["close_price"])

    # Enforce valid OHLC geometry
    df["high_price"] = df[["high_price", "open_price", "close_price", "low_price"]].max(axis=1)
    df["low_price"] = df[["low_price", "open_price", "close_price", "high_price"]].min(axis=1)
    df = df[(df["open_price"] > 0) & (df["close_price"] > 0) & (df["volume"] >= 0)].copy()
    df["volume"] = df["volume"].astype("int64")

    # Select top N tickers with dense 5-year history ranked by average dollar volume
    ticker_stats = (
        df.assign(dollar_vol=df["close_price"] * df["volume"])
        .groupby("ticker", as_index=False)
        .agg(n_days=("trade_date", "count"), avg_dollar_vol=("dollar_vol", "mean"))
    )
    eligible = ticker_stats[ticker_stats["n_days"] >= 1200]
    if len(eligible) < top_n:
        eligible = ticker_stats
    selected_tickers = (
        eligible.sort_values("avg_dollar_vol", ascending=False)
        .head(top_n)["ticker"]
        .tolist()
    )

    filtered = df[df["ticker"].isin(selected_tickers)].copy()
    filtered["trade_date"] = filtered["trade_date"].dt.strftime("%Y-%m-%d")
    filtered = filtered.drop_duplicates(subset=["ticker", "trade_date"], keep="last")
    logger.info(
        "Selected %d top S&P 500 tickers (%d total OHLCV rows): %s",
        len(selected_tickers),
        len(filtered),
        ", ".join(selected_tickers),
    )
    return filtered[
        ["ticker", "trade_date", "open_price", "high_price", "low_price", "close_price", "volume"]
    ], selected_tickers


def _match_headline_ticker(text_lower: str, selected_tickers: List[str]) -> str | None:
    """Return matching ticker if headline explicitly references a selected company."""
    for ticker in selected_tickers:
        keywords = TICKER_KEYWORDS.get(ticker, [f"${ticker.lower()}"])
        for kw in keywords:
            pattern = r"(?<!\w)" + re.escape(kw) + r"(?!\w)"
            if re.search(pattern, text_lower):
                return ticker
    return None


def load_and_align_headlines(
    stocks_df: pd.DataFrame, selected_tickers: List[str]
) -> pd.DataFrame:
    """Read PhraseBank/FiQA news CSV and deterministically align to trading dates."""
    news_path = resolve_raw_news_path()
    logger.info("Reading financial sentiment dataset from %s", news_path)
    news_df = pd.read_csv(news_path)
    news_df = news_df.rename(
        columns={"Sentence": "headline", "Sentiment": "original_sentiment"}
    )
    news_df["headline"] = news_df["headline"].astype(str).str.strip()
    news_df["original_sentiment"] = (
        news_df["original_sentiment"].astype(str).str.strip().str.lower()
    )
    news_df = news_df[news_df["headline"].str.len() > 3].drop_duplicates(
        subset=["headline"]
    ).reset_index(drop=True)

    # Build trailing trading-date pools per ticker so aligned rows have full 10-day LSTM history
    # and zero target leakage (strictly deterministic ordering without looking at volatility).
    dates_per_ticker: Dict[str, List[str]] = {}
    max_slots_needed = (len(news_df) // len(selected_tickers)) + 25
    for ticker in selected_tickers:
        t_dates = (
            stocks_df.loc[stocks_df["ticker"] == ticker, "trade_date"]
            .sort_values()
            .tolist()
        )
        # Exclude the very first 15 days (warm-up for 7d rolling + 10d LSTM) and very last day
        usable = t_dates[15:-1] if len(t_dates) > 20 else t_dates
        dates_per_ticker[ticker] = usable[-max_slots_needed:] if len(usable) > max_slots_needed else usable

    cursor_idx: Dict[str, int] = {t: 0 for t in selected_tickers}
    aligned_rows: List[dict] = []
    seen_pairs = set()

    # Deterministic shuffle of headlines using fixed seed for uniform temporal spread
    shuffled_news = news_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    for idx, row in shuffled_news.iterrows():
        headline = row["headline"]
        sentiment = row["original_sentiment"]
        matched_ticker = _match_headline_ticker(headline.lower(), selected_tickers)
        candidate_ticker = matched_ticker or selected_tickers[idx % len(selected_tickers)]

        # Find next available (ticker, trade_date) slot; wrap across tickers if exhausted
        assigned = False
        start_pos = selected_tickers.index(candidate_ticker)
        for offset in range(len(selected_tickers)):
            tk = selected_tickers[(start_pos + offset) % len(selected_tickers)]
            pool = dates_per_ticker[tk]
            while cursor_idx[tk] < len(pool):
                dt = pool[cursor_idx[tk]]
                cursor_idx[tk] += 1
                if (tk, dt) not in seen_pairs:
                    seen_pairs.add((tk, dt))
                    aligned_rows.append(
                        {
                            "ticker": tk,
                            "trade_date": dt,
                            "headline": headline,
                            "headline_hash": compute_headline_hash(tk, dt, headline),
                            "original_sentiment": sentiment,
                        }
                    )
                    assigned = True
                    break
            if assigned:
                break

        if not assigned:
            # Fallback: allow multiple headlines on latest usable slot if all unique dates filled
            tk = candidate_ticker
            dt = dates_per_ticker[tk][-1]
            aligned_rows.append(
                {
                    "ticker": tk,
                    "trade_date": dt,
                    "headline": headline,
                    "headline_hash": compute_headline_hash(tk, dt, headline),
                    "original_sentiment": sentiment,
                }
            )

    aligned_df = pd.DataFrame(aligned_rows)
    logger.info("Aligned %d financial news headlines across %d tickers.", len(aligned_df), len(selected_tickers))
    return aligned_df


def upsert_stock_prices(engine: Engine, stocks_df: pd.DataFrame, batch_size: int = 2000) -> int:
    """Batch upsert OHLCV records into MySQL stock_prices table."""
    sql = text(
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
    records = stocks_df.to_dict(orient="records")
    with engine.begin() as conn:
        for i in range(0, len(records), batch_size):
            conn.execute(sql, records[i : i + batch_size])
    logger.info("Upserted %d rows into %s.stock_prices.", len(records), DB_NAME)
    return len(records)


def upsert_news_headlines(engine: Engine, news_df: pd.DataFrame, batch_size: int = 1000) -> int:
    """Batch upsert financial news headlines into MySQL news_headlines table."""
    sql = text(
        """
        INSERT INTO news_headlines (
            ticker, trade_date, headline, headline_hash, original_sentiment
        ) VALUES (
            :ticker, :trade_date, :headline, :headline_hash, :original_sentiment
        )
        ON DUPLICATE KEY UPDATE
            original_sentiment = VALUES(original_sentiment)
        """
    )
    records = news_df.to_dict(orient="records")
    with engine.begin() as conn:
        for i in range(0, len(records), batch_size):
            conn.execute(sql, records[i : i + batch_size])
    logger.info("Upserted %d rows into %s.news_headlines.", len(records), DB_NAME)
    return len(records)


def run_ingestion() -> dict:
    """Execute full ETL pipeline: schema creation, stock/news loading, and MySQL upsert."""
    initialize_database()
    stocks_df, selected_tickers = load_and_clean_stocks(top_n=TOP_N_TICKERS)
    news_df = load_and_align_headlines(stocks_df, selected_tickers)

    engine = get_engine(include_db=True)
    try:
        n_stocks = upsert_stock_prices(engine, stocks_df)
        n_news = upsert_news_headlines(engine, news_df)
    finally:
        engine.dispose()

    return {
        "tickers": selected_tickers,
        "stock_rows_upserted": n_stocks,
        "news_rows_upserted": n_news,
    }


if __name__ == "__main__":
    summary = run_ingestion()
    logger.info("ETL ingestion complete: %s", summary)
