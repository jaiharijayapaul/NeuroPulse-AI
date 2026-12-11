"""Automated unit & integration tests for NewsPulse AI."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import app
from api.schemas import MarketHeadlineRequest
from src import genai_analyst
from src.config import (
    FEATURE_COLUMNS,
    LSTM_FEATURE_COLUMNS,
    classify_risk_tier,
    get_engine,
)


def test_classify_risk_tier_boundaries() -> None:
    assert classify_risk_tier(0.0) == "LOW"
    assert classify_risk_tier(0.2999) == "LOW"
    assert classify_risk_tier(0.30) == "MODERATE"
    assert classify_risk_tier(0.5999) == "MODERATE"
    assert classify_risk_tier(0.60) == "HIGH"
    assert classify_risk_tier(0.7999) == "HIGH"
    assert classify_risk_tier(0.80) == "EXTREME"
    assert classify_risk_tier(1.0) == "EXTREME"


def test_scale_invariant_feature_lists() -> None:
    raw_price_cols = {"open_price", "high_price", "low_price", "close_price", "volume"}
    assert raw_price_cols.isdisjoint(set(FEATURE_COLUMNS))
    assert raw_price_cols.isdisjoint(set(LSTM_FEATURE_COLUMNS))
    assert "lstm_volatility_signal" in FEATURE_COLUMNS
    assert "intraday_spread_pct" in FEATURE_COLUMNS
    assert "vol_regime_ratio" in FEATURE_COLUMNS


def test_market_headline_request_validation() -> None:
    valid = MarketHeadlineRequest(
        ticker="  msft ",
        headline="Microsoft beats quarterly cloud revenue expectations.",
        open_price=410.0,
        high_price=415.0,
        low_price=408.0,
        close_price=414.5,
        volume=25000000,
    )
    assert valid.ticker == "MSFT"

    with pytest.raises(ValidationError):
        MarketHeadlineRequest(
            ticker="AAPL",
            headline="Invalid bounds check.",
            open_price=175.0,
            high_price=170.0,
            low_price=176.0,
            close_price=174.0,
            volume=1000,
        )

    with pytest.raises(ValidationError):
        MarketHeadlineRequest(
            ticker="AAPL",
            headline="hi",
            open_price=175.0,
            high_price=178.0,
            low_price=172.0,
            close_price=174.0,
            volume=1000,
        )


def test_genai_briefing_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(genai_analyst, "GEMINI_API_KEY", "")
    common_kwargs = {
        "ticker": "AAPL",
        "trade_date": "2026-12-11",
        "spike_probability": 0.72,
        "headline": "Apple warns of supply chain disruptions.",
        "finbert_neg_prob": 0.91,
        "finbert_pos_prob": 0.03,
        "net_sentiment": -0.88,
        "lstm_volatility_signal": 0.78,
        "top_shap_drivers": [
            {"feature": "intraday_spread_pct", "value": 7.4, "shap_value": 0.52, "impact": "increases_risk"}
        ],
    }

    assert genai_analyst.generate_risk_briefing(risk_tier="LOW", **common_kwargs) is None
    assert genai_analyst.generate_risk_briefing(risk_tier="MODERATE", **common_kwargs) is None

    high_brief = genai_analyst.generate_risk_briefing(risk_tier="HIGH", **common_kwargs)
    extreme_brief = genai_analyst.generate_risk_briefing(risk_tier="EXTREME", **common_kwargs)
    assert high_brief is not None and high_brief.count("\n- **") >= 3
    assert extreme_brief is not None and "EXTREME" in extreme_brief


def test_fastapi_endpoints_integration() -> None:
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "ok"
        assert health["models_loaded"] is True

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        m = r_metrics.json()
        assert "XGBoost" in m["models"]
        assert "LightGBM" in m["models"]
        assert len(m["global_shap_importance"]) == len(FEATURE_COLUMNS)

        r_live = client.post(
            "/predict-headline",
            json={
                "ticker": "AAPL",
                "trade_date": "2026-12-11",
                "open_price": 176.5,
                "high_price": 177.2,
                "low_price": 164.1,
                "close_price": 165.4,
                "volume": 92500000,
                "headline": "Apple slashes quarterly revenue outlook amid severe supply chain shock.",
            },
        )
        assert r_live.status_code == 200
        live = r_live.json()
        assert 0.0 <= live["spike_probability"] <= 1.0
        assert len(live["top_shap_drivers"]) == 3

        csv_bytes = (
            b"ticker,trade_date,open_price,high_price,low_price,close_price,volume,headline\n"
            b"MSFT,2026-12-11,412.0,418.4,410.8,417.9,28400000,Microsoft beats cloud revenue estimates.\n"
        )
        r_batch = client.post(
            "/predict-batch",
            files={"file": ("batch.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert r_batch.status_code == 200
        batch = r_batch.json()
        assert batch["total_rows"] == 1

    # Clean up synthetic test rows from MySQL if running against live DB
    if os.getenv("KEEP_TEST_DB_ROWS", "0") != "1":
        try:
            eng = get_engine(include_db=True)
            with eng.begin() as conn:
                conn.execute(text("DELETE FROM volatility_forecasts WHERE trade_date = '2026-12-11'"))
                conn.execute(text("DELETE FROM news_headlines WHERE trade_date = '2026-12-11'"))
                conn.execute(text("DELETE FROM stock_prices WHERE trade_date = '2026-12-11'"))
            eng.dispose()
        except Exception:
            pass
