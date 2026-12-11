"""Strict Pydantic v2 schemas for NewsPulse AI FastAPI endpoints."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RiskTier = Literal["LOW", "MODERATE", "HIGH", "EXTREME"]


class ShapDriver(BaseModel):
    """Individual SHAP feature contribution entry."""

    feature: str
    value: float
    shap_value: float
    impact: Literal["increases_risk", "decreases_risk"]


class MarketHeadlineRequest(BaseModel):
    """Live market shock scoring payload."""

    model_config = ConfigDict(str_strip_whitespace=True)

    ticker: str = Field(..., min_length=1, max_length=16, examples=["AAPL"])
    headline: str = Field(..., min_length=3, max_length=2000)
    open_price: float = Field(..., gt=0)
    high_price: float = Field(..., gt=0)
    low_price: float = Field(..., gt=0)
    close_price: float = Field(..., gt=0)
    volume: int = Field(..., ge=0)
    trade_date: Optional[date] = Field(default=None)

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned:
            raise ValueError("Ticker symbol cannot be empty.")
        return cleaned

    @model_validator(mode="after")
    def validate_price_bounds(self) -> "MarketHeadlineRequest":
        if self.high_price < self.low_price:
            raise ValueError("high_price must be greater than or equal to low_price.")
        return self


class VolatilityPredictionResponse(BaseModel):
    """Real-time volatility prediction response with SHAP and optional GenAI briefing."""

    ticker: str
    trade_date: str
    headline: str
    spike_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_spike: int = Field(..., ge=0, le=1)
    risk_tier: RiskTier
    finbert_neg_prob: float = Field(..., ge=0.0, le=1.0)
    finbert_pos_prob: float = Field(..., ge=0.0, le=1.0)
    finbert_neu_prob: float = Field(..., ge=0.0, le=1.0)
    net_sentiment: float = Field(..., ge=-1.0, le=1.0)
    lda_topic: int
    lda_topic_label: str
    lstm_volatility_signal: float = Field(..., ge=0.0, le=1.0)
    daily_return_pct: float
    intraday_spread_pct: float
    rolling_vol_7d: float
    volume_ratio: float
    top_shap_drivers: List[ShapDriver]
    genai_risk_briefing: Optional[str] = None
    logged_to_mysql: bool = True


class BatchRowPrediction(BaseModel):
    """Per-row prediction returned inside BatchResponse."""

    ticker: str
    trade_date: str
    headline: str
    spike_probability: float
    predicted_spike: int
    risk_tier: RiskTier
    finbert_neg_prob: float
    finbert_pos_prob: float
    net_sentiment: float
    lda_topic: int
    lda_topic_label: str
    lstm_volatility_signal: float
    intraday_spread_pct: float
    rolling_vol_7d: float
    top_shap_drivers: List[ShapDriver]
    genai_risk_briefing: Optional[str] = None


class BatchResponse(BaseModel):
    """Batch CSV scoring response."""

    total_rows: int
    upserted_to_mysql: int
    risk_tier_breakdown: Dict[str, int]
    predictions: List[BatchRowPrediction]


class RecentAlertItem(BaseModel):
    """Recent HIGH or EXTREME alert fetched from MySQL volatility_forecasts."""

    ticker: str
    trade_date: str
    headline: Optional[str] = None
    spike_probability: float
    risk_tier: str
    net_sentiment: float
    lstm_volatility_signal: float
    intraday_spread_pct: Optional[float] = None
    top_shap_drivers: List[Dict[str, Any]]
    genai_risk_briefing: Optional[str] = None


class MetricsResponse(BaseModel):
    """Model evaluation, SHAP importance, recent MySQL alerts, and portfolio KPIs."""

    primary_model: str
    models: Dict[str, Any]
    global_shap_importance: List[Dict[str, Any]]
    dataset_summary: Dict[str, Any]
    recent_alerts: List[RecentAlertItem]
    portfolio_kpis: Dict[str, Any]
