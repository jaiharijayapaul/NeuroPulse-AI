"""Plain-English Market Risk Summary Generator using Google Gemini 2.5 Flash."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL_NAME, get_logger

logger = get_logger(__name__)


def _format_shap_summary(top_shap_drivers: List[Dict[str, Any]]) -> str:
    """Format top 3 SHAP feature drivers into plain, easy-to-read English."""
    parts = []
    for drv in top_shap_drivers[:3]:
        direction = "increases risk" if drv.get("shap_value", 0.0) >= 0 else "lowers risk"
        parts.append(
            f"{drv.get('feature')}={drv.get('value')} (impact {drv.get('shap_value'):+.4f}, {direction})"
        )
    return "; ".join(parts) if parts else "N/A"


def _deterministic_fallback_briefing(
    ticker: str,
    trade_date: str,
    risk_tier: str,
    spike_probability: float,
    headline: str,
    finbert_neg_prob: float,
    finbert_pos_prob: float,
    net_sentiment: float,
    lstm_volatility_signal: float,
    top_shap_drivers: List[Dict[str, Any]],
    reason: str,
) -> str:
    """Create a clear 4-bullet summary when the live Gemini API is unavailable."""
    shap_text = _format_shap_summary(top_shap_drivers)
    sentiment_bias = (
        "negative / worried"
        if net_sentiment < -0.15
        else ("positive / upbeat" if net_sentiment > 0.15 else "mixed / neutral")
    )
    return (
        f"- **What Happened ({ticker} | {trade_date}):** Risk level is **{risk_tier}** "
        f"with a **{spike_probability:.1%}** chance of a big price swing tomorrow, linked to: "
        f"\"{headline[:180]}\".\n"
        f"- **Top Reasons Behind the Score (SHAP):** The main signals driving this prediction are {shap_text}.\n"
        f"- **News Mood & 10-Day Price Trend:** FinBERT reads the headline mood as {sentiment_bias} "
        f"(Negative={finbert_neg_prob:.2f}, Positive={finbert_pos_prob:.2f}, Net Mood={net_sentiment:+.2f}), "
        f"while the 10-day LSTM price trend model signals {lstm_volatility_signal:.2f}.\n"
        f"- **Practical Risk Takeaway:** Watch {ticker} closely at the next market open, avoid oversized "
        f"positions, and use tighter safety limits until price swings calm down *({reason})*."
    )


def generate_risk_briefing(
    ticker: str,
    trade_date: str,
    risk_tier: str,
    spike_probability: float,
    headline: str,
    finbert_neg_prob: float,
    finbert_pos_prob: float,
    net_sentiment: float,
    lstm_volatility_signal: float,
    top_shap_drivers: List[Dict[str, Any]],
) -> Optional[str]:
    """Generate a simple 4-bullet risk summary ONLY for HIGH and EXTREME alerts."""
    tier_upper = str(risk_tier).upper()
    if tier_upper not in {"HIGH", "EXTREME"}:
        return None

    if not GEMINI_API_KEY:
        return _deterministic_fallback_briefing(
            ticker=ticker,
            trade_date=trade_date,
            risk_tier=tier_upper,
            spike_probability=spike_probability,
            headline=headline,
            finbert_neg_prob=finbert_neg_prob,
            finbert_pos_prob=finbert_pos_prob,
            net_sentiment=net_sentiment,
            lstm_volatility_signal=lstm_volatility_signal,
            top_shap_drivers=top_shap_drivers,
            reason="Offline summary active — add GEMINI_API_KEY in .env for live Gemini AI writing",
        )

    shap_text = _format_shap_summary(top_shap_drivers)
    prompt = f"""You are a helpful financial AI assistant explaining stock risk to students and everyday investors.
Write a short, plain-English risk summary using simple, clear everyday words (avoid complex Wall Street jargon).

STRICT FORMAT:
- Output EXACTLY 4 short bullet points using markdown (`- **Heading:** ...`).
- Do not add any intro or closing text.
- Include the exact numbers given below.

DATA TO EXPLAIN:
- Stock & Date: {ticker} ({trade_date})
- Risk Level: {tier_upper}
- Chance of a Big Price Swing Tomorrow: {spike_probability:.4f} ({spike_probability:.1%})
- News Headline: "{headline}"
- FinBERT News Mood: Negative={finbert_neg_prob:.4f}, Positive={finbert_pos_prob:.4f}, Net Mood={net_sentiment:+.4f}
- 10-Day LSTM Trend Signal: {lstm_volatility_signal:.4f}
- Top 3 SHAP Reasons: {shap_text}

USE THESE 4 HEADINGS:
1. **What Happened & Risk Level**
2. **Top Reasons Behind This Score**
3. **News Mood & Recent Price Trend**
4. **Simple Risk Takeaway**"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=450,
            ),
        )
        text_out = (response.text or "").strip()
        if text_out:
            return text_out
        raise ValueError("Empty response returned by Gemini API.")
    except Exception as exc:
        logger.warning("Gemini API call failed for %s (%s): %s", ticker, trade_date, exc)
        return _deterministic_fallback_briefing(
            ticker=ticker,
            trade_date=trade_date,
            risk_tier=tier_upper,
            spike_probability=spike_probability,
            headline=headline,
            finbert_neg_prob=finbert_neg_prob,
            finbert_pos_prob=finbert_pos_prob,
            net_sentiment=net_sentiment,
            lstm_volatility_signal=lstm_volatility_signal,
            top_shap_drivers=top_shap_drivers,
            reason="Offline summary fallback",
        )
