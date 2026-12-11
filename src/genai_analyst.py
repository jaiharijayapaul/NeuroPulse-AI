"""Generative AI Institutional Market Risk Briefing Engine via Google Gemini 2.5 Flash."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL_NAME, get_logger

logger = get_logger(__name__)


def _format_shap_summary(top_shap_drivers: List[Dict[str, Any]]) -> str:
    """Format top 3 SHAP feature drivers into readable quantitative context."""
    parts = []
    for drv in top_shap_drivers[:3]:
        direction = "elevates risk" if drv.get("shap_value", 0.0) >= 0 else "tempers risk"
        parts.append(
            f"{drv.get('feature')}={drv.get('value')} (SHAP {drv.get('shap_value'):+.4f}, {direction})"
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
    """Provide structured 4-bullet institutional risk briefing when Gemini API is unavailable."""
    shap_text = _format_shap_summary(top_shap_drivers)
    sentiment_bias = (
        "bearish/negative"
        if net_sentiment < -0.15
        else ("bullish/positive" if net_sentiment > 0.15 else "mixed/neutral")
    )
    return (
        f"- **Volatility Regime & Catalyst ({ticker} | {trade_date}):** Classified as **{risk_tier}** "
        f"risk with a **{spike_probability:.1%}** next-day volatility spike probability triggered by: "
        f"\"{headline[:180]}\".\n"
        f"- **Quantitative SHAP Attribution:** Primary model drivers are {shap_text}.\n"
        f"- **NLP & Deep Sequence Synthesis:** FinBERT registers {sentiment_bias} tone "
        f"(Neg={finbert_neg_prob:.2f}, Pos={finbert_pos_prob:.2f}, Net={net_sentiment:+.2f}) "
        f"paired with a 10-day PyTorch LSTM sequence signal of {lstm_volatility_signal:.2f}.\n"
        f"- **Desk Risk & Hedging Posture:** Tighten intraday VaR limits on {ticker}, widen stop-loss "
        f"buffers, and evaluate short-dated straddle/collar protection ahead of next-session open "
        f"*({reason})*."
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
    """Generate a 4-bullet institutional briefing ONLY for HIGH and EXTREME alerts."""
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
            reason="Quantitative fallback active — configure GEMINI_API_KEY in .env for live Gemini synthesis",
        )

    shap_text = _format_shap_summary(top_shap_drivers)
    prompt = f"""You are a Senior Quantitative Risk Strategist at an institutional multi-strategy hedge fund.
Provide an executive Market Risk & Volatility Briefing for the following live alert.

STRICT OUTPUT FORMAT:
- Output EXACTLY 4 concise, data-driven bullet points using markdown (`- **Heading:** ...`).
- Do not include any preamble or closing disclaimer.
- Use the exact figures below.

ALERT TELEMETRY:
- Ticker & Session Date: {ticker} ({trade_date})
- Volatility Risk Tier: {tier_upper}
- Predicted Volatility Spike Probability: {spike_probability:.4f} ({spike_probability:.1%})
- Breaking Headline: "{headline}"
- FinBERT Sentiment: Negative={finbert_neg_prob:.4f}, Positive={finbert_pos_prob:.4f}, Net Polarity={net_sentiment:+.4f}
- PyTorch 10-Day LSTM Volatility Signal: {lstm_volatility_signal:.4f}
- Top 3 SHAP Feature Drivers: {shap_text}

REQUIRED 4 BULLETS:
1. **Catalyst & Regime Assessment**
2. **SHAP Quantitative Driver Attribution**
3. **FinBERT NLP & LSTM Sequence Alignment**
4. **Institutional Desk Action & Hedging Posture**"""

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
        logger.warning("Gemini API invocation failed for %s (%s): %s", ticker, trade_date, exc)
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
            reason="Gemini API fallback",
        )
