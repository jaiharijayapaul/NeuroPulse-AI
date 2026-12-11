"""NewsPulse AI: 4-Tab Streamlit Executive Market Sentiment & Volatility Forecaster."""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_POWERBI_EMBED_URL = os.getenv("POWERBI_EMBED_URL", "").strip()

RISK_COLORS = {
    "LOW": "#10b981",
    "MODERATE": "#f59e0b",
    "HIGH": "#f97316",
    "EXTREME": "#ef4444",
}

PRESET_SCENARIOS = {
    "Custom Input": None,
    "AAPL — Severe Guidance Cut & Antitrust Shock": {
        "ticker": "AAPL",
        "open_price": 176.50,
        "high_price": 177.20,
        "low_price": 164.10,
        "close_price": 165.40,
        "volume": 92500000,
        "headline": (
            "Apple slashes quarterly revenue outlook amid antitrust fine warning and steep "
            "iPhone supply chain disruptions across Asian manufacturing hubs."
        ),
    },
    "MSFT — Cloud & AI Earnings Beat": {
        "ticker": "MSFT",
        "open_price": 412.00,
        "high_price": 418.40,
        "low_price": 410.80,
        "close_price": 417.90,
        "volume": 28400000,
        "headline": (
            "Microsoft reports record Azure cloud revenue growth of 31%, beating Wall Street "
            "EPS estimates and raising full-year operating margin guidance."
        ),
    },
    "JPM — Credit Loss Provision Spike": {
        "ticker": "JPM",
        "open_price": 195.00,
        "high_price": 196.10,
        "low_price": 182.30,
        "close_price": 183.75,
        "volume": 41200000,
        "headline": (
            "JPMorgan warns of surging commercial real estate defaults and doubles loan loss "
            "reserves following unexpected Federal Reserve stress test warning."
        ),
    },
}

st.set_page_config(
    page_title="NewsPulse AI | Market Sentiment & Volatility Forecaster",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: #ffffff;
        letter-spacing: 0.04em;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _check_api_health(base_url: str) -> Dict[str, Any]:
    try:
        resp = requests.get(f"{base_url}/health", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {"status": "unreachable", "models_loaded": False, "mysql_connected": False}


def _fetch_metrics(base_url: str) -> Dict[str, Any] | None:
    try:
        resp = requests.get(f"{base_url}/metrics", timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def _risk_badge_html(risk_tier: str) -> str:
    color = RISK_COLORS.get(risk_tier.upper(), "#64748b")
    return f'<span class="risk-badge" style="background-color:{color};">{risk_tier.upper()}</span>'


def _render_shap_chart(drivers: List[Dict[str, Any]]) -> go.Figure:
    """Create horizontal bar chart of Top 3 SHAP feature attributions."""
    df_drv = pd.DataFrame(drivers).iloc[::-1]
    colors = [
        "#ef4444" if val >= 0 else "#10b981" for val in df_drv["shap_value"].tolist()
    ]
    labels = [
        f"{row['feature']} (val={row['value']})" for _, row in df_drv.iterrows()
    ]
    fig = go.Figure(
        go.Bar(
            x=df_drv["shap_value"],
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in df_drv["shap_value"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Top 3 SHAP Volatility Drivers (Log-Odds Contribution)",
        xaxis_title="SHAP Impact (+ Increases Spike Risk / - Reduces Risk)",
        yaxis_title="",
        height=300,
        margin=dict(l=20, r=40, t=45, b=35),
        template="plotly_dark",
    )
    return fig


def _render_confusion_matrix(cm: List[List[int]], model_name: str) -> go.Figure:
    """Render annotated confusion matrix heatmap."""
    z = cm
    x_labels = ["Pred: Normal (0)", "Pred: Vol Spike (1)"]
    y_labels = ["Actual: Normal (0)", "Actual: Vol Spike (1)"]
    fig = px.imshow(
        z,
        x=x_labels,
        y=y_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title=f"{model_name} Chronological Test Confusion Matrix",
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=30), template="plotly_dark")
    return fig


def _render_global_shap_chart(global_shap: List[Dict[str, Any]]) -> go.Figure:
    """Render global mean(|SHAP|) importance chart."""
    df_g = pd.DataFrame(global_shap).head(12).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=df_g["mean_abs_shap"],
            y=df_g["feature"],
            orientation="h",
            marker_color="#38bdf8",
            text=[f"{v:.4f}" for v in df_g["mean_abs_shap"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Global SHAP Feature Importance (Mean |SHAP Value|)",
        xaxis_title="Mean |SHAP|",
        yaxis_title="",
        height=380,
        margin=dict(l=20, r=45, t=50, b=30),
        template="plotly_dark",
    )
    return fig


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("📈 NewsPulse AI")
    st.caption("Market Sentiment & Volatility Forecaster")
    api_base_url = st.text_input("FastAPI Endpoint", value=DEFAULT_API_BASE_URL).rstrip("/")
    health = _check_api_health(api_base_url)

    if health.get("status") == "ok":
        st.success("API Online & Artifacts Ready")
    else:
        st.error("FastAPI Offline — start `uvicorn api.main:app`")

    st.caption(
        f"MySQL Connected: {'✅ Yes' if health.get('mysql_connected') else '❌ No'}"
    )
    st.divider()
    st.subheader("Volatility Risk Tiers")
    st.markdown(
        """
        - 🟢 **LOW**: `< 0.30`
        - 🟡 **MODERATE**: `0.30 – 0.59`
        - 🟠 **HIGH**: `0.60 – 0.79` *(Triggers GenAI)*
        - 🔴 **EXTREME**: `>= 0.80` *(Triggers GenAI)*
        """
    )
    st.divider()
    st.caption(
        "Stack: MySQL 8.0 · TF-IDF/LDA · ProsusAI/finbert · PyTorch LSTM · "
        "XGBoost/LightGBM · SHAP · Gemini 2.5 Flash · FastAPI · Power BI"
    )

st.title("NewsPulse AI: Institutional Market Sentiment & Volatility Forecaster")
st.caption(
    "Multi-modal NLP + Deep Sequence + Gradient Boosted Risk Forecasting with SHAP Attribution & Gemini 2.5 Flash Briefings"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "⚡ Live Market Shock Simulator",
        "📂 Batch News & Ticker Scoring",
        "📊 Model Performance & Explainability",
        "🏛️ Executive Power BI Command Center",
    ]
)


# ---------------- TAB 1: Live Market Shock Simulator ----------------
with tab1:
    st.subheader("Real-Time Breaking Headline & Market Microstructure Simulator")
    selected_preset = st.selectbox(
        "Load Preset Market Shock Scenario",
        options=list(PRESET_SCENARIOS.keys()),
        index=1,
    )
    preset_vals = PRESET_SCENARIOS[selected_preset] or {
        "ticker": "AAPL",
        "open_price": 175.0,
        "high_price": 178.0,
        "low_price": 172.5,
        "close_price": 174.0,
        "volume": 55000000,
        "headline": "Apple reports mixed quarterly shipments amid supply chain volatility.",
    }

    with st.form("live_shock_form"):
        c1, c2, c3, c4 = st.columns(4)
        ticker_in = c1.text_input("Stock Ticker", value=preset_vals["ticker"], max_chars=16)
        trade_date_in = c2.date_input("Session Date", value=date.today())
        open_in = c3.number_input("Open Price ($)", min_value=0.01, value=float(preset_vals["open_price"]), step=0.5)
        close_in = c4.number_input("Close Price ($)", min_value=0.01, value=float(preset_vals["close_price"]), step=0.5)

        c5, c6, c7 = st.columns(3)
        high_in = c5.number_input("High Price ($)", min_value=0.01, value=float(preset_vals["high_price"]), step=0.5)
        low_in = c6.number_input("Low Price ($)", min_value=0.01, value=float(preset_vals["low_price"]), step=0.5)
        vol_in = c7.number_input("Volume", min_value=0, value=int(preset_vals["volume"]), step=500000)

        headline_in = st.text_area(
            "Breaking Financial News Headline",
            value=preset_vals["headline"],
            height=90,
        )
        submitted = st.form_submit_button("Analyze Market Shock", type="primary")

    if submitted:
        if high_in < low_in:
            st.error("Validation error: High Price must be greater than or equal to Low Price.")
        elif len(headline_in.strip()) < 3:
            st.error("Please enter a valid financial headline (at least 3 characters).")
        else:
            payload = {
                "ticker": ticker_in.strip().upper(),
                "trade_date": trade_date_in.strftime("%Y-%m-%d"),
                "open_price": float(open_in),
                "high_price": float(high_in),
                "low_price": float(low_in),
                "close_price": float(close_in),
                "volume": int(vol_in),
                "headline": headline_in.strip(),
            }
            with st.spinner("Running FinBERT + 10-Day PyTorch LSTM + XGBoost + SHAP + Gemini..."):
                try:
                    resp = requests.post(
                        f"{api_base_url}/predict-headline", json=payload, timeout=45
                    )
                    if resp.status_code != 200:
                        st.error(f"API Error ({resp.status_code}): {resp.text}")
                    else:
                        res = resp.json()
                        st.session_state["last_live_prediction"] = res
                except Exception as exc:
                    st.error(f"Could not reach FastAPI server: {exc}")

    if "last_live_prediction" in st.session_state:
        res = st.session_state["last_live_prediction"]
        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Volatility Spike Probability",
            f"{res['spike_probability']:.1%}",
            delta="Spike Alert" if res["predicted_spike"] == 1 else "Normal Regime",
            delta_color="inverse" if res["predicted_spike"] == 1 else "normal",
        )
        k2.metric(
            "FinBERT Net Sentiment",
            f"{res['net_sentiment']:+.3f}",
            delta=f"Pos {res['finbert_pos_prob']:.2f} | Neg {res['finbert_neg_prob']:.2f}",
        )
        k3.metric(
            "LSTM Sequence Signal",
            f"{res['lstm_volatility_signal']:.3f}",
            delta=f"7D Vol: {res['rolling_vol_7d']:.2f}%",
        )
        with k4:
            st.markdown("**Volatility Risk Tier**")
            st.markdown(_risk_badge_html(res["risk_tier"]), unsafe_allow_html=True)
            st.caption(res["lda_topic_label"])

        left_col, right_col = st.columns([1.15, 1.0])
        with left_col:
            fig_shap = _render_shap_chart(res["top_shap_drivers"])
            st.plotly_chart(fig_shap, width="stretch")

        with right_col:
            st.markdown("### Institutional GenAI Market Risk Briefing")
            if res["risk_tier"] in ("HIGH", "EXTREME") and res.get("genai_risk_briefing"):
                st.warning(res["genai_risk_briefing"])
            else:
                st.info(
                    f"Risk tier is **{res['risk_tier']}** (`{res['spike_probability']:.1%}`). "
                    "Gemini 2.5 Flash executive briefings are generated strictly for **HIGH** "
                    "(`>= 60%`) and **EXTREME** (`>= 80%`) volatility alerts."
                )

        m1, m2, m3, m4 = st.columns(4)
        m1.caption(f"Daily Return: `{res['daily_return_pct']:+.2f}%`")
        m2.caption(f"Intraday Spread: `{res['intraday_spread_pct']:.2f}%`")
        m3.caption(f"Volume Ratio (vs 7D): `{res['volume_ratio']:.2f}x`")
        m4.caption(f"Logged to MySQL: `{'Yes' if res['logged_to_mysql'] else 'No'}`")


# ---------------- TAB 2: Batch News & Ticker Scoring ----------------
with tab2:
    st.subheader("Batch Headline & Portfolio Risk Scoring")
    sample_csv = (
        "ticker,trade_date,open_price,high_price,low_price,close_price,volume,headline\n"
        "AAPL,2026-12-11,176.5,177.2,164.1,165.4,92500000,Apple cuts quarterly shipment forecast on severe component shortage.\n"
        "MSFT,2026-12-11,412.0,418.4,410.8,417.9,28400000,Microsoft beats cloud revenue expectations as enterprise AI adoption surges.\n"
        "BAC,2026-12-11,36.8,37.1,34.2,34.5,84000000,Bank of America faces sharper net interest margin compression amid treasury yield swing.\n"
        "INTC,2026-12-11,24.2,24.5,22.1,22.4,61000000,Intel delays foundry milestone and revises Q4 gross margin lower.\n"
    )
    st.download_button(
        label="Download Sample Batch CSV Template",
        data=sample_csv,
        file_name="newspulse_batch_sample.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload CSV (`ticker`/`Name`, `headline`/`Sentence`, optional `trade_date` & OHLCV)",
        type=["csv"],
    )
    if uploaded_file is not None and st.button("Score Batch & Upsert to MySQL", type="primary"):
        with st.spinner("Scoring batch headlines via FastAPI..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
                resp = requests.post(f"{api_base_url}/predict-batch", files=files, timeout=120)
                if resp.status_code != 200:
                    st.error(f"Batch API Error ({resp.status_code}): {resp.text}")
                else:
                    st.session_state["batch_result"] = resp.json()
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")

    if "batch_result" in st.session_state:
        b_res = st.session_state["batch_result"]
        bk = b_res["risk_tier_breakdown"]
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Total Rows Scored", b_res["total_rows"])
        b2.metric("Upserted to MySQL", b_res["upserted_to_mysql"])
        b3.metric("HIGH Risk Alerts", bk.get("HIGH", 0))
        b4.metric("EXTREME Risk Alerts", bk.get("EXTREME", 0))

        batch_df = pd.DataFrame(b_res["predictions"])
        if not batch_df.empty:
            batch_df["top_driver"] = batch_df["top_shap_drivers"].apply(
                lambda d: f"{d[0]['feature']} ({d[0]['shap_value']:+.3f})" if d else ""
            )

            f1, f2, f3 = st.columns(3)
            tier_filter = f1.multiselect(
                "Filter Risk Tier",
                options=["LOW", "MODERATE", "HIGH", "EXTREME"],
                default=["LOW", "MODERATE", "HIGH", "EXTREME"],
            )
            ticker_filter = f2.multiselect(
                "Filter Tickers",
                options=sorted(batch_df["ticker"].unique().tolist()),
                default=sorted(batch_df["ticker"].unique().tolist()),
            )
            min_prob = f3.slider("Min Spike Probability", 0.0, 1.0, 0.0, 0.05)

            filtered_df = batch_df[
                batch_df["risk_tier"].isin(tier_filter)
                & batch_df["ticker"].isin(ticker_filter)
                & (batch_df["spike_probability"] >= min_prob)
            ].copy()

            display_cols = [
                "ticker",
                "trade_date",
                "risk_tier",
                "spike_probability",
                "net_sentiment",
                "lstm_volatility_signal",
                "intraday_spread_pct",
                "top_driver",
                "headline",
                "genai_risk_briefing",
            ]
            st.dataframe(
                filtered_df[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "spike_probability": st.column_config.ProgressColumn(
                        "Spike Prob", min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                    "net_sentiment": st.column_config.NumberColumn("FinBERT Net", format="%+.3f"),
                    "lstm_volatility_signal": st.column_config.NumberColumn("LSTM Signal", format="%.3f"),
                    "intraday_spread_pct": st.column_config.NumberColumn("Spread %", format="%.2f%%"),
                },
            )
            st.download_button(
                "Export Filtered Predictions CSV",
                data=filtered_df.to_csv(index=False),
                file_name="newspulse_batch_predictions.csv",
                mime="text/csv",
            )


# ---------------- TAB 3: Model Performance & Explainability ----------------
with tab3:
    st.subheader("Out-of-Sample Quantitative Evaluation & SHAP Attribution")
    if st.button("Refresh Model Metrics & MySQL Alerts"):
        st.session_state["metrics_cache"] = _fetch_metrics(api_base_url)

    metrics_data = st.session_state.get("metrics_cache") or _fetch_metrics(api_base_url)
    if metrics_data is None:
        st.warning("Unable to load `/metrics` from FastAPI. Ensure FastAPI is running and pipeline artifacts exist.")
    else:
        st.session_state["metrics_cache"] = metrics_data
        models_dict = metrics_data.get("models", {})
        primary = metrics_data.get("primary_model", "XGBoost")
        p_metrics = models_dict.get(primary, {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{primary} ROC-AUC", f"{p_metrics.get('roc_auc', 0.0):.4f}")
        m2.metric(f"{primary} PR-AUC", f"{p_metrics.get('pr_auc', 0.0):.4f}")
        m3.metric(f"{primary} F1-Score", f"{p_metrics.get('f1_score', 0.0):.4f}")
        m4.metric(f"{primary} Accuracy", f"{p_metrics.get('accuracy', 0.0):.4f}")

        comp_rows = []
        for m_name, m_vals in models_dict.items():
            comp_rows.append(
                {
                    "Model": m_vals.get("model", m_name),
                    "ROC-AUC": m_vals.get("roc_auc"),
                    "PR-AUC": m_vals.get("pr_auc"),
                    "F1-Score": m_vals.get("f1_score"),
                    "Precision": m_vals.get("precision"),
                    "Recall": m_vals.get("recall"),
                    "Accuracy": m_vals.get("accuracy"),
                    "Brier Score": m_vals.get("brier_score"),
                }
            )
        st.markdown("#### XGBoost (Calibrated vs scale_pos_weight) & LightGBM Test Comparison")
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            cm = p_metrics.get("confusion_matrix", [[0, 0], [0, 0]])
            st.plotly_chart(_render_confusion_matrix(cm, primary), width="stretch")
        with c_right:
            g_shap = metrics_data.get("global_shap_importance", [])
            if g_shap:
                st.plotly_chart(_render_global_shap_chart(g_shap), width="stretch")

        st.markdown("#### Recent `HIGH` & `EXTREME` Alerts Logged in MySQL")
        alerts = metrics_data.get("recent_alerts", [])
        if not alerts:
            st.info("No HIGH or EXTREME volatility alerts currently logged in MySQL.")
        else:
            for alert in alerts[:10]:
                label = (
                    f"[{alert['risk_tier']}] {alert['ticker']} | {alert['trade_date']} | "
                    f"Spike Prob: {alert['spike_probability']:.1%} | Net Sentiment: {alert['net_sentiment']:+.2f}"
                )
                with st.expander(label):
                    st.write(f"**Headline:** {alert.get('headline') or 'N/A'}")
                    st.write(
                        f"**Top SHAP Drivers:** `{json.dumps(alert.get('top_shap_drivers', []))}`"
                    )
                    if alert.get("genai_risk_briefing"):
                        st.markdown(alert["genai_risk_briefing"])


# ---------------- TAB 4: Executive Power BI Command Center ----------------
with tab4:
    st.subheader("Executive Power BI Command Center")
    with st.expander("Power BI Embed Configuration"):
        custom_embed_url = st.text_input(
            "Power BI Embed URL (optional override of .env POWERBI_EMBED_URL)",
            value=DEFAULT_POWERBI_EMBED_URL,
            placeholder="https://app.powerbi.com/view?r=...",
        ).strip()

    if custom_embed_url:
        st.caption("Rendering live Power BI Workspace Embed via `st.components.v1.iframe`")
        components.iframe(src=custom_embed_url, height=760, scrolling=True)
    else:
        st.info(
            "`POWERBI_EMBED_URL` is not configured in `.env`. Showing live MySQL Portfolio KPI "
            "Command Center fallback metrics (connect Power BI Desktop to `newspulse_db` using "
            "`powerbi/dax_measures.txt`)."
        )

    metrics_data = st.session_state.get("metrics_cache") or _fetch_metrics(api_base_url)
    if metrics_data and metrics_data.get("portfolio_kpis"):
        kpis = metrics_data["portfolio_kpis"]
        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "High-Volatility Alert Rate",
            f"{kpis.get('high_volatility_alert_rate', 0.0):.2%}",
            delta=f"{kpis.get('total_forecasts', 0)} Total Forecasts",
        )
        p2.metric(
            "Avg Sentiment Polarity",
            f"{kpis.get('avg_net_sentiment', 0.0):+.4f}",
            delta="FinBERT Net Index",
        )
        p3.metric(
            "Extreme Risk Ticker Count",
            f"{kpis.get('extreme_risk_ticker_count', 0)}",
            delta="Distinct Tickers >= 0.80",
        )
        p4.metric(
            "Avg Intraday Spread %",
            f"{kpis.get('avg_intraday_spread_pct', 0.0):.2f}%",
            delta="Portfolio High-Low Range",
        )

        top_tickers = kpis.get("top_volatile_tickers", [])
        if top_tickers:
            top_df = pd.DataFrame(top_tickers)
            c_bar, c_tbl = st.columns([1.2, 1.0])
            with c_bar:
                fig_top = px.bar(
                    top_df,
                    x="ticker",
                    y="avg_spike_prob",
                    color="avg_sentiment",
                    color_continuous_scale="RdYlGn",
                    title="Top 10 Most Volatile Tickers (Avg Spike Probability vs Sentiment)",
                )
                fig_top.update_layout(height=360, template="plotly_dark")
                st.plotly_chart(fig_top, width="stretch")
            with c_tbl:
                st.markdown("#### Portfolio Ticker Risk Leaderboard")
                st.dataframe(
                    top_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "avg_spike_prob": st.column_config.ProgressColumn(
                            "Avg Spike Prob", min_value=0.0, max_value=1.0, format="%.3f"
                        ),
                        "avg_sentiment": st.column_config.NumberColumn("Avg Sentiment", format="%+.3f"),
                    },
                )
    else:
        st.warning("Portfolio KPIs unavailable until FastAPI `/metrics` responds.")
