"""NewsPulse AI: 4-Tab Streamlit Web App in Simple, Everyday English."""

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
    "Custom Input (Type Your Own)": None,
    "AAPL — Big Sales Warning & Supply Trouble": {
        "ticker": "AAPL",
        "open_price": 176.50,
        "high_price": 177.20,
        "low_price": 164.10,
        "close_price": 165.40,
        "volume": 92500000,
        "headline": (
            "Apple lowers its sales forecast after facing antitrust warnings and heavy "
            "iPhone factory delays across Asia."
        ),
    },
    "MSFT — Strong Cloud & AI Profit Beat": {
        "ticker": "MSFT",
        "open_price": 412.00,
        "high_price": 418.40,
        "low_price": 410.80,
        "close_price": 417.90,
        "volume": 28400000,
        "headline": (
            "Microsoft posts 31% growth in Azure cloud sales, beating profit forecasts "
            "and raising its full-year outlook."
        ),
    },
    "JPM — Higher Loan Loss Warning": {
        "ticker": "JPM",
        "open_price": 195.00,
        "high_price": 196.10,
        "low_price": 182.30,
        "close_price": 183.75,
        "volume": 41200000,
        "headline": (
            "JPMorgan warns of rising property loan defaults and doubles emergency cash "
            "reserves after a tough bank stress test."
        ),
    },
}

st.set_page_config(
    page_title="NewsPulse AI | Stock News & Price Risk Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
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
    .about-box {
        background: rgba(16, 185, 129, 0.08);
        border-left: 4px solid #10b981;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.85rem;
        font-size: 0.93rem;
        line-height: 1.5;
    }
    .guide-box {
        background: rgba(56, 189, 248, 0.08);
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 1rem;
        font-size: 0.92rem;
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_tab_guide(purpose: str, what_it_tells: str, how_it_works: str) -> None:
    """Display a small, easy-to-read box explaining each tab's purpose, output, and workflow."""
    st.markdown(
        f"""
        <div class="guide-box">
            <strong>📌 Purpose of this tab:</strong> {purpose}<br/>
            <strong>💡 What it tells you:</strong> {what_it_tells}<br/>
            <strong>⚙️ How it works:</strong> {how_it_works}
        </div>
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
    """Create horizontal bar chart of the Top 3 reasons behind a risk score."""
    df_drv = pd.DataFrame(drivers).iloc[::-1]
    colors = [
        "#ef4444" if val >= 0 else "#10b981" for val in df_drv["shap_value"].tolist()
    ]
    labels = [
        f"{row['feature']} (value={row['value']})" for _, row in df_drv.iterrows()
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
        title="Top 3 Reasons Behind This Risk Score (SHAP)",
        xaxis_title="Impact on Risk (Red = Pushes Risk Up | Green = Pulls Risk Down)",
        yaxis_title="",
        height=300,
        margin=dict(l=20, r=40, t=45, b=35),
        template="plotly_dark",
    )
    return fig


def _render_confusion_matrix(cm: List[List[int]], model_name: str) -> go.Figure:
    """Render confusion matrix heatmap showing right vs wrong guesses."""
    x_labels = ["AI Said: Normal Day (0)", "AI Said: Big Swing (1)"]
    y_labels = ["Real Result: Normal Day (0)", "Real Result: Big Swing (1)"]
    fig = px.imshow(
        cm,
        x=x_labels,
        y=y_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title=f"{model_name} — How Often Was the AI Right vs. Wrong?",
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=30), template="plotly_dark")
    return fig


def _render_global_shap_chart(global_shap: List[Dict[str, Any]]) -> go.Figure:
    """Render chart showing which features matter most overall."""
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
        title="Which Signals Matter Most Overall? (Global SHAP)",
        xaxis_title="Average Impact on Prediction",
        yaxis_title="",
        height=380,
        margin=dict(l=20, r=45, t=50, b=30),
        template="plotly_dark",
    )
    return fig


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("📈 NewsPulse AI")
    st.caption("Stock News Mood & Price Risk Predictor")
    api_base_url = st.text_input("Backend API Address", value=DEFAULT_API_BASE_URL).rstrip("/")
    health = _check_api_health(api_base_url)

    if health.get("status") == "ok":
        st.success("AI Server Ready")
    else:
        st.error("Server Offline — run `uvicorn api.main:app`")

    st.caption(
        f"MySQL Database: {'✅ Connected' if health.get('mysql_connected') else '❌ Not Connected'}"
    )
    st.divider()
    st.subheader("What Each Risk Level Means")
    st.markdown(
        """
        - 🟢 **LOW** (`< 30%`): Calm day expected
        - 🟡 **MODERATE** (`30% – 59%`): Some price movement likely
        - 🟠 **HIGH** (`60% – 79%`): Big swing likely *(writes AI summary)*
        - 🔴 **EXTREME** (`>= 80%`): Very sharp swing alert *(writes AI summary)*
        """
    )
    st.divider()
    st.caption(
        "Powered by: MySQL · FinBERT News Reader · PyTorch LSTM · "
        "XGBoost & LightGBM · SHAP Explanations · Gemini AI · FastAPI · Power BI"
    )

st.title("NewsPulse AI: Stock News Sentiment & Price Risk Forecaster")
st.caption(
    "Check how breaking financial news and today's stock prices may trigger big price swings tomorrow."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📰 Check One Stock & News",
        "📄 Upload & Check a CSV File",
        "✅ AI Results & Past Warnings",
        "📊 Market Overview & Power BI",
    ]
)


# ---------------- TAB 1: Check One Stock & News ----------------
with tab1:
    st.markdown(
        """
        <div class="about-box">
            <strong>ℹ️ What This Project Is About (NewsPulse AI):</strong><br/>
            <strong>NewsPulse AI</strong> is an end-to-end AI project that helps investors and students spot
            risky stock days early. It combines <strong>5 years of S&amp;P 500 stock prices</strong> with
            <strong>financial news headlines</strong> to predict whether a stock will see a sudden price jump
            or drop on the next trading day. Behind the scenes, it uses <strong>FinBERT</strong> (to read news mood),
            a <strong>PyTorch LSTM</strong> neural network (to study 10-day price patterns), <strong>XGBoost</strong>
            (to calculate the final risk score), <strong>SHAP</strong> (to show the top 3 reasons why), and
            <strong>Google Gemini AI</strong> (to write a plain-English warning for high-risk days), while saving
            everything to <strong>MySQL</strong> and <strong>Power BI</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_tab_guide(
        purpose="Test a single stock and breaking news headline right now to check next-day price swing risk.",
        what_it_tells="Shows the chance of a big price swing, whether the news sounds positive or negative, the 10-day price trend score, the top 3 reasons behind the prediction, and an AI warning summary for HIGH or EXTREME risk.",
        how_it_works="Sends your stock numbers and headline to FastAPI -> FinBERT scores news mood -> PyTorch LSTM reads recent price patterns -> XGBoost predicts risk -> SHAP finds the top 3 drivers -> Gemini writes a 4-bullet summary if risk is HIGH/EXTREME and saves the result to MySQL.",
    )

    st.subheader("Test One Stock & Breaking Headline")
    selected_preset = st.selectbox(
        "Pick an Example Scenario (or type your own below)",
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
        "headline": "Apple sees mixed quarterly sales as factory delays continue.",
    }

    with st.form("live_shock_form"):
        c1, c2, c3, c4 = st.columns(4)
        ticker_in = c1.text_input("Stock Symbol (Ticker)", value=preset_vals["ticker"], max_chars=16)
        trade_date_in = c2.date_input("Trading Date", value=date.today())
        open_in = c3.number_input("Opening Price ($)", min_value=0.01, value=float(preset_vals["open_price"]), step=0.5)
        close_in = c4.number_input("Closing Price ($)", min_value=0.01, value=float(preset_vals["close_price"]), step=0.5)

        c5, c6, c7 = st.columns(3)
        high_in = c5.number_input("Day's Highest Price ($)", min_value=0.01, value=float(preset_vals["high_price"]), step=0.5)
        low_in = c6.number_input("Day's Lowest Price ($)", min_value=0.01, value=float(preset_vals["low_price"]), step=0.5)
        vol_in = c7.number_input("Shares Traded (Volume)", min_value=0, value=int(preset_vals["volume"]), step=500000)

        headline_in = st.text_area(
            "Breaking News Headline",
            value=preset_vals["headline"],
            height=90,
        )
        submitted = st.form_submit_button("Check Risk Now", type="primary")

    if submitted:
        if high_in < low_in:
            st.error("Day's Highest Price must be greater than or equal to Day's Lowest Price.")
        elif len(headline_in.strip()) < 3:
            st.error("Please enter a news headline (at least 3 characters).")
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
            with st.spinner("Reading headline, checking price patterns, and calculating risk..."):
                try:
                    resp = requests.post(
                        f"{api_base_url}/predict-headline", json=payload, timeout=45
                    )
                    if resp.status_code != 200:
                        st.error(f"Server Error ({resp.status_code}): {resp.text}")
                    else:
                        res = resp.json()
                        st.session_state["last_live_prediction"] = res
                except Exception as exc:
                    st.error(f"Could not connect to FastAPI server: {exc}")

    if "last_live_prediction" in st.session_state:
        res = st.session_state["last_live_prediction"]
        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Chance of Big Price Swing",
            f"{res['spike_probability']:.1%}",
            delta="Big Swing Expected" if res["predicted_spike"] == 1 else "Normal Day Expected",
            delta_color="inverse" if res["predicted_spike"] == 1 else "normal",
        )
        k2.metric(
            "News Mood Score (FinBERT)",
            f"{res['net_sentiment']:+.3f}",
            delta=f"Positive {res['finbert_pos_prob']:.2f} | Negative {res['finbert_neg_prob']:.2f}",
        )
        k3.metric(
            "10-Day Price Trend Score (LSTM)",
            f"{res['lstm_volatility_signal']:.3f}",
            delta=f"7-Day Price Swing: {res['rolling_vol_7d']:.2f}%",
        )
        with k4:
            st.markdown("**Overall Risk Level**")
            st.markdown(_risk_badge_html(res["risk_tier"]), unsafe_allow_html=True)
            st.caption(res["lda_topic_label"])

        left_col, right_col = st.columns([1.15, 1.0])
        with left_col:
            fig_shap = _render_shap_chart(res["top_shap_drivers"])
            st.plotly_chart(fig_shap, width="stretch")

        with right_col:
            st.markdown("### Plain-English AI Risk Summary")
            if res["risk_tier"] in ("HIGH", "EXTREME") and res.get("genai_risk_briefing"):
                st.warning(res["genai_risk_briefing"])
            else:
                st.info(
                    f"Risk level is **{res['risk_tier']}** (`{res['spike_probability']:.1%}`). "
                    "Gemini AI summaries are created only when risk reaches **HIGH** (`60%+`) "
                    "or **EXTREME** (`80%+`) so normal days stay distraction-free."
                )

        m1, m2, m3, m4 = st.columns(4)
        m1.caption(f"Today's Return: `{res['daily_return_pct']:+.2f}%`")
        m2.caption(f"High-Low Price Gap: `{res['intraday_spread_pct']:.2f}%`")
        m3.caption(f"Trading Volume vs 7-Day Avg: `{res['volume_ratio']:.2f}x`")
        m4.caption(f"Saved in MySQL: `{'Yes' if res['logged_to_mysql'] else 'No'}`")


# ---------------- TAB 2: Upload & Check a CSV File ----------------
with tab2:
    _render_tab_guide(
        purpose="Upload a CSV spreadsheet with many stocks and headlines to score them all at once.",
        what_it_tells="Gives a risk score, news mood, price trend score, and main SHAP reason for every row, plus filters and a CSV download button.",
        how_it_works="FastAPI reads your CSV, scores every headline in batches using FinBERT, checks recent prices from MySQL, runs LSTM + XGBoost, saves all forecasts to MySQL, and returns the full results table.",
    )

    st.subheader("Score a CSV File of Stock Headlines")
    sample_csv = (
        "ticker,trade_date,open_price,high_price,low_price,close_price,volume,headline\n"
        "AAPL,2026-12-11,176.5,177.2,164.1,165.4,92500000,Apple cuts quarterly sales target due to factory delays.\n"
        "MSFT,2026-12-11,412.0,418.4,410.8,417.9,28400000,Microsoft beats cloud profit forecasts as AI demand grows.\n"
        "BAC,2026-12-11,36.8,37.1,34.2,34.5,84000000,Bank of America warns of tighter lending profits.\n"
        "INTC,2026-12-11,24.2,24.5,22.1,22.4,61000000,Intel delays chip factory milestone and lowers profit outlook.\n"
    )
    st.download_button(
        label="Download Sample CSV File",
        data=sample_csv,
        file_name="newspulse_batch_sample.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload Your CSV File (must have `ticker` and `headline`; date & prices are optional)",
        type=["csv"],
    )
    if uploaded_file is not None and st.button("Score All Headlines & Save to MySQL", type="primary"):
        with st.spinner("Scoring all rows in your CSV file..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
                resp = requests.post(f"{api_base_url}/predict-batch", files=files, timeout=120)
                if resp.status_code != 200:
                    st.error(f"Batch API Error ({resp.status_code}): {resp.text}")
                else:
                    st.session_state["batch_result"] = resp.json()
            except Exception as exc:
                st.error(f"Could not score CSV file: {exc}")

    if "batch_result" in st.session_state:
        b_res = st.session_state["batch_result"]
        bk = b_res["risk_tier_breakdown"]
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Total Headlines Checked", b_res["total_rows"])
        b2.metric("Saved to MySQL", b_res["upserted_to_mysql"])
        b3.metric("HIGH Risk Alerts", bk.get("HIGH", 0))
        b4.metric("EXTREME Risk Alerts", bk.get("EXTREME", 0))

        batch_df = pd.DataFrame(b_res["predictions"])
        if not batch_df.empty:
            batch_df["top_driver"] = batch_df["top_shap_drivers"].apply(
                lambda d: f"{d[0]['feature']} ({d[0]['shap_value']:+.3f})" if d else ""
            )

            f1, f2, f3 = st.columns(3)
            tier_filter = f1.multiselect(
                "Filter by Risk Level",
                options=["LOW", "MODERATE", "HIGH", "EXTREME"],
                default=["LOW", "MODERATE", "HIGH", "EXTREME"],
            )
            ticker_filter = f2.multiselect(
                "Filter by Stock",
                options=sorted(batch_df["ticker"].unique().tolist()),
                default=sorted(batch_df["ticker"].unique().tolist()),
            )
            min_prob = f3.slider("Minimum Swing Chance", 0.0, 1.0, 0.0, 0.05)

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
                    "ticker": "Stock",
                    "trade_date": "Date",
                    "risk_tier": "Risk Level",
                    "spike_probability": st.column_config.ProgressColumn(
                        "Swing Chance", min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                    "net_sentiment": st.column_config.NumberColumn("News Mood", format="%+.3f"),
                    "lstm_volatility_signal": st.column_config.NumberColumn("10-Day Trend", format="%.3f"),
                    "intraday_spread_pct": st.column_config.NumberColumn("Price Gap %", format="%.2f%%"),
                    "top_driver": "Main Reason (SHAP)",
                    "headline": "News Headline",
                    "genai_risk_briefing": "AI Summary",
                },
            )
            st.download_button(
                "Download Results as CSV",
                data=filtered_df.to_csv(index=False),
                file_name="newspulse_batch_predictions.csv",
                mime="text/csv",
            )


# ---------------- TAB 3: AI Results & Past Warnings ----------------
with tab3:
    _render_tab_guide(
        purpose="Check how well the trained AI models performed on unseen future test dates and see which signals matter most.",
        what_it_tells="Displays accuracy scores (ROC-AUC, PR-AUC, F1-Score, Accuracy), a right-vs-wrong chart, top global features (SHAP), and real HIGH/EXTREME warnings stored in MySQL.",
        how_it_works="Fetches saved test evaluation metrics (`metrics.json`) and live alert records from MySQL via the FastAPI `/metrics` endpoint.",
    )

    st.subheader("Model Test Accuracy & Top Reasons")
    if st.button("Refresh Scores & MySQL Alerts"):
        st.session_state["metrics_cache"] = _fetch_metrics(api_base_url)

    metrics_data = st.session_state.get("metrics_cache") or _fetch_metrics(api_base_url)
    if metrics_data is None:
        st.warning("Could not load `/metrics` from FastAPI. Make sure FastAPI is running.")
    else:
        st.session_state["metrics_cache"] = metrics_data
        models_dict = metrics_data.get("models", {})
        primary = metrics_data.get("primary_model", "XGBoost")
        p_metrics = models_dict.get(primary, {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            f"{primary} Ranking Score (ROC-AUC)",
            f"{p_metrics.get('roc_auc', 0.0):.4f}",
            help="Measures how well the AI separates calm days from big-swing days (closer to 1.0 is better).",
        )
        m2.metric(
            f"{primary} Spike Detection (PR-AUC)",
            f"{p_metrics.get('pr_auc', 0.0):.4f}",
            help="Measures how well the AI spots rare big-swing days.",
        )
        m3.metric(
            f"{primary} Balance Score (F1)",
            f"{p_metrics.get('f1_score', 0.0):.4f}",
            help="Balance between catching real spikes and avoiding false alarms.",
        )
        m4.metric(
            f"{primary} Overall Accuracy",
            f"{p_metrics.get('accuracy', 0.0):.1%}",
            help="Percentage of all test days predicted correctly.",
        )

        comp_rows = []
        for m_name, m_vals in models_dict.items():
            comp_rows.append(
                {
                    "Model Name": m_vals.get("model", m_name),
                    "ROC-AUC": m_vals.get("roc_auc"),
                    "PR-AUC": m_vals.get("pr_auc"),
                    "F1-Score": m_vals.get("f1_score"),
                    "Precision": m_vals.get("precision"),
                    "Recall": m_vals.get("recall"),
                    "Accuracy": m_vals.get("accuracy"),
                    "Brier Score (Lower=Better)": m_vals.get("brier_score"),
                }
            )
        st.markdown("#### Side-by-Side Model Comparison (Out-of-Sample Test Data)")
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            cm = p_metrics.get("confusion_matrix", [[0, 0], [0, 0]])
            st.plotly_chart(_render_confusion_matrix(cm, primary), width="stretch")
        with c_right:
            g_shap = metrics_data.get("global_shap_importance", [])
            if g_shap:
                st.plotly_chart(_render_global_shap_chart(g_shap), width="stretch")

        st.markdown("#### Recent `HIGH` & `EXTREME` Warnings Saved in MySQL")
        alerts = metrics_data.get("recent_alerts", [])
        if not alerts:
            st.info("No HIGH or EXTREME alerts are currently stored in MySQL.")
        else:
            for alert in alerts[:10]:
                label = (
                    f"[{alert['risk_tier']}] {alert['ticker']} | {alert['trade_date']} | "
                    f"Swing Chance: {alert['spike_probability']:.1%} | News Mood: {alert['net_sentiment']:+.2f}"
                )
                with st.expander(label):
                    st.write(f"**Headline:** {alert.get('headline') or 'N/A'}")
                    st.write(
                        f"**Top 3 Reasons (SHAP):** `{json.dumps(alert.get('top_shap_drivers', []))}`"
                    )
                    if alert.get("genai_risk_briefing"):
                        st.markdown(alert["genai_risk_briefing"])


# ---------------- TAB 4: Market Overview & Power BI ----------------
with tab4:
    _render_tab_guide(
        purpose="View the big-picture risk dashboard across all 25 stocks, either inside Power BI or via live MySQL summary cards.",
        what_it_tells="Shows the overall percentage of high-risk alerts, average news mood, how many stocks hit extreme risk, average daily price gap, and the top 10 most volatile stocks.",
        how_it_works="If `POWERBI_EMBED_URL` is set in `.env`, this tab embeds your live Power BI report. Otherwise, it automatically pulls live summary KPIs straight from MySQL via FastAPI.",
    )

    st.subheader("Portfolio Risk Dashboard & Power BI View")
    with st.expander("Power BI Embed Link Settings"):
        custom_embed_url = st.text_input(
            "Power BI Embed URL (optional — overrides .env POWERBI_EMBED_URL)",
            value=DEFAULT_POWERBI_EMBED_URL,
            placeholder="https://app.powerbi.com/view?r=...",
        ).strip()

    if custom_embed_url:
        st.caption("Showing live embedded Power BI report")
        components.iframe(src=custom_embed_url, height=760, scrolling=True)
    else:
        st.info(
            "No Power BI link is set in `.env` yet. Showing live summary numbers from your MySQL database "
            "(you can also connect Power BI Desktop to `newspulse_db` using `powerbi/dax_measures.txt`)."
        )

    metrics_data = st.session_state.get("metrics_cache") or _fetch_metrics(api_base_url)
    if metrics_data and metrics_data.get("portfolio_kpis"):
        kpis = metrics_data["portfolio_kpis"]
        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "High-Risk Alert Rate",
            f"{kpis.get('high_volatility_alert_rate', 0.0):.2%}",
            delta=f"{kpis.get('total_forecasts', 0)} Total Forecasts",
        )
        p2.metric(
            "Overall News Mood",
            f"{kpis.get('avg_net_sentiment', 0.0):+.4f}",
            delta="Average FinBERT Score",
        )
        p3.metric(
            "Stocks at Extreme Risk",
            f"{kpis.get('extreme_risk_ticker_count', 0)}",
            delta="Tickers with 80%+ Risk",
        )
        p4.metric(
            "Average Daily Price Gap %",
            f"{kpis.get('avg_intraday_spread_pct', 0.0):.2f}%",
            delta="Average High-Low Range",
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
                    title="Top 10 Stocks with Highest Average Swing Risk",
                    labels={
                        "ticker": "Stock",
                        "avg_spike_prob": "Average Swing Chance",
                        "avg_sentiment": "Average News Mood",
                    },
                )
                fig_top.update_layout(height=360, template="plotly_dark")
                st.plotly_chart(fig_top, width="stretch")
            with c_tbl:
                st.markdown("#### Most Volatile Stocks Table")
                st.dataframe(
                    top_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "ticker": "Stock",
                        "forecast_count": "Days Checked",
                        "avg_spike_prob": st.column_config.ProgressColumn(
                            "Avg Swing Chance", min_value=0.0, max_value=1.0, format="%.3f"
                        ),
                        "high_extreme_alerts": "High/Extreme Alerts",
                        "avg_sentiment": st.column_config.NumberColumn("Avg News Mood", format="%+.3f"),
                    },
                )
    else:
        st.warning("Summary cards will load once FastAPI `/metrics` is running.")
