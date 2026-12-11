# NewsPulse AI: Market Sentiment & Volatility Forecaster

An end-to-end, production-grade quantitative AI & full-stack data engineering platform that fuses **S&P 500 OHLCV market microstructure**, **Financial PhraseBank + FiQA news sentiment**, **ProsusAI/finbert**, **PyTorch LSTM sequence modeling**, **XGBoost / LightGBM with SMOTE & SHAP attribution**, **Google Gemini 2.5 Flash GenAI risk briefings**, **MySQL 8.0**, **FastAPI**, **Streamlit**, and **Power BI**.

---

## Architecture Overview

```
Raw CSVs (data/raw/)
   ├── all_stocks_5yr.csv (Top 25 liquid S&P 500 tickers)
   └── data.csv (Financial PhraseBank & FiQA headlines)
         │
         ▼
[1] MySQL 8.0 ETL & SQL Feature Mart (src/ingest_data.py, sql/01_schema.sql, sql/02_feature_views.sql)
    └── vw_market_feature_mart (CTEs + LAG/LEAD/AVG/STDDEV_SAMP/CUME_DIST)
         │
         ▼
[2] NLP Pipeline (src/nlp_finbert.py)
    ├── TF-IDF + 6-Topic LDA Clustering (tfidf_vectorizer.pkl, lda_model.pkl)
    └── Batched ProsusAI/finbert Inference (batch_size=32) -> finbert_neg_prob, finbert_pos_prob, net_sentiment
         │
         ▼
[3] Deep Learning Sequence Model (src/lstm_volatility.py)
    └── 2-Layer PyTorch LSTM on 10-day rolling OHLCV + Sentiment windows -> lstm_volatility_signal
         │
         ▼
[4] Gradient Boosted Risk Ensemble & Explainability (src/ml_volatility_model.py)
    ├── Chronological 80/20 split + SMOTE class balancing (train only)
    ├── XGBoost vs LightGBM benchmark -> metrics.json (ROC-AUC, PR-AUC, F1, Confusion Matrix)
    └── SHAP TreeExplainer -> Top 3 feature drivers JSON per ticker/date
         │
         ▼
[5] GenAI Risk Strategist (src/genai_analyst.py)
    └── Google Gemini 2.5 Flash 4-bullet Institutional Briefing (HIGH & EXTREME alerts only)
         │
         ▼
[6] Serving & Visualization
    ├── FastAPI Server (api/main.py): POST /predict-headline, POST /predict-batch, GET /metrics
    ├── 4-Tab Streamlit Command Center (frontend/app.py)
    └── Power BI Desktop / Service Dashboard (powerbi/dax_measures.txt)
```

---

## Project Structure

```text
NewsPulse AI/
├── data/
│   ├── raw/
│   │   ├── all_stocks_5yr.csv
│   │   └── data.csv
│   └── processed/              # Saved models, scalers, metrics.json, predictions
├── sql/
│   ├── 01_schema.sql           # MySQL 8.0 tables, foreign keys, indexes
│   └── 02_feature_views.sql    # vw_market_feature_mart (CTEs + Window Functions)
├── src/
│   ├── config.py               # .env loader, risk thresholds, DB engine, artifact paths
│   ├── ingest_data.py          # ETL & MySQL batch upsert
│   ├── nlp_finbert.py          # TF-IDF + LDA + ProsusAI/finbert batched inference
│   ├── lstm_volatility.py      # 10-day PyTorch LSTM training & sequence scoring
│   ├── ml_volatility_model.py  # SMOTE + XGBoost/LightGBM + SHAP driver extraction
│   ├── genai_analyst.py        # Gemini 2.5 Flash 4-bullet risk briefing generator
│   └── run_pipeline.py         # Master end-to-end batch orchestrator
├── api/
│   ├── schemas.py              # Pydantic v2 validation schemas
│   └── main.py                 # FastAPI lifespan & endpoints
├── frontend/
│   └── app.py                  # 4-Tab Streamlit UI
├── powerbi/
│   └── dax_measures.txt        # DAX formulas & 2-page dashboard blueprint
├── .env.example
├── requirements.txt
└── README.md
```

---

## 1. Prerequisites & Environment Setup

1. **Python 3.10+** and **MySQL Server 8.0+** running locally (`localhost:3306`).
2. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. Configure `.env` from `.env.example`:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your MySQL credentials (`DB_USER`, `DB_PASSWORD`, `DB_NAME=newspulse_db`) and optionally set `GEMINI_API_KEY` and `POWERBI_EMBED_URL`.
4. Ensure raw datasets are located at:
   - `data/raw/all_stocks_5yr.csv`
   - `data/raw/data.csv`

---

## 2. MySQL Setup (Optional Manual Verification)

`src/run_pipeline.py` automatically creates `newspulse_db`, tables, and `vw_market_feature_mart`.
To apply the SQL scripts manually via MySQL CLI:

```bash
mysql -u root -p < sql/01_schema.sql
mysql -u root -p newspulse_db < sql/02_feature_views.sql
```

---

## 3. Run the End-to-End Batch ML/DL/NLP Pipeline

```bash
python -m src.run_pipeline
```

This executes:
1. S&P 500 top-25 ticker ETL + headline alignment -> `stock_prices` & `news_headlines`
2. TF-IDF + LDA + `ProsusAI/finbert` batched inference -> `tfidf_vectorizer.pkl`, `lda_model.pkl`
3. 10-day PyTorch LSTM training & scoring -> `lstm_vol.pt`, `seq_scaler.pkl`
4. SMOTE + XGBoost/LightGBM evaluation + SHAP -> `xgb_vol_model.pkl`, `metrics.json`
5. Gemini 2.5 Flash risk briefings (`HIGH`/`EXTREME` only) & MySQL `volatility_forecasts` upsert

---

## 4. Launch FastAPI Backend

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`

Endpoints:
- `GET /health`
- `POST /predict-headline`
- `POST /predict-batch`
- `GET /metrics`

---

## 5. Launch Streamlit Frontend

In a second terminal (with the virtual environment activated):

```bash
streamlit run frontend/app.py
```

Open `http://localhost:8501` to access all 4 tabs:
1. **Live Market Shock Simulator**
2. **Batch News & Ticker Scoring**
3. **Model Performance & Explainability**
4. **Executive Power BI Command Center**

---

## 6. Power BI Desktop Integration

1. Open Power BI Desktop -> **Get Data -> MySQL database**.
2. Server: `localhost:3306`, Database: `newspulse_db`.
3. Import `stock_prices`, `news_headlines`, `volatility_forecasts`, and `vw_market_feature_mart`.
4. Copy the DAX measures and configure the 2-page layout detailed in `powerbi/dax_measures.txt`.
5. *(Optional)* Publish to Power BI Service and paste the embed URL into `POWERBI_EMBED_URL` inside `.env`.
