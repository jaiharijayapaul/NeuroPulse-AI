# NewsPulse AI: Market Sentiment & Volatility Forecaster

**NewsPulse AI** is an AI-powered stock risk predictor. It reads financial news headlines and looks at recent stock price movements to predict whether a stock is likely to have a **big price swing (spike or drop)** on the next trading day.

---

## How the Project Works (Step by Step)

```text
Raw Data Files (data/raw/)
   ├── all_stocks_5yr.csv  (5 years of daily prices for top 25 S&P 500 stocks)
   └── data.csv            (Financial news headlines with sentiment labels)
         │
         ▼
[1] Database & Price Features (src/ingest_data.py, sql/01_schema.sql, sql/02_feature_views.sql)
    └── Saves prices & news into MySQL 8.0 and computes daily price swings & averages
         │
         ▼
[2] News Reader & Topic Grouping (src/nlp_finbert.py)
    ├── TF-IDF + LDA groups headlines into 6 financial topics
    └── FinBERT reads each headline and scores how positive, negative, or neutral it sounds
         │
         ▼
[3] 10-Day Trend Deep Learning Model (src/lstm_volatility.py)
    └── PyTorch LSTM reads 10 days of price changes + news mood in sequence
         │
         ▼
[4] Main Risk Prediction & Explanation (src/ml_volatility_model.py)
    ├── Trains & compares XGBoost and LightGBM models -> saves metrics.json
    └── SHAP finds the top 3 reasons behind every stock's risk score
         │
         ▼
[5] Plain-English AI Summary (src/genai_analyst.py)
    └── Google Gemini 2.5 Flash writes a 4-bullet warning ONLY for HIGH & EXTREME risk days
         │
         ▼
[6] API, Web App & Power BI
    ├── FastAPI Server (api/main.py): POST /predict-headline, POST /predict-batch, GET /metrics
    ├── 4-Tab Streamlit Web App (frontend/app.py)
    └── Power BI Report Guide & DAX Formulas (powerbi/dax_measures.txt)
```

---

## Project Folder Map

```text
NewsPulse AI/
├── data/
│   ├── raw/
│   │   ├── all_stocks_5yr.csv
│   │   └── data.csv
│   └── processed/              # Saved trained models, scores, and metrics.json
├── sql/
│   ├── 01_schema.sql           # Creates MySQL tables and links
│   └── 02_feature_views.sql    # SQL view vw_market_feature_mart (price & risk features)
├── src/
│   ├── config.py               # Reads .env, sets file paths and risk thresholds
│   ├── ingest_data.py          # Loads CSV files into MySQL
│   ├── nlp_finbert.py          # Groups news topics & runs FinBERT sentiment model
│   ├── lstm_volatility.py      # Trains 10-day PyTorch LSTM sequence model
│   ├── ml_volatility_model.py  # Trains XGBoost/LightGBM & computes SHAP reasons
│   ├── genai_analyst.py        # Writes 4-bullet Gemini AI risk warnings
│   └── run_pipeline.py         # Runs steps 1-5 in order and saves results to MySQL
├── api/
│   ├── schemas.py              # Checks API input & output data types
│   └── main.py                 # FastAPI web server
├── frontend/
│   └── app.py                  # 4-Tab Streamlit dashboard
├── powerbi/
│   └── dax_measures.txt        # Power BI formulas & 2-page report layout
├── tests/
│   └── test_newspulse.py       # Automated unit & API tests
├── .env.example
├── requirements.txt
└── README.md
```

---

## 1. Setup Steps

1. Make sure **Python 3.10+** and **MySQL Server 8.0+** are installed and running.
2. Create a virtual environment and install packages:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Mac/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your MySQL password (`DB_PASSWORD`), plus your optional `GEMINI_API_KEY` and `POWERBI_EMBED_URL`.
4. Confirm both raw CSV files are in `data/raw/`:
   - `data/raw/all_stocks_5yr.csv`
   - `data/raw/data.csv`

---

## 2. Build the Database & Train All AI Models

Run the full pipeline once to create MySQL tables, train all models, and save results:

```bash
python -m src.run_pipeline
```

---

## 3. Start the FastAPI Backend

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive API page: `http://127.0.0.1:8000/docs`

Available routes:
- `GET /health` — Checks if models and MySQL are ready
- `POST /predict-headline` — Checks one stock + headline in real time
- `POST /predict-batch` — Checks a whole CSV file of headlines
- `GET /metrics` — Returns model accuracy stats and recent high-risk alerts

---

## 4. Start the Streamlit Web App

Open a second terminal (with `.venv` active) and run:

```bash
streamlit run frontend/app.py
```

Open `http://localhost:8501` to use all 4 tabs:
1. **Check One Stock & News** (plus a quick overview of what this project does)
2. **Upload & Check a CSV File**
3. **AI Results & Past Warnings**
4. **Market Overview & Power BI**

---

## 5. Run Automated Tests

```bash
pytest -v
```

---

## 6. Power BI Desktop Setup

1. Open Power BI Desktop -> **Get Data -> MySQL database**.
2. Server: `localhost:3306`, Database: `newspulse_db`.
3. Import `stock_prices`, `news_headlines`, `volatility_forecasts`, and `vw_market_feature_mart`.
4. Copy the DAX formulas and follow the 2-page layout guide inside `powerbi/dax_measures.txt`.
5. *(Optional)* Publish your report to Power BI Service and paste the embed link into `POWERBI_EMBED_URL` in `.env`.
