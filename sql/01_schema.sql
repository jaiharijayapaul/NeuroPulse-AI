-- NewsPulse AI: Market Sentiment & Volatility Forecaster
-- MySQL 8.0 Schema Definition

CREATE DATABASE IF NOT EXISTS newspulse_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE newspulse_db;

CREATE TABLE IF NOT EXISTS stock_prices (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    ticker VARCHAR(16) NOT NULL,
    trade_date DATE NOT NULL,
    open_price DECIMAL(12, 4) NOT NULL,
    high_price DECIMAL(12, 4) NOT NULL,
    low_price DECIMAL(12, 4) NOT NULL,
    close_price DECIMAL(12, 4) NOT NULL,
    volume BIGINT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_stock_ticker_date (ticker, trade_date),
    INDEX idx_stock_trade_date (trade_date),
    INDEX idx_stock_ticker (ticker)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS news_headlines (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    ticker VARCHAR(16) NOT NULL,
    trade_date DATE NOT NULL,
    headline TEXT NOT NULL,
    headline_hash CHAR(64) NOT NULL,
    original_sentiment VARCHAR(20) NULL,
    lda_topic INT NULL,
    lda_topic_label VARCHAR(150) NULL,
    finbert_neg_prob DOUBLE NULL,
    finbert_pos_prob DOUBLE NULL,
    finbert_neu_prob DOUBLE NULL,
    net_sentiment DOUBLE NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_news_ticker_date_hash (ticker, trade_date, headline_hash),
    INDEX idx_news_ticker_date (ticker, trade_date),
    INDEX idx_news_lda_topic (lda_topic),
    INDEX idx_news_net_sentiment (net_sentiment),
    CONSTRAINT fk_news_stock
        FOREIGN KEY (ticker, trade_date)
        REFERENCES stock_prices (ticker, trade_date)
        ON DELETE CASCADE
        ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS volatility_forecasts (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    ticker VARCHAR(16) NOT NULL,
    trade_date DATE NOT NULL,
    headline_id BIGINT NULL,
    headline TEXT NULL,
    spike_probability DOUBLE NOT NULL,
    predicted_spike TINYINT(1) NOT NULL,
    actual_spike TINYINT(1) NULL,
    risk_tier VARCHAR(16) NOT NULL,
    finbert_neg_prob DOUBLE NOT NULL,
    finbert_pos_prob DOUBLE NOT NULL,
    net_sentiment DOUBLE NOT NULL,
    lda_topic INT NOT NULL,
    lstm_volatility_signal DOUBLE NOT NULL,
    intraday_spread_pct DOUBLE NULL,
    rolling_vol_7d DOUBLE NULL,
    top_shap_drivers JSON NOT NULL,
    genai_risk_briefing TEXT NULL,
    model_name VARCHAR(64) NOT NULL DEFAULT 'XGBoost',
    prediction_source VARCHAR(32) NOT NULL DEFAULT 'batch_pipeline',
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_forecast_ticker_date (ticker, trade_date),
    INDEX idx_forecast_risk_date (risk_tier, trade_date),
    INDEX idx_forecast_ticker_date (ticker, trade_date),
    INDEX idx_forecast_spike_prob (spike_probability),
    CONSTRAINT fk_forecast_stock
        FOREIGN KEY (ticker, trade_date)
        REFERENCES stock_prices (ticker, trade_date)
        ON DELETE CASCADE
        ON UPDATE CASCADE,
    CONSTRAINT fk_forecast_news
        FOREIGN KEY (headline_id)
        REFERENCES news_headlines (id)
        ON DELETE SET NULL
        ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
