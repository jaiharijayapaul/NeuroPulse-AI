-- NewsPulse AI: Feature Engineering & Volatility Target View
-- Requires MySQL 8.0+ (CTEs + Window Functions: LAG, LEAD, AVG, STDDEV, CUME_DIST)

USE newspulse_db;

CREATE OR REPLACE VIEW vw_market_feature_mart AS
WITH price_base AS (
    SELECT
        sp.id AS stock_id,
        sp.ticker,
        sp.trade_date,
        CAST(sp.open_price AS DOUBLE) AS open_price,
        CAST(sp.high_price AS DOUBLE) AS high_price,
        CAST(sp.low_price AS DOUBLE) AS low_price,
        CAST(sp.close_price AS DOUBLE) AS close_price,
        CAST(sp.volume AS DOUBLE) AS volume,
        LAG(CAST(sp.close_price AS DOUBLE), 1) OVER (
            PARTITION BY sp.ticker
            ORDER BY sp.trade_date
        ) AS prev_close_price,
        ((CAST(sp.high_price AS DOUBLE) - CAST(sp.low_price AS DOUBLE))
            / NULLIF(CAST(sp.open_price AS DOUBLE), 0.0)) * 100.0 AS intraday_spread_pct,
        ((CAST(sp.close_price AS DOUBLE) - CAST(sp.open_price AS DOUBLE))
            / NULLIF(CAST(sp.open_price AS DOUBLE), 0.0)) * 100.0 AS body_return_pct,
        CASE
            WHEN (CAST(sp.high_price AS DOUBLE) - CAST(sp.low_price AS DOUBLE)) <= 0.0 THEN 0.5
            ELSE (CAST(sp.close_price AS DOUBLE) - CAST(sp.low_price AS DOUBLE))
                / (CAST(sp.high_price AS DOUBLE) - CAST(sp.low_price AS DOUBLE))
        END AS close_position_in_range,
        AVG(CAST(sp.volume AS DOUBLE)) OVER (
            PARTITION BY sp.ticker
            ORDER BY sp.trade_date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS avg_volume_7d,
        AVG(CAST(sp.volume AS DOUBLE)) OVER (
            PARTITION BY sp.ticker
            ORDER BY sp.trade_date
            ROWS BETWEEN 20 PRECEDING AND CURRENT ROW
        ) AS avg_volume_21d
    FROM stock_prices sp
),
price_returns AS (
    SELECT
        pb.*,
        CASE
            WHEN pb.prev_close_price IS NULL OR pb.prev_close_price = 0.0 THEN 0.0
            ELSE ((pb.close_price - pb.prev_close_price) / pb.prev_close_price) * 100.0
        END AS daily_return_pct,
        pb.volume / NULLIF(pb.avg_volume_7d, 0.0) AS volume_ratio,
        pb.volume / NULLIF(pb.avg_volume_21d, 0.0) AS volume_ratio_21d
    FROM price_base pb
),
rolling_stats AS (
    SELECT
        pr.*,
        COALESCE(
            STDDEV_SAMP(pr.daily_return_pct) OVER (
                PARTITION BY pr.ticker
                ORDER BY pr.trade_date
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ),
            0.0
        ) AS rolling_vol_7d,
        COALESCE(
            STDDEV_SAMP(pr.daily_return_pct) OVER (
                PARTITION BY pr.ticker
                ORDER BY pr.trade_date
                ROWS BETWEEN 20 PRECEDING AND CURRENT ROW
            ),
            0.0
        ) AS rolling_vol_21d,
        COALESCE(
            AVG(pr.daily_return_pct) OVER (
                PARTITION BY pr.ticker
                ORDER BY pr.trade_date
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ),
            0.0
        ) AS rolling_return_7d,
        LEAD(pr.intraday_spread_pct, 1) OVER (
            PARTITION BY pr.ticker
            ORDER BY pr.trade_date
        ) AS next_day_spread_pct,
        LEAD(pr.daily_return_pct, 1) OVER (
            PARTITION BY pr.ticker
            ORDER BY pr.trade_date
        ) AS next_day_return_pct
    FROM price_returns pr
),
spike_percentiles AS (
    SELECT
        rs.ticker,
        rs.trade_date,
        CUME_DIST() OVER (
            PARTITION BY rs.ticker
            ORDER BY rs.next_day_spread_pct
        ) AS spread_cume_dist,
        CUME_DIST() OVER (
            PARTITION BY rs.ticker
            ORDER BY ABS(rs.next_day_return_pct)
        ) AS abs_ret_cume_dist
    FROM rolling_stats rs
    WHERE rs.next_day_spread_pct IS NOT NULL
      AND rs.next_day_return_pct IS NOT NULL
),
news_ranked AS (
    SELECT
        nh.*,
        ROW_NUMBER() OVER (
            PARTITION BY nh.ticker, nh.trade_date
            ORDER BY nh.id DESC
        ) AS rn
    FROM news_headlines nh
),
news_agg AS (
    SELECT
        nr.ticker,
        nr.trade_date,
        MAX(CASE WHEN nr.rn = 1 THEN nr.id END) AS headline_id,
        MAX(CASE WHEN nr.rn = 1 THEN nr.headline END) AS headline,
        MAX(CASE WHEN nr.rn = 1 THEN nr.original_sentiment END) AS original_sentiment,
        MAX(CASE WHEN nr.rn = 1 THEN nr.lda_topic END) AS lda_topic,
        MAX(CASE WHEN nr.rn = 1 THEN nr.lda_topic_label END) AS lda_topic_label,
        AVG(nr.finbert_neg_prob) AS finbert_neg_prob,
        AVG(nr.finbert_pos_prob) AS finbert_pos_prob,
        AVG(nr.finbert_neu_prob) AS finbert_neu_prob,
        AVG(nr.net_sentiment) AS net_sentiment,
        COUNT(*) AS news_count
    FROM news_ranked nr
    GROUP BY nr.ticker, nr.trade_date
)
SELECT
    rs.stock_id,
    rs.ticker,
    rs.trade_date,
    rs.open_price,
    rs.high_price,
    rs.low_price,
    rs.close_price,
    rs.volume,
    rs.daily_return_pct,
    rs.intraday_spread_pct,
    rs.body_return_pct,
    rs.close_position_in_range,
    rs.rolling_vol_7d,
    rs.rolling_vol_21d,
    rs.rolling_return_7d,
    CASE
        WHEN rs.rolling_vol_21d > 0.0 THEN rs.rolling_vol_7d / rs.rolling_vol_21d
        ELSE 1.0
    END AS vol_regime_ratio,
    rs.avg_volume_7d,
    COALESCE(rs.volume_ratio, 1.0) AS volume_ratio,
    COALESCE(rs.volume_ratio_21d, 1.0) AS volume_ratio_21d,
    rs.next_day_spread_pct,
    rs.next_day_return_pct,
    CASE
        WHEN spk.ticker IS NULL THEN NULL
        WHEN spk.spread_cume_dist > 0.85 OR spk.abs_ret_cume_dist > 0.85 THEN 1
        ELSE 0
    END AS is_volatility_spike,
    na.headline_id,
    na.headline,
    na.original_sentiment,
    COALESCE(na.lda_topic, 0) AS lda_topic,
    na.lda_topic_label,
    COALESCE(na.finbert_neg_prob, 0.0) AS finbert_neg_prob,
    COALESCE(na.finbert_pos_prob, 0.0) AS finbert_pos_prob,
    COALESCE(na.finbert_neu_prob, 1.0) AS finbert_neu_prob,
    COALESCE(na.net_sentiment, 0.0) AS net_sentiment,
    CASE WHEN na.headline_id IS NOT NULL THEN 1 ELSE 0 END AS has_news
FROM rolling_stats rs
LEFT JOIN spike_percentiles spk
    ON rs.ticker = spk.ticker
   AND rs.trade_date = spk.trade_date
LEFT JOIN news_agg na
    ON rs.ticker = na.ticker
   AND rs.trade_date = na.trade_date;
