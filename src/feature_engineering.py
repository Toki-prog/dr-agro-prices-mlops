from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_PARQUET = BASE_DIR / "data" / "processed" / "agro_prices_clean.parquet"
FEATURES_PARQUET = BASE_DIR / "data" / "processed" / "agro_features.parquet"


def build_features() -> None:
    if not CLEAN_PARQUET.exists():
        raise FileNotFoundError(f"Clean dataset not found at {CLEAN_PARQUET}")

    con = duckdb.connect()

    # Build time-series features per product using DuckDB Window Functions 
    con.execute(f"""
        COPY (
            WITH product_counts AS (
                SELECT
                    product_name,
                    COUNT(*) AS obs_count
                FROM read_parquet('{CLEAN_PARQUET.as_posix()}')
                GROUP BY product_name
                HAVING COUNT(*) >= 60
            ),
            base AS (
                SELECT
                    c.observation_date,
                    c.year,
                    c.month,
                    c.biweekly_index,
                    c.product_name,
                    c.category,
                    c.retail_unit,
                    c.retail_avg_price AS target_price,
                    c.retail_min_price,
                    c.retail_max_price,
                    c.reporting_markets_count,
                    c.wholesale_price
                FROM read_parquet('{CLEAN_PARQUET.as_posix()}') c
                INNER JOIN product_counts pc
                    ON c.product_name = pc.product_name
            ),
            windowed AS (
                SELECT
                    observation_date,
                    year,
                    month,
                    biweekly_index,
                    -- Cyclical seasonality encoding 
                    ROUND(SIN(2 * PI() * month / 12.0), 4) AS month_sin,
                    ROUND(COS(2 * PI() * month / 12.0), 4) AS month_cos,
                    product_name,
                    category,
                    retail_unit,
                    target_price,

                    -- Retail price lags (1 quincena = ~15 days, 2 = 1 month, 6 = 3 months, 24 = 1 year)
                    LAG(target_price, 1) OVER w AS price_lag_1,
                    LAG(target_price, 2) OVER w AS price_lag_2,
                    LAG(target_price, 3) OVER w AS price_lag_3,
                    LAG(target_price, 6) OVER w AS price_lag_6,
                    LAG(target_price, 24) OVER w AS price_lag_24,

                    -- Rolling statistics 
                    ROUND(AVG(target_price) OVER (
                        PARTITION BY product_name ORDER BY observation_date
                        ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
                    ), 2) AS rolling_mean_3,
                    ROUND(AVG(target_price) OVER (
                        PARTITION BY product_name ORDER BY observation_date
                        ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
                    ), 2) AS rolling_mean_6,
                    ROUND(STDDEV_SAMP(target_price) OVER (
                        PARTITION BY product_name ORDER BY observation_date
                        ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
                    ), 2) AS rolling_std_6,

                    -- Market dispersion & wholesale signals from previous quincena 
                    LAG(retail_max_price - retail_min_price, 1) OVER w AS market_spread_lag_1,
                    LAG(reporting_markets_count, 1) OVER w AS markets_count_lag_1,
                    LAG(wholesale_price, 1) OVER w AS wholesale_lag_1,
                    LAG(wholesale_price, 2) OVER w AS wholesale_lag_2
                FROM base
                WINDOW w AS (PARTITION BY product_name ORDER BY observation_date)
            )
            SELECT
                *,
                -- Momentum & percentage change features derived strictly from past lags
                ROUND(price_lag_1 - price_lag_2, 2) AS price_diff_1_2,
                ROUND((price_lag_1 - price_lag_2) / NULLIF(price_lag_2, 0), 4) AS price_pct_change_1_2,
                ROUND(price_lag_1 - rolling_mean_6, 2) AS deviation_from_ma6,
                ROUND((wholesale_lag_1 - wholesale_lag_2) / NULLIF(wholesale_lag_2, 0), 4) AS wholesale_pct_change_1_2
            FROM windowed
            WHERE price_lag_6 IS NOT NULL
              AND rolling_std_6 IS NOT NULL
            ORDER BY product_name, observation_date
        ) TO '{FEATURES_PARQUET.as_posix()}' (FORMAT PARQUET)
    """)

    # Audit generated feature table
    audit = con.execute(f"""
        SELECT
            COUNT(*) AS modeling_rows,
            COUNT(DISTINCT product_name) AS eligible_products,
            MIN(observation_date) AS start_date,
            MAX(observation_date) AS end_date,
            ROUND(AVG(target_price), 2) AS mean_target_price
        FROM read_parquet('{FEATURES_PARQUET.as_posix()}')
    """).df()

    print("FEATURE ENGINEERING SUMMARY:")
    print(audit.to_string(index=False))

    print("\nSAMPLE FEATURE ROW:")
    sample = con.execute(f"""
        SELECT
            observation_date,
            product_name,
            target_price,
            price_lag_1,
            price_lag_2,
            rolling_mean_6,
            price_pct_change_1_2,
            wholesale_lag_1
        FROM read_parquet('{FEATURES_PARQUET.as_posix()}')
        WHERE product_name LIKE 'Arroz (Selecto)%'
        ORDER BY observation_date DESC
        LIMIT 5
    """).df()
    print(sample.to_string(index=False))


if __name__ == "__main__":
    build_features()