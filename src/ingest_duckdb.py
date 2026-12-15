from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

WHOLESALE_CSV = RAW_DIR / "Informe-de-precios-Mayorista-Agosto-2017-Noviembre-2026.-CSV.csv"
RETAIL_CSV = RAW_DIR / "Informe-de-precios-Minorista-Agosto-2017-Noviembre-2026-CSV.csv"
OUTPUT_PARQUET = PROCESSED_DIR / "agro_prices_clean.parquet"


def run_ingestion() -> None:
    if not WHOLESALE_CSV.exists() or not RETAIL_CSV.exists():
        raise FileNotFoundError("Missing raw CSV files in data/raw/")

    con = duckdb.connect()

    month_case_sql = """
        CASE LOWER(TRIM(month_raw))
            WHEN 'enero' THEN 1
            WHEN 'febrero' THEN 2
            WHEN 'marzo' THEN 3
            WHEN 'abril' THEN 4
            WHEN 'mayo' THEN 5
            WHEN 'junio' THEN 6
            WHEN 'julio' THEN 7
            WHEN 'agosto' THEN 8
            WHEN 'septiembre' THEN 9
            WHEN 'setiembre' THEN 9
            WHEN 'octubre' THEN 10
            WHEN 'noviembre' THEN 11
            WHEN 'diciembre' THEN 12
            ELSE NULL
        END
    """

    # 1. Clean Retail dataset 
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW retail_clean AS
        WITH raw_retail AS (
            SELECT
                TRIM(column00) AS product_name,
                TRIM(column01) AS category,
                TRIM(column03) AS retail_unit,
                NULLIF(TRY_CAST(REPLACE(TRIM(column04), ',', '.') AS DOUBLE), 0) AS p_mercado_nuevo,
                NULLIF(TRY_CAST(REPLACE(TRIM(column05), ',', '.') AS DOUBLE), 0) AS p_conaprope,
                NULLIF(TRY_CAST(REPLACE(TRIM(column06), ',', '.') AS DOUBLE), 0) AS p_los_mina,
                NULLIF(TRY_CAST(REPLACE(TRIM(column07), ',', '.') AS DOUBLE), 0) AS p_villa_consuelo,
                NULLIF(TRY_CAST(REPLACE(TRIM(column08), ',', '.') AS DOUBLE), 0) AS p_cristo_rey,
                NULLIF(TRY_CAST(REPLACE(TRIM(column09), ',', '.') AS DOUBLE), 0) AS p_mercadom,
                NULLIF(TRY_CAST(REPLACE(TRIM(column10), ',', '.') AS DOUBLE), 0) AS p_supermercado,
                TRIM(column11) AS biweekly_period,
                TRIM(column12) AS month_raw,
                TRY_CAST(TRIM(column13) AS INTEGER) AS year
            FROM read_csv(
                '{RETAIL_CSV.as_posix()}',
                delim=';',
                header=false,
                all_varchar=true,
                ignore_errors=true
            )
            WHERE LOWER(TRIM(column00)) NOT IN ('productos', 'producto')
        ),
        parsed_dates AS (
            SELECT
                *,
                ({month_case_sql}) AS month,
                CASE
                    WHEN LOWER(biweekly_period) LIKE 'primera%' THEN 1
                    WHEN LOWER(biweekly_period) LIKE 'segunda%' THEN 15
                    ELSE NULL
                END AS day_of_month,
                list_filter(
                    [p_mercado_nuevo, p_conaprope, p_los_mina, p_villa_consuelo, p_cristo_rey, p_mercadom, p_supermercado],
                    lambda x: x IS NOT NULL AND x > 0
                ) AS valid_prices
            FROM raw_retail
        ),
        valid_rows AS (
            SELECT
                MAKE_DATE(year, month, day_of_month) AS observation_date,
                year,
                month,
                CASE WHEN day_of_month = 1 THEN 1 ELSE 2 END AS biweekly_index,
                product_name,
                category,
                retail_unit,
                list_avg(valid_prices) AS row_avg_price,
                list_min(valid_prices) AS row_min_price,
                list_max(valid_prices) AS row_max_price,
                len(valid_prices) AS row_markets_count,
                p_mercado_nuevo,
                p_supermercado
            FROM parsed_dates
            WHERE year IS NOT NULL
              AND month IS NOT NULL
              AND day_of_month IS NOT NULL
              AND len(valid_prices) > 0
        )
        SELECT
            observation_date,
            MAX(year) AS year,
            MAX(month) AS month,
            MAX(biweekly_index) AS biweekly_index,
            product_name,
            MAX(category) AS category,
            MAX(retail_unit) AS retail_unit,
            ROUND(AVG(row_avg_price), 2) AS retail_avg_price,
            ROUND(MIN(row_min_price), 2) AS retail_min_price,
            ROUND(MAX(row_max_price), 2) AS retail_max_price,
            MAX(row_markets_count) AS reporting_markets_count,
            ROUND(AVG(p_mercado_nuevo), 2) AS price_mercado_nuevo,
            ROUND(AVG(p_supermercado), 2) AS price_supermercado
        FROM valid_rows
        GROUP BY observation_date, product_name
    """)

    # 2. Clean Wholesale dataset 
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW wholesale_clean AS
        WITH raw_wholesale AS (
            SELECT
                TRIM(column0) AS product_name,
                TRIM(column3) AS wholesale_unit,
                NULLIF(TRY_CAST(REPLACE(TRIM(column4), ',', '.') AS DOUBLE), 0) AS wholesale_price,
                TRIM(column5) AS biweekly_period,
                TRIM(column6) AS month_raw,
                TRY_CAST(TRIM(column7) AS INTEGER) AS year
            FROM read_csv(
                '{WHOLESALE_CSV.as_posix()}',
                delim=';',
                header=false,
                all_varchar=true,
                ignore_errors=true
            )
            WHERE LOWER(TRIM(column0)) NOT IN ('productos', 'producto')
        ),
        parsed_wholesale AS (
            SELECT
                product_name,
                wholesale_unit,
                wholesale_price,
                ({month_case_sql}) AS month,
                CASE
                    WHEN LOWER(biweekly_period) LIKE 'primera%' THEN 1
                    WHEN LOWER(biweekly_period) LIKE 'segunda%' THEN 15
                    ELSE NULL
                END AS day_of_month,
                year
            FROM raw_wholesale
        )
        SELECT
            MAKE_DATE(year, month, day_of_month) AS observation_date,
            product_name,
            MAX(wholesale_unit) AS wholesale_unit,
            ROUND(AVG(wholesale_price), 2) AS wholesale_price
        FROM parsed_wholesale
        WHERE year IS NOT NULL
          AND month IS NOT NULL
          AND day_of_month IS NOT NULL
          AND wholesale_price IS NOT NULL
        GROUP BY observation_date, product_name
    """)

    # 3. Join Retail + Wholesale and export clean Parquet
    con.execute(f"""
        COPY (
            SELECT
                r.observation_date,
                r.year,
                r.month,
                r.biweekly_index,
                r.product_name,
                r.category,
                r.retail_unit,
                r.retail_avg_price,
                r.retail_min_price,
                r.retail_max_price,
                r.reporting_markets_count,
                r.price_mercado_nuevo,
                r.price_supermercado,
                w.wholesale_unit,
                w.wholesale_price
            FROM retail_clean r
            LEFT JOIN wholesale_clean w
                ON r.observation_date = w.observation_date
               AND LOWER(r.product_name) = LOWER(w.product_name)
            ORDER BY r.product_name, r.observation_date
        ) TO '{OUTPUT_PARQUET.as_posix()}' (FORMAT PARQUET)
    """)

    # 4. Print Data Engineering Summary
    summary = con.execute(f"""
        SELECT
            COUNT(*) AS total_clean_rows,
            COUNT(DISTINCT product_name) AS unique_products,
            COUNT(DISTINCT category) AS unique_categories,
            MIN(observation_date) AS min_date,
            MAX(observation_date) AS max_date,
            ROUND(100.0 * COUNT(wholesale_price) / COUNT(*), 2) AS wholesale_match_pct
        FROM read_parquet('{OUTPUT_PARQUET.as_posix()}')
    """).df()

    print("DATA INGESTION & CLEANING SUMMARY:")
    print(summary.to_string(index=False))

    print("TOP 10 PRODUCTS WITH LONGEST PRICE HISTORY:")
    top_products = con.execute(f"""
        SELECT
            product_name,
            category,
            retail_unit,
            COUNT(*) AS observations,
            MIN(observation_date) AS first_obs,
            MAX(observation_date) AS last_obs,
            ROUND(AVG(retail_avg_price), 2) AS avg_retail_price
        FROM read_parquet('{OUTPUT_PARQUET.as_posix()}')
        GROUP BY product_name, category, retail_unit
        ORDER BY observations DESC
        LIMIT 10
    """).df()
    print(top_products.to_string(index=False))


if __name__ == "__main__":
    run_ingestion()