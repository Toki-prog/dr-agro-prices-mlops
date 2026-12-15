from pathlib import Path
import json
import duckdb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_xgb_model.json"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
CLEAN_PARQUET = BASE_DIR / "data" / "processed" / "agro_prices_clean.parquet"

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise RuntimeError("Model artifacts not found. Run src/train_mlflow.py first.")

metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
model = XGBRegressor()
model.load_model(MODEL_PATH)

app = FastAPI(
    title="DR Agricultural Commodity Price Forecasting API",
    description=(
        "End-to-End MLOps inference service predicting next-biweekly retail prices (DOP) "
        "for Dominican Republic agricultural commodities using DuckDB, Parquet, and XGBoost."
    ),
    version="1.0.0",
)


class ForecastRequest(BaseModel):
    product_name: str = Field(
        ...,
        examples=["Arroz (Selecto), primera"],
        description="Exact product name from the Ministry of Agriculture catalog.",
    )
    target_year: int = Field(default=2026, ge=2020, le=2030, examples=[2026])
    target_month: int = Field(default=12, ge=1, le=12, examples=[12])
    target_biweekly_index: int = Field(default=1, ge=1, le=2, examples=[1])


class ForecastResponse(BaseModel):
    product_name: str
    category: str
    retail_unit: str
    last_observed_date: str
    last_observed_price_dop: float
    forecast_period: str
    predicted_delta_dop: float
    predicted_retail_price_dop: float
    predicted_pct_change: float
    model_version: str


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "healthy",
        "model_run": metadata["best_run"],
        "target_formulation": metadata["target_formulation"],
        "validation_metrics": metadata["metrics"],
    }


@app.get("/products")
def list_available_products() -> dict:
    con = duckdb.connect()
    df_products = con.execute(f"""
        SELECT
            product_name,
            MAX(category) AS category,
            MAX(retail_unit) AS retail_unit,
            COUNT(*) AS observations,
            CAST(MAX(observation_date) AS VARCHAR) AS last_observed_date,
            ARG_MAX(retail_avg_price, observation_date) AS last_price_dop
        FROM read_parquet('{CLEAN_PARQUET.as_posix()}')
        GROUP BY product_name
        HAVING COUNT(*) >= 60
        ORDER BY observations DESC, product_name
    """).df()
    return {
        "total_eligible_products": len(df_products),
        "products": df_products.to_dict(orient="records"),
    }


@app.post("/predict/next-biweekly")
def predict_next_biweekly(request: ForecastRequest) -> ForecastResponse:
    con = duckdb.connect()
    hist = con.execute(
        f"""
        SELECT
            observation_date,
            product_name,
            category,
            retail_unit,
            retail_avg_price,
            retail_min_price,
            retail_max_price,
            reporting_markets_count,
            wholesale_price
        FROM read_parquet('{CLEAN_PARQUET.as_posix()}')
        WHERE product_name = ?
        ORDER BY observation_date DESC
        LIMIT 24
        """,
        [request.product_name],
    ).df()

    if hist.empty or len(hist) < 6:
        raise HTTPException(
            status_code=404,
            detail=f"Product '{request.product_name}' not found or has fewer than 6 historical observations.",
        )

    # Sort ascending to align lag positions cleanly
    hist = hist.sort_values("observation_date").reset_index(drop=True)
    prices = hist["retail_avg_price"].to_numpy()
    wholesales = hist["wholesale_price"].to_numpy()

    price_lag_1 = float(prices[-1])
    price_lag_2 = float(prices[-2])
    price_lag_3 = float(prices[-3])
    price_lag_6 = float(prices[-6])
    price_lag_24 = float(prices[0]) if len(prices) >= 24 else np.nan

    rolling_mean_3 = float(np.mean(prices[-3:]))
    rolling_mean_6 = float(np.mean(prices[-6:]))
    rolling_std_6 = float(np.std(prices[-6:], ddof=1))

    market_spread_lag_1 = float(hist["retail_max_price"].iloc[-1] - hist["retail_min_price"].iloc[-1])
    markets_count_lag_1 = int(hist["reporting_markets_count"].iloc[-1])

    wholesale_lag_1 = float(wholesales[-1]) if pd.notna(wholesales[-1]) else np.nan
    wholesale_lag_2 = float(wholesales[-2]) if pd.notna(wholesales[-2]) else np.nan

    price_diff_1_2 = price_lag_1 - price_lag_2
    price_pct_change_1_2 = price_diff_1_2 / price_lag_2 if price_lag_2 != 0 else 0.0
    deviation_from_ma6 = price_lag_1 - rolling_mean_6
    wholesale_pct_change_1_2 = (
        (wholesale_lag_1 - wholesale_lag_2) / wholesale_lag_2
        if pd.notna(wholesale_lag_1) and pd.notna(wholesale_lag_2) and wholesale_lag_2 != 0
        else np.nan
    )

    row_dict = {
        "product_name": request.product_name,
        "category": hist["category"].iloc[-1],
        "retail_unit": hist["retail_unit"].iloc[-1],
        "year": request.target_year,
        "month": request.target_month,
        "biweekly_index": request.target_biweekly_index,
        "month_sin": round(float(np.sin(2 * np.pi * request.target_month / 12.0)), 4),
        "month_cos": round(float(np.cos(2 * np.pi * request.target_month / 12.0)), 4),
        "price_lag_1": price_lag_1,
        "price_lag_2": price_lag_2,
        "price_lag_3": price_lag_3,
        "price_lag_6": price_lag_6,
        "price_lag_24": price_lag_24,
        "rolling_mean_3": rolling_mean_3,
        "rolling_mean_6": rolling_mean_6,
        "rolling_std_6": rolling_std_6,
        "market_spread_lag_1": market_spread_lag_1,
        "markets_count_lag_1": markets_count_lag_1,
        "wholesale_lag_1": wholesale_lag_1,
        "wholesale_lag_2": wholesale_lag_2,
        "price_diff_1_2": price_diff_1_2,
        "price_pct_change_1_2": price_pct_change_1_2,
        "deviation_from_ma6": deviation_from_ma6,
        "wholesale_pct_change_1_2": wholesale_pct_change_1_2,
    }

    X_infer = pd.DataFrame([row_dict])[metadata["feature_cols"]]
    for col in metadata["categorical_cols"]:
        X_infer[col] = pd.Categorical(X_infer[col], categories=metadata["categories"][col])

    raw_pred = float(model.predict(X_infer)[0])
    if metadata["target_formulation"] == "delta_from_lag1":
        predicted_delta = raw_pred
        predicted_price = price_lag_1 + predicted_delta
    else:
        predicted_price = raw_pred
        predicted_delta = predicted_price - price_lag_1

    pct_change = (predicted_delta / price_lag_1) * 100.0 if price_lag_1 != 0 else 0.0
    period_label = f"{request.target_year}-{request.target_month:02d} ({'1st' if request.target_biweekly_index == 1 else '2nd'} quincena)"

    return ForecastResponse(
        product_name=request.product_name,
        category=str(hist["category"].iloc[-1]),
        retail_unit=str(hist["retail_unit"].iloc[-1]),
        last_observed_date=str(pd.to_datetime(hist["observation_date"].iloc[-1]).date()),
        last_observed_price_dop=round(price_lag_1, 2),
        forecast_period=period_label,
        predicted_delta_dop=round(predicted_delta, 2),
        predicted_retail_price_dop=round(predicted_price, 2),
        predicted_pct_change=round(pct_change, 2),
        model_version=metadata["best_run"],
    )