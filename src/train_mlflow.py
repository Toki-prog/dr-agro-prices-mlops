from pathlib import Path
import json
import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURES_PARQUET = BASE_DIR / "data" / "processed" / "agro_features.parquet"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_DATE = "2025-07-01"

CATEGORICAL_COLS = ["product_name", "category", "retail_unit"]
NUMERIC_COLS = [
    "year",
    "month",
    "biweekly_index",
    "month_sin",
    "month_cos",
    "price_lag_1",
    "price_lag_2",
    "price_lag_3",
    "price_lag_6",
    "price_lag_24",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_std_6",
    "market_spread_lag_1",
    "markets_count_lag_1",
    "wholesale_lag_1",
    "wholesale_lag_2",
    "price_diff_1_2",
    "price_pct_change_1_2",
    "deviation_from_ma6",
    "wholesale_pct_change_1_2",
]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS
TARGET_COL = "target_price"


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "mape_pct": round(mape, 4)}


def run_training() -> None:
    if not FEATURES_PARQUET.exists():
        raise FileNotFoundError(f"Features dataset not found at {FEATURES_PARQUET}")

    df = pd.read_parquet(FEATURES_PARQUET)
    df["observation_date"] = pd.to_datetime(df["observation_date"])

    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("category")

    # Strict Out-of-Time chronological split
    train_df = df[df["observation_date"] < SPLIT_DATE].copy()
    test_df = df[df["observation_date"] >= SPLIT_DATE].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()

    mlflow_db_path = BASE_DIR / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path.as_posix()}")
    mlflow.set_experiment("dr-agro-price-forecasting")

    results_summary = []
    xgb_candidates: dict[str, tuple[XGBRegressor, str, float]] = {}

    # Run 1: Naive Persistence Baseline 
    with mlflow.start_run(run_name="Baseline_Naive_Lag1"):
        naive_preds = X_test["price_lag_1"].to_numpy()
        metrics = evaluate_predictions(y_test, naive_preds)
        mlflow.log_param("model_type", "Naive_Persistence_Lag1")
        mlflow.log_param("split_date", SPLIT_DATE)
        mlflow.log_metrics(metrics)
        results_summary.append({"run": "Baseline_Naive_Lag1", **metrics})


    # Run 2: XGBoost Direct Price Prediction 
    with mlflow.start_run(run_name="XGBoost_Direct_Tuned"):
        params_direct = {
            "n_estimators": 600,
            "learning_rate": 0.03,
            "max_depth": 5,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "random_state": 42,
            "enable_categorical": True,
            "tree_method": "hist",
        }
        model_direct = XGBRegressor(**params_direct)
        model_direct.fit(X_train, y_train)
        preds_direct = model_direct.predict(X_test)
        metrics = evaluate_predictions(y_test, preds_direct)

        mlflow.log_params(params_direct)
        mlflow.log_param("target_formulation", "direct_level")
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model_direct, name="model")
        results_summary.append({"run": "XGBoost_Direct_Tuned", **metrics})
        xgb_candidates["XGBoost_Direct_Tuned"] = (model_direct, "direct_level", metrics["mae"])

    # Run 3: XGBoost Delta / Residual Forecast 
    with mlflow.start_run(run_name="XGBoost_Delta_Forecast"):
        y_train_delta = y_train - X_train["price_lag_1"].to_numpy()
        params_delta = {
            "n_estimators": 500,
            "learning_rate": 0.02,
            "max_depth": 4,
            "min_child_weight": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "objective": "reg:absoluteerror",  # L1 loss optimizes MAE directly & resists price spikes
            "random_state": 42,
            "enable_categorical": True,
            "tree_method": "hist",
        }
        model_delta = XGBRegressor(**params_delta)
        model_delta.fit(X_train, y_train_delta)

        pred_deltas = model_delta.predict(X_test)
        preds_delta_reconstructed = X_test["price_lag_1"].to_numpy() + pred_deltas
        metrics = evaluate_predictions(y_test, preds_delta_reconstructed)

        mlflow.log_params(params_delta)
        mlflow.log_param("target_formulation", "delta_from_lag1")
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model_delta, name="model")
        results_summary.append({"run": "XGBoost_Delta_Forecast", **metrics})
        xgb_candidates["XGBoost_Delta_Forecast"] = (model_delta, "delta_from_lag1", metrics["mae"])

    results_df = pd.DataFrame(results_summary).sort_values("mae")
    print("MLFLOW EXPERIMENT COMPARISON:")
    print(results_df.to_string(index=False))

    # Pick best ML model 
    best_xgb_name = min(xgb_candidates, key=lambda k: xgb_candidates[k][2])
    best_model, target_formulation, best_mae = xgb_candidates[best_xgb_name]

    model_artifact_path = MODELS_DIR / "best_xgb_model.json"
    best_model.save_model(model_artifact_path)

    metadata = {
        "best_run": best_xgb_name,
        "target_formulation": target_formulation,
        "best_test_mae": best_mae,
        "split_date": SPLIT_DATE,
        "feature_cols": FEATURE_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "categories": {col: df[col].cat.categories.tolist() for col in CATEGORICAL_COLS},
        "metrics": results_df.to_dict(orient="records"),
    }
    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    importances = pd.Series(best_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print(f"\nTOP 10 FEATURE IMPORTANCES ({best_xgb_name}):")
    print(importances.head(10).round(4).to_string())
    print(f"\nSaved best ML model ({best_xgb_name}, formulation={target_formulation}) to: {model_artifact_path}")


if __name__ == "__main__":
    run_training()