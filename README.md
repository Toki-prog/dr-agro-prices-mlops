<div align="center">

# dr-agro-prices-mlops

**End-to-end data engineering, applied statistics, and biweekly price forecasting for agricultural commodities in the Dominican Republic (2017–2026)**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-ETL-FFF000?logo=duckdb&logoColor=black)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-EB5E28)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

</div>

---

## Overview

This project turns raw government price reports (wholesale and retail, 2017–2026) into a reproducible machine learning system: a SQL-based ETL pipeline, a statistical analysis of market behavior, a leakage-safe feature store, an experiment-tracked forecasting model, and a REST API that serves biweekly retail price predictions.

**Highlights**

- **13,369** clean price records across **332** products, processed with DuckDB and stored as Parquet.
- **Statistical analysis** of supermarket vs. traditional-market markups and wholesale-to-retail price transmission, using non-parametric tests and bootstrap confidence intervals.
- **Out-of-time evaluation** on `1,752` unseen future observations, with every run logged in MLflow.
- **Residual target formulation** (`Δy = yₜ − yₜ₋₁`) that outperforms both the persistence baseline and direct regression.
- **Production-style API** with FastAPI and an automated `pytest` suite.

---

## Table of Contents

- [Architecture](#architecture)
- [Key Statistical Findings](#key-statistical-findings)
- [Model Evaluation](#model-evaluation)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Limitations and Future Work](#limitations-and-future-work)

---

## Architecture

```text
Raw Gov CSVs (Wholesale + Retail, 2017–2026)
        │
        ▼  src/ingest_duckdb.py
DuckDB SQL ETL (schema normalization, date reconstruction, deduplication)
        │
        ▼
data/processed/agro_prices_clean.parquet   (13,369 records · 332 products)
        │
        ├──▶ src/statistical_eda.py ──▶ Wilcoxon paired test, bootstrap CI, Spearman/Pearson
        │
        ▼  src/feature_engineering.py
DuckDB window functions (lags, rolling stats, cyclical seasonality, wholesale momentum)
        │
        ▼
data/processed/agro_features.parquet       (9,203 modeling rows · 68 staple commodities)
        │
        ▼  src/train_mlflow.py
Temporal out-of-time split + MLflow tracking (SQLite backend)
        │
        ▼
models/best_xgb_model.json                 (XGBoost_Delta_Forecast · L1 objective)
        │
        ▼  src/api.py
FastAPI REST service (/health, /products, /predict/next-biweekly)
```

---

## Key Statistical Findings

### 1. Supermarket vs. traditional market markup

Based on `n = 9,704` paired product-date observations:

| Channel | Average price (DOP) |
| --- | --- |
| Mercado Nuevo (traditional) | RD$54.67 |
| Supermarkets | RD$78.20 |

- **Mean markup:** `+RD$23.52` (`+43.0%`)
- **95% bootstrap CI:** `[RD$22.75, RD$24.32]`
- **Wilcoxon signed-rank test:** $p < 10^{-16}$

### 2. Wholesale-to-retail price transmission

Based on `n = 10,157` matched records, wholesale and retail prices show a statistically significant positive correlation:

| Metric | Value |
| --- | --- |
| Pearson $r$ | 0.3803 |
| Spearman $\rho$ | 0.3673 |
| p-value | $< 10^{-16}$ |

### 3. Volatility segmentation

| Segment | Examples | IQR (DOP) | Behavior |
| --- | --- | --- | --- |
| Stored / imported staples | `Habichuela blanca Importada`, `Arroz Selecto` | 4.07 – 10.74 | Low dispersion |
| Short-cycle fresh produce | `Espinaca Pack Choi`, `Cereza` | 51.62 – 74.44 | Right-skewed supply shocks |

---

## Model Evaluation

The model is evaluated strictly **out of time**:

| Split | Period | Observations |
| --- | --- | --- |
| Train | `2019-11-01` → `2025-06-15` | 7,451 |
| Test | `2025-07-01` → `2026-11-15` | 1,752 |

| MLflow run | Target formulation | MAE (DOP) | RMSE (DOP) | MAPE (%) |
| --- | --- | --- | --- | --- |
| **`XGBoost_Delta_Forecast`** | **Residual ($\Delta y_t = y_t - y_{t-1}$), L1 loss** | **3.7179** | **8.0126** | **5.2933** |
| `Baseline_Naive_Lag1` | Persistence ($\hat{y}_t = y_{t-1}$) | 3.7200 | 8.2672 | 5.3139 |
| `XGBoost_Direct_Tuned` | Direct price level ($y_t$) | 4.6871 | 9.1558 | 6.2813 |

**Takeaways**

- Predicting the first-difference residual with `reg:absoluteerror` overcomes the extrapolation limits of tree-based models under food inflation.
- Compared with direct regression, the residual model reduces MAE by about **20.7%**, RMSE by **12.5%**, and MAPE by **15.7%**.
- Compared with the persistence baseline, the gain is small on MAE and MAPE but clearer on RMSE (about **3.1%** lower), meaning the model mainly helps on larger price moves.

---

## Tech Stack

| Layer | Tools |
| --- | --- |
| Data engineering | DuckDB, Apache Parquet, pandas, PyArrow |
| Statistics | SciPy, NumPy |
| Modeling | XGBoost, scikit-learn |
| Experiment tracking | MLflow (SQLite backend) |
| Serving | FastAPI, Uvicorn, Pydantic |
| Testing | pytest, httpx |

---

## Project Structure

```text
dr-agro-prices-mlops/
├── data/
│   └── processed/
│       ├── agro_prices_clean.parquet
│       └── agro_features.parquet
├── models/
│   └── best_xgb_model.json
├── src/
│   ├── ingest_duckdb.py
│   ├── statistical_eda.py
│   ├── feature_engineering.py
│   ├── train_mlflow.py
│   └── api.py
├── tests/
│   └── test_api.py
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- The raw government CSV files placed in the data directory expected by `src/ingest_duckdb.py`

### Installation

```bash
git clone https://github.com/Toki-prog/dr-agro-prices-mlops.git
cd dr-agro-prices-mlops
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the pipeline

```bash
python src/ingest_duckdb.py
python src/statistical_eda.py
python src/feature_engineering.py
python src/train_mlflow.py
```

### Explore experiments (optional)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Start the API

```bash
uvicorn src.api:app --reload
```

Interactive Swagger documentation is available at <http://127.0.0.1:8000/docs>.

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, active model run, and target formulation |
| `GET` | `/products` | The 68 eligible staple commodities with their last observed price (DOP) |
| `POST` | `/predict/next-biweekly` | Retail price forecast for a product and target biweekly period |

### Example request

```bash
curl -X POST "http://127.0.0.1:8000/predict/next-biweekly" \
  -H "Content-Type: application/json" \
  -d '{
        "product_name": "Arroz (Selecto), primera",
        "target_year": 2026,
        "target_month": 12,
        "target_biweekly_index": 1
      }'
```

The response includes `product_name`, `category`, `retail_unit`, `predicted_retail_price_dop`, and `model_version`. Requesting a product outside the eligible list returns HTTP `404`.

---

## Testing

```bash
pytest tests/test_api.py -v
```

The suite uses FastAPI's `TestClient`, so no running server is required. It covers `/health`, `/products`, a valid prediction, and the 404 error path.

---

## Limitations and Future Work

- The model covers **68 staple commodities** with enough history; products with sparse records are excluded.
- Gains over the persistence baseline are modest on MAE and MAPE, which is expected for slow-moving staple prices.
- Wholesale-retail correlation is moderate, so wholesale features add signal but do not explain retail prices on their own.
- Possible next steps: add exogenous drivers (exchange rate, fuel prices, weather), prediction intervals, a Docker image, and CI with GitHub Actions.

---

## Data Source

Wholesale and retail price reports published by Dominican Republic government agencies (2017–2026). Verify the source's terms of use before redistributing raw data.

---

## License

Add a license of your choice (for example, MIT) as a `LICENSE` file in the repository root.

---

## Author

**Juan Antonio Perez Crespo** · [LinkedIn](https://www.linkedin.com/in/juan-perez-ai/) · [GitHub](https://github.com/Toki-prog)