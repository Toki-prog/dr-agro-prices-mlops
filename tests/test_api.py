from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["model_run"] == "XGBoost_Delta_Forecast"
    assert payload["target_formulation"] == "delta_from_lag1"


def test_products_endpoint() -> None:
    response = client.get("/products")
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_eligible_products"] == 68
    assert len(payload["products"]) == 68
    first_product = payload["products"][0]
    assert "product_name" in first_product
    assert "last_price_dop" in first_product


def test_predict_next_biweekly_valid() -> None:
    request_body = {
        "product_name": "Arroz (Selecto), primera",
        "target_year": 2026,
        "target_month": 12,
        "target_biweekly_index": 1,
    }
    response = client.post("/predict/next-biweekly", json=request_body)
    assert response.status_code == 200
    data = response.json()
    assert data["product_name"] == "Arroz (Selecto), primera"
    assert data["category"] == "Cereales"
    assert data["retail_unit"] == "lb"
    assert data["predicted_retail_price_dop"] > 0
    assert data["model_version"] == "XGBoost_Delta_Forecast"


def test_predict_next_biweekly_not_found() -> None:
    request_body = {
        "product_name": "Non Existent Commodity DR",
        "target_year": 2026,
        "target_month": 12,
        "target_biweekly_index": 1,
    }
    response = client.post("/predict/next-biweekly", json=request_body)
    assert response.status_code == 404