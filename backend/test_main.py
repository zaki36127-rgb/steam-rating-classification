from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app  # noqa: E402


def test_health_and_schema_and_metrics() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        schema = client.get("/api/v1/schema")
        assert schema.status_code == 200
        data = schema.json()
        assert len(data["features"]) == 56
        assert len(data["models"]) == 4
        assert data["classes"] == ["Rendah", "Sedang", "Tinggi"]

        metrics = client.get("/api/v1/metrics")
        assert metrics.status_code == 200
        assert len(metrics.json()) == 4


def test_predict_and_compare_and_validation() -> None:
    payload = {
        "model": "XGBoost (Optuna)",
        "price": 7.99,
        "required_age": 0,
        "achievements": 25,
        "english": True,
        "release_year": 2019,
        "platforms": ["plat_windows"],
        "genres": ["genre_Indie"],
        "categories": ["cat_Single-player"],
    }
    with TestClient(app) as client:
        res = client.post("/api/v1/predict", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert body["label"] in ["Rendah", "Sedang", "Tinggi"]
        assert set(body["probabilities"].keys()) == {"Rendah", "Sedang", "Tinggi"}
        assert body["model"] == "XGBoost (Optuna)"

        compare_payload = {k: v for k, v in payload.items() if k != "model"}
        cmp_res = client.post("/api/v1/predict/compare", json=compare_payload)
        assert cmp_res.status_code == 200
        assert len(cmp_res.json()) == 4

        bad_payload = {**payload, "required_age": 99}
        bad_res = client.post("/api/v1/predict", json=bad_payload)
        assert bad_res.status_code == 422
