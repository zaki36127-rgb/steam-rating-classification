from contextlib import asynccontextmanager
import os
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "model_rating_steam.pkl"


class ModelBundleState:
    """Holds the loaded joblib bundle in memory for the lifetime of the app."""

    def __init__(self) -> None:
        self.bundle: dict[str, Any] = {}
        self.features: list[str] = []
        self.genres: list[str] = []
        self.platforms: list[str] = []
        self.categories: list[str] = []
        self.models: dict[str, Any] = {}
        self.label_classes: list[str] = ["Rendah", "Sedang", "Tinggi"]
        self.metrics: dict[str, dict[str, float]] = {}

    def load(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model bundle not found at: {model_path}")

        loaded = joblib.load(model_path)
        self.bundle = loaded
        self.features = [str(f) for f in loaded["fitur"]]
        self.genres = [f for f in self.features if f.startswith("genre_")]
        self.platforms = [f for f in self.features if f.startswith("plat_")]
        self.categories = [f for f in self.features if f.startswith("cat_")]

        raw_models = loaded.get("models")
        if raw_models:
            self.models = dict(raw_models)
        elif "model" in loaded:
            self.models = {"Default Model": loaded["model"]}
        else:
            raise ValueError("Model bundle does not contain 'models' or 'model'.")

        raw_classes = loaded.get("label_classes")
        if raw_classes:
            self.label_classes = [str(c) for c in raw_classes]

        raw_metrics = loaded.get("metrics", {})
        self.metrics = {
            str(name): {
                "accuracy": float(vals.get("accuracy", 0.0)),
                "f1_macro": float(vals.get("f1_macro", 0.0)),
            }
            for name, vals in raw_metrics.items()
        }


state = ModelBundleState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    state.load(model_path)
    yield


app = FastAPI(
    title="Cari Game Steam API",
    description="FastAPI inference service for Steam game rating prediction.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CompareRequest(BaseModel):
    price: float = Field(..., ge=0.0, le=1000.0)
    required_age: Literal[0, 3, 7, 12, 16, 18]
    achievements: int = Field(..., ge=0, le=10000)
    english: bool
    release_year: int = Field(..., ge=1970, le=2035)
    platforms: list[str] = Field(default_factory=list)
    genres: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)


class PredictRequest(CompareRequest):
    model: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    label: str
    probabilities: dict[str, float]
    model: str
    latency_ms: float


class SchemaResponse(BaseModel):
    features: list[str]
    genres: list[str]
    platforms: list[str]
    categories: list[str]
    models: list[str]
    classes: list[str]


def _ensure_loaded() -> None:
    if not state.features or not state.models:
        raise HTTPException(
            status_code=503,
            detail="Model bundle belum dimuat.",
        )


def _validate_feature_columns(payload: CompareRequest) -> None:
    genre_set = set(state.genres)
    plat_set = set(state.platforms)
    cat_set = set(state.categories)

    invalid_platforms = [p for p in payload.platforms if p not in plat_set]
    if invalid_platforms:
        raise HTTPException(
            status_code=422,
            detail=f"Platform tidak valid: {invalid_platforms}",
        )

    invalid_genres = [g for g in payload.genres if g not in genre_set]
    if invalid_genres:
        raise HTTPException(
            status_code=422,
            detail=f"Genre tidak valid: {invalid_genres}",
        )

    invalid_categories = [c for c in payload.categories if c not in cat_set]
    if invalid_categories:
        raise HTTPException(
            status_code=422,
            detail=f"Kategori tidak valid: {invalid_categories}",
        )


def _build_feature_vector(payload: CompareRequest) -> pd.DataFrame:
    row: dict[str, float | int] = {col: 0 for col in state.features}
    row["price"] = float(payload.price)
    row["required_age"] = int(payload.required_age)
    row["achievements"] = int(payload.achievements)
    row["english"] = 1 if payload.english else 0
    row["release_year"] = int(payload.release_year)

    for col in payload.platforms:
        row[col] = 1
    for col in payload.genres:
        row[col] = 1
    for col in payload.categories:
        row[col] = 1

    return pd.DataFrame([row], columns=state.features)


def _get_model_classes(model: Any) -> list[str]:
    raw_classes = list(model.classes_)
    if all(isinstance(c, (int, np.integer)) for c in raw_classes) and state.label_classes:
        return [str(state.label_classes[int(c)]) for c in raw_classes]
    return [str(c) for c in raw_classes]


def _run_model_prediction(model_name: str, input_df: pd.DataFrame) -> PredictResponse:
    if model_name not in state.models:
        raise HTTPException(
            status_code=422,
            detail=f"Model '{model_name}' tidak ditemukan. Pilihan: {list(state.models.keys())}",
        )

    estimator = state.models[model_name]
    start = time.perf_counter()

    classes = _get_model_classes(estimator)
    proba_arr = estimator.predict_proba(input_df)[0]
    raw_probs = {cls_name: float(prob) for cls_name, prob in zip(classes, proba_arr)}
    ordered_probs = {
        cls_name: round(raw_probs.get(cls_name, 0.0), 6)
        for cls_name in state.label_classes
    }

    raw_pred = estimator.predict(input_df)[0]
    if isinstance(raw_pred, (int, np.integer)) and state.label_classes:
        pred_label = str(state.label_classes[int(raw_pred)])
    else:
        pred_label = str(raw_pred)

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return PredictResponse(
        label=pred_label,
        probabilities=ordered_probs,
        model=model_name,
        latency_ms=latency_ms,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/schema", response_model=SchemaResponse)
def get_schema() -> SchemaResponse:
    _ensure_loaded()
    return SchemaResponse(
        features=state.features,
        genres=state.genres,
        platforms=state.platforms,
        categories=state.categories,
        models=list(state.models.keys()),
        classes=state.label_classes,
    )


@app.get("/api/v1/metrics")
def get_metrics() -> dict[str, dict[str, float]]:
    _ensure_loaded()
    return state.metrics


@app.post("/api/v1/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    _ensure_loaded()
    _validate_feature_columns(payload)
    input_df = _build_feature_vector(payload)
    return _run_model_prediction(payload.model, input_df)


@app.post("/api/v1/predict/compare", response_model=list[PredictResponse])
def predict_compare(payload: CompareRequest) -> list[PredictResponse]:
    _ensure_loaded()
    _validate_feature_columns(payload)
    input_df = _build_feature_vector(payload)
    return [_run_model_prediction(name, input_df) for name in state.models.keys()]
