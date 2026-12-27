"""Production FastAPI service for India District-Level Crop Yield Prediction."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from crop_yield.predict import CropYieldPredictor

app = FastAPI(
    title="India Crop Yield Predictor API",
    version="1.0.0",
    description=(
        "Leak-free hierarchical spatiotemporal ensemble (LightGBM + XGBoost + CatBoost + Ridge) "
        "with Mondrian conformal 80%/90% prediction intervals and local TreeSHAP explanations."
    ),
)


@lru_cache(maxsize=1)
def get_predictor() -> CropYieldPredictor:
    return CropYieldPredictor()


class PredictRequest(BaseModel):
    state: str = Field(..., examples=["Punjab"])
    district: str = Field(..., examples=["LUDHIANA"])
    crop: str = Field(..., examples=["Wheat"])
    season: str = Field(..., examples=["Rabi"])
    area_ha: float = Field(..., gt=0, examples=[250000.0])
    year_start: int | None = Field(default=None, ge=1998, le=2035, examples=[2020])
    include_shap: bool = Field(default=True)


class BatchPredictRequest(BaseModel):
    records: list[PredictRequest] = Field(..., min_length=1, max_length=5000)


@app.get("/health")
def health() -> dict[str, Any]:
    pred = get_predictor()
    return {
        "status": "ok",
        "model_version": pred.version,
        "trained_through_year": pred.trained_through_year,
        "n_features": len(pred.feature_cols),
        "ensemble_weights": pred.weights,
    }


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    pred = get_predictor()
    return pred.catalog


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    summary = CropYieldPredictor.load_summary_metrics()
    if not summary:
        raise HTTPException(status_code=404, detail="Training summary metrics not found.")
    return summary


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    pred = get_predictor()
    try:
        return pred.predict_one(
            state=req.state,
            district=req.district,
            crop=req.crop,
            season=req.season,
            area_ha=req.area_ha,
            year_start=req.year_start,
            include_shap=req.include_shap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/batch")
def predict_batch(req: BatchPredictRequest) -> dict[str, Any]:
    pred = get_predictor()
    try:
        results = pred.predict_batch([r.model_dump() for r in req.records])
        return {"count": len(results), "predictions": results}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/history")
def history(
    state: str = Query(...),
    district: str = Query(...),
    crop: str = Query(...),
    season: str = Query(...),
) -> dict[str, Any]:
    pred = get_predictor()
    series = pred.get_history_series(state, district, crop, season)
    return {"count": len(series), "series": series}
