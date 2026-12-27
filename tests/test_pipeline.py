"""End-to-end integration tests for serialized model bundle, CropYieldPredictor, and FastAPI service."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from crop_yield.api import app
from crop_yield.predict import DEFAULT_BUNDLE_PATH, CropYieldPredictor


@pytest.mark.skipif(not DEFAULT_BUNDLE_PATH.exists(), reason="Trained bundle not yet generated.")
class TestProductionPredictor:
    def test_single_prediction_units_and_intervals(self) -> None:
        pred = CropYieldPredictor()
        for state, dist, crop, season, area, expected_unit in [
            ("Punjab", "LUDHIANA", "Wheat", "Rabi", 250000.0, "Tonnes"),
            ("Maharashtra", "JALGAON", "Cotton(lint)", "Kharif", 300000.0, "Bales"),
            ("Kerala", "KOZHIKODE", "Coconut", "Whole Year", 110000.0, "Nuts"),
            ("Laddakh", "KARGIL", "Other Cereals", "Kharif", 270.0, "Tonnes"),
        ]:
            out = pred.predict_one(state, dist, crop, season, area, year_start=2020, include_shap=True)
            assert out["production_unit"] == expected_unit
            assert math.isfinite(out["predicted_yield"]) and out["predicted_yield"] > 0
            assert out["interval_90"]["low"] <= out["interval_80"]["low"] <= out["predicted_yield"]
            assert out["predicted_yield"] <= out["interval_80"]["high"] <= out["interval_90"]["high"]
            assert out["estimated_total_production"]["point"] == pytest.approx(
                out["predicted_yield"] * area, rel=1e-3
            )
            assert len(out["top_shap_drivers"]) == 10

    def test_batch_matches_single_predictions(self) -> None:
        pred = CropYieldPredictor()
        records = [
            {"state": "Punjab", "district": "LUDHIANA", "crop": "Wheat", "season": "Rabi", "area_ha": 250000.0, "year_start": 2020},
            {"state": "Uttar Pradesh", "district": "MEERUT", "crop": "Sugarcane", "season": "Whole Year", "area_ha": 100000.0, "year_start": 2020},
        ]
        batch = pred.predict_batch(records)
        assert len(batch) == 2
        for rec, b_out in zip(records, batch, strict=True):
            s_out = pred.predict_one(**rec, include_shap=False)
            assert b_out["predicted_yield"] == pytest.approx(s_out["predicted_yield"], rel=1e-4)
            assert b_out["pi90_low"] == pytest.approx(s_out["interval_90"]["low"], rel=1e-4)
            assert b_out["pi90_high"] == pytest.approx(s_out["interval_90"]["high"], rel=1e-4)

    def test_invalid_area_raises(self) -> None:
        pred = CropYieldPredictor()
        with pytest.raises(ValueError, match="positive"):
            pred.predict_one("Punjab", "LUDHIANA", "Wheat", "Rabi", -5.0)

    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        meta = client.get("/metadata")
        assert meta.status_code == 200
        assert "Wheat" in meta.json()["crops"]

        p = client.post(
            "/predict",
            json={
                "state": "Punjab",
                "district": "LUDHIANA",
                "crop": "Wheat",
                "season": "Rabi",
                "area_ha": 200000,
                "year_start": 2020,
            },
        )
        assert p.status_code == 200
        body = p.json()
        assert body["production_unit"] == "Tonnes"
        assert body["predicted_yield"] > 0

        b = client.post(
            "/predict/batch",
            json={
                "records": [
                    {"state": "Punjab", "district": "LUDHIANA", "crop": "Wheat", "season": "Rabi", "area_ha": 200000, "year_start": 2020},
                    {"state": "Kerala", "district": "KOZHIKODE", "crop": "Coconut", "season": "Whole Year", "area_ha": 100000, "year_start": 2020},
                ]
            },
        )
        assert b.status_code == 200
        assert b.json()["count"] == 2

        hist = client.get("/history", params={"state": "Punjab", "district": "LUDHIANA", "crop": "Wheat", "season": "Rabi"})
        assert hist.status_code == 200
        assert hist.json()["count"] > 10

        bad = client.post(
            "/predict",
            json={"state": "Punjab", "district": "LUDHIANA", "crop": "Wheat", "season": "Rabi", "area_ha": -10},
        )
        assert bad.status_code == 422
