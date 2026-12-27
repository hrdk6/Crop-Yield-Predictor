"""Production inference engine loading the serialized model bundle, conformal calibrator, and SHAP explainer."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from crop_yield.config import PROJECT_ROOT
from crop_yield.models import prepare_catboost_matrix, prepare_tree_matrix

DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "artifacts" / "models" / "production_bundle.joblib"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "artifacts" / "data" / "history_lookup.parquet"
DEFAULT_HISTORY_GZ_PATH = PROJECT_ROOT / "artifacts" / "data" / "history_dcs.json.gz"
DEFAULT_METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"


class CropYieldPredictor:
    """Thread-safe production predictor with uncertainty intervals and local TreeSHAP explanations."""

    def __init__(
        self,
        bundle_path: Path | str = DEFAULT_BUNDLE_PATH,
        history_path: Path | str = DEFAULT_HISTORY_PATH,
        history_gz_path: Path | str = DEFAULT_HISTORY_GZ_PATH,
    ) -> None:
        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {self.bundle_path}. Run `python run_pipeline.py` first."
            )
        bundle = joblib.load(self.bundle_path)
        self.version: str = bundle["version"]
        self.feature_cols: list[str] = bundle["feature_cols"]
        self.cat_categories: dict[str, list[str]] = bundle["cat_categories"]
        self.cat_cols: list[str] = bundle["cat_cols"]
        self.models: dict[str, Any] = bundle["models"]
        self.weights: dict[str, float] = bundle["weights"]
        self.engine = bundle["feature_engine"]
        self.conformal = bundle["conformal"]
        self.catalog: dict[str, Any] = bundle["catalog"]
        self.trained_through_year: int = int(bundle["trained_through_year"])

        self.shap_explainer = shap.TreeExplainer(self.models["lgb_res_l2"])
        self.history_dcs: dict[str, list[list[float | int]]] | None = None
        self.history_df: pd.DataFrame | None = None
        gz_p = Path(history_gz_path)
        if gz_p.exists():
            with gzip.open(gz_p, "rt", encoding="utf-8") as f:
                self.history_dcs = json.load(f)
        elif Path(history_path).exists():
            self.history_df = pd.read_parquet(history_path)

    def resolve_unit(self, crop: str) -> str:
        return str(self.catalog["crop_unit_map"].get(crop, "Tonnes"))

    def _predict_log_components(self, feat_df: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        anchor = feat_df["anchor_prior"].to_numpy(dtype=np.float64)
        x_tree, _, _ = prepare_tree_matrix(feat_df, self.feature_cols, cat_categories=self.cat_categories)
        x_cb, _ = prepare_catboost_matrix(feat_df, self.feature_cols)

        comp: dict[str, np.ndarray] = {}
        if "ridge_res" in self.models:
            comp["ridge_res"] = anchor + self.models["ridge_res"].predict(feat_df[self.feature_cols])
        if "lgb_res_l2" in self.models:
            comp["lgb_res_l2"] = anchor + self.models["lgb_res_l2"].predict(x_tree)
        if "lgb_res_huber" in self.models:
            comp["lgb_res_huber"] = anchor + self.models["lgb_res_huber"].predict(x_tree)
        if "lgb_direct" in self.models:
            comp["lgb_direct"] = self.models["lgb_direct"].predict(x_tree)
        if "xgb_res" in self.models:
            comp["xgb_res"] = anchor + self.models["xgb_res"].predict(x_tree)
        if "cat_res" in self.models:
            comp["cat_res"] = anchor + self.models["cat_res"].predict(x_cb)

        ens_log = np.zeros(len(feat_df), dtype=np.float64)
        for k, w in self.weights.items():
            ens_log += float(w) * comp[k]
        ens_log = np.clip(ens_log, 0.0, 12.0)
        return ens_log, comp

    def _confidence_badge(self, hist_n: float, years_gap: float, dist_known: bool, crop_known: bool) -> dict[str, str]:
        if not crop_known:
            return {
                "level": "Low (Unseen Crop)",
                "reason": "Crop was not present in training history; prediction relies on unit-level fallback prior.",
            }
        if not dist_known or hist_n < 1:
            return {
                "level": "Moderate-Low (Cold-Start)",
                "reason": "No historical record for this District-Crop-Season combination; empirical Bayes falls back to State/India priors.",
            }
        if hist_n >= 8 and (math.isnan(years_gap) or years_gap <= 2):
            return {
                "level": "High",
                "reason": f"{int(hist_n)} historical seasons observed with recent coverage.",
            }
        return {
            "level": "Moderate",
            "reason": f"{int(hist_n)} historical seasons observed"
            + (f" (last observed {int(years_gap)} yr ago)." if not math.isnan(years_gap) else "."),
        }

    def predict_one(
        self,
        state: str,
        district: str,
        crop: str,
        season: str,
        area_ha: float,
        year_start: int | None = None,
        include_shap: bool = True,
    ) -> dict[str, Any]:
        """Predict crop yield + 80%/90% conformal intervals + total production + local SHAP drivers."""
        if area_ha <= 0:
            raise ValueError("area_ha must be strictly positive.")
        state_c = state.strip()
        district_c = district.strip()
        crop_c = crop.strip()
        season_c = season.strip()
        unit = self.resolve_unit(crop_c)
        target_yr = int(year_start) if year_start is not None else (self.trained_through_year + 1)
        is_agg = 1 if crop_c in self.catalog.get("aggregate_crops", []) else 0

        query_df = pd.DataFrame(
            [
                {
                    "State": state_c,
                    "District": district_c,
                    "Crop": crop_c,
                    "Season": season_c,
                    "Production Units": unit,
                    "year_start": target_yr,
                    "Area": float(area_ha),
                    "is_aggregate_crop": is_agg,
                }
            ]
        )
        feat_df = self.engine.transform_batch(query_df)
        ens_log, comp_logs = self._predict_log_components(feat_df)
        lo80, hi80 = self.conformal.predict_interval(feat_df, ens_log, alpha=0.20, asymmetric=True)
        lo90, hi90 = self.conformal.predict_interval(feat_df, ens_log, alpha=0.10, asymmetric=True)

        pred_yield = float(np.expm1(ens_log[0]))
        anchor_yield = float(np.expm1(np.clip(feat_df["anchor_prior"].iloc[0], 0.0, 12.0)))
        hist_n = float(feat_df["dcs_hist_count"].iloc[0])
        years_gap = float(feat_df["dcs_years_since_last"].iloc[0])
        dist_known = (state_c, district_c) in self.engine.known_districts
        crop_known = crop_c in self.engine.known_crops

        warnings_list: list[str] = []
        if is_agg:
            warnings_list.append(f"'{crop_c}' is an aggregate reporting category rather than a single cultivar.")
        if target_yr > self.trained_through_year + 1:
            warnings_list.append(
                f"Multi-step forecast ({target_yr}-{str(target_yr + 1)[-2:]}) beyond {self.trained_through_year}-{str(self.trained_through_year + 1)[-2:]} history: uncertainty may exceed nominal coverage."
            )
        if not dist_known:
            warnings_list.append(f"District '{district_c}' in '{state_c}' is unseen in history; cold-start hierarchical fallback applied.")
        if crop_c in self.catalog.get("crop_seasons", {}) and season_c not in self.catalog["crop_seasons"][crop_c]:
            warnings_list.append(
                f"'{crop_c}' has not historically been reported in '{season_c}' season (typical: {', '.join(self.catalog['crop_seasons'][crop_c])})."
            )
        if unit != "Tonnes":
            warnings_list.append(f"Note native unit: {crop_c} is officially reported in {unit}/Hectare (not Tonnes/Hectare).")

        result: dict[str, Any] = {
            "input": {
                "state": state_c,
                "district": district_c,
                "crop": crop_c,
                "season": season_c,
                "area_ha": float(area_ha),
                "year_start": target_yr,
                "year_label": f"{target_yr}-{str(target_yr + 1)[-2:]}",
            },
            "unit": f"{unit}/Hectare",
            "production_unit": unit,
            "predicted_yield": round(pred_yield, 4),
            "anchor_prior_yield": round(anchor_yield, 4),
            "delta_vs_anchor_pct": round(100.0 * (pred_yield - anchor_yield) / max(anchor_yield, 1e-6), 2),
            "interval_80": {"low": round(float(lo80[0]), 4), "high": round(float(hi80[0]), 4)},
            "interval_90": {"low": round(float(lo90[0]), 4), "high": round(float(hi90[0]), 4)},
            "estimated_total_production": {
                "point": round(pred_yield * float(area_ha), 2),
                "low_90": round(float(lo90[0]) * float(area_ha), 2),
                "high_90": round(float(hi90[0]) * float(area_ha), 2),
                "unit": unit,
            },
            "model_components_yield": {
                k: round(float(np.expm1(np.clip(v[0], 0.0, 12.0))), 4) for k, v in comp_logs.items()
            },
            "confidence": self._confidence_badge(hist_n, years_gap, dist_known, crop_known),
            "history_count_dcs": int(hist_n),
            "warnings": warnings_list,
        }

        if include_shap:
            x_tree, _, _ = prepare_tree_matrix(feat_df, self.feature_cols, cat_categories=self.cat_categories)
            sv = self.shap_explainer.shap_values(x_tree)
            if isinstance(sv, list):
                sv = sv[0]
            row_sv = np.asarray(sv[0], dtype=np.float64)
            order = np.argsort(np.abs(row_sv))[::-1][:10]
            drivers = []
            for j in order:
                fname = self.feature_cols[j]
                fval = feat_df[fname].iloc[0]
                if isinstance(fval, (float, np.floating)) and math.isnan(float(fval)):
                    val_out: Any = None
                elif isinstance(fval, (np.floating, np.integer)):
                    val_out = round(float(fval), 4)
                else:
                    val_out = str(fval)
                drivers.append(
                    {
                        "feature": fname,
                        "value": val_out,
                        "shap_log_delta": round(float(row_sv[j]), 5),
                        "approx_pct_effect": round(float(100.0 * (math.exp(row_sv[j]) - 1.0)), 2),
                    }
                )
            result["top_shap_drivers"] = drivers

        return result

    def predict_batch(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Batch prediction for CSV upload or API batch endpoint (fast vectorized path)."""
        if not records:
            return []
        rows = []
        for r in records:
            crop_c = str(r["crop"]).strip()
            yr = int(r["year_start"]) if r.get("year_start") is not None else (self.trained_through_year + 1)
            area_ha = float(r["area_ha"])
            if area_ha <= 0:
                raise ValueError(f"area_ha must be positive, got {area_ha}")
            rows.append(
                {
                    "State": str(r["state"]).strip(),
                    "District": str(r["district"]).strip(),
                    "Crop": crop_c,
                    "Season": str(r["season"]).strip(),
                    "Production Units": self.resolve_unit(crop_c),
                    "year_start": yr,
                    "Area": area_ha,
                    "is_aggregate_crop": 1 if crop_c in self.catalog.get("aggregate_crops", []) else 0,
                }
            )
        q_df = pd.DataFrame(rows)
        feat_df = self.engine.transform_batch(q_df)
        ens_log, _ = self._predict_log_components(feat_df)
        lo80, hi80 = self.conformal.predict_interval(feat_df, ens_log, alpha=0.20, asymmetric=True)
        lo90, hi90 = self.conformal.predict_interval(feat_df, ens_log, alpha=0.10, asymmetric=True)
        pred_yield = np.expm1(ens_log)
        anchor_yield = np.expm1(np.clip(feat_df["anchor_prior"].to_numpy(dtype=np.float64), 0.0, 12.0))

        out = []
        for i, row in enumerate(rows):
            unit = row["Production Units"]
            py = float(pred_yield[i])
            out.append(
                {
                    "state": row["State"],
                    "district": row["District"],
                    "crop": row["Crop"],
                    "season": row["Season"],
                    "year_start": row["year_start"],
                    "area_ha": row["Area"],
                    "production_unit": unit,
                    "predicted_yield": round(py, 4),
                    "anchor_prior_yield": round(float(anchor_yield[i]), 4),
                    "pi80_low": round(float(lo80[i]), 4),
                    "pi80_high": round(float(hi80[i]), 4),
                    "pi90_low": round(float(lo90[i]), 4),
                    "pi90_high": round(float(hi90[i]), 4),
                    "estimated_production": round(py * row["Area"], 2),
                    "history_count_dcs": int(feat_df["dcs_hist_count"].iloc[i]),
                }
            )
        return out

    def get_history_series(self, state: str, district: str, crop: str, season: str) -> list[dict[str, Any]]:
        """Return historical district-crop-season series for sparklines and comparison."""
        s, d, c, se = state.strip(), district.strip(), crop.strip(), season.strip()
        if self.history_dcs is not None:
            rows = self.history_dcs.get(f"{s}|{d}|{c}|{se}", [])
            unit = self.resolve_unit(c)
            return [
                {
                    "Year": f"{int(r[0])}-{str(int(r[0]) + 1)[-2:]}",
                    "year_start": int(r[0]),
                    "Area": float(r[1]),
                    "Production": round(float(r[1]) * float(r[2]), 2),
                    "Yield": float(r[2]),
                    "Production Units": unit,
                }
                for r in rows
            ]
        if self.history_df is None:
            return []
        m = (
            (self.history_df["State"] == s)
            & (self.history_df["District"] == d)
            & (self.history_df["Crop"] == c)
            & (self.history_df["Season"] == se)
        )
        sub = self.history_df.loc[m].sort_values("year_start")
        return sub[["Year", "year_start", "Area", "Production", "Yield", "Production Units"]].to_dict(
            orient="records"
        )

    @staticmethod
    def load_summary_metrics(metrics_dir: Path = DEFAULT_METRICS_DIR) -> dict[str, Any]:
        path = metrics_dir / "training_summary.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))
