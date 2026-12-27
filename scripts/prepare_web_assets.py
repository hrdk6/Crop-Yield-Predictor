"""Export compact CDN JSON datasets, publication images, and indexed SQLite history lookup for Vercel deployment."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "artifacts" / "data"
METRICS_DIR = ROOT / "artifacts" / "metrics"
FIGURES_DIR = ROOT / "artifacts" / "figures"
MODELS_DIR = ROOT / "artifacts" / "models"
PUBLIC_DIR = ROOT / "public"


def build_history_json_gz(hist_df: pd.DataFrame, out_path: Path) -> int:
    df = hist_df.sort_values("year_start")
    out: dict[str, list[list[float | int]]] = {}
    for (s, d, c, se), g in df.groupby(["State", "District", "Crop", "Season"], sort=False):
        out[f"{s}|{d}|{c}|{se}"] = [
            [int(y), round(float(a), 1), round(float(v), 4)]
            for y, a, v in zip(g["year_start"], g["Area"], g["Yield"], strict=True)
        ]
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(out, f, separators=(",", ":"))
    return len(out)


def sanitize_records(df: pd.DataFrame) -> list[dict]:
    records = df.to_dict(orient="records")
    clean = []
    for row in records:
        out = {}
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                out[k] = None if (np.isnan(v) or np.isinf(v)) else round(float(v), 5)
            elif isinstance(v, (np.integer,)):
                out[k] = int(v)
            else:
                out[k] = v
        clean.append(out)
    return clean


def build_explorer_json(hist_df: pd.DataFrame, out_path: Path) -> None:
    df = hist_df.loc[hist_df["year_start"] < 2020].copy()
    crops_out: dict[str, dict] = {}
    for crop, g in df.groupby("Crop", sort=True):
        unit = str(g["Production Units"].iloc[0])
        nat = g.groupby("year_start", as_index=False).agg(prod=("Production", "sum"), area=("Area", "sum"))
        nat["yield"] = nat["prod"] / nat["area"].replace(0, np.nan)
        nat = nat.sort_values("year_start")

        st = g.groupby("State", as_index=False).agg(
            prod=("Production", "sum"),
            area=("Area", "sum"),
            records=("Yield", "size"),
        )
        st["yield"] = st["prod"] / st["area"].replace(0, np.nan)
        min_rec = 10 if len(st) > 5 else 1
        st = st[st["records"] >= min_rec].sort_values("yield", ascending=False).head(15)

        crops_out[str(crop)] = {
            "unit": unit,
            "total_records": int(len(g)),
            "total_area_mha": round(float(g["Area"].sum() / 1e6), 3),
            "median_yield": round(float(g["Yield"].median()), 4),
            "trend": {
                "years": [int(y) for y in nat["year_start"].tolist()],
                "yields": [round(float(v), 4) for v in nat["yield"].fillna(0).tolist()],
                "area_mha": [round(float(a / 1e6), 4) for a in nat["area"].tolist()],
            },
            "top_states": [
                {
                    "state": str(r["State"]),
                    "yield": round(float(r["yield"]), 4),
                    "records": int(r["records"]),
                    "area_mha": round(float(r["area"] / 1e6), 3),
                }
                for _, r in st.iterrows()
            ],
        }

    payload = {"crops": crops_out}
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def build_reports_json(out_path: Path) -> None:
    def load_j(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def load_c(path: Path) -> list[dict]:
        return sanitize_records(pd.read_csv(path)) if path.exists() else []

    payload = {
        "training_summary": load_j(METRICS_DIR / "training_summary.json"),
        "data_quality": load_j(DATA_DIR / "data_quality_report.json"),
        "eda_summary": load_j(METRICS_DIR / "eda_summary.json"),
        "weather_shock": load_j(METRICS_DIR / "weather_shock_analysis.json"),
        "forward_audit_2020_21": load_j(METRICS_DIR / "forward_audit_2020_21.json"),
        "shap_summary": load_j(METRICS_DIR / "shap_summary.json"),
        "spatial_cold_start_cv": load_j(METRICS_DIR / "spatial_cold_start_cv.json"),
        "cv_leaderboard": load_c(METRICS_DIR / "cv_model_comparison.csv"),
        "test_leaderboard": load_c(METRICS_DIR / "test_2019_20_leaderboard.csv"),
        "feature_ablation": load_c(METRICS_DIR / "feature_ablation.csv"),
        "per_crop_test": load_c(METRICS_DIR / "test_2019_20_per_crop.csv"),
        "slice_area": load_c(METRICS_DIR / "test_2019_20_slice_by_area_bucket.csv"),
        "slice_history": load_c(METRICS_DIR / "test_2019_20_slice_by_history_bucket.csv"),
        "slice_season": load_c(METRICS_DIR / "test_2019_20_slice_by_season.csv"),
        "worst_errors": load_c(METRICS_DIR / "test_2019_20_worst_errors.csv")[:30],
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    (PUBLIC_DIR / "data").mkdir(parents=True, exist_ok=True)
    (PUBLIC_DIR / "assets").mkdir(parents=True, exist_ok=True)

    hist_df = pd.read_parquet(DATA_DIR / "history_lookup.parquet")
    out_gz = DATA_DIR / "history_dcs.json.gz"
    n_keys = build_history_json_gz(hist_df, out_gz)
    print(f"Gzipped DCS history JSON: {out_gz} ({n_keys:,} keys, {out_gz.stat().st_size / (1024 * 1024):.2f} MB)")

    build_explorer_json(hist_df, PUBLIC_DIR / "data" / "explorer.json")
    print(f"Explorer JSON: {(PUBLIC_DIR / 'data' / 'explorer.json').stat().st_size / 1024:.1f} KB")

    build_reports_json(PUBLIC_DIR / "data" / "reports.json")
    print(f"Reports JSON: {(PUBLIC_DIR / 'data' / 'reports.json').stat().st_size / 1024:.1f} KB")

    shutil.copy2(MODELS_DIR / "entity_catalog.json", PUBLIC_DIR / "data" / "catalog.json")
    print(f"Catalog JSON: {(PUBLIC_DIR / 'data' / 'catalog.json').stat().st_size / 1024:.1f} KB")

    copied = 0
    for png in sorted(FIGURES_DIR.glob("*.png")):
        shutil.copy2(png, PUBLIC_DIR / "assets" / png.name)
        copied += 1
    print(f"Copied {copied} publication figures to public/assets/")


if __name__ == "__main__":
    main()
