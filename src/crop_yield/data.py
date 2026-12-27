"""Data ingestion, strict hygiene validation, unit audit, and deterministic temporal splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crop_yield.config import ProjectConfig

REQUIRED_COLUMNS: tuple[str, ...] = (
    "State",
    "District",
    "Crop",
    "Year",
    "Season",
    "Area",
    "Area Units",
    "Production",
    "Production Units",
    "Yield",
)

KEY_COLUMNS: tuple[str, ...] = ("State", "District", "Crop", "Year", "Season")

# Columns that MUST NEVER appear in any model feature matrix.
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "Production",
        "Yield",
        "log1p_yield",
        "target",
        "target_resid",
        "is_zero_yield",
        "is_extreme_outlier_audit",
        "yield_recomputed",
    }
)

PRODUCTION_UNITS_ORDER: tuple[str, ...] = ("Tonnes", "Bales", "Nuts")


def parse_year_start(year_series: pd.Series) -> pd.Series:
    """Parse agricultural crop-year string like '2019-20' -> integer start year 2019."""
    extracted = year_series.astype(str).str.strip().str.slice(0, 4)
    parsed = pd.to_numeric(extracted, errors="raise").astype("int32")
    return parsed


def load_raw_dataset(csv_path: Path) -> pd.DataFrame:
    """Load raw CSV and validate required schema."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")
    return df


def clean_dataset(raw_df: pd.DataFrame, cfg: ProjectConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw CSV with full audit trail of every dropped or flagged record.

    Key data-integrity discoveries encoded here:
    1. 32 rows have blank Crop/Area/Production/Yield; 1 row has Season='nan' and blank metrics.
    2. 4,960 rows have missing Production (NaN) where upstream CSV imputed Yield=0.0.
       Those are unlabeled target rows, NOT true zero harvests — they are dropped and logged.
    3. 1,024 rows have explicit Production==0.0 and Yield==0.0. These are retained (honest
       evaluation!) and flagged via `is_zero_yield`.
    4. Area Units is always 'Hectare'; Production Units spans 'Tonnes' (52 crops),
       'Bales' (Cotton, Jute, Mesta), and 'Nuts' (Coconut).
    5. Zero duplicate (State, District, Crop, Year, Season) keys exist in raw data (asserted).
    """
    df = raw_df.copy()
    n_raw = len(df)

    # Normalize string columns cleanly (handles pandas 3 StringDtype + object safely).
    str_cols = ("State", "District", "Crop", "Year", "Season", "Area Units", "Production Units")
    for col in str_cols:
        cleaned = df[col].astype("string").str.strip()
        cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA})
        df[col] = cleaned

    # Numeric coercion checks.
    for col in ("Area", "Production", "Yield"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Audit missingness before dropping.
    raw_missing_counts = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    missing_crop = df["Crop"].isna()
    missing_season = df["Season"].isna()
    missing_area = df["Area"].isna() | (df["Area"] <= 0)
    missing_yield = df["Yield"].isna() | (df["Yield"] < 0)
    missing_prod = df["Production"].isna() | (df["Production"] < 0)
    missing_prod_zero_yield = df["Production"].isna() & (df["Yield"] == 0)

    # Verify exact Yield == Production / Area on rows with both present.
    both_valid = df["Production"].notna() & df["Area"].notna() & (df["Area"] > 0) & df["Yield"].notna()
    recomputed = df.loc[both_valid, "Production"] / df.loc[both_valid, "Area"]
    max_ratio_diff = float((df.loc[both_valid, "Yield"] - recomputed).abs().max())
    n_ratio_mismatch = int(((df.loc[both_valid, "Yield"] - recomputed).abs() > 1e-3).sum())

    # Drop invalid/unlabeled target rows.
    drop_structural = missing_crop | missing_season | missing_area | missing_yield
    if cfg.data.drop_missing_production:
        drop_mask = drop_structural | missing_prod
    else:
        drop_mask = drop_structural

    dropped_df = df.loc[drop_mask].copy()
    kept_df = df.loc[~drop_mask].copy()

    # Assert expected single area unit.
    unique_area_units = sorted(kept_df["Area Units"].dropna().unique().tolist())
    if unique_area_units != ["Hectare"]:
        raise ValueError(f"Unexpected Area Units: {unique_area_units}")

    # Assert composite key uniqueness.
    n_dups = int(kept_df.duplicated(subset=list(KEY_COLUMNS)).sum())
    if n_dups > 0:
        raise ValueError(f"Found {n_dups} duplicate (State, District, Crop, Year, Season) keys!")

    # Canonicalize string columns to standard Python str / numpy-backed object for wide library compat.
    for col in str_cols:
        kept_df[col] = kept_df[col].astype(str)

    # Derived metadata / target columns (explicitly forbidden from features where appropriate).
    kept_df["year_start"] = parse_year_start(kept_df["Year"])
    kept_df["year_idx"] = (kept_df["year_start"] - int(kept_df["year_start"].min())).astype("int16")
    kept_df["Area"] = kept_df["Area"].astype("float64")
    kept_df["Production"] = kept_df["Production"].astype("float64")
    kept_df["Yield"] = kept_df["Yield"].astype("float64")
    kept_df["log1p_yield"] = np.log1p(kept_df["Yield"]).astype("float64")
    kept_df["log1p_area"] = np.log1p(kept_df["Area"]).astype("float64")
    kept_df["is_zero_yield"] = (kept_df["Yield"] == 0.0).astype("int8")
    kept_df["is_aggregate_crop"] = kept_df["Crop"].isin(cfg.data.aggregate_crops).astype("int8")

    # Deterministic sort order: chronological, then stable geographic/crop key.
    kept_df = kept_df.sort_values(
        ["year_start", "State", "District", "Crop", "Season"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Summary statistics for audit report.
    year_summary = (
        kept_df.groupby("Year", as_index=False)
        .agg(
            year_start=("year_start", "first"),
            rows=("Yield", "size"),
            states=("State", "nunique"),
            districts=("District", "nunique"),
            crops=("Crop", "nunique"),
            zero_yield_rows=("is_zero_yield", "sum"),
        )
        .sort_values("year_start")
        .to_dict(orient="records")
    )

    unit_summary = (
        kept_df.groupby("Production Units", as_index=False)
        .agg(
            rows=("Yield", "size"),
            crops=("Crop", "nunique"),
            crop_list=("Crop", lambda s: sorted(s.unique().tolist())),
            yield_min=("Yield", "min"),
            yield_median=("Yield", "median"),
            yield_p99=("Yield", lambda s: float(np.quantile(s, 0.99))),
            yield_max=("Yield", "max"),
        )
        .to_dict(orient="records")
    )

    report: dict[str, Any] = {
        "raw_rows": n_raw,
        "cleaned_rows": int(len(kept_df)),
        "dropped_rows": int(len(dropped_df)),
        "dropped_structural_rows": int(drop_structural.sum()),
        "dropped_missing_production_rows": int((missing_prod & ~drop_structural).sum()),
        "missing_production_with_imputed_zero_yield": int(missing_prod_zero_yield.sum()),
        "retained_explicit_zero_yield_rows": int(kept_df["is_zero_yield"].sum()),
        "raw_missing_counts": raw_missing_counts,
        "duplicate_composite_keys": n_dups,
        "yield_eq_production_div_area_max_diff": max_ratio_diff,
        "yield_eq_production_div_area_mismatches_gt_1e3": n_ratio_mismatch,
        "unique_states": int(kept_df["State"].nunique()),
        "unique_state_district_pairs": int(kept_df[["State", "District"]].drop_duplicates().shape[0]),
        "unique_crops": int(kept_df["Crop"].nunique()),
        "unique_seasons": sorted(kept_df["Season"].unique().tolist()),
        "year_range": [str(kept_df["Year"].min()), str(kept_df["Year"].max())],
        "aggregate_crop_rows": int(kept_df["is_aggregate_crop"].sum()),
        "unit_summary": unit_summary,
        "year_summary": year_summary,
        "dropped_top_states": dropped_df["State"].fillna("<MISSING>").value_counts().head(10).to_dict(),
        "dropped_top_crops": dropped_df["Crop"].fillna("<MISSING>").value_counts().head(10).to_dict(),
        "split_counts": {
            "train_cv_pool_1997_2018": int((kept_df["year_start"] < cfg.splits.test_year).sum()),
            "test_holdout_2019_20": int((kept_df["year_start"] == cfg.splits.test_year).sum()),
            "partial_forward_2020_21": int((kept_df["year_start"] == cfg.splits.partial_forward_year).sum()),
        },
        "test_2019_20_states": int(kept_df.loc[kept_df["year_start"] == cfg.splits.test_year, "State"].nunique()),
        "partial_2020_21_states": sorted(
            kept_df.loc[kept_df["year_start"] == cfg.splits.partial_forward_year, "State"].unique().tolist()
        ),
        "new_states_in_test_only": sorted(
            set(kept_df.loc[kept_df["year_start"] == cfg.splits.test_year, "State"].unique())
            - set(kept_df.loc[kept_df["year_start"] < cfg.splits.test_year, "State"].unique())
        ),
        "data_quality_notes": [
            "West Bengal 1997-98 'Oilseeds total' contains 10 rows with Area 2.2M-8.6M Ha (100x area/production entry scale; Yield ratio 0.54-1.16 t/ha remains realistic).",
            "Extreme unit-error yield outliers exist (e.g., Cashewnut 9,801 t/ha, Onion 4,070 t/ha, Maharashtra 1997-98 Maize 1,100-1,494 t/ha) likely from kg/ha entered as tonnes/ha.",
            "Laddakh (KARGIL, Other Cereals) appears for the first time in 2019-20 (real cold-start UT).",
            "2020-21 contains only 319 rows (Uttarakhand only) and is audited separately from the national 2019-20 holdout.",
            "Production is mathematically identical to Yield * Area (max diff ~ 0); Production is strictly excluded from ALL features.",
        ],
    }

    return kept_df, report


def compute_crop_outlier_bounds(
    train_df: pd.DataFrame,
    multiplier: float = 5.0,
    min_abs_tonnes: float = 50.0,
) -> pd.DataFrame:
    """Compute per-(Crop, Production Units) upper physical-plausibility bounds strictly on training data.

    NEVER used to delete rows from validation or test sets! Used solely to:
    1. Flag extreme data-entry errors for transparent sensitivity reporting.
    2. Optionally clip/downweight corrupted training labels (tested strictly on CV).
    """
    rows = []
    for (crop, unit), grp in train_df.groupby(["Crop", "Production Units"], sort=True):
        pos = grp.loc[grp["Yield"] > 0, "Yield"].to_numpy()
        if len(pos) < 10:
            cap = float("inf")
            p50 = float(np.median(pos)) if len(pos) else 0.0
            p99 = float(np.max(pos)) if len(pos) else 0.0
            p995 = p99
        else:
            p50 = float(np.quantile(pos, 0.50))
            p99 = float(np.quantile(pos, 0.99))
            p995 = float(np.quantile(pos, 0.995))
            if unit == "Nuts":
                cap = max(p99 * 3.0, 45000.0)
            elif unit == "Bales":
                cap = max(p99 * 3.0, 30.0)
            else:
                cap = max(p99 * multiplier, p995 * 2.5, min_abs_tonnes if p50 > 5.0 else p99 * multiplier)
                # Ensure tiny-yield crops (e.g., Sesamum p99=1.2) catch obvious 1000x typos like 275 t/ha.
                if p99 < 5.0:
                    cap = max(p99 * 4.0, 12.0)
                elif p99 < 25.0:
                    cap = max(p99 * 3.5, 45.0)
                elif crop == "Sugarcane":
                    cap = max(p99 * 1.8, 220.0)
                else:
                    cap = max(p99 * 3.0, 80.0)
        rows.append(
            {
                "Crop": crop,
                "Production Units": unit,
                "train_p50": p50,
                "train_p99": p99,
                "upper_bound": float(cap),
                "upper_bound_log1p": float(np.log1p(cap)) if np.isfinite(cap) else float("inf"),
            }
        )
    return pd.DataFrame(rows)


def apply_outlier_flag(df: pd.DataFrame, bounds_df: pd.DataFrame) -> pd.Series:
    """Return boolean Series indicating rows exceeding training-derived crop upper plausibility bound."""
    merged = df[["Crop", "Production Units", "Yield"]].merge(
        bounds_df[["Crop", "Production Units", "upper_bound"]],
        on=["Crop", "Production Units"],
        how="left",
    )
    bound = merged["upper_bound"].fillna(np.inf).to_numpy()
    return pd.Series(df["Yield"].to_numpy() > bound, index=df.index, name="is_extreme_outlier_audit")


def assert_no_leakage_columns(feature_cols: list[str] | tuple[str, ...]) -> None:
    """Raise immediately if any forbidden/target-leaking column sneaks into features."""
    bad = [c for c in feature_cols if c in FORBIDDEN_FEATURE_COLUMNS]
    if bad:
        raise AssertionError(f"CRITICAL LEAKAGE DETECTED in feature columns: {bad}")


def prepare_and_save_data(cfg: ProjectConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run ingestion, validation, cleaning, and save parquet + audit JSON."""
    cfg.paths.ensure_dirs()
    raw_df = load_raw_dataset(cfg.paths.raw_csv)
    cleaned_df, report = clean_dataset(raw_df, cfg)

    parquet_path = cfg.paths.data_dir / "cleaned_crop_data.parquet"
    cleaned_df.to_parquet(parquet_path, index=False)

    report_path = cfg.paths.data_dir / "data_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save training-derived outlier audit catalog (fit strictly on pre-test years).
    pre_test = cleaned_df.loc[cleaned_df["year_start"] < cfg.splits.test_year]
    bounds_df = compute_crop_outlier_bounds(
        pre_test,
        multiplier=cfg.data.outlier_p99_multiplier,
        min_abs_tonnes=cfg.data.outlier_min_abs_tonnes,
    )
    bounds_df.to_csv(cfg.paths.data_dir / "crop_outlier_bounds_pre2019.csv", index=False)

    outlier_mask = apply_outlier_flag(cleaned_df, bounds_df)
    outliers_audit = cleaned_df.loc[outlier_mask].sort_values("Yield", ascending=False)
    outliers_audit.head(200).to_csv(cfg.paths.data_dir / "extreme_outliers_audit.csv", index=False)
    report["flagged_extreme_outliers_total"] = int(outlier_mask.sum())
    report["flagged_extreme_outliers_test_2019_20"] = int(
        outlier_mask.loc[cleaned_df["year_start"] == cfg.splits.test_year].sum()
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return cleaned_df, report
