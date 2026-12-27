"""Comprehensive, honest evaluation metrics: unit-stratified, within-crop R^2, skill scores, slices, and weather-shock diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    area: np.ndarray | None = None,
    y_ref_log1p: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute rigorous raw-scale, log-scale, robust percentage, and skill metrics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    n = len(yt)
    if n == 0:
        return {}

    err = yt - yp
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(abs_err))

    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    lt = np.log1p(yt)
    lp = np.log1p(yp)
    log_err = lt - lp
    rmsle = float(np.sqrt(np.mean(log_err**2)))
    mae_log = float(np.mean(np.abs(log_err)))
    ss_res_log = float(np.sum(log_err**2))
    ss_tot_log = float(np.sum((lt - np.mean(lt)) ** 2))
    log_r2 = float(1.0 - ss_res_log / ss_tot_log) if ss_tot_log > 0 else float("nan")

    sum_yt = float(np.sum(yt))
    wmape = float(100.0 * np.sum(abs_err) / sum_yt) if sum_yt > 0 else float("nan")

    # sMAPE (symmetric — defined cleanly even when y_true == 0).
    denom_s = np.abs(yt) + np.abs(yp)
    smape_terms = np.where(denom_s > 0, 200.0 * abs_err / denom_s, 0.0)
    smape = float(np.mean(smape_terms))

    # Percentage errors on positive-yield rows only.
    pos = yt > 0
    if np.any(pos):
        ape = 100.0 * abs_err[pos] / yt[pos]
        mdape = float(np.median(ape))
        within_10 = float(100.0 * np.mean(ape <= 10.0))
        within_20 = float(100.0 * np.mean(ape <= 20.0))
        within_30 = float(100.0 * np.mean(ape <= 30.0))
    else:
        mdape = within_10 = within_20 = within_30 = float("nan")

    out: dict[str, float] = {
        "n": int(n),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "rmsle": rmsle,
        "mae_log": mae_log,
        "log_r2": log_r2,
        "wmape_pct": wmape,
        "smape_pct": smape,
        "mdape_pct": mdape,
        "within_10_pct": within_10,
        "within_20_pct": within_20,
        "within_30_pct": within_30,
    }

    if area is not None:
        ar = np.asarray(area, dtype=np.float64)
        prod_true = float(np.sum(yt * ar))
        if prod_true > 0:
            out["area_weighted_wmape_pct"] = float(100.0 * np.sum(abs_err * ar) / prod_true)
            out["area_weighted_rmsle"] = float(
                np.sqrt(np.sum(ar * (log_err**2)) / max(float(np.sum(ar)), 1e-12))
            )

    if y_ref_log1p is not None:
        ref = np.asarray(y_ref_log1p, dtype=np.float64)
        mse_ref = float(np.mean((lt - ref) ** 2))
        mse_mod = float(np.mean(log_err**2))
        out["skill_vs_ref_pct"] = float(100.0 * (1.0 - mse_mod / mse_ref)) if mse_ref > 0 else 0.0

    return out


def evaluate_by_unit(
    meta_df: pd.DataFrame,
    y_pred: np.ndarray,
    ref_log1p: np.ndarray | None = None,
    clean_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate predictions stratified by Production Units (+ optional clean-subset sensitivity)."""
    result: dict[str, Any] = {}
    y_true = meta_df["Yield"].to_numpy(dtype=np.float64)
    area = meta_df["Area"].to_numpy(dtype=np.float64)
    units = meta_df["Production Units"].astype(str).to_numpy()
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)

    # Scale-invariant overall cross-unit summary (NEVER pool raw Tonnes/Bales/Nuts RMSE!).
    result["overall_log_space_all_units"] = {
        "n": int(len(y_true)),
        "rmsle": float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(yp)) ** 2))),
        "mae_log": float(np.mean(np.abs(np.log1p(y_true) - np.log1p(yp)))),
        "mdape_pct": float(
            np.median(100.0 * np.abs(y_true[y_true > 0] - yp[y_true > 0]) / y_true[y_true > 0])
        ),
        "within_20_pct": float(
            100.0 * np.mean(100.0 * np.abs(y_true[y_true > 0] - yp[y_true > 0]) / y_true[y_true > 0] <= 20.0)
        ),
    }
    if ref_log1p is not None:
        mse_ref = float(np.mean((np.log1p(y_true) - ref_log1p) ** 2))
        mse_mod = float(np.mean((np.log1p(y_true) - np.log1p(yp)) ** 2))
        result["overall_log_space_all_units"]["skill_vs_anchor_pct"] = (
            float(100.0 * (1.0 - mse_mod / mse_ref)) if mse_ref > 0 else 0.0
        )

    by_unit: dict[str, Any] = {}
    for unit in ("Tonnes", "Bales", "Nuts"):
        m = units == unit
        if not np.any(m):
            continue
        by_unit[unit] = compute_regression_metrics(
            y_true[m],
            yp[m],
            area=area[m],
            y_ref_log1p=ref_log1p[m] if ref_log1p is not None else None,
        )
    result["by_unit"] = by_unit

    if clean_mask is not None:
        cm = np.asarray(clean_mask, dtype=bool)
        clean_by_unit: dict[str, Any] = {}
        for unit in ("Tonnes", "Bales", "Nuts"):
            m = (units == unit) & cm
            if not np.any(m):
                continue
            clean_by_unit[unit] = compute_regression_metrics(
                y_true[m],
                yp[m],
                area=area[m],
                y_ref_log1p=ref_log1p[m] if ref_log1p is not None else None,
            )
        result["by_unit_clean_sensitivity"] = clean_by_unit
        result["excluded_outliers_in_sensitivity"] = int((~cm).sum())

    return result


def evaluate_per_crop(
    meta_df: pd.DataFrame,
    y_pred: np.ndarray,
    ref_log1p: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute within-crop R^2, skill vs anchor prior, error metrics, and acreage for every crop."""
    df = meta_df[["Crop", "Production Units", "Area", "Yield"]].copy()
    df["y_pred"] = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    if ref_log1p is not None:
        df["ref_log1p"] = np.asarray(ref_log1p, dtype=np.float64)

    rows = []
    for (crop, unit), g in df.groupby(["Crop", "Production Units"], sort=True):
        m = compute_regression_metrics(
            g["Yield"].to_numpy(),
            g["y_pred"].to_numpy(),
            area=g["Area"].to_numpy(),
            y_ref_log1p=g["ref_log1p"].to_numpy() if ref_log1p is not None else None,
        )
        m["crop"] = crop
        m["unit"] = unit
        m["total_area_ha"] = float(g["Area"].sum())
        m["median_yield"] = float(g["Yield"].median())
        rows.append(m)

    out = pd.DataFrame(rows).sort_values("total_area_ha", ascending=False).reset_index(drop=True)
    return out


def evaluate_slices(
    meta_df: pd.DataFrame,
    features_df: pd.DataFrame,
    y_pred: np.ndarray,
) -> dict[str, pd.DataFrame]:
    """Slice error analysis by State, Season, Acreage bucket, and History depth."""
    work = meta_df[["State", "Season", "Production Units", "Area", "Yield"]].copy()
    work["y_pred"] = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    work["hist_n"] = features_df["dcs_hist_count"].to_numpy(dtype=np.float64)
    work["anchor_prior"] = features_df["anchor_prior"].to_numpy(dtype=np.float64)

    work["area_bucket"] = pd.cut(
        work["Area"],
        bins=[0, 10, 100, 1000, 10000, np.inf],
        labels=["<10 Ha", "10-100 Ha", "100-1k Ha", "1k-10k Ha", ">10k Ha"],
        include_lowest=True,
    ).astype(str)

    work["history_bucket"] = pd.cut(
        work["hist_n"],
        bins=[-0.1, 0.5, 2.5, 5.5, 10.5, np.inf],
        labels=["0 yrs (Cold-Start)", "1-2 yrs", "3-5 yrs", "6-10 yrs", "11+ yrs"],
    ).astype(str)

    slices: dict[str, pd.DataFrame] = {}
    for col, name in (
        ("State", "by_state"),
        ("Season", "by_season"),
        ("area_bucket", "by_area_bucket"),
        ("history_bucket", "by_history_bucket"),
    ):
        rows = []
        for val, g in work.groupby(col, sort=True):
            m = compute_regression_metrics(
                g["Yield"].to_numpy(),
                g["y_pred"].to_numpy(),
                area=g["Area"].to_numpy(),
                y_ref_log1p=g["anchor_prior"].to_numpy(),
            )
            # Only report raw RMSE/R2 cleanly when Tonnes-dominant, keep log metrics always.
            rows.append(
                {
                    "slice": str(val),
                    "n": m["n"],
                    "rmsle": m["rmsle"],
                    "mae_log": m["mae_log"],
                    "mdape_pct": m["mdape_pct"],
                    "within_20_pct": m["within_20_pct"],
                    "skill_vs_anchor_pct": m.get("skill_vs_ref_pct", np.nan),
                    "area_weighted_rmsle": m.get("area_weighted_rmsle", np.nan),
                }
            )
        slices[name] = pd.DataFrame(rows)

    return slices


def evaluate_conformal_coverage(
    meta_df: pd.DataFrame,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal_coverage: float,
) -> dict[str, Any]:
    """Audit empirical prediction interval coverage and relative sharpness by unit."""
    yt = meta_df["Yield"].to_numpy(dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    covered = (yt >= lo) & (yt <= hi)
    pos = yt > 0
    rel_width = np.where(pos, (hi - lo) / np.maximum(yt, 1e-6), np.nan)
    log_width = np.log1p(np.maximum(hi, 0.0)) - np.log1p(np.maximum(lo, 0.0))

    by_unit = {}
    for unit in ("Tonnes", "Bales", "Nuts"):
        m = meta_df["Production Units"].astype(str).to_numpy() == unit
        if not np.any(m):
            continue
        by_unit[unit] = {
            "n": int(m.sum()),
            "empirical_coverage_pct": float(100.0 * np.mean(covered[m])),
            "median_log_width": float(np.median(log_width[m])),
            "median_relative_width": float(np.nanmedian(rel_width[m])),
        }

    return {
        "nominal_coverage_pct": float(100.0 * nominal_coverage),
        "overall_empirical_coverage_pct": float(100.0 * np.mean(covered)),
        "overall_median_log_width": float(np.median(log_width)),
        "by_unit": by_unit,
    }


def compute_weather_shock_correlation(meta_df: pd.DataFrame, y_pred: np.ndarray) -> dict[str, Any]:
    """Measure residual correlation across districts within the same (State, Crop, Season, Year).

    High positive residual correlation means multiple districts simultaneously surprised high/low
    in the same state-season-crop — direct statistical evidence of unmeasured macro-weather
    (monsoon rainfall, drought, heatwave, pest) shocks!
    """
    df = meta_df[["State", "District", "Crop", "Season", "year_start", "Yield"]].copy()
    df["resid"] = np.log1p(df["Yield"].to_numpy()) - np.log1p(np.clip(y_pred, 0.0, None))
    # Clip extreme reporting errors for robust variance decomposition.
    df["resid"] = df["resid"].clip(-2.0, 2.0)

    # Intraclass correlation (ICC-like variance share explained by (State, year, Crop, Season)).
    overall_var = float(df["resid"].var())
    grp_sc = df.groupby(["State", "year_start", "Crop", "Season"])["resid"]
    counts = grp_sc.transform("count")
    valid = df.loc[counts >= 5].copy()
    if len(valid) < 100 or overall_var <= 0:
        return {"insufficient_data": True}

    g_means = valid.groupby(["State", "year_start", "Crop", "Season"])["resid"].transform("mean")
    between_var = float(g_means.var())
    within_var = float((valid["resid"] - g_means).var())
    icc_state_crop_season_year = between_var / (between_var + within_var) if (between_var + within_var) > 0 else 0.0

    # Also compute state-year all-crop shock variance share (pure macro monsoon proxy).
    grp_sy = valid.groupby(["State", "year_start", "Season"])["resid"]
    sy_means = grp_sy.transform("mean")
    sy_between = float(sy_means.var())
    sy_within = float((valid["resid"] - sy_means).var())
    icc_state_season_year = sy_between / (sy_between + sy_within) if (sy_between + sy_within) > 0 else 0.0

    # Top shock events (largest mean positive/negative state-crop-season surprises).
    events = (
        valid.groupby(["State", "year_start", "Crop", "Season"], as_index=False)
        .agg(n_districts=("District", "nunique"), mean_log_resid=("resid", "mean"))
    )
    events = events[events["n_districts"] >= 8].sort_values("mean_log_resid")

    return {
        "n_obs_analyzed": int(len(valid)),
        "overall_residual_std_log": float(np.sqrt(overall_var)),
        "icc_state_crop_season_year": round(float(icc_state_crop_season_year), 4),
        "icc_state_season_year_monsoon_proxy": round(float(icc_state_season_year), 4),
        "interpretation": (
            f"{100.0 * icc_state_crop_season_year:.1f}% of remaining log-error variance is shared "
            f"simultaneously across districts within the same (State, Crop, Season, Year) — "
            f"quantifying the upper bound of recoverable signal from external rainfall/temperature/NDVI weather data."
        ),
        "largest_negative_shocks": events.head(8).to_dict(orient="records"),
        "largest_positive_shocks": events.tail(8).sort_values("mean_log_resid", ascending=False).to_dict(orient="records"),
    }
