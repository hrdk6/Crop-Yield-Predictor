"""Leak-free, strictly causal hierarchical feature engine shared by training and live inference.

Architecture guarantee:
    For any target year `t`, `transform_batch(df_t)` accesses ONLY state accumulated from
    years `< t`. Target columns (`Yield`, `Production`, `log1p_yield`) are NEVER read by
    `transform_batch`. State is updated via `update(df_t)` strictly AFTER transforming `df_t`.
    Live prediction calls the exact same `transform_batch` method (zero train/serve skew).
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from crop_yield.config import FeaturesConfig
from crop_yield.data import assert_no_leakage_columns

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "State",
    "District",
    "Crop",
    "Season",
    "Production Units",
)

STATIC_NUMERIC_FEATURES: tuple[str, ...] = (
    "year_start",
    "is_aggregate_crop",
)

AREA_FEATURES: tuple[str, ...] = (
    "log1p_area",
    "area_vs_dcs_mean_log",
    "area_vs_dc_mean_log",
    "area_vs_sc_mean_log",
    "area_vs_crop_mean_log",
    "area_vs_dcs_last_log",
    "prev_district_crop_area_share",
    "prev_district_total_area_log",
    "prev_district_crop_count",
    "prev_district_shannon_entropy",
    "prev_district_year_gap",
)

PRIOR_FEATURES: tuple[str, ...] = (
    "prior_global_unit",
    "prior_crop",
    "prior_crop_season",
    "prior_state_crop",
    "prior_state_crop_season",
    "prior_district_crop",
    "prior_dcs",
    "anchor_prior",
    "prior_dcs_ewma_03",
    "prior_dcs_ewma_05",
    "prior_dcs_win3_mean",
    "prior_dcs_win5_mean",
    "prior_dcs_win5_median",
    "prior_dcs_robust_ewma",
    "prior_sc_ewma_04",
    "prior_scs_ewma_04",
    "district_vs_state_gap",
    "state_vs_india_gap",
    "season_vs_crop_gap",
    "dcs_hist_count",
    "scs_hist_count",
    "dc_hist_count",
    "crop_hist_count",
    "has_dcs_history",
    "has_district_history",
)

LAG_TREND_FEATURES: tuple[str, ...] = (
    "dcs_exact_lag1_log",
    "dcs_exact_lag2_log",
    "dcs_exact_lag3_log",
    "dcs_last_log",
    "dcs_last2_log",
    "dcs_last3_log",
    "dcs_years_since_last",
    "dcs_last_resid",
    "dcs_last2_resid",
    "dcs_last_zscore",
    "dcs_momentum_ewma_vs_mean",
    "dcs_diff_last_prev",
    "dcs_trend_slope",
    "dcs_hist_std",
    "dcs_hist_zero_rate",
    "dcs_win5_std",
    "dcs_win5_min",
    "dcs_win5_max",
    "dcs_win5_range",
    "dcs_mean_minus_median",
    "dcs_last_minus_anchor",
    "dcs_trend_projected_delta",
    "dc_last_log",
    "sc_exact_lag1_log",
    "sc_exact_lag2_log",
    "scs_exact_lag1_log",
    "scs_trend_slope",
    "scs_hist_std",
    "crop_trend_slope",
    "crop_exact_lag1_log",
    "crop_hist_std",
)

REGIONAL_SHOCK_FEATURES: tuple[str, ...] = (
    "district_all_crops_lag1_resid",
    "district_all_crops_ewma_resid",
    "state_all_crops_lag1_resid",
    "state_all_crops_ewma_resid",
    "scs_lag1_resid",
    "sc_lag1_resid",
    "crop_all_states_lag1_resid",
    "crop_all_states_ewma_resid",
    "dcs_last_resid_minus_state_lag1",
    "district_lag1_shock_count",
    "state_lag1_shock_count",
)


def get_feature_columns(mode: str = "full") -> list[str]:
    """Return ordered list of feature column names for a named ablation mode."""
    base = list(CATEGORICAL_FEATURES) + list(STATIC_NUMERIC_FEATURES)
    if mode == "cold_start":
        cols = base + ["log1p_area"]
    elif mode == "cold_start_no_area":
        cols = base
    elif mode == "priors_only":
        cols = base + list(PRIOR_FEATURES)
    elif mode == "priors_and_lags":
        cols = base + list(PRIOR_FEATURES) + list(LAG_TREND_FEATURES)
    elif mode == "no_area":
        cols = base + list(PRIOR_FEATURES) + list(LAG_TREND_FEATURES) + list(REGIONAL_SHOCK_FEATURES)
    elif mode == "no_shock":
        cols = base + list(PRIOR_FEATURES) + list(LAG_TREND_FEATURES) + list(AREA_FEATURES)
    elif mode == "full":
        cols = (
            base
            + list(PRIOR_FEATURES)
            + list(LAG_TREND_FEATURES)
            + list(AREA_FEATURES)
            + list(REGIONAL_SHOCK_FEATURES)
        )
    else:
        raise ValueError(f"Unknown feature mode: {mode}")
    assert_no_leakage_columns(cols)
    return cols


def _new_stats() -> list[float]:
    """Compact online accumulator: [count, sum, sum_sq, zero_cnt, s_x, s_y, s_xx, s_xy, ewma_a, ewma_b, robust_sum]."""
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _update_stats(st: list[float], x_year_centered: float, y: float, robust_y: float, is_zero: float, a1: float, a2: float) -> None:
    n = st[0]
    st[0] = n + 1.0
    st[1] += y
    st[2] += y * y
    st[3] += is_zero
    st[4] += x_year_centered
    st[5] += y
    st[6] += x_year_centered * x_year_centered
    st[7] += x_year_centered * y
    if n == 0.0:
        st[8] = robust_y
        st[9] = robust_y
    else:
        st[8] = a1 * robust_y + (1.0 - a1) * st[8]
        st[9] = a2 * robust_y + (1.0 - a2) * st[9]
    st[10] += robust_y


def _stats_mean(st: list[float] | None, use_robust: bool = False) -> float:
    if st is None or st[0] == 0.0:
        return math.nan
    return (st[10] if use_robust else st[1]) / st[0]


def _stats_std(st: list[float] | None) -> float:
    if st is None or st[0] < 2.0:
        return math.nan
    n = st[0]
    mean = st[1] / n
    var = max(st[2] / n - mean * mean, 0.0)
    return math.sqrt(var * n / (n - 1.0))


def _stats_slope(st: list[float] | None, ridge: float = 12.0, clip: float = 0.15) -> float:
    """Empirical-Bayes ridge-shrunk linear slope of log1p(yield) per year."""
    if st is None or st[0] < 4.0:
        return 0.0
    n = st[0]
    s_xx_c = st[6] - (st[4] * st[4]) / n
    if s_xx_c < 2.0:
        return 0.0
    s_xy_c = st[7] - (st[4] * st[5]) / n
    slope = s_xy_c / (s_xx_c + ridge)
    if slope > clip:
        return clip
    if slope < -clip:
        return -clip
    return slope


def _eb_blend(raw_mean: float, n: float, parent: float, m: float) -> float:
    if n <= 0.0 or math.isnan(raw_mean):
        return parent
    return (n * raw_mean + m * parent) / (n + m)


def _median_small(vals: list[float]) -> float:
    k = len(vals)
    if k == 0:
        return math.nan
    s = sorted(vals)
    mid = k // 2
    if k % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _std_small(vals: list[float]) -> float:
    k = len(vals)
    if k < 2:
        return math.nan
    mean = sum(vals) / k
    var = sum((v - mean) ** 2 for v in vals) / (k - 1)
    return math.sqrt(max(var, 0.0))


@dataclass
class _ShockState:
    last_year: int = -999
    last_sum: float = 0.0
    last_count: int = 0
    ewma: float = 0.0
    n_years: int = 0


class CausalFeatureEngine:
    """Incrementally updated, strictly causal hierarchical feature store."""

    def __init__(self, cfg: FeaturesConfig | None = None) -> None:
        self.cfg = cfg or FeaturesConfig()
        self.last_history_year: int = -1

        # Hierarchical online yield accumulators (in log1p(Yield) space).
        self.global_all: list[float] = _new_stats()
        self.unit_stats: dict[str, list[float]] = {}
        self.crop_stats: dict[str, list[float]] = {}
        self.crop_season_stats: dict[tuple[str, str], list[float]] = {}
        self.state_crop_stats: dict[tuple[str, str], list[float]] = {}
        self.state_crop_season_stats: dict[tuple[str, str, str], list[float]] = {}
        self.district_crop_stats: dict[tuple[str, str, str], list[float]] = {}
        self.dcs_stats: dict[tuple[str, str, str, str], list[float]] = {}

        # Per-crop recent values for causal robust-winsorization cap when updating priors
        # (prevents 1000x kg/ha entry typos from poisoning hierarchical mean priors).
        # Plain dict (no lambda defaultdict) so CausalFeatureEngine pickles/joblibs cleanly.
        self.crop_recent_median_buf: dict[str, deque[float]] = {}

        # Sliding history buffers (last 5 observed records with exact calendar year).
        self.dcs_recent: dict[tuple[str, str, str, str], deque[tuple[int, float, float, float]]] = {}
        # tuple: (year_start, log_y, robust_log_y, prior_at_that_year)
        self.dcs_area_stats: dict[tuple[str, str, str, str], list[float]] = {}  # [n, sum_log_area, last_log_area]
        self.dc_area_stats: dict[tuple[str, str, str], list[float]] = {}  # [n, sum_log_area]
        self.sc_area_stats: dict[tuple[str, str], list[float]] = {}  # [n, sum_log_area]
        self.crop_area_stats: dict[str, list[float]] = {}  # [n, sum_log_area]

        # Exact year-indexed lookup maps for lag-1/2/3 calendar lookup.
        self.dcs_by_year: dict[tuple[str, str, str, str], dict[int, float]] = {}
        self.dc_last_log: dict[tuple[str, str, str], float] = {}
        self.sc_by_year: dict[tuple[str, str], dict[int, float]] = {}
        self.scs_by_year: dict[tuple[str, str, str], dict[int, float]] = {}
        self.crop_by_year: dict[str, dict[int, float]] = {}

        # Shock residual states (strictly computed as log1p_y_t - prior_t using history < t!).
        self.district_shock: dict[tuple[str, str], _ShockState] = {}
        self.state_shock: dict[str, _ShockState] = {}
        self.scs_shock: dict[tuple[str, str, str], _ShockState] = {}
        self.sc_shock: dict[tuple[str, str], _ShockState] = {}
        self.crop_shock: dict[str, _ShockState] = {}

        # District-level last-available cropping pattern snapshot (area share, count, diversity).
        self.district_area_last_year: dict[tuple[str, str], int] = {}
        self.district_total_area: dict[tuple[str, str], float] = {}
        self.district_crop_count: dict[tuple[str, str], int] = {}
        self.district_shannon_entropy: dict[tuple[str, str], float] = {}
        self.district_crop_share: dict[tuple[str, str], dict[str, float]] = {}

        # Known entities seen in history (for cold-start diagnostics & UI).
        self.known_districts: set[tuple[str, str]] = set()
        self.known_crops: set[str] = set()

    def _compute_priors_for_key(
        self,
        state: str,
        district: str,
        crop: str,
        season: str,
        unit: str,
    ) -> tuple[float, float, float, float, float, float, float, float, float, float]:
        """Return hierarchical EB priors strictly from stored `< t` stats.

        Returns:
            (p_unit, p_crop, p_cs, p_sc, p_scs, p_dc, p_dcs, anchor_prior, p_dcs_robust, p_sc_ewma)
        """
        cfg = self.cfg
        g_all = _stats_mean(self.global_all, use_robust=True)
        if math.isnan(g_all):
            g_all = 1.0

        u_st = self.unit_stats.get(unit)
        p_unit = _stats_mean(u_st, use_robust=True)
        if math.isnan(p_unit):
            p_unit = g_all

        c_st = self.crop_stats.get(crop)
        p_crop = _eb_blend(_stats_mean(c_st, use_robust=True), c_st[0] if c_st else 0.0, p_unit, cfg.eb_m_crop)

        cs_st = self.crop_season_stats.get((crop, season))
        p_cs = _eb_blend(_stats_mean(cs_st, use_robust=True), cs_st[0] if cs_st else 0.0, p_crop, cfg.eb_m_crop_season)

        sc_st = self.state_crop_stats.get((state, crop))
        p_sc = _eb_blend(_stats_mean(sc_st, use_robust=True), sc_st[0] if sc_st else 0.0, p_cs, cfg.eb_m_state_crop)

        scs_st = self.state_crop_season_stats.get((state, crop, season))
        # Blend parent prior between state-crop and crop-season (handles sparse seasons cleanly).
        scs_parent = 0.6 * p_sc + 0.4 * p_cs
        p_scs = _eb_blend(
            _stats_mean(scs_st, use_robust=True),
            scs_st[0] if scs_st else 0.0,
            scs_parent,
            cfg.eb_m_state_crop_season,
        )

        dc_st = self.district_crop_stats.get((state, district, crop))
        p_dc = _eb_blend(
            _stats_mean(dc_st, use_robust=True),
            dc_st[0] if dc_st else 0.0,
            p_sc,
            cfg.eb_m_district_crop,
        )

        dcs_key = (state, district, crop, season)
        dcs_st = self.dcs_stats.get(dcs_key)
        dcs_parent = 0.65 * p_scs + 0.35 * p_dc
        dcs_n = dcs_st[0] if dcs_st else 0.0
        p_dcs = _eb_blend(
            _stats_mean(dcs_st, use_robust=False),
            dcs_n,
            dcs_parent,
            cfg.eb_m_district_crop_season,
        )
        p_dcs_robust = _eb_blend(
            _stats_mean(dcs_st, use_robust=True),
            dcs_n,
            dcs_parent,
            cfg.eb_m_district_crop_season,
        )

        # Robust anchor prior: blends EB robust expanding mean with EWMA (a=0.3) for adaptivity.
        if dcs_st is not None and dcs_n > 0.0:
            ewma_03_eb = _eb_blend(dcs_st[8], dcs_n, dcs_parent, cfg.eb_m_district_crop_season)
            anchor_prior = 0.55 * ewma_03_eb + 0.45 * p_dcs_robust
        else:
            anchor_prior = p_dcs_robust

        p_sc_ewma = _eb_blend(sc_st[8], sc_st[0], p_cs, cfg.eb_m_state_crop) if sc_st else p_sc
        return p_unit, p_crop, p_cs, p_sc, p_scs, p_dc, p_dcs, anchor_prior, p_dcs_robust, p_sc_ewma

    def _robust_clip_log_y(self, crop: str, log_y: float) -> float:
        """Online causal clipping for prior accumulation only (never modifies raw target labels!)."""
        buf = self.crop_recent_median_buf.get(crop)
        if buf is None or len(buf) < 25:
            return log_y
        med = _median_small(list(buf))
        # +2.0 in log1p space allows ~7.4x median yield (even huge Sugarcane/Potato variance)
        # while neutering 100x-1000x kg/ha entry typos (e.g. Cashewnut 9801 vs 0.4 -> 2.6).
        hi = med + 2.0
        if log_y > hi:
            return hi
        return log_y

    def transform_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute strictly causal features for a dataframe using ONLY stored history `< year_start`.

        NEVER reads `Yield`, `Production`, or `log1p_yield` from `df`.
        """
        n = len(df)
        states = df["State"].astype(str).tolist()
        districts = df["District"].astype(str).tolist()
        crops = df["Crop"].astype(str).tolist()
        seasons = df["Season"].astype(str).tolist()
        units = df["Production Units"].astype(str).tolist()
        years = df["year_start"].astype(int).tolist()
        areas = df["Area"].astype(float).tolist()
        is_agg = df["is_aggregate_crop"].astype(int).tolist() if "is_aggregate_crop" in df.columns else [0] * n

        # Pre-allocate float64 arrays for speed and cleanliness.
        all_num_cols = (
            list(STATIC_NUMERIC_FEATURES)
            + list(PRIOR_FEATURES)
            + list(LAG_TREND_FEATURES)
            + list(AREA_FEATURES)
            + list(REGIONAL_SHOCK_FEATURES)
        )
        arrays: dict[str, np.ndarray] = {c: np.full(n, np.nan, dtype=np.float32) for c in all_num_cols}

        nan = math.nan
        for i in range(n):
            st = states[i]
            di = districts[i]
            cr = crops[i]
            se = seasons[i]
            un = units[i]
            yr = years[i]
            ar = max(areas[i], 0.0)
            log_ar = math.log1p(ar)

            dist_key = (st, di)
            sc_key = (st, cr)
            scs_key = (st, cr, se)
            dc_key = (st, di, cr)
            dcs_key = (st, di, cr, se)

            p_unit, p_crop, p_cs, p_sc, p_scs, p_dc, p_dcs, anchor, p_dcs_rob, p_sc_ewma = (
                self._compute_priors_for_key(st, di, cr, se, un)
            )

            dcs_st = self.dcs_stats.get(dcs_key)
            scs_st = self.state_crop_season_stats.get(scs_key)
            dc_st = self.district_crop_stats.get(dc_key)
            c_st = self.crop_stats.get(cr)

            dcs_n = dcs_st[0] if dcs_st else 0.0
            scs_n = scs_st[0] if scs_st else 0.0
            dc_n = dc_st[0] if dc_st else 0.0
            c_n = c_st[0] if c_st else 0.0

            dcs_parent = 0.65 * p_scs + 0.35 * p_dc
            scs_parent = 0.6 * p_sc + 0.4 * p_cs

            arrays["year_start"][i] = yr
            arrays["is_aggregate_crop"][i] = is_agg[i]

            # Priors.
            arrays["prior_global_unit"][i] = p_unit
            arrays["prior_crop"][i] = p_crop
            arrays["prior_crop_season"][i] = p_cs
            arrays["prior_state_crop"][i] = p_sc
            arrays["prior_state_crop_season"][i] = p_scs
            arrays["prior_district_crop"][i] = p_dc
            arrays["prior_dcs"][i] = p_dcs
            arrays["anchor_prior"][i] = anchor
            p_dcs_ewma_03 = _eb_blend(dcs_st[8], dcs_n, dcs_parent, self.cfg.eb_m_district_crop_season) if dcs_st else dcs_parent
            p_dcs_ewma_05 = _eb_blend(dcs_st[9], dcs_n, dcs_parent, self.cfg.eb_m_district_crop_season) if dcs_st else dcs_parent
            arrays["prior_dcs_ewma_03"][i] = p_dcs_ewma_03
            arrays["prior_dcs_ewma_05"][i] = p_dcs_ewma_05
            arrays["prior_dcs_robust_ewma"][i] = p_dcs_rob
            arrays["prior_sc_ewma_04"][i] = p_sc_ewma
            p_scs_ewma = _eb_blend(scs_st[8], scs_n, scs_parent, self.cfg.eb_m_state_crop_season) if scs_st else p_scs
            arrays["prior_scs_ewma_04"][i] = p_scs_ewma

            arrays["district_vs_state_gap"][i] = anchor - p_scs
            arrays["state_vs_india_gap"][i] = p_scs - p_cs
            arrays["season_vs_crop_gap"][i] = p_cs - p_crop

            arrays["dcs_hist_count"][i] = dcs_n
            arrays["scs_hist_count"][i] = scs_n
            arrays["dc_hist_count"][i] = dc_n
            arrays["crop_hist_count"][i] = c_n
            arrays["has_dcs_history"][i] = 1.0 if dcs_n > 0 else 0.0
            arrays["has_district_history"][i] = 1.0 if dist_key in self.known_districts else 0.0

            # Recent sliding buffer for DCS.
            rec = self.dcs_recent.get(dcs_key)
            if rec:
                rec_list = list(rec)
                last_yr, last_log, last_rob, last_prior = rec_list[-1]
                rob_vals = [x[2] for x in rec_list]
                raw_vals = [x[1] for x in rec_list]
                w3_vals = rob_vals[-3:]
                w3_mean = sum(w3_vals) / len(w3_vals)
                w5_mean = sum(rob_vals) / len(rob_vals)
                w5_med = _median_small(raw_vals)
                w5_std = _std_small(rob_vals)
                w5_min = min(raw_vals)
                w5_max = max(raw_vals)

                arrays["prior_dcs_win3_mean"][i] = _eb_blend(w3_mean, len(w3_vals), dcs_parent, 2.0)
                arrays["prior_dcs_win5_mean"][i] = _eb_blend(w5_mean, len(rob_vals), dcs_parent, 2.0)
                arrays["prior_dcs_win5_median"][i] = _eb_blend(w5_med, len(raw_vals), dcs_parent, 2.0)
                arrays["dcs_win5_std"][i] = w5_std
                arrays["dcs_win5_min"][i] = w5_min
                arrays["dcs_win5_max"][i] = w5_max
                arrays["dcs_win5_range"][i] = w5_max - w5_min
                arrays["dcs_mean_minus_median"][i] = p_dcs - arrays["prior_dcs_win5_median"][i]

                arrays["dcs_last_log"][i] = last_log
                arrays["dcs_years_since_last"][i] = yr - last_yr
                arrays["dcs_last_resid"][i] = last_rob - last_prior
                arrays["dcs_last_minus_anchor"][i] = last_rob - anchor

                dcs_std_val = _stats_std(dcs_st)
                arrays["dcs_hist_std"][i] = dcs_std_val
                arrays["dcs_hist_zero_rate"][i] = dcs_st[3] / dcs_n if dcs_st else 0.0
                if not math.isnan(dcs_std_val) and dcs_std_val > 1e-4:
                    arrays["dcs_last_zscore"][i] = max(min((last_rob - p_dcs_rob) / dcs_std_val, 6.0), -6.0)
                else:
                    arrays["dcs_last_zscore"][i] = 0.0

                if len(rec_list) >= 2:
                    _, prev2_log, prev2_rob, prev2_prior = rec_list[-2]
                    arrays["dcs_last2_log"][i] = prev2_log
                    arrays["dcs_last2_resid"][i] = prev2_rob - prev2_prior
                    arrays["dcs_diff_last_prev"][i] = last_rob - prev2_rob
                if len(rec_list) >= 3:
                    arrays["dcs_last3_log"][i] = rec_list[-3][1]

                arrays["dcs_momentum_ewma_vs_mean"][i] = p_dcs_ewma_05 - p_dcs_rob
            else:
                arrays["prior_dcs_win3_mean"][i] = dcs_parent
                arrays["prior_dcs_win5_mean"][i] = dcs_parent
                arrays["prior_dcs_win5_median"][i] = dcs_parent
                arrays["dcs_hist_zero_rate"][i] = 0.0
                arrays["dcs_momentum_ewma_vs_mean"][i] = 0.0

            # Exact calendar lags.
            dcs_yr_map = self.dcs_by_year.get(dcs_key)
            if dcs_yr_map:
                arrays["dcs_exact_lag1_log"][i] = dcs_yr_map.get(yr - 1, nan)
                arrays["dcs_exact_lag2_log"][i] = dcs_yr_map.get(yr - 2, nan)
                arrays["dcs_exact_lag3_log"][i] = dcs_yr_map.get(yr - 3, nan)

            dc_last = self.dc_last_log.get(dc_key)
            if dc_last is not None:
                arrays["dc_last_log"][i] = dc_last

            sc_yr_map = self.sc_by_year.get(sc_key)
            if sc_yr_map:
                arrays["sc_exact_lag1_log"][i] = sc_yr_map.get(yr - 1, nan)
                arrays["sc_exact_lag2_log"][i] = sc_yr_map.get(yr - 2, nan)

            scs_yr_map = self.scs_by_year.get(scs_key)
            if scs_yr_map:
                arrays["scs_exact_lag1_log"][i] = scs_yr_map.get(yr - 1, nan)

            c_yr_map = self.crop_by_year.get(cr)
            if c_yr_map:
                arrays["crop_exact_lag1_log"][i] = c_yr_map.get(yr - 1, nan)

            # Trends & group volatilities.
            dcs_slope = _stats_slope(dcs_st)
            scs_slope = _stats_slope(scs_st)
            crop_slope = _stats_slope(c_st)
            arrays["dcs_trend_slope"][i] = dcs_slope
            arrays["scs_trend_slope"][i] = scs_slope
            arrays["crop_trend_slope"][i] = crop_slope
            arrays["scs_hist_std"][i] = _stats_std(scs_st)
            arrays["crop_hist_std"][i] = _stats_std(c_st)

            gap_yr = arrays["dcs_years_since_last"][i]
            eff_gap = float(gap_yr) if not math.isnan(gap_yr) else 1.0
            eff_gap = min(eff_gap, 4.0)
            arrays["dcs_trend_projected_delta"][i] = dcs_slope * eff_gap

            # Area / acreage elasticity features.
            arrays["log1p_area"][i] = log_ar
            da = self.dcs_area_stats.get(dcs_key)
            if da and da[0] > 0:
                arrays["area_vs_dcs_mean_log"][i] = log_ar - (da[1] / da[0])
                arrays["area_vs_dcs_last_log"][i] = log_ar - da[2]
            dca = self.dc_area_stats.get(dc_key)
            if dca and dca[0] > 0:
                arrays["area_vs_dc_mean_log"][i] = log_ar - (dca[1] / dca[0])
            sca = self.sc_area_stats.get(sc_key)
            if sca and sca[0] > 0:
                arrays["area_vs_sc_mean_log"][i] = log_ar - (sca[1] / sca[0])
            ca = self.crop_area_stats.get(cr)
            if ca and ca[0] > 0:
                arrays["area_vs_crop_mean_log"][i] = log_ar - (ca[1] / ca[0])

            prev_dist_yr = self.district_area_last_year.get(dist_key)
            if prev_dist_yr is not None:
                arrays["prev_district_year_gap"][i] = yr - prev_dist_yr
                arrays["prev_district_total_area_log"][i] = math.log1p(self.district_total_area[dist_key])
                arrays["prev_district_crop_count"][i] = self.district_crop_count[dist_key]
                arrays["prev_district_shannon_entropy"][i] = self.district_shannon_entropy[dist_key]
                arrays["prev_district_crop_area_share"][i] = self.district_crop_share[dist_key].get(cr, 0.0)

            # Regional / cross-crop shock residuals (strictly from years < yr!).
            ds = self.district_shock.get(dist_key)
            if ds is not None:
                arrays["district_all_crops_ewma_resid"][i] = ds.ewma
                if ds.last_year == yr - 1 and ds.last_count > 0:
                    arrays["district_all_crops_lag1_resid"][i] = ds.last_sum / ds.last_count
                    arrays["district_lag1_shock_count"][i] = ds.last_count
                else:
                    arrays["district_lag1_shock_count"][i] = 0.0
            else:
                arrays["district_lag1_shock_count"][i] = 0.0

            ss = self.state_shock.get(st)
            if ss is not None:
                arrays["state_all_crops_ewma_resid"][i] = ss.ewma
                if ss.last_year == yr - 1 and ss.last_count > 0:
                    arrays["state_all_crops_lag1_resid"][i] = ss.last_sum / ss.last_count
                    arrays["state_lag1_shock_count"][i] = ss.last_count
                else:
                    arrays["state_lag1_shock_count"][i] = 0.0
            else:
                arrays["state_lag1_shock_count"][i] = 0.0

            scss = self.scs_shock.get(scs_key)
            if scss is not None and scss.last_year == yr - 1 and scss.last_count > 0:
                arrays["scs_lag1_resid"][i] = scss.last_sum / scss.last_count

            scsh = self.sc_shock.get(sc_key)
            if scsh is not None and scsh.last_year == yr - 1 and scsh.last_count > 0:
                arrays["sc_lag1_resid"][i] = scsh.last_sum / scsh.last_count

            csh = self.crop_shock.get(cr)
            if csh is not None:
                arrays["crop_all_states_ewma_resid"][i] = csh.ewma
                if csh.last_year == yr - 1 and csh.last_count > 0:
                    arrays["crop_all_states_lag1_resid"][i] = csh.last_sum / csh.last_count

            st_lag1 = arrays["state_all_crops_lag1_resid"][i]
            dcs_lr = arrays["dcs_last_resid"][i]
            if not math.isnan(dcs_lr) and not math.isnan(st_lag1):
                arrays["dcs_last_resid_minus_state_lag1"][i] = dcs_lr - st_lag1

        # Assemble output dataframe cleanly with categoricals preserved as strings.
        out = pd.DataFrame(
            {
                "State": states,
                "District": districts,
                "Crop": crops,
                "Season": seasons,
                "Production Units": units,
            },
            index=df.index,
        )
        for col in all_num_cols:
            out[col] = arrays[col]
        return out

    def update(self, df_year: pd.DataFrame) -> None:
        """Absorb one calendar crop-year of labeled records into historical state."""
        if df_year.empty:
            return
        yrs_unique = sorted(df_year["year_start"].astype(int).unique().tolist())
        if len(yrs_unique) != 1:
            for yr in yrs_unique:
                self.update(df_year.loc[df_year["year_start"] == yr])
            return

        yr = int(yrs_unique[0])
        if yr <= self.last_history_year:
            raise ValueError(
                f"CausalFeatureEngine.update received non-monotonic year {yr} <= last_history_year {self.last_history_year}"
            )

        states = df_year["State"].astype(str).tolist()
        districts = df_year["District"].astype(str).tolist()
        crops = df_year["Crop"].astype(str).tolist()
        seasons = df_year["Season"].astype(str).tolist()
        units = df_year["Production Units"].astype(str).tolist()
        log_ys = df_year["log1p_yield"].astype(float).tolist()
        areas = df_year["Area"].astype(float).tolist()
        zeros = (
            df_year["is_zero_yield"].astype(float).tolist()
            if "is_zero_yield" in df_year.columns
            else [1.0 if y == 0.0 else 0.0 for y in log_ys]
        )

        # FIRST pass: compute each row's strictly-pre-yr anchor prior BEFORE updating stats for yr!
        pre_priors: list[float] = []
        rob_ys: list[float] = []
        for i in range(len(df_year)):
            _, _, _, _, _, _, _, anchor, _, _ = self._compute_priors_for_key(
                states[i], districts[i], crops[i], seasons[i], units[i]
            )
            pre_priors.append(anchor)
            rob_ys.append(self._robust_clip_log_y(crops[i], log_ys[i]))

        # Accumulators for year-level group averages (lags, shocks, district cropping mix).
        sc_yr_acc: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        scs_yr_acc: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        crop_yr_acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

        dist_shock_yr: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        state_shock_yr: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        scs_shock_yr: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        sc_shock_yr: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        crop_shock_yr: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

        dist_crop_areas: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))

        x_centered = float(yr - 2000)
        a1, a2 = self.cfg.ewma_alphas[0], self.cfg.ewma_alphas[1]

        # SECOND pass: update accumulators.
        for i in range(len(df_year)):
            st = states[i]
            di = districts[i]
            cr = crops[i]
            se = seasons[i]
            un = units[i]
            ly = log_ys[i]
            ry = rob_ys[i]
            zf = zeros[i]
            ar = max(areas[i], 0.0)
            log_ar = math.log1p(ar)
            prior_t = pre_priors[i]
            resid = max(min(ry - prior_t, 2.5), -2.5)

            dist_key = (st, di)
            cs_key = (cr, se)
            sc_key = (st, cr)
            scs_key = (st, cr, se)
            dc_key = (st, di, cr)
            dcs_key = (st, di, cr, se)

            self.known_districts.add(dist_key)
            self.known_crops.add(cr)

            _update_stats(self.global_all, x_centered, ly, ry, zf, a1, a2)
            for table, key in (
                (self.unit_stats, un),
                (self.crop_stats, cr),
                (self.crop_season_stats, cs_key),
                (self.state_crop_stats, sc_key),
                (self.state_crop_season_stats, scs_key),
                (self.district_crop_stats, dc_key),
                (self.dcs_stats, dcs_key),
            ):
                acc = table.get(key)
                if acc is None:
                    acc = _new_stats()
                    table[key] = acc
                _update_stats(acc, x_centered, ly, ry, zf, a1, a2)

            cbuf = self.crop_recent_median_buf.get(cr)
            if cbuf is None:
                cbuf = deque(maxlen=400)
                self.crop_recent_median_buf[cr] = cbuf
            cbuf.append(ly)

            dq = self.dcs_recent.get(dcs_key)
            if dq is None:
                dq = deque(maxlen=5)
                self.dcs_recent[dcs_key] = dq
            dq.append((yr, ly, ry, prior_t))

            # Area accumulators.
            da = self.dcs_area_stats.get(dcs_key)
            if da is None:
                self.dcs_area_stats[dcs_key] = [1.0, log_ar, log_ar]
            else:
                da[0] += 1.0
                da[1] += log_ar
                da[2] = log_ar

            for atable, akey in (
                (self.dc_area_stats, dc_key),
                (self.sc_area_stats, sc_key),
                (self.crop_area_stats, cr),
            ):
                aa = atable.get(akey)
                if aa is None:
                    atable[akey] = [1.0, log_ar]
                else:
                    aa[0] += 1.0
                    aa[1] += log_ar

            # Calendar-year lag maps (keep only last 4 years to keep serialized bundle tiny!).
            dmap = self.dcs_by_year.get(dcs_key)
            if dmap is None:
                dmap = {}
                self.dcs_by_year[dcs_key] = dmap
            dmap[yr] = ry
            cutoff = yr - 4
            for old_y in [k for k in dmap if k < cutoff]:
                del dmap[old_y]

            self.dc_last_log[dc_key] = ry

            sc_yr_acc[sc_key][0] += ry
            sc_yr_acc[sc_key][1] += 1.0
            scs_yr_acc[scs_key][0] += ry
            scs_yr_acc[scs_key][1] += 1.0
            crop_yr_acc[cr][0] += ry
            crop_yr_acc[cr][1] += 1.0

            # Shocks only accumulate when the entity had some prior exposure (avoid day-1 noise).
            if self.dcs_stats[dcs_key][0] >= 2.0:
                dist_shock_yr[dist_key][0] += resid
                dist_shock_yr[dist_key][1] += 1.0
                state_shock_yr[st][0] += resid
                state_shock_yr[st][1] += 1.0
                scs_shock_yr[scs_key][0] += resid
                scs_shock_yr[scs_key][1] += 1.0
                sc_shock_yr[sc_key][0] += resid
                sc_shock_yr[sc_key][1] += 1.0
                crop_shock_yr[cr][0] += resid
                crop_shock_yr[cr][1] += 1.0

            dist_crop_areas[dist_key][cr] += ar

        # Commit year-level lag maps.
        cutoff = yr - 3
        for sc_k, (s, c) in sc_yr_acc.items():
            m = self.sc_by_year.get(sc_k)
            if m is None:
                m = {}
                self.sc_by_year[sc_k] = m
            m[yr] = s / c
            for old_y in [k for k in m if k < cutoff]:
                del m[old_y]

        for scs_k, (s, c) in scs_yr_acc.items():
            m = self.scs_by_year.get(scs_k)
            if m is None:
                m = {}
                self.scs_by_year[scs_k] = m
            m[yr] = s / c
            for old_y in [k for k in m if k < cutoff]:
                del m[old_y]

        for cr_k, (s, c) in crop_yr_acc.items():
            m = self.crop_by_year.get(cr_k)
            if m is None:
                m = {}
                self.crop_by_year[cr_k] = m
            m[yr] = s / c
            for old_y in [k for k in m if k < cutoff]:
                del m[old_y]

        # Commit shock states.
        def _commit_shock(store: dict[Any, _ShockState], acc_map: dict[Any, list[float]]) -> None:
            for k, (s, c) in acc_map.items():
                if c <= 0:
                    continue
                val = s / c
                sh = store.get(k)
                if sh is None:
                    sh = _ShockState(last_year=yr, last_sum=s, last_count=int(c), ewma=val, n_years=1)
                    store[k] = sh
                else:
                    sh.last_year = yr
                    sh.last_sum = s
                    sh.last_count = int(c)
                    sh.ewma = 0.45 * val + 0.55 * sh.ewma
                    sh.n_years += 1

        _commit_shock(self.district_shock, dist_shock_yr)
        _commit_shock(self.state_shock, state_shock_yr)
        _commit_shock(self.scs_shock, scs_shock_yr)
        _commit_shock(self.sc_shock, sc_shock_yr)
        _commit_shock(self.crop_shock, crop_shock_yr)

        # Commit district cropping pattern snapshot.
        for dist_k, crop_map in dist_crop_areas.items():
            total_ar = sum(crop_map.values())
            if total_ar <= 0:
                continue
            shares = {cr: ar / total_ar for cr, ar in crop_map.items() if ar > 0}
            entropy = -sum(p * math.log(p) for p in shares.values() if p > 0)
            self.district_area_last_year[dist_k] = yr
            self.district_total_area[dist_k] = total_ar
            self.district_crop_count[dist_k] = len(shares)
            self.district_shannon_entropy[dist_k] = entropy
            self.district_crop_share[dist_k] = shares

        self.last_history_year = yr


def build_causal_panel(
    df: pd.DataFrame,
    min_target_year: int = 1998,
    max_target_year: int | None = None,
    cfg: FeaturesConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, CausalFeatureEngine]:
    """Chronologically build causal features strictly without lookahead.

    Returns:
        features_df: feature matrix aligned 1:1 with `meta_df` (contains ZERO target columns!)
        meta_df: metadata & targets (`State`, `District`, `Crop`, `Season`, `Year`, `year_start`,
                 `Production Units`, `Area`, `Production`, `Yield`, `log1p_yield`, `is_zero_yield`, `is_aggregate_crop`)
        engine: fitted CausalFeatureEngine containing state up through `max_target_year` (or max year in `df`).
    """
    sorted_df = df.sort_values(
        ["year_start", "State", "District", "Crop", "Season"],
        kind="mergesort",
    ).reset_index(drop=True)

    years = sorted(sorted_df["year_start"].astype(int).unique().tolist())
    if max_target_year is not None:
        years = [y for y in years if y <= max_target_year]

    engine = CausalFeatureEngine(cfg=cfg)
    feat_parts: list[pd.DataFrame] = []
    meta_parts: list[pd.DataFrame] = []

    meta_cols = [
        "State",
        "District",
        "Crop",
        "Season",
        "Year",
        "year_start",
        "Production Units",
        "Area",
        "Production",
        "Yield",
        "log1p_yield",
        "is_zero_yield",
        "is_aggregate_crop",
    ]
    for yr in years:
        chunk = sorted_df.loc[sorted_df["year_start"] == yr]
        if yr >= min_target_year:
            # STRICT CAUSALITY: pass only non-target columns to transform_batch!
            non_target_chunk = chunk[
                ["State", "District", "Crop", "Season", "Production Units", "year_start", "Area", "is_aggregate_crop"]
            ]
            feat_chunk = engine.transform_batch(non_target_chunk)
            feat_parts.append(feat_chunk)
            meta_parts.append(chunk[meta_cols])
        # Update engine strictly AFTER transforming `yr`.
        engine.update(chunk)

    features_df = pd.concat(feat_parts, axis=0).reset_index(drop=True)
    meta_df = pd.concat(meta_parts, axis=0).reset_index(drop=True)
    assert_no_leakage_columns(list(features_df.columns))
    return features_df, meta_df, engine
