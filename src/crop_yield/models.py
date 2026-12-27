"""Model zoo: causal baselines, Ridge, LightGBM (L2/Huber/Direct), XGBoost, CatBoost, simplex ensemble, and Mondrian conformal prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from crop_yield.data import assert_no_leakage_columns
from crop_yield.features import CATEGORICAL_FEATURES


def prepare_tree_matrix(
    features_df: pd.DataFrame,
    feature_cols: list[str],
    cat_categories: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]], list[str]]:
    """Prepare dataframe with deterministic pandas Categorical levels for LightGBM/XGBoost."""
    assert_no_leakage_columns(feature_cols)
    x = features_df[feature_cols].copy()
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_FEATURES]
    learned_cats: dict[str, list[str]] = {}
    for c in cat_cols:
        s = x[c].astype(str)
        if cat_categories is None:
            cats = sorted(s.unique().tolist())
        else:
            cats = cat_categories[c]
        learned_cats[c] = cats
        x[c] = pd.Categorical(s, categories=cats)
    num_cols = [c for c in feature_cols if c not in cat_cols]
    for c in num_cols:
        x[c] = x[c].astype(np.float32)
    return x, learned_cats, cat_cols


def prepare_catboost_matrix(features_df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Prepare dataframe for CatBoost (string categoricals, float32 numerics)."""
    assert_no_leakage_columns(feature_cols)
    x = features_df[feature_cols].copy()
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_FEATURES]
    for c in cat_cols:
        x[c] = x[c].astype(str).fillna("<MISSING>")
    for c in feature_cols:
        if c not in cat_cols:
            x[c] = x[c].astype(np.float32)
    return x, cat_cols


def make_ridge_pipeline(feature_cols: list[str], alpha: float = 100.0) -> Pipeline:
    """Linear residual baseline with median imputation + scaling + OHE."""
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_FEATURES]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ]
    )
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha))])


def make_lgbm(params: dict[str, Any], seed: int = 42, n_jobs: int = 6) -> LGBMRegressor:
    defaults = {
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "max_bin": 255,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    defaults.update(params)
    return LGBMRegressor(**defaults)


def make_xgb(params: dict[str, Any], seed: int = 42, n_jobs: int = 6) -> XGBRegressor:
    defaults = {
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "tree_method": "hist",
        "enable_categorical": True,
        "max_cat_to_onehot": 8,
        "random_state": seed,
        "n_jobs": n_jobs,
        "early_stopping_rounds": 80,
        "eval_metric": "rmse",
    }
    defaults.update(params)
    return XGBRegressor(**defaults)


def make_catboost(params: dict[str, Any], seed: int = 42, n_jobs: int = 6) -> CatBoostRegressor:
    defaults = {
        "iterations": 1800,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 6.0,
        "max_ctr_complexity": 2,
        "border_count": 128,
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "random_seed": seed,
        "thread_count": n_jobs,
        "verbose": False,
        "allow_writing_files": False,
    }
    defaults.update(params)
    return CatBoostRegressor(**defaults)


def optimize_simplex_weights(
    oof_preds_log: dict[str, np.ndarray],
    y_true_log: np.ndarray,
    l2_penalty: float = 1e-4,
) -> dict[str, float]:
    """Optimize non-negative convex ensemble weights minimizing log-space MSE (with tiny shrinkage)."""
    names = list(oof_preds_log.keys())
    p_mat = np.column_stack([oof_preds_log[k] for k in names])
    k = len(names)
    w0 = np.full(k, 1.0 / k)

    def obj(w: np.ndarray) -> float:
        pred = p_mat @ w
        mse = float(np.mean((y_true_log - pred) ** 2))
        reg = l2_penalty * float(np.sum((w - 1.0 / k) ** 2))
        return mse + reg

    bounds = [(0.0, 1.0)] * k
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    w = np.clip(res.x, 0.0, 1.0)
    w = w / np.sum(w)
    return {name: round(float(val), 5) for name, val in zip(names, w, strict=True)}


def predict_baselines(features_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return raw-scale Yield predictions for all causal statistical baselines."""
    baselines: dict[str, np.ndarray] = {}
    anchor = features_df["anchor_prior"].to_numpy(dtype=np.float64)
    baselines["Baseline: Crop Mean"] = np.expm1(np.clip(features_df["prior_crop"].to_numpy(dtype=np.float64), 0.0, 12.0))
    baselines["Baseline: State×Crop×Season Mean"] = np.expm1(
        np.clip(features_df["prior_state_crop_season"].to_numpy(dtype=np.float64), 0.0, 12.0)
    )
    baselines["Baseline: DCS Historical Mean"] = np.expm1(
        np.clip(features_df["prior_dcs"].to_numpy(dtype=np.float64), 0.0, 12.0)
    )
    last_log = features_df["dcs_last_log"].to_numpy(dtype=np.float64)
    lag1 = np.where(np.isfinite(last_log), last_log, anchor)
    baselines["Baseline: Lag-1 Persistence"] = np.expm1(np.clip(lag1, 0.0, 12.0))
    baselines["Baseline: 3-Yr Rolling Mean"] = np.expm1(
        np.clip(features_df["prior_dcs_win3_mean"].to_numpy(dtype=np.float64), 0.0, 12.0)
    )
    baselines["Baseline: EB Hierarchical Anchor"] = np.expm1(np.clip(anchor, 0.0, 12.0))
    return baselines


@dataclass
class MondrianConformalCalibrator:
    """Scale-adaptive, group-calibrated (Mondrian) Split Conformal Predictor in log1p space.

    Uses strictly out-of-fold temporal residuals `s_i = |log1p(y_i) - pred_log_i| / sigma_i`,
    where `sigma_i` is a smooth volatility/cold-start scale estimate from strictly causal features.
    Produces finite-sample-calibrated intervals per `(Production Units, Crop)` with graceful
    shrinkage to unit-level quantiles for rare crops!
    """

    alphas: tuple[float, ...] = (0.20, 0.10)
    global_q: dict[float, float] = field(default_factory=dict)
    unit_q: dict[tuple[float, str], float] = field(default_factory=dict)
    crop_q: dict[tuple[float, str], float] = field(default_factory=dict)
    unit_sigma_fallback: dict[str, float] = field(default_factory=dict)
    global_sigma_fallback: float = 0.25
    # Asymmetric residual quantiles (separate lower/upper errors capture downside drought skew!).
    unit_q_low: dict[tuple[float, str], float] = field(default_factory=dict)
    unit_q_high: dict[tuple[float, str], float] = field(default_factory=dict)
    crop_q_low: dict[tuple[float, str], float] = field(default_factory=dict)
    crop_q_high: dict[tuple[float, str], float] = field(default_factory=dict)
    global_q_low: dict[float, float] = field(default_factory=dict)
    global_q_high: dict[float, float] = field(default_factory=dict)

    @staticmethod
    def _estimate_sigma(features_df: pd.DataFrame, unit_fb: dict[str, float], global_fb: float) -> np.ndarray:
        """Compute strictly causal uncertainty multiplier sigma_i > 0."""
        dcs_std = features_df["dcs_hist_std"].to_numpy(dtype=np.float64)
        scs_std = features_df["scs_hist_std"].to_numpy(dtype=np.float64)
        crop_std = features_df["crop_hist_std"].to_numpy(dtype=np.float64)
        hist_n = features_df["dcs_hist_count"].to_numpy(dtype=np.float64)
        units = features_df["Production Units"].astype(str).to_numpy()

        fb = np.array([unit_fb.get(u, global_fb) for u in units], dtype=np.float64)
        base = np.where(np.isfinite(dcs_std), dcs_std, np.where(np.isfinite(scs_std), scs_std, np.where(np.isfinite(crop_std), crop_std, fb)))
        # Cold-start inflation factor (fewer historical observations -> wider uncertainty).
        n_factor = 1.0 + 0.45 / np.sqrt(np.maximum(hist_n, 0.0) + 1.0)
        # Floor so ultra-constant series still produce realistic non-degenerate intervals.
        sigma = np.clip(base, 0.08, 1.25) * n_factor
        return sigma

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 1.5
        q_level = min((1.0 - alpha) * (n + 1.0) / n, 1.0)
        return float(np.quantile(scores, q_level, method="higher"))

    def fit(self, features_df: pd.DataFrame, y_true_log: np.ndarray, y_pred_log: np.ndarray) -> MondrianConformalCalibrator:
        units = features_df["Production Units"].astype(str).to_numpy()
        crops = features_df["Crop"].astype(str).to_numpy()
        raw_signed = y_true_log - y_pred_log  # negative = over-predicted (downside yield risk)
        abs_raw = np.abs(raw_signed)

        self.global_sigma_fallback = float(np.clip(np.median(abs_raw) * 1.4826, 0.10, 1.0))
        for u in np.unique(units):
            m = units == u
            self.unit_sigma_fallback[str(u)] = float(np.clip(np.median(abs_raw[m]) * 1.4826, 0.10, 1.0))

        sigma = self._estimate_sigma(features_df, self.unit_sigma_fallback, self.global_sigma_fallback)
        norm_abs = abs_raw / sigma
        norm_low = np.maximum(-raw_signed, 0.0) / sigma   # downside shortfall
        norm_high = np.maximum(raw_signed, 0.0) / sigma   # upside surprise

        for alpha in self.alphas:
            self.global_q[alpha] = self._conformal_quantile(norm_abs, alpha)
            self.global_q_low[alpha] = self._conformal_quantile(norm_low, alpha / 2.0)
            self.global_q_high[alpha] = self._conformal_quantile(norm_high, alpha / 2.0)

            for u in np.unique(units):
                m = units == u
                self.unit_q[(alpha, str(u))] = self._conformal_quantile(norm_abs[m], alpha)
                self.unit_q_low[(alpha, str(u))] = self._conformal_quantile(norm_low[m], alpha / 2.0)
                self.unit_q_high[(alpha, str(u))] = self._conformal_quantile(norm_high[m], alpha / 2.0)

            # Crop-level Mondrian calibration with empirical shrinkage toward unit quantile.
            for c in np.unique(crops):
                m = crops == c
                n_c = int(m.sum())
                if n_c >= 40:
                    u_c = str(units[m][0])
                    w = n_c / (n_c + 120.0)
                    q_c = self._conformal_quantile(norm_abs[m], alpha)
                    ql_c = self._conformal_quantile(norm_low[m], alpha / 2.0)
                    qh_c = self._conformal_quantile(norm_high[m], alpha / 2.0)
                    self.crop_q[(alpha, str(c))] = float(w * q_c + (1.0 - w) * self.unit_q[(alpha, u_c)])
                    self.crop_q_low[(alpha, str(c))] = float(w * ql_c + (1.0 - w) * self.unit_q_low[(alpha, u_c)])
                    self.crop_q_high[(alpha, str(c))] = float(w * qh_c + (1.0 - w) * self.unit_q_high[(alpha, u_c)])
        return self

    def predict_interval(
        self,
        features_df: pd.DataFrame,
        y_pred_log: np.ndarray,
        alpha: float = 0.10,
        asymmetric: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower_yield, upper_yield) in original crop units."""
        sigma = self._estimate_sigma(features_df, self.unit_sigma_fallback, self.global_sigma_fallback)
        units = features_df["Production Units"].astype(str).to_numpy()
        crops = features_df["Crop"].astype(str).to_numpy()

        if asymmetric:
            ql = np.array(
                [
                    self.crop_q_low.get(
                        (alpha, c),
                        self.unit_q_low.get((alpha, u), self.global_q_low[alpha]),
                    )
                    for c, u in zip(crops, units, strict=True)
                ],
                dtype=np.float64,
            )
            qh = np.array(
                [
                    self.crop_q_high.get(
                        (alpha, c),
                        self.unit_q_high.get((alpha, u), self.global_q_high[alpha]),
                    )
                    for c, u in zip(crops, units, strict=True)
                ],
                dtype=np.float64,
            )
            lo_log = np.maximum(y_pred_log - ql * sigma, 0.0)
            hi_log = np.minimum(y_pred_log + qh * sigma, 12.0)
        else:
            q = np.array(
                [
                    self.crop_q.get(
                        (alpha, c),
                        self.unit_q.get((alpha, u), self.global_q[alpha]),
                    )
                    for c, u in zip(crops, units, strict=True)
                ],
                dtype=np.float64,
            )
            lo_log = np.maximum(y_pred_log - q * sigma, 0.0)
            hi_log = np.minimum(y_pred_log + q * sigma, 12.0)

        return np.expm1(lo_log), np.expm1(hi_log)
