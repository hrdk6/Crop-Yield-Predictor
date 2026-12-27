"""Leak-free training, feature ablation, Optuna tuning, spatial CV, conformal calibration, and evaluation pipeline."""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import GroupKFold

from crop_yield.config import ProjectConfig
from crop_yield.data import apply_outlier_flag, compute_crop_outlier_bounds
from crop_yield.evaluate import (
    compute_regression_metrics,
    compute_weather_shock_correlation,
    evaluate_by_unit,
    evaluate_conformal_coverage,
    evaluate_per_crop,
    evaluate_slices,
)
from crop_yield.explain import compute_shap_analysis, generate_diagnostic_figures
from crop_yield.features import (
    build_causal_panel,
    get_feature_columns,
)
from crop_yield.models import (
    MondrianConformalCalibrator,
    make_catboost,
    make_lgbm,
    make_ridge_pipeline,
    make_xgb,
    optimize_simplex_weights,
    predict_baselines,
    prepare_catboost_matrix,
    prepare_tree_matrix,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _rmsle(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true_log - np.clip(y_pred_log, 0.0, 12.0)) ** 2)))


def _eval_lgb_fold_bundle(
    x_df: pd.DataFrame,
    y_log: np.ndarray,
    anchor: np.ndarray,
    years: np.ndarray,
    val_years: tuple[int, ...],
    params: dict[str, Any],
    seed: int,
    n_jobs: int,
    residual: bool = True,
    clip_train_resid: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Run expanding-window temporal CV for LightGBM, returning aligned OOF masks & preds."""
    oof_mask = np.isin(years, val_years)
    oof_pred = np.full(len(y_log), np.nan, dtype=np.float64)
    best_iters: list[int] = []

    for vy in val_years:
        tr = years < vy
        va = years == vy
        y_tr = (y_log[tr] - anchor[tr]) if residual else y_log[tr]
        y_va = (y_log[va] - anchor[va]) if residual else y_log[va]
        if residual and clip_train_resid is not None:
            y_tr = np.clip(y_tr, -clip_train_resid, clip_train_resid)

        model = make_lgbm(params, seed=seed + vy, n_jobs=n_jobs)
        model.fit(
            x_df.iloc[tr],
            y_tr,
            eval_set=[(x_df.iloc[va], y_va)],
            eval_metric="rmse",
            callbacks=[],
        )
        # Re-use early stopping cleanly via lightgbm callback.
        best_iters.append(int(model.n_estimators))
        raw_p = model.predict(x_df.iloc[va])
        oof_pred[va] = (anchor[va] + raw_p) if residual else raw_p

    return oof_mask, oof_pred, best_iters


def _fit_lgb_es(
    x_tr: pd.DataFrame,
    y_tr: np.ndarray,
    x_va: pd.DataFrame,
    y_va: np.ndarray,
    params: dict[str, Any],
    seed: int,
    n_jobs: int,
    stopping_rounds: int = 75,
) -> tuple[Any, int]:
    import lightgbm as lgb

    model = make_lgbm(params, seed=seed, n_jobs=n_jobs)
    model.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
    )
    best_it = int(model.best_iteration_ or params.get("n_estimators", 500))
    return model, best_it


def _run_feature_ablations(
    feat_pre: pd.DataFrame,
    meta_pre: pd.DataFrame,
    cfg: ProjectConfig,
) -> pd.DataFrame:
    """Run clean progressive feature-engineering + loss + target ablations on 3 expanding temporal folds."""
    val_years = (2016, 2017, 2018)
    print(f"\n[Ablations] Running progressive feature & target ablations on temporal CV {val_years}...", flush=True)
    years = meta_pre["year_start"].to_numpy()
    y_log = meta_pre["log1p_yield"].to_numpy(dtype=np.float64)
    anchor = feat_pre["anchor_prior"].to_numpy(dtype=np.float64)
    units = meta_pre["Production Units"].astype(str).to_numpy()
    tonnes_m = units == "Tonnes"

    base_params = {
        "n_estimators": 850,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 60,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    }

    experiments: list[tuple[str, str, bool, dict[str, Any], float | None]] = [
        ("1. Cold-Start (No Area)", "cold_start_no_area", False, {}, None),
        ("2. Cold-Start (+Area)", "cold_start", False, {}, None),
        ("3. +EB Hierarchical Priors", "priors_only", True, {}, None),
        ("4. +Lags, EWMA & Trends", "priors_and_lags", True, {}, None),
        ("5. +Acreage & Crop-Mix", "no_shock", True, {}, None),
        ("6. Full (No Current Area)", "no_area", True, {}, None),
        ("7. Full (Direct log1p)", "full", False, {}, None),
        ("8. Full (Residual L2)", "full", True, {}, None),
        ("9. Full (Residual Huber)", "full", True, {"objective": "huber", "alpha": 0.7}, None),
        ("10. Full (Res L2 + Train Clip)", "full", True, {}, 2.5),
    ]

    rows = []
    for label, mode, residual, extra_p, clip_r in experiments:
        t_step = time.time()
        cols = get_feature_columns(mode)
        x_df, _, _ = prepare_tree_matrix(feat_pre, cols)
        oof_pred = np.full(len(y_log), np.nan, dtype=np.float64)
        for vy in val_years:
            tr = years < vy
            va = years == vy
            y_tr = (y_log[tr] - anchor[tr]) if residual else y_log[tr]
            y_va = (y_log[va] - anchor[va]) if residual else y_log[va]
            if residual and clip_r is not None:
                y_tr = np.clip(y_tr, -clip_r, clip_r)
            p = {**base_params, **extra_p}
            mod, _ = _fit_lgb_es(
                x_df.iloc[tr], y_tr, x_df.iloc[va], y_va, p,
                seed=cfg.modeling.random_seed + vy, n_jobs=cfg.modeling.n_jobs, stopping_rounds=45,
            )
            raw_p = mod.predict(x_df.iloc[va])
            oof_pred[va] = (anchor[va] + raw_p) if residual else raw_p

        m_val = np.isin(years, val_years)
        rmsle_all = _rmsle(y_log[m_val], oof_pred[m_val])
        m_ton = m_val & tonnes_m
        rmsle_ton = _rmsle(y_log[m_ton], oof_pred[m_ton])
        y_true_val = meta_pre.loc[m_val, "Yield"].to_numpy()
        y_pred_val = np.expm1(np.clip(oof_pred[m_val], 0.0, 12.0))
        pos = y_true_val > 0
        mdape = float(np.median(100.0 * np.abs(y_true_val[pos] - y_pred_val[pos]) / y_true_val[pos]))
        mse_anc = float(np.mean((y_log[m_val] - anchor[m_val]) ** 2))
        skill = float(100.0 * (1.0 - (rmsle_all**2) / mse_anc))
        rows.append(
            {
                "step": label,
                "mode": mode,
                "n_features": len(cols),
                "target": "residual_over_anchor" if residual else "direct_log1p",
                "cv_rmsle_all": round(rmsle_all, 5),
                "cv_rmsle_tonnes": round(rmsle_ton, 5),
                "cv_mdape_pct": round(mdape, 2),
                "cv_skill_vs_anchor_pct": round(skill, 2),
            }
        )
        print(
            f"  {label:32s} | feats={len(cols):2d} | RMSLE={rmsle_all:.5f} | "
            f"MdAPE={mdape:.2f}% | Skill={skill:+.2f}% ({time.time()-t_step:.1f}s)",
            flush=True,
        )

    ab_df = pd.DataFrame(rows)
    ab_df.to_csv(cfg.paths.metrics_dir / "feature_ablation.csv", index=False)
    return ab_df


def _run_spatial_cold_start_cv(
    feat_pre: pd.DataFrame,
    meta_pre: pd.DataFrame,
    cfg: ProjectConfig,
) -> dict[str, Any]:
    """5-Fold GroupKFold by (State, District) using ONLY cold-start features (no historical yield lags).

    Measures how well our model generalizes to a COMPLETELY UNSEEN district!
    """
    print("\n[Spatial CV] Running 5-fold District-Grouped Cold-Start CV...")
    # Use recent 5 years so it runs swiftly and reflects modern Indian agriculture.
    m = meta_pre["year_start"] >= 2014
    f_sub = feat_pre.loc[m].reset_index(drop=True)
    m_sub = meta_pre.loc[m].reset_index(drop=True)
    groups = (m_sub["State"].astype(str) + "__" + m_sub["District"].astype(str)).to_numpy()
    cols = get_feature_columns("cold_start")
    x_df, _, _ = prepare_tree_matrix(f_sub, cols)
    y_log = m_sub["log1p_yield"].to_numpy(dtype=np.float64)

    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y_log), dtype=np.float64)
    for fold, (tr, va) in enumerate(gkf.split(x_df, y_log, groups)):
        mod, _ = _fit_lgb_es(
            x_df.iloc[tr],
            y_log[tr],
            x_df.iloc[va],
            y_log[va],
            {
                "n_estimators": 800,
                "learning_rate": 0.05,
                "num_leaves": 63,
                "min_child_samples": 40,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            seed=cfg.modeling.random_seed + fold,
            n_jobs=cfg.modeling.n_jobs,
            stopping_rounds=50,
        )
        oof[va] = mod.predict(x_df.iloc[va])

    y_pred = np.expm1(np.clip(oof, 0.0, 12.0))
    res = evaluate_by_unit(m_sub, y_pred)
    ton = res["by_unit"].get("Tonnes", {})
    print(
        f"  Unseen-District Cold-Start (2014-2018, Tonnes): RMSLE={ton.get('rmsle', 0):.4f}, "
        f"MdAPE={ton.get('mdape_pct', 0):.2f}%, Log-R2={ton.get('log_r2', 0):.4f}"
    )
    out = {
        "description": "5-fold GroupKFold grouped by (State, District) on 2014-18 using static+Area features ONLY (zero yield lags).",
        "n_rows": int(len(m_sub)),
        "n_districts": int(len(np.unique(groups))),
        "metrics": res,
    }
    (cfg.paths.metrics_dir / "spatial_cold_start_cv.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _tune_lgbm(
    x_df: pd.DataFrame,
    y_log: np.ndarray,
    anchor: np.ndarray,
    years: np.ndarray,
    cfg: ProjectConfig,
) -> dict[str, Any]:
    print(f"\n[Optuna] Tuning LightGBM Residual ({cfg.modeling.optuna_trials_lgb} trials)...", flush=True)
    val_years = cfg.splits.tuning_val_years

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": 900,
            "learning_rate": 0.05,
            "num_leaves": trial.suggest_int("num_leaves", 31, 111),
            "min_child_samples": trial.suggest_int("min_child_samples", 50, 240),
            "subsample": trial.suggest_float("subsample", 0.65, 0.92),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.2, 12.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.5, 25.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 15.0, 90.0, log=True),
        }
        scores = []
        for vy in val_years:
            tr = years < vy
            va = years == vy
            mod, _ = _fit_lgb_es(
                x_df.iloc[tr],
                y_log[tr] - anchor[tr],
                x_df.iloc[va],
                y_log[va] - anchor[va],
                params,
                seed=cfg.modeling.random_seed + vy,
                n_jobs=cfg.modeling.n_jobs,
                stopping_rounds=40,
            )
            pred = anchor[va] + mod.predict(x_df.iloc[va])
            scores.append(_rmsle(y_log[va], pred))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=cfg.modeling.random_seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=cfg.modeling.optuna_trials_lgb)
    best = dict(study.best_params)
    best["learning_rate"] = 0.03
    best["n_estimators"] = 2000
    print(f"  Best LightGBM tuning RMSLE={study.best_value:.5f} | params={best}", flush=True)
    return best


def _tune_xgb(
    x_df: pd.DataFrame,
    y_log: np.ndarray,
    anchor: np.ndarray,
    years: np.ndarray,
    cfg: ProjectConfig,
) -> dict[str, Any]:
    print(f"\n[Optuna] Tuning XGBoost Residual ({cfg.modeling.optuna_trials_xgb} trials)...", flush=True)
    val_years = cfg.splits.tuning_val_years

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": 850,
            "learning_rate": 0.05,
            "max_bin": 128,
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 20, 140),
            "subsample": trial.suggest_float("subsample", 0.65, 0.92),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.2, 12.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.5, 30.0, log=True),
            "max_cat_threshold": trial.suggest_int("max_cat_threshold", 16, 48),
            "early_stopping_rounds": 40,
        }
        scores = []
        for vy in val_years:
            tr = years < vy
            va = years == vy
            mod = make_xgb(params, seed=cfg.modeling.random_seed + vy, n_jobs=cfg.modeling.n_jobs)
            mod.fit(
                x_df.iloc[tr],
                y_log[tr] - anchor[tr],
                eval_set=[(x_df.iloc[va], y_log[va] - anchor[va])],
                verbose=False,
            )
            pred = anchor[va] + mod.predict(x_df.iloc[va])
            scores.append(_rmsle(y_log[va], pred))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=cfg.modeling.random_seed + 100)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=cfg.modeling.optuna_trials_xgb)
    best = dict(study.best_params)
    best["learning_rate"] = 0.03
    best["n_estimators"] = 1800
    best["max_bin"] = 256
    print(f"  Best XGBoost tuning RMSLE={study.best_value:.5f} | params={best}", flush=True)
    return best


def _tune_catboost(
    x_cb: pd.DataFrame,
    cat_cols: list[str],
    y_log: np.ndarray,
    anchor: np.ndarray,
    years: np.ndarray,
    cfg: ProjectConfig,
) -> dict[str, Any]:
    print(f"\n[Optuna] Tuning CatBoost Residual ({cfg.modeling.optuna_trials_cat} trials)...", flush=True)
    val_years = (cfg.splits.tuning_val_years[-1],)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": 900,
            "learning_rate": 0.07,
            "depth": trial.suggest_int("depth", 5, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.5, 3.0),
        }
        scores = []
        for vy in val_years:
            tr = years < vy
            va = years == vy
            mod = make_catboost(params, seed=cfg.modeling.random_seed + vy, n_jobs=cfg.modeling.n_jobs)
            mod.fit(
                x_cb.iloc[tr],
                y_log[tr] - anchor[tr],
                cat_features=cat_cols,
                eval_set=(x_cb.iloc[va], y_log[va] - anchor[va]),
                early_stopping_rounds=45,
                verbose=False,
            )
            pred = anchor[va] + mod.predict(x_cb.iloc[va])
            scores.append(_rmsle(y_log[va], pred))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=cfg.modeling.random_seed + 200)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=cfg.modeling.optuna_trials_cat)
    best = dict(study.best_params)
    best["learning_rate"] = 0.045
    best["iterations"] = 1800
    print(f"  Best CatBoost tuning RMSLE={study.best_value:.5f} | params={best}", flush=True)
    return best


def _fit_and_predict_unit_specialized_check(
    x_df: pd.DataFrame,
    meta_pre: pd.DataFrame,
    y_log: np.ndarray,
    anchor: np.ndarray,
    years: np.ndarray,
    val_years: tuple[int, ...],
    lgb_params: dict[str, Any],
    unified_oof: np.ndarray,
    cfg: ProjectConfig,
) -> dict[str, Any]:
    """Check whether separate per-unit LightGBM models beat the unified residual model on CV."""
    print("\n[Unit Specialization Check] Testing separate Tonnes/Bales/Nuts models vs Unified residual model...")
    units = meta_pre["Production Units"].astype(str).to_numpy()
    spec_oof = np.full(len(y_log), np.nan, dtype=np.float64)

    for unit in ("Tonnes", "Bales", "Nuts"):
        um = units == unit
        for vy in val_years:
            tr = (years < vy) & um
            va = (years == vy) & um
            if va.sum() == 0:
                continue
            mod, _ = _fit_lgb_es(
                x_df.iloc[tr],
                y_log[tr] - anchor[tr],
                x_df.iloc[va],
                y_log[va] - anchor[va],
                {**lgb_params, "min_child_samples": 25 if unit != "Tonnes" else lgb_params["min_child_samples"]},
                seed=cfg.modeling.random_seed + vy,
                n_jobs=cfg.modeling.n_jobs,
                stopping_rounds=60,
            )
            spec_oof[va] = anchor[va] + mod.predict(x_df.iloc[va])

    m_val = np.isin(years, val_years)
    comparison = {}
    for unit in ("Tonnes", "Bales", "Nuts"):
        mu = m_val & (units == unit)
        u_rmsle = _rmsle(y_log[mu], unified_oof[mu])
        s_rmsle = _rmsle(y_log[mu], spec_oof[mu])
        comparison[unit] = {
            "n_val": int(mu.sum()),
            "unified_rmsle": round(u_rmsle, 5),
            "specialized_rmsle": round(s_rmsle, 5),
            "winner": "specialized" if s_rmsle < u_rmsle else "unified",
        }
        print(f"  {unit:7s}: Unified={u_rmsle:.5f} | Specialized={s_rmsle:.5f} -> {comparison[unit]['winner']}")
    return comparison


def _fit_full_models(
    feat_tr: pd.DataFrame,
    meta_tr: pd.DataFrame,
    feature_cols: list[str],
    lgb_params: dict[str, Any],
    xgb_params: dict[str, Any],
    cat_params: dict[str, Any],
    iters: dict[str, int],
    cfg: ProjectConfig,
    clip_train_resid: float | None,
) -> tuple[dict[str, Any], dict[str, list[str]], list[str]]:
    """Fit all ensemble component models cleanly on a full training split (zero test peeking!)."""
    y_log = meta_tr["log1p_yield"].to_numpy(dtype=np.float64)
    anchor = feat_tr["anchor_prior"].to_numpy(dtype=np.float64)
    y_res = y_log - anchor
    y_res_fit = np.clip(y_res, -clip_train_resid, clip_train_resid) if clip_train_resid is not None else y_res

    x_tree, cat_cats, _ = prepare_tree_matrix(feat_tr, feature_cols)
    x_cb, cat_cols = prepare_catboost_matrix(feat_tr, feature_cols)

    models: dict[str, Any] = {}

    # 1. Ridge residual anchor.
    ridge = make_ridge_pipeline(feature_cols, alpha=150.0)
    ridge.fit(feat_tr[feature_cols], y_res_fit)
    models["ridge_res"] = ridge

    # 2. LightGBM Residual L2 (Tuned).
    p_lgb_l2 = {**lgb_params, "n_estimators": iters["lgb_res_l2"]}
    lgb_l2 = make_lgbm(p_lgb_l2, seed=cfg.modeling.random_seed, n_jobs=cfg.modeling.n_jobs)
    lgb_l2.fit(x_tree, y_res_fit)
    models["lgb_res_l2"] = lgb_l2

    # 3. LightGBM Residual Huber (robust loss diversity).
    p_lgb_hub = {
        **lgb_params,
        "objective": "huber",
        "alpha": 0.7,
        "n_estimators": iters["lgb_res_huber"],
    }
    lgb_hub = make_lgbm(p_lgb_hub, seed=cfg.modeling.random_seed + 11, n_jobs=cfg.modeling.n_jobs)
    lgb_hub.fit(x_tree, y_res)
    models["lgb_res_huber"] = lgb_hub

    # 4. LightGBM Direct log1p(y) (target parameterization diversity).
    p_lgb_dir = {**lgb_params, "n_estimators": iters["lgb_direct"]}
    lgb_dir = make_lgbm(p_lgb_dir, seed=cfg.modeling.random_seed + 22, n_jobs=cfg.modeling.n_jobs)
    lgb_dir.fit(x_tree, y_log)
    models["lgb_direct"] = lgb_dir

    # 5. XGBoost Residual (Tuned).
    p_xgb = {**xgb_params, "n_estimators": iters["xgb_res"], "early_stopping_rounds": None}
    xgb_mod = make_xgb(p_xgb, seed=cfg.modeling.random_seed + 33, n_jobs=cfg.modeling.n_jobs)
    xgb_mod.fit(x_tree, y_res_fit, verbose=False)
    models["xgb_res"] = xgb_mod

    # 6. CatBoost Residual (Tuned).
    p_cat = {**cat_params, "iterations": iters["cat_res"]}
    cat_mod = make_catboost(p_cat, seed=cfg.modeling.random_seed + 44, n_jobs=cfg.modeling.n_jobs)
    cat_mod.fit(x_cb, y_res_fit, cat_features=cat_cols, verbose=False)
    models["cat_res"] = cat_mod

    return models, cat_cats, cat_cols


def predict_ensemble_components(
    models: dict[str, Any],
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    cat_cats: dict[str, list[str]],
    weights: dict[str, float],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generate component log1p predictions and weighted ensemble log1p prediction."""
    anchor = feat_df["anchor_prior"].to_numpy(dtype=np.float64)
    x_tree, _, _ = prepare_tree_matrix(feat_df, feature_cols, cat_categories=cat_cats)
    x_cb, _ = prepare_catboost_matrix(feat_df, feature_cols)

    preds: dict[str, np.ndarray] = {}
    if "ridge_res" in models:
        preds["ridge_res"] = anchor + models["ridge_res"].predict(feat_df[feature_cols])
    if "lgb_res_l2" in models:
        preds["lgb_res_l2"] = anchor + models["lgb_res_l2"].predict(x_tree)
    if "lgb_res_huber" in models:
        preds["lgb_res_huber"] = anchor + models["lgb_res_huber"].predict(x_tree)
    if "lgb_direct" in models:
        preds["lgb_direct"] = models["lgb_direct"].predict(x_tree)
    if "xgb_res" in models:
        preds["xgb_res"] = anchor + models["xgb_res"].predict(x_tree)
    if "cat_res" in models:
        preds["cat_res"] = anchor + models["cat_res"].predict(x_cb)

    ens_log = np.zeros(len(feat_df), dtype=np.float64)
    for k, w in weights.items():
        ens_log += float(w) * preds[k]
    ens_log = np.clip(ens_log, 0.0, 12.0)
    return ens_log, preds


def run_training_pipeline(cleaned_df: pd.DataFrame, cfg: ProjectConfig) -> dict[str, Any]:
    """Execute full leak-free ML lifecycle end-to-end."""
    t0 = time.time()
    cfg.paths.ensure_dirs()
    val_years = cfg.splits.cv_val_years
    test_year = cfg.splits.test_year
    partial_year = cfg.splits.partial_forward_year

    # 1. Build (or load cached) strictly causal features up through 2018-19 (2019-20 labels NEVER touched!).
    cache_dir = cfg.paths.data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp_path = cache_dir / "feat_pre2019.parquet"
    mp_path = cache_dir / "meta_pre2019.parquet"
    ft_path = cache_dir / "feat_test2019.parquet"
    mt_path = cache_dir / "meta_test2019.parquet"
    eng_path = cache_dir / "engine_pre2019.joblib"

    if fp_path.exists() and mp_path.exists() and ft_path.exists() and mt_path.exists():
        print("\n[Features] Loading cached strictly causal panels (<=2018-19 & 2019-20)...", flush=True)
        feat_pre = pd.read_parquet(fp_path)
        meta_pre = pd.read_parquet(mp_path)
        feat_test = pd.read_parquet(ft_path)
        meta_test = pd.read_parquet(mt_path)
    else:
        print("\n[Features] Building strictly causal panel (1998-99 to 2018-19)...", flush=True)
        feat_pre, meta_pre, engine_pre2019 = build_causal_panel(
            cleaned_df,
            min_target_year=cfg.splits.min_train_target_year,
            max_target_year=test_year - 1,
            cfg=cfg.features,
        )
        raw_test_2019 = cleaned_df.loc[cleaned_df["year_start"] == test_year].sort_values(
            ["year_start", "State", "District", "Crop", "Season"], kind="mergesort"
        ).reset_index(drop=True)
        feat_test = engine_pre2019.transform_batch(
            raw_test_2019[
                ["State", "District", "Crop", "Season", "Production Units", "year_start", "Area", "is_aggregate_crop"]
            ]
        )
        meta_test = raw_test_2019[
            [
                "State", "District", "Crop", "Season", "Year", "year_start",
                "Production Units", "Area", "Production", "Yield", "log1p_yield",
                "is_zero_yield", "is_aggregate_crop",
            ]
        ].reset_index(drop=True)
        feat_pre.to_parquet(fp_path, index=False)
        meta_pre.to_parquet(mp_path, index=False)
        feat_test.to_parquet(ft_path, index=False)
        meta_test.to_parquet(mt_path, index=False)
        joblib.dump(engine_pre2019, eng_path, compress=3)
    print(f"  Pre-test feature panel: {feat_pre.shape} | Held-out 2019-20 test: {feat_test.shape}", flush=True)

    # 2. Progressive Feature & Target Ablation.
    ablation_df = _run_feature_ablations(feat_pre, meta_pre, cfg)
    # Decide whether training-only residual clipping (|r|<=2.5) improves untouched CV.
    r_l2 = float(ablation_df.loc[ablation_df["step"] == "8. Full (Residual L2)", "cv_rmsle_all"].iloc[0])
    r_clip = float(ablation_df.loc[ablation_df["step"] == "10. Full (Res L2 + Train Clip)", "cv_rmsle_all"].iloc[0])
    use_clip_val = 2.5 if r_clip < r_l2 else None
    print(f"  Selected train residual clip: {use_clip_val} (L2={r_l2:.5f} vs Clipped={r_clip:.5f})")

    # 3. Spatial Cold-Start CV (unseen-district benchmark).
    spatial_cv = _run_spatial_cold_start_cv(feat_pre, meta_pre, cfg)

    # 4. Prepare full-feature matrices for tuning & 5-fold temporal CV.
    feature_cols = get_feature_columns("full")
    x_tree_pre, _, _ = prepare_tree_matrix(feat_pre, feature_cols)
    x_cb_pre, cat_cols = prepare_catboost_matrix(feat_pre, feature_cols)
    years_pre = meta_pre["year_start"].to_numpy()
    y_log_pre = meta_pre["log1p_yield"].to_numpy(dtype=np.float64)
    anchor_pre = feat_pre["anchor_prior"].to_numpy(dtype=np.float64)

    # 5. Optuna Hyperparameter Tuning (strictly pre-test!).
    lgb_params = _tune_lgbm(x_tree_pre, y_log_pre, anchor_pre, years_pre, cfg)
    xgb_params = _tune_xgb(x_tree_pre, y_log_pre, anchor_pre, years_pre, cfg)
    cat_params = _tune_catboost(x_cb_pre, cat_cols, y_log_pre, anchor_pre, years_pre, cfg)

    # 6. Full 5-Fold Expanding Temporal CV for ALL models + baselines.
    print("\n[CV] Running full 5-fold expanding-window temporal CV (2014-15 to 2018-19)...")
    oof_mask = np.isin(years_pre, val_years)
    oof_preds: dict[str, np.ndarray] = {}
    best_iters_map: dict[str, list[int]] = {
        "lgb_res_l2": [],
        "lgb_res_huber": [],
        "lgb_direct": [],
        "xgb_res": [],
        "cat_res": [],
    }
    for k in ("ridge_res", "lgb_res_l2", "lgb_res_huber", "lgb_direct", "xgb_res", "cat_res"):
        oof_preds[k] = np.full(len(y_log_pre), np.nan, dtype=np.float64)

    for vy in val_years:
        tr = years_pre < vy
        va = years_pre == vy
        y_res_tr = y_log_pre[tr] - anchor_pre[tr]
        y_res_fit = np.clip(y_res_tr, -use_clip_val, use_clip_val) if use_clip_val is not None else y_res_tr
        y_res_va = y_log_pre[va] - anchor_pre[va]

        # Ridge.
        ridge = make_ridge_pipeline(feature_cols, alpha=150.0)
        ridge.fit(feat_pre.iloc[tr][feature_cols], y_res_fit)
        oof_preds["ridge_res"][va] = anchor_pre[va] + ridge.predict(feat_pre.iloc[va][feature_cols])

        # LightGBM Residual L2 (Tuned).
        lgb_l2, bi = _fit_lgb_es(
            x_tree_pre.iloc[tr], y_res_fit, x_tree_pre.iloc[va], y_res_va,
            lgb_params, seed=cfg.modeling.random_seed + vy, n_jobs=cfg.modeling.n_jobs, stopping_rounds=75,
        )
        best_iters_map["lgb_res_l2"].append(bi)
        oof_preds["lgb_res_l2"][va] = anchor_pre[va] + lgb_l2.predict(x_tree_pre.iloc[va])

        # LightGBM Residual Huber.
        hub_p = {**lgb_params, "objective": "huber", "alpha": 0.7}
        lgb_hub, bi = _fit_lgb_es(
            x_tree_pre.iloc[tr], y_res_tr, x_tree_pre.iloc[va], y_res_va,
            hub_p, seed=cfg.modeling.random_seed + 11 + vy, n_jobs=cfg.modeling.n_jobs, stopping_rounds=75,
        )
        best_iters_map["lgb_res_huber"].append(bi)
        oof_preds["lgb_res_huber"][va] = anchor_pre[va] + lgb_hub.predict(x_tree_pre.iloc[va])

        # LightGBM Direct log1p(y).
        lgb_dir, bi = _fit_lgb_es(
            x_tree_pre.iloc[tr], y_log_pre[tr], x_tree_pre.iloc[va], y_log_pre[va],
            lgb_params, seed=cfg.modeling.random_seed + 22 + vy, n_jobs=cfg.modeling.n_jobs, stopping_rounds=75,
        )
        best_iters_map["lgb_direct"].append(bi)
        oof_preds["lgb_direct"][va] = lgb_dir.predict(x_tree_pre.iloc[va])

        # XGBoost Residual (Tuned).
        xgb_m = make_xgb(xgb_params, seed=cfg.modeling.random_seed + 33 + vy, n_jobs=cfg.modeling.n_jobs)
        xgb_m.fit(
            x_tree_pre.iloc[tr], y_res_fit,
            eval_set=[(x_tree_pre.iloc[va], y_res_va)],
            verbose=False,
        )
        best_iters_map["xgb_res"].append(int((xgb_m.best_iteration or 400) + 1))
        oof_preds["xgb_res"][va] = anchor_pre[va] + xgb_m.predict(x_tree_pre.iloc[va])

        # CatBoost Residual (Tuned).
        cat_m = make_catboost(cat_params, seed=cfg.modeling.random_seed + 44 + vy, n_jobs=cfg.modeling.n_jobs)
        cat_m.fit(
            x_cb_pre.iloc[tr], y_res_fit,
            cat_features=cat_cols,
            eval_set=(x_cb_pre.iloc[va], y_res_va),
            early_stopping_rounds=75,
            verbose=False,
        )
        best_iters_map["cat_res"].append(int((cat_m.get_best_iteration() or 500) + 1))
        oof_preds["cat_res"][va] = anchor_pre[va] + cat_m.predict(x_cb_pre.iloc[va])

        print(f"  Fold {vy}: LGB_L2={_rmsle(y_log_pre[va], oof_preds['lgb_res_l2'][va]):.5f} | "
              f"LGB_Hub={_rmsle(y_log_pre[va], oof_preds['lgb_res_huber'][va]):.5f} | "
              f"LGB_Dir={_rmsle(y_log_pre[va], oof_preds['lgb_direct'][va]):.5f} | "
              f"XGB={_rmsle(y_log_pre[va], oof_preds['xgb_res'][va]):.5f} | "
              f"CAT={_rmsle(y_log_pre[va], oof_preds['cat_res'][va]):.5f} | "
              f"Ridge={_rmsle(y_log_pre[va], oof_preds['ridge_res'][va]):.5f}", flush=True)

    # 7. Check Unit Specialization vs Unified Model on CV.
    unit_spec_check = _fit_and_predict_unit_specialized_check(
        x_tree_pre, meta_pre, y_log_pre, anchor_pre, years_pre, val_years,
        lgb_params, oof_preds["lgb_res_l2"], cfg,
    )

    # 8. Optimize convex ensemble weights strictly on OOF temporal CV!
    oof_comp_val = {k: np.clip(v[oof_mask], 0.0, 12.0) for k, v in oof_preds.items()}
    weights = optimize_simplex_weights(oof_comp_val, y_log_pre[oof_mask], l2_penalty=1e-4)
    oof_ens = np.zeros(int(oof_mask.sum()), dtype=np.float64)
    for k, w in weights.items():
        oof_ens += float(w) * oof_comp_val[k]
    print(f"\n[Ensemble] Optimal OOF Simplex Weights: {weights}")
    print(f"  Ensemble OOF RMSLE: {_rmsle(y_log_pre[oof_mask], oof_ens):.5f}")

    # Build CV comparison table including all baselines!
    pretty_names = {
        "ridge_res": "Ridge (Residual)",
        "lgb_res_l2": "LightGBM (Residual L2, Tuned)",
        "lgb_res_huber": "LightGBM (Residual Huber)",
        "lgb_direct": "LightGBM (Direct log1p)",
        "xgb_res": "XGBoost (Residual, Tuned)",
        "cat_res": "CatBoost (Residual, Tuned)",
    }
    units_val = meta_pre.loc[oof_mask, "Production Units"].astype(str).to_numpy()
    tonnes_val = units_val == "Tonnes"
    y_val_raw = meta_pre.loc[oof_mask, "Yield"].to_numpy(dtype=np.float64)
    y_val_log = y_log_pre[oof_mask]
    anc_val = anchor_pre[oof_mask]

    cv_rows = []
    # Baselines on identical OOF rows.
    bl_oof = predict_baselines(feat_pre.loc[oof_mask])
    for bname, bp in bl_oof.items():
        lp = np.log1p(np.clip(bp, 0.0, None))
        mt = compute_regression_metrics(y_val_raw[tonnes_val], bp[tonnes_val], y_ref_log1p=anc_val[tonnes_val])
        cv_rows.append(
            {
                "model": bname,
                "cv_rmsle_all": round(_rmsle(y_val_log, lp), 5),
                "cv_rmsle_tonnes": round(mt["rmsle"], 5),
                "cv_rmse_tonnes": round(mt["rmse"], 4),
                "cv_mae_tonnes": round(mt["mae"], 4),
                "cv_log_r2_tonnes": round(mt["log_r2"], 4),
                "cv_mdape_tonnes_pct": round(mt["mdape_pct"], 2),
                "cv_within20_tonnes_pct": round(mt["within_20_pct"], 2),
                "cv_skill_vs_anchor_pct": round(mt["skill_vs_ref_pct"], 2),
            }
        )
    for k, lp in {**oof_comp_val, "ensemble": oof_ens}.items():
        rp = np.expm1(np.clip(lp, 0.0, 12.0))
        mt = compute_regression_metrics(y_val_raw[tonnes_val], rp[tonnes_val], y_ref_log1p=anc_val[tonnes_val])
        cv_rows.append(
            {
                "model": "Ensemble (Weighted Blend)" if k == "ensemble" else pretty_names[k],
                "cv_rmsle_all": round(_rmsle(y_val_log, lp), 5),
                "cv_rmsle_tonnes": round(mt["rmsle"], 5),
                "cv_rmse_tonnes": round(mt["rmse"], 4),
                "cv_mae_tonnes": round(mt["mae"], 4),
                "cv_log_r2_tonnes": round(mt["log_r2"], 4),
                "cv_mdape_tonnes_pct": round(mt["mdape_pct"], 2),
                "cv_within20_tonnes_pct": round(mt["within_20_pct"], 2),
                "cv_skill_vs_anchor_pct": round(mt["skill_vs_ref_pct"], 2),
            }
        )
    cv_comp_df = pd.DataFrame(cv_rows).sort_values("cv_rmsle_all").reset_index(drop=True)
    cv_comp_df.to_csv(cfg.paths.metrics_dir / "cv_model_comparison.csv", index=False)

    # Check best single model vs ensemble strictly on CV!
    single_best = cv_comp_df.loc[~cv_comp_df["model"].str.contains("Ensemble|Baseline")].iloc[0]
    ens_row = cv_comp_df.loc[cv_comp_df["model"].str.contains("Ensemble")].iloc[0]
    print(f"  Best single CV model: {single_best['model']} ({single_best['cv_rmsle_all']:.5f})")
    print(f"  Ensemble CV RMSLE:    {ens_row['cv_rmsle_all']:.5f}")

    # 9. Fit Mondrian Conformal Calibrator strictly on OOF temporal residuals (2014-18)!
    conformal_cal = MondrianConformalCalibrator(alphas=cfg.modeling.conformal_alphas)
    conformal_cal.fit(feat_pre.loc[oof_mask], y_val_log, oof_ens)

    # 10. Iteration counts derived strictly from CV median * 1.12 (ZERO peeking at 2019-20!).
    final_iters = {k: max(120, int(round(np.median(v) * 1.12))) for k, v in best_iters_map.items()}
    print(f"\n[Final Eval Fit] Fitting models strictly on 1998-99..2018-19 with CV-derived iterations: {final_iters}")
    eval_models, eval_cat_cats, eval_cat_cols = _fit_full_models(
        feat_pre, meta_pre, feature_cols, lgb_params, xgb_params, cat_params, final_iters, cfg, use_clip_val
    )

    # 11. SINGLE-SHOT HELD-OUT 2019-20 EVALUATION (33 reporting states/UTs, 19,000 labeled rows)!
    test_ens_log, test_comp_logs = predict_ensemble_components(
        eval_models, feat_test, feature_cols, eval_cat_cats, weights
    )
    test_ens_yield = np.expm1(test_ens_log)
    test_anchor = feat_test["anchor_prior"].to_numpy(dtype=np.float64)

    bounds_pre = compute_crop_outlier_bounds(
        cleaned_df.loc[cleaned_df["year_start"] < test_year],
        multiplier=cfg.data.outlier_p99_multiplier,
        min_abs_tonnes=cfg.data.outlier_min_abs_tonnes,
    )
    test_clean_mask = ~apply_outlier_flag(meta_test, bounds_pre).to_numpy()

    test_metrics = evaluate_by_unit(meta_test, test_ens_yield, ref_log1p=test_anchor, clean_mask=test_clean_mask)

    # Test leaderboard for ALL baselines + models + ensemble (strictly for honest reporting).
    test_bl = predict_baselines(feat_test)
    test_board_rows = []
    for bname, bp in test_bl.items():
        bm = evaluate_by_unit(meta_test, bp, ref_log1p=test_anchor)
        ton = bm["by_unit"]["Tonnes"]
        test_board_rows.append(
            {
                "model": bname,
                "test_rmsle_all": round(bm["overall_log_space_all_units"]["rmsle"], 5),
                "test_rmsle_tonnes": round(ton["rmsle"], 5),
                "test_rmse_tonnes": round(ton["rmse"], 4),
                "test_mae_tonnes": round(ton["mae"], 4),
                "test_r2_tonnes": round(ton["r2"], 4),
                "test_log_r2_tonnes": round(ton["log_r2"], 4),
                "test_wmape_tonnes_pct": round(ton["wmape_pct"], 2),
                "test_area_wmape_tonnes_pct": round(ton["area_weighted_wmape_pct"], 2),
                "test_mdape_tonnes_pct": round(ton["mdape_pct"], 2),
                "test_within20_tonnes_pct": round(ton["within_20_pct"], 2),
                "test_skill_vs_anchor_pct": round(ton["skill_vs_ref_pct"], 2),
            }
        )
    for k, lp in {**test_comp_logs, "ensemble": test_ens_log}.items():
        rp = np.expm1(np.clip(lp, 0.0, 12.0))
        mm = evaluate_by_unit(meta_test, rp, ref_log1p=test_anchor)
        ton = mm["by_unit"]["Tonnes"]
        test_board_rows.append(
            {
                "model": "Ensemble (Weighted Blend)" if k == "ensemble" else pretty_names[k],
                "test_rmsle_all": round(mm["overall_log_space_all_units"]["rmsle"], 5),
                "test_rmsle_tonnes": round(ton["rmsle"], 5),
                "test_rmse_tonnes": round(ton["rmse"], 4),
                "test_mae_tonnes": round(ton["mae"], 4),
                "test_r2_tonnes": round(ton["r2"], 4),
                "test_log_r2_tonnes": round(ton["log_r2"], 4),
                "test_wmape_tonnes_pct": round(ton["wmape_pct"], 2),
                "test_area_wmape_tonnes_pct": round(ton["area_weighted_wmape_pct"], 2),
                "test_mdape_tonnes_pct": round(ton["mdape_pct"], 2),
                "test_within20_tonnes_pct": round(ton["within_20_pct"], 2),
                "test_skill_vs_anchor_pct": round(ton["skill_vs_ref_pct"], 2),
            }
        )
    test_board_df = pd.DataFrame(test_board_rows).sort_values("test_rmsle_all").reset_index(drop=True)
    test_board_df.to_csv(cfg.paths.metrics_dir / "test_2019_20_leaderboard.csv", index=False)

    # Conformal prediction audit on untouched 2019-20!
    conformal_audit: dict[str, Any] = {}
    lo90 = hi90 = np.zeros_like(test_ens_yield)
    for alpha in cfg.modeling.conformal_alphas:
        label = f"{int(round((1.0 - alpha) * 100))}%"
        lo_a, hi_a = conformal_cal.predict_interval(feat_test, test_ens_log, alpha=alpha, asymmetric=True)
        lo_s, hi_s = conformal_cal.predict_interval(feat_test, test_ens_log, alpha=alpha, asymmetric=False)
        cov_a = evaluate_conformal_coverage(meta_test, lo_a, hi_a, 1.0 - alpha)
        cov_s = evaluate_conformal_coverage(meta_test, lo_s, hi_s, 1.0 - alpha)
        conformal_audit[label] = {**cov_a, "symmetric_comparison_coverage_pct": cov_s["overall_empirical_coverage_pct"]}
        if abs(alpha - 0.10) < 1e-6:
            lo90, hi90 = lo_a, hi_a

    # Per-crop leaderboard, slices, and weather-shock residual analysis.
    per_crop_df = evaluate_per_crop(meta_test, test_ens_yield, ref_log1p=test_anchor)
    per_crop_df.to_csv(cfg.paths.metrics_dir / "test_2019_20_per_crop.csv", index=False)

    slices = evaluate_slices(meta_test, feat_test, test_ens_yield)
    for sname, sdf in slices.items():
        sdf.to_csv(cfg.paths.metrics_dir / f"test_2019_20_slice_{sname}.csv", index=False)

    # Weather-shock residual correlation across 2014-2019 (OOF + Test = 6 complete national years!).
    shock_meta = pd.concat([meta_pre.loc[oof_mask], meta_test], axis=0).reset_index(drop=True)
    shock_pred = np.concatenate([np.expm1(oof_ens), test_ens_yield])
    weather_shock = compute_weather_shock_correlation(shock_meta, shock_pred)
    (cfg.paths.metrics_dir / "weather_shock_analysis.json").write_text(
        json.dumps(weather_shock, indent=2), encoding="utf-8"
    )

    # Worst test-error case audit (for transparent model critique!).
    test_err_df = meta_test[["State", "District", "Crop", "Season", "Production Units", "Area", "Yield"]].copy()
    test_err_df["predicted_yield"] = np.round(test_ens_yield, 4)
    test_err_df["pi90_low"] = np.round(lo90, 4)
    test_err_df["pi90_high"] = np.round(hi90, 4)
    test_err_df["abs_log_err"] = np.abs(np.log1p(test_err_df["Yield"]) - np.log1p(test_err_df["predicted_yield"]))
    test_err_df["dcs_hist_count"] = feat_test["dcs_hist_count"].to_numpy()
    test_err_df.sort_values("abs_log_err", ascending=False).head(50).to_csv(
        cfg.paths.metrics_dir / "test_2019_20_worst_errors.csv", index=False
    )

    # Save compact test predictions parquet for dashboard explorer!
    test_err_df["covered_90"] = ((test_err_df["Yield"] >= lo90) & (test_err_df["Yield"] <= hi90)).astype("int8")
    test_err_df.to_parquet(cfg.paths.data_dir / "test_2019_20_predictions.parquet", index=False)

    # 12. SHAP Explainability + Diagnostic Plots.
    print("\n[Explainability] Computing exact TreeSHAP values and generating diagnostic plots...")
    shap_summary = compute_shap_analysis(
        eval_models["lgb_res_l2"], feat_test, meta_test, feature_cols, eval_cat_cats, cfg
    )
    generate_diagnostic_figures(
        ablation_df=ablation_df,
        model_comparison_df=cv_comp_df,
        per_crop_test_df=per_crop_df,
        slices=slices,
        test_meta=meta_test,
        test_pred_yield=test_ens_yield,
        test_lo90=lo90,
        test_hi90=hi90,
        conformal_audit=conformal_audit,
        weather_shock=weather_shock,
        cfg=cfg,
    )

    # 13. Refit Production Bundle on ALL complete national data (1998-99..2019-20) & audit partial 2020-21 Uttarakhand!
    print("\n[Production Refit] Building full causal panel through 2019-20 and auditing partial 2020-21 (Uttarakhand)...")
    feat_prod, meta_prod, engine_prod = build_causal_panel(
        cleaned_df,
        min_target_year=cfg.splits.min_train_target_year,
        max_target_year=test_year,
        cfg=cfg.features,
    )
    # Slightly bump iteration budget by ~3% for +6% training rows.
    prod_iters = {k: int(round(v * 1.03)) for k, v in final_iters.items()}
    prod_models, prod_cat_cats, prod_cat_cols = _fit_full_models(
        feat_prod, meta_prod, feature_cols, lgb_params, xgb_params, cat_params, prod_iters, cfg, use_clip_val
    )

    # Forward audit on partial 2020-21 (319 rows, Uttarakhand only).
    raw_2020 = cleaned_df.loc[cleaned_df["year_start"] == partial_year].sort_values(
        ["year_start", "State", "District", "Crop", "Season"], kind="mergesort"
    ).reset_index(drop=True)
    feat_2020 = engine_prod.transform_batch(
        raw_2020[
            ["State", "District", "Crop", "Season", "Production Units", "year_start", "Area", "is_aggregate_crop"]
        ]
    )
    p2020_log, _ = predict_ensemble_components(prod_models, feat_2020, feature_cols, prod_cat_cats, weights)
    p2020_yield = np.expm1(p2020_log)
    lo90_20, hi90_20 = conformal_cal.predict_interval(feat_2020, p2020_log, alpha=0.10, asymmetric=True)
    forward_2020_metrics = {
        "note": "Partial year (Uttarakhand only, n=319) evaluated with production bundle fit through 2019-20.",
        "metrics": evaluate_by_unit(raw_2020, p2020_yield, ref_log1p=feat_2020["anchor_prior"].to_numpy()),
        "conformal_90": evaluate_conformal_coverage(raw_2020, lo90_20, hi90_20, 0.90),
    }
    (cfg.paths.metrics_dir / "forward_audit_2020_21.json").write_text(
        json.dumps(forward_2020_metrics, indent=2), encoding="utf-8"
    )

    # Save compact historical metadata lookup for API & Streamlit cascading dropdowns & sparklines!
    hist_for_ui = cleaned_df[
        ["State", "District", "Crop", "Season", "Year", "year_start", "Production Units", "Area", "Production", "Yield"]
    ].copy()
    hist_for_ui.to_parquet(cfg.paths.data_dir / "history_lookup.parquet", index=False)

    # Build entity catalog for fast UI loading.
    crop_unit_map = cleaned_df.groupby("Crop")["Production Units"].first().to_dict()
    state_districts = (
        cleaned_df.groupby("State")["District"].apply(lambda s: sorted(s.unique().tolist())).to_dict()
    )
    crop_seasons = (
        cleaned_df.groupby("Crop")["Season"].apply(lambda s: sorted(s.unique().tolist())).to_dict()
    )
    catalog = {
        "states": sorted(state_districts.keys()),
        "state_districts": state_districts,
        "crops": sorted(crop_unit_map.keys()),
        "crop_unit_map": crop_unit_map,
        "crop_seasons": crop_seasons,
        "seasons": sorted(cleaned_df["Season"].unique().tolist()),
        "aggregate_crops": list(cfg.data.aggregate_crops),
        "last_complete_history_year": int(engine_prod.last_history_year),
        "max_dataset_year": int(cleaned_df["year_start"].max()),
    }
    (cfg.paths.models_dir / "entity_catalog.json").write_text(
        json.dumps(catalog, indent=2), encoding="utf-8"
    )

    # Save production serving artifact bundle.
    bundle = {
        "version": "1.0.0",
        "feature_cols": feature_cols,
        "cat_categories": prod_cat_cats,
        "cat_cols": prod_cat_cols,
        "models": prod_models,
        "weights": weights,
        "feature_engine": engine_prod,
        "conformal": conformal_cal,
        "catalog": catalog,
        "hyperparameters": {
            "lgb_params": lgb_params,
            "xgb_params": xgb_params,
            "cat_params": cat_params,
            "final_iters_eval_2018": final_iters,
            "final_iters_prod_2019": prod_iters,
            "clip_train_resid": use_clip_val,
        },
        "trained_through_year": int(test_year),
    }
    bundle_path = cfg.paths.models_dir / "production_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)

    elapsed = round(time.time() - t0, 1)
    summary_payload = {
        "elapsed_seconds": elapsed,
        "bundle_size_mb": round(bundle_mb, 2),
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "ensemble_weights": weights,
        "unit_specialization_check": unit_spec_check,
        "hyperparameters": bundle["hyperparameters"],
        "cv_best_iterations": best_iters_map,
        "test_2019_20_metrics": test_metrics,
        "conformal_audit_2019_20": conformal_audit,
        "spatial_cold_start_cv_summary": spatial_cv["metrics"]["by_unit"].get("Tonnes", {}),
        "weather_shock_summary": {
            "icc_state_crop_season_year": weather_shock.get("icc_state_crop_season_year"),
            "icc_state_season_year_monsoon_proxy": weather_shock.get("icc_state_season_year_monsoon_proxy"),
            "interpretation": weather_shock.get("interpretation"),
        },
        "forward_audit_2020_21": forward_2020_metrics,
        "top_10_shap_features": shap_summary["top_20_features"][:10],
    }
    (cfg.paths.metrics_dir / "training_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    print(f"\n=== PIPELINE COMPLETE in {elapsed:.1f}s | Bundle: {bundle_mb:.2f} MB ===")
    print("2019-20 Held-Out National Test Metrics (Ensemble, Untouched Test Set):")
    for unit, m in test_metrics["by_unit"].items():
        print(
            f"  {unit:7s} (n={m['n']:5d}): RMSLE={m['rmsle']:.4f} | RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} | "
            f"R2={m['r2']:.4f} | Log-R2={m['log_r2']:.4f} | WMAPE={m['wmape_pct']:.2f}% | "
            f"Area-WMAPE={m.get('area_weighted_wmape_pct', 0):.2f}% | MdAPE={m['mdape_pct']:.2f}% | "
            f"Skill={m.get('skill_vs_ref_pct', 0):+.2f}%"
        )
    print("Conformal Interval Coverage (2019-20 Holdout):")
    for lbl, cinfo in conformal_audit.items():
        print(f"  {lbl} nominal -> {cinfo['overall_empirical_coverage_pct']:.2f}% empirical coverage")

    return summary_payload
