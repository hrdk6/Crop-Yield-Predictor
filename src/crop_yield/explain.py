"""SHAP explainability and publication-grade model diagnostic visualizations."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from crop_yield.config import ProjectConfig
from crop_yield.eda import PALETTE, _style_axes
from crop_yield.models import prepare_tree_matrix


def compute_shap_analysis(
    lgbm_model: Any,
    features_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    feature_cols: list[str],
    cat_categories: dict[str, list[str]],
    cfg: ProjectConfig,
) -> dict[str, Any]:
    """Compute exact TreeSHAP explanations on a stratified sample of the held-out 2019-20 test set."""
    rng = np.random.default_rng(cfg.modeling.random_seed)
    n_total = len(features_df)
    sample_n = min(cfg.modeling.shap_sample_size, n_total)
    idx = np.sort(rng.choice(n_total, size=sample_n, replace=False))

    x_sample, _, _ = prepare_tree_matrix(features_df.iloc[idx], feature_cols, cat_categories)
    meta_sample = meta_df.iloc[idx].reset_index(drop=True)

    explainer = shap.TreeExplainer(lgbm_model)
    shap_values = explainer.shap_values(x_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_arr = np.asarray(shap_values, dtype=np.float64)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    imp_df = (
        pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(cfg.paths.metrics_dir / "shap_global_importance.csv", index=False)

    # Save SHAP importance bar chart.
    fig_dir = cfg.paths.figures_dir
    top_imp = imp_df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=150)
    ax.barh(top_imp["feature"], top_imp["mean_abs_shap"], color=PALETTE["primary"], alpha=0.9)
    ax.set_xlabel("Mean |SHAP Value| (Impact on log1p Yield Residual vs Anchor Prior)", fontsize=10)
    ax.set_title("Global Feature Importance via Exact TreeSHAP (2019-20 Holdout)", fontsize=12.5, fontweight="bold", pad=12)
    _style_axes(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "08_shap_global_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save SHAP beeswarm plot (top 18 features, numeric representation for color mapping).
    top_feats = imp_df.head(18)["feature"].tolist()
    top_idx = [feature_cols.index(f) for f in top_feats]
    x_disp = x_sample[top_feats].copy()
    for col in x_disp.columns:
        if isinstance(x_disp[col].dtype, pd.CategoricalDtype):
            x_disp[col] = x_disp[col].cat.codes.astype(np.float32)
    plt.figure(figsize=(10.8, 7.2), dpi=150)
    shap.summary_plot(
        shap_arr[:, top_idx],
        x_disp,
        feature_names=top_feats,
        max_display=18,
        show=False,
    )
    plt.title("SHAP Summary Beeswarm — How Drivers Shift Forecast Yield Relative to History", fontsize=11.5, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "09_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save per-crop top drivers for major crops (powers rich dashboard insights!).
    crop_drivers: dict[str, list[dict[str, float]]] = {}
    for crop in ["Rice", "Wheat", "Maize", "Sugarcane", "Potato", "Soyabean", "Cotton(lint)", "Coconut"]:
        m = (meta_sample["Crop"] == crop).to_numpy()
        if m.sum() < 20:
            continue
        cm = np.mean(np.abs(shap_arr[m]), axis=0)
        order = np.argsort(cm)[::-1][:8]
        crop_drivers[crop] = [
            {"feature": feature_cols[j], "mean_abs_shap": round(float(cm[j]), 5)} for j in order
        ]

    payload = {
        "sample_size": int(sample_n),
        "top_20_features": imp_df.head(20).to_dict(orient="records"),
        "crop_specific_drivers": crop_drivers,
    }
    (cfg.paths.metrics_dir / "shap_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def generate_diagnostic_figures(
    ablation_df: pd.DataFrame,
    model_comparison_df: pd.DataFrame,
    per_crop_test_df: pd.DataFrame,
    slices: dict[str, pd.DataFrame],
    test_meta: pd.DataFrame,
    test_pred_yield: np.ndarray,
    test_lo90: np.ndarray,
    test_hi90: np.ndarray,
    conformal_audit: dict[str, Any],
    weather_shock: dict[str, Any],
    cfg: ProjectConfig,
) -> None:
    """Create crisp publication-grade diagnostic plots for README and analysis."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig_dir = cfg.paths.figures_dir

    # Fig 5: Model Arena & Feature Ablation comparison (RMSLE on Tonnes, lower is better).
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), dpi=150)

    mc = model_comparison_df.sort_values("cv_rmsle_all", ascending=True)
    bar_colors = [PALETTE["accent"] if "Ensemble" in n else (PALETTE["muted"] if "Baseline" in n else PALETTE["primary"]) for n in mc["model"]]
    axes[0].barh(mc["model"].iloc[::-1], mc["cv_rmsle_all"].iloc[::-1], color=bar_colors[::-1], alpha=0.9)
    axes[0].set_title("5-Fold Expanding Temporal CV RMSLE (All Units)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("RMSLE (lower is better)", fontsize=10)
    _style_axes(axes[0])
    for i, val in enumerate(mc["cv_rmsle_all"].iloc[::-1]):
        axes[0].text(val + 0.002, i, f"{val:.4f}", va="center", fontsize=8)

    ab = ablation_df.copy()
    axes[1].plot(range(len(ab)), ab["cv_rmsle_all"], marker="o", linewidth=2.4, markersize=7, color=PALETTE["info"])
    axes[1].fill_between(range(len(ab)), ab["cv_rmsle_all"], ab["cv_rmsle_all"].max() * 1.02, alpha=0.08, color=PALETTE["info"])
    axes[1].set_xticks(range(len(ab)))
    axes[1].set_xticklabels(ab["step"], rotation=28, ha="right", fontsize=8.5)
    axes[1].set_title("Progressive Feature Ablation (3-Fold Temporal CV, 2016-18)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("CV RMSLE (lower is better)", fontsize=10)
    _style_axes(axes[1])
    for i, val in enumerate(ab["cv_rmsle_all"]):
        axes[1].text(i, val + 0.003, f"{val:.4f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "05_model_comparison_and_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Actual vs Predicted (log-scale calibration, Tonnes + Bales + Nuts) & Conformal Error vs Prediction.
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=150)
    tonnes_m = (test_meta["Production Units"] == "Tonnes").to_numpy()
    yt = np.log1p(test_meta.loc[tonnes_m, "Yield"].to_numpy())
    yp = np.log1p(np.clip(test_pred_yield[tonnes_m], 0.0, None))
    axes[0].hexbin(yt, yp, gridsize=55, cmap="YlGn", mincnt=1, bins="log")
    lim_max = max(float(np.quantile(yt, 0.999)), float(np.quantile(yp, 0.999)))
    axes[0].plot([0, lim_max], [0, lim_max], linestyle="--", color=PALETTE["danger"], linewidth=1.6, label="Perfect Prediction")
    axes[0].set_xlim(0, lim_max)
    axes[0].set_ylim(0, lim_max)
    axes[0].set_xlabel("Actual log1p(Yield, Tonnes/Ha)", fontsize=10)
    axes[0].set_ylabel("Predicted log1p(Yield, Tonnes/Ha)", fontsize=10)
    axes[0].set_title("2019-20 Holdout Calibration (Tonnes/Ha, Hexbin Density)", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=9)
    _style_axes(axes[0])

    # Sorted residual curve with 90% conformal interval check on 250 random Rice/Wheat/Sugarcane samples.
    rng = np.random.default_rng(42)
    sample_idx = np.where((test_meta["Crop"] == "Rice").to_numpy() & (test_meta["Yield"].to_numpy() > 0))[0]
    if len(sample_idx) > 120:
        pick = rng.choice(sample_idx, size=120, replace=False)
    else:
        pick = sample_idx
    order = np.argsort(test_pred_yield[pick])
    pick = pick[order]
    xs = np.arange(len(pick))
    axes[1].fill_between(xs, test_lo90[pick], test_hi90[pick], color=PALETTE["secondary"], alpha=0.28, label="90% Conformal Interval")
    axes[1].plot(xs, test_pred_yield[pick], color=PALETTE["primary"], linewidth=1.6, label="Ensemble Prediction")
    axes[1].scatter(xs, test_meta["Yield"].to_numpy()[pick], color=PALETTE["accent"], s=14, alpha=0.85, zorder=3, label="Actual 2019-20 Yield")
    cov90 = conformal_audit.get("90%", {}).get("overall_empirical_coverage_pct", 0.0)
    axes[1].set_title(f"Rice 2019-20 Predictions + 90% Conformal Bands (All-Test Cov: {cov90:.1f}%)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Districts Sorted by Predicted Yield", fontsize=10)
    axes[1].set_ylabel("Yield (Tonnes / Ha)", fontsize=10)
    axes[1].legend(loc="upper left", fontsize=8.5)
    _style_axes(axes[1])
    fig.tight_layout()
    fig.savefig(fig_dir / "06_test_calibration_and_conformal.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 7: Within-Crop R^2 (Top 16 Crops by Acreage) + Error Slices by Acreage & History Depth.
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), dpi=150)
    top16 = per_crop_test_df.head(16).iloc[::-1]
    colors_c = [PALETTE["primary"] if r > 0.5 else (PALETTE["accent"] if r > 0.2 else PALETTE["danger"]) for r in top16["log_r2"]]
    axes[0].barh(top16["crop"], top16["log_r2"], color=colors_c, alpha=0.9)
    axes[0].axvline(0, color="#0F172A", linewidth=0.9)
    axes[0].set_title("Within-Crop Log-R² (Top 16 Crops, 2019-20)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Within-Crop R² (log1p scale)", fontsize=9.5)
    _style_axes(axes[0])

    abk = slices["by_area_bucket"]
    order_a = ["<10 Ha", "10-100 Ha", "100-1k Ha", "1k-10k Ha", ">10k Ha"]
    abk = abk.set_index("slice").reindex([x for x in order_a if x in abk["slice"].values]).reset_index()
    axes[1].bar(abk["slice"], abk["mdape_pct"], color=PALETTE["secondary"], alpha=0.9)
    axes[1].set_title("Median % Error by Sown Acreage (2019-20)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("MdAPE (%) — lower is better", fontsize=9.5)
    axes[1].tick_params(axis="x", rotation=22, labelsize=8.5)
    _style_axes(axes[1])
    for i, val in enumerate(abk["mdape_pct"]):
        axes[1].text(i, val + 0.4, f"{val:.1f}%", ha="center", fontsize=8)

    hbk = slices["by_history_bucket"]
    order_h = ["0 yrs (Cold-Start)", "1-2 yrs", "3-5 yrs", "6-10 yrs", "11+ yrs"]
    hbk = hbk.set_index("slice").reindex([x for x in order_h if x in hbk["slice"].values]).reset_index()
    axes[2].bar(hbk["slice"], hbk["rmsle"], color=PALETTE["info"], alpha=0.88)
    axes[2].set_title("RMSLE by Historical Depth (2019-20)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("RMSLE — lower is better", fontsize=9.5)
    axes[2].tick_params(axis="x", rotation=22, labelsize=8.2)
    _style_axes(axes[2])
    for i, val in enumerate(hbk["rmsle"]):
        axes[2].text(i, val + 0.005, f"{val:.3f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "07_within_crop_r2_and_slices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 10: Residual correlation / Weather-shock events (top macro surprises in 2019-20 & historical).
    neg = weather_shock.get("largest_negative_shocks", [])
    pos = weather_shock.get("largest_positive_shocks", [])
    if neg and pos:
        ev = pd.DataFrame(neg + pos)
        ev["label"] = ev["State"] + " | " + ev["Crop"] + " (" + ev["Season"] + ", " + ev["year_start"].astype(str) + ")"
        ev = ev.sort_values("mean_log_resid")
        fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=150)
        cols = [PALETTE["danger"] if v < 0 else PALETTE["primary"] for v in ev["mean_log_resid"]]
        ax.barh(ev["label"], ev["mean_log_resid"], color=cols, alpha=0.88)
        ax.axvline(0, color="#0F172A", linewidth=0.9)
        ax.set_xlabel("Mean Log-Yield Surprise Across ≥8 Districts (Unmeasured Weather/Pest Shock Proxy)", fontsize=9.5)
        icc = 100.0 * weather_shock.get("icc_state_crop_season_year", 0.0)
        ax.set_title(
            f"Largest Synchronized State-Crop Shocks ({icc:.1f}% Residual Variance Shared Within State-Crop-Season-Year)",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        _style_axes(ax)
        fig.tight_layout()
        fig.savefig(fig_dir / "10_weather_shock_residual_events.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
