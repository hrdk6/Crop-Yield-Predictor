"""Deep statistical EDA and publication-quality diagnostic plots."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from crop_yield.config import ProjectConfig

# Crisp, modern agritech palette (colorblind-safe).
PALETTE = {
    "primary": "#1B6B4A",
    "secondary": "#2E8B6E",
    "accent": "#D97706",
    "danger": "#DC2626",
    "info": "#2563EB",
    "muted": "#64748B",
    "bg": "#FFFFFF",
}


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def run_eda(df: pd.DataFrame, data_report: dict[str, Any], cfg: ProjectConfig) -> dict[str, Any]:
    """Generate comprehensive EDA summary JSON and high-DPI PNG figures."""
    cfg.paths.ensure_dirs()
    sns.set_theme(style="whitegrid", context="notebook")
    fig_dir = cfg.paths.figures_dir

    # 1. Temporal coverage & unit mix chart.
    yr_df = (
        df.groupby(["year_start", "Year"], as_index=False)
        .agg(
            rows=("Yield", "size"),
            states=("State", "nunique"),
            area_mha=("Area", lambda s: s.sum() / 1e6),
        )
        .sort_values("year_start")
    )
    fig, ax1 = plt.subplots(figsize=(12, 5.2), dpi=150)
    colors = [
        PALETTE["muted"]
        if y == cfg.splits.partial_forward_year
        else (PALETTE["accent"] if y == cfg.splits.test_year else PALETTE["primary"])
        for y in yr_df["year_start"]
    ]
    ax1.bar(yr_df["Year"], yr_df["rows"], color=colors, width=0.72, alpha=0.92)
    ax1.set_title(
        "Dataset Temporal Coverage & Split Strategy (1997-98 to 2020-21)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax1.set_ylabel("Labeled Crop-District Records", fontsize=10, color="#1E293B")
    ax1.tick_params(axis="x", rotation=55, labelsize=8.5)
    _style_axes(ax1)
    # Legend patches for split clarity.
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=PALETTE["primary"], label="Train / Expanding CV (1997-98 to 2018-19)"),
        Patch(facecolor=PALETTE["accent"], label="Held-Out Test (2019-20, 33 reporting states/UTs)"),
        Patch(facecolor=PALETTE["muted"], label="Partial Audit (2020-21, Uttarakhand only)"),
    ]
    ax1.legend(handles=legend_handles, frameon=True, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_temporal_coverage_splits.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Scale heterogeneity across Production Units & Top Crops (why log/residual modeling is vital).
    tonnes_df = df[df["Production Units"] == "Tonnes"]
    top_tonnes_crops = (
        tonnes_df.groupby("Crop")["Area"].sum().sort_values(ascending=False).head(16).index.tolist()
    )
    plot_crops = top_tonnes_crops + ["Cotton(lint)", "Jute", "Mesta", "Coconut"]
    sub = df[df["Crop"].isin(plot_crops) & (df["Yield"] > 0)].copy()
    order = sub.groupby("Crop")["Yield"].median().sort_values(ascending=False).index.tolist()

    fig, ax = plt.subplots(figsize=(12, 7.2), dpi=150)
    unit_map = sub.groupby("Crop")["Production Units"].first().to_dict()
    box_colors = [
        PALETTE["danger"]
        if unit_map[c] == "Nuts"
        else (PALETTE["info"] if unit_map[c] == "Bales" else PALETTE["secondary"])
        for c in order
    ]
    data_lists = [sub.loc[sub["Crop"] == c, "Yield"].to_numpy() for c in order]
    bp = ax.boxplot(data_lists, vert=False, patch_artist=True, showfliers=False, medianprops={"color": "#0F172A", "linewidth": 1.6})
    for patch, col in zip(bp["boxes"], box_colors, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([f"{c} [{unit_map[c]}]" for c in order], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Yield (Unit / Hectare, log scale — outliers hidden for clarity)", fontsize=10)
    ax.set_title(
        "Extreme Multi-Order Scale & Unit Heterogeneity Across Major Crops",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    _style_axes(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    legend_handles = [
        Patch(facecolor=PALETTE["secondary"], alpha=0.75, label="Tonnes / Ha"),
        Patch(facecolor=PALETTE["info"], alpha=0.75, label="Bales / Ha (Cotton, Jute, Mesta)"),
        Patch(facecolor=PALETTE["danger"], alpha=0.75, label="Nuts / Ha (Coconut)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_crop_unit_scale_heterogeneity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Historical national yield trends (Area-weighted = Total Production / Total Area!) for key staples.
    focus_crops = ["Rice", "Wheat", "Maize", "Sugarcane", "Potato", "Soyabean", "Groundnut", "Cotton(lint)"]
    trend = (
        df[df["Crop"].isin(focus_crops) & (df["year_start"] < cfg.splits.partial_forward_year)]
        .groupby(["Crop", "Production Units", "year_start"], as_index=False)
        .agg(total_prod=("Production", "sum"), total_area=("Area", "sum"))
    )
    trend["national_yield"] = trend["total_prod"] / trend["total_area"]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), dpi=150, sharex=True)
    for ax, crop in zip(axes.flat, focus_crops, strict=True):
        c_df = trend[trend["Crop"] == crop].sort_values("year_start")
        unit = c_df["Production Units"].iloc[0]
        ax.plot(c_df["year_start"], c_df["national_yield"], color=PALETTE["primary"], linewidth=2.2, marker="o", markersize=3.5)
        ax.axvline(cfg.splits.test_year, color=PALETTE["accent"], linestyle="--", linewidth=1.2, alpha=0.8)
        ax.set_title(f"{crop} ({unit}/Ha)", fontsize=10.5, fontweight="bold")
        _style_axes(ax)
        ax.tick_params(labelsize=8.5)
    fig.suptitle(
        "India Area-Weighted National Yield Trajectories (1997-98 to 2019-20)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "03_national_yield_trends.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. State x Season record heatmap + Rice yield variability across top states.
    top_states = df["State"].value_counts().head(15).index.tolist()
    rice_st = (
        df[(df["Crop"] == "Rice") & (df["year_start"] < cfg.splits.partial_forward_year) & (df["Yield"] > 0)]
        .groupby("State", as_index=False)
        .agg(median_yield=("Yield", "median"), p25=("Yield", lambda s: np.quantile(s, 0.25)), p75=("Yield", lambda s: np.quantile(s, 0.75)), n=("Yield", "size"))
    )
    rice_st = rice_st[rice_st["n"] >= 100].sort_values("median_yield", ascending=True).tail(18)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=150)
    axes[0].hlines(rice_st["State"], rice_st["p25"], rice_st["p75"], color=PALETTE["secondary"], linewidth=4, alpha=0.65)
    axes[0].scatter(rice_st["median_yield"], rice_st["State"], color=PALETTE["primary"], s=50, zorder=3)
    axes[0].set_title("Rice Yield Spread by State (Median & IQR)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Yield (Tonnes / Hectare)", fontsize=10)
    _style_axes(axes[0])

    piv = pd.crosstab(df.loc[df["State"].isin(top_states), "State"], df.loc[df["State"].isin(top_states), "Season"])
    piv = piv.loc[top_states]
    sns.heatmap(np.log1p(piv), annot=piv, fmt="d", cmap="YlGn", cbar=False, ax=axes[1], linewidths=0.4, annot_kws={"size": 7.5})
    axes[1].set_title("Crop-Season Reporting Matrix (Top 15 States)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Season", fontsize=10)
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=30, labelsize=9)
    axes[1].tick_params(axis="y", labelsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "04_state_season_and_rice_spread.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Compute rich statistical EDA summary (including within-crop variance share!).
    tonnes_pre = df[(df["Production Units"] == "Tonnes") & (df["year_start"] < cfg.splits.test_year)]
    grand_mean_log = float(tonnes_pre["log1p_yield"].mean())
    crop_means_log = tonnes_pre.groupby("Crop")["log1p_yield"].transform("mean")
    ss_total = float(((tonnes_pre["log1p_yield"] - grand_mean_log) ** 2).sum())
    ss_between_crop = float(((crop_means_log - grand_mean_log) ** 2).sum())
    crop_identity_r2 = ss_between_crop / ss_total if ss_total > 0 else 0.0

    # Same for District x Crop x Season.
    dcs_means = tonnes_pre.groupby(["State", "District", "Crop", "Season"])["log1p_yield"].transform("mean")
    ss_between_dcs = float(((dcs_means - grand_mean_log) ** 2).sum())
    dcs_identity_r2 = ss_between_dcs / ss_total if ss_total > 0 else 0.0

    # Raw-scale variance share explained by crop identity alone (exposes naive R^2 illusion!).
    ss_tot_raw = float(((tonnes_pre["Yield"] - tonnes_pre["Yield"].mean()) ** 2).sum())
    crop_means_raw = tonnes_pre.groupby("Crop")["Yield"].transform("mean")
    ss_crop_raw = float(((crop_means_raw - tonnes_pre["Yield"].mean()) ** 2).sum())
    naive_crop_r2_raw_tonnes = ss_crop_raw / ss_tot_raw if ss_tot_raw > 0 else 0.0

    # Mixed-unit naive R^2 (including Coconut Nuts/Ha = 8000!).
    all_pre = df[df["year_start"] < cfg.splits.test_year]
    ss_tot_all = float(((all_pre["Yield"] - all_pre["Yield"].mean()) ** 2).sum())
    crop_means_all = all_pre.groupby("Crop")["Yield"].transform("mean")
    ss_crop_all = float(((crop_means_all - all_pre["Yield"].mean()) ** 2).sum())
    naive_crop_r2_mixed = ss_crop_all / ss_tot_all if ss_tot_all > 0 else 0.0

    eda_summary = {
        "naive_r2_illusion": {
            "crop_mean_only_r2_mixed_units_raw": round(naive_crop_r2_mixed, 4),
            "crop_mean_only_r2_tonnes_raw": round(naive_crop_r2_raw_tonnes, 4),
            "crop_mean_only_r2_tonnes_log1p": round(crop_identity_r2, 4),
            "dcs_in_sample_r2_tonnes_log1p": round(dcs_identity_r2, 4),
            "insight": (
                "Simply predicting each crop's mean yields a deceptively high raw R^2 when units "
                "(Nuts/Ha vs Tonnes/Ha) or extreme crops (Sugarcane vs Sesamum) are pooled. "
                "Therefore we MUST report unit-stratified metrics, skill scores vs causal baselines, "
                "and within-crop R^2."
            ),
        },
        "top_15_crops_by_area_mha": (
            df.groupby(["Crop", "Production Units"])["Area"]
            .sum()
            .sort_values(ascending=False)
            .head(15)
            .div(1e6)
            .round(2)
            .reset_index()
            .rename(columns={"Area": "area_mha"})
            .to_dict(orient="records")
        ),
        "season_distribution": df["Season"].value_counts().to_dict(),
        "data_quality_highlights": {
            "raw_rows": data_report["raw_rows"],
            "cleaned_rows": data_report["cleaned_rows"],
            "dropped_missing_production_rows": data_report["dropped_missing_production_rows"],
            "retained_explicit_zero_yield_rows": data_report["retained_explicit_zero_yield_rows"],
            "flagged_extreme_outliers_total": data_report.get("flagged_extreme_outliers_total", 0),
        },
    }

    (cfg.paths.metrics_dir / "eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2),
        encoding="utf-8",
    )
    return eda_summary
