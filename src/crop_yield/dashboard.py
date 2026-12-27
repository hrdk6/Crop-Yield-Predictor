"""Interactive Streamlit analytical workbench for the India Crop Yield Predictor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from crop_yield.predict import CropYieldPredictor  # noqa: E402

DATA_DIR = ROOT / "artifacts" / "data"
METRICS_DIR = ROOT / "artifacts" / "metrics"
FIGURES_DIR = ROOT / "artifacts" / "figures"

st.set_page_config(
    page_title="India Crop Yield Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean modern agritech styling.
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(120deg, #14532d 0%, #166534 55%, #0f766e 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(20, 83, 45, 0.16);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        opacity: 0.92;
        font-size: 0.98rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #166534;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 600;
    }
    .kpi-val {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor() -> CropYieldPredictor:
    return CropYieldPredictor()


@st.cache_data
def load_history() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "history_lookup.parquet")


@st.cache_data
def load_json(name: str, folder: Path) -> dict:
    p = folder / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    p = METRICS_DIR / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def kpi_box(label: str, val: str, sub: str = "", border_color: str = "#166534") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{border_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-val">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>India Crop Yield Predictor &amp; Forecasting Workbench</h1>
            <p>Leak-free hierarchical spatiotemporal ensemble (LightGBM · XGBoost · CatBoost · Ridge) · Mondrian Conformal Intervals · Exact TreeSHAP Explainability</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    summary = load_json("training_summary.json", METRICS_DIR)
    data_report = load_json("data_quality_report.json", DATA_DIR)
    catalog = predictor.catalog

    # Top headline KPIs from held-out 2019-20 evaluation.
    ton_m = summary.get("test_2019_20_metrics", {}).get("by_unit", {}).get("Tonnes", {})
    cov90 = summary.get("conformal_audit_2019_20", {}).get("90%", {}).get("overall_empirical_coverage_pct", 0.0)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_box("2019-20 Tonnes Log-R²", f"{ton_m.get('log_r2', 0):.3f}", f"Raw R²: {ton_m.get('r2', 0):.3f} (n={ton_m.get('n', 0):,})")
    with c2:
        kpi_box("Tonnes RMSLE", f"{ton_m.get('rmsle', 0):.4f}", f"Skill vs EB Anchor: {ton_m.get('skill_vs_ref_pct', 0):+.1f}%", "#0f766e")
    with c3:
        kpi_box("Median % Error (MdAPE)", f"{ton_m.get('mdape_pct', 0):.1f}%", f"Area-Weighted WMAPE: {ton_m.get('area_weighted_wmape_pct', 0):.1f}%", "#2563eb")
    with c4:
        kpi_box("90% Conformal Coverage", f"{cov90:.1f}%", "Calibrated strictly on 2014-18 OOF", "#d97706")
    with c5:
        kpi_box("Cleaned Records", f"{data_report.get('cleaned_rows', 0):,}", f"{data_report.get('unique_state_district_pairs', 0)} Districts · {data_report.get('unique_crops', 0)} Crops", "#4f46e5")

    st.write("")
    tabs = st.tabs(
        [
            "🎯 Live Yield & Risk Predictor",
            "📊 India Crop Explorer",
            "🏆 Model Arena & Validation",
            "🔍 Explainability & Error Audit",
            "📦 Batch CSV Forecast",
        ]
    )

    # ------------------------------------------------------------------ TAB 1: PREDICTOR
    with tabs[0]:
        left, right = st.columns([1.05, 1.95], gap="large")
        with left:
            st.subheader("Forecast Inputs")
            states = catalog["states"]
            default_state_idx = states.index("Punjab") if "Punjab" in states else 0
            state = st.selectbox("State / UT", states, index=default_state_idx)
            districts = catalog["state_districts"].get(state, [])
            default_dist_idx = districts.index("LUDHIANA") if "LUDHIANA" in districts else 0
            district = st.selectbox("District", districts, index=default_dist_idx)
            crops = catalog["crops"]
            default_crop_idx = crops.index("Wheat") if "Wheat" in crops else 0
            crop = st.selectbox("Crop", crops, index=default_crop_idx)
            typical_seasons = catalog["crop_seasons"].get(crop, catalog["seasons"])
            all_seasons = catalog["seasons"]
            season_default = typical_seasons[0] if typical_seasons else all_seasons[0]
            if crop == "Wheat" and "Rabi" in all_seasons:
                season_default = "Rabi"
            season = st.selectbox("Season", all_seasons, index=all_seasons.index(season_default))
            unit = predictor.resolve_unit(crop)
            st.caption(f"Official reporting unit for **{crop}**: `{unit} / Hectare`")
            hist_series = predictor.get_history_series(state, district, crop, season)
            default_area = float(hist_series[-1]["Area"]) if hist_series else 5000.0
            area_ha = st.number_input("Sown Area (Hectares)", min_value=0.1, value=max(default_area, 1.0), step=100.0)
            year_start = st.selectbox(
                "Forecast Crop-Year",
                options=[2020, 2021, 2022, 2019],
                format_func=lambda y: f"{y}-{str(y + 1)[-2:]}" + (" (latest unseen)" if y == 2020 else (" (test year audit)" if y == 2019 else "")),
                index=0,
            )
            st.info(
                "Note: For `2019-20` in this live tab, the production bundle has history through `2019-20`, "
                "so `2020-21`+ is a genuine out-of-sample future forecast. Strictly held-out `2019-20` benchmarks "
                "are shown in the **Model Arena** tab (evaluated from a `<=2018-19` model)."
            )

        with right:
            res = predictor.predict_one(state, district, crop, season, area_ha, year_start=year_start, include_shap=True)
            st.subheader(f"Forecast: {crop} in {district}, {state} ({res['input']['year_label']} · {season})")

            r1, r2, r3 = st.columns(3)
            with r1:
                kpi_box(
                    f"Predicted Yield ({unit}/Ha)",
                    f"{res['predicted_yield']:,.3f}",
                    f"vs Anchor Prior {res['anchor_prior_yield']:,.3f} ({res['delta_vs_anchor_pct']:+.1f}%)",
                )
            with r2:
                kpi_box(
                    "90% Conformal Interval",
                    f"{res['interval_90']['low']:,.2f} – {res['interval_90']['high']:,.2f}",
                    f"80% Band: {res['interval_80']['low']:,.2f} – {res['interval_80']['high']:,.2f} {unit}/Ha",
                    "#d97706",
                )
            with r3:
                est_p = res["estimated_total_production"]
                kpi_box(
                    f"Est. Total Production ({unit})",
                    f"{est_p['point']:,.0f}",
                    f"90% range: {est_p['low_90']:,.0f} – {est_p['high_90']:,.0f}",
                    "#0f766e",
                )

            conf = res["confidence"]
            st.markdown(f"**Confidence Tier:** `{conf['level']}` — {conf['reason']}")
            for w in res["warnings"]:
                st.warning(w)

            # Historical trajectory + forecast fan chart.
            fig = go.Figure()
            if hist_series:
                hdf = pd.DataFrame(hist_series)
                fig.add_trace(
                    go.Scatter(
                        x=hdf["year_start"],
                        y=hdf["Yield"],
                        mode="lines+markers",
                        name="Historical Yield",
                        line={"color": "#166534", "width": 2.5},
                        marker={"size": 6},
                    )
                )
            fx = res["input"]["year_start"]
            fig.add_trace(
                go.Scatter(
                    x=[fx, fx],
                    y=[res["interval_90"]["low"], res["interval_90"]["high"]],
                    mode="lines",
                    name="90% Conformal PI",
                    line={"color": "rgba(217,119,6,0.45)", "width": 14},
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[fx, fx],
                    y=[res["interval_80"]["low"], res["interval_80"]["high"]],
                    mode="lines",
                    name="80% Conformal PI",
                    line={"color": "rgba(15,118,110,0.65)", "width": 14},
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[fx],
                    y=[res["predicted_yield"]],
                    mode="markers",
                    name="Ensemble Forecast",
                    marker={"color": "#dc2626", "size": 12, "symbol": "diamond"},
                )
            )
            fig.update_layout(
                title=f"Historical Trajectory & Conformal Forecast ({unit} / Hectare)",
                xaxis_title="Crop Year (Start Year)",
                yaxis_title=f"Yield ({unit} / Ha)",
                height=340,
                template="plotly_white",
                legend={"orientation": "h", "y": -0.22},
            )
            st.plotly_chart(fig, width="stretch")

            c_left, c_right = st.columns([1.3, 1.0])
            with c_left:
                st.markdown("**Local SHAP Explanation (Top Drivers Shifting Yield vs Prior)**")
                sh_df = pd.DataFrame(res["top_shap_drivers"]).iloc[::-1]
                sh_colors = ["#166534" if v >= 0 else "#dc2626" for v in sh_df["approx_pct_effect"]]
                sfig = go.Figure(
                    go.Bar(
                        x=sh_df["approx_pct_effect"],
                        y=sh_df["feature"],
                        orientation="h",
                        marker_color=sh_colors,
                        text=[f"{v:+.1f}%" for v in sh_df["approx_pct_effect"]],
                        textposition="outside",
                    )
                )
                sfig.update_layout(
                    xaxis_title="Approx. % Effect vs Historical Prior",
                    height=310,
                    template="plotly_white",
                    margin={"l": 10, "r": 35, "t": 15, "b": 35},
                )
                st.plotly_chart(sfig, width="stretch")
            with c_right:
                st.markdown("**Ensemble Model Breakdown**")
                comp_df = pd.DataFrame(
                    [
                        {
                            "Model": k,
                            "Weight": predictor.weights.get(k, 0.0),
                            f"Pred ({unit}/Ha)": v,
                        }
                        for k, v in res["model_components_yield"].items()
                    ]
                ).sort_values("Weight", ascending=False)
                st.dataframe(comp_df, hide_index=True, width="stretch")

    # ------------------------------------------------------------------ TAB 2: EXPLORER
    with tabs[1]:
        hist_df = load_history()
        st.subheader("India Agriculture Dataset Explorer (1997-98 to 2020-21)")
        e1, e2 = st.columns([1, 1])
        with e1:
            sel_crop = st.selectbox("Explore Crop", sorted(hist_df["Crop"].unique().tolist()), index=sorted(hist_df["Crop"].unique().tolist()).index("Rice"))
        with e2:
            sel_unit = hist_df.loc[hist_df["Crop"] == sel_crop, "Production Units"].iloc[0]
            st.metric("Official Unit", f"{sel_unit} / Hectare")

        sub = hist_df[(hist_df["Crop"] == sel_crop) & (hist_df["year_start"] < 2020)].copy()
        nat = sub.groupby("year_start", as_index=False).agg(prod=("Production", "sum"), area=("Area", "sum"))
        nat["national_yield"] = nat["prod"] / nat["area"]

        g1, g2 = st.columns(2)
        with g1:
            f_tr = px.line(
                nat, x="year_start", y="national_yield", markers=True,
                title=f"National Area-Weighted Yield: {sel_crop} ({sel_unit}/Ha)",
                labels={"year_start": "Year", "national_yield": f"Yield ({sel_unit}/Ha)"},
                color_discrete_sequence=["#166534"],
            )
            f_tr.update_layout(template="plotly_white", height=360)
            st.plotly_chart(f_tr, width="stretch")
        with g2:
            st_agg = (
                sub.groupby("State", as_index=False)
                .agg(prod=("Production", "sum"), area=("Area", "sum"), records=("Yield", "size"))
            )
            st_agg["yield_avg"] = st_agg["prod"] / st_agg["area"]
            st_agg = st_agg[st_agg["records"] >= 15].sort_values("yield_avg", ascending=True).tail(15)
            f_st = px.bar(
                st_agg, x="yield_avg", y="State", orientation="h",
                title=f"Top 15 States by Area-Weighted {sel_crop} Yield",
                labels={"yield_avg": f"Yield ({sel_unit}/Ha)", "State": ""},
                color="yield_avg", color_continuous_scale="YlGn",
            )
            f_st.update_layout(template="plotly_white", height=360, coloraxis_showscale=False)
            st.plotly_chart(f_st, width="stretch")

        st.markdown("**Data Quality & Unit Hygiene Audit Summary**")
        dq_cols = st.columns(4)
        dq_cols[0].metric("Raw CSV Rows", f"{data_report.get('raw_rows', 0):,}")
        dq_cols[1].metric("Dropped Unlabeled Rows", f"{data_report.get('dropped_rows', 0):,}", "Incl. 4,960 missing Production")
        dq_cols[2].metric("Flagged Extreme Outliers", f"{data_report.get('flagged_extreme_outliers_total', 0):,}", "Retained in test for honesty")
        dq_cols[3].metric("Exact Duplicate Keys", f"{data_report.get('duplicate_composite_keys', 0)}")
        for note in data_report.get("data_quality_notes", []):
            st.caption(f"• {note}")

    # ------------------------------------------------------------------ TAB 3: MODEL ARENA
    with tabs[2]:
        st.subheader("Strict Temporal Validation & 2019-20 Holdout Benchmarks")
        cv_df = load_csv("cv_model_comparison.csv")
        test_df = load_csv("test_2019_20_leaderboard.csv")
        ab_df = load_csv("feature_ablation.csv")
        pc_df = load_csv("test_2019_20_per_crop.csv")

        m1, m2 = st.columns(2)
        with m1:
            st.markdown("**5-Fold Expanding Temporal CV (2014-15 to 2018-19)**")
            st.dataframe(cv_df, hide_index=True, width="stretch")
        with m2:
            st.markdown("**Held-Out National Test Set (2019-20, 33 reporting states/UTs)**")
            st.dataframe(test_df, hide_index=True, width="stretch")

        st.markdown("**Unit-Stratified 2019-20 Metrics (Full Untouched Test vs Clean-Subset Sensitivity)**")
        unit_rows = []
        for grp_name, grp_dict in (
            ("Full Untouched", summary.get("test_2019_20_metrics", {}).get("by_unit", {})),
            ("Clean Sensitivity", summary.get("test_2019_20_metrics", {}).get("by_unit_clean_sensitivity", {})),
        ):
            for u, d in grp_dict.items():
                unit_rows.append(
                    {
                        "Eval Set": grp_name,
                        "Unit": u,
                        "n": d["n"],
                        "RMSLE": round(d["rmsle"], 4),
                        "RMSE": round(d["rmse"], 4),
                        "MAE": round(d["mae"], 4),
                        "Raw R²": round(d["r2"], 4),
                        "Log-R²": round(d["log_r2"], 4),
                        "WMAPE %": round(d["wmape_pct"], 2),
                        "Area-WMAPE %": round(d.get("area_weighted_wmape_pct", np.nan), 2),
                        "MdAPE %": round(d["mdape_pct"], 2),
                        "Skill vs Anchor %": round(d.get("skill_vs_ref_pct", np.nan), 2),
                    }
                )
        st.dataframe(pd.DataFrame(unit_rows), hide_index=True, width="stretch")

        a1, a2 = st.columns(2)
        with a1:
            if not ab_df.empty:
                fig_ab = px.line(
                    ab_df, x="step", y="cv_rmsle_all", markers=True,
                    title="Progressive Feature Engineering Ablation (CV RMSLE)",
                    labels={"step": "Experiment Step", "cv_rmsle_all": "CV RMSLE"},
                    color_discrete_sequence=["#2563eb"],
                )
                fig_ab.update_layout(template="plotly_white", xaxis_tickangle=-28, height=370)
                st.plotly_chart(fig_ab, width="stretch")
        with a2:
            if not pc_df.empty:
                top_pc = pc_df.head(18).sort_values("log_r2", ascending=True)
                fig_pc = px.bar(
                    top_pc, x="log_r2", y="crop", orientation="h", color="log_r2",
                    color_continuous_scale="RdYlGn", range_color=[0, 1],
                    title="Within-Crop Log-R² (Top 18 Crops by Acreage, 2019-20)",
                    labels={"log_r2": "Within-Crop Log-R²", "crop": ""},
                )
                fig_pc.update_layout(template="plotly_white", height=370, coloraxis_showscale=False)
                st.plotly_chart(fig_pc, width="stretch")

        sp = summary.get("spatial_cold_start_cv_summary", {})
        ws = summary.get("weather_shock_summary", {})
        f20 = summary.get("forward_audit_2020_21", {}).get("metrics", {}).get("by_unit", {}).get("Tonnes", {})
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            kpi_box("Unseen-District Spatial CV", f"{sp.get('rmsle', 0):.4f}", f"Tonnes Log-R²: {sp.get('log_r2', 0):.3f} (no lag features)", "#6366f1")
        with sc2:
            kpi_box("Shared State-Year Shock Var.", f"{100 * ws.get('icc_state_crop_season_year', 0):.1f}%", "Residual variance tied to unmeasured weather shocks", "#dc2626")
        with sc3:
            kpi_box("2020-21 Uttarakhand Audit", f"{f20.get('rmsle', 0):.4f}", f"n={f20.get('n', 0)} · MdAPE {f20.get('mdape_pct', 0):.1f}%", "#0f766e")

    # ------------------------------------------------------------------ TAB 4: EXPLAINABILITY
    with tabs[3]:
        st.subheader("SHAP Explainability, Subgroup Slices & Error Audit")
        p1 = FIGURES_DIR / "08_shap_global_importance.png"
        p2 = FIGURES_DIR / "09_shap_beeswarm.png"
        p3 = FIGURES_DIR / "07_within_crop_r2_and_slices.png"
        p4 = FIGURES_DIR / "10_weather_shock_residual_events.png"
        c_sh1, c_sh2 = st.columns(2)
        with c_sh1:
            if p1.exists():
                st.image(str(p1), caption="Global TreeSHAP Feature Importance (2019-20 Holdout)")
        with c_sh2:
            if p2.exists():
                st.image(str(p2), caption="SHAP Beeswarm — Direction & Magnitude of Effects")
        if p3.exists():
            st.image(str(p3), caption="Within-Crop R² and Error Slices by Acreage & Historical Depth")
        if p4.exists():
            st.image(str(p4), caption="Largest Synchronized State-Crop Surprises (Weather/Monsoon Shock Proxy)")

        worst = load_csv("test_2019_20_worst_errors.csv")
        if not worst.empty:
            st.markdown("**Top 20 Largest Log-Errors on 2019-20 Holdout (Transparent Failure Analysis)**")
            st.dataframe(worst.head(20), hide_index=True, width="stretch")

    # ------------------------------------------------------------------ TAB 5: BATCH CSV
    with tabs[4]:
        st.subheader("Batch Forecast from CSV Upload")
        st.caption("Required columns: `state`, `district`, `crop`, `season`, `area_ha` (optional: `year_start`).")
        sample = pd.DataFrame(
            [
                {"state": "Punjab", "district": "LUDHIANA", "crop": "Wheat", "season": "Rabi", "area_ha": 250000, "year_start": 2020},
                {"state": "Uttar Pradesh", "district": "MEERUT", "crop": "Sugarcane", "season": "Whole Year", "area_ha": 120000, "year_start": 2020},
                {"state": "Maharashtra", "district": "JALGAON", "crop": "Cotton(lint)", "season": "Kharif", "area_ha": 350000, "year_start": 2020},
                {"state": "Kerala", "district": "KOZHIKODE", "crop": "Coconut", "season": "Whole Year", "area_ha": 115000, "year_start": 2020},
            ]
        )
        st.download_button(
            "Download Sample Template CSV",
            sample.to_csv(index=False).encode("utf-8"),
            file_name="crop_yield_batch_template.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            in_df = pd.read_csv(uploaded)
            req = {"state", "district", "crop", "season", "area_ha"}
            if not req.issubset(set(in_df.columns)):
                st.error(f"CSV missing required columns: {sorted(req - set(in_df.columns))}")
            else:
                preds = predictor.predict_batch(in_df.to_dict(orient="records"))
                out_df = pd.DataFrame(preds)
                st.dataframe(out_df, hide_index=True, width="stretch")
                st.download_button(
                    "Download Predictions CSV",
                    out_df.to_csv(index=False).encode("utf-8"),
                    file_name="crop_yield_predictions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
