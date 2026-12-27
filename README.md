# India District-Level Crop Yield Predictor

A leak-free, unit-aware, hierarchical spatiotemporal ML system for district-level crop yield forecasting across India (`1997-98` to `2020-21`), featuring **Mondrian split conformal prediction intervals**, **exact TreeSHAP explainability**, a **FastAPI REST service**, and an **interactive Streamlit analytical workbench**.

---

## Executive Summary — Verified Held-Out `2019-20` Benchmarks

Every headline number below comes from a **single-shot evaluation on untouched `2019-20` data** (`19,000` labeled rows, `33` reporting states/UTs — *Dadra & Nagar Haveli, Daman & Diu, and Manipur contain only blank NaN rows in `2019-20`*). Models were trained strictly on `1998-99`–`2018-19` with CV-derived iteration counts (`median × 1.12`) — **zero test-set peeking**.

| Unit | `n` | RMSLE | RMSE | MAE | Raw R² | Log-R² | WMAPE | Area-WMAPE | MdAPE | Skill vs EB Anchor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tonnes / Ha** *(52 crops)* | 18,257 | **0.2073** | 3.4206 | 0.9067 | **0.9298** | **0.9508** | 17.24% | **13.31%** | **13.54%** | **+31.83%** |
| **Bales / Ha** *(Cotton, Jute, Mesta)* | 587 | 0.3350 | 2.1097 | 0.9880 | 0.7746 | 0.7666 | 24.22% | 28.36% | 19.64% | +9.59% |
| **Nuts / Ha** *(Coconut)* | 156 | 0.3816 | 3,260.57 | 2,183.87 | 0.5183 | 0.4740 | 23.64% | 22.62% | 17.70% | +13.52% |

*Clean-subset sensitivity (excluding only 3 extreme `>p99` reporting typos flagged from pre-2019 bounds):* `Tonnes` Log-R² rises to `0.9514` (`RMSLE 0.2062`); `Bales` Raw R² jumps from **`0.7746 → 0.8507`** (`RMSE 2.11 → 1.65`, driven by a single Pune Cotton `34.14 Bales/Ha` entry).

**Major Staple Crops (`2019-20` Holdout, Untouched):**
- **Wheat** (`n=519`, 35.8M Ha): `MdAPE 8.61%` · `Area-WMAPE 9.64%` · `Within ±20%: 76.1%` · `Within-Crop R² = 0.8803` · `Skill +46.8%`
- **Rice** (`n=1,144`, 47.4M Ha): `MdAPE 9.08%` · `Area-WMAPE 11.81%` · `Within ±20%: 77.9%` · `Within-Crop R² = 0.7589` · `Skill +35.5%`
- **Potato** (`n=599`): `MdAPE 8.90%` · `Area-WMAPE 13.44%` · `Within-Crop R² = 0.8204`
- **Maize** (`n=1,140`): `Within-Crop R² = 0.7607` · `Skill +38.4%`
- **Bajra** (`n=463`): `Within-Crop R² = 0.7626` · `Area-WMAPE 16.38%`
- **Guar seed** (`n=126`): `MdAPE 4.83%` · `Within ±20%: 81.7%`

**Calibrated Uncertainty (Mondrian Asymmetric Split Conformal, calibrated strictly on `2014–2018` OOF residuals):**
- **80% nominal** → **`84.26%`** empirical coverage on `2019-20`
- **90% nominal** → **`92.81%`** empirical coverage on `2019-20`

**Separate Partial-Year Forward Audit (`2020-21`, Uttarakhand only, `n = 319`, production refit through `2019-20`):**
- `Raw R² = 0.9688` · `Log-R² = 0.9716` · `RMSLE = 0.1358` · `MdAPE = 12.55%` · `Skill vs Anchor = +41.73%` · `90% PI Coverage = 95.9%`

---

## Why Typical Crop-Yield ML Projects Fail (And What We Fixed)

1. **Eliminated Target Leakage (`Production`):** In the raw CSV, `Yield == Production / Area` identically (0 mismatches > `1e-3`). `Production` is strictly banned from all features and enforced by runtime assertions + unit tests.
2. **Eliminated the Naive `R²` Illusion & Unit Mixing:** `Coconut` is reported in **`Nuts/Ha`** (~8,000), `Cotton(lint)/Jute/Mesta` in **`Bales/Ha`**, and 52 crops in **`Tonnes/Ha`**. Simply predicting each crop's mean gets a deceptive **`R² = 0.7893`** on pooled raw units (`0.1882` on Tonnes alone). We train in `log1p`/residual space and evaluate **strictly by unit**, **within-crop R²**, and **skill score vs causal baselines**.
3. **Eliminated Temporal Leakage:** Random 80/20 splits leak same-year macro weather shocks across districts. We use **5-fold expanding-window temporal CV (`2014-15`–`2018-19`)** plus a single-shot **`2019-20`** holdout and **strict adversarial poisoning tests** proving future yield mutations produce bit-identical past/current features.
4. **Fixed Upstream Imputed-Zero Labels:** `4,960` rows have missing `Production` (`NaN`) where the upstream CSV filled `Yield = 0.0` (e.g., 458,000 Ha Odisha Summer Rice in `2012-13`, Rajasthan Guar seed in `2003-04`). These unlabeled rows are dropped and audited (`345,407 → 340,414` cleaned rows), while `1,024` explicit `Production == 0.0` rows are retained for honest evaluation.
5. **Discovered Upstream Reporting-Unit Flips (Error Forensics):** 11 of the top 15 largest errors in `2019-20` occur in **Chhattisgarh Sugarcane (`Whole Year`)**, whose state median jumped **`10.3×`** from `1.75 t/ha` (`2018-19`, gur/jaggery-equivalent) to `18.05 t/ha` (`2019-20`, fresh cane weight). Similarly, **Madhya Pradesh Sugarcane** flipped `29.3 → 4.8 → 3.3 → 34.6 t/ha` across `2016–2019`.
6. **Handled Real Cold-Start States/Districts:** Empirical Bayes hierarchical shrinkage (`Unit → Crop → Crop×Season → State×Crop×Season → District×Crop×Season`) gracefully handles brand-new territories like **Laddakh (`KARGIL`, `2019-20`)** and newly split Telangana districts.

---

## Validation Leaderboard & Feature Ablation

### 5-Fold Expanding Temporal CV (`2014-15` to `2018-19`, All Units + Tonnes)

| Model | CV RMSLE (All) | CV RMSLE (Tonnes) | CV Log-R² (Tonnes) | CV MdAPE | CV Skill vs Anchor | Ensemble Weight |
|---|---:|---:|---:|---:|---:|---:|
| **Ensemble (Weighted Blend)** | **0.24131** | **0.23596** | **0.9357** | 15.19% | **+29.66%** | — |
| LightGBM (Residual Huber) | 0.24241 | 0.23715 | 0.9350 | 15.18% | +28.96% | 23.1% |
| LightGBM (Residual L2, Tuned) | 0.24258 | 0.23730 | 0.9350 | 15.37% | +28.86% | 25.1% |
| LightGBM (Direct `log1p`) | 0.24262 | 0.23704 | 0.9351 | 15.46% | +29.02% | **38.8%** |
| XGBoost (Residual, Tuned) | 0.24475 | 0.23926 | 0.9339 | **15.12%** | +27.68% | 5.6% |
| CatBoost (Residual, Tuned) | 0.24498 | 0.23978 | 0.9336 | 15.35% | +27.37% | 6.7% |
| Ridge (Residual) | 0.24859 | 0.24332 | 0.9316 | 16.14% | +25.21% | 0.6% |
| Baseline: 3-Yr Rolling Mean | 0.27025 | 0.26641 | 0.9180 | 17.90% | +10.34% | — |
| Baseline: Lag-1 Persistence | 0.27523 | 0.26922 | 0.9163 | 14.62% | +8.44% | — |
| Baseline: EB Hierarchical Anchor | 0.28483 | 0.28135 | 0.9086 | 19.06% | 0.00% | — |
| Baseline: Crop Mean | 0.45386 | 0.44804 | 0.7681 | 38.70% | -153.59% | — |

On held-out `2019-20`, `Ensemble` achieved `0.21442` RMSLE (all units) / `0.20735` (Tonnes), outperforming XGBoost, LightGBM Direct, Ridge, CatBoost, and all 6 baselines (within `0.0010` Tonnes RMSLE of standalone `LightGBM Residual Huber` at `0.20632`). `Lag-1 Persistence` collapsed to raw `R² = -1.6479` (`RMSE 21.01 t/ha`) because single-year reporting outliers propagate directly into next year's prediction.

### Unseen-District Spatial Cold-Start CV (`GroupKFold` by District, `2014–2018`, Zero Lag Features)
- `Tonnes RMSLE = 0.2627` · `MdAPE = 21.18%` · `Log-R² = 0.9203` (vs temporal forecast `MdAPE ~15.2%` with district history).

### Quantifying Unmeasured Weather Shocks
Residual variance decomposition across `100,636` observations (`2014–2019`) shows **`49.2%`** of remaining log-error variance is shared simultaneously across districts within the same **`(State, Crop, Season, Year)`** (and **`16.6%`** across all crops within `(State, Season, Year)`). Integrating IMD rainfall/temperature, soil, and satellite NDVI time series is the highest-ROI next step.

---

## Key Visual Diagnostics

![Model Comparison & Feature Ablation](artifacts/figures/05_model_comparison_and_ablation.png)
![2019-20 Holdout Calibration & Conformal Intervals](artifacts/figures/06_test_calibration_and_conformal.png)
![Within-Crop R² and Subgroup Slices](artifacts/figures/07_within_crop_r2_and_slices.png)
![SHAP Beeswarm Summary](artifacts/figures/09_shap_beeswarm.png)
![Synchronized State-Crop Shocks](artifacts/figures/10_weather_shock_residual_events.png)

---

## Project Architecture

```text
CropYeildPredictor/
├── India Agriculture Crop Production.csv   # Untouched raw source dataset
├── configs/config.yaml                     # Single source of truth for splits, features, tuning
├── pyproject.toml                          # Packaging, pytest, and ruff configuration
├── run_pipeline.py                         # One-command reproducible end-to-end orchestrator
├── src/crop_yield/
│   ├── config.py                           # Typed immutable YAML config dataclasses
│   ├── data.py                             # Schema checks, hygiene, unit separation, audit JSON
│   ├── eda.py                              # Statistical EDA, naive-R² check, figures 01–04
│   ├── features.py                         # Strictly causal CausalFeatureEngine (training == serving)
│   ├── models.py                           # Baselines, Ridge, LGBM/XGB/CatBoost, SLSQP, Mondrian conformal
│   ├── evaluate.py                         # Unit-stratified, within-crop R², slices, weather-shock ICC
│   ├── explain.py                          # Exact TreeSHAP + diagnostic figures 05–10
│   ├── train.py                            # Ablations, spatial CV, Optuna, 5-fold CV, test & refit
│   ├── predict.py                          # Production CropYieldPredictor (PI + local SHAP + warnings)
│   ├── api.py                              # FastAPI REST service (/health, /metadata, /predict, /batch)
│   └── dashboard.py                        # 5-tab interactive Streamlit workbench
├── tests/                                  # 19 automated tests (data, causality, pickle, leakage, API)
└── artifacts/                              # Cleaned parquet, 13.9 MB bundle, JSON/CSV metrics, PNG figs
```

---

## Quickstart

### 1. Environment Setup
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. Run Full Reproducible Pipeline
```bash
.venv/bin/python -u run_pipeline.py
```

### 3. Run Verification Suite (Tests & Linting)
```bash
.venv/bin/ruff check src tests run_pipeline.py
.venv/bin/pytest -v
```

### 4. Launch Interactive Streamlit Workbench
```bash
.venv/bin/streamlit run src/crop_yield/dashboard.py
```

### 5. Launch Production FastAPI Service
```bash
.venv/bin/uvicorn crop_yield.api:app --host 0.0.0.0 --port 8000
# Interactive OpenAPI docs: http://localhost:8000/docs
```

### Example API Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"state":"Punjab","district":"LUDHIANA","crop":"Wheat","season":"Rabi","area_ha":250000,"year_start":2020}'
```

---

## Limitations & Next Frontier
- **No external weather/soil/satellite features yet:** Only the attached official production dataset was used for strict offline reproducibility.
- **Sugarcane reporting inconsistency:** Several states intermittently toggle between gur/jaggery-equivalent (~10%) and fresh cane weight; standardizing state-level reporting regimes upstream would further cut `Whole Year` errors.
- **Multi-step horizon:** Uncertainty intervals are calibrated for 1-step-ahead (`t`) forecasts from `<= t-1` history; `2+` years ahead carries unmodeled macro drift (flagged transparently in API/UI warnings).
