/* India Crop Yield Intelligence — Interactive Frontend */
"use strict";

const state = {
  catalog: null,
  explorer: null,
  reports: null,
  charts: {},
  lastBatchResults: [],
};

const PRESETS = {
  "punjab-wheat": { state: "Punjab", district: "LUDHIANA", crop: "Wheat", season: "Rabi", area: 250000, year: 2020 },
  "up-cane": { state: "Uttar Pradesh", district: "MEERUT", crop: "Sugarcane", season: "Whole Year", area: 120000, year: 2020 },
  "mh-cotton": { state: "Maharashtra", district: "JALGAON", crop: "Cotton(lint)", season: "Kharif", area: 350000, year: 2020 },
  "kl-coconut": { state: "Kerala", district: "KOZHIKODE", crop: "Coconut", season: "Whole Year", area: 115000, year: 2020 },
  laddakh: { state: "Laddakh", district: "KARGIL", crop: "Other Cereals", season: "Kharif", area: 273, year: 2020 },
};

const fmtNum = (n, d = 2) => {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return Number(n).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
};
const fmtInt = (n) => {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return Math.round(Number(n)).toLocaleString("en-IN");
};
const fmtPct = (n, d = 1) => {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return `${Number(n).toFixed(d)}%`;
};

function destroyChart(key) {
  if (state.charts[key]) {
    state.charts[key].destroy();
    delete state.charts[key];
  }
}

function fillSelect(el, items, selectedVal) {
  el.innerHTML = "";
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    if (item === selectedVal) opt.selected = true;
    el.appendChild(opt);
  }
}

/* -------------------- Initialization -------------------- */
async function init() {
  wireTabs();
  wireForm();
  wireBatch();

  // Load instant CDN JSON bundles in parallel.
  const [catalog, explorer, reports] = await Promise.all([
    fetch("/data/catalog.json").then((r) => r.json()),
    fetch("/data/explorer.json").then((r) => r.json()),
    fetch("/data/reports.json").then((r) => r.json()),
  ]);
  state.catalog = catalog;
  state.explorer = explorer;
  state.reports = reports;

  populateDropdowns();
  populateExplorer();
  renderReports();
  checkHealthAndAutoForecast();
}

function wireTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

function populateDropdowns() {
  const { states, state_districts, crops, seasons, crop_seasons, crop_unit_map } = state.catalog;
  const stEl = document.getElementById("inp-state");
  const diEl = document.getElementById("inp-district");
  const crEl = document.getElementById("inp-crop");
  const seEl = document.getElementById("inp-season");
  const hintEl = document.getElementById("unit-hint");

  fillSelect(stEl, states, states.includes("Punjab") ? "Punjab" : states[0]);
  const syncDistricts = (preferred) => {
    const list = state_districts[stEl.value] || [];
    fillSelect(diEl, list, preferred && list.includes(preferred) ? preferred : list[0]);
  };
  syncDistricts("LUDHIANA");
  stEl.addEventListener("change", () => syncDistricts());

  fillSelect(crEl, crops, crops.includes("Wheat") ? "Wheat" : crops[0]);
  fillSelect(seEl, seasons, seasons.includes("Rabi") ? "Rabi" : seasons[0]);
  const syncCropUnit = () => {
    const unit = crop_unit_map[crEl.value] || "Tonnes";
    hintEl.textContent = `Official reporting unit: ${unit} / Hectare`;
  };
  crEl.addEventListener("change", () => {
    syncCropUnit();
    const typical = crop_seasons[crEl.value] || [];
    if (typical.length && !typical.includes(seEl.value)) seEl.value = typical[0];
  });
  syncCropUnit();
}

function wireForm() {
  document.getElementById("predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await runForecast();
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p || !state.catalog) return;
      document.getElementById("inp-state").value = p.state;
      const distList = state.catalog.state_districts[p.state] || [];
      fillSelect(document.getElementById("inp-district"), distList, p.district);
      document.getElementById("inp-crop").value = p.crop;
      document.getElementById("inp-season").value = p.season;
      document.getElementById("inp-area").value = p.area;
      document.getElementById("inp-year").value = String(p.year);
      const unit = state.catalog.crop_unit_map[p.crop] || "Tonnes";
      document.getElementById("unit-hint").textContent = `Official reporting unit: ${unit} / Hectare`;
      await runForecast();
    });
  });
}

async function checkHealthAndAutoForecast() {
  const pill = document.getElementById("api-status-pill");
  try {
    const r = await fetch("/api/health");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const h = await r.json();
    pill.textContent = `API Live · ${h.n_features} features`;
    pill.className = "pill pill-ok";
    await runForecast();
  } catch (err) {
    pill.textContent = "API Warming / Offline";
    pill.className = "pill pill-warn";
    console.warn("Health check failed:", err);
  }
}

/* -------------------- Live Forecast -------------------- */
async function runForecast() {
  const btn = document.getElementById("predict-btn");
  const sp = document.getElementById("predict-spinner");
  const errBox = document.getElementById("predict-error");
  errBox.classList.add("hidden");
  btn.disabled = true;
  sp.classList.remove("hidden");

  const payload = {
    state: document.getElementById("inp-state").value,
    district: document.getElementById("inp-district").value,
    crop: document.getElementById("inp-crop").value,
    season: document.getElementById("inp-season").value,
    area_ha: Number(document.getElementById("inp-area").value),
    year_start: Number(document.getElementById("inp-year").value),
    include_shap: true,
    include_history: true,
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await res.json();
    if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
    renderForecast(body);
  } catch (err) {
    errBox.textContent = `Prediction error: ${err.message}`;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    sp.classList.add("hidden");
  }
}

function renderForecast(data) {
  const u = data.production_unit;
  document.getElementById("res-title").textContent =
    `${data.input.crop} · ${data.input.district}, ${data.input.state} (${data.input.year_label} · ${data.input.season})`;
  document.getElementById("res-unit-badge").textContent = `${u} / Ha`;
  document.getElementById("res-confidence").textContent =
    `Confidence: ${data.confidence.level} — ${data.confidence.reason}`;

  const warnStack = document.getElementById("res-warnings");
  warnStack.innerHTML = "";
  for (const w of data.warnings || []) {
    const div = document.createElement("div");
    div.className = "warning-item";
    div.textContent = `⚠ ${w}`;
    warnStack.appendChild(div);
  }

  document.getElementById("res-yield").textContent = `${fmtNum(data.predicted_yield, u === "Nuts" ? 0 : 3)}`;
  const sign = data.delta_vs_anchor_pct >= 0 ? "+" : "";
  document.getElementById("res-delta").textContent =
    `Anchor prior ${fmtNum(data.anchor_prior_yield, u === "Nuts" ? 0 : 3)} (${sign}${data.delta_vs_anchor_pct}%)`;

  const dec = u === "Nuts" ? 0 : 2;
  document.getElementById("res-pi90").textContent = `${fmtNum(data.interval_90.low, dec)} – ${fmtNum(data.interval_90.high, dec)}`;
  document.getElementById("res-pi80").textContent = `80% band: ${fmtNum(data.interval_80.low, dec)} – ${fmtNum(data.interval_80.high, dec)} ${u}/Ha`;

  const ep = data.estimated_total_production;
  document.getElementById("res-prod").textContent = `${fmtInt(ep.point)} ${u}`;
  document.getElementById("res-prod-range").textContent = `90%: ${fmtInt(ep.low_90)} – ${fmtInt(ep.high_90)}`;

  // Component table.
  const weights = (state.reports && state.reports.training_summary && state.reports.training_summary.ensemble_weights) || {};
  const tbody = document.querySelector("#tbl-components tbody");
  tbody.innerHTML = "";
  const entries = Object.entries(data.model_components_yield || {}).sort(
    (a, b) => (weights[b[0]] || 0) - (weights[a[0]] || 0)
  );
  for (const [k, v] of entries) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><code>${k}</code></td><td class="num">${fmtPct((weights[k] || 0) * 100, 1)}</td><td class="num">${fmtNum(v, u === "Nuts" ? 0 : 3)}</td>`;
    tbody.appendChild(tr);
  }

  renderTrajectoryChart(data);
  renderLocalShapChart(data.top_shap_drivers || []);
}

function renderTrajectoryChart(data) {
  destroyChart("trajectory");
  const hist = data.history_series || [];
  const fYr = data.input.year_start;
  const yearSet = new Set(hist.map((h) => h.year_start));
  yearSet.add(fYr);
  const years = Array.from(yearSet).sort((a, b) => a - b);
  const labels = years.map((y) => `${y}-${String(y + 1).slice(-2)}`);
  const hMap = new Map(hist.map((h) => [h.year_start, h.Yield]));

  const histPts = years.map((y) => (hMap.has(y) ? hMap.get(y) : null));
  const fPts = years.map((y) => (y === fYr ? data.predicted_yield : null));
  const pi90 = years.map((y) => (y === fYr ? [data.interval_90.low, data.interval_90.high] : null));
  const pi80 = years.map((y) => (y === fYr ? [data.interval_80.low, data.interval_80.high] : null));

  state.charts.trajectory = new Chart(document.getElementById("chart-trajectory"), {
    data: {
      labels,
      datasets: [
        { type: "bar", label: "90% Conformal Band", data: pi90, backgroundColor: "rgba(217, 119, 6, 0.30)", borderRadius: 5, barThickness: 28, order: 4 },
        { type: "bar", label: "80% Conformal Band", data: pi80, backgroundColor: "rgba(15, 118, 110, 0.50)", borderRadius: 5, barThickness: 28, order: 3 },
        { type: "line", label: "Historical Yield", data: histPts, borderColor: "#166534", backgroundColor: "#166534", borderWidth: 2.5, pointRadius: 4, tension: 0.18, spanGaps: true, order: 2 },
        { type: "line", label: "Ensemble Forecast", data: fPts, borderColor: "#dc2626", backgroundColor: "#dc2626", pointRadius: 8, pointStyle: "rectRot", showLine: false, order: 1 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } } },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: `Yield (${data.production_unit} / Ha)` }, grid: { color: "#eef2ef" } },
        x: { grid: { display: false }, ticks: { maxRotation: 45, font: { size: 10.5 } } },
      },
    },
  });
}

function renderLocalShapChart(drivers) {
  destroyChart("localShap");
  const sorted = [...drivers].reverse();
  const labels = sorted.map((d) => d.feature);
  const vals = sorted.map((d) => d.approx_pct_effect);
  const colors = vals.map((v) => (v >= 0 ? "rgba(22, 101, 52, 0.85)" : "rgba(220, 38, 38, 0.82)"));

  state.charts.localShap = new Chart(document.getElementById("chart-local-shap"), {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: "Approx. % Effect vs Prior", data: vals, backgroundColor: colors, borderRadius: 4 }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Approx. % Shift vs Historical Prior" }, grid: { color: "#eef2ef" } },
        y: { grid: { display: false }, ticks: { font: { family: "JetBrains Mono, monospace", size: 10 } } },
      },
    },
  });
}

/* -------------------- Crop Explorer -------------------- */
function populateExplorer() {
  const crops = Object.keys(state.explorer.crops || {}).sort();
  const sel = document.getElementById("exp-crop");
  fillSelect(sel, crops, crops.includes("Rice") ? "Rice" : crops[0]);
  sel.addEventListener("change", () => renderExplorerCrop(sel.value));
  renderExplorerCrop(sel.value);
}

function renderExplorerCrop(crop) {
  const d = state.explorer.crops[crop];
  if (!d) return;
  document.getElementById("exp-unit").textContent = `${d.unit} / Ha`;
  document.getElementById("exp-records").textContent = fmtInt(d.total_records);
  document.getElementById("exp-area").textContent = `${fmtNum(d.total_area_mha, 2)} M Ha`;
  document.getElementById("exp-median").textContent = `${fmtNum(d.median_yield, d.unit === "Nuts" ? 0 : 2)} ${d.unit}/Ha`;
  document.getElementById("exp-trend-title").textContent = `National Area-Weighted Yield: ${crop} (${d.unit}/Ha)`;
  document.getElementById("exp-states-title").textContent = `Top 15 States — ${crop} (${d.unit}/Ha)`;

  destroyChart("expTrend");
  state.charts.expTrend = new Chart(document.getElementById("chart-exp-trend"), {
    type: "line",
    data: {
      labels: d.trend.years.map((y) => `${y}-${String(y + 1).slice(-2)}`),
      datasets: [{
        label: `Yield (${d.unit}/Ha)`,
        data: d.trend.yields,
        borderColor: "#166534",
        backgroundColor: "rgba(22, 101, 52, 0.12)",
        fill: true,
        borderWidth: 2.3,
        pointRadius: 3.5,
        tension: 0.2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, grid: { color: "#eef2ef" } }, x: { grid: { display: false }, ticks: { maxRotation: 45, font: { size: 10 } } } },
    },
  });

  destroyChart("expStates");
  const st = [...d.top_states].reverse();
  state.charts.expStates = new Chart(document.getElementById("chart-exp-states"), {
    type: "bar",
    data: {
      labels: st.map((s) => s.state),
      datasets: [{ label: `Yield (${d.unit}/Ha)`, data: st.map((s) => s.yield), backgroundColor: "rgba(15, 118, 110, 0.82)", borderRadius: 4 }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true, grid: { color: "#eef2ef" } }, y: { grid: { display: false }, ticks: { font: { size: 10.5 } } } },
    },
  });
}

/* -------------------- Reports & Model Arena -------------------- */
function renderReports() {
  const r = state.reports;
  const ts = r.training_summary || {};
  const dq = r.data_quality || {};
  const ton = (ts.test_2019_20_metrics && ts.test_2019_20_metrics.by_unit && ts.test_2019_20_metrics.by_unit.Tonnes) || {};
  const cov90 = (ts.conformal_audit_2019_20 && ts.conformal_audit_2019_20["90%"] && ts.conformal_audit_2019_20["90%"].overall_empirical_coverage_pct) || 0;

  document.getElementById("kpi-log-r2").textContent = ton.log_r2 ? ton.log_r2.toFixed(3) : "—";
  document.getElementById("kpi-raw-r2").textContent = `Raw R²: ${ton.r2 ? ton.r2.toFixed(3) : "—"} · n = ${fmtInt(ton.n)}`;
  document.getElementById("kpi-rmsle").textContent = ton.rmsle ? ton.rmsle.toFixed(4) : "—";
  document.getElementById("kpi-skill").textContent = `Skill vs EB Anchor: +${ton.skill_vs_ref_pct ? ton.skill_vs_ref_pct.toFixed(1) : "—"}%`;
  document.getElementById("kpi-mdape").textContent = fmtPct(ton.mdape_pct, 1);
  document.getElementById("kpi-area-wmape").textContent = `Area-WMAPE: ${fmtPct(ton.area_weighted_wmape_pct, 1)}`;
  document.getElementById("kpi-cov90").textContent = fmtPct(cov90, 1);
  document.getElementById("kpi-rows").textContent = fmtInt(dq.cleaned_rows);
  document.getElementById("kpi-coverage").textContent = `${fmtInt(dq.unique_state_district_pairs)} Districts · ${dq.unique_crops || 56} Crops`;

  // Data quality section.
  const dqBox = document.getElementById("dq-kpis");
  dqBox.innerHTML = [
    ["Raw CSV Rows", fmtInt(dq.raw_rows), "Untouched official dataset"],
    ["Dropped Unlabeled", fmtInt(dq.dropped_rows), `Incl. ${fmtInt(dq.missing_production_with_imputed_zero_yield)} imputed-zero NaN`],
    ["Flagged Outliers", fmtInt(dq.flagged_extreme_outliers_total), "Retained in test for honesty"],
    ["Duplicate Keys", fmtInt(dq.duplicate_composite_keys), "Exact (S, D, Crop, Year, Season)"],
  ].map(([l, v, s]) => `<div class="mini-kpi"><span class="kpi-label">${l}</span><strong>${v}</strong><span class="kpi-sub">${s}</span></div>`).join("");

  const notesEl = document.getElementById("dq-notes");
  notesEl.innerHTML = (dq.data_quality_notes || []).map((n) => `<li>${n}</li>`).join("");

  // Unit-stratified table.
  const utb = document.querySelector("#tbl-unit-metrics tbody");
  utb.innerHTML = "";
  for (const [label, grp] of [
    ["Full Untouched", ts.test_2019_20_metrics?.by_unit || {}],
    ["Clean Sensitivity", ts.test_2019_20_metrics?.by_unit_clean_sensitivity || {}],
  ]) {
    for (const [u, m] of Object.entries(grp)) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${label}</td><td><strong>${u}</strong></td><td class="num">${fmtInt(m.n)}</td><td class="num">${fmtNum(m.rmsle, 4)}</td><td class="num">${fmtNum(m.rmse, u === "Nuts" ? 1 : 4)}</td><td class="num">${fmtNum(m.mae, u === "Nuts" ? 1 : 4)}</td><td class="num">${fmtNum(m.r2, 4)}</td><td class="num">${fmtNum(m.log_r2, 4)}</td><td class="num">${fmtPct(m.wmape_pct, 2)}</td><td class="num">${fmtPct(m.area_weighted_wmape_pct, 2)}</td><td class="num">${fmtPct(m.mdape_pct, 2)}</td><td class="num">+${fmtPct(m.skill_vs_ref_pct, 2)}</td>`;
      utb.appendChild(tr);
    }
  }

  // CV & Test leaderboards.
  const cvtb = document.querySelector("#tbl-cv tbody");
  cvtb.innerHTML = (r.cv_leaderboard || []).map((row) =>
    `<tr class="${String(row.model).includes("Ensemble") ? "row-highlight" : ""}"><td>${row.model}</td><td class="num">${fmtNum(row.cv_rmsle_all, 5)}</td><td class="num">${fmtNum(row.cv_rmsle_tonnes, 5)}</td><td class="num">${fmtNum(row.cv_log_r2_tonnes, 4)}</td><td class="num">${fmtPct(row.cv_mdape_tonnes_pct, 2)}</td><td class="num">${row.cv_skill_vs_anchor_pct >= 0 ? "+" : ""}${fmtPct(row.cv_skill_vs_anchor_pct, 2)}</td></tr>`
  ).join("");

  const tstb = document.querySelector("#tbl-test tbody");
  tstb.innerHTML = (r.test_leaderboard || []).map((row) =>
    `<tr class="${String(row.model).includes("Ensemble") ? "row-highlight" : ""}"><td>${row.model}</td><td class="num">${fmtNum(row.test_rmsle_all, 5)}</td><td class="num">${fmtNum(row.test_rmsle_tonnes, 5)}</td><td class="num">${fmtNum(row.test_r2_tonnes, 4)}</td><td class="num">${fmtPct(row.test_mdape_tonnes_pct, 2)}</td><td class="num">${row.test_skill_vs_anchor_pct >= 0 ? "+" : ""}${fmtPct(row.test_skill_vs_anchor_pct, 2)}</td></tr>`
  ).join("");

  // Ablation chart.
  destroyChart("ablation");
  const ab = r.feature_ablation || [];
  state.charts.ablation = new Chart(document.getElementById("chart-ablation"), {
    type: "line",
    data: {
      labels: ab.map((x) => x.step.replace(/^\d+\.\s*/, "")),
      datasets: [{ label: "CV RMSLE (lower is better)", data: ab.map((x) => x.cv_rmsle_all), borderColor: "#2563eb", backgroundColor: "rgba(37,99,235,0.12)", fill: true, borderWidth: 2.4, pointRadius: 4.5, tension: 0.16 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { grid: { color: "#eef2ef" } }, x: { grid: { display: false }, ticks: { maxRotation: 35, font: { size: 9.5 } } } },
    },
  });

  // Within-crop Log-R2 chart.
  destroyChart("cropR2");
  const pc = [...(r.per_crop_test || []).slice(0, 18)].sort((a, b) => a.log_r2 - b.log_r2);
  state.charts.cropR2 = new Chart(document.getElementById("chart-crop-r2"), {
    type: "bar",
    data: {
      labels: pc.map((c) => c.crop),
      datasets: [{ label: "Within-Crop Log-R²", data: pc.map((c) => c.log_r2), backgroundColor: pc.map((c) => (c.log_r2 > 0.6 ? "#166534" : c.log_r2 > 0.35 ? "#d97706" : "#dc2626")), borderRadius: 4 }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { min: 0, max: 1, grid: { color: "#eef2ef" } }, y: { grid: { display: false }, ticks: { font: { size: 10 } } } },
    },
  });

  // Bottom arena cards.
  const sp = ts.spatial_cold_start_cv_summary || {};
  const ws = ts.weather_shock_summary || {};
  const f20 = ts.forward_audit_2020_21?.metrics?.by_unit?.Tonnes || {};
  document.getElementById("arena-spatial").textContent = sp.rmsle ? sp.rmsle.toFixed(4) : "—";
  document.getElementById("arena-shock").textContent = ws.icc_state_crop_season_year ? fmtPct(ws.icc_state_crop_season_year * 100, 1) : "—";
  document.getElementById("arena-2020").textContent = f20.rmsle ? f20.rmsle.toFixed(4) : "—";

  // Global SHAP chart.
  destroyChart("globalShap");
  const sh = [...((r.shap_summary && r.shap_summary.top_20_features) || []).slice(0, 18)].reverse();
  state.charts.globalShap = new Chart(document.getElementById("chart-global-shap"), {
    type: "bar",
    data: {
      labels: sh.map((x) => x.feature),
      datasets: [{ label: "Mean |SHAP|", data: sh.map((x) => x.mean_abs_shap), backgroundColor: "rgba(22, 101, 52, 0.86)", borderRadius: 4 }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true, grid: { color: "#eef2ef" } }, y: { grid: { display: false }, ticks: { font: { family: "JetBrains Mono, monospace", size: 10 } } } },
    },
  });

  // Worst errors table.
  const wtb = document.querySelector("#tbl-worst tbody");
  wtb.innerHTML = (r.worst_errors || []).slice(0, 25).map((e) =>
    `<tr><td>${e.State}</td><td>${e.District}</td><td>${e.Crop}</td><td>${e.Season}</td><td class="num">${fmtInt(e.Area)}</td><td class="num">${fmtNum(e.Yield, 2)}</td><td class="num">${fmtNum(e.predicted_yield, 2)}</td><td class="num">${fmtNum(e.pi90_low, 2)}–${fmtNum(e.pi90_high, 2)}</td><td class="num"><strong>${fmtNum(e.abs_log_err, 3)}</strong></td></tr>`
  ).join("");
}

/* -------------------- Batch CSV Forecast -------------------- */
function parseCsvLine(line) {
  const out = [];
  let cur = "";
  let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') { inQ = !inQ; continue; }
    if (ch === "," && !inQ) { out.push(cur.trim()); cur = ""; continue; }
    cur += ch;
  }
  out.push(cur.trim());
  return out;
}

function wireBatch() {
  document.getElementById("btn-download-template").addEventListener("click", () => {
    const csv = [
      "state,district,crop,season,area_ha,year_start",
      "Punjab,LUDHIANA,Wheat,Rabi,250000,2020",
      "Uttar Pradesh,MEERUT,Sugarcane,Whole Year,120000,2020",
      "Maharashtra,JALGAON,Cotton(lint),Kharif,350000,2020",
      "Kerala,KOZHIKODE,Coconut,Whole Year,115000,2020",
      "Laddakh,KARGIL,Other Cereals,Kharif,273,2020",
    ].join("\n");
    downloadText(csv, "crop_yield_batch_template.csv", "text/csv");
  });

  document.getElementById("btn-download-results").addEventListener("click", () => {
    if (!state.lastBatchResults.length) return;
    const cols = Object.keys(state.lastBatchResults[0]);
    const lines = [cols.join(","), ...state.lastBatchResults.map((r) => cols.map((c) => JSON.stringify(r[c] ?? "")).join(","))];
    downloadText(lines.join("\n"), "crop_yield_predictions.csv", "text/csv");
  });

  document.getElementById("batch-file").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const errBox = document.getElementById("batch-error");
    const status = document.getElementById("batch-status");
    const tbl = document.getElementById("tbl-batch");
    errBox.classList.add("hidden");
    status.textContent = "Running batch inference…";

    try {
      const text = await file.text();
      const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
      if (lines.length < 2) throw new Error("CSV must contain a header and at least one data row.");
      const headers = parseCsvLine(lines[0]).map((h) => h.toLowerCase());
      const req = ["state", "district", "crop", "season", "area_ha"];
      const missing = req.filter((k) => !headers.includes(k));
      if (missing.length) throw new Error(`Missing required columns: ${missing.join(", ")}`);

      const records = lines.slice(1).map((line) => {
        const vals = parseCsvLine(line);
        const obj = {};
        headers.forEach((h, idx) => { obj[h] = vals[idx]; });
        return {
          state: obj.state,
          district: obj.district,
          crop: obj.crop,
          season: obj.season,
          area_ha: Number(obj.area_ha),
          year_start: obj.year_start ? Number(obj.year_start) : 2020,
        };
      });

      const res = await fetch("/api/predict/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ records }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `Batch request failed (${res.status})`);
      state.lastBatchResults = body.predictions || [];

      const tbody = tbl.querySelector("tbody");
      tbody.innerHTML = state.lastBatchResults.map((p) =>
        `<tr><td>${p.state}</td><td>${p.district}</td><td>${p.crop}</td><td>${p.season}</td><td class="num">${p.year_start}</td><td class="num">${fmtInt(p.area_ha)}</td><td>${p.production_unit}</td><td class="num"><strong>${fmtNum(p.predicted_yield, p.production_unit === "Nuts" ? 0 : 3)}</strong></td><td class="num">${fmtNum(p.pi90_low, p.production_unit === "Nuts" ? 0 : 2)}</td><td class="num">${fmtNum(p.pi90_high, p.production_unit === "Nuts" ? 0 : 2)}</td><td class="num">${fmtInt(p.estimated_production)}</td></tr>`
      ).join("");
      tbl.classList.remove("hidden");
      document.getElementById("btn-download-results").classList.remove("hidden");
      status.textContent = `Forecasted ${body.count} rows successfully.`;
    } catch (err) {
      errBox.textContent = `Batch error: ${err.message}`;
      errBox.classList.remove("hidden");
      status.textContent = "";
    } finally {
      e.target.value = "";
    }
  });
}

function downloadText(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

window.addEventListener("DOMContentLoaded", init);
