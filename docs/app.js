const FALLBACK_DATA = [{"id": "tabpfn3_local", "label": "TabPFN-v3", "group": "Foundation Models", "desc": "In-context Tabular FM", "ics": 94.5, "ics_sd": 0.3, "ics_ci_lo": 94.3, "ics_ci_hi": 95.2, "r2": 0.513, "r2_sd": 0.022, "s_t1": 0.992, "s_t2": 0.947, "s_t3": 0.897, "fid3": 0.971, "sign": 0.99, "smooth": 0.91, "mv": 0.262, "exc": 0.055, "sel": 0.943, "t1_rmse": 0.029, "t4a_sign": 0.919, "t4a_smooth": 0.398, "t4_sign": 0.126}, {"id": "ccpfn", "label": "CCPFN", "group": "Foundation Models", "desc": "Continuous-treatment Causal PFN", "ics": 93.8, "ics_sd": 0.9, "ics_ci_lo": 94.4, "ics_ci_hi": 95.2, "r2": 0.538, "r2_sd": 0.007, "s_t1": 0.982, "s_t2": 0.959, "s_t3": 0.873, "fid3": 0.936, "sign": 0.974, "smooth": 0.96, "mv": 0.073, "exc": 0.011, "sel": 0.895, "t1_rmse": 0.064, "t4a_sign": 0.921, "t4a_smooth": 0.916, "t4_sign": 0.124}, {"id": "catboost_tuned", "label": "CatBoost (Tuned)", "group": "Tuned GBDTs", "desc": "GBDT (50-trial 3-fold CV + 5-fold bagging)", "ics": 93.7, "ics_sd": 0.4, "ics_ci_lo": 93.3, "ics_ci_hi": 94.6, "r2": 0.547, "r2_sd": 0.009, "s_t1": 0.963, "s_t2": 0.958, "s_t3": 0.891, "fid3": 0.856, "sign": 0.994, "smooth": 0.932, "mv": 0.185, "exc": 0.024, "sel": 0.92, "t1_rmse": 0.144, "t4a_sign": 0.931, "t4a_smooth": 0.602, "t4_sign": 0.143}, {"id": "tabdpt", "label": "TabDPT", "group": "Foundation Models", "desc": "In-context Tabular FM", "ics": 93.7, "ics_sd": 0.3, "ics_ci_lo": 93.5, "ics_ci_hi": 94.3, "r2": 0.528, "r2_sd": 0.006, "s_t1": 0.992, "s_t2": 0.923, "s_t3": 0.895, "fid3": 0.969, "sign": 0.979, "smooth": 0.916, "mv": 0.218, "exc": 0.04, "sel": 0.923, "t1_rmse": 0.031, "t4a_sign": 0.955, "t4a_smooth": 0.555, "t4_sign": 0.112}, {"id": "tabpfn4_api", "label": "TabPFN-4", "group": "Foundation Models", "desc": "In-context Tabular FM (API)", "ics": 93.6, "ics_sd": 0.7, "ics_ci_lo": 92.6, "ics_ci_hi": 93.2, "r2": 0.568, "r2_sd": 0.007, "s_t1": 0.996, "s_t2": 0.976, "s_t3": 0.837, "fid3": 0.986, "sign": 0.979, "smooth": 0.948, "mv": 0.152, "exc": 0.021, "sel": 0.886, "t1_rmse": 0.014, "t4a_sign": 0.982, "t4a_smooth": 0.731, "t4_sign": 0.136}, {"id": "tabicl", "label": "TabICLv2", "group": "Foundation Models", "desc": "In-context Tabular FM", "ics": 93.2, "ics_sd": 0.4, "ics_ci_lo": 93.3, "ics_ci_hi": 94.1, "r2": 0.532, "r2_sd": 0.009, "s_t1": 0.988, "s_t2": 0.933, "s_t3": 0.874, "fid3": 0.955, "sign": 0.994, "smooth": 0.884, "mv": 0.257, "exc": 0.058, "sel": 0.929, "t1_rmse": 0.045, "t4a_sign": 0.948, "t4a_smooth": 0.435, "t4_sign": 0.131}, {"id": "lgbm_tuned", "label": "LightGBM (Tuned)", "group": "Tuned GBDTs", "desc": "GBDT (50-trial 3-fold CV + 5-fold bagging)", "ics": 93.2, "ics_sd": 1.8, "ics_ci_lo": 90.8, "ics_ci_hi": 92.0, "r2": 0.539, "r2_sd": 0.007, "s_t1": 0.943, "s_t2": 0.935, "s_t3": 0.916, "fid3": 0.781, "sign": 0.998, "smooth": 0.906, "mv": 0.28, "exc": 0.039, "sel": 0.945, "t1_rmse": 0.219, "t4a_sign": 0.926, "t4a_smooth": 0.301, "t4_sign": 0.089}, {"id": "lgbm_linear", "label": "LightGBM (Linear)", "group": "Tuned GBDTs", "desc": "GBDT linear-tree (30-trial CV + 5-fold bagging)", "ics": 93.0, "ics_sd": 1.4, "ics_ci_lo": 91.4, "ics_ci_hi": 92.5, "r2": 0.545, "r2_sd": 0.011, "s_t1": 0.965, "s_t2": 0.918, "s_t3": 0.908, "fid3": 0.867, "sign": 0.986, "smooth": 0.887, "mv": 0.28, "exc": 0.048, "sel": 0.95, "t1_rmse": 0.133, "t4a_sign": 0.924, "t4a_smooth": 0.343, "t4_sign": 0.096}, {"id": "tabm", "label": "TabM", "group": "Deep & GAM", "desc": "BatchEnsemble MLP", "ics": 93.0, "ics_sd": 0.5, "ics_ci_lo": 92.1, "ics_ci_hi": 93.2, "r2": 0.485, "r2_sd": 0.027, "s_t1": 0.957, "s_t2": 0.962, "s_t3": 0.87, "fid3": 0.838, "sign": 0.982, "smooth": 0.965, "mv": 0.131, "exc": 0.028, "sel": 0.882, "t1_rmse": 0.162, "t4a_sign": 0.887, "t4a_smooth": 0.772, "t4_sign": 0.123}, {"id": "xgb_tuned", "label": "XGBoost (Tuned)", "group": "Tuned GBDTs", "desc": "GBDT (50-trial 3-fold CV + 5-fold bagging)", "ics": 92.6, "ics_sd": 1.0, "ics_ci_lo": 90.8, "ics_ci_hi": 92.1, "r2": 0.543, "r2_sd": 0.006, "s_t1": 0.947, "s_t2": 0.925, "s_t3": 0.906, "fid3": 0.793, "sign": 0.998, "smooth": 0.883, "mv": 0.294, "exc": 0.038, "sel": 0.948, "t1_rmse": 0.207, "t4a_sign": 0.929, "t4a_smooth": 0.309, "t4_sign": 0.153}, {"id": "kumo_tabular_api", "label": "Kumo Tabular", "group": "Foundation Models", "desc": "NVIDIA Kumo Tabular FM (API)", "ics": 92.5, "ics_sd": 0.8, "ics_ci_lo": 93.0, "ics_ci_hi": 93.7, "r2": 0.552, "r2_sd": 0.011, "s_t1": 0.997, "s_t2": 0.954, "s_t3": 0.824, "fid3": 0.988, "sign": 0.988, "smooth": 0.863, "mv": 0.278, "exc": 0.042, "sel": 0.926, "t1_rmse": 0.012, "t4a_sign": 0.967, "t4a_smooth": 0.457, "t4_sign": 0.128}, {"id": "linear", "label": "Linear", "group": "Classical", "desc": "Linear OLS", "ics": 90.1, "ics_sd": 0.5, "ics_ci_lo": 90.5, "ics_ci_hi": 90.9, "r2": 0.491, "r2_sd": 0.011, "s_t1": 0.822, "s_t2": 0.983, "s_t3": 0.898, "fid3": 0.312, "sign": 0.921, "smooth": 1.0, "mv": 0.101, "exc": 5.566, "sel": 0.952, "t1_rmse": 0.688, "t4a_sign": 0.917, "t4a_smooth": 1.0, "t4_sign": 0.167}, {"id": "econml_dml", "label": "EconML LinearDML", "group": "Causal & Constrained", "desc": "Cross-fitted LinearDML", "ics": 89.9, "ics_sd": 0.2, "ics_ci_lo": 89.6, "ics_ci_hi": 90.9, "r2": 0.434, "r2_sd": 0.002, "s_t1": 0.879, "s_t2": 0.958, "s_t3": 0.859, "fid3": 0.585, "sign": 0.934, "smooth": 1.0, "mv": 0.074, "exc": 0.172, "sel": 0.86, "t1_rmse": 0.415, "t4a_sign": 0.837, "t4a_smooth": 1.0, "t4_sign": 0.194}, {"id": "ebm", "label": "EBM", "group": "Deep & GAM", "desc": "Glassbox additive GAM", "ics": 89.2, "ics_sd": 0.4, "ics_ci_lo": 88.3, "ics_ci_hi": 89.4, "r2": 0.531, "r2_sd": 0.013, "s_t1": 0.967, "s_t2": 0.881, "s_t3": 0.829, "fid3": 0.883, "sign": 0.99, "smooth": 0.798, "mv": 0.406, "exc": 0.064, "sel": 0.917, "t1_rmse": 0.117, "t4a_sign": 0.966, "t4a_smooth": 0.133, "t4_sign": 0.173}, {"id": "ridge", "label": "Ridge", "group": "Classical", "desc": "L2-regularized linear", "ics": 89.2, "ics_sd": 0.4, "ics_ci_lo": 89.5, "ics_ci_hi": 89.9, "r2": 0.495, "r2_sd": 0.007, "s_t1": 0.809, "s_t2": 0.983, "s_t3": 0.883, "fid3": 0.257, "sign": 0.958, "smooth": 1.0, "mv": 0.01, "exc": 0.005, "sel": 0.9, "t1_rmse": 0.743, "t4a_sign": 0.917, "t4a_smooth": 1.0, "t4_sign": 0.167}, {"id": "lightgbm", "label": "LightGBM", "group": "Classical", "desc": "GBDT (default)", "ics": 88.4, "ics_sd": 1.8, "ics_ci_lo": 85.9, "ics_ci_hi": 87.1, "r2": 0.479, "r2_sd": 0.017, "s_t1": 0.917, "s_t2": 0.892, "s_t3": 0.844, "fid3": 0.729, "sign": 0.985, "smooth": 0.812, "mv": 0.42, "exc": 0.12, "sel": 0.918, "t1_rmse": 0.271, "t4a_sign": 0.881, "t4a_smooth": 0.059, "t4_sign": 0.258}, {"id": "catboost", "label": "CatBoost", "group": "Classical", "desc": "GBDT (default)", "ics": 86.1, "ics_sd": 0.7, "ics_ci_lo": 84.8, "ics_ci_hi": 86.2, "r2": 0.502, "r2_sd": 0.01, "s_t1": 0.943, "s_t2": 0.886, "s_t3": 0.753, "fid3": 0.798, "sign": 0.98, "smooth": 0.805, "mv": 0.429, "exc": 0.107, "sel": 0.845, "t1_rmse": 0.202, "t4a_sign": 0.892, "t4a_smooth": 0.066, "t4_sign": 0.214}, {"id": "econml_spline", "label": "EconML Spline-DML", "group": "Causal & Constrained", "desc": "Cross-fitted Spline-Forest DML", "ics": 85.6, "ics_sd": 0.9, "ics_ci_lo": 85.7, "ics_ci_hi": 87.0, "r2": 0.461, "r2_sd": 0.012, "s_t1": 0.896, "s_t2": 0.894, "s_t3": 0.779, "fid3": 0.62, "sign": 0.954, "smooth": 0.773, "mv": 0.388, "exc": 0.611, "sel": 0.934, "t1_rmse": 0.38, "t4a_sign": 0.854, "t4a_smooth": 0.346, "t4_sign": 0.184}, {"id": "rf", "label": "Random Forest", "group": "Classical", "desc": "Bagged trees", "ics": 84.9, "ics_sd": 0.8, "ics_ci_lo": 83.5, "ics_ci_hi": 84.8, "r2": 0.49, "r2_sd": 0.016, "s_t1": 0.908, "s_t2": 0.858, "s_t3": 0.781, "fid3": 0.652, "sign": 0.984, "smooth": 0.771, "mv": 0.438, "exc": 0.088, "sel": 0.877, "t1_rmse": 0.348, "t4a_sign": 0.861, "t4a_smooth": 0.087, "t4_sign": 0.276}, {"id": "xgboost", "label": "XGBoost", "group": "Classical", "desc": "GBDT (default)", "ics": 80.2, "ics_sd": 1.5, "ics_ci_lo": 77.9, "ics_ci_hi": 79.1, "r2": 0.412, "r2_sd": 0.011, "s_t1": 0.919, "s_t2": 0.775, "s_t3": 0.713, "fid3": 0.732, "sign": 0.974, "smooth": 0.618, "mv": 0.555, "exc": 0.235, "sel": 0.877, "t1_rmse": 0.268, "t4a_sign": 0.814, "t4a_smooth": 0.031, "t4_sign": 0.303}, {"id": "xgb_mono", "label": "XGB-Mono", "group": "Causal & Constrained", "desc": "Oracle Bound: Monotonic GBDT (signs)", "ics": 94.8, "ics_sd": 0.2, "ics_ci_lo": 94.5, "ics_ci_hi": 94.8, "r2": 0.405, "r2_sd": 0.015, "s_t1": 0.932, "s_t2": 0.963, "s_t3": 0.948, "fid3": 0.742, "sign": 0.999, "smooth": 1.0, "mv": 0.0, "exc": 0.0, "sel": 0.907, "t1_rmse": 0.258, "t4a_sign": 0.999, "t4a_smooth": 1.0, "t4_sign": 0.501}, {"id": "dowhy_gcm", "label": "DoWhy GCM", "group": "Causal & Constrained", "desc": "Oracle Bound: Explicit DAG SCM", "ics": 90.9, "ics_sd": 1.0, "ics_ci_lo": 89.4, "ics_ci_hi": 90.3, "r2": 0.486, "r2_sd": 0.015, "s_t1": 0.935, "s_t2": 0.89, "s_t3": 0.902, "fid3": 0.752, "sign": 0.988, "smooth": 0.799, "mv": 0.43, "exc": 0.12, "sel": 1.0, "t1_rmse": 0.248, "t4a_sign": 0.868, "t4a_smooth": 0.049, "t4_sign": 0.238}];

let allRows = FALLBACK_DATA;
let activeGroup = "All";
let sortKey = "ics";
let sortAsc = false;

const tagClass = (g) => {
  if (g === "Foundation Models") return "tag-fm";
  if (g === "Tuned GBDTs") return "tag-deep";
  if (g === "Causal & Constrained") return "tag-causal";
  if (g === "Deep & GAM") return "tag-deep";
  return "tag-classic";
};

function renderTable() {
  const tbody = document.getElementById("lb-body");
  let rows = activeGroup === "All" ? [...allRows] : allRows.filter(r => r.group === activeGroup);
  rows.sort((a, b) => sortAsc ? a[sortKey] - b[sortKey] : b[sortKey] - a[sortKey]);

  const unc = rows.filter(r => r.id !== "xgb_mono" && r.id !== "dowhy_gcm");
  const pool = unc.length > 0 ? unc : rows;
  const bestIcs = Math.max(...pool.map(r => r.ics));
  const bestR2 = Math.max(...pool.map(r => r.r2));
  const bestSt1 = Math.max(...pool.map(r => r.s_t1));
  const bestSt2 = Math.max(...pool.map(r => r.s_t2));
  const bestSt3 = Math.max(...pool.map(r => r.s_t3));
  const bestFid = Math.max(...pool.map(r => r.fid3));
  const nlPool = pool.filter(r => r.id !== "linear" && r.id !== "ridge" && r.id !== "econml_dml");
  const bestT4a = (nlPool.length > 0) ? Math.max(...nlPool.map(r => r.t4a_smooth)) : 1.0;
  const bestT4b = Math.max(...pool.map(r => r.t4_sign));

  tbody.innerHTML = rows.map(r => {
    const isUnc = r.id !== "xgb_mono" && r.id !== "dowhy_gcm";
    const isNl = r.id !== "linear" && r.id !== "ridge" && r.id !== "econml_dml";
    return `
    <tr>
      <td><span class="model-name">${r.label}</span><span class="model-sub">${r.desc} · 95% CI [${r.ics_ci_lo.toFixed(1)}, ${r.ics_ci_hi.toFixed(1)}]</span></td>
      <td><span class="tag ${tagClass(r.group)}">${r.group}</span></td>
      <td class="${isUnc && r.ics === bestIcs ? 'best' : ''}"><strong>${r.ics.toFixed(1)}</strong> ± ${r.ics_sd.toFixed(1)}</td>
      <td class="${isUnc && r.r2 === bestR2 ? 'best' : ''}">${r.r2.toFixed(3)}</td>
      <td class="${isUnc && r.s_t1 === bestSt1 ? 'best' : ''}">${r.s_t1.toFixed(3)}</td>
      <td class="${isUnc && r.s_t2 === bestSt2 ? 'best' : ''}">${r.s_t2.toFixed(3)}</td>
      <td class="${isUnc && r.s_t3 === bestSt3 ? 'best' : ''}">${r.s_t3.toFixed(3)}</td>
      <td class="${isUnc && r.fid3 === bestFid ? 'best' : ''}">${r.fid3.toFixed(3)}</td>
      <td class="${isUnc && isNl && r.t4a_smooth === bestT4a ? 'best' : ''}">${r.t4a_smooth.toFixed(3)}</td>
      <td class="${isUnc && r.t4_sign === bestT4b ? 'best' : (r.t4_sign < 0.2 ? 'bad' : '')}">${r.t4_sign.toFixed(3)}</td>
    </tr>`;
  }).join("");

  document.querySelectorAll("th[data-key]").forEach(th => {
    th.classList.toggle("sorted", th.dataset.key === sortKey);
  });
}

function downloadCSV() {
  const cols = ["id","label","group","ics","ics_sd","ics_ci_lo","ics_ci_hi","r2","s_t1","s_t2","s_t3","fid3","sign","smooth","mv","exc","sel","t1_rmse","t4a_sign","t4a_smooth","t4_sign"];
  const lines = [cols.join(","), ...allRows.map(r => cols.map(c => JSON.stringify(r[c])).join(","))];
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "clever_hans_biomedical_bench_leaderboard.csv";
  a.click();
}

const FIGURES = {
  fig1: {
    src: "assets/fig_main1_overview.png",
    cap: "Figure 1 — Benchmark architecture and evaluation protocol: 27 Identifiable Tasks vs. 9 Confounded Clinical Traps (Panel a) and the patient-level ICE pipeline, four Physiological Conformance Score pillars, and causal stress audits (Panel b)."
  },
  fig2: {
    src: "assets/fig_main2_pareto_and_ics.png",
    cap: "Figure 2 — Predictive accuracy (R²) vs. Physiological Conformance Score (0–100) across 12 models, showing real-data conformance and unmeasured-confounding traps."
  },
  fig3: {
    src: "assets/fig_main3_biology_vs_failures.png",
    cap: "Figure 3 — Biological ground truth vs. model overfitting and confounding: (A) cycling power-to-VO2 ramp overfitting, (B) 17q12 ERBB2 vs. GRB7 bystander leakage, (C) T1D closed-loop insulin inversion, and (D) VitalDB ventilation titration & NHANES BP meds indication bias."
  },
  fig4: {
    src: "assets/fig_main3_three_failures.png",
    cap: "Figure 5 — Why standard auditing misses failures: (A) mean PDPs hiding patient-level ICE reversals, and (B) derived-BMI clamping vs. ALE and joint BMI=W/H² recomputation."
  },
  figS1: {
    src: "assets/fig_main5_negative_controls.png",
    cap: "Figure 6 — Negative-control leakage and selectivity across 12 models and 25 control-equipped tasks (10 families)."
  }
};

document.addEventListener("DOMContentLoaded", () => {
  fetch("data/leaderboard.json")
    .then(r => r.ok ? r.json() : FALLBACK_DATA)
    .then(data => { allRows = data; renderTable(); })
    .catch(() => renderTable());

  document.querySelectorAll(".pill[data-group]").forEach(btn => {
    btn.addEventListener("click", () => {
      activeGroup = btn.dataset.group;
      document.querySelectorAll(".pill[data-group]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderTable();
    });
  });

  document.querySelectorAll("th[data-key]").forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.key;
      if (sortKey === k) { sortAsc = !sortAsc; }
      else { sortKey = k; sortAsc = (k === "mv" || k === "exc" || k === "t1_rmse"); }
      renderTable();
    });
  });

  document.querySelectorAll(".pill[data-fig]").forEach(btn => {
    btn.addEventListener("click", () => {
      const f = FIGURES[btn.dataset.fig];
      document.getElementById("fig-img").src = f.src;
      document.getElementById("fig-cap").textContent = f.cap;
      document.querySelectorAll(".pill[data-fig]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  document.getElementById("dl-csv")?.addEventListener("click", downloadCSV);

  document.querySelectorAll(".copy-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const code = btn.closest(".code-card").querySelector("pre").innerText;
      navigator.clipboard.writeText(code);
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => btn.textContent = orig, 1400);
    });
  });
});
