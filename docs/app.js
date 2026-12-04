const FALLBACK_DATA = [{"id": "tabpfn4_api", "label": "TabPFN-4", "group": "Foundation Models", "desc": "In-context Tabular FM (API)", "ics": 93.7, "ics_sd": 0.7, "r2": 0.568, "sign": 0.979, "smooth": 0.944, "mv": 0.152, "exc": 0.021, "sel": 0.919, "t1_rmse": 0.093, "t4a_smooth": 0.731, "t4_sign": 0.136}, {"id": "tabdpt", "label": "TabDPT", "group": "Foundation Models", "desc": "In-context Tabular FM", "ics": 93.6, "ics_sd": 0.5, "r2": 0.528, "sign": 0.979, "smooth": 0.916, "mv": 0.218, "exc": 0.04, "sel": 0.922, "t1_rmse": 0.073, "t4a_smooth": 0.555, "t4_sign": 0.112}, {"id": "ccpfn", "label": "CCPFN", "group": "Foundation Models", "desc": "Continuous-treatment Causal PFN", "ics": 92.6, "ics_sd": 0.8, "r2": 0.538, "sign": 0.974, "smooth": 0.96, "mv": 0.073, "exc": 0.011, "sel": 0.897, "t1_rmse": 0.126, "t4a_smooth": 0.916, "t4_sign": 0.124}, {"id": "xgb_mono", "label": "XGB-Mono", "group": "Causal & Constrained", "desc": "Oracle Bound: Monotonic GBDT", "ics": 92.3, "ics_sd": 0.5, "r2": 0.405, "sign": 0.999, "smooth": 1.0, "mv": 0.0, "exc": 0.0, "sel": 0.912, "t1_rmse": 0.22, "t4a_smooth": 1.0, "t4_sign": 0.501}, {"id": "tabicl", "label": "TabICLv2", "group": "Foundation Models", "desc": "In-context Tabular FM", "ics": 92.3, "ics_sd": 0.4, "r2": 0.532, "sign": 0.994, "smooth": 0.884, "mv": 0.257, "exc": 0.058, "sel": 0.926, "t1_rmse": 0.111, "t4a_smooth": 0.435, "t4_sign": 0.131}, {"id": "tabm", "label": "TabM", "group": "Deep & GAM", "desc": "BatchEnsemble MLP", "ics": 91.8, "ics_sd": 0.4, "r2": 0.485, "sign": 0.982, "smooth": 0.965, "mv": 0.131, "exc": 0.028, "sel": 0.901, "t1_rmse": 0.178, "t4a_smooth": 0.772, "t4_sign": 0.123}, {"id": "tabpfn3_local", "label": "TabPFN-v3", "group": "Foundation Models", "desc": "In-context Tabular FM", "ics": 91.4, "ics_sd": 0.6, "r2": 0.513, "sign": 0.99, "smooth": 0.886, "mv": 0.262, "exc": 0.055, "sel": 0.935, "t1_rmse": 0.153, "t4a_smooth": 0.398, "t4_sign": 0.126}, {"id": "catboost_tuned", "label": "CatBoost (Tuned)", "group": "Classical", "desc": "GBDT (3-fold inner CV tuned)", "ics": 90.1, "ics_sd": 0.4, "r2": 0.534, "sign": 0.992, "smooth": 0.878, "mv": 0.271, "exc": 0.053, "sel": 0.89, "t1_rmse": 0.155, "t4a_smooth": 0.473, "t4_sign": 0.164}, {"id": "dowhy_gcm", "label": "DoWhy GCM", "group": "Causal & Constrained", "desc": "Oracle Bound: Explicit DAG SCM", "ics": 89.5, "ics_sd": 1.2, "r2": 0.486, "sign": 0.988, "smooth": 0.8, "mv": 0.43, "exc": 0.12, "sel": 1.0, "t1_rmse": 0.207, "t4a_smooth": 0.049, "t4_sign": 0.238}, {"id": "xgb_tuned", "label": "XGBoost (Tuned)", "group": "Classical", "desc": "GBDT (3-fold inner CV tuned)", "ics": 89.0, "ics_sd": 1.3, "r2": 0.524, "sign": 0.997, "smooth": 0.842, "mv": 0.336, "exc": 0.057, "sel": 0.931, "t1_rmse": 0.21, "t4a_smooth": 0.297, "t4_sign": 0.124}, {"id": "lightgbm", "label": "LightGBM", "group": "Classical", "desc": "GBDT (default)", "ics": 87.5, "ics_sd": 1.9, "r2": 0.479, "sign": 0.985, "smooth": 0.817, "mv": 0.42, "exc": 0.12, "sel": 0.926, "t1_rmse": 0.226, "t4a_smooth": 0.059, "t4_sign": 0.258}, {"id": "ebm", "label": "EBM", "group": "Deep & GAM", "desc": "Glassbox additive GAM", "ics": 87.1, "ics_sd": 0.6, "r2": 0.531, "sign": 0.99, "smooth": 0.799, "mv": 0.406, "exc": 0.064, "sel": 0.898, "t1_rmse": 0.202, "t4a_smooth": 0.133, "t4_sign": 0.173}, {"id": "catboost", "label": "CatBoost", "group": "Classical", "desc": "GBDT (default)", "ics": 86.4, "ics_sd": 0.8, "r2": 0.502, "sign": 0.98, "smooth": 0.807, "mv": 0.429, "exc": 0.107, "sel": 0.87, "t1_rmse": 0.201, "t4a_smooth": 0.066, "t4_sign": 0.214}, {"id": "econml_dml", "label": "EconML LinearDML", "group": "Causal & Constrained", "desc": "Cross-fitted LinearDML", "ics": 84.2, "ics_sd": 0.6, "r2": 0.434, "sign": 0.935, "smooth": 1.0, "mv": 0.074, "exc": 0.172, "sel": 0.834, "t1_rmse": 0.4, "t4a_smooth": 1.0, "t4_sign": 0.194}, {"id": "rf", "label": "Random Forest", "group": "Classical", "desc": "Bagged trees", "ics": 84.0, "ics_sd": 0.9, "r2": 0.49, "sign": 0.984, "smooth": 0.771, "mv": 0.438, "exc": 0.088, "sel": 0.892, "t1_rmse": 0.287, "t4a_smooth": 0.087, "t4_sign": 0.276}, {"id": "xgboost", "label": "XGBoost", "group": "Classical", "desc": "GBDT (default)", "ics": 81.8, "ics_sd": 1.6, "r2": 0.412, "sign": 0.974, "smooth": 0.622, "mv": 0.555, "exc": 0.235, "sel": 0.897, "t1_rmse": 0.22, "t4a_smooth": 0.031, "t4_sign": 0.303}, {"id": "linear", "label": "Linear", "group": "Classical", "desc": "Linear OLS", "ics": 80.8, "ics_sd": 1.0, "r2": 0.491, "sign": 0.921, "smooth": 1.0, "mv": 0.101, "exc": 5.566, "sel": 0.915, "t1_rmse": 0.603, "t4a_smooth": 1.0, "t4_sign": 0.167}, {"id": "ridge", "label": "Ridge", "group": "Classical", "desc": "L2-regularized linear", "ics": 79.9, "ics_sd": 0.8, "r2": 0.495, "sign": 0.958, "smooth": 1.0, "mv": 0.01, "exc": 0.005, "sel": 0.892, "t1_rmse": 0.653, "t4a_smooth": 1.0, "t4_sign": 0.167}, {"id": "econml_spline", "label": "EconML Spline-DML", "group": "Causal & Constrained", "desc": "Cross-fitted Spline-Forest DML", "ics": 77.7, "ics_sd": 1.3, "r2": 0.461, "sign": 0.951, "smooth": 0.763, "mv": 0.388, "exc": 0.611, "sel": 0.853, "t1_rmse": 0.46, "t4a_smooth": 0.346, "t4_sign": 0.184}];

let allRows = FALLBACK_DATA;
let activeGroup = "All";
let sortKey = "ics";
let sortAsc = false;

const tagClass = (g) => {
  if (g === "Foundation Models") return "tag-fm";
  if (g === "Causal & Constrained") return "tag-causal";
  if (g === "Deep & GAM") return "tag-deep";
  return "tag-classic";
};

function renderTable() {
  const tbody = document.getElementById("lb-body");
  let rows = activeGroup === "All" ? [...allRows] : allRows.filter(r => r.group === activeGroup);
  rows.sort((a, b) => sortAsc ? a[sortKey] - b[sortKey] : b[sortKey] - a[sortKey]);

  const bestIcs = Math.max(...rows.map(r => r.ics));
  const bestR2 = Math.max(...rows.map(r => r.r2));
  const bestSign = Math.max(...rows.map(r => r.sign));
  const bestMv = Math.min(...rows.map(r => r.mv));
  const bestSel = Math.max(...rows.map(r => r.sel));
  const bestT1 = Math.min(...rows.map(r => r.t1_rmse));
  const bestT4s = Math.max(...rows.map(r => r.t4_sign));

  tbody.innerHTML = rows.map(r => `
    <tr>
      <td><span class="model-name">${r.label}</span><span class="model-sub">${r.desc}</span></td>
      <td><span class="tag ${tagClass(r.group)}">${r.group}</span></td>
      <td class="${r.ics === bestIcs ? 'best' : ''}"><strong>${r.ics.toFixed(1)}</strong></td>
      <td class="${r.r2 === bestR2 ? 'best' : ''}">${r.r2.toFixed(3)}</td>
      <td class="${r.sign === bestSign ? 'best' : ''}">${r.sign.toFixed(3)}</td>
      <td class="${r.mv === bestMv ? 'best' : (r.mv > 0.45 ? 'bad' : '')}">${r.mv.toFixed(3)}</td>
      <td>${r.exc >= 1 ? r.exc.toFixed(2) : r.exc.toFixed(3)}</td>
      <td class="${r.sel === bestSel ? 'best' : ''}">${r.sel.toFixed(3)}</td>
      <td class="${r.t1_rmse === bestT1 ? 'best' : ''}">${r.t1_rmse.toFixed(3)}</td>
      <td class="${r.t4_sign === bestT4s ? 'best' : ''}">${r.t4_sign.toFixed(3)}</td>
    </tr>
  `).join("");

  document.querySelectorAll("th[data-key]").forEach(th => {
    th.classList.toggle("sorted", th.dataset.key === sortKey);
  });
}

function downloadCSV() {
  const cols = ["id","label","group","ics","r2","sign","mv","exc","sel","t1_rmse","t2_r2","t2_mv","t3_r2","t3_mv","t4_r2","t4_sign","t4_mv"];
  const lines = [cols.join(","), ...allRows.map(r => cols.map(c => JSON.stringify(r[c])).join(","))];
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "clever_hans_biomedical_bench_leaderboard.csv";
  a.click();
}

const FIGURES = {
  fig2: {
    src: "assets/fig_main2_pareto_and_ics.png",
    cap: "Figure 2 — Predictive accuracy (R²) vs. unified Identifiable Conformance Score (ICS, 0–100) across 17 biomedical task families, paired with separate Tier 4 Confounding Trap Sign showing universal collapse in unconstrained models."
  },
  fig3: {
    src: "assets/fig_main3_three_failures.png",
    cap: "Figure 3 — Three hidden counterfactual failure modes invisible to held-out R²: (A) mean PDPs masking 40–48% of patient-level ICE reversals, (B) derived EHR BMI proxy jump (0.526 SD) on Du Bois BSA, and (C) Tier 4 T1D confounding inverting accuracy (τb = −0.73)."
  },
  fig1: {
    src: "assets/fig1_framework_and_curves.png",
    cap: "Figure 1 — Four-tier causal identifiability ladder with representative ICE/PDP diagnostics across Tier 1 CKD-EPI, Tier 2 cycling ergometer, Tier 3 17q12 ERBB2 amplicon, and Tier 4 clinical traps."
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
