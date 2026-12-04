const FALLBACK_DATA = [{"id": "tabdpt", "label": "TabDPT", "group": "Foundation Models", "desc": "In-context Tabular FM", "r2": 0.528, "sign": 0.873, "mv": 0.218, "exc": 0.04, "sel": 0.926, "t1_rmse": 0.073, "t1_r2": 0.995, "t2_r2": 0.724, "t2_mv": 0.141, "t3_r2": 0.421, "t3_mv": 0.131, "t4_r2": 0.189, "t4_sign": 0.674, "t4_mv": 0.509, "ics": 94.3}, {"id": "tabpfn4_api", "label": "TabPFN-4", "group": "Foundation Models", "desc": "In-context Tabular FM (API)", "r2": 0.568, "sign": 0.879, "mv": 0.152, "exc": 0.021, "sel": 0.922, "t1_rmse": 0.093, "t1_r2": 1.0, "t2_r2": 0.779, "t2_mv": 0.031, "t3_r2": 0.469, "t3_mv": 0.144, "t4_r2": 0.242, "t4_sign": 0.7, "t4_mv": 0.341, "ics": 93.6}, {"id": "ccpfn", "label": "CCPFN", "group": "Foundation Models", "desc": "Continuous-treatment Causal PFN", "r2": 0.538, "sign": 0.86, "mv": 0.073, "exc": 0.011, "sel": 0.902, "t1_rmse": 0.126, "t1_r2": 0.989, "t2_r2": 0.751, "t2_mv": 0.05, "t3_r2": 0.404, "t3_mv": 0.079, "t4_r2": 0.221, "t4_sign": 0.655, "t4_mv": 0.139, "ics": 93.0}, {"id": "xgb_mono", "label": "XGB-Mono", "group": "Causal & Constrained", "desc": "Monotonic GBDT", "r2": 0.405, "sign": 0.941, "mv": 0.0, "exc": 0.0, "sel": 0.923, "t1_rmse": 0.22, "t1_r2": 0.975, "t2_r2": 0.665, "t2_mv": 0.0, "t3_r2": 0.323, "t3_mv": 0.0, "t4_r2": -0.051, "t4_sign": 0.833, "t4_mv": 0.0, "ics": 92.6}, {"id": "tabicl", "label": "TabICLv2", "group": "Foundation Models", "desc": "In-context Tabular FM", "r2": 0.532, "sign": 0.882, "mv": 0.257, "exc": 0.058, "sel": 0.927, "t1_rmse": 0.111, "t1_r2": 0.993, "t2_r2": 0.755, "t2_mv": 0.168, "t3_r2": 0.449, "t3_mv": 0.181, "t4_r2": 0.169, "t4_sign": 0.676, "t4_mv": 0.575, "ics": 92.5}, {"id": "tabm", "label": "TabM", "group": "Deep & GAM", "desc": "BatchEnsemble MLP", "r2": 0.485, "sign": 0.858, "mv": 0.131, "exc": 0.028, "sel": 0.906, "t1_rmse": 0.178, "t1_r2": 0.986, "t2_r2": 0.655, "t2_mv": 0.048, "t3_r2": 0.381, "t3_mv": 0.089, "t4_r2": 0.136, "t4_sign": 0.632, "t4_mv": 0.319, "ics": 91.7}, {"id": "tabpfn3_local", "label": "TabPFN-v3", "group": "Foundation Models", "desc": "In-context Tabular FM", "r2": 0.513, "sign": 0.871, "mv": 0.262, "exc": 0.055, "sel": 0.939, "t1_rmse": 0.153, "t1_r2": 0.992, "t2_r2": 0.753, "t2_mv": 0.109, "t3_r2": 0.437, "t3_mv": 0.165, "t4_r2": 0.125, "t4_sign": 0.654, "t4_mv": 0.583, "ics": 91.5}, {"id": "dowhy_gcm", "label": "DoWhy GCM", "group": "Causal & Constrained", "desc": "Explicit DAG SCM", "r2": 0.486, "sign": 0.871, "mv": 0.43, "exc": 0.12, "sel": 1.0, "t1_rmse": 0.207, "t1_r2": 0.97, "t2_r2": 0.742, "t2_mv": 0.331, "t3_r2": 0.374, "t3_mv": 0.266, "t4_r2": 0.112, "t4_sign": 0.658, "t4_mv": 0.957, "ics": 90.0}, {"id": "lightgbm", "label": "LightGBM", "group": "Classical", "desc": "GBDT", "r2": 0.479, "sign": 0.874, "mv": 0.42, "exc": 0.12, "sel": 0.932, "t1_rmse": 0.226, "t1_r2": 0.97, "t2_r2": 0.735, "t2_mv": 0.262, "t3_r2": 0.354, "t3_mv": 0.26, "t4_r2": 0.108, "t4_sign": 0.673, "t4_mv": 0.948, "ics": 87.8}, {"id": "ebm", "label": "EBM", "group": "Deep & GAM", "desc": "Glassbox additive GAM", "r2": 0.531, "sign": 0.887, "mv": 0.406, "exc": 0.064, "sel": 0.902, "t1_rmse": 0.202, "t1_r2": 0.989, "t2_r2": 0.747, "t2_mv": 0.299, "t3_r2": 0.414, "t3_mv": 0.3, "t4_r2": 0.197, "t4_sign": 0.702, "t4_mv": 0.875, "ics": 87.4}, {"id": "catboost", "label": "CatBoost", "group": "Classical", "desc": "GBDT", "r2": 0.502, "sign": 0.868, "mv": 0.429, "exc": 0.107, "sel": 0.879, "t1_rmse": 0.201, "t1_r2": 0.98, "t2_r2": 0.718, "t2_mv": 0.244, "t3_r2": 0.401, "t3_mv": 0.339, "t4_r2": 0.142, "t4_sign": 0.666, "t4_mv": 0.944, "ics": 86.9}, {"id": "rf", "label": "Random Forest", "group": "Classical", "desc": "Bagged trees", "r2": 0.49, "sign": 0.871, "mv": 0.438, "exc": 0.088, "sel": 0.901, "t1_rmse": 0.287, "t1_r2": 0.967, "t2_r2": 0.715, "t2_mv": 0.336, "t3_r2": 0.398, "t3_mv": 0.356, "t4_r2": 0.122, "t4_sign": 0.666, "t4_mv": 0.914, "ics": 85.0}, {"id": "econml_dml", "label": "EconML DML", "group": "Causal & Constrained", "desc": "Cross-fitted Double ML", "r2": 0.434, "sign": 0.823, "mv": 0.074, "exc": 0.172, "sel": 0.839, "t1_rmse": 0.4, "t1_r2": 0.917, "t2_r2": 0.71, "t2_mv": 0.02, "t3_r2": 0.293, "t3_mv": 0.078, "t4_r2": 0.069, "t4_sign": 0.623, "t4_mv": 0.158, "ics": 83.6}, {"id": "xgboost", "label": "XGBoost", "group": "Classical", "desc": "GBDT", "r2": 0.412, "sign": 0.857, "mv": 0.555, "exc": 0.235, "sel": 0.909, "t1_rmse": 0.22, "t1_r2": 0.976, "t2_r2": 0.669, "t2_mv": 0.551, "t3_r2": 0.326, "t3_mv": 0.56, "t4_r2": -0.036, "t4_sign": 0.644, "t4_mv": 0.971, "ics": 82.8}, {"id": "ridge", "label": "Ridge", "group": "Classical", "desc": "L2-regularized linear", "r2": 0.495, "sign": 0.853, "mv": 0.01, "exc": 0.005, "sel": 0.89, "t1_rmse": 0.653, "t1_r2": 0.871, "t2_r2": 0.739, "t2_mv": 0.0, "t3_r2": 0.388, "t3_mv": 0.0, "t4_r2": 0.193, "t4_sign": 0.667, "t4_mv": 0.033, "ics": 79.8}, {"id": "linear", "label": "Linear", "group": "Classical", "desc": "Linear OLS", "r2": 0.491, "sign": 0.827, "mv": 0.101, "exc": 5.566, "sel": 0.914, "t1_rmse": 0.603, "t1_r2": 0.875, "t2_r2": 0.739, "t2_mv": 0.0, "t3_r2": 0.371, "t3_mv": 0.278, "t4_r2": 0.191, "t4_sign": 0.667, "t4_mv": 0.1, "ics": 79.6}];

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
