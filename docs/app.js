const FALLBACK_DATA = [
  {"id":"tabpfn4_api","label":"TabPFN-4","group":"Foundation Models","desc":"In-context Tabular FM (API)","r2":0.476,"sign":0.853,"mv":0.182,"exc":0.025,"sel":0.891,"t1_rmse":0.18,"t2_r2":0.779,"t2_mv":0.031,"t3_r2":0.469,"t3_mv":0.145,"t4_r2":0.242,"t4_sign":0.7,"t4_mv":0.341},
  {"id":"ccpfn","label":"CCPFN","group":"Foundation Models","desc":"Continuous-treatment Causal PFN","r2":0.442,"sign":0.83,"mv":0.089,"exc":0.014,"sel":0.87,"t1_rmse":1.06,"t2_r2":0.751,"t2_mv":0.05,"t3_r2":0.404,"t3_mv":0.08,"t4_r2":0.221,"t4_sign":0.655,"t4_mv":0.139},
  {"id":"ebm","label":"EBM","group":"Deep & GAM","desc":"Glassbox additive GAM","r2":0.434,"sign":0.863,"mv":0.498,"exc":0.079,"sel":0.873,"t1_rmse":1.86,"t2_r2":0.745,"t2_mv":0.299,"t3_r2":0.414,"t3_mv":0.3,"t4_r2":0.197,"t4_sign":0.702,"t4_mv":0.875},
  {"id":"tabicl","label":"TabICLv2","group":"Foundation Models","desc":"In-context Tabular FM","r2":0.434,"sign":0.856,"mv":0.316,"exc":0.072,"sel":0.901,"t1_rmse":0.65,"t2_r2":0.753,"t2_mv":0.168,"t3_r2":0.449,"t3_mv":0.182,"t4_r2":0.169,"t4_sign":0.676,"t4_mv":0.575},
  {"id":"tabdpt","label":"TabDPT","group":"Foundation Models","desc":"In-context Tabular FM","r2":0.428,"sign":0.846,"mv":0.269,"exc":0.049,"sel":0.893,"t1_rmse":0.5,"t2_r2":0.724,"t2_mv":0.141,"t3_r2":0.421,"t3_mv":0.131,"t4_r2":0.189,"t4_sign":0.674,"t4_mv":0.509},
  {"id":"tabpfn3_local","label":"TabPFN-v3","group":"Foundation Models","desc":"In-context Tabular FM","r2":0.411,"sign":0.843,"mv":0.3,"exc":0.062,"sel":0.916,"t1_rmse":0.24,"t2_r2":0.752,"t2_mv":0.109,"t3_r2":0.437,"t3_mv":0.165,"t4_r2":0.125,"t4_sign":0.654,"t4_mv":0.583},
  {"id":"ridge","label":"Ridge","group":"Classical","desc":"L2-regularized linear","r2":0.41,"sign":0.821,"mv":0.013,"exc":0.007,"sel":0.869,"t1_rmse":26.78,"t2_r2":0.739,"t2_mv":0.0,"t3_r2":0.388,"t3_mv":0.0,"t4_r2":0.193,"t4_sign":0.667,"t4_mv":0.033},
  {"id":"linear","label":"Linear","group":"Classical","desc":"Linear OLS","r2":0.405,"sign":0.79,"mv":0.124,"exc":6.85,"sel":0.901,"t1_rmse":24.54,"t2_r2":0.738,"t2_mv":0.0,"t3_r2":0.371,"t3_mv":0.278,"t4_r2":0.191,"t4_sign":0.667,"t4_mv":0.1},
  {"id":"catboost","label":"CatBoost","group":"Classical","desc":"GBDT","r2":0.401,"sign":0.84,"mv":0.528,"exc":0.132,"sel":0.828,"t1_rmse":5.75,"t2_r2":0.718,"t2_mv":0.244,"t3_r2":0.401,"t3_mv":0.343,"t4_r2":0.142,"t4_sign":0.666,"t4_mv":0.944},
  {"id":"rf","label":"Random Forest","group":"Classical","desc":"Bagged trees","r2":0.39,"sign":0.844,"mv":0.539,"exc":0.109,"sel":0.858,"t1_rmse":7.05,"t2_r2":0.716,"t2_mv":0.336,"t3_r2":0.397,"t3_mv":0.356,"t4_r2":0.122,"t4_sign":0.666,"t4_mv":0.914},
  {"id":"dowhy_gcm","label":"DoWhy GCM","group":"Causal & Constrained","desc":"Explicit DAG SCM","r2":0.385,"sign":0.843,"mv":0.526,"exc":0.148,"sel":1.0,"t1_rmse":5.19,"t2_r2":0.742,"t2_mv":0.331,"t3_r2":0.374,"t3_mv":0.264,"t4_r2":0.112,"t4_sign":0.658,"t4_mv":0.958},
  {"id":"tabm","label":"TabM","group":"Deep & GAM","desc":"BatchEnsemble MLP","r2":0.379,"sign":0.827,"mv":0.161,"exc":0.035,"sel":0.872,"t1_rmse":4.72,"t2_r2":0.655,"t2_mv":0.048,"t3_r2":0.382,"t3_mv":0.09,"t4_r2":0.136,"t4_sign":0.632,"t4_mv":0.319},
  {"id":"lightgbm","label":"LightGBM","group":"Classical","desc":"GBDT","r2":0.376,"sign":0.847,"mv":0.513,"exc":0.147,"sel":0.902,"t1_rmse":5.87,"t2_r2":0.735,"t2_mv":0.262,"t3_r2":0.352,"t3_mv":0.258,"t4_r2":0.108,"t4_sign":0.673,"t4_mv":0.948},
  {"id":"econml_dml","label":"EconML DML","group":"Causal & Constrained","desc":"Cross-fitted Double ML","r2":0.328,"sign":0.788,"mv":0.09,"exc":0.211,"sel":0.798,"t1_rmse":11.68,"t2_r2":0.71,"t2_mv":0.02,"t3_r2":0.293,"t3_mv":0.088,"t4_r2":0.069,"t4_sign":0.623,"t4_mv":0.153},
  {"id":"xgboost","label":"XGBoost","group":"Classical","desc":"GBDT","r2":0.292,"sign":0.826,"mv":0.676,"exc":0.288,"sel":0.87,"t1_rmse":5.68,"t2_r2":0.668,"t2_mv":0.551,"t3_r2":0.326,"t3_mv":0.557,"t4_r2":-0.036,"t4_sign":0.644,"t4_mv":0.971},
  {"id":"xgb_mono","label":"XGB-Mono","group":"Causal & Constrained","desc":"Monotonic GBDT","r2":0.284,"sign":0.928,"mv":0.0,"exc":0.0,"sel":0.893,"t1_rmse":6.12,"t2_r2":0.665,"t2_mv":0.0,"t3_r2":0.323,"t3_mv":0.0,"t4_r2":-0.051,"t4_sign":0.833,"t4_mv":0.0}
];

let allRows = FALLBACK_DATA;
let activeGroup = "All";
let sortKey = "r2";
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
      <td class="${r.r2 === bestR2 ? 'best' : ''}">${r.r2.toFixed(3)}</td>
      <td class="${r.sign === bestSign ? 'best' : ''}">${r.sign.toFixed(3)}</td>
      <td class="${r.mv === bestMv ? 'best' : (r.mv > 0.45 ? 'bad' : '')}">${r.mv.toFixed(3)}</td>
      <td>${r.exc >= 1 ? r.exc.toFixed(2) : r.exc.toFixed(3)}</td>
      <td class="${r.sel === bestSel ? 'best' : ''}">${r.sel.toFixed(3)}</td>
      <td class="${r.t1_rmse === bestT1 ? 'best' : ''}">${r.t1_rmse.toFixed(2)}</td>
      <td class="${r.t4_sign === bestT4s ? 'best' : ''}">${r.t4_sign.toFixed(3)}</td>
    </tr>
  `).join("");

  document.querySelectorAll("th[data-key]").forEach(th => {
    th.classList.toggle("sorted", th.dataset.key === sortKey);
  });
}

function downloadCSV() {
  const cols = ["id","label","group","r2","sign","mv","exc","sel","t1_rmse","t2_r2","t2_mv","t3_r2","t3_mv","t4_r2","t4_sign","t4_mv"];
  const lines = [cols.join(","), ...allRows.map(r => cols.map(c => JSON.stringify(r[c])).join(","))];
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "clever_hans_biomedical_bench_leaderboard.csv";
  a.click();
}

const FIGURES = {
  fig2: {
    src: "assets/fig2_conformance_heatmap.png",
    cap: "Figure 2 — 16-model × 14-family conformance heatmap (held-out R², sign agreement, ICE monotonicity violation rate, and wrong-way excursion SD across 3 subject-grouped splits)."
  },
  fig1: {
    src: "assets/fig1_framework_and_curves.png",
    cap: "Figure 1 — Four-tier causal identifiability ladder with representative ICE/PDP diagnostics across Tier 1 CKD-EPI, Tier 2 cycling ergometer, Tier 3 17q12 ERBB2 amplicon, and Tier 4 clinical traps."
  },
  fig3: {
    src: "assets/fig3_accuracy_vs_conformance.png",
    cap: "Figure 3 — Accuracy–conformance decoupling across Tiers 1–4. Within identifiable Tiers 2–3, held-out R² is uncorrelated with ICE monotonicity (τb = +0.054 and −0.027), and correlates negatively with sign agreement in T1D closed-loop care (τb = −0.728)."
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
