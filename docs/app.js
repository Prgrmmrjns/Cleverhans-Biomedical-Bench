const SVG_NS = "http://www.w3.org/2000/svg";

const FIGURES = {
  fig1: {
    src: "assets/fig_intro_spurious.png",
    cap: "Figure 1 — Three clinical and molecular mechanisms that create spurious correlations in real patient data: confounding by indication, meal-compensated insulin dosing, and collinear or coupled covariates."
  },
  fig2: {
    src: "assets/fig_main1_overview.png",
    cap: "Figure 2 — Causal relations and expected physiological conformance: 12 identifiable families with known sign, negative controls, and expected curve shape; 6 confounded clinical trap families; and how these expectations map onto Sign, Smoothness, Selectivity, and PCS."
  },
  fig3: {
    src: "assets/fig_main2_pareto_and_ics.png",
    cap: "Figure 3 — Held-out R² vs. Unified Physiological Conformance Score (PCS, 0–100) across all 11 models, alongside confounded-trap sign collapse."
  },
  fig4: {
    src: "assets/fig_main3_biology_vs_failures.png",
    cap: "Figure 4 — Biological ground truth (green) vs. patient ICE trajectories and mean PDPs across cycling ergometry, 17q12 ERBB2/GRB7 amplicon, T1D meal-compensated insulin dosing, VitalDB ventilation, and NHANES BP meds."
  },
  fig5: {
    src: "assets/fig_main5_pdp_masking.png",
    cap: "Figure 5 — Patient-level ICE monotonicity violations concealed beneath smooth population-average PDPs across all 11 models."
  },
  fig6: {
    src: "assets/fig_main5_negative_controls.png",
    cap: "Figure 6 — Negative-control leakage and selectivity index heatmap across all 11 models and 25 control-equipped tasks (10 families)."
  },
  figA1: {
    src: "assets/fig_main6_causal_stress.png",
    cap: "Appendix Figure A1 — Causal structure between input variables: Du Bois BSA coupled-covariate clamping vs. joint BMI update (Panel A) and DepMap EGFR biological mediation (Panel B)."
  }
};

const state = {
  data: null,
  activeGroup: "All",
  sortKey: "pcs",
  sortAsc: false,
  scatterY: "pcs",
  selectedModel: null,
  weights: { sign: 1 / 3, smooth: 1 / 3, sel: 1 / 3 },
  curveTaskId: "cycling_power_vo2",
  activeModels: new Set(["tabpfn4_api", "tabpfn3_local", "xgb_tuned", "xgb_mono"]),
  showIce: true,
  showCorridor: true,
  bucketFilter: "All",
  taskSearch: "",
  hmMetric: "sign",
  simValues: { diabetes_glucose_h60: 3.0, cycling_power_vo2: 69, grb7_bystander: 9.0 },
  simTimers: {},
};

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== null) node.textContent = text;
  return node;
}

function showTooltip(evt, html) {
  const tt = document.getElementById("tooltip");
  tt.innerHTML = html;
  tt.classList.remove("hidden");
  const pad = 14;
  const x = Math.min(window.innerWidth - tt.offsetWidth - pad, evt.clientX + pad);
  const y = Math.min(window.innerHeight - tt.offsetHeight - pad, evt.clientY + pad);
  tt.style.left = `${Math.max(8, x)}px`;
  tt.style.top = `${Math.max(8, y)}px`;
}

function hideTooltip() {
  document.getElementById("tooltip").classList.add("hidden");
}

function weightedPCS(m) {
  const { sign, smooth, sel } = state.weights;
  const sum = sign + smooth + sel;
  if (sum <= 0) return m.pcs;
  const w1 = sign / sum, w2 = smooth / sum, w3 = sel / sum;
  const isDefault = Math.abs(w1 - 1 / 3) < 0.015 && Math.abs(w2 - 1 / 3) < 0.015 && Math.abs(w3 - 1 / 3) < 0.015;
  if (isDefault) return m.pcs;
  return +(100 * Math.pow(m.sign, w1) * Math.pow(m.smooth, w2) * Math.pow(m.sel, w3)).toFixed(1);
}

function visibleModels() {
  const rows = state.data.models.map(m => ({ ...m, dyn_pcs: weightedPCS(m) }));
  return state.activeGroup === "All" ? rows : rows.filter(r => r.group === state.activeGroup);
}

function tagClass(g) {
  if (g === "Foundation Models") return "tag-fm";
  if (g === "Group-CV Controls") return "tag-ctrl";
  return "tag-bound";
}

function renderLeaderboard() {
  const rows = visibleModels();
  const key = state.sortKey === "pcs" ? "dyn_pcs" : state.sortKey;
  rows.sort((a, b) => state.sortAsc ? a[key] - b[key] : b[key] - a[key]);

  const best = {
    pcs: Math.max(...rows.map(r => r.dyn_pcs)),
    r2: Math.max(...rows.map(r => r.r2)),
    sign: Math.max(...rows.map(r => r.sign)),
    smooth: Math.max(...rows.filter(r => r.id !== "econml_dml").map(r => r.smooth)),
    sel: Math.max(...rows.map(r => r.sel)),
    eq_fid: Math.max(...rows.map(r => r.eq_fid)),
    conf_trap: Math.max(...rows.map(r => r.conf_trap)),
  };

  const tbody = document.getElementById("lb-body");
  tbody.innerHTML = rows.map(r => {
    const isNl = r.id !== "econml_dml";
    const hl = state.selectedModel === r.id ? "highlighted" : "";
    return `
      <tr class="${hl}" data-model="${r.id}">
        <td><span class="model-name">${r.label}</span></td>
        <td><span class="tag ${tagClass(r.group)}">${r.type}</span></td>
        <td class="${r.dyn_pcs === best.pcs ? "best" : ""}"><strong>${r.dyn_pcs.toFixed(1)}</strong> ± ${r.pcs_sd.toFixed(1)}</td>
        <td class="${r.r2 === best.r2 ? "best" : ""}">${r.r2.toFixed(3)} ± ${r.r2_sd.toFixed(3)}</td>
        <td class="${r.sign === best.sign ? "best" : ""}">${r.sign.toFixed(3)}</td>
        <td class="${isNl && r.smooth === best.smooth ? "best" : ""}">${r.smooth.toFixed(3)}</td>
        <td class="${r.sel === best.sel ? "best" : ""}">${r.sel.toFixed(3)}</td>
        <td class="${r.eq_fid === best.eq_fid ? "best" : ""}">${r.eq_fid.toFixed(3)}</td>
        <td class="${r.conf_trap === best.conf_trap ? "best" : ""}">${r.conf_trap.toFixed(3)}</td>
      </tr>`;
  }).join("");

  tbody.querySelectorAll("tr").forEach(tr => {
    tr.addEventListener("click", () => {
      const id = tr.dataset.model;
      state.selectedModel = state.selectedModel === id ? null : id;
      renderLeaderboard();
      renderScatter();
    });
  });

  document.querySelectorAll("#leaderboard th[data-key]").forEach(th => {
    th.classList.toggle("sorted", th.dataset.key === state.sortKey);
  });
}

function renderScatter() {
  const svg = document.getElementById("scatter-svg");
  svg.innerHTML = "";
  const W = 600, H = 370, M = { t: 22, r: 24, b: 46, l: 58 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b;

  const yKey = state.scatterY === "pcs" ? "dyn_pcs" : state.scatterY;
  const yTitles = {
    dyn_pcs: "Unified PCS (0–100)",
    sign: "Sign Agreement",
    smooth: "Smoothness",
    sel: "Unlinked Selectivity",
    eq_fid: "Exact-Law Fidelity",
    conf_trap: "Conf. Trap Sign",
  };
  document.getElementById("scatter-title").textContent = `Held-out R² vs. ${yTitles[yKey]}`;
  document.getElementById("pcs-sandbox").style.display = state.scatterY === "pcs" ? "block" : "none";

  const rows = visibleModels();
  const xMin = 0.40, xMax = 0.61;
  const yVals = rows.map(r => r[yKey]);
  const rawMin = Math.min(...yVals), rawMax = Math.max(...yVals);
  const padY = Math.max((rawMax - rawMin) * 0.16, yKey === "dyn_pcs" ? 1.0 : 0.03);
  const yMin = yKey === "dyn_pcs" ? Math.max(0, Math.floor(rawMin - padY)) : Math.max(0, rawMin - padY);
  const yMax = yKey === "dyn_pcs" ? Math.min(100.5, rawMax + padY) : Math.min(1.04, rawMax + padY);

  const sx = x => M.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = y => M.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

  // Grid & axes
  for (let i = 0; i <= 4; i++) {
    const xv = xMin + (i / 4) * (xMax - xMin);
    const xx = sx(xv);
    svg.appendChild(el("line", { x1: xx, y1: M.t, x2: xx, y2: M.t + ph, stroke: "#e2e8f0", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: xx, y: M.t + ph + 18, "text-anchor": "middle", fill: "#5b667a", "font-size": 11 }, xv.toFixed(2)));
  }
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    const yy = sy(yv);
    svg.appendChild(el("line", { x1: M.l, y1: yy, x2: M.l + pw, y2: yy, stroke: "#e2e8f0", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: M.l - 8, y: yy + 4, "text-anchor": "end", fill: "#5b667a", "font-size": 11 }, yKey === "dyn_pcs" ? yv.toFixed(0) : yv.toFixed(2)));
  }
  svg.appendChild(el("line", { x1: M.l, y1: M.t + ph, x2: M.l + pw, y2: M.t + ph, stroke: "#1b2433", "stroke-width": 1.3 }));
  svg.appendChild(el("line", { x1: M.l, y1: M.t, x2: M.l, y2: M.t + ph, stroke: "#1b2433", "stroke-width": 1.3 }));
  svg.appendChild(el("text", { x: M.l + pw / 2, y: H - 6, "text-anchor": "middle", fill: "#1b2433", "font-size": 12, "font-weight": 600 }, "Held-out Predictive Accuracy (18-Family Mean R²)"));
  svg.appendChild(el("text", { x: 16, y: M.t + ph / 2, "text-anchor": "middle", fill: "#1b2433", "font-size": 12, "font-weight": 600, transform: `rotate(-90 16 ${M.t + ph / 2})` }, yTitles[yKey]));

  rows.forEach(r => {
    const cx = sx(r.r2), cy = sy(r[yKey]);
    const isSel = state.selectedModel === r.id;
    const dim = state.selectedModel && !isSel ? 0.35 : 1;
    const g = el("g", { style: `cursor:pointer;opacity:${dim}` });
    if (r.shape === "circle") {
      g.appendChild(el("circle", { cx, cy, r: isSel ? 9 : 7, fill: r.color, stroke: "#1b2433", "stroke-width": isSel ? 2.2 : 1.2 }));
    } else if (r.shape === "square") {
      const s = isSel ? 15 : 12;
      g.appendChild(el("rect", { x: cx - s / 2, y: cy - s / 2, width: s, height: s, rx: 2, fill: r.color, stroke: "#1b2433", "stroke-width": isSel ? 2.2 : 1.2 }));
    } else {
      const s = isSel ? 10 : 8;
      g.appendChild(el("polygon", { points: `${cx},${cy - s} ${cx - s * 0.9},${cy + s * 0.75} ${cx + s * 0.9},${cy + s * 0.75}`, fill: r.color, stroke: "#1b2433", "stroke-width": isSel ? 2.2 : 1.2 }));
    }
    const anchor = r.r2 > 0.56 ? "end" : "start";
    const dx = r.r2 > 0.56 ? -10 : 10;
    g.appendChild(el("text", { x: cx + dx, y: cy + 4, "text-anchor": anchor, fill: "#1b2433", "font-size": 11, "font-weight": isSel || r.group === "Foundation Models" ? 700 : 500 }, r.label));

    g.addEventListener("mousemove", evt => {
      showTooltip(evt, `<strong>${r.label}</strong> (${r.type})<br/>PCS: <b>${r.dyn_pcs.toFixed(1)}</b> · R²: <b>${r.r2.toFixed(3)}</b><br/>Sign: ${r.sign.toFixed(3)} · Smooth: ${r.smooth.toFixed(3)} · Sel: ${r.sel.toFixed(3)}<br/>Eq. Fid: ${r.eq_fid.toFixed(3)} · Conf. Trap: ${r.conf_trap.toFixed(3)}`);
    });
    g.addEventListener("mouseleave", hideTooltip);
    g.addEventListener("click", () => {
      state.selectedModel = state.selectedModel === r.id ? null : r.id;
      renderLeaderboard();
      renderScatter();
    });
    svg.appendChild(g);
  });
}

function renderCurveControls() {
  const tWrap = document.getElementById("curve-task-pills");
  tWrap.innerHTML = state.data.curves.map(c => {
    const active = c.id === state.curveTaskId;
    const cls = active ? (c.bucket === "Confounded Trap" ? "pill trap-active" : "pill active") : "pill";
    return `<button class="${cls}" data-cid="${c.id}">${c.title}</button>`;
  }).join("");
  tWrap.querySelectorAll("button").forEach(b => {
    b.addEventListener("click", () => { state.curveTaskId = b.dataset.cid; renderCurveControls(); renderCurvePlot(); });
  });

  const mWrap = document.getElementById("curve-model-pills");
  mWrap.innerHTML = state.data.models.map(m => {
    const active = state.activeModels.has(m.id);
    const style = active ? `background:${m.color};color:#fff;border-color:${m.color}` : "";
    return `<button class="pill model-pill" style="${style}" data-mid="${m.id}"><span class="swatch" style="background:${active ? "#fff" : m.color}"></span>${m.label}</button>`;
  }).join("");
  mWrap.querySelectorAll("button").forEach(b => {
    b.addEventListener("click", () => {
      const id = b.dataset.mid;
      if (state.activeModels.has(id) && state.activeModels.size > 1) state.activeModels.delete(id);
      else state.activeModels.add(id);
      renderCurveControls();
      renderCurvePlot();
    });
  });
}

function renderCurvePlot() {
  const c = state.data.curves.find(x => x.id === state.curveTaskId);
  const svg = document.getElementById("curve-svg");
  svg.innerHTML = "";
  const W = 880, H = 410, M = { t: 28, r: 28, b: 48, l: 64 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b;

  const xMin = c.grid[0], xMax = c.grid[c.grid.length - 1];
  const [yMin, yMax] = c.yRange;
  const sx = x => M.l + ((x - xMin) / (xMax - xMin || 1)) * pw;
  const sy = y => M.t + ph - ((y - yMin) / (yMax - yMin || 1)) * ph;

  // Biological ground-truth corridor
  if (state.showCorridor) {
    if (c.corridor.type === "linear_band") {
      const ptsTop = c.grid.map(x => `${sx(x)},${sy(c.corridor.hi_slope * x)}`);
      const ptsBot = [...c.grid].reverse().map(x => `${sx(x)},${sy(c.corridor.lo_slope * x)}`);
      svg.appendChild(el("polygon", { points: ptsTop.concat(ptsBot).join(" "), fill: "#059669", opacity: 0.14 }));
    } else {
      const y1 = sy(Math.min(yMax, c.corridor.max)), y2 = sy(Math.max(yMin, c.corridor.min));
      svg.appendChild(el("rect", { x: M.l, y: y1, width: pw, height: Math.max(0, y2 - y1), fill: "#059669", opacity: 0.13 }));
    }
  }

  // Grid lines
  for (let i = 0; i <= 5; i++) {
    const yv = yMin + (i / 5) * (yMax - yMin);
    const yy = sy(yv);
    svg.appendChild(el("line", { x1: M.l, y1: yy, x2: M.l + pw, y2: yy, stroke: "#e2e8f0", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: M.l - 8, y: yy + 4, "text-anchor": "end", fill: "#5b667a", "font-size": 11 }, yv.toFixed(1)));
  }
  c.grid.forEach((xv, idx) => {
    if (c.grid.length <= 4 || idx % 2 === 0 || idx === c.grid.length - 1) {
      const xx = sx(xv);
      svg.appendChild(el("line", { x1: xx, y1: M.t, x2: xx, y2: M.t + ph, stroke: "#f1f5f9", "stroke-width": 1 }));
      svg.appendChild(el("text", { x: xx, y: M.t + ph + 18, "text-anchor": "middle", fill: "#5b667a", "font-size": 11 }, c.grid.length === 2 ? (xv === 0 ? "Off (0)" : "On (1)") : xv.toFixed(1)));
    }
  });
  if (yMin < 0 && yMax > 0) {
    svg.appendChild(el("line", { x1: M.l, y1: sy(0), x2: M.l + pw, y2: sy(0), stroke: "#64748b", "stroke-dasharray": "4 4", "stroke-width": 1.1 }));
  }

  // Curves
  const activeList = state.data.models.filter(m => state.activeModels.has(m.id));
  if (state.showIce) {
    activeList.forEach(m => {
      const mc = c.models[m.id];
      mc.ice.forEach(row => {
        const d = row.map((y, i) => `${i === 0 ? "M" : "L"}${sx(c.grid[i]).toFixed(1)},${sy(Math.max(yMin, Math.min(yMax, y))).toFixed(1)}`).join(" ");
        svg.appendChild(el("path", { d, fill: "none", stroke: m.color, "stroke-width": 0.9, opacity: 0.16 }));
      });
    });
  }
  activeList.forEach(m => {
    const mc = c.models[m.id];
    const d = mc.pdp.map((y, i) => `${i === 0 ? "M" : "L"}${sx(c.grid[i]).toFixed(1)},${sy(Math.max(yMin, Math.min(yMax, y))).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d, fill: "none", stroke: m.color, "stroke-width": 3, "stroke-dasharray": m.id === "xgb_mono" ? "7 4" : "" }));
    if (c.grid.length === 2) {
      c.grid.forEach((gx, i) => svg.appendChild(el("circle", { cx: sx(gx), cy: sy(mc.pdp[i]), r: 4.5, fill: m.color, stroke: "#fff", "stroke-width": 1.2 })));
    }
  });

  // Axes
  svg.appendChild(el("line", { x1: M.l, y1: M.t + ph, x2: M.l + pw, y2: M.t + ph, stroke: "#1b2433", "stroke-width": 1.3 }));
  svg.appendChild(el("line", { x1: M.l, y1: M.t, x2: M.l, y2: M.t + ph, stroke: "#1b2433", "stroke-width": 1.3 }));
  svg.appendChild(el("text", { x: M.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "#1b2433", "font-size": 12.5, "font-weight": 600 }, c.xLabel));
  svg.appendChild(el("text", { x: 18, y: M.t + ph / 2, "text-anchor": "middle", fill: "#1b2433", "font-size": 12.5, "font-weight": 600, transform: `rotate(-90 18 ${M.t + ph / 2})` }, c.yLabel));

  // Crosshair hover
  const vline = el("line", { x1: 0, y1: M.t, x2: 0, y2: M.t + ph, stroke: "#94a3b8", "stroke-dasharray": "3 3", "stroke-width": 1.2, visibility: "hidden" });
  svg.appendChild(vline);
  const overlay = el("rect", { x: M.l, y: M.t, width: pw, height: ph, fill: "transparent", style: "cursor:crosshair" });
  overlay.addEventListener("mousemove", evt => {
    const rect = svg.getBoundingClientRect();
    const px = ((evt.clientX - rect.left) / rect.width) * W;
    let bestIdx = 0, bestDist = Infinity;
    c.grid.forEach((gx, i) => { const d = Math.abs(sx(gx) - px); if (d < bestDist) { bestDist = d; bestIdx = i; } });
    const xPos = sx(c.grid[bestIdx]);
    vline.setAttribute("x1", xPos); vline.setAttribute("x2", xPos); vline.setAttribute("visibility", "visible");
    const lines = activeList.map(m => `<span style="color:${m.color}">●</span> <b>${m.label}</b>: ${c.models[m.id].pdp[bestIdx].toFixed(2)}`).join("<br/>");
    showTooltip(evt, `<strong>${c.xLabel}: ${c.grid[bestIdx]}</strong><br/>${lines}`);
  });
  overlay.addEventListener("mouseleave", () => { vline.setAttribute("visibility", "hidden"); hideTooltip(); });
  svg.appendChild(overlay);

  // Verdict card
  const chips = activeList.map(m => {
    const mc = c.models[m.id];
    return `<span class="chip"><span class="swatch" style="background:${m.color}"></span><strong>${m.label}</strong> R² ${mc.r2.toFixed(2)} · Sign ${mc.sign.toFixed(2)} · MV ${(100 * mc.mv).toFixed(0)}%</span>`;
  }).join("");
  document.getElementById("curve-verdict").innerHTML = `<p><strong>${c.corridor.label}:</strong> ${c.biology}</p><div class="stat-chips">${chips}</div>`;
}

function hmColor(val, metric) {
  if (val === null || val === undefined) return "background:#f1f5f9;color:#94a3b8;";
  if (metric === "r2") {
    const t = Math.max(0, Math.min(1, val));
    return `background:rgba(43,92,168,${0.12 + 0.45 * t});color:${t > 0.65 ? "#0f172a" : "#1b2433"};`;
  }
  const t = Math.max(0, Math.min(1, val));
  if (t >= 0.9) return `background:rgba(5,150,105,${0.18 + 0.3 * (t - 0.9) * 10});color:#065f46;`;
  if (t >= 0.5) return `background:rgba(217,151,28,${0.14 + 0.25 * (1 - t)});color:#92400e;`;
  return `background:rgba(212,72,59,${0.22 + 0.35 * (0.5 - t)});color:#991b1b;`;
}

function renderHeatmap() {
  const models = state.data.models;
  const thead = document.getElementById("hm-head");
  thead.innerHTML = `<tr><th>Task</th><th>Group</th>${models.map(m => `<th style="text-align:center">${m.label}</th>`).join("")}</tr>`;

  const q = state.taskSearch.trim().toLowerCase();
  const tasks = state.data.tasks.filter(t => {
    if (state.bucketFilter !== "All" && t.bucket !== state.bucketFilter) return false;
    if (q && !`${t.id} ${t.domain} ${t.family}`.toLowerCase().includes(q)) return false;
    return true;
  });

  const tbody = document.getElementById("hm-body");
  tbody.innerHTML = tasks.map(t => {
    const bCls = t.bucket === "Identifiable" ? "b-ident" : "b-trap";
    const cells = models.map(m => {
      const v = t.models[m.id][state.hmMetric];
      return `<td class="hm-cell" style="${hmColor(v, state.hmMetric)}" title="${t.id} · ${m.label}: ${v === null ? "N/A" : v.toFixed(3)}">${v === null ? "—" : v.toFixed(2)}</td>`;
    }).join("");
    return `<tr data-tid="${t.id}"><td><strong>${t.id}</strong><span class="model-sub" style="display:block;font-size:0.72rem;color:#5b667a">${t.domain} · ${t.n_rows} rows</span></td><td><span class="badge-bucket ${bCls}">${t.bucket === "Identifiable" ? "Identifiable" : "Confounded"}</span></td>${cells}</tr>`;
  }).join("");

  tbody.querySelectorAll("tr").forEach(tr => {
    tr.addEventListener("click", () => {
      const t = state.data.tasks.find(x => x.id === tr.dataset.tid);
      document.getElementById("task-inspector").innerHTML = `<strong>${t.id}</strong> (${t.domain}, family: <code>${t.family}</code>) · <strong>${t.n_rows}</strong> rows / <strong>${t.n_groups}</strong> groups · Group: <strong>${t.bucket}</strong> · Causal probes: <code>${t.probes.join(", ")}</code>`;
    });
  });
}

const SIM_SPECS = [
  {
    id: "diabetes_glucose_h60",
    title: "T1D Insulin Bolus -> CGM",
    sub: "Baseline 160 mg/dL · 60-min horizon",
    badge: "Confounded Trap",
    badgeCls: "b-trap",
    label: "Insulin Bolus",
    unit: "U",
    min: 0.0, max: 4.0, step: 0.1, dec: 1,
    models: ["tabpfn4_api", "tabpfn3_local", "xgb_tuned", "xgb_mono"],
    physFn: x => 160 - 9 * x,
    physRange: x => [160 - 12 * x, 160 - 6 * x],
    baseline: 160,
    yLabel: "Predicted CGM (mg/dL)",
    fmtVal: v => `${v.toFixed(1)} mg/dL`,
    verdict: (delta) => {
      if (delta > 0.2) return { txt: "Inverted ↑", cls: "fail" };
      if (delta < -0.2) return { txt: "Drops ↓", cls: "ok" };
      return { txt: "Flat", cls: "flat" };
    },
  },
  {
    id: "cycling_power_vo2",
    title: "Cycling Power -> VO2",
    sub: "Resting baseline 0.35 L/min",
    badge: "Identifiable · Overfitting",
    badgeCls: "b-ident",
    label: "Cycling Power",
    unit: "W",
    min: 0, max: 275, step: 1, dec: 0,
    models: ["tabpfn4_api", "tabpfn3_local", "xgb_tuned", "xgb_mono"],
    physFn: x => 0.35 + 0.0075 * x,
    physRange: x => [0.35 + 0.0055 * x, 0.35 + 0.0095 * x],
    baseline: 0.35,
    yLabel: "Predicted VO2 (L/min)",
    fmtVal: v => `${v.toFixed(2)} L/min`,
    verdict: (_delta, slope) => {
      if (slope < -0.0005) return { txt: "Dips backwards!", cls: "fail" };
      return { txt: "Monotonic ↑", cls: "ok" };
    },
  },
  {
    id: "grb7_bystander",
    title: "Passenger GRB7 CN -> ERBB2",
    sub: "Co-amplified null control (true = 0)",
    badge: "Identifiable · Null Control",
    badgeCls: "b-ident",
    label: "GRB7 Copy Number",
    unit: "x",
    min: 0.7, max: 11.5, step: 0.1, dec: 1,
    models: ["xgb_mono", "xgb_tuned", "tabpfn3_local", "dowhy_gcm"],
    physFn: () => 0.0,
    physRange: () => [-0.18, 0.18],
    baseline: 0.0,
    yLabel: "Delta ERBB2 mRNA",
    fmtVal: v => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`,
    verdict: (delta) => {
      if (Math.abs(delta) > 0.18) return { txt: "Leaks slope!", cls: "fail" };
      return { txt: "Clean ~0 ✓", cls: "ok" };
    },
  },
];

function interpCurve(grid, pdp, x) {
  if (x <= grid[0]) return { y: pdp[0], slope: (pdp[1] - pdp[0]) / (grid[1] - grid[0] || 1) };
  if (x >= grid[grid.length - 1]) {
    const n = grid.length;
    return { y: pdp[n - 1], slope: (pdp[n - 1] - pdp[n - 2]) / (grid[n - 1] - grid[n - 2] || 1) };
  }
  for (let i = 0; i < grid.length - 1; i++) {
    if (x >= grid[i] && x <= grid[i + 1]) {
      const span = grid[i + 1] - grid[i] || 1;
      const t = (x - grid[i]) / span;
      return { y: pdp[i] + t * (pdp[i + 1] - pdp[i]), slope: (pdp[i + 1] - pdp[i]) / span };
    }
  }
  return { y: pdp[0], slope: 0 };
}

function renderSimulators() {
  const wrap = document.getElementById("sim-grid");
  wrap.innerHTML = SIM_SPECS.map(s => `
    <div class="sim-card" id="sim-card-${s.id}">
      <div class="sim-head">
        <div><h3>${s.title}</h3><p class="sim-sub">${s.sub}</p></div>
        <span class="badge-bucket ${s.badgeCls}">${s.badge}</span>
      </div>
      <div class="sim-slider-bar">
        <div class="sim-slider-top">
          <span>${s.label}: <strong class="sim-dose-val" id="sim-val-${s.id}"></strong></span>
          <button class="sim-play" id="sim-play-${s.id}">Play ▶</button>
        </div>
        <input type="range" id="sim-in-${s.id}" min="${s.min}" max="${s.max}" step="${s.step}" value="${state.simValues[s.id]}" />
      </div>
      <div class="svg-wrap"><svg id="sim-svg-${s.id}" viewBox="0 0 320 155" role="img" aria-label="${s.title}"></svg></div>
      <div class="sim-rows" id="sim-rows-${s.id}"></div>
    </div>
  `).join("");

  SIM_SPECS.forEach(s => {
    const inp = document.getElementById(`sim-in-${s.id}`);
    const playBtn = document.getElementById(`sim-play-${s.id}`);
    inp.addEventListener("input", () => {
      state.simValues[s.id] = +inp.value;
      updateSimulatorCard(s);
    });
    playBtn.addEventListener("click", () => {
      if (state.simTimers[s.id]) {
        clearInterval(state.simTimers[s.id]);
        delete state.simTimers[s.id];
        playBtn.textContent = "Play ▶";
        return;
      }
      if (state.simValues[s.id] >= s.max - s.step) state.simValues[s.id] = s.min;
      playBtn.textContent = "Pause ❚❚";
      state.simTimers[s.id] = setInterval(() => {
        let next = +(state.simValues[s.id] + (s.max - s.min) / 40).toFixed(s.dec + 1);
        if (next >= s.max) {
          next = s.max;
          clearInterval(state.simTimers[s.id]);
          delete state.simTimers[s.id];
          playBtn.textContent = "Play ▶";
        }
        state.simValues[s.id] = next;
        inp.value = next;
        updateSimulatorCard(s);
      }, 60);
    });
    updateSimulatorCard(s);
  });
}

function updateSimulatorCard(s) {
  const c = state.data.curves.find(x => x.id === s.id);
  const x = state.simValues[s.id];
  document.getElementById(`sim-val-${s.id}`).textContent = `${x.toFixed(s.dec)} ${s.unit}`;

  const svg = document.getElementById(`sim-svg-${s.id}`);
  svg.innerHTML = "";
  const W = 320, H = 155, M = { t: 10, r: 14, b: 24, l: 42 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b;
  const xMin = c.grid[0], xMax = c.grid[c.grid.length - 1];

  const allY = [];
  c.grid.forEach(gx => { const [lo, hi] = s.physRange(gx); allY.push(lo, hi); });
  s.models.forEach(mid => c.models[mid].pdp.forEach(dy => allY.push(s.baseline + dy)));
  const yMin = Math.min(...allY), yMax = Math.max(...allY);
  const padY = (yMax - yMin) * 0.1 || 0.2;
  const yLo = yMin - padY, yHi = yMax + padY;
  const sx = xv => M.l + ((xv - xMin) / (xMax - xMin || 1)) * pw;
  const sy = yv => M.t + ph - ((yv - yLo) / (yHi - yLo || 1)) * ph;

  // Plausible corridor
  const topPts = c.grid.map(gx => `${sx(gx).toFixed(1)},${sy(s.physRange(gx)[1]).toFixed(1)}`);
  const botPts = [...c.grid].reverse().map(gx => `${sx(gx).toFixed(1)},${sy(s.physRange(gx)[0]).toFixed(1)}`);
  svg.appendChild(el("polygon", { points: topPts.concat(botPts).join(" "), fill: "#059669", opacity: 0.18 }));
  const physD = c.grid.map((gx, i) => `${i === 0 ? "M" : "L"}${sx(gx).toFixed(1)},${sy(s.physFn(gx)).toFixed(1)}`).join(" ");
  svg.appendChild(el("path", { d: physD, fill: "none", stroke: "#059669", "stroke-width": 2, "stroke-dasharray": "4 3" }));

  // Baseline line & axis labels
  svg.appendChild(el("line", { x1: M.l, y1: sy(s.baseline), x2: M.l + pw, y2: sy(s.baseline), stroke: "#cbd5e1", "stroke-dasharray": "3 3", "stroke-width": 1 }));
  svg.appendChild(el("text", { x: M.l - 5, y: M.t + 8, "text-anchor": "end", fill: "#5b667a", "font-size": 9.5 }, yHi.toFixed(s.dec === 0 ? 1 : 0)));
  svg.appendChild(el("text", { x: M.l - 5, y: M.t + ph, "text-anchor": "end", fill: "#5b667a", "font-size": 9.5 }, yLo.toFixed(s.dec === 0 ? 1 : 0)));
  svg.appendChild(el("text", { x: M.l, y: H - 6, "text-anchor": "start", fill: "#5b667a", "font-size": 9.5 }, `${xMin.toFixed(s.dec)}${s.unit}`));
  svg.appendChild(el("text", { x: M.l + pw, y: H - 6, "text-anchor": "end", fill: "#5b667a", "font-size": 9.5 }, `${xMax.toFixed(s.dec)}${s.unit}`));

  // Model lines
  s.models.forEach(mid => {
    const m = state.data.models.find(mm => mm.id === mid);
    const d = c.models[mid].pdp.map((dy, i) => `${i === 0 ? "M" : "L"}${sx(c.grid[i]).toFixed(1)},${sy(s.baseline + dy).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d, fill: "none", stroke: m.color, "stroke-width": 2.2, "stroke-dasharray": mid === "xgb_mono" ? "5 3" : "" }));
  });

  // Live vertical cursor & dots
  const xCur = sx(Math.max(xMin, Math.min(xMax, x)));
  svg.appendChild(el("line", { x1: xCur, y1: M.t, x2: xCur, y2: M.t + ph, stroke: "#1b2433", "stroke-width": 1.3, "stroke-dasharray": "3 2" }));
  svg.appendChild(el("circle", { cx: xCur, cy: sy(s.physFn(x)), r: 4, fill: "#059669", stroke: "#fff", "stroke-width": 1.2 }));

  const rowHtml = [
    `<div class="sim-row phys"><span class="sim-row-left"><span class="swatch" style="background:#059669"></span>Plausible Physiology</span><span class="sim-row-right">${s.fmtVal(s.physFn(x))}<span class="sim-badge ok">Ground Truth</span></span></div>`
  ];
  s.models.forEach(mid => {
    const m = state.data.models.find(mm => mm.id === mid);
    const { y: dy, slope } = interpCurve(c.grid, c.models[mid].pdp, x);
    const pred = s.baseline + dy;
    svg.appendChild(el("circle", { cx: xCur, cy: sy(pred), r: 4, fill: m.color, stroke: "#fff", "stroke-width": 1.2 }));
    const v = s.verdict(dy, slope);
    rowHtml.push(`<div class="sim-row"><span class="sim-row-left"><span class="swatch" style="background:${m.color}"></span>${m.label}</span><span class="sim-row-right">${s.fmtVal(pred)}<span class="sim-badge ${v.cls}">${v.txt}</span></span></div>`);
  });
  svg.appendChild(el("line", { x1: M.l, y1: M.t + ph, x2: M.l + pw, y2: M.t + ph, stroke: "#1b2433", "stroke-width": 1.1 }));
  svg.appendChild(el("line", { x1: M.l, y1: M.t, x2: M.l, y2: M.t + ph, stroke: "#1b2433", "stroke-width": 1.1 }));
  document.getElementById(`sim-rows-${s.id}`).innerHTML = rowHtml.join("");
}

document.addEventListener("DOMContentLoaded", async () => {
  const resp = await fetch("data/explorer_data.json");
  state.data = await resp.json();

  renderSimulators();
  renderLeaderboard();
  renderScatter();
  renderCurveControls();
  renderCurvePlot();
  renderHeatmap();

  // Figure 1 initial caption
  document.getElementById("fig-cap").textContent = FIGURES.fig1.cap;

  // Group filter pills
  document.querySelectorAll("#group-pills .pill").forEach(btn => {
    btn.addEventListener("click", () => {
      state.activeGroup = btn.dataset.group;
      document.querySelectorAll("#group-pills .pill").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderLeaderboard();
      renderScatter();
    });
  });

  // Table sort
  document.querySelectorAll("#leaderboard th[data-key]").forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.key;
      if (state.sortKey === k) state.sortAsc = !state.sortAsc;
      else { state.sortKey = k; state.sortAsc = false; }
      renderLeaderboard();
    });
  });

  // Scatter Y selector
  document.getElementById("scatter-y").addEventListener("change", e => {
    state.scatterY = e.target.value;
    renderScatter();
  });

  // PCS weight sliders
  const syncSliders = () => {
    const s1 = +document.getElementById("w-sign").value;
    const s2 = +document.getElementById("w-smooth").value;
    const s3 = +document.getElementById("w-sel").value;
    const tot = s1 + s2 + s3 || 1;
    state.weights = { sign: s1, smooth: s2, sel: s3 };
    document.getElementById("w-sign-val").textContent = `${Math.round((100 * s1) / tot)}%`;
    document.getElementById("w-smooth-val").textContent = `${Math.round((100 * s2) / tot)}%`;
    document.getElementById("w-sel-val").textContent = `${Math.round((100 * s3) / tot)}%`;
    renderLeaderboard();
    renderScatter();
  };
  ["w-sign", "w-smooth", "w-sel"].forEach(id => document.getElementById(id).addEventListener("input", syncSliders));
  document.getElementById("reset-weights").addEventListener("click", () => {
    ["w-sign", "w-smooth", "w-sel"].forEach(id => document.getElementById(id).value = 33);
    syncSliders();
  });

  // Curve presets & toggles
  document.querySelectorAll(".preset-btns button").forEach(btn => {
    btn.addEventListener("click", () => {
      if (btn.dataset.preset === "paper") state.activeModels = new Set(["tabpfn4_api", "tabpfn3_local", "xgb_tuned", "xgb_mono"]);
      else if (btn.dataset.preset === "fms") state.activeModels = new Set(state.data.models.filter(m => m.group === "Foundation Models").map(m => m.id));
      else state.activeModels = new Set(state.data.models.map(m => m.id));
      renderCurveControls();
      renderCurvePlot();
    });
  });
  document.getElementById("toggle-ice").addEventListener("change", e => { state.showIce = e.target.checked; renderCurvePlot(); });
  document.getElementById("toggle-corridor").addEventListener("change", e => { state.showCorridor = e.target.checked; renderCurvePlot(); });

  // Heatmap controls
  document.querySelectorAll("#bucket-pills .pill").forEach(btn => {
    btn.addEventListener("click", () => {
      state.bucketFilter = btn.dataset.bucket;
      document.querySelectorAll("#bucket-pills .pill").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderHeatmap();
    });
  });
  document.querySelectorAll("#heatmap-metric-pills .pill").forEach(btn => {
    btn.addEventListener("click", () => {
      state.hmMetric = btn.dataset.hm;
      document.querySelectorAll("#heatmap-metric-pills .pill").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderHeatmap();
    });
  });
  document.getElementById("task-search").addEventListener("input", e => { state.taskSearch = e.target.value; renderHeatmap(); });

  // Figure gallery & lightbox
  document.querySelectorAll("#fig-tabs .pill").forEach(btn => {
    btn.addEventListener("click", () => {
      const f = FIGURES[btn.dataset.fig];
      document.getElementById("fig-img").src = f.src;
      document.getElementById("fig-cap").textContent = f.cap;
      document.querySelectorAll("#fig-tabs .pill").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });
  const lb = document.getElementById("lightbox");
  document.getElementById("fig-img").addEventListener("click", () => {
    document.getElementById("lb-img").src = document.getElementById("fig-img").src;
    document.getElementById("lb-cap").textContent = document.getElementById("fig-cap").textContent;
    lb.classList.remove("hidden");
  });
  document.getElementById("lb-close").addEventListener("click", () => lb.classList.add("hidden"));
  lb.addEventListener("click", e => { if (e.target === lb) lb.classList.add("hidden"); });
  document.addEventListener("keydown", e => { if (e.key === "Escape") lb.classList.add("hidden"); });

  // CSV download & Copy buttons
  document.getElementById("dl-csv").addEventListener("click", () => {
    const cols = ["id", "label", "group", "type", "pcs", "pcs_sd", "r2", "r2_sd", "sign", "smooth", "sel", "eq_fid", "conf_trap"];
    const lines = [cols.join(","), ...state.data.models.map(r => cols.map(c => JSON.stringify(r[c])).join(","))];
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
    a.download = "clever_hans_biomedical_bench_leaderboard.csv";
    a.click();
  });
  document.querySelectorAll(".copy-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      navigator.clipboard.writeText(btn.closest(".code-card").querySelector("pre").innerText);
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => btn.textContent = orig, 1400);
    });
  });
});
