"use strict";

let analytics = null;

function $(id) {
  return document.getElementById(id);
}

function fmtCurrency(val) {
  return "$" + Number(val).toLocaleString(undefined, { maximumFractionDigits: 0 });
}

function fmtPct(val, decimals = 1) {
  return (Number(val) * 100).toFixed(decimals) + "%";
}

function showError(msg) {
  const banner = $("error-banner");
  banner.textContent = msg;
  banner.classList.remove("hidden");
}

function clearError() {
  $("error-banner").classList.add("hidden");
}

function renderTable(tableId, rows, columns) {
  const table = $(tableId);
  if (!table || !rows || !rows.length) return;
  const cols = columns || Object.keys(rows[0]).map((k) => ({ key: k, label: k }));
  const thead = `<thead><tr>${cols.map((c) => `<th>${c.label}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows
    .map(
      (r) =>
        `<tr>${cols
          .map((c) => {
            const raw = r[c.key];
            const val = c.fmt ? c.fmt(raw, r) : raw ?? "—";
            return `<td>${val}</td>`;
          })
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
  table.innerHTML = thead + tbody;
}

function setupNavigation() {
  const navItems = document.querySelectorAll(".nav-item");
  const panels = document.querySelectorAll(".panel");
  const sidebar = $("sidebar");

  navItems.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.section;
      navItems.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`sec-${target}`).classList.add("active");
      sidebar.classList.remove("open");
      window.dispatchEvent(new Event("resize"));
    });
  });

  $("menu-toggle").addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });
}

function renderOverview() {
  const ov = analytics.eda.overview;
  const mod = analytics.modeling.comparison.find((m) => m.model === analytics.project.model_name) || {};
  const thresh = analytics.project.selected_threshold;

  $("model-badge").textContent = `${analytics.project.model_name} | Threshold ${thresh}`;

  const kpis = [
    { label: "Total Customers", value: ov.total_customers.toLocaleString(), delta: "IBM Telco Benchmark" },
    { label: "Observed Churn Rate", value: fmtPct(ov.churn_rate, 2), delta: `${ov.churned_customers.toLocaleString()} churned` },
    { label: "Monthly Revenue at Risk", value: fmtCurrency(ov.churned_mrr), delta: `${fmtPct(ov.pct_mrr_lost, 1)} of total MRR` },
    { label: `Test ROC-AUC (${analytics.project.model_name})`, value: (mod.test_roc_auc || 0).toFixed(4), delta: `PR-AUC ${(mod.test_pr_auc || 0).toFixed(4)}` },
    { label: "Validated Threshold", value: Number(thresh).toFixed(3), delta: `Recall ${fmtPct(mod.test_recall || 0)} | F1 ${(mod.test_f1 || 0).toFixed(3)}` },
  ];

  $("overview-kpis").innerHTML = kpis
    .map(
      (k) => `<div class="kpi-card"><span class="label">${k.label}</span><span class="value">${k.value}</span><span class="delta">${k.delta}</span></div>`
    )
    .join("");

  const contracts = analytics.eda.categorical_breakdowns.Contract;
  Plotly.newPlot(
    "chart-overview-contract",
    [
      {
        x: contracts.map((d) => d.Contract),
        y: contracts.map((d) => d.churn_rate_pct),
        type: "bar",
        text: contracts.map((d) => `${d.churn_rate_pct}%`),
        textposition: "outside",
        marker: { color: ["#dc2626", "#f59e0b", "#16a34a"] },
      },
    ],
    { margin: { t: 20, b: 40, l: 45, r: 15 }, yaxis: { title: "Churn Rate (%)", range: [0, 52] } },
    { responsive: true }
  );

  const segs = analytics.segmentation.profiles;
  Plotly.newPlot(
    "chart-overview-segments",
    [
      {
        x: segs.map((s) => s.avg_tenure),
        y: segs.map((s) => s.avg_monthly_charges),
        mode: "markers+text",
        text: segs.map((s) => `${s.segment_name}<br>(${fmtPct(s.churn_rate, 1)} churn)`),
        textposition: "top center",
        marker: {
          size: segs.map((s) => Math.sqrt(s.customer_count) * 1.15),
          color: segs.map((s) => s.churn_rate * 100),
          colorscale: "RdYlGn",
          reversescale: true,
          showscale: true,
          colorbar: { title: "Churn %" },
        },
      },
    ],
    {
      margin: { t: 20, b: 45, l: 55, r: 15 },
      xaxis: { title: "Average Tenure (Months)", range: [5, 70] },
      yaxis: { title: "Avg Monthly Charges ($)", range: [15, 110] },
    },
    { responsive: true }
  );
}

function renderChurnStats() {
  const ov = analytics.eda.overview;
  const cards = [
    { label: "Total MRR", value: fmtCurrency(ov.total_mrr), delta: `Avg ARPU $${ov.avg_arpu}` },
    { label: "Churned ARPU", value: `$${ov.avg_arpu_churned}`, delta: `vs $${ov.avg_arpu_retained} retained` },
    { label: "Median Tenure (Churned)", value: `${ov.median_tenure_churned} mo`, delta: `vs ${ov.median_tenure_retained} mo retained` },
    { label: "Missing TotalCharges", value: ov.missing_total_charges, delta: "All tenure = 0 accounts" },
  ];
  $("stats-kpis").innerHTML = cards
    .map((c) => `<div class="kpi-card"><span class="label">${c.label}</span><span class="value">${c.value}</span><span class="delta">${c.delta}</span></div>`)
    .join("");

  Plotly.newPlot(
    "chart-churn-share",
    [
      {
        x: ["Customer Share (%)", "MRR Share (%)"],
        y: [100 * (1 - ov.churn_rate), 100 * (1 - ov.pct_mrr_lost)],
        name: "Retained",
        type: "bar",
        marker: { color: "#2563eb" },
      },
      {
        x: ["Customer Share (%)", "MRR Share (%)"],
        y: [100 * ov.churn_rate, 100 * ov.pct_mrr_lost],
        name: "Churned",
        type: "bar",
        marker: { color: "#dc2626" },
      },
    ],
    { barmode: "stack", margin: { t: 25, b: 40, l: 45, r: 15 }, yaxis: { title: "Percentage (%)" } },
    { responsive: true }
  );

  const inet = analytics.eda.categorical_breakdowns.InternetService;
  Plotly.newPlot(
    "chart-mrr-internet",
    [
      {
        x: inet.map((d) => d.InternetService),
        y: inet.map((d) => d.churned_mrr),
        type: "bar",
        text: inet.map((d) => fmtCurrency(d.churned_mrr)),
        textposition: "outside",
        marker: { color: "#dc2626" },
      },
    ],
    { margin: { t: 25, b: 40, l: 60, r: 15 }, yaxis: { title: "Churned Monthly Revenue ($)" } },
    { responsive: true }
  );
}

function renderEdaDriver(col) {
  const rows = analytics.eda.categorical_breakdowns[col] || [];
  $("eda-driver-title").textContent = `Churn Rate (%) by ${col}`;
  Plotly.newPlot(
    "chart-eda-driver",
    [
      {
        x: rows.map((r) => r[col]),
        y: rows.map((r) => r.churn_rate_pct),
        type: "bar",
        text: rows.map((r) => `${r.churn_rate_pct}% (n=${r.customers})`),
        textposition: "outside",
        marker: { color: "#2563eb" },
      },
    ],
    { margin: { t: 25, b: 60, l: 45, r: 15 }, yaxis: { title: "Churn Rate (%)", range: [0, 56] } },
    { responsive: true }
  );
}

function renderEDA() {
  renderEdaDriver("Contract");
  $("eda-driver-select").addEventListener("change", (e) => renderEdaDriver(e.target.value));

  const ch = analytics.eda.cohort_heatmap;
  Plotly.newPlot(
    "chart-eda-cohort",
    [
      {
        z: ch.churn_pct_matrix,
        x: ch.contracts,
        y: ch.cohorts,
        type: "heatmap",
        colorscale: "YlOrRd",
        texttemplate: "%{z:.1f}%",
      },
    ],
    { margin: { t: 20, b: 45, l: 65, r: 15 } },
    { responsive: true }
  );

  const th = analytics.eda.histograms.tenure;
  Plotly.newPlot(
    "chart-eda-tenure-hist",
    [
      { x: th.bin_centers, y: th.retained_counts, name: "Retained", type: "bar", marker: { color: "#2563eb", opacity: 0.7 } },
      { x: th.bin_centers, y: th.churned_counts, name: "Churned", type: "bar", marker: { color: "#dc2626", opacity: 0.75 } },
    ],
    { barmode: "overlay", margin: { t: 20, b: 45, l: 50, r: 15 }, xaxis: { title: "Tenure (Months)" }, yaxis: { title: "Customers" } },
    { responsive: true }
  );

  const cm = analytics.eda.correlation_matrix;
  Plotly.newPlot(
    "chart-eda-corr",
    [
      {
        z: cm.values,
        x: cm.labels,
        y: cm.labels,
        type: "heatmap",
        colorscale: "RdBu",
        zmin: -1,
        zmax: 1,
        texttemplate: "%{z:.2f}",
      },
    ],
    { margin: { t: 20, b: 80, l: 100, r: 15 } },
    { responsive: true }
  );
}

function renderStatistics() {
  const tests = analytics.statistics.tests;
  const chi = tests.filter((t) => t.test_family === "Chi-Square Independence").sort((a, b) => a.effect_size - b.effect_size);
  Plotly.newPlot(
    "chart-cramers-v",
    [
      {
        y: chi.map((t) => t.feature_or_hypothesis.split(" vs ")[0]),
        x: chi.map((t) => t.effect_size),
        type: "bar",
        orientation: "h",
        marker: { color: "#2563eb" },
      },
    ],
    { margin: { t: 20, b: 45, l: 130, r: 15 }, xaxis: { title: "Cramér's V" } },
    { responsive: true }
  );

  const vif = analytics.statistics.vif;
  Plotly.newPlot(
    "chart-vif",
    [
      {
        x: vif.map((v) => v.feature),
        y: vif.map((v) => v.vif),
        type: "bar",
        text: vif.map((v) => v.vif.toFixed(2)),
        textposition: "outside",
        marker: { color: vif.map((v) => (v.vif > 5 ? "#d97706" : "#16a34a")) },
      },
    ],
    { margin: { t: 20, b: 45, l: 45, r: 15 }, yaxis: { title: "VIF", range: [0, 11.5] } },
    { responsive: true }
  );

  renderTable("table-stats-tests", tests, [
    { key: "test_family", label: "Test" },
    { key: "feature_or_hypothesis", label: "Hypothesis" },
    { key: "statistic", label: "Statistic" },
    { key: "adj_p_display", label: "Holm Adj. p" },
    { key: "effect_size_metric", label: "Effect Metric" },
    { key: "effect_size", label: "Effect Size" },
    { key: "ci_95", label: "95% CI" },
    { key: "significant_at_0_05", label: "Sig (0.05)" },
  ]);
}

function renderModels() {
  const m = analytics.modeling;
  renderTable("table-model-comparison", m.comparison, [
    { key: "model", label: "Model" },
    { key: "threshold", label: "Threshold" },
    { key: "cv_roc_auc_mean", label: "CV ROC-AUC", fmt: (v, r) => `${v} ± ${r.cv_roc_auc_std}` },
    { key: "cv_pr_auc_mean", label: "CV PR-AUC" },
    { key: "test_roc_auc", label: "Test ROC-AUC" },
    { key: "test_pr_auc", label: "Test PR-AUC" },
    { key: "test_f1", label: "Test F1" },
    { key: "test_recall", label: "Test Recall" },
    { key: "test_precision", label: "Test Precision" },
    { key: "test_brier_score", label: "Test Brier" },
  ]);

  const rocTraces = Object.entries(m.roc_curves).map(([name, d]) => ({
    x: d.fpr,
    y: d.tpr,
    name,
    mode: "lines",
  }));
  rocTraces.push({ x: [0, 1], y: [0, 1], name: "Random", mode: "lines", line: { dash: "dash", color: "#64748b" } });
  Plotly.newPlot(
    "chart-roc",
    rocTraces,
    { margin: { t: 20, b: 45, l: 50, r: 15 }, xaxis: { title: "False Positive Rate" }, yaxis: { title: "True Positive Rate" } },
    { responsive: true }
  );

  const prTraces = Object.entries(m.pr_curves).map(([name, d]) => ({
    x: d.recall,
    y: d.precision,
    name,
    mode: "lines",
  }));
  Plotly.newPlot(
    "chart-pr",
    prTraces,
    { margin: { t: 20, b: 45, l: 50, r: 15 }, xaxis: { title: "Recall" }, yaxis: { title: "Precision" } },
    { responsive: true }
  );

  const sw = m.threshold_sweep;
  Plotly.newPlot(
    "chart-threshold",
    [
      { x: sw.map((r) => r.threshold), y: sw.map((r) => r.f1), name: "OOF F1 Score", yaxis: "y1" },
      { x: sw.map((r) => r.threshold), y: sw.map((r) => r.recall), name: "OOF Recall", yaxis: "y1" },
      { x: sw.map((r) => r.threshold), y: sw.map((r) => r.cost_per_customer), name: "Error Cost / User ($)", yaxis: "y2", line: { dash: "dot" } },
    ],
    {
      margin: { t: 20, b: 45, l: 45, r: 55 },
      xaxis: { title: "Threshold" },
      yaxis: { title: "Score" },
      yaxis2: { title: "Cost ($)", overlaying: "y", side: "right" },
    },
    { responsive: true }
  );

  renderTable("table-bootstrap", m.bootstrap_cis, [
    { key: "metric", label: "Metric" },
    { key: "estimate", label: "Test Estimate" },
    { key: "ci_lower", label: "95% CI Lower" },
    { key: "ci_upper", label: "95% CI Upper" },
    { key: "std", label: "Boot Std" },
  ]);

  renderTable("table-imbalance", m.imbalance_comparison, [
    { key: "model", label: "Model" },
    { key: "strategy", label: "Strategy" },
    { key: "cv_roc_auc", label: "CV ROC-AUC" },
    { key: "cv_pr_auc", label: "CV PR-AUC" },
    { key: "cv_f1", label: "CV F1" },
    { key: "cv_recall", label: "CV Recall" },
    { key: "cv_brier_score", label: "CV Brier" },
  ]);
}

function renderExplainability() {
  const ex = analytics.explainability;
  const topShap = [...ex.top_shap_features].slice(0, 12).reverse();
  Plotly.newPlot(
    "chart-global-shap",
    [
      {
        y: topShap.map((d) => d.feature),
        x: topShap.map((d) => d.mean_abs_shap),
        type: "bar",
        orientation: "h",
        marker: { color: "#2563eb" },
      },
    ],
    { margin: { t: 20, b: 45, l: 170, r: 15 }, xaxis: { title: "Mean |SHAP Value| (Log-Odds)" } },
    { responsive: true }
  );

  const topPerm = [...ex.top_permutation_features].slice(0, 12).reverse();
  Plotly.newPlot(
    "chart-permutation",
    [
      {
        y: topPerm.map((d) => d.feature),
        x: topPerm.map((d) => d.importance_mean),
        type: "bar",
        orientation: "h",
        marker: { color: "#0f766e" },
      },
    ],
    { margin: { t: 20, b: 45, l: 130, r: 15 }, xaxis: { title: "Mean Test ROC-AUC Drop" } },
    { responsive: true }
  );

  renderTable("table-ablation", ex.ablation_results, [
    { key: "ablation_experiment", label: "Experiment" },
    { key: "cv_roc_auc_mean", label: "CV ROC-AUC" },
    { key: "auc_drop_vs_full", label: "AUC Drop vs Full" },
  ]);

  $("example-explanations").innerHTML = (ex.example_explanations || [])
    .map(
      (c) => `
      <div class="alert ${c.predicted_probability >= 0.5 ? "warning" : "success"}">
        <strong>${c.label}</strong> — Predicted Prob: <strong>${fmtPct(c.predicted_probability, 1)}</strong>
        (Contract: ${c.profile.Contract}, Tenure: ${c.profile.tenure}m, Internet: ${c.profile.InternetService}, $${c.profile.MonthlyCharges}/mo)<br/>
        <span class="muted">Top drivers: ${c.top_drivers.slice(0, 3).map((d) => `${d.feature} (${d.shap_value > 0 ? "+" : ""}${d.shap_value})`).join(", ")}</span>
      </div>`
    )
    .join("");
}

function renderSegmentation() {
  const seg = analytics.segmentation;
  const byCluster = {};
  seg.pca_sample.forEach((pt) => {
    if (!byCluster[pt.segment_name]) byCluster[pt.segment_name] = [];
    byCluster[pt.segment_name].push(pt);
  });

  const traces = Object.entries(byCluster).map(([name, pts]) => ({
    x: pts.map((p) => p.pca_1),
    y: pts.map((p) => p.pca_2),
    mode: "markers",
    name,
    marker: { size: 6, opacity: 0.72 },
  }));
  Plotly.newPlot(
    "chart-pca-clusters",
    traces,
    {
      margin: { t: 20, b: 45, l: 45, r: 15 },
      xaxis: { title: `PC1 (${fmtPct(seg.pca_explained_variance[0], 1)})` },
      yaxis: { title: `PC2 (${fmtPct(seg.pca_explained_variance[1], 1)})` },
    },
    { responsive: true }
  );

  const ks = seg.k_selection;
  Plotly.newPlot(
    "chart-kmeans-k",
    [
      { x: ks.map((r) => r.k), y: ks.map((r) => r.inertia), name: "Inertia (Elbow)", yaxis: "y1", mode: "lines+markers" },
      { x: ks.map((r) => r.k), y: ks.map((r) => r.silhouette_score), name: "Silhouette Score", yaxis: "y2", mode: "lines+markers" },
    ],
    {
      margin: { t: 20, b: 45, l: 55, r: 55 },
      xaxis: { title: "Number of Clusters (k)" },
      yaxis: { title: "Inertia" },
      yaxis2: { title: "Silhouette", overlaying: "y", side: "right" },
    },
    { responsive: true }
  );

  renderTable("table-clusters", seg.profiles, [
    { key: "cluster", label: "ID" },
    { key: "segment_name", label: "Segment Name" },
    { key: "customer_count", label: "Customers" },
    { key: "churn_rate", label: "Churn Rate", fmt: (v) => fmtPct(v, 2) },
    { key: "avg_tenure", label: "Avg Tenure (m)", fmt: (v) => Number(v).toFixed(1) },
    { key: "avg_monthly_charges", label: "Avg MRR", fmt: (v) => `$${Number(v).toFixed(2)}` },
    { key: "at_risk_monthly_revenue", label: "At-Risk MRR", fmt: fmtCurrency },
    { key: "retention_recommendation", label: "Recommended Strategy" },
  ]);
}

function setupRoiCalculator() {
  const mod = analytics.modeling.comparison.find((m) => m.model === analytics.project.model_name) || {};
  const recall = mod.test_recall || 0.7406;
  const precision = mod.test_precision || 0.54;
  const churnRate = analytics.business.measured_churn_rate;

  const updateRoi = () => {
    const base = Number($("roi-base").value);
    const arpu = Number($("roi-arpu").value);
    const margin = Number($("roi-margin").value) / 100;
    const horizon = Number($("roi-horizon").value);
    const offerCost = Number($("roi-cost").value);
    const saveRate = Number($("roi-save").value) / 100;

    $("lbl-roi-base").textContent = base.toLocaleString();
    $("lbl-roi-arpu").textContent = arpu.toFixed(0);
    $("lbl-roi-margin").textContent = `${Math.round(margin * 100)}%`;
    $("lbl-roi-horizon").textContent = horizon;
    $("lbl-roi-cost").textContent = offerCost;
    $("lbl-roi-save").textContent = `${Math.round(saveRate * 100)}%`;

    const tp = base * churnRate * recall;
    const targeted = tp / Math.max(precision, 1e-6);
    const saved = tp * saveRate;
    const grossRev = saved * arpu * horizon;
    const marginSaved = grossRev * margin;
    const cost = targeted * offerCost;
    const net = marginSaved - cost;
    const roi = (net / Math.max(cost, 1)) * 100;

    $("roi-kpis").innerHTML = [
      { label: "Flagged Customers", value: Math.round(targeted).toLocaleString(), delta: `${((targeted / base) * 100).toFixed(1)}% of base` },
      { label: "Simulated Retained", value: Math.round(saved).toLocaleString(), delta: `Gross Rev ${fmtCurrency(grossRev)}` },
      { label: "Campaign Cost", value: fmtCurrency(cost), delta: `$${offerCost}/contact` },
      { label: "Simulated Net Benefit", value: fmtCurrency(net), delta: `ROI ${roi.toFixed(1)}%` },
    ]
      .map((k) => `<div class="kpi-card"><span class="label">${k.label}</span><span class="value">${k.value}</span><span class="delta">${k.delta}</span></div>`)
      .join("");

    const saveGrid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5];
    const netGrid = saveGrid.map((s) => tp * s * arpu * horizon * margin - cost);
    Plotly.newPlot(
      "chart-roi-sensitivity",
      [
        {
          x: saveGrid.map((s) => s * 100),
          y: netGrid,
          mode: "lines+markers",
          name: "Net Benefit",
          line: { color: "#16a34a" },
        },
      ],
      {
        margin: { t: 15, b: 40, l: 65, r: 15 },
        xaxis: { title: "Save Rate (%)" },
        yaxis: { title: "Net Benefit ($)" },
      },
      { responsive: true }
    );
  };

  ["roi-base", "roi-arpu", "roi-margin", "roi-horizon", "roi-cost", "roi-save"].forEach((id) => {
    $(id).addEventListener("input", updateRoi);
  });
  updateRoi();

  const ab = analytics.business.ab_test_design;
  $("ab-design-box").innerHTML = `
    <p>To measure causal retention lift before full rollout: randomize high-risk accounts (predicted probability &ge; <code>${analytics.project.selected_threshold}</code>) 50/50 into Control vs. Treatment, stratified by K-Means segment and Contract type.</p>
    <p><strong>Power Calculation:</strong> Detecting a reduction from <strong>${fmtPct(ab.control_churn_rate, 0)}</strong> to <strong>${fmtPct(ab.target_treatment_churn_rate, 0)}</strong> churn (Cohen's h = <code>${ab.cohens_h}</code>) at 80% power and &alpha; = 0.05 requires <strong>${ab.sample_size_per_arm.toLocaleString()} customers per arm (${ab.total_sample_size.toLocaleString()} total)</strong>.</p>
  `;
}

function setupPredictionForm() {
  const applyPreset = (preset) => {
    Object.entries(preset).forEach(([name, val]) => {
      const el = document.querySelector(`[name="${name}"]`);
      if (el) el.value = val;
    });
  };

  $("preset-high-risk").addEventListener("click", () =>
    applyPreset({
      gender: "Female",
      SeniorCitizen: "0",
      Partner: "No",
      Dependents: "No",
      tenure: 3,
      Contract: "Month-to-month",
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "Fiber optic",
      OnlineSecurity: "No",
      OnlineBackup: "No",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "Yes",
      StreamingMovies: "Yes",
      PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check",
      MonthlyCharges: 89.5,
      TotalCharges: 268.5,
    })
  );

  $("preset-loyal").addEventListener("click", () =>
    applyPreset({
      gender: "Male",
      SeniorCitizen: "0",
      Partner: "Yes",
      Dependents: "Yes",
      tenure: 60,
      Contract: "Two year",
      PhoneService: "Yes",
      MultipleLines: "Yes",
      InternetService: "DSL",
      OnlineSecurity: "Yes",
      OnlineBackup: "Yes",
      DeviceProtection: "Yes",
      TechSupport: "Yes",
      StreamingTV: "No",
      StreamingMovies: "No",
      PaperlessBilling: "No",
      PaymentMethod: "Bank transfer (automatic)",
      MonthlyCharges: 64.0,
      TotalCharges: 3840.0,
    })
  );

  $("predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    const btn = $("predict-submit-btn");
    const status = $("predict-status");
    btn.disabled = true;
    status.textContent = "Scoring customer...";

    const slowTimer = setTimeout(() => {
      status.textContent = "Waking server / scoring (free-tier cold starts can take 15–40s)...";
    }, 2000);

    try {
      const fd = new FormData(e.target);
      const payload = Object.fromEntries(fd.entries());
      payload.SeniorCitizen = Number(payload.SeniorCitizen);
      payload.tenure = Number(payload.tenure);
      payload.MonthlyCharges = Number(payload.MonthlyCharges);
      payload.TotalCharges = payload.TotalCharges === "" ? null : Number(payload.TotalCharges);

      const resp = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail ? JSON.stringify(errBody.detail) : `HTTP ${resp.status}`);
      }
      const res = await resp.json();

      $("predict-empty").classList.add("hidden");
      $("predict-result-body").classList.remove("hidden");
      $("res-prob").textContent = fmtPct(res.churn_probability, 2);
      $("res-decision").textContent = res.churn_prediction === 1 ? "Likely to Churn" : "Likely to Stay";
      $("res-tier").textContent = res.risk_tier;
      $("res-action").innerHTML = `<strong>Recommended Retention Action:</strong> ${res.recommended_action}`;
      $("res-method").textContent = res.explanation_method;

      Plotly.newPlot(
        "chart-predict-gauge",
        [
          {
            type: "indicator",
            mode: "gauge+number",
            value: res.churn_probability * 100,
            number: { suffix: "%" },
            gauge: {
              axis: { range: [0, 100] },
              bar: { color: res.churn_prediction === 1 ? "#dc2626" : "#16a34a" },
              threshold: { line: { color: "#0f172a", width: 3 }, value: res.threshold_used * 100 },
            },
          },
        ],
        { margin: { t: 25, b: 10, l: 25, r: 25 } },
        { responsive: true }
      );

      const drv = [...(res.top_contributing_features || [])].reverse();
      Plotly.newPlot(
        "chart-predict-shap",
        [
          {
            y: drv.map((d) => d.feature),
            x: drv.map((d) => d.shap_value),
            type: "bar",
            orientation: "h",
            marker: { color: drv.map((d) => (d.shap_value > 0 ? "#dc2626" : "#16a34a")) },
          },
        ],
        { margin: { t: 10, b: 35, l: 170, r: 15 }, xaxis: { title: "SHAP Log-Odds Impact" } },
        { responsive: true }
      );

      status.textContent = `Scored at threshold ${res.threshold_used}`;
    } catch (err) {
      showError(`Prediction failed: ${err.message}`);
      status.textContent = "Error";
    } finally {
      clearTimeout(slowTimer);
      btn.disabled = false;
    }
  });
}

async function init() {
  setupNavigation();
  setupPredictionForm();

  const coldTimer = setTimeout(() => {
    $("cold-start-note").classList.remove("hidden");
  }, 1800);

  try {
    const resp = await fetch("/api/analytics");
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading precomputed analytics`);
    analytics = await resp.json();

    renderOverview();
    renderChurnStats();
    renderEDA();
    renderStatistics();
    renderModels();
    renderExplainability();
    renderSegmentation();
    setupRoiCalculator();
  } catch (err) {
    showError(`Failed to load analytics dashboard: ${err.message}`);
  } finally {
    clearTimeout(coldTimer);
    $("global-loader").classList.add("hidden");
  }
}

document.addEventListener("DOMContentLoaded", init);
