// Synthesizer-AI Studio • Core Interactive Application Controller

let frontierChartInstance = null;
let leakageChartInstance = null;
let currentEpsilon = 2.0;

document.addEventListener("DOMContentLoaded", () => {
  loadHealthStatus();
  loadBenchmarkMatrix();
  renderFrontierChart();
  renderLeakageChart();
  loadExportPreview();
  loadAIScientistReport();
});

async function loadHealthStatus() {
  try {
    const res = await fetch("/v1/health");
    const data = await res.json();
    console.log("Synthesizer-AI Health Status:", data);
  } catch (err) {
    console.error("Health check error:", err);
  }
}

function navigateTab(tabKey) {
  const tabs = ["overview", "generation", "utility", "privacy", "adversarial", "compliance", "ensemble", "export"];
  
  tabs.forEach(t => {
    const screenEl = document.getElementById(`screen-${t}`);
    const navBtn = document.getElementById(`tab-btn-${t}`);
    if (screenEl) screenEl.classList.add("hidden");
    if (navBtn) {
      navBtn.className = "w-full text-on-surface-variant hover:bg-surface-container-high rounded-lg mx-2 flex items-center px-md py-sm transition-colors text-left";
    }
  });

  const activeScreen = document.getElementById(`screen-${tabKey}`);
  const activeNav = document.getElementById(`tab-btn-${tabKey}`);
  if (activeScreen) activeScreen.classList.remove("hidden");
  if (activeNav) {
    activeNav.className = "w-full bg-primary-container text-on-primary-container rounded-lg mx-2 flex items-center px-md py-sm opacity-90 transition-all text-left font-bold";
  }

  if (tabKey === "privacy" && leakageChartInstance) {
    setTimeout(() => leakageChartInstance.resize(), 50);
  }
  if (tabKey === "overview" && frontierChartInstance) {
    setTimeout(() => frontierChartInstance.resize(), 50);
  }
}

function onEpsSliderChange(val) {
  currentEpsilon = parseFloat(val);
  const inputField = document.getElementById("input-eps-field");
  if (inputField) inputField.value = currentEpsilon.toFixed(1);
  
  const indText = document.getElementById("slider-indicator-text");
  if (indText) indText.innerText = `Current: ε=${currentEpsilon.toFixed(2)}`;
  
  const topPill = document.getElementById("topbar-budget-pill");
  if (topPill) topPill.innerText = `Current Budget: ε=${currentEpsilon.toFixed(2)}`;
  
  const kpiBudget = document.getElementById("kpi-overview-budget");
  if (kpiBudget) kpiBudget.innerText = `ε = ${currentEpsilon.toFixed(1)}`;
}

function onEpsNumberChange(val) {
  currentEpsilon = Math.min(Math.max(parseFloat(val) || 0.1, 0.1), 10.0);
  const slider = document.getElementById("slider-eps-range");
  if (slider) slider.value = currentEpsilon;
  onEpsSliderChange(currentEpsilon);
}

async function loadBenchmarkMatrix() {
  try {
    const res = await fetch("/v1/benchmark/pareto");
    const data = await res.json();
    const tbody = document.getElementById("overview-matrix-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";

    data.benchmark_results.forEach(r => {
      const epsText = r.epsilon === "inf" ? "∞ (Non-Private)" : `ε = ${parseFloat(r.epsilon).toFixed(1)}`;
      const certBadge = r.dpdp_compliant 
        ? `<span class="bg-secondary-container text-on-secondary-container text-[10px] uppercase font-bold px-2 py-1 rounded-full font-label-mono">Certified</span>`
        : `<span class="bg-error-container text-on-error-container text-[10px] uppercase font-bold px-2 py-1 rounded-full font-label-mono">Non-Compliant</span>`;

      const tr = document.createElement("tr");
      tr.className = "border-b border-surface-variant hover:bg-surface-container transition-colors";
      tr.innerHTML = `
        <td class="py-sm px-md font-medium text-on-surface font-sans">${r.model_name}</td>
        <td class="py-sm px-md font-label-mono text-primary font-bold">${epsText}</td>
        <td class="py-sm px-md font-label-mono font-bold">${parseFloat(r.tstr_roc_auc).toFixed(3)}</td>
        <td class="py-sm px-md font-label-mono text-on-surface-variant">${r.utility_gap_auc > 0 ? '+' : ''}${parseFloat(r.utility_gap_auc).toFixed(3)}</td>
        <td class="py-sm px-md font-label-mono text-secondary font-bold">${parseFloat(r.relative_utility_pct).toFixed(1)}%</td>
        <td class="py-sm px-md font-label-mono text-on-surface-variant">${(parseFloat(r.mia_attack_accuracy)*100).toFixed(1)}%</td>
        <td class="py-sm px-md">${certBadge}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Failed to load benchmark matrix:", err);
  }
}

function renderFrontierChart() {
  const canvas = document.getElementById("chart-frontier");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (frontierChartInstance) frontierChartInstance.destroy();

  frontierChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: ["ε=0.1", "ε=0.5", "ε=1.0", "ε=2.0 (DPDP)", "ε=5.0", "ε=10.0", "Copula (∞)", "CTGAN (∞)"],
      datasets: [
        {
          label: "TSTR Clinical Utility (AUC)",
          data: [0.584, 0.644, 0.616, 0.718, 0.720, 0.666, 0.744, 0.657],
          borderColor: "#0b1a7d",
          backgroundColor: "rgba(11, 26, 125, 0.1)",
          borderWidth: 2.5,
          tension: 0.3,
          fill: true,
          pointBackgroundColor: "#0b1a7d",
          pointRadius: 5
        },
        {
          label: "MIA Vulnerability Risk (AUC)",
          data: [0.561, 0.528, 0.505, 0.513, 0.543, 0.522, 0.479, 0.520],
          borderColor: "#ba1a1a",
          backgroundColor: "rgba(186, 26, 26, 0.05)",
          borderWidth: 2,
          borderDash: [4, 4],
          tension: 0.3,
          pointBackgroundColor: "#ba1a1a",
          pointRadius: 4
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 0.45,
          max: 0.80,
          grid: { color: "#ddeaf2" },
          ticks: { color: "#454652", font: { family: "JetBrains Mono" } }
        },
        x: {
          grid: { color: "#ddeaf2" },
          ticks: { color: "#454652", font: { family: "Inter" } }
        }
      },
      plugins: {
        legend: {
          labels: { color: "#111d23", font: { family: "Inter", size: 11, weight: "600" } }
        }
      }
    }
  });
}

function renderLeakageChart() {
  const canvas = document.getElementById("chart-leakage-real");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (leakageChartInstance) leakageChartInstance.destroy();

  leakageChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: ["Epoch 0", "Epoch 20", "Epoch 40", "Epoch 60", "Epoch 80", "Epoch 100"],
      datasets: [
        {
          label: "Measured Epsilon Leakage",
          data: [0.15, 0.42, 0.85, 1.25, 1.68, 2.00],
          borderColor: "#006b5e",
          backgroundColor: "rgba(0, 107, 94, 0.1)",
          borderWidth: 2.5,
          tension: 0.3,
          fill: true,
          pointBackgroundColor: "#006b5e",
          pointRadius: 4
        },
        {
          label: "Theoretical Bound (ε = 2.0)",
          data: [2.00, 2.00, 2.00, 2.00, 2.00, 2.00],
          borderColor: "#767683",
          borderWidth: 2,
          borderDash: [5, 5],
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 0.0,
          max: 2.5,
          grid: { color: "#ddeaf2" },
          ticks: { color: "#454652", font: { family: "JetBrains Mono" } }
        },
        x: {
          grid: { color: "#ddeaf2" },
          ticks: { color: "#454652", font: { family: "JetBrains Mono" } }
        }
      },
      plugins: {
        legend: {
          labels: { color: "#111d23", font: { family: "Inter", size: 11, weight: "600" } }
        }
      }
    }
  });
}

async function loadExportPreview() {
  try {
    const res = await fetch("/v1/synth/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        generator_type: "dp_synth",
        epsilon: currentEpsilon,
        n_samples: 500
      })
    });
    const data = await res.json();
    const tbody = document.getElementById("export-preview-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";

    data.preview_records.forEach(r => {
      const tr = document.createElement("tr");
      tr.className = "hover:bg-surface-container-low transition-colors";
      tr.innerHTML = `
        <td class="py-2 px-3 font-semibold text-primary">${r.age}</td>
        <td class="py-2 px-3 text-on-surface-variant">${r.gender === 1 ? 'Male' : 'Female'}</td>
        <td class="py-2 px-3">${r.bmi}</td>
        <td class="py-2 px-3 font-semibold">${r.systolic_bp}</td>
        <td class="py-2 px-3">${r.diastolic_bp}</td>
        <td class="py-2 px-3">${r.heart_rate}</td>
        <td class="py-2 px-3">${r.blood_glucose}</td>
        <td class="py-2 px-3 font-semibold text-secondary">${r.hba1c}</td>
        <td class="py-2 px-3">${r.cvd_risk === 1 ? '<span class="px-2 py-0.5 rounded bg-error-container text-on-error-container font-bold text-[10px]">High (1)</span>' : '<span class="px-2 py-0.5 rounded bg-secondary-container text-on-secondary-container font-bold text-[10px]">Low (0)</span>'}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Failed to load export preview:", err);
  }
}

async function loadAIScientistReport() {
  try {
    const res = await fetch(`/v1/ai-scientist/report?epsilon=${currentEpsilon}`);
    const data = await res.json();
    const reportContainer = document.querySelector("#screen-export pre, #screen-export .whitespace-pre-wrap");
    if (reportContainer) {
      reportContainer.innerText = data.report;
    }
  } catch (err) {
    console.error("AI report error:", err);
  }
}

async function executeSynthesisRun() {
  const genType = document.getElementById("config-generator-select") ? document.getElementById("config-generator-select").value : "dp_synth";
  const count = parseInt(document.getElementById("config-samples-count") ? document.getElementById("config-samples-count").value : 1000);

  try {
    const res = await fetch("/v1/synth/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        generator_type: genType,
        epsilon: currentEpsilon,
        n_samples: count
      })
    });
    const data = await res.json();
    loadExportPreview();
    loadAIScientistReport();
    navigateTab("export");
  } catch (err) {
    alert("Synthesis error: " + err);
  }
}

function downloadCSVExport() {
  window.open(`/v1/synth/generate?format=csv&epsilon=${currentEpsilon}`, "_blank");
}
