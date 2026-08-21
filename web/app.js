// DP-Synth Health Studio Frontend Application Logic (Stitch UI/UX Core)

let paretoChart = null;
let currentEps = 2.0;

document.addEventListener("DOMContentLoaded", () => {
  loadOverviewBenchmark();
  loadFrontierChart();
  loadComplianceAttestation();
  loadPreviewRecords();
});

function switchView(screenId) {
  const screens = ["overview", "generation", "utility", "privacy", "adversarial", "compliance", "ensemble", "export"];
  
  screens.forEach(s => {
    const el = document.getElementById(`screen-${s}`);
    const nav = document.getElementById(`nav-${s}`);
    if (el) el.classList.add("hidden");
    if (nav) {
      nav.classList.remove("bg-primary/20", "text-primary", "border", "border-primary/40");
      nav.classList.add("text-on-surface-variant");
    }
  });

  const activeScreen = document.getElementById(`screen-${screenId}`);
  const activeNav = document.getElementById(`nav-${screenId}`);
  if (activeScreen) activeScreen.classList.remove("hidden");
  if (activeNav) {
    activeNav.classList.add("bg-primary/20", "text-primary", "border", "border-primary/40");
    activeNav.classList.remove("text-on-surface-variant");
  }

  const titles = {
    overview: "Privacy Workbench • Project Overview",
    generation: "Privacy Workbench • Generation Config",
    utility: "Privacy Workbench • Utility Metrics (TSTR)",
    privacy: "Privacy Workbench • Privacy Validation (MIA)",
    adversarial: "Privacy Workbench • Adversarial Playground",
    compliance: "Privacy Workbench • India DPDP Act & HIPAA",
    ensemble: "Privacy Workbench • Ensemble Orchestration",
    export: "Privacy Workbench • Results & Export"
  };

  if (titles[screenId]) {
    document.getElementById("topbar-view-title").innerText = titles[screenId];
  }
}

function updateConfigSlider(val) {
  currentEps = parseFloat(val);
  document.getElementById("gen-slider-val").innerText = currentEps.toFixed(2);
  document.getElementById("sidebar-eps-indicator").innerText = `ε = ${currentEps.toFixed(1)}`;
  document.getElementById("topbar-budget-display").innerText = `Current Budget: ε=${currentEps.toFixed(2)}, δ=1e-5`;
  
  const sigma = (2.5 / Math.sqrt(currentEps)).toFixed(3);
  const projTstr = (0.60 + (0.13 * (currentEps / (currentEps + 1.2)))).toFixed(3);
  const projMia = (0.50 + (0.05 * (currentEps / (currentEps + 2.0)))).toFixed(3);

  document.getElementById("calc-noise-sigma").innerText = sigma;
  document.getElementById("calc-proj-tstr").innerText = `${projTstr} (${((projTstr/0.748)*100).toFixed(1)}%)`;
  document.getElementById("calc-proj-mia").innerText = `${projMia} (${projMia <= 0.53 ? 'Safe' : 'Moderate'})`;
}

async function loadOverviewBenchmark() {
  try {
    const res = await fetch("/v1/benchmark/pareto");
    const data = await res.json();
    const tbody = document.getElementById("overview-table-body");
    tbody.innerHTML = "";

    data.benchmark_results.forEach(r => {
      const epsLabel = r.epsilon === "inf" ? "∞ (Non-Private)" : `ε = ${parseFloat(r.epsilon).toFixed(1)}`;
      const certBadge = r.dpdp_compliant 
        ? `<span class="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-400 font-semibold text-[10px]">🟢 Certified</span>`
        : `<span class="px-2 py-0.5 rounded bg-red-500/20 text-red-400 font-semibold text-[10px]">🔴 Non-Compliant</span>`;

      const tr = document.createElement("tr");
      tr.className = "hover:bg-surface-container transition";
      tr.innerHTML = `
        <td class="py-2.5 px-3 font-semibold text-white font-sans">${r.model_name}</td>
        <td class="py-2.5 px-3 text-primary">${epsLabel}</td>
        <td class="py-2.5 px-3 font-bold text-white">${parseFloat(r.tstr_roc_auc).toFixed(3)}</td>
        <td class="py-2.5 px-3 text-on-surface-variant">${r.utility_gap_auc > 0 ? '+' : ''}${parseFloat(r.utility_gap_auc).toFixed(3)}</td>
        <td class="py-2.5 px-3 text-emerald-400 font-bold">${parseFloat(r.relative_utility_pct).toFixed(1)}%</td>
        <td class="py-2.5 px-3 text-slate-300">${(parseFloat(r.mia_attack_accuracy)*100).toFixed(1)}%</td>
        <td class="py-2.5 px-3 text-sky-400 font-bold">${parseFloat(r.mia_attack_auc).toFixed(3)}</td>
        <td class="py-2.5 px-3">${certBadge}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Benchmark load error:", err);
  }
}

async function loadFrontierChart() {
  const ctx = document.getElementById("paretoFrontierChart").getContext("2d");
  
  if (paretoChart) {
    paretoChart.destroy();
  }

  paretoChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: ["ε=0.1", "ε=0.5", "ε=1.0", "ε=2.0 (DPDP)", "ε=5.0", "ε=10.0", "Copula (∞)", "CTGAN (∞)"],
      datasets: [
        {
          label: "TSTR Utility (AUC)",
          data: [0.584, 0.644, 0.616, 0.718, 0.720, 0.666, 0.744, 0.657],
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.15)",
          borderWidth: 2.5,
          tension: 0.3,
          fill: true,
          pointBackgroundColor: "#38bdf8",
          pointRadius: 5
        },
        {
          label: "MIA Vulnerability (AUC)",
          data: [0.561, 0.528, 0.505, 0.513, 0.543, 0.522, 0.479, 0.520],
          borderColor: "#ef4444",
          backgroundColor: "rgba(239, 68, 68, 0.05)",
          borderWidth: 2,
          borderDash: [4, 4],
          tension: 0.3,
          pointBackgroundColor: "#ef4444",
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
          grid: { color: "#1e293b" },
          ticks: { color: "#94a3b8", font: { family: "JetBrains Mono" } }
        },
        x: {
          grid: { color: "#1e293b" },
          ticks: { color: "#94a3b8", font: { family: "Inter" } }
        }
      },
      plugins: {
        legend: {
          labels: { color: "#f8fafc", font: { family: "Inter", size: 11 } }
        }
      }
    }
  });
}

async function loadComplianceAttestation() {
  try {
    const res = await fetch(`/v1/compliance/certificate?epsilon=${currentEps}`);
    const cert = await res.json();
    const card = document.getElementById("compliance-certificate-card");

    const checksHtml = cert.checks.map(c => `
      <div class="p-3 rounded-lg bg-surface-container border border-outline-variant flex items-center justify-between font-mono">
        <div>
          <div class="font-bold text-white text-xs font-sans">${c.standard}</div>
          <div class="text-[11px] text-on-surface-variant font-sans">${c.requirement}</div>
          <div class="text-[10px] text-primary mt-0.5">${c.measured_value}</div>
        </div>
        <span class="px-2.5 py-1 rounded text-[10px] font-bold ${c.passed ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30' : 'bg-red-500/20 text-red-400 border border-red-500/30'}">
          ${c.status}
        </span>
      </div>
    `).join("");

    card.innerHTML = `
      <div class="flex items-center justify-between border-b border-outline-variant pb-3">
        <div>
          <h4 class="text-sm font-bold text-white font-sans flex items-center gap-1.5">
            <span class="material-symbols-outlined text-primary text-base">verified</span>
            Official Differential Privacy Certificate
          </h4>
          <p class="text-[11px] text-on-surface-variant font-mono">Entity: ${cert.organization} • Generated: ${cert.audit_timestamp}</p>
        </div>
        <span class="px-3 py-1 rounded bg-primary/20 text-primary border border-primary/40 font-mono font-bold text-xs">
          ε = ${cert.epsilon.toFixed(2)}, δ = 1.0e-05
        </span>
      </div>
      <div class="space-y-2 mt-2">${checksHtml}</div>
      <div class="p-3 rounded-lg bg-surface-container border border-secondary/30 text-[11px] text-slate-300 font-sans mt-3">
        <p class="font-bold text-secondary">Legal Exemption Statement (India DPDP Act 2023):</p>
        <p class="text-on-surface-variant mt-0.5">Synthetic clinical patient data synthesized under this verified differential privacy profile satisfies non-identifiability criteria. Data fiduciary obligations under Section 4 and 5 are fully satisfied.</p>
      </div>
    `;
  } catch (err) {
    console.error("Compliance cert error:", err);
  }
}

async function loadPreviewRecords() {
  try {
    const res = await fetch("/v1/synth/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        generator_type: "dp_synth",
        epsilon: currentEps,
        n_samples: 500
      })
    });
    const data = await res.json();
    const tbody = document.getElementById("export-table-body");
    tbody.innerHTML = "";

    data.preview_records.forEach(r => {
      const tr = document.createElement("tr");
      tr.className = "hover:bg-surface-container transition";
      tr.innerHTML = `
        <td class="py-2 px-3 text-white">${r.age}</td>
        <td class="py-2 px-3 text-slate-300">${r.gender === 1 ? 'Male' : 'Female'}</td>
        <td class="py-2 px-3 text-slate-300">${r.bmi}</td>
        <td class="py-2 px-3 text-white">${r.systolic_bp}</td>
        <td class="py-2 px-3 text-slate-300">${r.diastolic_bp}</td>
        <td class="py-2 px-3 text-slate-300">${r.heart_rate}</td>
        <td class="py-2 px-3 text-white">${r.blood_glucose}</td>
        <td class="py-2 px-3 text-primary">${r.hba1c}</td>
        <td class="py-2 px-3 text-slate-300">${r.cholesterol_total}</td>
        <td class="py-2 px-3">${r.cvd_risk === 1 ? '<span class="text-red-400 font-bold">1 (High)</span>' : '<span class="text-emerald-400">0 (Low)</span>'}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Preview load error:", err);
  }
}

async function executeSynthesis() {
  const eps = parseFloat(document.getElementById("gen-eps-input") ? document.getElementById("gen-eps-input").value : 2.0);
  const samples = parseInt(document.getElementById("gen-samples-input") ? document.getElementById("gen-samples-input").value : 1000);
  const modelType = document.getElementById("gen-model-select") ? document.getElementById("gen-model-select").value : "dp_synth";

  try {
    const res = await fetch("/v1/synth/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        generator_type: modelType,
        epsilon: eps,
        n_samples: samples
      })
    });
    const data = await res.json();
    loadPreviewRecords();
    switchView("export");
  } catch (err) {
    alert("Synthesis error: " + err);
  }
}

function downloadCSV() {
  window.open("/v1/synth/generate?format=csv", "_blank");
}
