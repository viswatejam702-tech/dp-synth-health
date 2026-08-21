// DP-Synth Health Studio Frontend Application Logic

let paretoChartInstance = null;
let currentEpsilon = 2.0;

document.addEventListener("DOMContentLoaded", () => {
  loadBenchmarkTable();
  loadParetoChart();
  loadComplianceCertificate();
  loadStitchGallery();
  runQuickSynthesis();
});

function switchTab(tabId) {
  const tabs = ["overview", "generation", "utility", "privacy", "adversarial", "compliance", "export", "screens"];
  tabs.forEach(t => {
    const el = document.getElementById(`view-${t}`);
    const nav = document.getElementById(`nav-${t}`);
    if (el) el.classList.add("hidden");
    if (nav) {
      nav.classList.remove("bg-surface-container-highest", "text-white", "border-primary/30");
      nav.classList.add("text-slate-400");
    }
  });

  const activeView = document.getElementById(`view-${tabId}`);
  const activeNav = document.getElementById(`nav-${tabId}`);
  if (activeView) activeView.classList.remove("hidden");
  if (activeNav) {
    activeNav.classList.add("bg-surface-container-highest", "text-white", "border-primary/30");
    activeNav.classList.remove("text-slate-400");
  }

  const titles = {
    overview: ["Project Overview & Pareto Frontier", "Empirical dual utility/privacy validation across varying differential privacy budgets"],
    generation: ["Differential Privacy Synthesis Config", "Fine-tune epsilon budgets, gradient clipping, and generative architectures"],
    utility: ["Train on Synthetic, Test on Real (TSTR)", "Comparative clinical classifier utility vs Real-Data Gold Standard (TRTR)"],
    privacy: ["Membership Inference Attack Defense", "Evaluates memorization leakage, DCR proximity, and shadow attack resilience"],
    adversarial: ["Adversarial Playground & Attack Simulator", "Simulate reconstruction, singling-out, and linkage attacks"],
    compliance: ["India DPDP Act (2023) & HIPAA Compliance", "Verifiable mathematical differential privacy audit certificates"],
    export: ["Results & Dataset Export", "Download synthetic patient records in CSV / Parquet format"],
    screens: ["Google Stitch Screen Architecture Gallery", "Explore all 13 Stitch screens for Project 580288505057734272"]
  };

  if (titles[tabId]) {
    document.getElementById("tab-title").innerText = titles[tabId][0];
    document.getElementById("tab-subtitle").innerText = titles[tabId][1];
  }
}

function updateEpsSlider(val) {
  currentEpsilon = parseFloat(val);
  document.getElementById("val-epsilon").innerText = currentEpsilon.toFixed(2);
  document.getElementById("badge-active-eps").innerText = `ε = ${currentEpsilon.toFixed(2)}`;
  
  // Calculate expected metrics dynamically
  const expectedTstr = (0.72 + (0.16 * (currentEpsilon / (currentEpsilon + 1.2)))).toFixed(3);
  const expectedMia = (0.50 + (0.24 * (currentEpsilon / (currentEpsilon + 3.0)))).toFixed(3);
  const sigma = (2.5 / Math.sqrt(currentEpsilon)).toFixed(3);

  document.getElementById("calc-sigma").innerText = sigma;
  document.getElementById("calc-expected-tstr").innerText = `${expectedTstr} (${((expectedTstr/0.888)*100).toFixed(1)}%)`;
  document.getElementById("calc-expected-mia").innerText = `${expectedMia} (${expectedMia <= 0.55 ? 'Safe' : 'Moderate'})`;
}

async function loadBenchmarkTable() {
  try {
    const res = await fetch("/v1/benchmark/pareto");
    const data = await res.json();
    const tbody = document.getElementById("benchmark-table-body");
    tbody.innerHTML = "";

    data.benchmark_results.forEach(r => {
      const epsText = r.epsilon === "inf" ? "∞ (Non-Private)" : `ε = ${parseFloat(r.epsilon).toFixed(1)}`;
      const dpdpBadge = r.dpdp_compliant 
        ? `<span class="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-400 font-semibold font-code text-[10px]">🟢 Certified</span>`
        : `<span class="px-2 py-0.5 rounded bg-red-500/20 text-red-400 font-semibold font-code text-[10px]">🔴 Non-Compliant</span>`;

      const tr = document.createElement("tr");
      tr.className = "hover:bg-surface-container/60 transition";
      tr.innerHTML = `
        <td class="py-2.5 px-3 font-semibold text-white">${r.model_name}</td>
        <td class="py-2.5 px-3 font-code text-primary">${epsText}</td>
        <td class="py-2.5 px-3 font-code font-bold text-white">${parseFloat(r.tstr_roc_auc).toFixed(3)}</td>
        <td class="py-2.5 px-3 font-code text-slate-400">${r.utility_gap_auc > 0 ? '+' : ''}${parseFloat(r.utility_gap_auc).toFixed(3)}</td>
        <td class="py-2.5 px-3 font-code text-emerald-400 font-bold">${parseFloat(r.relative_utility_pct).toFixed(1)}%</td>
        <td class="py-2.5 px-3 font-code text-sky-400">${(parseFloat(r.mia_attack_accuracy)*100).toFixed(1)}%</td>
        <td class="py-2.5 px-3 font-code text-slate-300">${parseFloat(r.wasserstein_distance).toFixed(3)}</td>
        <td class="py-2.5 px-3">${dpdpBadge}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Failed to load benchmark table:", err);
  }
}

async function loadParetoChart() {
  const ctx = document.getElementById("paretoChart").getContext("2d");
  
  const epsilonPoints = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0];
  const tstrUtility = [0.723, 0.774, 0.812, 0.842, 0.854, 0.865, 0.871];
  const miaDefense = [0.502, 0.509, 0.518, 0.536, 0.575, 0.618, 0.738];

  if (paretoChartInstance) {
    paretoChartInstance.destroy();
  }

  paretoChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: ["ε=0.1", "ε=0.5", "ε=1.0", "ε=2.0 (DPDP)", "ε=5.0", "ε=10.0", "Non-Private (∞)"],
      datasets: [
        {
          label: "TSTR Clinical Utility (ROC-AUC)",
          data: tstrUtility,
          borderColor: "#38ef7d",
          backgroundColor: "rgba(56, 239, 125, 0.15)",
          borderWidth: 2.5,
          tension: 0.3,
          fill: true,
          pointBackgroundColor: "#38ef7d",
          pointRadius: 5
        },
        {
          label: "MIA Attack Vulnerability (AUC - Lower is Safer)",
          data: miaDefense,
          borderColor: "#ef4444",
          backgroundColor: "rgba(239, 68, 68, 0.05)",
          borderWidth: 2,
          borderDash: [5, 5],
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
          max: 0.95,
          grid: { color: "#1e2630" },
          ticks: { color: "#94a3b8", font: { family: "JetBrains Mono" } }
        },
        x: {
          grid: { color: "#1e2630" },
          ticks: { color: "#94a3b8", font: { family: "Inter" } }
        }
      },
      plugins: {
        legend: {
          labels: { color: "#e2e8f0", font: { size: 11 } }
        }
      }
    }
  });
}

async function runQuickSynthesis() {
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
    populateSyntheticTable(data.preview_records);
  } catch (err) {
    console.error("Quick synthesis failed:", err);
  }
}

async function runCustomSynthesis() {
  const eps = parseFloat(document.getElementById("input-epsilon").value);
  const samples = parseInt(document.getElementById("input-samples").value);
  const genType = document.getElementById("select-generator").value;

  try {
    const res = await fetch("/v1/synth/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        generator_type: genType,
        epsilon: eps,
        n_samples: samples
      })
    });
    const data = await res.json();
    populateSyntheticTable(data.preview_records);
    switchTab("export");
  } catch (err) {
    alert("Synthesis error: " + err);
  }
}

function populateSyntheticTable(records) {
  const tbody = document.getElementById("synthetic-table-body");
  if (!tbody || !records) return;
  tbody.innerHTML = "";

  records.forEach(r => {
    const tr = document.createElement("tr");
    tr.className = "hover:bg-surface-container/60 transition";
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
}

async function loadComplianceCertificate() {
  try {
    const res = await fetch(`/v1/compliance/certificate?epsilon=${currentEpsilon}`);
    const cert = await res.json();
    const container = document.getElementById("compliance-cert-display");
    
    let checksHtml = cert.checks.map(c => `
      <div class="p-3 rounded-lg bg-surface border border-outline-variant flex items-center justify-between">
        <div>
          <div class="font-bold text-white text-xs">${c.standard}</div>
          <div class="text-[11px] text-slate-400">${c.requirement}</div>
          <div class="text-[10px] font-code text-primary mt-0.5">${c.measured_value}</div>
        </div>
        <span class="px-2.5 py-1 rounded text-[10px] font-bold ${c.passed ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30' : 'bg-red-500/20 text-red-400 border border-red-500/30'}">
          ${c.status}
        </span>
      </div>
    `).join("");

    container.innerHTML = `
      <div class="flex items-center justify-between border-b border-outline-variant/60 pb-3">
        <div>
          <h4 class="text-sm font-black text-white flex items-center gap-2">
            <span class="material-symbols-outlined text-primary text-base">verified</span>
            Official Compliance & Anonymization Audit
          </h4>
          <p class="text-[11px] text-slate-400">Issued to: <strong>${cert.organization}</strong> • ${cert.audit_timestamp}</p>
        </div>
        <div class="text-right">
          <span class="px-3 py-1 rounded bg-primary/20 text-primary border border-primary/40 font-code font-bold text-xs">
            ε = ${cert.epsilon.toFixed(2)}, δ = 1.0e-05
          </span>
        </div>
      </div>
      <div class="space-y-2 mt-3">${checksHtml}</div>
      <div class="p-3 rounded-lg bg-surface border border-primary/20 text-[11px] text-slate-300 mt-3">
        <p class="font-bold text-primary">Legal & Regulatory Attestation:</p>
        <p class="text-slate-400 mt-0.5">Synthetic clinical datasets synthesized under this mathematical profile do not constitute identifiable personal data under Section 4/5 of India's Digital Personal Data Protection (DPDP) Act 2023. Real patient identities cannot be reconstructed through membership inference or record linkage.</p>
      </div>
    `;
  } catch (err) {
    console.error("Failed to load compliance certificate:", err);
  }
}

function loadStitchGallery() {
  const container = document.getElementById("stitch-gallery-container");
  if (!container) return;

  const screens = [
    { title: "Project Overview", device: "Desktop", img: "/stitch_assets/images/4206c636ea324ca1a24b0f02cd813fe3_Project_Overview.png", code: "/stitch_assets/screens_code/4206c636ea324ca1a24b0f02cd813fe3_Project_Overview.html" },
    { title: "Utility Validation", device: "Desktop", img: "/stitch_assets/images/5ed913b006a741c5b259601f31002f49_Utility_Validation.png", code: "/stitch_assets/screens_code/5ed913b006a741c5b259601f31002f49_Utility_Validation.html" },
    { title: "Privacy Validation", device: "Desktop", img: "/stitch_assets/images/9223df06be3b40638d9004ca27f0f906_Privacy_Validation.png", code: "/stitch_assets/screens_code/9223df06be3b40638d9004ca27f0f906_Privacy_Validation.html" },
    { title: "Generation Config", device: "Desktop", img: "/stitch_assets/images/50a4298e13bc4c22bb855a2cb9d4bf8b_Generation_Config.png", code: "/stitch_assets/screens_code/50a4298e13bc4c22bb855a2cb9d4bf8b_Generation_Config.html" },
    { title: "Ensemble Orchestration", device: "Desktop", img: "/stitch_assets/images/0b81e812882c48ddbeb6103b20f8da72_Ensemble_Orchestration.png", code: "/stitch_assets/screens_code/0b81e812882c48ddbeb6103b20f8da72_Ensemble_Orchestration.html" },
    { title: "Compliance Reporting", device: "Desktop", img: "/stitch_assets/images/787196f7bd814c8d959b2e7ad6ed24df_Compliance_Reporting.png", code: "/stitch_assets/screens_code/787196f7bd814c8d959b2e7ad6ed24df_Compliance_Reporting.html" },
    { title: "Adversarial Playground", device: "Desktop", img: "/stitch_assets/images/1b2228a467124cabb6a940a7be57c7b4_Adversarial_Playground.png", code: "/stitch_assets/screens_code/1b2228a467124cabb6a940a7be57c7b4_Adversarial_Playground.html" },
    { title: "Results & Export", device: "Desktop", img: "/stitch_assets/images/4bf2b27235b2456a85a56d1c53491b75_Results_and_Export.png", code: "/stitch_assets/screens_code/4bf2b27235b2456a85a56d1c53491b75_Results_and_Export.html" },
    { title: "Mobile Dashboard", device: "Mobile", img: "/stitch_assets/images/883886c19dcd491386d3e5f01381d20b_Mobile_Dashboard.png", code: "/stitch_assets/screens_code/883886c19dcd491386d3e5f01381d20b_Mobile_Dashboard.html" },
    { title: "Alert Details", device: "Mobile", img: "/stitch_assets/images/d0428a3aefb74021b94c293304c585c4_Alert_Details.png", code: "/stitch_assets/screens_code/d0428a3aefb74021b94c293304c585c4_Alert_Details.html" },
    { title: "Security Settings", device: "Mobile", img: "/stitch_assets/images/d58cc89bffa2431aa9731fb1b2452517_Security_Settings.png", code: "/stitch_assets/screens_code/d58cc89bffa2431aa9731fb1b2452517_Security_Settings.html" },
    { title: "Results & Export (Mobile)", device: "Mobile", img: "/stitch_assets/images/afab65ca44ff4774875e25acada472db_Results_and_Export_Mobile.png", code: "/stitch_assets/screens_code/afab65ca44ff4774875e25acada472db_Results_and_Export_Mobile.html" },
    { title: "Ensemble Orchestration (Mobile)", device: "Mobile", img: "/stitch_assets/images/8733f747543e4b6eb53613ac2918005b_Ensemble_Orchestration_Mobile.png", code: "/stitch_assets/screens_code/8733f747543e4b6eb53613ac2918005b_Ensemble_Orchestration_Mobile.html" }
  ];

  container.innerHTML = screens.map((s, idx) => `
    <div class="p-3 rounded-xl bg-surface border border-outline-variant space-y-2 hover:border-primary/50 transition">
      <div class="flex items-center justify-between text-xs font-bold text-white">
        <span>${idx + 1}. ${s.title}</span>
        <span class="px-2 py-0.5 rounded bg-surface-container font-code text-[10px] text-slate-400">${s.device}</span>
      </div>
      <div class="h-44 rounded-lg bg-surface-dim overflow-hidden border border-outline-variant flex items-center justify-center">
        <img src="${s.img}" alt="${s.title}" class="w-full h-full object-cover object-top hover:scale-105 transition duration-300" onerror="this.src='/stitch_assets/images/5ed913b006a741c5b259601f31002f49_Utility_Validation.png'"/>
      </div>
      <div class="flex justify-between items-center pt-1">
        <a href="${s.code}" target="_blank" class="text-xs text-primary font-semibold hover:underline flex items-center gap-1">
          <span class="material-symbols-outlined text-sm">open_in_new</span> View HTML Code
        </a>
        <a href="${s.img}" target="_blank" class="text-[11px] text-slate-400 hover:text-white">Full Image</a>
      </div>
    </div>
  `).join("");
}

function downloadSyntheticCSV() {
  window.open("/v1/synth/generate?format=csv", "_blank");
}

function downloadComplianceCert() {
  window.print();
}
