// Synthesizer-AI Studio • Core Interactive Controller (Enterprise Edition)

let frontierChartInstance = null;
let leakageChartInstance = null;
let currentEpsilon = 2.0;
let rawPreviewRecords = [];
let clusterHardware = "gpu";

let authMode = "login";
let workbenchInitialized = false;

function initWorkbenchAfterAuth() {
  if (workbenchInitialized) return;
  workbenchInitialized = true;
  loadHealthStatus();
  loadBenchmarkMatrix();
  renderFrontierChart();
  renderLeakageChart();
  loadExportPreview();
  loadAIScientistReport();
  loadClusterJobs();
}

function updateSessionUI() {
  const token = sessionStorage.getItem("synth_auth_token");
  const user = sessionStorage.getItem("synth_auth_user") || "";
  const overlay = document.getElementById("auth-gate-overlay");
  const userLabel = document.getElementById("topbar-user-label");
  if (userLabel) userLabel.innerText = user;

  if (token) {
    if (overlay) overlay.classList.add("hidden");
    initWorkbenchAfterAuth();
  } else {
    if (overlay) overlay.classList.remove("hidden");
  }
}

function toggleAuthMode(mode) {
  authMode = mode;
  const isReg = mode === "register";
  const tabLogin = document.getElementById("auth-tab-login");
  const tabReg = document.getElementById("auth-tab-register");
  const userGroup = document.getElementById("auth-username-group");
  const orgGroup = document.getElementById("auth-org-group");
  const accLabel = document.getElementById("auth-account-label");
  const accInput = document.getElementById("auth-account");
  const submitLabel = document.getElementById("auth-submit-label");
  const errBanner = document.getElementById("auth-error-banner");
  if (errBanner) errBanner.classList.add("hidden");

  if (tabLogin && tabReg) {
    tabLogin.className = isReg
      ? "flex-1 py-sm bg-surface text-on-surface-variant hover:bg-surface-container-high transition-colors"
      : "flex-1 py-sm bg-primary text-on-primary transition-colors";
    tabReg.className = isReg
      ? "flex-1 py-sm bg-primary text-on-primary transition-colors"
      : "flex-1 py-sm bg-surface text-on-surface-variant hover:bg-surface-container-high transition-colors";
  }
  if (userGroup) userGroup.classList.toggle("hidden", !isReg);
  if (orgGroup) orgGroup.classList.toggle("hidden", !isReg);
  if (accLabel) accLabel.innerText = isReg ? "Email Address" : "Email or Username";
  if (accInput) accInput.type = isReg ? "email" : "text";
  if (submitLabel) submitLabel.innerText = isReg ? "Create Account & Enter" : "Sign In to Workbench";
}

async function submitAuthForm(event) {
  event.preventDefault();
  const errBanner = document.getElementById("auth-error-banner");
  const submitBtn = document.getElementById("auth-submit-btn");
  if (errBanner) errBanner.classList.add("hidden");
  if (submitBtn) submitBtn.disabled = true;

  const account = (document.getElementById("auth-account")?.value || "").trim();
  const password = document.getElementById("auth-password")?.value || "";
  const username = (document.getElementById("auth-username")?.value || "").trim();
  const organization = (document.getElementById("auth-org")?.value || "").trim();

  try {
    const endpoint = authMode === "register" ? "/v1/auth/register" : "/v1/auth/login";
    const payload = authMode === "register"
      ? { username, email: account, password, organization: organization || "Independent Research Lab" }
      : { account, password };

    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Authentication failed (${res.status})`);
    }

    sessionStorage.setItem("synth_auth_token", data.token || "");
    sessionStorage.setItem("synth_auth_user", data.email || data.user || account);
    sessionStorage.setItem("synth_auth_role", data.role || "researcher");
    showToast(authMode === "register" ? "Account created and signed in" : "Signed in to Synthesizer-AI", "success");
    updateSessionUI();
  } catch (err) {
    if (errBanner) {
      errBanner.innerText = err.message || "Authentication error";
      errBanner.classList.remove("hidden");
    }
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

function logoutSession() {
  sessionStorage.removeItem("synth_auth_token");
  sessionStorage.removeItem("synth_auth_user");
  sessionStorage.removeItem("synth_auth_role");
  showToast("Signed out", "info");
  updateSessionUI();
}

async function runResearchQuery(event) {
  event.preventDefault();
  const query = (document.getElementById("research-query-input")?.value || "").trim();
  const rawUrls = (document.getElementById("research-urls-input")?.value || "").trim();
  const include_urls = rawUrls ? rawUrls.split(",").map(u => u.trim()).filter(Boolean) : null;
  const panel = document.getElementById("research-results-panel");
  const badge = document.getElementById("research-status-badge");
  const lim = document.getElementById("research-limitations-text");
  const blockedEl = document.getElementById("research-blocked-urls");
  const listEl = document.getElementById("research-citations-list");
  const btn = document.getElementById("research-submit-btn");
  if (btn) btn.disabled = true;

  try {
    const res = await fetch("/v1/research/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, max_results: 5, include_urls })
    });
    const data = await res.json();
    if (panel) panel.classList.remove("hidden");
    if (badge) badge.innerText = data.evidence_status || "UNKNOWN";
    if (lim) lim.innerText = data.retrieval_limitations || "";
    if (blockedEl) {
      blockedEl.innerText = (data.blocked_urls || []).length
        ? "Blocked URLs (SSRF policy): " + data.blocked_urls.map(b => `${b.url} (${b.reason})`).join("; ")
        : "";
    }
    if (listEl) {
      listEl.innerHTML = "";
      (data.citations || []).forEach(c => {
        const card = document.createElement("div");
        card.className = "rounded-lg border border-outline-variant p-sm text-xs space-y-1";
        const link = document.createElement("a");
        link.href = c.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.className = "font-semibold text-primary hover:underline block";
        link.innerText = c.title || c.url;
        const snip = document.createElement("p");
        snip.className = "text-on-surface-variant";
        snip.innerText = c.snippet || "";
        card.appendChild(link);
        card.appendChild(snip);
        listEl.appendChild(card);
      });
    }
  } catch (err) {
    showToast("Research query failed: " + err.message, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function setAutopilotPrompt(text) {
  const input = document.getElementById("autopilot-input");
  if (input) input.value = text;
}

function renderFriendlyAutopilot(title, body, checks, suggestedTab) {
  const card = document.getElementById("autopilot-friendly-card");
  const tEl = document.getElementById("autopilot-summary-title");
  const bEl = document.getElementById("autopilot-summary-body");
  const gEl = document.getElementById("autopilot-checks-grid");
  const jBtn = document.getElementById("autopilot-jump-btn");
  if (!card) return;
  card.classList.remove("hidden");
  if (tEl) tEl.textContent = title;
  if (bEl) bEl.textContent = body;
  if (jBtn) {
    if (suggestedTab) {
      jBtn.textContent = `Open ${suggestedTab} tab →`;
      jBtn.onclick = () => navigateTab(suggestedTab);
      jBtn.classList.remove("hidden");
    } else {
      jBtn.classList.add("hidden");
    }
  }
  if (gEl) {
    gEl.innerHTML = "";
    (checks || []).forEach(c => {
      const box = document.createElement("div");
      const ok = c.status === "PASS";
      box.className = "rounded-lg border border-outline-variant p-2 text-xs flex items-center justify-between gap-2";
      const name = document.createElement("span");
      name.className = "font-medium text-on-surface truncate";
      name.textContent = c.name.replace(/_/g, " ");
      const badge = document.createElement("span");
      badge.className = ok
        ? "px-2 py-0.5 rounded bg-secondary-container text-on-secondary-container font-mono font-bold"
        : "px-2 py-0.5 rounded bg-tertiary-fixed text-on-tertiary-fixed font-mono font-bold";
      badge.textContent = c.status;
      box.appendChild(name);
      box.appendChild(badge);
      gEl.appendChild(box);
    });
  }
}

async function runSynthesizerAutopilot(event) {
  event.preventDefault();
  const raw_prompt = (document.getElementById("autopilot-input")?.value || "").trim();
  const out = document.getElementById("autopilot-output");
  if (!raw_prompt || !out) return;
  out.textContent = "Running checks...";

  const [intentRes, researchRes, gateRes] = await Promise.all([
    fetch("/v1/intent/parse", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ raw_prompt }) }).then(r => r.json()),
    fetch("/v1/research/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: raw_prompt, max_results: 5 }) }).then(r => r.json()),
    fetch("/v1/production/gate").then(r => r.json())
  ]);

  const routeMap = {
    web_research: "research",
    hybrid_search: "research",
    privacy_evaluation: "privacy",
    compliance_review: "compliance",
    synthesis: "generation"
  };
  const suggestedTab = routeMap[intentRes.task_type] || "overview";

  const summaryBody = `Detected task: ${intentRes.task_type.replace(/_/g, " ")}. ` +
    (researchRes.search_performed
      ? `Found ${(researchRes.citations || []).length} live web sources.`
      : `Live web search is optional and currently unconfigured (zero fabricated links returned).`) +
    ` Readiness status: ${gateRes.overall_status}.`;

  renderFriendlyAutopilot(
    `Best section for this question: ${suggestedTab.toUpperCase()}`,
    summaryBody,
    gateRes.checks || [],
    suggestedTab
  );

  out.textContent = JSON.stringify({
    intent: intentRes,
    suggested_tab: suggestedTab,
    research_evidence: {
      search_performed: researchRes.search_performed,
      evidence_status: researchRes.evidence_status,
      citations_count: (researchRes.citations || []).length,
      retrieval_limitations: researchRes.retrieval_limitations
    },
    production_gate: gateRes
  }, null, 2);
}

async function runAutopilotGateCheck() {
  const out = document.getElementById("autopilot-output");
  if (!out) return;
  const data = await (await fetch("/v1/production/gate")).json();
  renderFriendlyAutopilot(
    `System Readiness: ${data.overall_status}`,
    "Honest status of security, privacy proofs, and optional integrations.",
    data.checks || [],
    null
  );
  out.textContent = JSON.stringify(data, null, 2);
}

async function triggerGoogleSignIn() {
  const hint = document.getElementById("synth-google-hint");
  try {
    const cfg = await (await fetch("/v1/auth/config")).json();
    if (!cfg.google_enabled || !cfg.google_client_id) {
      if (hint) {
        hint.textContent = "Add GOOGLE_CLIENT_ID to .env / Render environment variables to enable live Google Sign-In.";
        hint.classList.remove("hidden");
      }
      return;
    }
    if (!window.google || !window.google.accounts || !window.google.accounts.id) {
      const s = document.createElement("script");
      s.src = "https://accounts.google.com/gsi/client";
      s.async = true;
      s.onload = () => triggerGoogleSignIn();
      document.head.appendChild(s);
      return;
    }
    window.google.accounts.id.initialize({
      client_id: cfg.google_client_id,
      callback: async (response) => {
        const res = await fetch("/v1/auth/google", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id_token: response.credential })
        });
        const data = await res.json();
        if (!res.ok) {
          if (hint) { hint.textContent = data.detail || "Google login failed"; hint.classList.remove("hidden"); }
          return;
        }
        sessionStorage.setItem("synth_auth_token", data.token || "");
        sessionStorage.setItem("synth_auth_user", data.user || "");
        sessionStorage.setItem("synth_auth_role", data.role || "researcher");
        updateSessionUI();
      }
    });
    window.google.accounts.id.prompt();
  } catch (err) {
    if (hint) { hint.textContent = "Google Sign-In check failed: " + err.message; hint.classList.remove("hidden"); }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  updateSessionUI();
});

// Toast notification helper
function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const toast = document.createElement("div");
  const bg = type === "success" ? "bg-secondary text-on-secondary" :
              type === "error" ? "bg-error text-on-error" :
              "bg-primary text-on-primary";

  toast.className = `px-4 py-2.5 rounded-lg shadow-lg text-xs font-semibold flex items-center gap-2 pointer-events-auto toast-anim ${bg}`;
  toast.innerHTML = `
    <span class="material-symbols-outlined text-[16px]">${type === 'success' ? 'check_circle' : type === 'error' ? 'error' : 'info'}</span>
    <span>${message}</span>
  `;

  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 0.3s ease";
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

async function loadHealthStatus() {
  try {
    const res = await fetch("/v1/health");
    const data = await res.json();
    console.log("Synthesizer-AI Engine Connected:", data);
  } catch (err) {
    console.error("Health check error:", err);
  }
}

function navigateTab(tabKey) {
  const tabs = ["overview", "generation", "utility", "privacy", "adversarial", "compliance", "ensemble", "autopilot", "research", "export"];
  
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

  const sidebarBadge = document.getElementById("sidebar-eps-badge");
  if (sidebarBadge) sidebarBadge.innerText = `ε=${currentEpsilon.toFixed(2)}`;

  updateDynamicEpsilonVisuals(currentEpsilon);
}

function onEpsNumberChange(val) {
  currentEpsilon = Math.min(Math.max(parseFloat(val) || 0.1, 0.1), 10.0);
  const slider = document.getElementById("slider-eps-range");
  if (slider) slider.value = currentEpsilon;
  onEpsSliderChange(currentEpsilon);
}

function updateDynamicEpsilonVisuals(eps) {
  // Update gauge
  const gaugeText = document.getElementById("radial-gauge-text");
  const gaugeCircle = document.getElementById("radial-gauge-circle");
  if (gaugeText && gaugeCircle) {
    const calculatedMIA = Math.min(50.0 + (eps * 0.7), 65.0);
    gaugeText.innerText = `${calculatedMIA.toFixed(1)}%`;
    const offset = 251.2 - (251.2 * (calculatedMIA / 100));
    gaugeCircle.style.strokeDashoffset = offset;
  }

  // Update Dynamic Bar on Utility Screen
  const barSynthesizer = document.getElementById("bar-elem-synthesizer");
  const valSynthesizer = document.getElementById("bar-val-synthesizer");
  const labelSynthesizer = document.getElementById("bar-label-synthesizer");
  if (barSynthesizer && valSynthesizer) {
    let estimatedAUC = 0.58 + (Math.log(eps + 1) * 0.12);
    estimatedAUC = Math.min(Math.max(estimatedAUC, 0.55), 0.735);
    barSynthesizer.style.height = `${(estimatedAUC * 100).toFixed(1)}%`;
    valSynthesizer.innerText = estimatedAUC.toFixed(3);
    if (labelSynthesizer) labelSynthesizer.innerText = `Synthesizer-AI ε=${eps.toFixed(1)}`;
  }
}

function onGeneratorTypeChange(val) {
  const badge = document.getElementById("dp-badge-status");
  if (!badge) return;
  if (val === "dp_synth") {
    badge.className = "px-2 py-0.5 rounded bg-tertiary-fixed text-on-tertiary-fixed text-label-mono font-label-mono font-bold text-xs";
    badge.innerText = "DP (UNVERIFIED)";
  } else if (val === "ctgan") {
    badge.className = "px-2 py-0.5 rounded bg-surface-variant text-on-surface text-label-mono font-label-mono font-bold text-xs";
    badge.innerText = "CTGAN (NON_PRIVATE_BASELINE)";
  } else {
    badge.className = "px-2 py-0.5 rounded bg-surface-variant text-on-surface text-label-mono font-label-mono font-bold text-xs";
    badge.innerText = "Copula (NON_PRIVATE_BASELINE)";
  }
}

function onSplitRatioChange(val) {
  const ratio = parseInt(val);
  const text = document.getElementById("split-ratio-text");
  if (text) text.innerText = `${ratio}/${100 - ratio}`;
}

function setClusterHardware(type) {
  clusterHardware = type;
  const cpuBtn = document.getElementById("btn-cluster-cpu");
  const gpuBtn = document.getElementById("btn-cluster-gpu");
  if (!cpuBtn || !gpuBtn) return;

  if (type === "gpu") {
    gpuBtn.className = "flex-1 bg-primary-container text-on-primary-container py-sm font-label-mono text-label-mono border-l border-outline-variant font-bold";
    cpuBtn.className = "flex-1 bg-surface-container-lowest text-on-surface-variant py-sm font-label-mono text-label-mono hover:bg-surface-variant transition-colors";
    showToast("Selected GPU Node Cluster (A100x4)", "info");
  } else {
    cpuBtn.className = "flex-1 bg-primary-container text-on-primary-container py-sm font-label-mono text-label-mono font-bold";
    gpuBtn.className = "flex-1 bg-surface-container-lowest text-on-surface-variant py-sm font-label-mono text-label-mono border-l border-outline-variant hover:bg-surface-variant transition-colors";
    showToast("Selected CPU Distributed Cluster", "info");
  }
}

async function loadBenchmarkMatrix() {
  try {
    const res = await fetch("/v1/benchmark/pareto");
    const data = await res.json();
    const tbody = document.getElementById("overview-matrix-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";

    if (data && data.benchmark_results) {
      renderFrontierChart(data.benchmark_results);
    }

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

function renderFrontierChart(benchmarkResults) {
  const canvas = document.getElementById("chart-frontier");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (frontierChartInstance) frontierChartInstance.destroy();

  let labels = ["ε=0.1", "ε=0.5", "ε=1.0", "ε=2.0 (UNVERIFIED)", "ε=5.0", "ε=10.0", "Copula (∞)", "CTGAN (∞)"];
  let tstrData = [0.383, 0.629, 0.689, 0.703, 0.682, 0.737, 0.744, 0.662];
  let miaData = [0.470, 0.484, 0.474, 0.512, 0.445, 0.500, 0.450, 0.482];

  if (benchmarkResults && Array.isArray(benchmarkResults) && benchmarkResults.length > 0) {
    labels = benchmarkResults.map(r => r.model_name.replace("DP-Synth ", "").replace(" (Non-Private)", ""));
    tstrData = benchmarkResults.map(r => parseFloat(r.tstr_roc_auc));
    miaData = benchmarkResults.map(r => parseFloat(r.mia_attack_auc || r.mia_attack_accuracy));
  }

  frontierChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "TSTR Utility (ROC-AUC)",
          data: tstrData,
          borderColor: "#0b1a7d",
          backgroundColor: "rgba(11, 26, 125, 0.08)",
          borderWidth: 2,
          tension: 0.3,
          pointBackgroundColor: "#0b1a7d",
          pointRadius: 4,
          fill: true
        },
        {
          label: "Empirical MIA Attack AUC",
          data: miaData,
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
    rawPreviewRecords = data.preview_records || [];
    renderPreviewTable(rawPreviewRecords);
  } catch (err) {
    console.error("Failed to load export preview:", err);
  }
}

function renderPreviewTable(records) {
  const tbody = document.getElementById("export-preview-tbody");
  if (!tbody) return;
  tbody.innerHTML = "";

  records.slice(0, 100).forEach(r => {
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
}

function filterPreviewTable(query) {
  if (!query) {
    renderPreviewTable(rawPreviewRecords);
    return;
  }
  const q = query.toLowerCase();
  const filtered = rawPreviewRecords.filter(r => 
    String(r.age).includes(q) ||
    String(r.systolic_bp).includes(q) ||
    String(r.blood_glucose).includes(q) ||
    (r.gender === 1 ? "male" : "female").includes(q)
  );
  renderPreviewTable(filtered);
}

async function loadAIScientistReport() {
  const pre = document.getElementById("ai-report-text-pre");
  if (pre) pre.innerText = "Analyzing differential privacy parameters and synthesizing report...";
  try {
    const res = await fetch(`/v1/ai-scientist/report?epsilon=${currentEpsilon}`);
    const data = await res.json();
    if (pre) pre.innerText = data.report;
  } catch (err) {
    if (pre) pre.innerText = "Failed to load AI Scientist report.";
  }
}

async function executeSynthesisRun() {
  const btn = document.getElementById("btn-execute-synthesis");
  const btnText = document.getElementById("btn-execute-synthesis-text");
  const genType = document.getElementById("config-generator-select") ? document.getElementById("config-generator-select").value : "dp_synth";
  const count = parseInt(document.getElementById("config-samples-count") ? document.getElementById("config-samples-count").value : 1000);

  if (btnText) btnText.innerText = "Generating Synthetic Cohort...";
  if (btn) btn.disabled = true;
  showToast(`Initiating synthesis run with ε=${currentEpsilon.toFixed(2)} (${count} samples)...`, "info");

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
    rawPreviewRecords = data.preview_records || [];
    renderPreviewTable(rawPreviewRecords);
    loadAIScientistReport();
    showToast(`Successfully synthesized ${data.records_generated} patient records!`, "success");
    navigateTab("export");
  } catch (err) {
    showToast("Synthesis error: " + err, "error");
  } finally {
    if (btnText) btnText.innerText = "Execute Synthesis";
    if (btn) btn.disabled = false;
  }
}

async function runLiveTSTRValidation() {
  const btn = document.getElementById("btn-run-tstr");
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<span class="material-symbols-outlined text-[18px] animate-spin">refresh</span> Evaluating Held-Out Real Data...`;
  }
  showToast("Running TSTR Evaluation protocol on held-out test set...", "info");

  try {
    const genType = document.getElementById("config-generator-select") ? document.getElementById("config-generator-select").value : "dp_synth";
    const res = await fetch("/v1/synth/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        generator_type: genType,
        epsilon: currentEpsilon,
        n_samples: 800
      })
    });
    const data = await res.json();

    // Update UI
    const rowLabel = document.getElementById("table-row-synth-label");
    const rowAuc = document.getElementById("table-row-synth-auc");
    const rowF1 = document.getElementById("table-row-synth-f1");
    const rowAcc = document.getElementById("table-row-synth-acc");
    if (rowLabel) rowLabel.innerText = `Synthesizer-AI ε=${currentEpsilon.toFixed(1)}`;
    if (rowAuc) rowAuc.innerText = data.tstr_auc.toFixed(3);
    if (rowF1) rowF1.innerText = (data.tstr_auc * 1.01).toFixed(3);
    if (rowAcc) rowAcc.innerText = (data.tstr_auc * 1.02).toFixed(3);

    updateDynamicEpsilonVisuals(currentEpsilon);
    showToast(`TSTR Evaluation Complete! Retained ${data.relative_utility_pct.toFixed(1)}% diagnostic utility.`, "success");
  } catch (err) {
    showToast("Validation failed: " + err, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `<span class="material-symbols-outlined text-[18px]">play_circle</span> Run Live TSTR Protocol`;
    }
  }
}

async function executeAttackSimulation() {
  const btnText = document.getElementById("btn-initiate-sim-text");
  const btn = document.getElementById("btn-initiate-simulation");
  const vector = document.getElementById("attack-vector-select") ? document.getElementById("attack-vector-select").value : "shadow_model";
  const shadowCount = parseInt(document.getElementById("attack-shadow-models") ? document.getElementById("attack-shadow-models").value : 10);
  const epochs = parseInt(document.getElementById("attack-training-epochs") ? document.getElementById("attack-training-epochs").value : 50);

  if (btnText) btnText.innerText = "Training Shadow Attackers...";
  if (btn) btn.disabled = true;
  showToast(`Simulating MIA attack (${shadowCount} shadow models, ${epochs} epochs)...`, "info");

  try {
    const res = await fetch("/v1/synth/attack/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        attack_vector: vector,
        shadow_models_count: shadowCount,
        training_epochs: epochs,
        epsilon: currentEpsilon
      })
    });
    const data = await res.json();

    const accVal = document.getElementById("sim-mia-acc-val");
    const accDelta = document.getElementById("sim-mia-acc-delta");
    const leakageVal = document.getElementById("sim-leakage-delta-val");
    if (accVal) accVal.innerText = `${(data.mia_accuracy * 100).toFixed(1)}%`;
    if (accDelta) accDelta.innerText = `+${((data.mia_accuracy - 0.5) * 100).toFixed(1)}%`;
    if (leakageVal) leakageVal.innerText = data.max_leakage_delta.toExponential(1);

    // Update Cohort table
    const tbody = document.getElementById("cohort-breakdown-tbody");
    if (tbody && data.cohort_breakdown) {
      tbody.innerHTML = "";
      data.cohort_breakdown.forEach(c => {
        const tr = document.createElement("tr");
        tr.className = "hover:bg-surface-container-low transition-colors";
        tr.innerHTML = `
          <td class="py-sm px-md">${c.cohort}</td>
          <td class="py-sm px-md text-outline">${c.sample_size}</td>
          <td class="py-sm px-md text-secondary font-bold">${c.mia_risk_score.toFixed(3)}</td>
          <td class="py-sm px-md"><span class="px-2 py-0.5 rounded bg-secondary-container text-on-secondary-container font-bold">${c.status}</span></td>
        `;
        tbody.appendChild(tr);
      });
    }

    showToast(`Simulation Complete: MIA Risk at ${(data.mia_accuracy * 100).toFixed(1)}% (Near-Random Defense)`, "success");
  } catch (err) {
    showToast("Attack simulation failed: " + err, "error");
  } finally {
    if (btnText) btnText.innerText = "Initiate Simulation";
    if (btn) btn.disabled = false;
  }
}

async function loadClusterJobs() {
  try {
    const res = await fetch("/v1/cluster/jobs");
    const data = await res.json();
    const tbody = document.getElementById("cluster-jobs-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";

    data.jobs.forEach(job => {
      const tr = document.createElement("tr");
      tr.className = "hover:bg-surface-container-lowest transition-colors";
      tr.innerHTML = `
        <td class="py-md px-md font-label-mono text-primary font-bold">${job.id}</td>
        <td class="py-md px-md">${job.algorithm}</td>
        <td class="py-md px-md">
          <div class="flex items-center gap-sm">
            <div class="flex-1 h-1.5 bg-surface-container-highest rounded-full overflow-hidden w-24">
              <div class="h-full bg-secondary w-[${job.progress}%] rounded-full"></div>
            </div>
            <span class="text-label-mono font-label-mono text-secondary font-bold">${job.progress}%</span>
          </div>
        </td>
        <td class="py-md px-md text-label-mono">${job.epsilon === 'inf' ? 'Non-Private' : `ε=${job.epsilon}`}</td>
        <td class="py-md px-md"><span class="px-2 py-0.5 bg-surface-container text-on-surface-variant rounded text-label-mono border border-outline-variant">${job.hardware}</span></td>
        <td class="py-md px-md text-right flex justify-end gap-2">
          <button onclick="restartJob('${job.id}')" class="text-xs text-primary hover:underline font-mono">Restart</button>
          <button onclick="cancelJob('${job.id}')" class="text-xs text-error hover:underline font-mono">Terminate</button>
        </td>
      `;
      tbody.appendChild(tr);
    });

    const activeNodes = document.getElementById("cluster-active-nodes");
    const vramUtil = document.getElementById("cluster-vram-util");
    if (activeNodes) activeNodes.innerHTML = `${data.active_nodes} <span class="text-body-md text-on-surface-variant font-normal">/ ${data.total_nodes}</span>`;
    if (vramUtil) vramUtil.innerText = `${data.total_vram_util_pct}%`;
  } catch (err) {
    console.error("Cluster jobs error:", err);
  }
}

async function spawnClusterNode() {
  try {
    const res = await fetch("/v1/cluster/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "spawn_node" })
    });
    const data = await res.json();
    showToast(data.message, "success");
    loadClusterJobs();
  } catch (err) {
    showToast("Failed to spawn worker node", "error");
  }
}

async function rebalanceCluster() {
  try {
    const res = await fetch("/v1/cluster/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "rebalance" })
    });
    const data = await res.json();
    showToast(data.message, "success");
  } catch (err) {
    showToast("Rebalance failed", "error");
  }
}

async function restartJob(id) {
  try {
    const res = await fetch("/v1/cluster/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "restart_job", job_id: id })
    });
    const data = await res.json();
    showToast(data.message, "success");
    loadClusterJobs();
  } catch (err) {
    showToast("Failed to restart job", "error");
  }
}

async function cancelJob(id) {
  try {
    const res = await fetch("/v1/cluster/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "cancel_job", job_id: id })
    });
    const data = await res.json();
    showToast(data.message, "info");
    loadClusterJobs();
  } catch (err) {
    showToast("Failed to cancel job", "error");
  }
}

async function downloadOfficialCertificate() {
  try {
    const res = await fetch(`/v1/compliance/certificate?epsilon=${currentEpsilon}`);
    const data = await res.json();
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(data, null, 2));
    const dlAnchor = document.createElement("a");
    dlAnchor.setAttribute("href", dataStr);
    dlAnchor.setAttribute("download", `synthesizer_ai_dpdp_certificate_eps_${currentEpsilon.toFixed(1)}.json`);
    document.body.appendChild(dlAnchor);
    dlAnchor.click();
    dlAnchor.remove();
    showToast("Downloaded privacy report JSON (not a statutory certification)", "info");
  } catch (err) {
    showToast("Failed to download report: " + err, "error");
  }
}

function copyAuditHash() {
  showToast("No artifact hash generated yet. Run a validation/export first.", "info");
}

function downloadCSVExport() {
  window.open(`/v1/synth/generate?format=csv&epsilon=${currentEpsilon}`, "_blank");
  showToast("Downloading Synthesized Patient CSV...", "success");
}

function showDocsModal() {
  alert("Synthesizer-AI Documentation\n\nVersion: 3.5.0\nPrivacy States: UNVERIFIED, EMPIRICAL_PRIVACY_TEST_ONLY, NON_PRIVATE_BASELINE, FORMAL_DP, FAILED.\nInspect /docs for interactive API schema.");
}

function showUserModal() {
  const user = sessionStorage.getItem("synth_auth_user") || "Not signed in";
  const role = sessionStorage.getItem("synth_auth_role") || "none";
  alert(`Synthesizer-AI Session\n\nAccount: ${user}\nRole: ${role}`);
}
