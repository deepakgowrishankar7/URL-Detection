let currentScan = null;
let lastBatchResults = [];

const VIEW_META = {
  inspector: ["URL Inspector", "Live URL Threat Inspector", "3-layer calibrated risk scoring, SHAP attribution & SSRF-hardened network probes"],
  batch: ["Batch & SMS", "Batch & Message Link Triage", "Extract defanged or hidden URLs from SMS/emails or scan CSV lists up to 250 URLs"],
  qr: ["QR Scanner", "QR Code ('Quishing') Pre-Visit Scanner", "Decode QR payloads safely with OpenCV before visiting on any device"],
  analytics: ["Threat Analytics", "SOC Threat Analytics", "Live scan volume, risk trends, top triggered attack vectors & analyst audit history"],
  observatory: ["Model Observatory", "ML Model Observatory", "Domain-disjoint benchmarks, 2026 blind holdout, HTTPS bias ablation & adversarial testing"],
};

const FEATURE_LABELS = {
  ngram_log_odds: "Subword N-Gram Signal",
  special_char_count: "Special Characters",
  host_entropy: "Hostname Entropy",
  host_hyphen_count: "Hostname Hyphens",
  path_length: "Path Length",
  url_length: "Total URL Length",
  host_length: "Hostname Length",
  query_length: "Query Length",
  path_to_url_ratio: "Path-to-URL Ratio",
  subdomain_count: "Subdomain Depth",
  host_dot_count: "Hostname Dots",
  path_slash_count: "Path Directory Depth",
  query_param_count: "Query Parameters",
  digit_count: "Digit Count",
  digit_ratio: "URL Digit Ratio",
  host_digit_ratio: "Hostname Digit Ratio",
  percent_encoded_count: "Percent Encoding (%XX)",
  url_entropy: "Full URL Entropy",
  path_entropy: "Path Entropy",
  longest_token_length: "Longest Token Length",
  long_consonant_runs: "Random Consonant Runs",
  brand_impersonation_score: "Brand Lookalike Score",
  brand_in_subdomain_or_path: "Brand in Subdomain/Path",
  suspicious_keyword_count: "Lure Keyword Count",
  has_suspicious_tld: "High-Abuse TLD",
};

const TIER_COLORS = {
  Low: "#10b981",
  Moderate: "#f59e0b",
  High: "#f97316",
  Critical: "#ef4444",
};

function isLightTheme() {
  return document.documentElement.getAttribute("data-theme") === "light";
}

function getPlotlyBase() {
  const light = isLightTheme();
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: light ? "#0f172a" : "#e2e8f0", family: "Inter, Segoe UI, system-ui, sans-serif", size: 12 },
    margin: { t: 22, r: 18, b: 40, l: 50 },
  };
}

function getGridColor() {
  return isLightTheme() ? "rgba(15,23,42,0.08)" : "rgba(255,255,255,0.06)";
}

function getAccentColor() {
  return isLightTheme() ? "#2563eb" : "#3b82f6";
}

function applyTheme(theme) {
  const clean = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", clean);
  localStorage.setItem("phishguard_theme", clean);
  const icon = document.getElementById("theme-toggle-icon");
  const label = document.getElementById("theme-toggle-label");
  if (icon && label) {
    icon.textContent = clean === "light" ? "🌙" : "☀️";
    label.textContent = clean === "light" ? "Dark" : "Light";
  }
}

function refreshVisibleChartsForTheme() {
  if (currentScan) {
    renderRiskGauge(currentScan.risk_score, currentScan.risk_tier);
    renderShapChart(currentScan.reasons);
  }
  if (lastBatchResults.length) {
    renderBatchTierBar(lastBatchResults);
  }
  const activeTab = document.querySelector(".nav-item.active")?.dataset.tab;
  if (activeTab === "analytics") loadAnalyticsView();
  if (activeTab === "observatory") loadObservatoryView();
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

async function fetchJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || `Request failed (${resp.status})`);
  return data;
}

function switchTab(tabId) {
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
  const [crumb, title, sub] = VIEW_META[tabId] || VIEW_META.inspector;
  document.getElementById("crumb-view").textContent = crumb;
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;

  if (tabId === "analytics") loadAnalyticsView();
  if (tabId === "observatory") loadObservatoryView();
}

function initNavigation() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".mode-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      document.getElementById("scan-mode").value = pill.dataset.mode;
    });
  });

  const urlInput = document.getElementById("url-input");
  const clearBtn = document.getElementById("clear-url-btn");
  urlInput.addEventListener("input", () => clearBtn.classList.toggle("hidden", !urlInput.value));
  clearBtn.addEventListener("click", () => {
    urlInput.value = "";
    clearBtn.classList.add("hidden");
    urlInput.focus();
  });
}

async function loadHealth() {
  try {
    const h = await fetchJson("/api/v1/health");
    document.getElementById("model-pill").textContent = `Champion: ${h.champion_model}`;
    const feeds = h.feed_stats || {};
    document.getElementById("feeds-pill").textContent =
      `OpenPhish (${feeds.openphish || 0}) · Tranco (${(feeds.tranco || 0).toLocaleString()})`;
  } catch {
    document.getElementById("model-pill").textContent = "Engine: Offline";
  }
}

function renderRiskGauge(score, tier) {
  const color = TIER_COLORS[tier] || "#3b82f6";
  const light = isLightTheme();
  Plotly.newPlot("risk-gauge-chart", [{
    type: "indicator",
    mode: "gauge+number",
    value: score,
    number: { suffix: " / 100", font: { size: 32, color: light ? "#0f172a" : "#ffffff" } },
    gauge: {
      axis: { range: [0, 100], tickwidth: 1, tickcolor: light ? "#94a3b8" : "#475569" },
      bar: { color, thickness: 0.28 },
      bgcolor: light ? "#eef2f8" : "#1a1f2e",
      borderwidth: 0,
      steps: [
        { range: [0, 24], color: light ? "rgba(16,185,129,0.10)" : "rgba(16,185,129,0.12)" },
        { range: [24, 54], color: light ? "rgba(245,158,11,0.10)" : "rgba(245,158,11,0.12)" },
        { range: [54, 79], color: light ? "rgba(249,115,22,0.10)" : "rgba(249,115,22,0.12)" },
        { range: [79, 100], color: light ? "rgba(239,68,68,0.12)" : "rgba(239,68,68,0.14)" },
      ],
    },
  }], {
    ...getPlotlyBase(),
    margin: { t: 18, r: 34, b: 10, l: 34 },
  }, { responsive: true, displayModeBar: false });
}

function renderShapChart(reasons) {
  const top = (reasons || []).slice(0, 7).reverse();
  if (!top.length) {
    Plotly.purge("shap-chart");
    return;
  }
  const xs = top.map((r) => r.impact_points);
  const minX = Math.min(0, ...xs);
  const maxX = Math.max(0, ...xs);
  const pad = Math.max(6, (maxX - minX) * 0.22);

  Plotly.newPlot("shap-chart", [{
    type: "bar",
    orientation: "h",
    x: xs,
    y: top.map((r) => FEATURE_LABELS[r.feature] || r.category),
    text: top.map((r) => `${r.impact_points >= 0 ? "+" : ""}${r.impact_points}`),
    textposition: "outside",
    cliponaxis: false,
    marker: {
      color: top.map((r) => (r.direction === "risk" ? "#ef4444" : "#10b981")),
      line: { width: 0 },
    },
    hovertext: top.map((r) => r.summary),
    hoverinfo: "text+x",
  }], {
    ...getPlotlyBase(),
    margin: { t: 10, r: 46, b: 36, l: 10 },
    xaxis: {
      title: "Impact Points",
      range: [minX < 0 ? minX - pad : 0, maxX > 0 ? maxX + pad : 2],
      gridcolor: getGridColor(),
      zerolinecolor: "#64748b",
    },
    yaxis: {
      automargin: true,
      ticks: "outside",
      ticklen: 10,
      tickcolor: "rgba(0,0,0,0)",
      gridcolor: "rgba(0,0,0,0)",
    },
  }, { responsive: true, displayModeBar: false });
}

function renderTelemetryCards(tele, mode) {
  const section = document.getElementById("telemetry-section");
  if (mode !== "deep" || !tele) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");
  document.getElementById("telemetry-guard-badge").textContent = tele.ssrf_blocked
    ? `SSRF Guard Blocked: ${tele.safety_reason}`
    : `Public IP Validated (${(tele.resolved_ips || []).join(", ") || "N/A"})`;

  const dns = tele.dns || {};
  document.getElementById("tele-dns").innerHTML = `
    <div class="tele-title"><span class="anatomy-dot ${dns.ok ? "dot-safe" : "dot-warn"}"></span>DNS ${dns.ok ? "Resolved" : "Unresolved"}</div>
    <div>A: ${escapeHtml((dns.a_records || []).slice(0, 2).join(", ") || "—")}</div>
    <div>MX: ${dns.mx_records?.length ? "Present" : "None"} · SPF: ${dns.has_spf ? "Yes" : "No"}</div>
    <div>Min TTL: ${dns.min_ttl != null ? dns.min_ttl + "s" : "—"}</div>
  `;

  const rdap = tele.rdap || {};
  const age = rdap.domain_age_days;
  const rdapDot = age == null ? "dot-neutral" : age < 30 ? "dot-danger" : "dot-safe";
  document.getElementById("tele-rdap").innerHTML = `
    <div class="tele-title"><span class="anatomy-dot ${rdapDot}"></span>RDAP ${age != null ? age.toLocaleString() + " days" : "Age Unknown"}</div>
    <div>Created: ${escapeHtml(rdap.creation_date || "—")}</div>
    <div>Registrar: ${escapeHtml(rdap.registrar || "—")}</div>
  `;

  const tls = tele.tls || {};
  const tlsDot = !tls.ok ? "dot-neutral" : (tls.tls_valid && !tls.self_signed ? "dot-safe" : "dot-danger");
  document.getElementById("tele-tls").innerHTML = `
    <div class="tele-title"><span class="anatomy-dot ${tlsDot}"></span>SSL ${tls.ok ? (tls.tls_valid ? "Trusted" : "Untrusted") : "N/A"}</div>
    <div>Self-Signed: ${tls.self_signed ? "YES (Risk)" : "No"}</div>
    <div>Cert Age: ${tls.cert_age_days != null ? tls.cert_age_days + " days" : "—"} · SAN: ${tls.san_count ?? "—"}</div>
  `;

  const redir = tele.redirects || {};
  const redirDot = redir.cross_domain_redirect ? "dot-warn" : "dot-safe";
  const hops = (redir.hops || [])
    .map((h) => `<div>#${h.hop} [${h.status ?? "ERR"}] ${escapeHtml(h.registered_domain || "")}</div>`)
    .join("");
  document.getElementById("tele-redirects").innerHTML = `
    <div class="tele-title"><span class="anatomy-dot ${redirDot}"></span>Redirects ${redir.redirect_count || 0} hop(s)</div>
    <div>Cross-Domain: <strong>${redir.cross_domain_redirect ? "YES" : "No"}</strong></div>
    ${hops || "<div class='muted'>No redirect hops observed</div>"}
  `;
}

function formatCategoryForSentence(cat) {
  return String(cat || "")
    .split(" ")
    .map((w) => (/^(IDN|DNS|SSL|TLS|RDAP|URL|IP|TLD)$/i.test(w) ? w.toUpperCase() : w.toLowerCase()))
    .join(" ");
}

function buildExecutiveSummary(data) {
  const reasons = data.reasons || [];
  const topRisk = reasons.filter((r) => r.direction === "risk").slice(0, 2).map((r) => formatCategoryForSentence(r.category));
  const topTrust = reasons.filter((r) => r.direction === "trust").slice(0, 2).map((r) => formatCategoryForSentence(r.category));
  if (data.risk_tier === "Low") {
    const trustTxt = topTrust.length ? `driven by ${topTrust.join(" and ")}` : "with clean URL structure";
    const caveat = topRisk.length ? ` (outweighing minor ${topRisk[0]} cues)` : "";
    return `Safe verdict: ${trustTxt}${caveat}.`;
  }
  if (data.risk_tier === "Moderate") {
    return `Caution advised: mixed signals detected (${topRisk.join(", ") || "unusual URL structure"}); verify the domain before signing in.`;
  }
  const riskTxt = topRisk.length ? topRisk.join(" and ") : "multiple phishing indicators";
  return `High-risk verdict: strong ${riskTxt} signals indicate this link is likely malicious.`;
}

function renderEvidenceList(data) {
  const reasons = data.reasons || [];
  document.getElementById("evidence-summary").textContent = buildExecutiveSummary(data);
  document.getElementById("evidence-count-pill").textContent = `${reasons.length} SIGNALS`;

  const listEl = document.getElementById("reasons-list");
  listEl.scrollTop = 0;
  listEl.innerHTML = reasons
    .map((r) => `
      <li class="ev-row ${r.direction}">
        <div class="ev-body">
          <span class="ev-cat-tag">${escapeHtml(r.category)}</span>
          <span class="ev-text">${escapeHtml(r.summary)}</span>
        </div>
        <span class="ev-pts">${r.impact_points >= 0 ? "+" : ""}${r.impact_points} ${r.direction === "risk" ? "Risk" : "Safe"}</span>
      </li>
    `)
    .join("") || "<li class='ev-row'><span class='ev-text'>No notable risk anomalies triggered.</span></li>";
}

function displaySingleScan(data) {
  currentScan = data;
  document.getElementById("scan-empty-state").classList.add("hidden");
  document.getElementById("scan-results").classList.remove("hidden");
  document.getElementById("fb-status").textContent = "";

  const banner = document.getElementById("verdict-banner");
  banner.className = `verdict-banner banner-${data.risk_tier}`;

  const tierBadge = document.getElementById("tier-badge");
  tierBadge.textContent = `${data.risk_tier} · ${data.label}`;
  tierBadge.className = `tier-badge tier-${data.risk_tier}`;

  document.getElementById("verdict-label").textContent = `Score ${data.risk_score} / 100`;
  document.getElementById("defanged-url-text").textContent = data.defanged_url;
  document.getElementById("mode-used-tag").textContent = data.mode === "deep" ? "DEEP LIVE INFERENCE" : "OFFLINE FAST INFERENCE";

  document.getElementById("ml-prob-val").textContent = `${(data.ml_probability * 100).toFixed(1)}%`;
  const covVal = data.coverage_ratio ?? 1;
  document.getElementById("coverage-val").textContent = `${Math.round(covVal * 100)}%`;
  document.getElementById("latency-val").textContent = `${data.latency_ms} ms`;
  document.getElementById("reg-domain-badge").textContent = `eTLD+1: ${data.registered_domain || "N/A"}`;

  renderRiskGauge(data.risk_score, data.risk_tier);
  renderShapChart(data.reasons);

  const strip = document.getElementById("anatomy-strip");
  const details = document.getElementById("anatomy-details");
  strip.innerHTML = "";
  details.innerHTML = "";
  (data.url_anatomy || []).forEach((seg) => {
    const chip = document.createElement("span");
    chip.className = `seg-chip seg-${seg.status}`;
    chip.textContent = seg.text;
    chip.title = `${seg.role}: ${seg.note}`;
    strip.appendChild(chip);

    const tile = document.createElement("div");
    tile.className = "anatomy-tile";
    tile.innerHTML = `
      <div class="anatomy-head">
        <span class="anatomy-dot dot-${seg.status}"></span>
        <span>${escapeHtml(seg.role)}</span>
      </div>
      <span class="note">${escapeHtml(seg.note)}</span>
    `;
    details.appendChild(tile);
  });

  document.getElementById("ngram-chips").innerHTML = (data.top_ngrams || [])
    .map((ng) => `<span class="ngram-chip ${ng.weight >= 0 ? "pos" : "neg"}">${escapeHtml(ng.token)} (${ng.weight >= 0 ? "+" : ""}${ng.weight})</span>`)
    .join("") || "<span class='muted'>No significant n-grams</span>";

  renderEvidenceList(data);
  renderTelemetryCards(data.telemetry, data.mode);
}

async function runSingleScan(url, mode) {
  const errBox = document.getElementById("scan-error");
  const btn = document.getElementById("scan-btn");
  errBox.classList.add("hidden");
  btn.disabled = true;
  btn.textContent = "Inspecting...";
  try {
    const data = await fetchJson("/api/v1/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, mode }),
    });
    displaySingleScan(data);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze URL";
  }
}

function renderBatchTierBar(results) {
  const counts = {};
  results.forEach((r) => { counts[r.risk_tier] = (counts[r.risk_tier] || 0) + 1; });
  const tiers = ["Low", "Moderate", "High", "Critical"];
  const vals = tiers.map((t) => counts[t] || 0);
  Plotly.newPlot("batch-tier-chart", [{
    type: "bar",
    x: tiers,
    y: vals,
    text: vals.map(String),
    textposition: "outside",
    cliponaxis: false,
    marker: { color: tiers.map((t) => TIER_COLORS[t]) },
  }], {
    ...getPlotlyBase(),
    margin: { t: 24, r: 12, b: 32, l: 36 },
    yaxis: { gridcolor: getGridColor() },
  }, { responsive: true, displayModeBar: false });
}

function renderBatchResults(data, elapsedSec) {
  lastBatchResults = data.results || [];
  document.getElementById("batch-results-card").classList.remove("hidden");

  const metaParts = [];
  if (data.detected_column) metaParts.push(`Column: ${data.detected_column}`);
  if (elapsedSec != null) metaParts.push(`Completed in ${elapsedSec.toFixed(1)}s`);
  if (data.error_count) metaParts.push(`${data.error_count} skipped`);
  document.getElementById("batch-meta-note").textContent = metaParts.join(" · ");

  document.getElementById("batch-summary-stats").innerHTML = `
    <div class="kpi-card"><span class="muted">URLs Scanned</span><div class="kpi-val">${data.scanned_count}</div></div>
    <div class="kpi-card"><span class="muted">Avg Risk Score</span><div class="kpi-val">${data.avg_risk_score} / 100</div></div>
  `;

  renderBatchTierBar(lastBatchResults);

  document.getElementById("batch-table-body").innerHTML = lastBatchResults
    .map((r) => `
      <tr>
        <td class="mono-cell">${escapeHtml(r.defanged_url)}</td>
        <td>${escapeHtml(r.registered_domain)}</td>
        <td><strong>${r.risk_score}</strong></td>
        <td><span class="tier-badge tier-${r.risk_tier}">${r.risk_tier}</span></td>
        <td>${escapeHtml((r.reasons?.[0]?.summary) || "Normal")}</td>
        <td>${r.latency_ms} ms</td>
      </tr>
    `)
    .join("");
}

async function submitFeedback(label) {
  if (!currentScan) return;
  try {
    await fetchJson("/api/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scan_id: currentScan.scan_id,
        defanged_url: currentScan.defanged_url,
        predicted_tier: currentScan.risk_tier,
        predicted_score: currentScan.risk_score,
        analyst_label: label,
      }),
    });
    document.getElementById("fb-status").textContent = `Saved as ${label}`;
  } catch (err) {
    document.getElementById("fb-status").textContent = err.message;
  }
}

async function loadHistoryTable() {
  const tier = document.getElementById("history-tier-filter").value;
  const data = await fetchJson(`/api/v1/history?limit=40&tier=${encodeURIComponent(tier)}`);
  const tbody = document.getElementById("history-table-body");
  tbody.innerHTML = (data.items || [])
    .map((row) => `
      <tr data-scan-id="${row.id}">
        <td>${escapeHtml(row.created_at.slice(0, 19).replace("T", " "))}</td>
        <td class="mono-cell">${escapeHtml(row.defanged_url)}</td>
        <td>${escapeHtml(row.mode)}</td>
        <td><strong>${row.risk_score}</strong></td>
        <td><span class="tier-badge tier-${row.risk_tier}">${row.risk_tier}</span></td>
        <td>${escapeHtml(row.top_reason)}</td>
      </tr>
    `)
    .join("") || "<tr><td colspan='6' class='muted'>No scans recorded yet.</td></tr>";

  tbody.querySelectorAll("tr[data-scan-id]").forEach((tr) => {
    tr.addEventListener("click", async () => {
      const detail = await fetchJson(`/api/v1/scan/${tr.dataset.scanId}`);
      switchTab("inspector");
      displaySingleScan(detail);
    });
  });
}

async function loadAnalyticsView() {
  const analytics = await fetchJson("/api/v1/analytics");
  const fbTotal = Object.values(analytics.feedback_counts || {}).reduce((a, b) => a + b, 0);

  document.getElementById("analytics-kpis").innerHTML = `
    <div class="kpi-card"><span class="muted">Total Logged Scans</span><div class="kpi-val">${analytics.total_scans}</div></div>
    <div class="kpi-card"><span class="muted">Avg Risk Score</span><div class="kpi-val">${analytics.avg_risk_score}</div></div>
    <div class="kpi-card"><span class="muted">Avg Scan Latency</span><div class="kpi-val">${analytics.avg_latency_ms} ms</div></div>
    <div class="kpi-card"><span class="muted">Analyst Labels</span><div class="kpi-val">${fbTotal}</div></div>
  `;

  const tc = analytics.tier_counts || {};
  const tierLabels = Object.keys(tc);
  Plotly.newPlot("analytics-tier-chart", [{
    type: "pie",
    hole: 0.58,
    labels: tierLabels,
    values: tierLabels.map((k) => tc[k]),
    textinfo: "label+percent",
    automargin: true,
    marker: { colors: tierLabels.map((k) => TIER_COLORS[k] || "#3b82f6") },
  }], { ...getPlotlyBase(), margin: { t: 36, r: 24, b: 28, l: 24 } }, { responsive: true, displayModeBar: false });

  const tac = analytics.tactic_counts || {};
  const tacKeys = Object.keys(tac);
  Plotly.newPlot("analytics-tactics-chart", [{
    type: "bar",
    x: tacKeys,
    y: tacKeys.map((k) => tac[k]),
    marker: { color: getAccentColor() },
  }], {
    ...getPlotlyBase(),
    xaxis: { gridcolor: getGridColor() },
    yaxis: { title: "Triggers", gridcolor: getGridColor() },
  }, { responsive: true, displayModeBar: false });

  const tl = analytics.timeline || [];
  Plotly.newPlot("analytics-timeline-chart", [{
    type: "scatter",
    mode: "lines+markers",
    x: tl.map((t) => t.created_at.slice(11, 19)),
    y: tl.map((t) => t.risk_score),
    line: { color: getAccentColor(), width: 2 },
    marker: { color: tl.map((t) => TIER_COLORS[t.risk_tier] || getAccentColor()), size: 8 },
    fill: "tozeroy",
    fillcolor: isLightTheme() ? "rgba(37,99,235,0.09)" : "rgba(59,130,246,0.10)",
  }], {
    ...getPlotlyBase(),
    margin: { t: 20, r: 34, b: 40, l: 50 },
    xaxis: { title: "Scan Time (UTC)", gridcolor: getGridColor() },
    yaxis: { title: "Risk Score", range: [0, 105], gridcolor: getGridColor() },
  }, { responsive: true, displayModeBar: false });

  await loadHistoryTable();
}

async function loadObservatoryView() {
  const metrics = await fetchJson("/api/v1/model-observatory");
  if (!metrics || !metrics.benchmarks) return;

  const champ = metrics.champion_model;
  document.getElementById("obs-champion-pill").textContent = `Champion: ${champ}`;

  const champBench = metrics.benchmarks.find((b) => b.model === champ);
  if (champBench) {
    document.getElementById("obs-roc-pill").textContent = `AUC ${champBench.test_grouped.roc_auc.toFixed(3)}`;
    document.getElementById("obs-pr-pill").textContent = `AP ${champBench.test_grouped.pr_auc.toFixed(3)}`;
  }

  document.getElementById("benchmark-table-body").innerHTML = metrics.benchmarks
    .map((b) => `
      <tr>
        <td><strong>${escapeHtml(b.model)}</strong>${b.model === champ ? '<span class="winner-badge">CHAMPION</span>' : ""}</td>
        <td>${b.test_grouped.pr_auc.toFixed(4)}</td>
        <td>${b.test_grouped.roc_auc.toFixed(4)}</td>
        <td>${(b.test_grouped.recall_at_1pct_fpr * 100).toFixed(2)}%</td>
        <td>${b.test_grouped.brier_score.toFixed(4)}</td>
        <td>${b.blind_2026.pr_auc.toFixed(4)}</td>
        <td>${b.latency_ms_per_url} ms</td>
      </tr>
    `)
    .join("");

  Plotly.newPlot("obs-roc-chart", Object.entries(metrics.roc_curves || {}).map(([name, c]) => ({
    type: "scatter", mode: "lines", name: `${name} (${c.auc.toFixed(3)})`, x: c.fpr, y: c.tpr,
  })), {
    ...getPlotlyBase(),
    xaxis: { title: "False Positive Rate", gridcolor: getGridColor() },
    yaxis: { title: "True Positive Rate", gridcolor: getGridColor() },
  }, { responsive: true, displayModeBar: false });

  Plotly.newPlot("obs-pr-chart", Object.entries(metrics.pr_curves || {}).map(([name, c]) => ({
    type: "scatter", mode: "lines", name: `${name} (${c.auc.toFixed(3)})`, x: c.recall, y: c.precision,
  })), {
    ...getPlotlyBase(),
    xaxis: { title: "Recall", gridcolor: getGridColor() },
    yaxis: { title: "Precision", gridcolor: getGridColor() },
  }, { responsive: true, displayModeBar: false });

  Plotly.newPlot("obs-cal-chart", [
    { type: "scatter", mode: "lines", name: "Perfect", x: [0, 1], y: [0, 1], line: { dash: "dash", color: "#64748b" } },
    ...Object.entries(metrics.calibration_curves || {}).map(([name, c]) => ({
      type: "scatter", mode: "lines+markers", name: `${name} (${c.brier.toFixed(3)})`, x: c.mean_predicted, y: c.fraction_positive,
    })),
  ], {
    ...getPlotlyBase(),
    xaxis: { title: "Mean Predicted Prob", gridcolor: getGridColor() },
    yaxis: { title: "Observed Positive Rate", gridcolor: getGridColor() },
  }, { responsive: true, displayModeBar: false });

  const topImp = [...(metrics.top_features || [])].reverse();
  Plotly.newPlot("obs-imp-chart", [{
    type: "bar",
    orientation: "h",
    x: topImp.map((i) => +(i.importance * 100).toFixed(1)),
    y: topImp.map((i) => FEATURE_LABELS[i.feature] || i.feature),
    text: topImp.map((i) => `${(i.importance * 100).toFixed(1)}%`),
    textposition: "outside",
    cliponaxis: false,
    marker: { color: getAccentColor() },
  }], {
    ...getPlotlyBase(),
    margin: { t: 12, r: 52, b: 36, l: 10 },
    xaxis: { title: "Global SHAP Share (%)", type: "log", tickvals: [1, 2, 5, 10, 25, 50, 100], ticktext: ["1%", "2%", "5%", "10%", "25%", "50%", "100%"], gridcolor: getGridColor() },
    yaxis: { automargin: true },
  }, { responsive: true, displayModeBar: false });

  const abl = metrics.ablation_https_audit || {};
  const wH = abl.with_is_https_blind_2026 || {};
  const pA = abl.protocol_agnostic_blind_2026 || {};
  document.getElementById("ablation-box").innerHTML = `
    <p class="muted">Dropping <code>is_https</code> eliminates legacy protocol bias on 2026 phishing URLs—cutting missed attacks from <strong>${wH.confusion_matrix?.fn ?? 0}</strong> down to <strong>${pA.confusion_matrix?.fn ?? 0}</strong>:</p>
    <div class="ablation-grid">
      <div class="ablation-panel">
        <h4>With <code>is_https</code></h4>
        <div>F1 Score: <strong>${(wH.f1 || 0).toFixed(4)}</strong></div>
        <div>Accuracy: <strong>${((wH.accuracy || 0) * 100).toFixed(2)}%</strong></div>
        <div>Calibration ECE: <strong>${(wH.ece || 0).toFixed(4)}</strong></div>
      </div>
      <div class="ablation-panel winner">
        <h4>Protocol-Agnostic <span class="winner-badge">DEPLOYED</span></h4>
        <div>F1 Score: <strong>${(pA.f1 || 0).toFixed(4)}</strong></div>
        <div>Accuracy: <strong>${((pA.accuracy || 0) * 100).toFixed(2)}%</strong></div>
        <div>Calibration ECE: <strong>${(pA.ece || 0).toFixed(4)}</strong></div>
      </div>
    </div>
  `;

  document.getElementById("adversarial-table-body").innerHTML = (metrics.adversarial_robustness || [])
    .map((r) => `
      <tr>
        <td>${escapeHtml(r.attack_transform)}</td>
        <td><strong>${r.detection_rate_pct}%</strong></td>
        <td class="${r.retention_delta_pct >= 0 ? "delta-pos" : "delta-neg"}">${r.retention_delta_pct >= 0 ? "+" : ""}${r.retention_delta_pct}%</td>
      </tr>
    `)
    .join("");
}

function wireDropzone(zoneId, inputId, nameId, clearBtnId, defaultLabel, onFileSelected) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  const nameEl = document.getElementById(nameId);
  const clearBtn = document.getElementById(clearBtnId);

  function updateDisplay() {
    const f = input.files && input.files[0];
    if (f) {
      const kb = Math.max(1, Math.round(f.size / 1024));
      nameEl.textContent = `Selected: ${f.name} (${kb} KB)`;
      zone.classList.add("has-file");
      clearBtn.classList.remove("hidden");
      if (onFileSelected) onFileSelected(f);
    } else {
      nameEl.textContent = defaultLabel;
      zone.classList.remove("has-file");
      clearBtn.classList.add("hidden");
    }
  }

  zone.addEventListener("click", (e) => {
    if (e.target === clearBtn || clearBtn.contains(e.target)) return;
    input.click();
  });
  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", updateDisplay);

  clearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    input.value = "";
    updateDisplay();
  });

  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) {
      const dt = new DataTransfer();
      dt.items.add(e.dataTransfer.files[0]);
      input.files = dt.files;
      updateDisplay();
    }
  });
}

window.addEventListener("DOMContentLoaded", () => {
  applyTheme(localStorage.getItem("phishguard_theme") || "dark");
  document.getElementById("theme-toggle-btn").addEventListener("click", () => {
    const next = isLightTheme() ? "dark" : "light";
    applyTheme(next);
    refreshVisibleChartsForTheme();
  });

  wireDropzone(
    "batch-dropzone",
    "batch-file-input",
    "batch-file-name",
    "batch-file-clear",
    "Auto-detects URL / Website column in CSV files"
  );
  wireDropzone(
    "qr-dropzone",
    "qr-file-input",
    "qr-file-name",
    "qr-file-clear",
    "Supports PNG, JPG, WEBP screenshots or photos",
    (file) => {
      document.getElementById("qr-preview-img").src = URL.createObjectURL(file);
    }
  );

  initNavigation();
  loadHealth();

  document.getElementById("single-scan-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const url = document.getElementById("url-input").value.trim();
    const mode = document.getElementById("scan-mode").value;
    if (url) runSingleScan(url, mode);
  });

  document.querySelectorAll(".scenario-pill[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById("url-input");
      input.value = btn.dataset.preset;
      document.getElementById("clear-url-btn").classList.remove("hidden");
      runSingleScan(btn.dataset.preset, document.getElementById("scan-mode").value);
    });
  });

  document.getElementById("copy-defang-btn").addEventListener("click", async () => {
    const txt = document.getElementById("defanged-url-text").textContent;
    if (!txt) return;
    await navigator.clipboard.writeText(txt);
    const btn = document.getElementById("copy-defang-btn");
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = "Copy"; }, 1400);
  });

  document.getElementById("fb-benign-btn").addEventListener("click", () => submitFeedback("benign"));
  document.getElementById("fb-phish-btn").addEventListener("click", () => submitFeedback("phishing"));

  document.getElementById("sync-feeds-btn").addEventListener("click", async (e) => {
    const btn = e.target;
    btn.disabled = true;
    btn.textContent = "Syncing...";
    try {
      await fetchJson("/api/v1/feeds/sync", { method: "POST" });
      await loadHealth();
    } finally {
      btn.disabled = false;
      btn.textContent = "Refresh Threat Feeds";
    }
  });

  document.getElementById("load-sms-demo-btn").addEventListener("click", () => {
    document.getElementById("text-extract-input").value =
      "ALERT: Your HDFC KYC is suspended today. Verify immediately at hxxps://hdfc-kyc-update[.]xyz/login?ref=991 or view official portal https://www.hdfcbank.com/";
  });

  let batchTimerId = null;

  async function executeBatchAction(triggerBtn, busyLabel, defaultLabel, titleText, subText, fn) {
    const progressEl = document.getElementById("batch-progress");
    const errEl = document.getElementById("batch-error");
    const elapsedEl = document.getElementById("batch-elapsed");
    const batchBtn = document.getElementById("run-batch-btn");
    const extractBtn = document.getElementById("extract-text-btn");

    errEl.classList.add("hidden");
    document.getElementById("batch-status-title").textContent = titleText;
    document.getElementById("batch-status-sub").textContent = subText;
    elapsedEl.textContent = "0.0s";
    progressEl.classList.remove("hidden");

    batchBtn.disabled = true;
    extractBtn.disabled = true;
    triggerBtn.textContent = busyLabel;

    const t0 = performance.now();
    clearInterval(batchTimerId);
    batchTimerId = setInterval(() => {
      elapsedEl.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`;
    }, 100);

    try {
      const data = await fn();
      const elapsedSec = (performance.now() - t0) / 1000;
      renderBatchResults(data, elapsedSec);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      clearInterval(batchTimerId);
      progressEl.classList.add("hidden");
      batchBtn.disabled = false;
      extractBtn.disabled = false;
      triggerBtn.textContent = defaultLabel;
    }
  }

  document.getElementById("extract-text-btn").addEventListener("click", async () => {
    const text = document.getElementById("text-extract-input").value.trim();
    if (!text) return;
    const btn = document.getElementById("extract-text-btn");
    await executeBatchAction(
      btn,
      "Scanning...",
      "Extract & Scan",
      "Batch running...",
      "Extracting embedded URLs and scoring phishing risk",
      () => fetchJson("/api/v1/extract-text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, mode: "fast" }),
      })
    );
  });

  document.getElementById("run-batch-btn").addEventListener("click", async () => {
    const fileInput = document.getElementById("batch-file-input");
    const mode = document.getElementById("batch-mode").value;
    const btn = document.getElementById("run-batch-btn");

    if (fileInput.files.length > 0) {
      const file = fileInput.files[0];
      await executeBatchAction(
        btn,
        "Batch Running...",
        "Run Batch",
        `Batch running — ${file.name}`,
        `Scanning URLs in ${mode === "deep" ? "Deep Live" : "Fast Offline"} mode...`,
        () => {
          const fd = new FormData();
          fd.append("file", file);
          fd.append("mode", mode);
          return fetchJson("/api/v1/batch", { method: "POST", body: fd });
        }
      );
    } else {
      const urls = document.getElementById("batch-urls-input").value.trim();
      if (!urls) return;
      const lineCount = urls.split(/\r?\n/).filter((l) => l.trim()).length;
      await executeBatchAction(
        btn,
        "Batch Running...",
        "Run Batch",
        `Batch running (${lineCount} URL${lineCount === 1 ? "" : "s"})`,
        `Scanning URLs in ${mode === "deep" ? "Deep Live" : "Fast Offline"} mode...`,
        () => fetchJson("/api/v1/batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ urls, mode }),
        })
      );
    }
  });

  document.getElementById("export-csv-btn").addEventListener("click", async () => {
    const resp = await fetch("/api/v1/export-csv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ results: lastBatchResults }),
    });
    const blob = await resp.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "phishguard_batch_report.csv";
    a.click();
  });

  document.getElementById("scan-qr-btn").addEventListener("click", async () => {
    const fi = document.getElementById("qr-file-input");
    const err = document.getElementById("qr-error");
    const box = document.getElementById("qr-result-box");
    const btn = document.getElementById("scan-qr-btn");
    err.classList.add("hidden");
    box.classList.add("hidden");
    if (!fi.files.length) {
      err.textContent = "Please choose a QR code image first.";
      err.classList.remove("hidden");
      return;
    }
    const file = fi.files[0];
    document.getElementById("qr-preview-img").src = URL.createObjectURL(file);

    const fd = new FormData();
    fd.append("file", file);
    fd.append("mode", document.getElementById("qr-mode").value);
    btn.disabled = true;
    btn.textContent = "Decoding & Scanning...";
    try {
      const data = await fetchJson("/api/v1/scan-qr", { method: "POST", body: fd });
      box.classList.remove("hidden");
      document.getElementById("qr-decoded-text").textContent = (data.decoded_texts || []).join(" | ");
      document.getElementById("qr-scans-container").innerHTML = (data.results || [])
        .map((r) => `
          <div class="ev-row ${r.risk_score >= 55 ? "risk" : "trust"}" style="margin-top:8px;">
            <div class="ev-body">
              <span class="ev-cat-tag">${escapeHtml(r.risk_tier)}</span>
              <span class="ev-text">${escapeHtml(r.defanged_url)} — ${escapeHtml(r.reasons?.[0]?.summary || "")}</span>
            </div>
            <span class="ev-pts">${r.risk_score}/100</span>
          </div>
        `)
        .join("");
    } catch (e) {
      err.textContent = e.message;
      err.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "Decode & Inspect QR";
    }
  });

  document.getElementById("history-tier-filter").addEventListener("change", loadHistoryTable);

  const scrollTopBtn = document.getElementById("scroll-top-btn");
  window.addEventListener("scroll", () => {
    scrollTopBtn.classList.toggle("hidden", window.scrollY < 320);
  }, { passive: true });
  scrollTopBtn.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  window.addEventListener("resize", () => {
    document.querySelectorAll(".js-plotly-plot").forEach((el) => {
      try { Plotly.Plots.resize(el); } catch {}
    });
  });
});
