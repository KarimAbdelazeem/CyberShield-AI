/* =========================================================================
   CyberShield AI V2 - SOC console logic
   Module 5: talks to the FastAPI backend (/api/v1/...) and renders the data.
   Live operations use the backend; research snapshots are labeled separately.
   ========================================================================= */
(() => {
  "use strict";

  const API = "/api/v1";
  const REFRESH_MS = 3000;     // dashboard refresh interval
  const LIVE_MS = 2000;        // live traffic: send events every 2 s

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  const SCENARIO_LABELS = {
    normal: "Normal traffic", brute_force: "Brute Force", port_scan: "Port Scan",
    malware: "Malware", privilege_escalation: "Privilege Escalation",
    data_exfiltration: "Data Exfiltration",
  };
  const VIEW_TITLES = {
    overview: "SOC Overview", monitoring: "Live Monitoring", incidents: "Incidents",
    audit: "Response & Audit", simulation: "Attack Simulation", model: "AI Model Report", research: "Research Results",
  };
  const RISK_LEVELS = ["CRITICAL", "HIGH", "MEDIUM", "LOW"];
  const RISK_COLORS = { CRITICAL: "var(--red)", HIGH: "var(--orange)", MEDIUM: "var(--yellow)", LOW: "var(--green)" };
  const STATUS_CLASS = { OPEN: "st-new", INVESTIGATING: "st-investigating", RESOLVED: "st-resolved", FALSE_POSITIVE: "st-muted" };
  const RESPONSE_CLASS = { PENDING: "st-investigating", EXECUTED: "st-resolved", FAILED: "sev-critical", REJECTED: "st-muted", MANUAL_REVIEW: "st-new" };
  const PORT_NAMES = { 22: "SSH", 53: "DNS", 80: "HTTP", 443: "HTTPS", 445: "SMB", 3389: "RDP" };
  const RISK_PARTS = { severity: "Attack severity", confidence: "Model support", asset: "Asset importance", ioc: "Threat-intel match" };
  const FEATURE_LABELS = {
    failed_logins: "Failed logins", distinct_ports: "Distinct ports", connection_count: "Connections",
    bytes_out_mb: "Outbound MB", duration_s: "Duration", privilege_change: "Privilege change",
    suspicious_process: "Suspicious process", off_hours: "Off-hours", distinct_dest_hosts: "Distinct hosts",
  };

  const state = {
    user: loadUser(),
    view: "overview",
    stats: null,
    incidents: [],
    events: [],
    audit: [],
    model: null,
    online: null,
    refreshTimer: null,
    liveTimer: null,
    openIncidentId: null,
    lastSimulation: null,
  };

  // Recorded experiment snapshots from Karim's local terminal outputs.
  // Deliberately separate from live API metrics and original baseline reports.
  const RESEARCH = [
    {title:"Dataset distribution", context:"8,000 simulated events · six classes", source:"ai_detection/train.py · CLASS_COUNTS",
      metrics:["Events"], unit:"count", rows:[["Normal",5000],["Brute force",600],["Port scan",600],["Malware",600],["Privilege escalation",600],["Data exfiltration",600]],
      note:"Imbalanced synthetic dataset; the five attack categories each contain 600 generated events."},
    {title:"1 · Model comparison", context:"Validation set · 3 supervised classifiers", source:"research/results/validation_comparison.csv",
      metrics:["Accuracy","Macro F1","Attack recall","False positive rate"], rows:[["Random Forest",99.25,99.08,99.56,.93],["Histogram Gradient Boosting",98.83,98.55,98.22,.80],["Extra Trees",98.75,98.43,98,.80]], focus:"Random Forest",
      note:"Random Forest selected by validation macro F1; the independent simulation (seed 2027) yielded 99.04% accuracy and 98.81% macro F1."},
    {title:"2 · Hybrid detection", context:"Known-class binary test · seeds 2028–2029 · 16,000 events", source:"research/results/hybrid_summary.csv",
      metrics:["Accuracy","Binary F1","Attack recall","False positive rate"],rows:[["Original RF",98.86,98.48,99.07,1.27],["Original RF + IF",97.95,97.32,99.25,2.83],["Optimized RF",98.86,98.49,99.08,1.27],["Optimized Hybrid",98.87,98.50,99.08,1.26]],focus:"Optimized Hybrid",
      note:"Relative FPR reduction of 55.48% against the original OR hybrid; only one fewer false positive than optimized RF."},
    {title:"2b · False positives and misses", context:"Known-class binary test · two seeds · 16,000 events",source:"research/results/hybrid_comparison.csv",metrics:["False positives","False negatives"],unit:"count",rows:[["Original RF + IF",283,45],["Optimized Hybrid",126,55]],focus:"Optimized Hybrid",
      note:"157 fewer false alarms came with 10 additional missed attacks. Lower FPR is not universal superiority."},
    {title:"3 · Risk prioritization",context:"Same detected-alert pool · seeds 2030–2031",source:"research/results/risk_summary.csv",
      metrics:["Priority precision @50","Priority precision @100","Priority precision @250","Priority recall @250","NDCG @250"],rows:[["Original Risk",100,100,99.8,20.07,99.92],["Experimental Risk V2",100,100,99.8,20.07,99.86]],
      note:"Priority is defined by simulated attack class and asset importance. V2 separates evidence and impact but did not demonstrate a ranking improvement."},
    {title:"4 · Explainable AI",context:"Five example events · strongest RF attack-score contribution per attack",source:"Local explainability demo output · example-specific attributions",metrics:["Contribution (pp)"],unit:"pp",rows:[["Brute force · failed logins",48.80],["Port scan · destination hosts",35.45],["Malware · destination hosts",36.83],["Privilege escalation · privilege change",54.32],["Exfiltration · outbound data",57.63]],
      note:"Exact reference-based Shapley values from four normal reference samples. Not class averages; not an explanation of the complete hybrid decision."},
    {title:"5 · Withheld-class detection", context:"Five withheld-class folds · seeds 2032–2033",source:"research/results/unknown_attack_summary.csv",metrics:["Unknown recall","Known recall","False positive rate"],rows:[["Original RF",43.37,99.02,.92],["Original RF + IF",83.55,99.19,2.18],["Optimized RF",72.82,99.15,1.37],["Optimized Hybrid",74.48,99.16,1.41]],focus:"Optimized Hybrid",
      note:"A withheld simulated category is not a real zero-day threat."},
    {title:"5b · Withheld class comparison",context:"Experiment 5 · average across two test seeds",source:"research/results/unknown_attack_comparison.csv",metrics:["Original RF","Original RF + IF","Optimized RF","Optimized Hybrid"],rows:[["Brute force",34.42,56.17,75.75,82.34],["Port scan",99.92,99.92,99.92,99.92],["Malware",.25,90.42,85.92,86.17],["Privilege escalation",5.17,79.84,25.17,26.34],["Data exfiltration",77.08,91.42,77.34,77.67]],note:"Withheld attack recall per category, rounded from the displayed seed results; verify against the original CSV before publication."},
    {title:"6 · Adaptive dual thresholds", context:"Five withheld-class folds · seeds 2034–2035",source:"Advanced optimization terminal results",metrics:["Unknown recall","Known recall","False positive rate"],rows:[["Original RF",44.80,99.10,.91],["Original RF + IF",84.13,99.28,2.55],["Optimized RF",73.42,99.28,1.45],["Previous Hybrid V2",75.18,99.29,1.52],["Advanced Hybrid V2",79.28,99.08,1.47]],focus:"Advanced Hybrid V2",
      note:"Higher withheld-class recall versus the previous optimized hybrid, with a small known-class recall decrease."},
    {title:"6b · Withheld attack types",context:"Experiment 6 · per-class average",source:"Per-class terminal results",metrics:["Previous V2 recall","Advanced V2 recall"],rows:[["Brute force",82.25,58.25],["Port scan",99.92,99.92],["Malware",86.50,85.67],["Privilege escalation",27.42,68.50],["Data exfiltration",79.83,84.08]],
      note:"Privilege escalation improved substantially; brute force detection declined. No blanket per-class improvement."},
    {title:"7 · Anomaly-model selection",context:"Five withheld-class folds · seeds 2038–2039 · 60/20/20 development split",source:"Anomaly-selection terminal results",metrics:["Unknown recall","Known recall","False positive rate"],rows:[["Original RF",52.37,98.79,.77],["Original RF + IF",90.15,99.06,2.41],["Advanced IF Hybrid",75.20,98.90,1.13],["Selected Advanced V2",88.73,97.94,.97]],focus:"Selected Advanced V2",
      note:"One-Class SVM selected in all five validation folds. Reduced false alarms relative to original RF+IF, with lower known-class recall."},
    {title:"8 · Strict threshold comparison",context:"Five withheld-class folds · seeds 2042–2043",source:"Strict threshold terminal results",metrics:["Unknown recall","Known recall","False positive rate"],rows:[["Original RF",52.87,99.06,.88],["Original RF + IF",90.80,99.40,2.34],["Advanced IF Hybrid",78.27,99.21,1.15],["Previous Selected V2",89.32,98.61,1.01],["Strict Advanced V2",81.45,99.03,1.06]],focus:"Previous Selected V2",
      note:"Selected the previous strategy to prioritize withheld-class recall and false-positive control. The strict strategy gained 0.42 percentage points known recall at a cost of 7.87 points withheld recall."},
    {title:"9 · Final integrated model",context:"All six training classes · binary test · seeds 2044–2045 · 16,000 events",source:"Final V2 training terminal results",metrics:["Accuracy","Attack recall","False positive rate","Binary F1"],rows:[["Original RF",98.92,98.92,1.08,98.56],["Original RF + IF",98.06,99.18,2.61,97.46],["CyberShield-AI V2",98.60,97.72,.87,98.13]],focus:"CyberShield-AI V2",
      note:"Final RF + One-Class SVM configuration: RF threshold 0.85; anomaly percentile threshold 0.998. Fewer false positives than both baselines, but lower known-class recall; not an evaluation of unseen attack classes."}
  ];

  function setupResearch() {
    const exp = $("#research-exp");
    exp.innerHTML = RESEARCH.map((r,i)=> '<option value="'+i+'">'+esc(r.title)+'</option>').join("");
    exp.value = String(RESEARCH.length-1);
    function loadMetrics() {
      const r = RESEARCH[Number(exp.value)];
      $("#research-metric").innerHTML = r.metrics.map((m,i)=> '<option value="'+i+'">'+esc(m)+'</option>').join("");
      $("#research-metric").value = "0";
      renderResearch();
    }
    exp.addEventListener("change",loadMetrics);
    $("#research-metric").addEventListener("change",renderResearch);
    $("#research-export").addEventListener("click",()=>{
      const r=RESEARCH[Number(exp.value)];
      const csv=[["Model / category",...r.metrics],...r.rows].map(row=>row.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(",")).join("\r\n");
      const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8;"}));
      const a=Object.assign(document.createElement("a"), {href:url,download:"soc-platform-experiment-"+exp.value+".csv"});
      document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
      toast("Recorded results exported","ok");
    });
    loadMetrics();
  }

  function renderResearch(){
    const r=RESEARCH[Number($("#research-exp").value)];
    const m=Number($("#research-metric").value);
    const unit=r.unit==="count"?"":r.unit==="pp"?" pp":"%";
    const fmt=v=>r.unit==="count"?v.toLocaleString():v.toFixed(2)+unit;
    const maxValue=Math.max(...r.rows.map(row=>row[m+1]),1);
    const max=r.unit==="count"?Math.ceil(maxValue/Math.pow(10,Math.floor(Math.log10(maxValue))))*Math.pow(10,Math.floor(Math.log10(maxValue))):r.metrics[m].includes("False positive")?Math.max(1,Math.ceil(maxValue)):100;
    setText("#research-title",r.title+" — "+r.metrics[m]);
    setText("#research-context",r.context);
    setText("#research-note",r.note);
    setText("#research-source","Source: "+r.source+" · recorded snapshot");
    $("#research-chart").innerHTML='<div class="research-bars">'+r.rows.map(row=>{
      const v=row[m+1];
      return '<div class="research-bar '+(row[0]===r.focus?"selected":"")+'"><span class="research-bar-name">'+esc(row[0])+'</span><div class="research-bar-track"><span class="research-bar-fill" style="width:'+Math.min(100,v/max*100)+'%"></span></div><span class="research-bar-value">'+esc(fmt(v))+'</span></div>';
    }).join("")+'<div class="research-axis"><span></span><div><span>0'+esc(unit)+'</span><span>'+esc(fmt(max/2))+'</span><span>'+esc(fmt(max))+'</span></div><span></span></div></div>';
    $("#research-table").innerHTML="<thead><tr><th>Model / category</th>"+r.metrics.map(v=>"<th>"+esc(v)+"</th>").join("")+"</tr></thead><tbody>"+r.rows.map(row=>'<tr class="'+(row[0]===r.focus?"research-focus":"")+'"><td>'+esc(row[0])+"</td>"+row.slice(1).map(v=>"<td>"+esc(fmt(v))+"</td>").join("")+"</tr>").join("")+"</tbody>";
  }

  // Read the structured evidence strings already returned by the assessment.
  // No change to API or risk/response semantics.
  function renderEvidencePanel(inc) {
    const reasons=(inc.assessment || {}).explanation || [];
    const parts=[];
    for(const reason of reasons){
      const match=String(reason).match(/^XAI: (.+) contributed ([+-]?[\d.]+) percentage points toward the RF attack score\.$/);
      if(match) parts.push({name:match[1],value:Number(match[2])});
    }
    const rv2=reasons.find(r=>String(r).startsWith("Experimental Risk V2:"));
    const support=reasons.find(r=>String(r).startsWith("XAI: Random Forest attack support"));
    const novelty=reasons.find(r=>String(r).startsWith("One-Class SVM anomaly percentile:"));
    const evidence=reasons.find(r=>String(r).startsWith("Threat evidence:"));
    const impact=reasons.find(r=>String(r).startsWith("Potential impact:"));
    if(!parts.length && !rv2 && !novelty) return "";
    let html='<div class="modal-section"><div class="modal-section-title"><span>AI evidence &amp; risk comparison</span></div>';
    if(rv2) html+='<div class="risk-compare"><div><small>Operational risk · original</small><strong>'+esc(inc.risk_score)+'/100</strong>'+riskBadge(inc.risk_level)+'</div><div><small>Experimental risk V2</small><strong>'+esc(String(rv2).replace("Experimental Risk V2: ",""))+'</strong><small>'+esc(evidence||"")+'</small><small>'+esc(impact||"")+'</small></div></div>';
    if(support) html+='<p class="panel-sub">'+esc(support)+'</p>';
    if(novelty) html+='<p class="panel-sub">'+esc(novelty)+'</p>';
    if(parts.length) {
      html+='<div class="panel-sub" style="margin-top:10px">Signed contributions to RF attack support · percentage points</div>';
      for(const part of parts){
        const w=Math.min(50,Math.abs(part.value)/2);
        const left=part.value<0?50-w:50;
        html+='<div class="xai-contribution"><span>'+esc(part.name)+'</span><div class="xai-track"><i class="'+(part.value<0?"negative":"")+'" style="left:'+left+'%;width:'+w+'%"></i></div><b>'+esc((part.value>0?"+":"")+part.value.toFixed(2))+' pp</b></div>';
      }
      html+='<p class="panel-sub">Reference-based Shapley values for the RF score only. Anomaly percentile is not an attack probability.</p>';
    }
    return html+"</div>";
  }

  // ---- Helpers ------------------------------------------------------------
  // The session (username, role, token) lives in sessionStorage: it is
  // forgotten when the browser tab is closed.
  function loadUser() {
    try { return JSON.parse(sessionStorage.getItem("sentinel_session")); } catch { return null; }
  }

  // Escape text before putting it into HTML (prevents HTML injection).
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Every request carries the session token. A 401 means the session ended.
  async function apiResponse(path, options = {}) {
    const headers = { "Content-Type": "application/json" };
    if (state.user && state.user.token) headers.Authorization = `Bearer ${state.user.token}`;
    const res = await fetch(API + path, { ...options, headers });
    if (res.status === 401 && path !== "/auth/login" && state.user) {
      signOut("Your session has ended. Please sign in again.", false);
    }
    return res;
  }

  async function api(path, options = {}) {
    const res = await apiResponse(path, options);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = body.detail;
      throw new Error(typeof detail === "string" ? detail
        : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : `HTTP ${res.status}`);
    }
    return body;
  }

  let toastTimer = null;
  function toast(message, kind = "") {
    const el = $("#toast");
    el.textContent = message;
    el.className = `toast show ${kind}`;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 3500);
  }

  function fmtTime(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString("en-GB", { hour12: false });
  }
  const pct = (x, digits = 1) => (x == null ? "-" : `${(x * 100).toFixed(digits)}%`);
  const label = (s) => String(s ?? "").replace(/_/g, " ");
  const badge = (text, cls) => `<span class="badge ${cls || "st-muted"}">${esc(label(text))}</span>`;
  const riskBadge = (level) => (level ? badge(level, `sev-${level.toLowerCase()}`) : "-");
  const statusBadge = (s) => badge(s, STATUS_CLASS[s]);
  const responseBadge = (s) => badge(s, RESPONSE_CLASS[s]);
  const portLabel = (p) => (p == null ? "-" : PORT_NAMES[p] ? `${p} · ${PORT_NAMES[p]}` : String(p));
  const isAdmin = () => state.user && state.user.role === "SOC Admin";
  const setText = (sel, value) => { $(sel).textContent = value; };

  // ---- Theme (from the team prototype) -------------------------------------
  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", t);
    localStorage.setItem("sentinel_theme", t);
    $$(".theme-toggle-btn").forEach((b) => { b.textContent = t === "dark" ? "☀" : "☾"; });
  }

  // ---- Sign-in ---------------------------------------------------------------
  let selectedRole = "SOC Admin";

  function applyUser() {
    const { name, role } = state.user;
    setText("#top-username", name);
    setText("#top-role", role);
    setText("#top-avatar", name.slice(0, 2).toUpperCase());
    document.body.classList.toggle("is-admin", role === "SOC Admin");
  }

  function showLoginError(message) {
    $("#login-feedback").textContent = message;
    $("#login-feedback").classList.add("show");
  }

  async function signIn(username, password, role) {
    const button = $("#login-submit");
    button.disabled = true;
    try {
      const r = await api("/auth/login", {
        method: "POST", body: JSON.stringify({ username, password, role }) });
      state.user = { name: r.username, role: r.role, token: r.token };
      sessionStorage.setItem("sentinel_session", JSON.stringify(state.user));
      $("#login-feedback").classList.remove("show");
      $("#login-password").value = "";
      enterApp();
      toast(`Signed in as ${r.username} (${r.role})`, "ok");
    } catch (err) {
      showLoginError(err.message);   // e.g. "Invalid username or password"
    } finally {
      button.disabled = false;
    }
  }

  function enterApp() {
    applyUser();
    $("#login-overlay").classList.add("hidden");
    startRefreshing();
    loadModelReport();
  }

  function signOut(message = "", notifyServer = true) {
    if (notifyServer && state.user) api("/auth/logout", { method: "POST" }).catch(() => {});
    stopLive();
    clearInterval(state.refreshTimer);
    sessionStorage.removeItem("sentinel_session");
    state.user = null;
    state.online = null;
    closeModal();
    $("#login-password").value = "";
    $("#login-overlay").classList.remove("hidden");
    if (message) showLoginError(message);
  }

  // ---- Navigation ------------------------------------------------------------
  function switchView(view) {
    state.view = view;
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
    $$(".nav-btn[data-view]").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    setText("#crumb-label", VIEW_TITLES[view] || "");
    $("#sidebar").classList.remove("open");
    $("#drawer-backdrop").classList.remove("show");
    if (view === "model" && !state.model) loadModelReport();
    if (view === "research") renderResearch();
  }

  // ---- Data refresh ------------------------------------------------------------
  async function refresh() {
    try {
      const attacksOnly = $("#events-attacks-only").checked;
      const [stats, incidents, events, audit] = await Promise.all([
        api("/stats"),
        api("/incidents?limit=300"),
        api(`/events?limit=100&attacks_only=${attacksOnly}`),
        api("/audit?limit=300"),
      ]);
      Object.assign(state, { stats, incidents, events, audit });
      setOnline(true);
      renderAll();
    } catch (err) {
      if (state.user) setOnline(false);   // not "offline" if we were just signed out
    }
  }

  function startRefreshing() {
    clearInterval(state.refreshTimer);
    refresh();
    state.refreshTimer = setInterval(refresh, REFRESH_MS);
  }

  function setOnline(online) {
    if (state.online === online) return;
    state.online = online;
    const pill = $("#conn-pill");
    pill.textContent = online ? "● API online" : "● API offline";
    pill.className = `conn-pill ${online ? "online" : "offline"}`;
    if (!online) {
      renderHealth();
      toast("Cannot reach the backend API. Is the server running?", "error");
    }
  }

  async function loadModelReport() {
    try {
      state.model = await api("/model/report");
      renderModel();
      renderHealth();
    } catch (err) {
      setText("#model-meta", `Model report not available: ${err.message}`);
    }
  }

  // ---- Rendering: overview -------------------------------------------------------
  function renderAll() {
    renderStats();
    renderTimeline();
    renderRiskAndTypes();
    renderAdvancedInsights();
    renderThreatSurface();
    renderDetectionPosture();
    renderLiveDetectionFeed();
    renderPorts();
    renderHealth();
    renderRecentIncidents();
    renderEvents();
    renderIncidents();
    renderAudit();
  }

  function renderStats() {
    const t = state.stats.totals;
    setText("#stat-events", t.events.toLocaleString());
    setText("#stat-attacks", t.attacks.toLocaleString());
    setText("#stat-attacks-sub", t.events ? `${((t.attacks / t.events) * 100).toFixed(1)}% of all events` : "No events yet");
    setText("#stat-open", t.open_incidents);
    setText("#stat-open-sub", `${t.critical_open} critical · ${t.incidents} incidents in total`);
    setText("#stat-pending", t.pending_approvals);
    setText("#nav-pending", t.pending_approvals || "");

    const count = (s) => state.incidents.filter((i) => i.status === s).length;
    setText("#inc-open", count("OPEN"));
    setText("#inc-investigating", count("INVESTIGATING"));
    setText("#inc-closed", count("RESOLVED") + count("FALSE_POSITIVE"));
    setText("#inc-closed-sub", `${count("RESOLVED")} resolved · ${count("FALSE_POSITIVE")} false positive`);
  }

  function renderTimeline() {
    const points = state.stats.timeline;
    const bars = $("#chart-bars");
    if (!points.length) {
      bars.innerHTML = `<div class="chart-empty">No events yet. Open Attack Simulation to generate test traffic.</div>`;
      $("#chart-x-axis").innerHTML = "";
      $("#chart-y-axis").innerHTML = "";
      return;
    }
    const max = Math.max(...points.map((p) => p.events), 1);
    const top = Math.max(4, Math.ceil(max / 4) * 4);   // round up so labels are whole numbers
    $("#chart-y-axis").innerHTML = [1, 0.75, 0.5, 0.25, 0]
      .map((f) => `<div class="chart-y-line"><small>${top * f}</small></div>`).join("");
    bars.innerHTML = points.map((p) => `
      <div class="bar-pair" title="${esc(p.minute.slice(11))} UTC: ${p.events} events, ${p.attacks} attacks">
        <span class="bar-col bar-events" style="height:${(p.events / top) * 100}%"></span>
        <span class="bar-col bar-attacks" style="height:${(p.attacks / top) * 100}%"></span>
      </div>`).join("");
    const step = Math.max(1, Math.ceil(points.length / 6));
    $("#chart-x-axis").innerHTML = points.filter((_, i) => i % step === 0)
      .map((p) => `<span>${esc(p.minute.slice(11, 16))}</span>`).join("");
  }

  function hbars(container, entries, colorFn, emptyText) {
    if (!entries.length) {
      container.innerHTML = `<div class="muted-note">${esc(emptyText)}</div>`;
      return;
    }
    // Largest value = full-width bar. "|| 1" only avoids dividing by zero.
    const max = Math.max(...entries.map((e) => e[1])) || 1;
    container.innerHTML = entries.map(([name, value, shown]) => `
      <div class="sev-item">
        <span title="${esc(name)}">${esc(name)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${value ? Math.max(4, (value / max) * 100) : 0}%;background:${colorFn(name)}"></div></div>
        <strong>${esc(shown ?? value)}</strong>
      </div>`).join("");
  }

  function renderRiskAndTypes() {
    const byRisk = state.stats.incidents_by_risk;
    hbars($("#risk-bars"), RISK_LEVELS.map((l) => [l, byRisk[l] || 0]), (l) => RISK_COLORS[l], "");
    hbars($("#type-bars"), Object.entries(state.stats.incidents_by_attack), () => "var(--blue)",
      "No incidents yet.");
  }

  function renderAdvancedInsights() {
    const attackEntries = Object.entries(state.stats.incidents_by_attack || {}).filter(([,n]) => Number(n) > 0).sort((a,b) => b[1]-a[1]);
    const total = attackEntries.reduce((sum, [,n]) => sum + Number(n), 0);
    setText("#attack-donut-total", total.toLocaleString());
    const palette = ["#f16f82", "#58a6e7", "#e6a35f", "#a78bfa", "#50cbb8", "#8aa0b8"];
    let cursor = 0;
    const stops = attackEntries.map(([name,n],i) => {
      const start = cursor;
      cursor += total ? Number(n) / total * 360 : 0;
      return `${palette[i % palette.length]} ${start.toFixed(2)}deg ${cursor.toFixed(2)}deg`;
    });
    $("#attack-donut").style.background = total ? `conic-gradient(${stops.join(",")})` : "conic-gradient(var(--border) 0deg 360deg)";
    $("#attack-donut-legend").innerHTML = attackEntries.length ? attackEntries.map(([name,n],i) => `
      <div class="donut-legend-row"><i style="background:${palette[i % palette.length]}"></i><span>${esc(label(name))}</span><strong>${n}</strong><small>${total ? (Number(n)/total*100).toFixed(1) : "0.0"}%</small></div>`).join("") : `<div class="muted-note">No incidents recorded yet.</div>`;

    const assets = new Map();
    state.incidents.forEach((inc) => {
      const asset = (inc.assessment && inc.assessment.asset && inc.assessment.asset.name) || inc.destination_ip || "Unknown asset";
      const item = assets.get(asset) || {count:0, maxRisk:0, critical:0};
      item.count += 1;
      item.maxRisk = Math.max(item.maxRisk, Number(inc.risk_score) || 0);
      if (inc.risk_level === "CRITICAL") item.critical += 1;
      assets.set(asset,item);
    });
    const ranked = [...assets.entries()].sort((a,b) => b[1].maxRisk-a[1].maxRisk || b[1].count-a[1].count).slice(0,5);
    $("#asset-ranking").innerHTML = ranked.length ? ranked.map(([name,v],i) => `
      <div class="asset-rank-row"><span class="asset-rank-num">0${i+1}</span><div class="asset-rank-copy"><strong>${esc(name)}</strong><small>${v.count} incident${v.count===1?"":"s"} · ${v.critical} critical</small></div><span class="asset-risk-score ${v.maxRisk>=80?"critical":v.maxRisk>=60?"high":"medium"}">${v.maxRisk}/100</span></div>`).join("") : `<div class="muted-note">No targeted assets yet.</div>`;

    const sources = Object.entries(state.stats.events_by_source || {}).sort((a,b)=>b[1]-a[1]);
    const sourceTotal = sources.reduce((sum,[,n])=>sum+Number(n),0);
    $("#source-list").innerHTML = sources.length ? sources.map(([name,n])=>`
      <div class="source-row"><div class="source-row-top"><span><i class="source-dot"></i>${esc(name)}</span><strong>${Number(n).toLocaleString()}</strong></div><div class="source-track"><i style="width:${sourceTotal?Number(n)/sourceTotal*100:0}%"></i></div></div>`).join("") : `<div class="muted-note">Waiting for generated telemetry.</div>`;
  }

  // Build a compact topology from live source and incident records.
  // This is presentation-only: it does not create new telemetry or call new endpoints.
  function renderThreatSurface() {
    const host = $("#threat-map");
    if (!host || !state.stats) return;

    const sources = Object.entries(state.stats.events_by_source || {})
      .sort((a, b) => Number(b[1]) - Number(a[1])).slice(0, 3);
    const assetMap = new Map();
    state.incidents.forEach((inc) => {
      const name = (inc.assessment && inc.assessment.asset && inc.assessment.asset.name)
        || inc.destination_ip || "Unknown asset";
      const current = assetMap.get(name) || { count: 0, risk: 0, level: "LOW" };
      current.count += 1;
      if (Number(inc.risk_score) >= current.risk) {
        current.risk = Number(inc.risk_score) || 0;
        current.level = inc.risk_level || "LOW";
      }
      assetMap.set(name, current);
    });
    const targets = [...assetMap.entries()]
      .sort((a, b) => b[1].risk - a[1].risk || b[1].count - a[1].count).slice(0, 3);

    const yAt = (index, count) => count <= 1 ? 130 : 58 + index * (144 / (count - 1));
    const parts = [];
    parts.push('<svg class="threat-topology" viewBox="0 0 820 260" role="img" aria-label="Live topology linking telemetry sources to the SOC detection engine and targeted assets">');
    parts.push('<defs><linearGradient id="threatFlowGradient" x1="0" x2="1"><stop offset="0" stop-color="#38c6d9"/><stop offset="1" stop-color="#4f8cff"/></linearGradient></defs>');

    sources.forEach(([name, count], index) => {
      const y = yAt(index, sources.length);
      parts.push(`<path class="threat-flow" d="M 176 ${y} C 260 ${y}, 300 130, 365 130"/>`);
      parts.push(`<circle class="threat-node-source" cx="112" cy="${y}" r="19"/>`);
      parts.push(`<circle class="threat-node-pulse" cx="112" cy="${y}" r="25"/>`);
      parts.push(`<text class="threat-node-label" x="142" y="${y - 3}">${esc(name)}</text>`);
      parts.push(`<text class="threat-node-meta" x="142" y="${y + 13}">${Number(count).toLocaleString()} events</text>`);
    });
    if (!sources.length) {
      parts.push('<circle class="threat-node-empty" cx="112" cy="130" r="19"/>');
      parts.push('<text class="threat-node-label" x="142" y="127">No telemetry</text><text class="threat-node-meta" x="142" y="143">Waiting for source data</text>');
      parts.push('<path class="threat-flow muted" d="M 176 130 C 260 130, 300 130, 365 130"/>');
    }

    parts.push('<circle class="threat-core-halo" cx="410" cy="130" r="53"/>');
    parts.push('<circle class="threat-core" cx="410" cy="130" r="39"/>');
    parts.push('<text class="threat-core-mark" x="410" y="125" text-anchor="middle">SOC</text>');
    parts.push('<text class="threat-core-sub" x="410" y="143" text-anchor="middle">AI CORE</text>');

    targets.forEach(([name, info], index) => {
      const y = yAt(index, targets.length);
      const severity = String(info.level).toLowerCase();
      parts.push(`<path class="threat-flow threat-flow-target ${severity}" d="M 455 130 C 530 130, 560 ${y}, 636 ${y}"/>`);
      parts.push(`<circle class="threat-node-target ${severity}" cx="666" cy="${y}" r="17"/>`);
      parts.push(`<text class="threat-target-mark" x="666" y="${y + 4}" text-anchor="middle">!</text>`);
      const shortName = String(name).length > 23 ? `${String(name).slice(0, 21)}…` : String(name);
      parts.push(`<text class="threat-node-label" x="694" y="${y - 3}">${esc(shortName)}</text>`);
      parts.push(`<text class="threat-node-meta" x="694" y="${y + 13}">${info.count} incident(s) · ${info.risk}/100</text>`);
    });
    if (!targets.length) {
      parts.push('<path class="threat-flow muted" d="M 455 130 C 530 130, 560 130, 636 130"/>');
      parts.push('<circle class="threat-node-empty" cx="666" cy="130" r="17"/>');
      parts.push('<text class="threat-node-label" x="694" y="127">No active targets</text><text class="threat-node-meta" x="694" y="143">No incidents in queue</text>');
    }
    parts.push('</svg>');
    host.innerHTML = parts.join("");

    const totalSourceEvents = sources.reduce((sum, [, count]) => sum + Number(count), 0);
    setText("#threat-map-summary",
      `${sources.length} source type(s) shown · ${targets.length} targeted asset(s) shown · ${state.incidents.length} incident(s) in the current queue` +
      (totalSourceEvents ? ` · ${totalSourceEvents.toLocaleString()} events across displayed sources` : ""));
  }

  function renderDetectionPosture() {
    const sample = state.events || [];
    const confidenceValues = sample.map((event) => Number(event.confidence))
      .filter((value) => Number.isFinite(value) && value >= 0);
    const meanSupport = confidenceValues.length
      ? confidenceValues.reduce((sum, value) => sum + value, 0) / confidenceValues.length : null;
    const attacks = sample.filter((event) => event.is_attack).length;
    const priorityIncidents = state.incidents.filter((incident) =>
      incident.risk_level === "HIGH" || incident.risk_level === "CRITICAL").length;
    const anomalyEvidence = sample.filter((event) =>
      String(event.model || "").includes("One-Class SVM")).length;
    const engine = sample.find((event) => event.model)?.model || "Awaiting event evidence";

    setText("#posture-engine", engine);
    setText("#posture-support", meanSupport == null ? "—" : pct(meanSupport, 1));
    setText("#posture-attack-ratio", sample.length ? `${(attacks / sample.length * 100).toFixed(1)}%` : "—");
    setText("#posture-priority", String(priorityIncidents));
    setText("#posture-anomaly", sample.length ? `${anomalyEvidence} / ${sample.length}` : "—");
  }

  function renderLiveDetectionFeed() {
    const host = $("#live-detection-feed");
    if (!host) return;
    const rows = (state.events || []).slice(0, 6);
    host.innerHTML = rows.length ? rows.map((event) => {
      const attack = !!event.is_attack;
      const title = attack ? (event.attack_type || "Attack detected") : "Normal traffic";
      return `<div class="live-feed-row ${attack ? "is-attack" : "is-normal"}">
        <span class="live-feed-status">${attack ? "!" : "✓"}</span>
        <div class="live-feed-main">
          <strong>${esc(label(title))}</strong>
          <small><span class="mono-ip">${esc(event.source_ip || "-")}</span><i>→</i><span class="mono-ip">${esc(event.destination_ip || "-")}</span></small>
        </div>
        <div class="live-feed-meta">
          ${attack ? badge("DETECTED", "sev-high") : badge("NORMAL", "st-muted")}
          <small>${esc(pct(event.confidence, 0))} support · ${esc(fmtTime(event.received_at))}</small>
        </div>
      </div>`;
    }).join("") : '<div class="live-feed-empty"><span>◎</span><strong>No events received yet</strong><small>Run a scenario in Attack Simulator or enable the live stream.</small></div>';
  }

  function renderPorts() {
    const entries = Object.entries(state.stats.attacks_by_port || {});
    const box = $("#ports-list");
    if (!entries.length) {
      box.innerHTML = `<div class="muted-note">No attacks detected yet.</div>`;
      return;
    }
    const max = Math.max(...entries.map((e) => e[1]));
    box.innerHTML = entries.map(([port, n]) => `
      <div class="port-row">
        <span class="port-name">${esc(portLabel(port))}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.max(8, (n / max) * 100)}%;background:var(--cyan)"></div></div>
        <span class="port-count">${n} ${n === 1 ? "attack" : "attacks"}</span>
      </div>`).join("");
  }

  function renderHealth() {
    const online = state.online === true;
    const sources = state.stats ? Object.entries(state.stats.events_by_source) : [];
    const rows = [
      ["Backend API (FastAPI)", online, online ? "Online" : "Unreachable"],
      ["V2 inference evidence", online && state.events.some(e => String(e.model).includes("One-Class SVM")),
        state.events.some(e => String(e.model).includes("One-Class SVM")) ? "V2 event recorded" : "Awaiting V2 event"],
      ["Event database (SQLite)", online && !!state.stats,
        state.stats ? `${state.stats.totals.events} events stored` : "-"],
      ["Data sources (simulated)", online && sources.length > 0,
        sources.length ? sources.map(([s, n]) => `${s} ${n}`).join(" · ") : "No events yet"],
      ["Response playbooks", online, online ? "4 available · simulated" : "-"],
    ];
    $("#health-rows").innerHTML = rows.map(([name, ok, value]) => `
      <div class="health-row ${ok ? "ok" : "bad"}">
        <span><i class="health-dot"></i>${esc(name)}</span>
        <span class="health-val">${esc(value)}</span>
      </div>`).join("");
  }

  function incidentRow(i, compact) {
    if (compact) {
      return `<tr class="clickable" data-incident="${esc(i.incident_id)}">
        <td class="mono-ip">${esc(i.incident_id)}</td>
        <td><strong>${esc(i.attack_type)}</strong></td>
        <td class="mono-ip">${esc(i.source_ip)}</td>
        <td>${riskBadge(i.risk_level)} ${esc(i.risk_score)}</td>
        <td>${responseBadge(i.response_status)}</td>
        <td>${esc(fmtTime(i.updated_at))}</td>
      </tr>`;
    }
    return `<tr class="clickable" data-incident="${esc(i.incident_id)}">
      <td class="mono-ip">${esc(i.incident_id)}</td>
      <td><strong>${esc(i.attack_type)}</strong></td>
      <td class="mono-ip">${esc(i.source_ip)}</td>
      <td>${esc((i.assessment && i.assessment.asset && i.assessment.asset.name) || i.destination_ip)}</td>
      <td>${riskBadge(i.risk_level)} ${esc(i.risk_score)}</td>
      <td>${esc(i.mitre_technique || "-")}</td>
      <td>${esc(i.event_count)}</td>
      <td>${responseBadge(i.response_status)}</td>
      <td>${statusBadge(i.status)}</td>
      <td>${esc(i.owner || "-")}</td>
      <td>${esc(fmtTime(i.updated_at))}</td>
    </tr>`;
  }

  function renderRecentIncidents() {
    const rows = state.incidents.slice(0, 7);
    $("#recent-incidents-tbody").innerHTML = rows.length
      ? rows.map((i) => incidentRow(i, true)).join("")
      : `<tr><td colspan="6" class="empty-cell">No incidents yet. Generate a scenario from Attack Simulation.</td></tr>`;
  }

  // ---- Rendering: other pages ------------------------------------------------------
  function renderEvents() {
    const q = $("#events-search").value.trim().toLowerCase();
    const rows = state.events.filter((e) => !q ||
      `${e.event_id} ${e.source_ip} ${e.destination_ip} ${e.event_type} ${e.attack_type} ${e.source}`
        .toLowerCase().includes(q));
    $("#events-tbody").innerHTML = rows.length ? rows.map((e) => `
      <tr class="${e.is_attack ? "attack-row" : ""}">
        <td>${esc(fmtTime(e.received_at))}</td>
        <td class="mono">${esc(e.event_id)}</td>
        <td>${esc(e.source)}</td>
        <td>${esc(label(e.event_type))}</td>
        <td><span class="mono-ip">${esc(e.source_ip)}</span> → <span class="mono-ip">${esc(e.destination_ip)}</span></td>
        <td><span class="port-badge">${esc(portLabel(e.destination_port))}</span></td>
        <td>${e.is_attack ? badge(e.attack_type, "sev-high") : badge("Normal", "st-muted")}</td>
        <td>${esc(pct(e.confidence, 0))}</td>
        <td>${esc(e.model)}</td>
        <td>${e.incident_id ? `<button type="button" class="link-btn" data-incident="${esc(e.incident_id)}">${esc(e.incident_id)}</button>` : "-"}</td>
      </tr>`).join("")
      : `<tr><td colspan="10" class="empty-cell">No events match. Send some traffic with the simulator.</td></tr>`;
  }

  function filteredIncidents() {
    const q = $("#incidents-search").value.trim().toLowerCase();
    const status = $("#incidents-status").value;
    return state.incidents.filter((i) =>
      (status === "all" || i.status === status) &&
      (!q || `${i.incident_id} ${i.source_ip} ${i.destination_ip} ${i.attack_type} ${i.mitre_technique}`
        .toLowerCase().includes(q)));
  }

  function renderIncidents() {
    const rows = filteredIncidents();
    $("#incidents-tbody").innerHTML = rows.length
      ? rows.map((i) => incidentRow(i, false)).join("")
      : `<tr><td colspan="11" class="empty-cell">No incidents match the current filters.</td></tr>`;
  }

  function renderAudit() {
    $("#audit-tbody").innerHTML = state.audit.length ? state.audit.map((a) => `
      <tr>
        <td class="mono">${esc(fmtTime(a.timestamp))}</td>
        <td><strong>${esc(a.actor)}</strong></td>
        <td>${esc(label(a.action))}</td>
        <td>${a.incident_id ? `<button type="button" class="link-btn" data-incident="${esc(a.incident_id)}">${esc(a.incident_id)}</button>` : "-"}</td>
        <td class="wrap">${esc(a.details)}</td>
      </tr>`).join("")
      : `<tr><td colspan="5" class="empty-cell">No actions recorded yet.</td></tr>`;
  }

  function renderModel() {
    const m = state.model;
    setText("#model-meta", `Original baseline · trained ${new Date(m.trained_at).toLocaleString("en-GB")} on ${m.dataset_size.toLocaleString()} ` +
      `${m.data.toLowerCase().startsWith("simulated") ? "simulated" : ""} events · ` +
      `${m.train_size.toLocaleString()} for training, ${m.test_size.toLocaleString()} held out for testing.`);
    setText("#m-accuracy", pct(m.accuracy));
    setText("#m-recall", pct(m.attack_recall));
    setText("#m-fpr", pct(m.false_positive_rate));
    setText("#m-anomaly", pct(m.anomaly_evaluation.attacks_flagged_rate));
    setText("#m-anomaly-sub", `Attacks flagged by Isolation Forest · ${pct(m.anomaly_evaluation.normal_false_alarm_rate)} false alarms`);
    $("#model-class-tbody").innerHTML = Object.entries(m.per_class).map(([cls, v]) => `
      <tr>
        <td><strong>${esc(label(cls))}</strong></td>
        <td>${esc(v.precision.toFixed(2))}</td>
        <td>${esc(v.recall.toFixed(2))}</td>
        <td>${esc(v["f1-score"].toFixed(2))}</td>
        <td>${esc(v.support)}</td>
      </tr>`).join("");
    hbars($("#importance-bars"),
      Object.entries(m.feature_importance).map(([f, v]) => [FEATURE_LABELS[f] || f, v, v.toFixed(2)]),
      () => "var(--cyan)", "");
    loadConfusionMatrix();
  }

  // An <img src> cannot send the session token, so fetch the image ourselves.
  async function loadConfusionMatrix() {
    try {
      const res = await apiResponse("/model/confusion-matrix");
      if (!res.ok) return;
      const img = $("#cm-img");
      if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
      img.src = URL.createObjectURL(await res.blob());
    } catch { /* image stays empty; the rest of the report still shows */ }
  }

  // ---- Incident investigation modal ------------------------------------------------
  async function openIncident(id) {
    try {
      const incident = await api(`/incidents/${encodeURIComponent(id)}`);
      state.openIncidentId = id;
      renderIncidentModal(incident);
      $("#incident-modal").classList.add("show");
    } catch (err) {
      toast(`Could not load ${id}: ${err.message}`, "error");
    }
  }

  function closeModal() {
    $("#incident-modal").classList.remove("show");
    state.openIncidentId = null;
  }

  function renderIncidentModal(inc) {
    const a = inc.assessment || {};
    const latest = (inc.events || [])[0] || {};
    const mitre = a.mitre;
    setText("#modal-title", `${inc.attack_type} · ${inc.incident_id}`);
    setText("#modal-meta", `Opened ${fmtTime(inc.created_at)} · last activity ${fmtTime(inc.updated_at)} · owner: ${inc.owner || "unassigned"}`);

    const details = [
      ["Risk", `${riskBadge(inc.risk_level)} ${esc(inc.risk_score)}/100`],
      ["Status", statusBadge(inc.status)],
      ["Response", responseBadge(inc.response_status)],
      ["Source IP", `<span class="mono-ip">${esc(inc.source_ip)}</span>`],
      ["Target", `<span class="mono-ip">${esc(inc.destination_ip)}</span><br>${esc(a.asset ? a.asset.name : "")}`],
      ["Host / user", `${esc(inc.host || "-")} / ${esc(inc.user || "-")}`],
      ["MITRE ATT&CK", mitre
        ? `<a href="${esc(mitre.url)}" target="_blank" rel="noopener">${esc(mitre.technique_id)} · ${esc(mitre.technique)}</a><br><small>${esc(mitre.tactic)}</small>`
        : "Not mapped (unknown behaviour)"],
      ["AI prediction", latest.confidence != null ? `${esc(pct(latest.confidence, 0))} support score · ${esc(latest.model)}` : "-"],
      ["Correlated events", `${esc(inc.event_count)} event(s)`],
    ];

    const breakdown = Object.entries(a.risk_breakdown || {}).map(([k, v]) => `
      <div class="risk-row">
        <span>${esc(RISK_PARTS[k] || k)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, v.value)}%;background:var(--blue)"></div></div>
        <span class="calc">${esc(v.value)} × ${esc(v.weight)} = ${esc((v.value * v.weight).toFixed(1))}</span>
      </div>`).join("");

    const iocs = (a.ioc_matches || []).map((m) => `
      <li><span class="mono-ip">${esc(m.indicator)}</span> · ${esc(m.threat)} (confidence ${esc(m.confidence)})<br>
      <small>Source: ${esc(m.source)} · looked up ${esc(fmtTime(m.lookup_time))}</small></li>`).join("");

    $("#modal-body").innerHTML = `
      <div class="detail-grid">${details.map(([k, v]) => `<div class="detail-box"><small>${esc(k)}</small><strong>${v}</strong></div>`).join("")}</div>

      <div class="modal-section">
        <div class="modal-section-title"><span>Why was this flagged?</span><span class="tag">Feature evidence and Shapley explanations</span></div>
        <ul class="reason-list">${(a.explanation || []).map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      </div>

      ${renderEvidencePanel(inc)}

      <div class="modal-section">
        <div class="modal-section-title"><span>Risk score breakdown</span><span class="tag">score = Σ value × weight</span></div>
        ${breakdown}
        <div class="risk-total">Total: ${esc(inc.risk_score)} / 100 → ${riskBadge(inc.risk_level)}</div>
      </div>

      ${iocs ? `<div class="modal-section"><div class="modal-section-title"><span>Threat intelligence matches</span></div><ul class="reason-list">${iocs}</ul></div>` : ""}

      <div class="modal-section">
        <div class="modal-section-title"><span>Recommended investigation</span></div>
        <p class="playbook-desc">${esc(a.recommended_action || "")}</p>
        <ol class="steps-list">${(a.investigation_steps || []).map((s) => `<li>${esc(s)}</li>`).join("")}</ol>
      </div>

      ${renderPlaybookSection(inc)}

      <div class="modal-section">
        <div class="modal-section-title"><span>Analyst actions</span><span class="tag">Signed in as ${esc(state.user.name)} (${esc(state.user.role)})</span></div>
        <label class="field-label" for="modal-comment">Comment (saved in the audit trail)</label>
        <textarea class="note-area" id="modal-comment" maxlength="300" placeholder="Why are you approving, rejecting or changing the status?"></textarea>
        <div class="playbook-controls">
          <select class="select-ctrl" id="modal-status" aria-label="New status">
            ${Object.keys(STATUS_CLASS).map((s) => `<option value="${s}" ${s === inc.status ? "selected" : ""}>${esc(label(s))}</option>`).join("")}
          </select>
          <button type="button" class="btn" data-action="status">Update status</button>
        </div>
      </div>

      <div class="modal-section">
        <div class="modal-section-title"><span>Incident history</span></div>
        <ul class="audit-mini">${(inc.audit || []).map((h) => `
          <li><span class="when">${esc(fmtTime(h.timestamp))}</span><strong>${esc(h.actor)}</strong> · ${esc(label(h.action))} - ${esc(h.details)}</li>`).join("")
          || "<li>No history.</li>"}</ul>
      </div>`;
  }

  function renderPlaybookSection(inc) {
    if (!inc.playbook) {
      return `<div class="modal-section"><div class="modal-section-title"><span>Response</span></div>
        <p class="playbook-desc">No automatic playbook: the behaviour does not match a known attack, so an analyst must investigate manually.</p></div>`;
    }
    const info = inc.playbook_info || {};
    const target = inc[info.target_field] || "-";
    let body;
    if (inc.response_status === "PENDING") {
      body = `
        <div class="playbook-controls">
          <button type="button" class="btn btn-admin" data-action="approve" ${isAdmin() ? "" : "disabled"}>⚡ Approve &amp; execute</button>
          <button type="button" class="btn" data-action="reject">Reject recommendation</button>
        </div>
        ${isAdmin() ? "" : `<p class="panel-sub" style="margin-top:8px">Only a SOC Admin can approve and execute playbooks.</p>`}`;
    } else {
      const r = inc.response_result;
      body = `<p class="playbook-desc">Status: ${responseBadge(inc.response_status)}</p>
        ${r ? `<div class="playbook-result">${esc(r.message)}</div>` : ""}`;
    }
    return `
      <div class="modal-section playbook-box">
        <div class="modal-section-title"><span>Response playbook: ${esc(info.name || inc.playbook)}</span><span class="tag">Simulated action · human approval required</span></div>
        <p class="playbook-desc">${esc(info.description || "")} Target: <span class="mono-ip">${esc(target)}</span></p>
        ${body}
      </div>`;
  }

  async function modalAction(action, button) {
    const id = state.openIncidentId;
    const comment = $("#modal-comment").value.trim() || null;
    button.disabled = true;
    try {
      if (action === "status") {
        const status = $("#modal-status").value;
        await api(`/incidents/${encodeURIComponent(id)}/status`, {
          method: "PATCH", body: JSON.stringify({ status, comment }) });
        toast(`Status changed to ${label(status)}`, "ok");
      } else {
        const r = await api(`/incidents/${encodeURIComponent(id)}/response`, {
          method: "POST",
          body: JSON.stringify({ decision: action, comment }),
        });
        if (action === "reject") toast("Recommendation rejected and logged", "ok");
        else if (r.result.success) toast(r.result.message, "ok");
        else toast(`Playbook failed: ${r.result.message}`, "error");
      }
      await openIncident(id);
      refresh();
    } catch (err) {
      toast(err.message, "error");
      button.disabled = false;
    }
  }

  // ---- Simulator controls -------------------------------------------------------------
  async function simulate(scenario, count, quiet = false) {
    try {
      const r = await api("/simulate", { method: "POST", body: JSON.stringify({ scenario, count }) });
      state.lastSimulation = { scenario, response: r, at: new Date() };
      const last = r.results && r.results.length ? r.results[r.results.length - 1] : null;
      if ($("#sim-run-status")) {
        setText("#sim-run-status", `${SCENARIO_LABELS[scenario] || scenario} completed`);
        const latestLabel = last ? (last.attack_type || "event") : "";
        setText("#sim-last-result", `${r.processed} event(s) processed. ${r.attacks_detected} classified as attacks.${last ? ` Latest: ${latestLabel}${last.risk_level ? ` · ${last.risk_level}` : ""}.` : ""}`);
        setText("#sim-processed", Number(r.processed || 0).toLocaleString());
        setText("#sim-detected", Number(r.attacks_detected || 0).toLocaleString());
        setText("#sim-new-incidents", Number((r.new_incidents || []).length).toLocaleString());
        $("#simulation-status-indicator").textContent = state.liveTimer ? "STREAMING" : "COMPLETED";
        $("#simulation-status-indicator").className = state.liveTimer ? "status-indicator streaming" : "status-indicator complete";
      }
      if (!quiet) {
        const newInc = r.new_incidents.length ? ` · ${r.new_incidents.length} new incident(s)` : "";
        toast(`${r.processed} × ${SCENARIO_LABELS[scenario] || scenario} sent → ${r.attacks_detected} detected as attack` +
          `${newInc}${last && last.attack_type !== "Normal" ? ` (last: ${last.attack_type}, ${last.risk_level})` : ""}`,
          r.attacks_detected ? "error" : "ok");
      }
      refresh();
    } catch (err) {
      if (!quiet) toast(err.message, "error");
    }
  }

  function startLive() {
    stopLive();
    state.liveTimer = setInterval(() => simulate("mixed", 3, true), LIVE_MS);
    $("#live-toggle").checked = true;
    $("#stream-pill").hidden = false;
    $("#simulation-status-indicator").textContent = "STREAMING";
    $("#simulation-status-indicator").className = "status-indicator streaming";
    setText("#sim-run-status", "Simulated live stream is running");
    toast("Live traffic started: mostly normal events with occasional attacks", "ok");
  }

  function stopLive() {
    clearInterval(state.liveTimer);
    state.liveTimer = null;
    $("#live-toggle").checked = false;
    if ($("#stream-pill")) $("#stream-pill").hidden = true;
    if ($("#simulation-status-indicator") && $("#simulation-status-indicator").textContent === "STREAMING") {
      $("#simulation-status-indicator").textContent = "PAUSED";
      $("#simulation-status-indicator").className = "status-indicator";
      setText("#sim-run-status", "Simulated live stream paused");
    }
  }

  async function resetDemo() {
    if (!confirm("Delete all events, incidents and audit entries?")) return;
    try {
      await api("/admin/reset", { method: "POST" });
      toast("Database reset", "ok");
      refresh();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function exportCsv() {
    const headers = ["Incident", "Attack", "Source IP", "Destination IP", "Risk score", "Risk level",
      "MITRE", "Events", "Response", "Status", "Owner", "Created", "Last seen"];
    const rows = filteredIncidents().map((i) => [i.incident_id, i.attack_type, i.source_ip, i.destination_ip,
      i.risk_score, i.risk_level, i.mitre_technique || "", i.event_count, i.response_status, i.status,
      i.owner || "", i.created_at, i.updated_at]);
    const csv = [headers, ...rows].map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8;" }));
    const link = Object.assign(document.createElement("a"), { href: url, download: "soc-platform-incidents.csv" });
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} incidents`, "ok");
  }

  // ---- Event wiring ---------------------------------------------------------------------
  $("#role-grid").addEventListener("click", (e) => {
    const btn = e.target.closest(".role-option");
    if (!btn) return;
    selectedRole = btn.dataset.role;
    $$(".role-option").forEach((b) => b.classList.toggle("active", b === btn));
  });

  $("#login-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const username = $("#login-username").value.trim();
    const password = $("#login-password").value;
    if (!username || !password) return showLoginError("Please enter both a username and a password.");
    signIn(username, password, selectedRole);
  });

  $("#toggle-pw-btn").addEventListener("click", () => {
    const input = $("#login-password");
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    $("#toggle-pw-btn").textContent = show ? "Hide" : "Show";
  });

  $("#logout-btn").addEventListener("click", () => signOut());
  $$(".theme-toggle-btn").forEach((b) => b.addEventListener("click", () =>
    applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark")));

  $("#mobile-burger-btn").addEventListener("click", () => {
    $("#sidebar").classList.toggle("open");
    $("#drawer-backdrop").classList.toggle("show");
  });
  $("#drawer-backdrop").addEventListener("click", () => {
    $("#sidebar").classList.remove("open");
    $("#drawer-backdrop").classList.remove("show");
  });

  // One click handler for navigation, simulator buttons and incident links.
  document.addEventListener("click", (e) => {
    const nav = e.target.closest("[data-view]");
    if (nav) return switchView(nav.dataset.view);
    const goto = e.target.closest("[data-goto-view]");
    if (goto) return switchView(goto.dataset.gotoView);
    const sim = e.target.closest("[data-scenario]");
    if (sim) return simulate(sim.dataset.scenario, Number($("#sim-count").value));
    const action = e.target.closest("#incident-modal [data-action]");
    if (action) return modalAction(action.dataset.action, action);
    const inc = e.target.closest("[data-incident]");
    if (inc) return openIncident(inc.dataset.incident);
  });

  $("#close-modal-btn").addEventListener("click", closeModal);
  $("#incident-modal").addEventListener("click", (e) => { if (e.target.id === "incident-modal") closeModal(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

  $("#live-toggle").addEventListener("change", (e) => (e.target.checked ? startLive() : stopLive()));
  $("#reset-btn").addEventListener("click", resetDemo);
  $("#export-csv-btn").addEventListener("click", exportCsv);
  $("#events-search").addEventListener("input", renderEvents);
  $("#events-attacks-only").addEventListener("change", refresh);
  $("#incidents-search").addEventListener("input", renderIncidents);
  $("#incidents-status").addEventListener("change", renderIncidents);

  // ---- Start ------------------------------------------------------------------------------
  setupResearch();
  applyTheme(localStorage.getItem("sentinel_theme") || "dark");
  // Still signed in from earlier in this tab? Check the token is still valid.
  if (state.user) {
    api("/auth/me").then(enterApp).catch(() => signOut("", false));
  }
})();
