(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const EXAMPLES = {
    hadoop: {
      sourceLabel: "hadoop-yarn-node-01",
      format: "auto",
      text: [
        "2015-10-18 18:05:27,570 WARN [LeaseRenewer:msrabi@msra-sa-41:9000] org.apache.hadoop.hdfs.LeaseRenewer: Failed to renew lease for DFSClient id=1",
        "2015-10-18 18:06:01,840 ERROR [RMCommunicator Allocator] org.apache.hadoop.mapreduce.v2.app.rm.RMContainerAllocator: ERROR IN CONTACTING RM.",
        "2015-10-18 18:06:26,029 FATAL [IPC Server handler 13 on 62270] org.apache.hadoop.mapred.TaskAttemptListenerImpl: Task: attempt_1445144423722_0020_m_000002_0 - exited : java.net.NoRouteToHostException: No Route to Host from MININT-FNANLI5/127.0.0.1 to msra-sa-41:9000 failed on socket timeout exception: java.net.NoRouteToHostException: No route to host: no further information",
        "2015-10-18 18:06:26,139 ERROR [eventHandlingThread] org.apache.hadoop.yarn.YarnUncaughtExceptionHandler: Thread Thread[eventHandlingThread,5,main] threw an Exception."
      ].join("\n"),
    },
    ci_pytest: {
      sourceLabel: "github-actions-pytest-ci",
      format: "github_actions",
      text: [
        "2026-12-06T01:00:10Z INFO Deployed release v1.4.2 commit a1b2c3d to CI test runner",
        "2026-12-06T01:00:14Z ERROR FAILED tests/test_orders.py::test_discount_calc - AssertionError: expected 15.0 got None",
        "2026-12-06T01:00:15Z ERROR === 2 failed, 14 passed in 0.42s ===",
        "2026-12-06T01:00:16Z ##[error]Process completed with exit code 1."
      ].join("\n"),
    },
    ci_auth: {
      sourceLabel: "github-actions-auth-api",
      format: "github_actions",
      text: [
        "2026-12-06T01:01:00Z INFO Initializing GitHub Actions workflow fetcher",
        "2026-12-06T01:01:02Z INFO Requesting GET /repos/acme/api/actions/runs/901/logs",
        "2026-12-06T01:01:03Z ##[error]GitHub API returned HTTP 403 Forbidden: Resource not accessible by integration (Bad credentials / expired token)",
        "2026-12-06T01:01:04Z ##[error]Process completed with exit code 1."
      ].join("\n"),
    },
    symptom_only: {
      sourceLabel: "ambiguous-gateway-ci",
      format: "auto",
      text: [
        "2026-12-06T01:02:00Z INFO edge-gateway Starting scheduled endpoint poll",
        "2026-12-06T01:02:03Z ERROR edge-gateway HTTP 502 Bad Gateway returned to client",
        "2026-12-06T01:02:04Z [ERROR] Step check-build exited with code 1.",
        "2026-12-06T01:02:05Z ##[error]Process completed with exit code 1."
      ].join("\n"),
    },
  };

  const CAUSE_LABELS = {
    database_pool_misconfiguration: "Database Pool Misconfiguration",
    memory_exhaustion: "Memory Exhaustion / OOM",
    cpu_saturation: "CPU Saturation",
    network_connectivity_failure: "Network Connectivity Failure",
    deployment_regression: "Deployment / Code Regression",
    cache_failure: "Cache Failure",
    disk_capacity_exhaustion: "Disk Capacity Exhaustion",
    service_dependency_timeout: "Service Dependency Timeout",
    auth_permission_misconfiguration: "Auth / Permission Misconfiguration",
    queue_backlog: "Queue Backlog / Worker Lag",
    insufficient_evidence: "Insufficient Evidence (Abstained)",
    unknown: "Unknown / Indeterminate",
  };

  const SYSTEM_DISPLAY_NAMES = {
    baseline_a_rule_based: "Baseline A (Rule-Based)",
    baseline_b_llm: "Baseline B (Single-Pass LLM)",
    baseline_b_single_pass_llm: "Baseline B (Single-Pass LLM)",
    system_c_llm_verified: "System C (LLM + Verifier)",
    system_c_llm_self_critique: "System C (LLM + Verifier)",
    system_d_llm_verified_abstain: "System D (Verified + Abstention)",
  };

  const VIEW_LABELS = {
    overview: "Overview",
    investigate: "Investigate Live",
    pipeline: "Verification Stages",
    history: "Run History",
    benchmarks: "Benchmarks",
  };

  const state = {
    activeView: "overview",
    pipeline: "system_d_llm_verified_abstain",
    activeTab: "paste",
    selectedFile: null,
    currentPayload: null,
    currentRunId: null,
    runs: [],
    overview: null,
    globalQuery: "",
    timelineFilter: "all",
    timelineSearch: "",
    lastRunnerFn: null,
    loadingTimer: null,
    ollamaOnline: false,
  };

  const $ = (id) => document.getElementById(id);

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    return el;
  }

  function formatCauseName(raw) {
    if (!raw) return "Unknown";
    if (CAUSE_LABELS[raw]) return CAUSE_LABELS[raw];
    return raw
      .split("_")
      .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
      .join(" ");
  }

  function formatSystemName(sysKey) {
    return SYSTEM_DISPLAY_NAMES[sysKey] || sysKey || "Unknown";
  }

  function formatPct(val, decimals = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return `${(Number(val) * 100).toFixed(decimals)}%`;
  }

  function formatTimestamp(iso) {
    if (!iso) return "—";
    return String(iso).replace("T", " ").replace("Z", " UTC").slice(0, 19);
  }

  function isAbstainedRun(run) {
    return Boolean(run?.abstained) || ["insufficient_evidence", "unknown"].includes(run?.selected_root_cause);
  }

  function showToast(msg) {
    const toast = $("toast");
    if (!toast) return;
    toast.textContent = msg;
    toast.classList.remove("hidden");
    window.clearTimeout(showToast._timer);
    showToast._timer = window.setTimeout(() => {
      toast.classList.add("hidden");
    }, 2400);
  }

  // --------------------------------------------------------------------------
  // Theme Switch (Default: Light Mode, persistent localStorage)
  // --------------------------------------------------------------------------
  function applyTheme(theme) {
    const normalized = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", normalized);
    const label = $("themeSwitchLabel");
    if (label) {
      label.textContent = normalized === "dark" ? "Light" : "Dark";
    }
    const btn = $("themeToggle");
    if (btn) {
      btn.setAttribute("aria-pressed", String(normalized === "dark"));
    }
  }

  function initTheme() {
    const saved = window.localStorage.getItem("causora_theme") || "light";
    applyTheme(saved);
  }

  function toggleTheme() {
    const curr = document.documentElement.getAttribute("data-theme") || "light";
    const next = curr === "dark" ? "light" : "dark";
    window.localStorage.setItem("causora_theme", next);
    applyTheme(next);
    renderOverview();
  }

  // --------------------------------------------------------------------------
  // Navigation & Global Search
  // --------------------------------------------------------------------------
  function setActiveView(viewName) {
    if (!VIEW_LABELS[viewName]) return;
    state.activeView = viewName;

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });
    const crumb = $("activeViewCrumb");
    if (crumb) crumb.textContent = VIEW_LABELS[viewName];

    const sidebar = $("appSidebar");
    if (sidebar) sidebar.classList.remove("open");

    if (viewName === "pipeline") renderPipelineStages();
    if (viewName === "history") {
      renderRunsHistoryTable();
      renderRunInsights();
    }
    if (viewName === "benchmarks") renderBenchmarkTable();
    if (viewName === "overview") renderOverview();
  }

  function filterRunsByGlobalQuery(runs) {
    const q = state.globalQuery.trim().toLowerCase();
    if (!q) return runs;
    return runs.filter((r) => {
      const hay = [
        r.run_id,
        r.incident_id,
        r.source_label,
        r.system_config,
        r.model_name,
        r.selected_root_cause,
        formatCauseName(r.selected_root_cause),
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }

  // --------------------------------------------------------------------------
  // Right-Pane Workbench State Helpers
  // --------------------------------------------------------------------------
  function setRightState(viewName) {
    const map = {
      empty: $("stateEmpty"),
      loading: $("stateLoading"),
      error: $("stateError"),
      result: $("stateResult"),
    };
    Object.entries(map).forEach(([key, el]) => {
      if (el) el.classList.toggle("hidden", key !== viewName);
    });
  }

  function updateLineCounter() {
    const area = $("logTextarea");
    const counter = $("lineCounter");
    if (!area || !counter) return;
    const val = area.value;
    const lines = val ? val.split(/\r?\n/).length : 0;
    const kb = (new Blob([val]).size / 1024).toFixed(1);
    counter.textContent = `${lines} ${lines === 1 ? "line" : "lines"} · ${kb} KB`;
  }

  function setPipeline(choice) {
    state.pipeline = choice;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.pipeline === choice);
    });
    const modelSel = $("modelSelect");
    if (modelSel) modelSel.disabled = choice === "baseline_a_rule_based";
  }

  function startLoadingProgress() {
    setRightState("loading");
    const stepLabels = [
      "Compressing logs with Drain3...",
      "Retrieving severity-prioritized evidence...",
      "Verifying causal claims & audit gates...",
    ];
    let stepIdx = 0;
    const renderStep = () => {
      const txt = $("loadingStepText");
      if (txt) txt.textContent = stepLabels[stepIdx] || stepLabels[stepLabels.length - 1];
      document.querySelectorAll(".load-step").forEach((el, idx) => {
        el.classList.toggle("active", idx <= stepIdx);
      });
    };
    renderStep();
    window.clearInterval(state.loadingTimer);
    state.loadingTimer = window.setInterval(() => {
      if (stepIdx < stepLabels.length - 1) {
        stepIdx += 1;
        renderStep();
      }
    }, 900);
  }

  function stopLoadingProgress() {
    window.clearInterval(state.loadingTimer);
  }

  function parseErrorDetail(errPayload, statusCode) {
    if (errPayload && typeof errPayload === "object") {
      const detail = errPayload.detail;
      if (typeof detail === "string") {
        return { title: `Request Failed (${statusCode})`, message: detail };
      }
      if (detail && typeof detail === "object") {
        return {
          title: detail.error_type || `Request Failed (${statusCode})`,
          message: detail.message || JSON.stringify(detail),
        };
      }
      if (errPayload.message) {
        return { title: errPayload.error_type || `Request Failed (${statusCode})`, message: errPayload.message };
      }
    }
    return { title: `Request Failed (${statusCode})`, message: "Unexpected error returned by FastAPI." };
  }

  function showErrorState(title, message, showOfflineSwitch = false) {
    stopLoadingProgress();
    $("errorTitle").textContent = title;
    $("errorMessage").textContent = showOfflineSwitch
      ? `${message} Tip: Start local Ollama ('ollama serve') to use System D LLM mode, or click "Switch to Baseline A (Offline Rules) & Run" below for immediate offline verification.`
      : message;
    $("switchOfflineBtn").classList.toggle("hidden", !showOfflineSwitch);
    setRightState("error");
  }

  // --------------------------------------------------------------------------
  // Live Backend Fetching
  // --------------------------------------------------------------------------
  async function refreshSystemStatus() {
    const pill = $("engineStatusPill");
    const text = $("engineStatusText");
    if (!pill || !text) return;

    try {
      const resp = await fetch("/api/system/status");
      const data = await resp.json();
      state.ollamaOnline = Boolean(data.ollama_reachable);

      const select = $("modelSelect");
      const models = Array.isArray(data.available_models) ? data.available_models : [];
      const fallbackModel = data.default_model || "qwen2.5:3b";
      const ordered = models.length ? [...models] : [fallbackModel];
      if (fallbackModel && !ordered.includes(fallbackModel)) {
        ordered.unshift(fallbackModel);
      }
      const prevVal = select.value;
      select.innerHTML = "";
      ordered.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        select.appendChild(opt);
      });
      select.value = ordered.includes(prevVal) ? prevVal : fallbackModel;

      pill.classList.remove("status-checking", "status-online", "status-offline");
      if (state.ollamaOnline) {
        pill.classList.add("status-online");
        text.textContent = `Ollama Online (${select.value})`;
        pill.title = "Local Ollama daemon reachable.";
      } else {
        pill.classList.add("status-offline");
        text.textContent = "Ollama Offline — Rules Ready";
        pill.title = "Start 'ollama serve' for System D LLM mode, or switch to Baseline A (Rules).";
      }
    } catch (_err) {
      pill.classList.remove("status-checking", "status-online");
      pill.classList.add("status-offline");
      text.textContent = "Backend Status Unknown";
    }
  }

  async function refreshDashboardData() {
    try {
      const [runsRes, overviewRes] = await Promise.allSettled([
        fetch("/api/runs?limit=40"),
        fetch("/overview"),
      ]);

      if (runsRes.status === "fulfilled" && runsRes.value.ok) {
        const runsPayload = await runsRes.value.json();
        state.runs = Array.isArray(runsPayload.runs) ? runsPayload.runs : [];
      }

      if (overviewRes.status === "fulfilled" && overviewRes.value.ok) {
        state.overview = await overviewRes.value.json();
      }
    } catch (_err) {
      // Preserve last fetched state cleanly on transient failures
    }

    renderSidebarHistory();
    renderOverview();
    renderRunsHistoryTable();
    renderRunInsights();
    renderBenchmarkTable();
    renderPipelineStages();
  }

  // --------------------------------------------------------------------------
  // Overview Charts & KPIs (Pure SVG, zero CDN dependency)
  // --------------------------------------------------------------------------
  function renderSparkline(svgElRef, values, strokeColor) {
    if (!svgElRef) return;
    svgElRef.innerHTML = "";
    const pts = values.length >= 2 ? values : [0.5, 0.5];
    const w = 84;
    const h = 32;
    const pad = 4;
    const minVal = Math.min(...pts);
    const maxVal = Math.max(...pts);
    const span = maxVal - minVal || 1;

    const coords = pts.map((v, idx) => {
      const x = (idx / (pts.length - 1)) * (w - pad * 2) + pad;
      const y = h - pad - ((v - minVal) / span) * (h - pad * 2);
      return [x, y];
    });

    const lineD = coords.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    const areaD = `${lineD} L${coords[coords.length - 1][0].toFixed(1)},${h} L${coords[0][0].toFixed(1)},${h} Z`;

    svgElRef.appendChild(
      svgEl("path", {
        d: areaD,
        fill: strokeColor,
        "fill-opacity": "0.14",
      })
    );
    svgElRef.appendChild(
      svgEl("path", {
        d: lineD,
        fill: "none",
        stroke: strokeColor,
        "stroke-width": "2",
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
      })
    );
  }

  function renderSupportTrendChart(runs) {
    const svg = $("supportTrendChart");
    const emptyNotice = $("trendEmptyNotice");
    const sub = $("trendSummarySub");
    if (!svg) return;
    svg.innerHTML = "";

    const ordered = [...runs].slice(0, 14).reverse();
    if (!ordered.length) {
      if (emptyNotice) emptyNotice.classList.remove("hidden");
      if (sub) sub.textContent = "No persisted runs yet — launch a live investigation to plot verification scores";
      return;
    }
    if (emptyNotice) emptyNotice.classList.add("hidden");

    const w = 640;
    const h = 210;
    const left = 44;
    const right = 42;
    const top = 18;
    const bottom = 32;
    const plotW = w - left - right;
    const plotH = h - top - bottom;

    // SVG Gradient definition
    const defs = svgEl("defs");
    const grad = svgEl("linearGradient", { id: "causoraAreaGrad", x1: "0", y1: "0", x2: "0", y2: "1" });
    grad.appendChild(svgEl("stop", { offset: "0%", "stop-color": "var(--violet)", "stop-opacity": "0.34" }));
    grad.appendChild(svgEl("stop", { offset: "70%", "stop-color": "var(--mint)", "stop-opacity": "0.14" }));
    grad.appendChild(svgEl("stop", { offset: "100%", "stop-color": "var(--mint)", "stop-opacity": "0.02" }));
    defs.appendChild(grad);
    svg.appendChild(defs);

    // Horizontal Y grid lines (0%, 25%, 50%, 75%, 100%)
    [0, 25, 50, 75, 100].forEach((pct) => {
      const y = top + plotH - (pct / 100) * plotH;
      svg.appendChild(
        svgEl("line", {
          x1: left,
          y1: y.toFixed(1),
          x2: w - right,
          y2: y.toFixed(1),
          stroke: "var(--border)",
          "stroke-width": "1",
        })
      );
      const label = svgEl("text", {
        x: left - 8,
        y: (y + 3).toFixed(1),
        "text-anchor": "end",
        "font-size": "10.5",
        fill: "var(--text-dim)",
      });
      label.textContent = `${pct}%`;
      svg.appendChild(label);
    });

    // 55% Gate Threshold dashed line
    const gateY = top + plotH - 0.55 * plotH;
    svg.appendChild(
      svgEl("line", {
        x1: left,
        y1: gateY.toFixed(1),
        x2: w - right,
        y2: gateY.toFixed(1),
        stroke: "var(--amber)",
        "stroke-width": "1.5",
        "stroke-dasharray": "5 4",
      })
    );

    const points = ordered.map((run, idx) => {
      const score = Math.max(0, Math.min(1, Number(run.overall_support_score || 0)));
      const x = ordered.length === 1 ? left + plotW / 2 : left + (idx / (ordered.length - 1)) * plotW;
      const y = top + plotH - score * plotH;
      return { x, y, score, run };
    });

    if (points.length >= 2) {
      let lineD = `M${points[0].x.toFixed(1)},${points[0].y.toFixed(1)}`;
      for (let i = 1; i < points.length; i += 1) {
        const prev = points[i - 1];
        const curr = points[i];
        const cx = (prev.x + curr.x) / 2;
        lineD += ` C${cx.toFixed(1)},${prev.y.toFixed(1)} ${cx.toFixed(1)},${curr.y.toFixed(1)} ${curr.x.toFixed(1)},${curr.y.toFixed(1)}`;
      }
      const areaD = `${lineD} L${points[points.length - 1].x.toFixed(1)},${(top + plotH).toFixed(1)} L${points[0].x.toFixed(1)},${(top + plotH).toFixed(1)} Z`;

      svg.appendChild(svgEl("path", { d: areaD, fill: "url(#causoraAreaGrad)" }));
      svg.appendChild(
        svgEl("path", {
          d: lineD,
          fill: "none",
          stroke: "var(--violet)",
          "stroke-width": "2.6",
          "stroke-linecap": "round",
        })
      );
    }

    // Points & X labels
    const labelStep = Math.max(1, Math.ceil(points.length / 6));
    points.forEach((pt, idx) => {
      const isAbst = isAbstainedRun(pt.run);
      const circle = svgEl("circle", {
        cx: pt.x.toFixed(1),
        cy: pt.y.toFixed(1),
        r: "4.8",
        fill: isAbst ? "var(--amber)" : "var(--mint)",
        stroke: "var(--surface-solid)",
        "stroke-width": "2",
        style: "cursor:pointer",
      });
      const title = svgEl("title");
      title.textContent = `${pt.run.source_label || pt.run.incident_id}: ${Math.round(pt.score * 100)}% (${formatCauseName(pt.run.selected_root_cause)})`;
      circle.appendChild(title);
      circle.addEventListener("click", () => {
        loadPersistedRun(pt.run.run_id);
        setActiveView("investigate");
      });
      svg.appendChild(circle);

      if (idx % labelStep === 0 || idx === points.length - 1) {
        const anchor = idx === points.length - 1 && points.length > 1 ? "end" : "middle";
        const xl = svgEl("text", {
          x: pt.x.toFixed(1),
          y: h - 10,
          "text-anchor": anchor,
          "font-size": "10",
          fill: "var(--text-dim)",
        });
        const rawLabel = pt.run.source_label || pt.run.run_id || `#${idx + 1}`;
        xl.textContent = rawLabel.length > 10 ? `${rawLabel.slice(0, 9)}…` : rawLabel;
        svg.appendChild(xl);
      }
    });

    const avg = points.reduce((acc, p) => acc + p.score, 0) / points.length;
    if (sub) {
      sub.textContent = `Last ${points.length} run(s) · Avg deterministic support score: ${(avg * 100).toFixed(1)}%`;
    }
  }

  function renderOutcomeDonut(runs) {
    const svg = $("outcomeDonutChart");
    const legend = $("outcomeLegend");
    if (!svg || !legend) return;
    svg.innerHTML = "";
    legend.innerHTML = "";

    const total = runs.length;
    const groundedRuns = runs.filter((r) => !isAbstainedRun(r));
    const abstainedRuns = runs.filter((r) => isAbstainedRun(r));

    const isDark = (document.documentElement.getAttribute("data-theme") || "light") === "dark";
    const palette = isDark
      ? ["#A55704", "#F3D2AF", "#F8EADC", "#4ADE80", "#C9761A"]
      : ["#8D9059", "#654D3E", "#C5C598", "#4B7242", "#A55704"];
    const categoryCounts = new Map();
    groundedRuns.forEach((r) => {
      const k = formatCauseName(r.selected_root_cause);
      categoryCounts.set(k, (categoryCounts.get(k) || 0) + 1);
    });

    const slices = [];
    Array.from(categoryCounts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .forEach(([label, count], idx) => {
        slices.push({ label, count, color: palette[idx % palette.length] });
      });

    const topSum = slices.reduce((s, item) => s + item.count, 0);
    const otherGrounded = Math.max(0, groundedRuns.length - topSum);
    if (otherGrounded > 0) {
      slices.push({ label: "Other Grounded", count: otherGrounded, color: isDark ? "#4ADE80" : "#4B7242" });
    }
    if (abstainedRuns.length > 0) {
      slices.push({ label: "Safely Abstained", count: abstainedRuns.length, color: isDark ? "#F3D2AF" : "#A55704" });
    }

    const r = 64;
    const cx = 90;
    const cy = 90;
    const circ = 2 * Math.PI * r;

    if (!total) {
      svg.appendChild(
        svgEl("circle", {
          cx,
          cy,
          r,
          fill: "none",
          stroke: "var(--border)",
          "stroke-width": "20",
        })
      );
    } else {
      let offset = 0;
      slices.forEach((slice) => {
        const frac = slice.count / total;
        const dash = Math.max(2, frac * circ);
        const seg = svgEl("circle", {
          cx,
          cy,
          r,
          fill: "none",
          stroke: slice.color,
          "stroke-width": "20",
          "stroke-dasharray": `${dash.toFixed(2)} ${(circ - dash).toFixed(2)}`,
          "stroke-dashoffset": (-offset).toFixed(2),
          transform: `rotate(-90 ${cx} ${cy})`,
        });
        svg.appendChild(seg);
        offset += frac * circ;
      });
    }

    const centerNum = svgEl("text", {
      x: cx,
      y: cy - 2,
      "text-anchor": "middle",
      "font-size": "24",
      "font-weight": "800",
      fill: "var(--text)",
    });
    centerNum.textContent = String(total);
    svg.appendChild(centerNum);

    const centerSub = svgEl("text", {
      x: cx,
      y: cy + 16,
      "text-anchor": "middle",
      "font-size": "11",
      fill: "var(--text-dim)",
    });
    centerSub.textContent = total === 1 ? "Run" : "Runs";
    svg.appendChild(centerSub);

    if (!slices.length) {
      const emptyNote = document.createElement("div");
      emptyNote.className = "history-empty";
      emptyNote.textContent = "Run investigations to view root-cause breakdown.";
      legend.appendChild(emptyNote);
      return;
    }

    slices.forEach((slice) => {
      const row = document.createElement("div");
      row.className = "legend-row";

      const left = document.createElement("span");
      left.className = "legend-left";
      const sw = document.createElement("span");
      sw.className = "legend-swatch";
      sw.style.background = slice.color;
      const lbl = document.createElement("span");
      lbl.textContent = slice.label;
      left.append(sw, lbl);

      const right = document.createElement("strong");
      const pct = Math.round((slice.count / total) * 100);
      right.textContent = `${pct}% (${slice.count})`;

      row.append(left, right);
      legend.appendChild(row);
    });
  }

  function renderOverview() {
    const runs = filterRunsByGlobalQuery(state.runs);
    const total = runs.length;
    const grounded = runs.filter((r) => !isAbstainedRun(r)).length;
    const abstained = runs.filter((r) => isAbstainedRun(r)).length;

    const kpiTotal = $("kpiTotalRuns");
    const kpiGrounded = $("kpiGroundedRuns");
    const kpiAbstained = $("kpiAbstainedRuns");
    const kpiSelective = $("kpiSelectiveAcc");

    const dbTotal = state.overview?.stats?.total_investigations;
    const displayTotal = state.globalQuery ? total : Math.max(total, dbTotal || 0);
    if (kpiTotal) kpiTotal.textContent = String(displayTotal);
    if (kpiGrounded) kpiGrounded.textContent = String(grounded);
    if (kpiAbstained) kpiAbstained.textContent = String(abstained);

    const bySystem = state.overview?.latest_evaluation?.summary?.by_system || {};
    const sysD = bySystem.system_d_llm_verified_abstain;
    if (kpiSelective) {
      kpiSelective.textContent = sysD ? formatPct(sysD.selective_accuracy, 1) : "—";
    }
    const selDelta = $("kpiSelectiveDelta");
    if (selDelta && sysD) {
      selDelta.textContent = `${formatPct(sysD.unsupported_claim_rate, 1)} unsupported claims (${sysD.answered_cases}/${sysD.evaluated_cases} answered)`;
    }

    const totalSeq = runs.slice(0, 8).map((_, idx) => idx + 1);
    const scoreSeq = [...runs].slice(0, 8).reverse().map((r) => Number(r.overall_support_score || 0));
    const abstainSeq = [...runs].slice(0, 8).reverse().map((r) => (isAbstainedRun(r) ? 1 : 0.2));

    renderSparkline($("sparkTotal"), totalSeq.length >= 2 ? totalSeq : [1, 2], "var(--violet)");
    renderSparkline($("sparkGrounded"), scoreSeq.length >= 2 ? scoreSeq : [0.6, 0.8], "var(--emerald)");
    renderSparkline($("sparkAbstained"), abstainSeq.length >= 2 ? abstainSeq : [0.2, 0.4], "var(--amber)");
    renderSparkline($("sparkSelective"), [0.87, 0.72, 0.78, 1.0], "var(--mint)");

    renderSupportTrendChart(runs);
    renderOutcomeDonut(runs);

    // Recent Activity list (Overview)
    const recentBox = $("overviewRecentList");
    if (recentBox) {
      recentBox.innerHTML = "";
      if (!runs.length) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent = state.globalQuery
          ? "No persisted runs match your search."
          : "No investigations yet. Click '+ New Live Investigation' to get started.";
        recentBox.appendChild(empty);
      } else {
        runs.slice(0, 6).forEach((run) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "activity-item";

          const left = document.createElement("div");
          left.style.minWidth = "0";
          const titleRow = document.createElement("div");
          titleRow.className = "history-cause";
          const dot = document.createElement("span");
          const abst = isAbstainedRun(run);
          dot.className = abst ? "dot-abstained" : "dot-accepted";
          const titleText = document.createElement("span");
          titleText.textContent = `${formatCauseName(run.selected_root_cause)} · ${run.source_label || run.incident_id}`;
          titleRow.append(dot, titleText);

          const subText = document.createElement("div");
          subText.className = "history-meta";
          subText.textContent = `${formatSystemName(run.system_config)} · ${formatTimestamp(run.created_at)}`;
          left.append(titleRow, subText);

          const pill = document.createElement("span");
          pill.className = `outcome-pill ${abst ? "abstained" : "accepted"}`;
          const pct = Math.round((Number(run.overall_support_score) || 0) * 100);
          pill.textContent = `${pct}%`;

          btn.append(left, pill);
          btn.addEventListener("click", () => {
            loadPersistedRun(run.run_id);
            setActiveView("investigate");
          });
          recentBox.appendChild(btn);
        });
      }
    }

    // Overview System Selective Accuracy Leaderboard
    const lbBox = $("overviewLeaderboard");
    if (lbBox) {
      lbBox.innerHTML = "";
      const keys = Object.keys(bySystem);
      if (!keys.length) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent = "No Phase 8 evaluation results loaded from backend.";
        lbBox.appendChild(empty);
      } else {
        keys.forEach((sysKey) => {
          const m = bySystem[sysKey];
          const acc = Number(m.selective_accuracy || 0);
          const unsup = Number(m.unsupported_claim_rate || 0);

          const row = document.createElement("div");
          row.className = "lb-row";

          const top = document.createElement("div");
          top.className = "lb-top";
          const nameSpan = document.createElement("span");
          nameSpan.textContent = formatSystemName(sysKey);
          const metricSpan = document.createElement("span");
          metricSpan.textContent = `${formatPct(acc, 1)} sel acc · ${formatPct(unsup, 1)} unsup`;
          top.append(nameSpan, metricSpan);

          const track = document.createElement("div");
          track.className = "lb-track";
          const fill = document.createElement("div");
          fill.className = "lb-fill";
          fill.style.width = `${Math.max(0, Math.min(100, Math.round(acc * 100)))}%`;
          track.appendChild(fill);

          row.append(top, track);
          lbBox.appendChild(row);
        });
      }
    }
  }

  // --------------------------------------------------------------------------
  // View 3: Verification Stages Kanban Pipeline
  // --------------------------------------------------------------------------
  function renderPipelineStages() {
    const board = $("pipelineColumns");
    const sub = $("pipelineViewSub");
    if (!board) return;
    board.innerHTML = "";

    const p = state.currentPayload;
    if (p && p.verdict) {
      const v = p.verdict;
      const stats = p.ingestion_stats || {};
      const abst = Boolean(v.abstained) || ["insufficient_evidence", "unknown"].includes(v.selected_root_cause);
      if (sub) {
        sub.textContent = `Live trace for ${v.run_id || "current run"} (${p.source_label || p.incident_id}) — ${v.decision_status}`;
      }

      const columns = [
        {
          title: "1. Ingestion & UTC",
          tone: "stage-violet",
          cards: [
            { h: "Raw Lines", d: `${stats.raw_lines ?? 0} lines parsed from source` },
            { h: "Log Format", d: `Detected format: ${stats.detected_format || "auto"}` },
          ],
        },
        {
          title: "2. Drain3 Noise Gate",
          tone: "stage-violet",
          cards: [
            { h: "Template Folding", d: `${stats.unique_templates ?? 0} unique log templates` },
            { h: "INFO Collapsed", d: `${stats.dropped_info_repeats ?? 0} routine repeats removed` },
            { h: "Retained Timeline", d: `${stats.retained_events ?? (p.events || []).length} events sorted UTC` },
          ],
        },
        {
          title: "3. Hypothesis Proposal",
          tone: "stage-mint",
          cards: [
            { h: "Pipeline Mode", d: formatSystemName(v.system_config) },
            { h: "Initial Model Output", d: v.llm_raw_hypothesis ? formatCauseName(v.llm_raw_hypothesis.selected_root_cause) : formatCauseName(v.selected_root_cause) },
          ],
        },
        {
          title: "4. Verifier Audit",
          tone: "stage-amber",
          cards: [
            { h: "Direct Mechanisms", d: `${(v.direct_evidence_ids || []).length} direct event(s): ${(v.direct_evidence_ids || []).join(", ") || "None"}` },
            { h: "Contradictions", d: (v.detected_contradictions || []).length ? v.detected_contradictions.join(", ") : "0 contradictions detected" },
            { h: "Support Score", d: `${Math.round((v.overall_support_score || 0) * 100)}% vs 55% threshold` },
          ],
        },
        {
          title: "5. Final Policy Gate",
          tone: abst ? "stage-amber" : "stage-mint",
          cards: [
            { h: abst ? "Safely Abstained" : "Grounded Diagnosis", d: formatCauseName(v.selected_root_cause) },
            { h: "Actionable Guidance", d: `${(v.recommended_next_steps || []).length} non-destructive check(s)` },
          ],
        },
      ];

      columns.forEach((col) => {
        const colEl = document.createElement("div");
        colEl.className = `stage-col ${col.tone}`;
        const hdr = document.createElement("div");
        hdr.className = "stage-header";
        hdr.textContent = col.title;
        colEl.appendChild(hdr);

        col.cards.forEach((card) => {
          const item = document.createElement("div");
          item.className = "stage-item";
          const st = document.createElement("strong");
          st.textContent = card.h;
          const sp = document.createElement("span");
          sp.textContent = card.d;
          item.append(st, sp);
          colEl.appendChild(item);
        });
        board.appendChild(colEl);
      });
      return;
    }

    if (sub) {
      sub.textContent = `Architectural 5-stage reliability flow (${state.runs.length} persisted run(s) in SQLite). Run or select any investigation to inspect its live trace.`;
    }
    const blueprint = [
      { title: "1. Ingestion & UTC", tone: "stage-violet", items: [["Multi-Source Adapter", "Paste logs, upload files, GitHub CI, Docker, Loghub"], ["GT Isolation", "Strips all ground-truth labels before analysis"]] },
      { title: "2. Drain3 Compression", tone: "stage-violet", items: [["Template Mining", "Folds repetitive INFO heartbeats & blocks"], ["Severity Priority", "Preserves FATAL, ERROR, Exception, WARN lines up to 60 events"]] },
      { title: "3. Evidence Retrieval", tone: "stage-mint", items: [["TF-IDF + Severity Boost", "Ranks highest-signal causal events as E001..E060"], ["System Choice", "Runs System D (Ollama LLM + Verifier) or Baseline A rules"]] },
      { title: "4. Verifier Audit", tone: "stage-amber", items: [["Direct Mechanism Rules", "Audits each cited E-ID for real failure signatures"], ["Anti-Hallucination Guard", "Rejects symptom-only or bare [ERROR] guesswork"]] },
      { title: "5. Abstention Gate", tone: "stage-mint", items: [["Support Gate >= 55%", "Accepts only diagnoses backed by >= 1 direct proof"], ["Safe Next Steps", "Outputs read-only verification commands if abstained"]] },
    ];
    blueprint.forEach((col) => {
      const colEl = document.createElement("div");
      colEl.className = `stage-col ${col.tone}`;
      const hdr = document.createElement("div");
      hdr.className = "stage-header";
      hdr.textContent = col.title;
      colEl.appendChild(hdr);
      col.items.forEach(([h, d]) => {
        const item = document.createElement("div");
        item.className = "stage-item";
        const st = document.createElement("strong");
        st.textContent = h;
        const sp = document.createElement("span");
        sp.textContent = d;
        item.append(st, sp);
        colEl.appendChild(item);
      });
      board.appendChild(colEl);
    });
  }

  // --------------------------------------------------------------------------
  // View 4: Run History Table & Insights
  // --------------------------------------------------------------------------
  function renderRunsHistoryTable() {
    const tbody = $("runsTableBody");
    if (!tbody) return;
    tbody.innerHTML = "";

    const runs = filterRunsByGlobalQuery(state.runs);
    if (!runs.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "history-empty";
      td.textContent = state.globalQuery ? "No matching runs found." : "No persisted investigations in SQLite yet.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    runs.forEach((run) => {
      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      const abst = isAbstainedRun(run);
      const cells = [
        run.run_id || "—",
        run.source_label || run.incident_id || "—",
        `${formatSystemName(run.system_config)} · ${run.model_name || "rules"}`,
      ];

      cells.forEach((val, idx) => {
        const td = document.createElement("td");
        if (idx === 0) {
          const code = document.createElement("code");
          code.textContent = val;
          td.appendChild(code);
        } else {
          td.textContent = val;
        }
        tr.appendChild(td);
      });

      const outcomeTd = document.createElement("td");
      const pill = document.createElement("span");
      pill.className = `outcome-pill ${abst ? "abstained" : "accepted"}`;
      pill.textContent = abst ? "Abstained" : "Grounded";
      outcomeTd.appendChild(pill);
      tr.appendChild(outcomeTd);

      const causeTd = document.createElement("td");
      causeTd.textContent = formatCauseName(run.selected_root_cause);
      tr.appendChild(causeTd);

      const scoreTd = document.createElement("td");
      scoreTd.textContent = `${Math.round((Number(run.overall_support_score) || 0) * 100)}%`;
      tr.appendChild(scoreTd);

      const tsTd = document.createElement("td");
      tsTd.textContent = formatTimestamp(run.created_at);
      tr.appendChild(tsTd);

      tr.addEventListener("click", () => {
        loadPersistedRun(run.run_id);
        setActiveView("investigate");
      });
      tbody.appendChild(tr);
    });
  }

  function renderRunInsights() {
    const box = $("runInsightsBars");
    if (!box) return;
    box.innerHTML = "";
    const runs = state.runs;
    const total = runs.length;

    if (!total) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "No runs yet to summarize.";
      box.appendChild(empty);
      return;
    }

    const grounded = runs.filter((r) => !isAbstainedRun(r)).length;
    const abstained = runs.filter((r) => isAbstainedRun(r)).length;
    const sysDCount = runs.filter((r) => r.system_config === "system_d_llm_verified_abstain").length;
    const avgScore = runs.reduce((acc, r) => acc + Number(r.overall_support_score || 0), 0) / total;

    const metrics = [
      { label: "Grounded Rate", text: `${grounded}/${total} (${Math.round((grounded / total) * 100)}%)`, pct: (grounded / total) * 100 },
      { label: "Safe Abstention Rate", text: `${abstained}/${total} (${Math.round((abstained / total) * 100)}%)`, pct: (abstained / total) * 100 },
      { label: "System D Share", text: `${sysDCount}/${total} (${Math.round((sysDCount / total) * 100)}%)`, pct: (sysDCount / total) * 100 },
      { label: "Mean Support Score", text: `${(avgScore * 100).toFixed(1)}%`, pct: avgScore * 100 },
    ];

    metrics.forEach((m) => {
      const row = document.createElement("div");
      row.className = "lb-row";
      const top = document.createElement("div");
      top.className = "lb-top";
      const l = document.createElement("span");
      l.textContent = m.label;
      const v = document.createElement("span");
      v.textContent = m.text;
      top.append(l, v);
      const track = document.createElement("div");
      track.className = "lb-track";
      const fill = document.createElement("div");
      fill.className = "lb-fill";
      fill.style.width = `${Math.max(0, Math.min(100, Math.round(m.pct)))}%`;
      track.appendChild(fill);
      row.append(top, track);
      box.appendChild(row);
    });
  }

  // --------------------------------------------------------------------------
  // View 5: Benchmarks Table
  // --------------------------------------------------------------------------
  function renderBenchmarkTable() {
    const tbody = $("benchmarkTableBody");
    if (!tbody) return;
    tbody.innerHTML = "";

    const bySystem = state.overview?.latest_evaluation?.summary?.by_system || {};
    const keys = Object.keys(bySystem);

    if (!keys.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 9;
      td.className = "history-empty";
      td.textContent = "No evaluation results JSON found in experiments/results.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    keys.forEach((sysKey) => {
      const m = bySystem[sysKey];
      const tr = document.createElement("tr");
      const latency = m.mean_processing_time_ms != null ? `${Math.round(m.mean_processing_time_ms)} ms` : "—";
      const cells = [
        formatSystemName(sysKey),
        String(m.evaluated_cases ?? m.total_cases ?? "—"),
        formatPct(m.root_cause_accuracy, 2),
        formatPct(m.decision_accuracy, 2),
        formatPct(m.selective_accuracy, 2),
        formatPct(m.unsupported_claim_rate, 2),
        formatPct(m.abstention_rate, 2),
        formatPct(m.contradiction_detection_rate_verifier, 2),
        latency,
      ];
      cells.forEach((val, idx) => {
        const td = document.createElement("td");
        if (idx === 4 && sysKey === "system_d_llm_verified_abstain") {
          const pill = document.createElement("span");
          pill.className = "outcome-pill accepted";
          pill.textContent = val;
          td.appendChild(pill);
        } else {
          td.textContent = val;
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  // --------------------------------------------------------------------------
  // Sidebar History & Live Workbench Rendering
  // --------------------------------------------------------------------------
  function renderSidebarHistory() {
    const list = $("historyList");
    const countPill = $("historyCountPill");
    const runs = filterRunsByGlobalQuery(state.runs);
    if (countPill) countPill.textContent = String(runs.length);
    if (!list) return;

    list.innerHTML = "";
    if (!runs.length) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = state.globalQuery ? "No runs match search." : "No persisted investigations yet.";
      list.appendChild(empty);
      return;
    }

    runs.forEach((run) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item";
      if (run.run_id === state.currentRunId) btn.classList.add("active");

      const top = document.createElement("div");
      top.className = "history-top";

      const causeWrap = document.createElement("span");
      causeWrap.className = "history-cause";
      const dot = document.createElement("span");
      dot.className = isAbstainedRun(run) ? "dot-abstained" : "dot-accepted";
      const causeLabel = document.createElement("span");
      causeLabel.textContent = formatCauseName(run.selected_root_cause);
      causeWrap.append(dot, causeLabel);

      const scoreSpan = document.createElement("span");
      scoreSpan.className = "count-pill";
      const pct = run.overall_support_score != null ? Math.round(run.overall_support_score * 100) : 0;
      scoreSpan.textContent = `${pct}%`;

      top.append(causeWrap, scoreSpan);

      const meta = document.createElement("div");
      meta.className = "history-meta";
      const leftMeta = document.createElement("span");
      leftMeta.textContent = `${run.source_label || run.incident_id} · ${run.model_name || "rules"}`;
      const rightMeta = document.createElement("span");
      rightMeta.textContent = formatTimestamp(run.created_at).slice(5, 19);
      meta.append(leftMeta, rightMeta);

      btn.append(top, meta);
      btn.addEventListener("click", () => loadPersistedRun(run.run_id));
      list.appendChild(btn);
    });
  }

  async function loadPersistedRun(runId) {
    startLoadingProgress();
    try {
      const resp = await fetch(`/api/runs/${encodeURIComponent(runId)}`);
      const data = await resp.json();
      if (!resp.ok) {
        const parsed = parseErrorDetail(data, resp.status);
        showErrorState(parsed.title, parsed.message);
        return;
      }
      renderPayload(data);
    } catch (err) {
      showErrorState("Failed to Load Investigation", String(err));
    }
  }

  function renderTimelineRows() {
    const container = $("timelineRows");
    const payload = state.currentPayload;
    if (!container || !payload) return;

    const events = Array.isArray(payload.events) ? payload.events : [];
    const directSet = new Set(payload.verdict?.direct_evidence_ids || []);
    const citedSet = new Set(payload.verdict?.supporting_evidence_ids || []);
    const search = (state.timelineSearch || "").trim().toLowerCase();

    const filtered = events.filter((ev) => {
      const sev = (ev.severity || "info").toLowerCase();
      if (state.timelineFilter === "fatal_error" && !["critical", "high", "error"].includes(sev)) {
        return false;
      }
      if (state.timelineFilter === "warn" && sev !== "warning") {
        return false;
      }
      if (state.timelineFilter === "cited" && !directSet.has(ev.id) && !citedSet.has(ev.id)) {
        return false;
      }
      if (search) {
        const hay = `${ev.id} ${ev.service} ${ev.description} ${ev.severity}`.toLowerCase();
        if (!hay.includes(search)) return false;
      }
      return true;
    });

    container.innerHTML = "";
    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "No timeline events match the active severity or keyword filter.";
      container.appendChild(empty);
      return;
    }

    filtered.forEach((ev) => {
      const row = document.createElement("div");
      row.id = `ev-row-${ev.id}`;
      row.className = "ev-row";
      const isDirect = directSet.has(ev.id);
      const isCited = citedSet.has(ev.id);
      if (isDirect) {
        row.classList.add("ev-direct");
      } else if (isCited) {
        row.classList.add("ev-cited-only");
      }

      const idCol = document.createElement("div");
      idCol.className = "ev-id-col";
      idCol.textContent = ev.id;

      const tsCol = document.createElement("div");
      tsCol.className = "ev-ts-col";
      const iso = String(ev.timestamp || "");
      tsCol.title = iso;
      tsCol.textContent = iso.includes("T") ? iso.split("T")[1].replace("Z", "").slice(0, 12) : iso.slice(0, 12);

      const sevCol = document.createElement("div");
      const sevBadge = document.createElement("span");
      const sevNorm = (ev.severity || "info").toLowerCase();
      sevBadge.className = `sev-badge sev-${sevNorm}`;
      sevBadge.textContent = sevNorm === "critical" ? "FATAL" : sevNorm === "warning" ? "WARN" : sevNorm.toUpperCase();
      sevCol.appendChild(sevBadge);

      const msgCol = document.createElement("div");
      msgCol.className = "ev-msg-col";

      const msgTop = document.createElement("div");
      msgTop.className = "ev-msg-top";
      const svcSpan = document.createElement("span");
      svcSpan.className = "ev-service";
      svcSpan.textContent = `${ev.service} · ${ev.event_type}`;
      msgTop.appendChild(svcSpan);

      if (ev.repeat_count && ev.repeat_count > 1) {
        const rep = document.createElement("span");
        rep.className = "count-pill";
        rep.textContent = `x${ev.repeat_count}`;
        msgTop.appendChild(rep);
      }

      if (isDirect) {
        const directTag = document.createElement("span");
        directTag.className = "direct-tag";
        directTag.textContent = "DIRECT PROOF";
        msgTop.appendChild(directTag);
      }

      const desc = document.createElement("div");
      desc.className = "ev-desc";
      desc.textContent = ev.description || "";

      msgCol.append(msgTop, desc);
      row.append(idCol, tsCol, sevCol, msgCol);
      container.appendChild(row);
    });
  }

  function scrollToEvidenceRow(evidenceId) {
    if (!document.getElementById(`ev-row-${evidenceId}`)) {
      state.timelineFilter = "all";
      state.timelineSearch = "";
      if ($("timelineSearchInput")) $("timelineSearchInput").value = "";
      document.querySelectorAll(".filter-pill").forEach((b) => {
        b.classList.toggle("active", b.dataset.filter === "all");
      });
      renderTimelineRows();
    }
    const target = document.getElementById(`ev-row-${evidenceId}`);
    if (!target) {
      showToast(`Evidence ${evidenceId} not found in timeline`);
      return;
    }
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    target.classList.remove("flash-highlight");
    void target.offsetWidth;
    target.classList.add("flash-highlight");
    window.setTimeout(() => target.classList.remove("flash-highlight"), 1800);
  }

  function renderPayload(payload) {
    stopLoadingProgress();
    state.currentPayload = payload;
    const v = payload.verdict || {};
    state.currentRunId = v.run_id || null;

    const isAbstained = Boolean(v.abstained) || ["insufficient_evidence", "unknown"].includes(v.selected_root_cause);
    const banner = $("verdictBanner");
    banner.classList.toggle("verdict-accepted", !isAbstained);
    banner.classList.toggle("verdict-abstained", isAbstained);

    $("verdictStatusBadge").textContent = isAbstained
      ? "SAFELY ABSTAINED — INSUFFICIENT EVIDENCE"
      : "GROUNDED DIAGNOSIS";
    $("verdictRunId").textContent = v.run_id || "RUN-LIVE";
    $("verdictPipelinePill").textContent =
      v.system_config === "baseline_a_rule_based"
        ? "Baseline A (Rules)"
        : `System D (${v.model_name || "LLM"})`;

    $("verdictTitle").textContent = formatCauseName(v.selected_root_cause);
    $("verdictEnum").textContent = v.selected_root_cause || "insufficient_evidence";
    $("verdictLatency").textContent = v.processing_time_ms ? `${Math.round(v.processing_time_ms)} ms` : "";

    const scorePct = Math.max(0, Math.min(100, Math.round((v.overall_support_score || 0) * 100)));
    $("supportScoreValue").textContent = `${scorePct}%`;
    $("supportMeterFill").style.width = `${scorePct}%`;
    $("verdictExplanation").textContent = v.explanation || v.incident_summary || "";

    const chipsBox = $("directEvidenceChips");
    chipsBox.innerHTML = "";
    const directIds = v.direct_evidence_ids || [];
    const citedIds = v.supporting_evidence_ids || [];
    const mergedIds = Array.from(new Set([...directIds, ...citedIds]));
    if (!mergedIds.length) {
      const none = document.createElement("span");
      none.className = "history-empty";
      none.textContent = "None cited";
      chipsBox.appendChild(none);
    } else {
      mergedIds.forEach((eid) => {
        const chip = document.createElement("button");
        chip.type = "button";
        const isDirect = directIds.includes(eid);
        chip.className = isDirect ? "ev-chip" : "ev-chip ev-chip-cited";
        chip.textContent = isDirect ? `${eid} · Direct` : `${eid} · Cited`;
        chip.addEventListener("click", () => scrollToEvidenceRow(eid));
        chipsBox.appendChild(chip);
      });
    }

    const rawHyp = v.llm_raw_hypothesis;
    const blockedBox = $("blockedHypothesisBox");
    if (rawHyp && rawHyp.overridden_by_verifier) {
      blockedBox.classList.remove("hidden");
      const rawCited = (rawHyp.supporting_evidence_ids || []).join(", ") || "none";
      $("blockedHypothesisText").textContent =
        `Model hypothesized '${rawHyp.selected_root_cause}' citing [${rawCited}], ` +
        `which System D rejected because deterministic verification found no direct mechanism proof.`;
    } else {
      blockedBox.classList.add("hidden");
    }

    const flagsBox = $("verifierFlagsList");
    flagsBox.innerHTML = "";
    const flags = v.verifier_flags || [];
    const contras = v.detected_contradictions || [];
    if (!flags.length && !contras.length) {
      const okPill = document.createElement("span");
      okPill.className = "flag-pill flag-ok";
      okPill.textContent = "All causal claims grounded in direct evidence";
      flagsBox.appendChild(okPill);
    } else {
      flags.forEach((f) => {
        const p = document.createElement("span");
        p.className = "flag-pill flag-warn";
        p.textContent = f;
        flagsBox.appendChild(p);
      });
      if (contras.length) {
        const cp = document.createElement("span");
        cp.className = "flag-pill flag-warn";
        cp.textContent = `contradictions: ${contras.join(", ")}`;
        flagsBox.appendChild(cp);
      }
    }

    const notesList = $("verificationNotesList");
    notesList.innerHTML = "";
    const allNotes = Array.from(new Set([...(v.abstention_reasons || []), ...(v.verification_notes || [])]));
    allNotes.forEach((note) => {
      const li = document.createElement("li");
      li.textContent = note;
      notesList.appendChild(li);
    });

    const stepsList = $("nextStepsList");
    stepsList.innerHTML = "";
    const steps = v.recommended_next_steps || [];
    steps.forEach((step) => {
      const li = document.createElement("li");
      li.textContent = step;
      stepsList.appendChild(li);
    });

    const stats = payload.ingestion_stats || {};
    $("compressionPill").textContent =
      `${stats.raw_lines ?? 0} raw lines -> ${stats.retained_events ?? (payload.events || []).length} retained events` +
      ` · ${stats.dropped_info_repeats ?? 0} INFO repeats collapsed (${stats.unique_templates ?? 0} templates)`;

    renderTimelineRows();
    setRightState("result");
    refreshDashboardData();
  }

  function buildMarkdownReport(payload) {
    const v = payload.verdict || {};
    const stats = payload.ingestion_stats || {};
    const statusLabel = v.abstained ? "SAFELY ABSTAINED — INSUFFICIENT EVIDENCE" : "GROUNDED DIAGNOSIS";
    const direct = (v.direct_evidence_ids || []).join(", ") || "None";
    const flags = (v.verifier_flags || []).join(", ") || "None";
    const steps = (v.recommended_next_steps || []).map((s, idx) => `${idx + 1}. ${s}`).join("\n");
    return [
      `# CAUSORA Investigation Report — ${v.incident_id || payload.incident_id}`,
      "",
      `- **Status:** ${statusLabel} (\`${v.decision_status}\`)`,
      `- **Selected Root Cause:** ${formatCauseName(v.selected_root_cause)} (\`${v.selected_root_cause}\`)`,
      `- **Support Score:** ${((v.overall_support_score || 0) * 100).toFixed(1)}% (Gate: 55.0%)`,
      `- **Pipeline / Model:** \`${v.system_config}\` (${v.model_name || "deterministic-rules"})`,
      `- **Direct Evidence IDs:** ${direct}`,
      `- **Verifier Flags:** ${flags}`,
      `- **Ingestion Compression:** ${stats.raw_lines ?? 0} lines -> ${stats.retained_events ?? 0} retained (${stats.dropped_info_repeats ?? 0} INFO repeats collapsed)`,
      "",
      "## Explanation",
      v.explanation || "",
      "",
      "## Recommended Safe Next Steps",
      steps || "- No automated steps generated.",
    ].join("\n");
  }

  // --------------------------------------------------------------------------
  // Execution Runners (Paste, Upload, Live Connectors)
  // --------------------------------------------------------------------------
  async function executeLiveJson(requestBody) {
    state.lastRunnerFn = () => executeLiveJson(requestBody);
    startLoadingProgress();
    try {
      const resp = await fetch("/api/live/investigate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody),
      });
      const data = await resp.json();
      if (!resp.ok) {
        const parsed = parseErrorDetail(data, resp.status);
        const isOllamaDown = resp.status === 503 && parsed.title.includes("LLMUnavailable");
        showErrorState(parsed.title, parsed.message, isOllamaDown);
        return;
      }
      renderPayload(data);
    } catch (err) {
      showErrorState("Network Error", String(err));
    }
  }

  async function executeLiveUpload() {
    if (!state.selectedFile) return;
    if (state.selectedFile.size > 5 * 1024 * 1024) {
      showErrorState("File Too Large (413)", "Selected file exceeds the 5 MB ingestion limit.");
      return;
    }
    const form = new FormData();
    form.append("file", state.selectedFile);
    form.append("log_format", $("uploadFormatSelect").value);
    form.append("max_events", $("uploadMaxEvents").value || "60");
    form.append("pipeline", state.pipeline);
    form.append("model", $("modelSelect").value);
    form.append("source_label", state.selectedFile.name);

    state.lastRunnerFn = executeLiveUpload;
    startLoadingProgress();
    try {
      const resp = await fetch("/api/live/investigate", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) {
        const parsed = parseErrorDetail(data, resp.status);
        const isOllamaDown = resp.status === 503 && parsed.title.includes("LLMUnavailable");
        showErrorState(parsed.title, parsed.message, isOllamaDown);
        return;
      }
      renderPayload(data);
    } catch (err) {
      showErrorState("Upload Failed", String(err));
    }
  }

  async function runPastedLogs() {
    const text = $("logTextarea").value;
    if (!text.trim()) {
      showErrorState("Empty Input", "Paste log lines above or click one of the Instant Example chips.");
      return;
    }
    const maxEv = Math.max(1, Math.min(80, Number($("maxEventsInput").value) || 60));
    await executeLiveJson({
      log_text: text,
      source_label: $("sourceLabelInput").value.trim() || null,
      log_format: $("logFormatSelect").value,
      max_events: maxEv,
      pipeline: state.pipeline,
      model: $("modelSelect").value,
    });
  }

  async function runExample(exampleKey) {
    const ex = EXAMPLES[exampleKey];
    if (!ex) return;
    setActiveView("investigate");
    const pasteTab = document.querySelector('.tab-btn[data-tab="paste"]');
    if (pasteTab) pasteTab.click();
    $("logTextarea").value = ex.text;
    $("sourceLabelInput").value = ex.sourceLabel;
    $("logFormatSelect").value = ex.format;
    updateLineCounter();
    await runPastedLogs();
  }

  async function runConnectorPipeline(ingestPromiseFn, runTitle) {
    state.lastRunnerFn = () => runConnectorPipeline(ingestPromiseFn, runTitle);
    startLoadingProgress();
    try {
      const ingestData = await ingestPromiseFn();
      const incId = ingestData?.incident?.incident_id;
      if (!incId) {
        showErrorState("Connector Error", "Ingestion did not return an incident_id.");
        return;
      }
      const invResp = await fetch("/investigate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          incident_id: incId,
          system_config: state.pipeline,
          model_name: $("modelSelect").value,
          top_k: 5,
        }),
      });
      const invData = await invResp.json();
      if (!invResp.ok) {
        const parsed = parseErrorDetail(invData, invResp.status);
        const isOllamaDown = invResp.status === 503 && parsed.title.includes("LLMUnavailable");
        showErrorState(parsed.title, parsed.message, isOllamaDown);
        return;
      }
      await loadPersistedRun(invData.run_id);
    } catch (err) {
      showErrorState(runTitle, String(err));
    }
  }

  // --------------------------------------------------------------------------
  // Event Wiring
  // --------------------------------------------------------------------------
  function wireEvents() {
    if ($("themeToggle")) $("themeToggle").addEventListener("click", toggleTheme);

    // Sidebar navigation & mobile drawer
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.dataset.view) setActiveView(btn.dataset.view);
      });
    });

    if ($("mobileMenuBtn")) {
      $("mobileMenuBtn").addEventListener("click", (e) => {
        e.stopPropagation();
        $("appSidebar").classList.toggle("open");
      });
    }
    document.addEventListener("click", (e) => {
      const sidebar = $("appSidebar");
      if (sidebar && sidebar.classList.contains("open") && !sidebar.contains(e.target)) {
        sidebar.classList.remove("open");
      }
    });

    // Overview & Pipeline CTAs
    if ($("heroNewInvestigateBtn")) {
      $("heroNewInvestigateBtn").addEventListener("click", () => {
        setActiveView("investigate");
        if ($("logTextarea")) $("logTextarea").focus();
      });
    }
    if ($("heroQuickDemoBtn")) {
      $("heroQuickDemoBtn").addEventListener("click", () => runExample("hadoop"));
    }
    if ($("overviewViewAllRunsBtn")) {
      $("overviewViewAllRunsBtn").addEventListener("click", () => setActiveView("history"));
    }
    if ($("pipelineGoLiveBtn")) {
      $("pipelineGoLiveBtn").addEventListener("click", () => setActiveView("investigate"));
    }
    if ($("historyViewRefreshBtn")) {
      $("historyViewRefreshBtn").addEventListener("click", refreshDashboardData);
    }

    // Global Search input
    if ($("globalSearchInput")) {
      $("globalSearchInput").addEventListener("input", (e) => {
        state.globalQuery = e.target.value || "";
        if (state.activeView === "investigate" && state.currentPayload) {
          state.timelineSearch = state.globalQuery;
          if ($("timelineSearchInput")) $("timelineSearchInput").value = state.globalQuery;
          renderTimelineRows();
        }
        renderSidebarHistory();
        renderOverview();
        renderRunsHistoryTable();
      });
    }

    // Pipeline toggle
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setPipeline(btn.dataset.pipeline));
    });

    // Input source tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-content").forEach((c) => {
          c.classList.toggle("active", c.id === `tab-${state.activeTab}`);
        });
      });
    });

    // Example chips
    document.querySelectorAll(".chip-btn").forEach((chip) => {
      chip.addEventListener("click", () => runExample(chip.dataset.example));
    });

    // Textarea & Run button
    $("logTextarea").addEventListener("input", updateLineCounter);
    $("logTextarea").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        runPastedLogs();
      }
    });
    $("clearInputBtn").addEventListener("click", () => {
      $("logTextarea").value = "";
      $("sourceLabelInput").value = "";
      updateLineCounter();
    });
    $("runInvestigationBtn").addEventListener("click", runPastedLogs);

    // Drag & drop upload
    const dropZone = $("dropZone");
    const fileInput = $("fileInput");
    const setSelectedFile = (file) => {
      state.selectedFile = file;
      if (file) {
        $("selectedFileName").textContent = file.name;
        $("selectedFileSize").textContent = `${(file.size / 1024).toFixed(1)} KB`;
        $("selectedFileCard").classList.remove("hidden");
        $("runUploadBtn").disabled = false;
      } else {
        $("selectedFileCard").classList.add("hidden");
        $("runUploadBtn").disabled = true;
      }
    };
    $("browseFileBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) setSelectedFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files?.length) setSelectedFile(fileInput.files[0]);
    });
    $("removeFileBtn").addEventListener("click", () => {
      fileInput.value = "";
      setSelectedFile(null);
    });
    $("runUploadBtn").addEventListener("click", executeLiveUpload);

    // GitHub Actions connector
    $("fetchGhRunsBtn").addEventListener("click", async () => {
      const owner = $("ghOwnerInput").value.trim();
      const repo = $("ghRepoInput").value.trim();
      const msgBox = $("ghStatusMsg");
      if (!owner || !repo) {
        msgBox.textContent = "Enter both GitHub owner and repository name.";
        msgBox.className = "connector-msg error";
        msgBox.classList.remove("hidden");
        return;
      }
      msgBox.textContent = "Fetching failed workflow runs...";
      msgBox.className = "connector-msg";
      msgBox.classList.remove("hidden");
      try {
        const resp = await fetch(`/connectors/github/runs?owner=${encodeURIComponent(owner)}&repo=${encodeURIComponent(repo)}&status=failure&limit=10`);
        const data = await resp.json();
        if (!resp.ok) {
          const parsed = parseErrorDetail(data, resp.status);
          msgBox.textContent = `${parsed.title}: ${parsed.message}`;
          msgBox.className = "connector-msg error";
          return;
        }
        const runs = data.runs || [];
        if (!runs.length) {
          msgBox.textContent = `No recent failed runs found for ${owner}/${repo}.`;
          $("ghRunsRow").classList.add("hidden");
          return;
        }
        const sel = $("ghRunSelect");
        sel.innerHTML = "";
        runs.forEach((r) => {
          const opt = document.createElement("option");
          opt.value = String(r.run_id);
          opt.textContent = `#${r.run_number || r.run_id} — ${r.name} (${r.head_branch || "branch"})`;
          sel.appendChild(opt);
        });
        $("ghRunsRow").classList.remove("hidden");
        msgBox.textContent = `Loaded ${runs.length} failed workflow run(s).`;
      } catch (err) {
        msgBox.textContent = `Network error: ${err}`;
        msgBox.className = "connector-msg error";
      }
    });

    $("ingestGhRunBtn").addEventListener("click", () => {
      const owner = $("ghOwnerInput").value.trim();
      const repo = $("ghRepoInput").value.trim();
      const runId = Number($("ghRunSelect").value);
      runConnectorPipeline(async () => {
        const resp = await fetch("/connectors/github/ingest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ owner, repo, run_id: runId, max_events: 60 }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          const p = parseErrorDetail(data, resp.status);
          throw new Error(`${p.title}: ${p.message}`);
        }
        return data;
      }, "GitHub Connector Failed");
    });

    // Docker connector
    $("refreshDockerBtn").addEventListener("click", async () => {
      const msgBox = $("dockerStatusMsg");
      msgBox.textContent = "Inspecting local Docker Engine...";
      msgBox.className = "connector-msg";
      msgBox.classList.remove("hidden");
      try {
        const resp = await fetch("/connectors/docker/containers?all_containers=true");
        const data = await resp.json();
        if (!resp.ok) {
          const p = parseErrorDetail(data, resp.status);
          msgBox.textContent = `${p.title}: ${p.message}`;
          msgBox.className = "connector-msg error";
          $("dockerRow").classList.add("hidden");
          return;
        }
        const containers = data.containers || [];
        if (!containers.length) {
          msgBox.textContent = "Docker Engine reachable, no containers found.";
          $("dockerRow").classList.add("hidden");
          return;
        }
        const sel = $("dockerContainerSelect");
        sel.innerHTML = "";
        containers.forEach((c) => {
          const opt = document.createElement("option");
          opt.value = c.container_id;
          const oomTag = c.oom_killed ? " [OOMKilled]" : "";
          opt.textContent = `${c.name} (${c.status}, exit=${c.exit_code}${oomTag})`;
          sel.appendChild(opt);
        });
        $("dockerRow").classList.remove("hidden");
        msgBox.textContent = `Found ${containers.length} local container(s).`;
      } catch (err) {
        msgBox.textContent = `Docker request error: ${err}`;
        msgBox.className = "connector-msg error";
      }
    });

    $("ingestDockerBtn").addEventListener("click", () => {
      const containerId = $("dockerContainerSelect").value;
      runConnectorPipeline(async () => {
        const resp = await fetch("/connectors/docker/ingest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ container_id: containerId, max_events: 60 }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          const p = parseErrorDetail(data, resp.status);
          throw new Error(`${p.title}: ${p.message}`);
        }
        return data;
      }, "Docker Connector Failed");
    });

    // Sidebar history actions
    $("refreshHistoryBtn").addEventListener("click", refreshDashboardData);
    $("toggleHistoryBtn").addEventListener("click", () => {
      const list = $("historyList");
      const isHidden = list.classList.toggle("hidden");
      $("toggleHistoryBtn").textContent = isHidden ? "Expand" : "Collapse";
      $("toggleHistoryBtn").setAttribute("aria-expanded", String(!isHidden));
    });

    // Error recovery buttons
    $("retryBtn").addEventListener("click", () => {
      if (state.lastRunnerFn) state.lastRunnerFn();
    });
    $("switchOfflineBtn").addEventListener("click", () => {
      setPipeline("baseline_a_rule_based");
      if (state.activeTab === "paste") {
        runPastedLogs();
      } else if (state.activeTab === "upload") {
        executeLiveUpload();
      } else if (state.lastRunnerFn) {
        state.lastRunnerFn();
      }
    });

    // Copy Markdown & Download JSON
    $("copyMarkdownBtn").addEventListener("click", async () => {
      if (!state.currentPayload) return;
      const md = buildMarkdownReport(state.currentPayload);
      try {
        await navigator.clipboard.writeText(md);
        showToast("Copied Markdown report to clipboard");
      } catch (_err) {
        showToast("Clipboard unavailable in this browser context");
      }
    });

    $("downloadJsonBtn").addEventListener("click", () => {
      if (!state.currentPayload) return;
      const runId = state.currentPayload.verdict?.run_id || "causora_report";
      const blob = new Blob([JSON.stringify(state.currentPayload, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${runId}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast(`Downloaded ${runId}.json`);
    });

    // Timeline filter & search
    document.querySelectorAll(".filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.timelineFilter = pill.dataset.filter;
        document.querySelectorAll(".filter-pill").forEach((p) => p.classList.toggle("active", p === pill));
        renderTimelineRows();
      });
    });
    $("timelineSearchInput").addEventListener("input", (e) => {
      state.timelineSearch = e.target.value || "";
      renderTimelineRows();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    wireEvents();
    updateLineCounter();
    refreshSystemStatus();
    refreshDashboardData();
  });
})();
