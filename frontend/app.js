const state = {
  area: "",
  summary: null,
  analytics: null,
  rankingMode: "top_paying",
  rawPage: 1,
  rawPageSize: 25,
  rawRows: [],
  chatHistory: [],
  isStreaming: false,
};

const fmtCurrency = (v) =>
  v === null || v === undefined ? "N/A" : "$" + Math.round(v).toLocaleString("en-US");
const fmtInt = (v) =>
  v === null || v === undefined ? "N/A" : Math.round(v).toLocaleString("en-US");
const fmtNum = (v, d = 2) =>
  v === null || v === undefined ? "N/A" : Number(v).toFixed(d);

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderInlineMarkdown(text) {
  let html = escapeHtml(text);
  const codeSpans = [];
  html = html.replace(/`([^`\n]+)`/g, (_match, code) => {
    const index = codeSpans.push(`<code>${code}</code>`) - 1;
    return `@@CODE${index}@@`;
  });
  html = html.replace(
    /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );
  html = html.replace(/\*\*(.+?)\*\*|__(.+?)__/g, (_match, a, b) => `<strong>${a || b}</strong>`);
  html = html.replace(/~~(.+?)~~/g, "<del>$1</del>");
  html = html.replace(/(^|[^\w])\*([^*\n]+)\*(?=$|[^\w])/g, "$1<em>$2</em>");
  html = html.replace(/(^|[^\w])_([^_\n]+)_(?=$|[^\w])/g, "$1<em>$2</em>");
  return html.replace(/@@CODE(\d+)@@/g, (_match, index) => codeSpans[Number(index)]);
}

function splitMarkdownTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function isMarkdownBlockStart(lines, index) {
  const line = lines[index];
  return (
    /^\s*```/.test(line) ||
    /^\s{0,3}#{1,6}\s+/.test(line) ||
    /^\s{0,3}(?:[-*_]\s*){3,}$/.test(line) ||
    /^\s*>\s?/.test(line) ||
    /^\s*(?:[-*+]\s+|\d+[.)]\s+)/.test(line) ||
    (line.includes("|") && index + 1 < lines.length &&
      splitMarkdownTableRow(lines[index + 1]).every((cell) => /^:?-{3,}:?$/.test(cell)))
  );
}

function renderMarkdown(text) {
  const lines = String(text).replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    if (/^\s*```/.test(line)) {
      const codeLines = [];
      index += 1;
      while (index < lines.length && !/^\s*```/.test(lines[index])) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      out.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
      continue;
    }

    const heading = line.match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
    if (heading) {
      const level = heading[1].length;
      out.push(`<h${level}>${renderInlineMarkdown(heading[2])}</h${level}>`);
      index += 1;
      continue;
    }

    if (/^\s{0,3}(?:[-*_]\s*){3,}$/.test(line)) {
      out.push("<hr>");
      index += 1;
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const quoteLines = [];
      while (index < lines.length && /^\s*>\s?/.test(lines[index])) {
        quoteLines.push(lines[index].replace(/^\s*>\s?/, ""));
        index += 1;
      }
      out.push(`<blockquote>${renderMarkdown(quoteLines.join("\n"))}</blockquote>`);
      continue;
    }

    if (
      line.includes("|") &&
      index + 1 < lines.length &&
      splitMarkdownTableRow(lines[index + 1]).every((cell) => /^:?-{3,}:?$/.test(cell))
    ) {
      const headers = splitMarkdownTableRow(line);
      index += 2;
      const rows = [];
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        rows.push(splitMarkdownTableRow(lines[index]));
        index += 1;
      }
      const headerHtml = headers.map((cell) => `<th>${renderInlineMarkdown(cell)}</th>`).join("");
      const rowHtml = rows
        .map((row) =>
          `<tr>${headers
            .map((_, cellIndex) => `<td>${renderInlineMarkdown(row[cellIndex] || "")}</td>`)
            .join("")}</tr>`
        )
        .join("");
      out.push(
        `<div class="markdown-table-wrap"><table><thead><tr>${headerHtml}</tr></thead><tbody>${rowHtml}</tbody></table></div>`
      );
      continue;
    }

    const listMatch = line.match(/^\s*(?:([-*+])|(\d+)[.)])\s+(.*)$/);
    if (listMatch) {
      const tag = listMatch[2] ? "ol" : "ul";
      const items = [];
      while (index < lines.length) {
        const item = lines[index].match(/^\s*(?:([-*+])|(\d+)[.)])\s+(.*)$/);
        if (!item || (item[2] ? "ol" : "ul") !== tag) break;
        items.push(`<li>${renderInlineMarkdown(item[3])}</li>`);
        index += 1;
      }
      out.push(`<${tag}>${items.join("")}</${tag}>`);
      continue;
    }

    const paragraphLines = [];
    while (index < lines.length && lines[index].trim() && !isMarkdownBlockStart(lines, index)) {
      paragraphLines.push(lines[index].trim());
      index += 1;
    }
    if (!paragraphLines.length) {
      paragraphLines.push(line.trim());
      index += 1;
    }
    out.push(`<p>${renderInlineMarkdown(paragraphLines.join(" "))}</p>`);
  }

  return out.join("") || "<p></p>";
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.message || `HTTP ${res.status}`);
  return data;
}

async function loadHealth() {
  const health = await fetchJson("/api/health");
  const blsPill = document.getElementById("pill-bls");
  const uiucPill = document.getElementById("pill-uiuc");
  const keyPill = document.getElementById("pill-key");

  if (health.bls.loaded) {
    blsPill.textContent = `${health.bls.primary_area}: ${health.bls.years.join(", ")}`;
    blsPill.className = "pill pill-ok";
  } else {
    blsPill.textContent = "Illinois data unavailable";
    blsPill.className = "pill pill-err";
  }

  if (health.uiuc.loaded) {
    uiucPill.textContent = "UIUC outcomes: Available";
    uiucPill.className = "pill pill-ok";
  } else {
    uiucPill.textContent = "UIUC outcomes: Unavailable";
    uiucPill.className = "pill pill-warn";
  }

  if (health.api_key_configured) {
    keyPill.textContent = "Assistant: Ready";
    keyPill.className = "pill pill-ok";
  } else {
    keyPill.textContent = "Assistant: Unavailable";
    keyPill.className = "pill pill-err";
  }

  if (!state.area) {
    state.area = health.bls.primary_area;
  }
  return health;
}

async function loadSummaryAndOverview() {
  const q = state.area ? `?area=${encodeURIComponent(state.area)}` : "";
  const data = await fetchJson(`/api/bls/summary${q}`);
  state.summary = data;
  if (!data.loaded) return;

  // Populate area dropdown once
  const areaSelect = document.getElementById("area-select");
  if (areaSelect.options.length !== data.available_areas.length) {
    areaSelect.innerHTML = data.available_areas
      .map((a) => `<option value="${escapeHtml(a)}">${escapeHtml(a)}</option>`)
      .join("");
  }
  areaSelect.value = data.area;

  // Populate major group dropdown on Raw Explorer
  const majorSelect = document.getElementById("raw-major");
  majorSelect.innerHTML =
    `<option value="all">All major groups</option>` +
    data.major_groups
      .map((m) => `<option value="${escapeHtml(m.occ_code)}">${escapeHtml(m.occ_code)} ${escapeHtml(m.occ_title)}</option>`)
      .join("");

  document.getElementById("kpi-emp").textContent = fmtInt(data.kpis.total_employment);
  document.getElementById("kpi-area-label").textContent = `${data.area} (${data.year})`;
  document.getElementById("kpi-median").textContent = fmtCurrency(data.kpis.overall_median_wage);
  document.getElementById("kpi-occ-count").textContent = fmtInt(data.kpis.detailed_occupation_count);
  document.getElementById("kpi-jobs1000").textContent = fmtNum(data.kpis.jobs_1000_sum, 1);

  renderMajorGroupsChart(data);
  renderRankingsChart();
  renderLQChart(data);
}

function renderMajorGroupsChart(data) {
  const items = [...data.major_groups].filter((m) => m.a_median !== null).reverse();
  Plotly.newPlot(
    "chart-major-groups",
    [
      {
        type: "bar",
        orientation: "h",
        y: items.map((m) => m.occ_title),
        x: items.map((m) => m.a_median),
        marker: { color: "#13294b" },
        customdata: items.map((m) => [fmtInt(m.tot_emp), fmtNum(m.loc_quotient, 2)]),
        hovertemplate:
          "<b>%{y}</b><br>Median Wage: $%{x:,.0f}<br>Employment: %{customdata[0]}<br>LQ: %{customdata[1]}<extra></extra>",
      },
    ],
    {
      margin: { l: 260, r: 24, t: 10, b: 42 },
      xaxis: { title: "Median Annual Wage ($)", tickprefix: "$" },
      yaxis: { automargin: true },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
    },
    { responsive: true }
  );
}

function renderRankingsChart() {
  const data = state.summary;
  if (!data || !data.loaded) return;
  const rows = [...(state.rankingMode === "top_paying" ? data.top_paying : data.top_employed)].reverse();

  const traces = [
    {
      type: "bar",
      orientation: "h",
      name: data.area,
      y: rows.map((r) => r.occ_title),
      x: rows.map((r) => (state.rankingMode === "top_paying" ? r.a_median : r.tot_emp)),
      marker: { color: "#e84a27" },
    },
  ];
  if (state.rankingMode === "top_paying") {
    traces.push({
      type: "bar",
      orientation: "h",
      name: "US State Median",
      y: rows.map((r) => r.occ_title),
      x: rows.map((r) => r.us_a_median),
      marker: { color: "#9db2ce" },
    });
  }

  Plotly.newPlot(
    "chart-rankings",
    traces,
    {
      barmode: "group",
      margin: { l: 220, r: 20, t: 16, b: 42 },
      xaxis: {
        title: state.rankingMode === "top_paying" ? "Median Annual Wage ($)" : "Total Employment",
        tickprefix: state.rankingMode === "top_paying" ? "$" : "",
      },
      legend: { orientation: "h", y: 1.1 },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
    },
    { responsive: true }
  );
}

function renderLQChart(data) {
  const rows = [...data.high_concentration].reverse();
  Plotly.newPlot(
    "chart-lq",
    [
      {
        type: "bar",
        orientation: "h",
        y: rows.map((r) => r.occ_title),
        x: rows.map((r) => r.loc_quotient),
        marker: { color: "#1e6f50" },
        customdata: rows.map((r) => [fmtCurrency(r.a_median), fmtInt(r.tot_emp)]),
        hovertemplate:
          "<b>%{y}</b><br>Location Quotient: %{x:.2f}<br>Median Wage: %{customdata[0]}<br>Emp: %{customdata[1]}<extra></extra>",
      },
    ],
    {
      margin: { l: 220, r: 20, t: 16, b: 42 },
      xaxis: { title: "Location Quotient (1.0 = US average)" },
      shapes: [
        { type: "line", x0: 1, x1: 1, y0: -0.5, y1: rows.length - 0.5, line: { color: "#666", dash: "dash" } },
      ],
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
    },
    { responsive: true }
  );
}

async function loadMilestone2Analytics() {
  const binSize = document.getElementById("bin-size-slider").value;
  document.getElementById("bin-size-label").textContent = `$${Math.round(binSize / 1000)}k`;
  const q = `?area=${encodeURIComponent(state.area || "")}&bin_size=${binSize}`;
  const data = await fetchJson(`/api/bls/analytics${q}`);
  state.analytics = data;
  if (!data.loaded) return;

  const metricsEl = document.getElementById("model-metrics");
  const modelNames = {
    linear: "Linear Fit MAE",
    exponential: "Exponential Fit MAE",
    polynomial_deg3: "Poly (Deg 3) MAE",
    xgboost: "XGBoost Fit MAE",
  };
  metricsEl.innerHTML = Object.entries(modelNames)
    .map(
      ([k, label]) =>
        `<div class="metric-chip"><span>${label}</span><strong>${data.models[k].mae.toFixed(3)} jobs/1k</strong></div>`
    )
    .join("");

  renderMilestone2Scatter();
  renderMilestone2Binned(data.binned_distribution);
}

function renderMilestone2Scatter() {
  const data = state.analytics;
  if (!data || !data.loaded) return;
  const checked = new Set(
    Array.from(document.querySelectorAll(".model-chk:checked")).map((el) => el.value)
  );
  const traces = [
    {
      type: "scatter",
      mode: "markers",
      name: "Actual Occupations",
      x: data.scatter.a_median,
      y: data.scatter.jobs_1000,
      text: data.scatter.occ_title,
      marker: { size: 6, opacity: 0.55, color: "#4d6b94" },
      hovertemplate: "<b>%{text}</b><br>Median: $%{x:,.0f}<br>Jobs/1k: %{y:.2f}<extra></extra>",
    },
  ];
  const palette = {
    linear: { name: "Linear", color: "#d92d20" },
    exponential: { name: "Exponential", color: "#f79009" },
    polynomial_deg3: { name: "Polynomial (Deg 3)", color: "#7a5af8" },
    xgboost: { name: "XGBoost", color: "#12b76a" },
  };
  for (const [key, style] of Object.entries(palette)) {
    if (checked.has(key)) {
      traces.push({
        type: "scatter",
        mode: "lines",
        name: style.name,
        x: data.scatter.a_median,
        y: data.models[key].predictions,
        line: { color: style.color, width: 2.5 },
      });
    }
  }
  Plotly.newPlot(
    "chart-m2-scatter",
    traces,
    {
      margin: { l: 55, r: 20, t: 16, b: 48 },
      xaxis: { title: "Median Annual Salary ($)", tickprefix: "$" },
      yaxis: { title: "Jobs per 1,000 Employment" },
      legend: { orientation: "h", y: 1.08 },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
    },
    { responsive: true }
  );
}

function renderMilestone2Binned(binned) {
  Plotly.newPlot(
    "chart-m2-binned",
    [
      {
        type: "bar",
        x: binned.wage_bin_label,
        y: binned.total_jobs_1000,
        marker: { color: "#13294b" },
        customdata: binned.occupation_count,
        hovertemplate:
          "<b>%{x}</b><br>Total Jobs/1k: %{y:.2f}<br>Occupations in bracket: %{customdata}<extra></extra>",
      },
    ],
    {
      margin: { l: 55, r: 20, t: 16, b: 70 },
      xaxis: { title: "Median Salary Bracket", tickangle: -30 },
      yaxis: { title: "Total Jobs per 1,000" },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
    },
    { responsive: true }
  );
}

async function loadUIUCData() {
  const search = document.getElementById("uiuc-search").value.trim();
  const [uiuc, processed] = await Promise.all([
    fetchJson(`/api/uiuc/data${search ? `?search=${encodeURIComponent(search)}` : ""}`),
    fetchJson("/api/uiuc/processed"),
  ]);

  const uiucBox = document.getElementById("uiuc-content");
  if (!uiuc.loaded) {
    uiucBox.innerHTML = `
      <div class="empty-state-box">
        <h3>UIUC outcomes are currently unavailable</h3>
        <p>Illinois occupation data and career insights remain available while report data is unavailable.</p>
      </div>`;
  } else {
    const parts = [];
    for (const tbl of uiuc.tables) {
      const headers = tbl.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
      const body = tbl.rows
        .slice(0, 50)
        .map(
          (r) =>
            `<tr>${tbl.columns
              .map((c) => `<td>${escapeHtml(r[c] ?? "")}</td>`)
              .join("")}</tr>`
        )
        .join("");
      parts.push(
        `<h4>${escapeHtml(tbl.file)} (${escapeHtml(tbl.sheet)}) &mdash; ${tbl.total_rows} rows</h4>
         <div class="table-wrap"><table class="data-table"><thead><tr>${headers}</tr></thead><tbody>${body}</tbody></table></div>`
      );
    }
    for (const ch of uiuc.pdf_chunks) {
      parts.push(
        `<div class="uiuc-excerpt-card"><strong>${escapeHtml(ch.file)} (Page ${ch.page})</strong><p>${escapeHtml(ch.text.slice(0, 600))}...</p></div>`
      );
    }
    uiucBox.innerHTML = parts.join("") || "<p>No matching UIUC rows found.</p>";
  }

  renderProcessedUIUCGraphs(processed);
}

function renderProcessedUIUCGraphs(processed) {
  if (!processed.loaded) return;

  const plotlyLayout = {
    margin: { l: 150, r: 20, t: 20, b: 70 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
  };

  const market = processed.market_similarity || [];
  if (market.length) {
    const rowLabels = market.map((row) => row["Unnamed: 0"]);
    const columns = ["Illinois", "U.S. median", "UIUC estimate"].filter((name) => name in market[0]);
    Plotly.react(
      "chart-uiuc-market-similarity",
      [{ z: market.map((row) => columns.map((col) => Number(row[col] ?? 0))), x: columns, y: rowLabels, type: "heatmap", colorscale: "Blues", zmin: 0, zmax: 1, texttemplate: "%{z:.3f}", text: market.map((row) => columns.map((col) => Number(row[col] ?? 0))), hovertemplate: "%{y} vs %{x}: %{z:.3f}<extra></extra>" }],
      { ...plotlyLayout, xaxis: { side: "bottom" }, yaxis: { autorange: "reversed" } },
      { responsive: true }
    );
  }

  const majorSimilarity = processed.major_role_similarity || [];
  if (majorSimilarity.length) {
    const rowLabels = majorSimilarity.map((row) => row["Unnamed: 0"]);
    const columns = ["Illinois", "U.S. median", "UIUC major estimate"].filter((name) => name in majorSimilarity[0]);
    const values = majorSimilarity.map((row) => columns.map((col) => Number(row[col] ?? 0)));
    Plotly.react(
      "chart-uiuc-major-similarity",
      [{
        z: values,
        x: columns,
        y: rowLabels,
        type: "heatmap",
        colorscale: "Oranges",
        zmin: 0,
        zmax: 1,
        texttemplate: "%{z:.3f}",
        text: values,
        hovertemplate: "%{y} vs %{x}: %{z:.3f}<extra></extra>",
      }],
      { ...plotlyLayout, yaxis: { autorange: "reversed" } },
      { responsive: true }
    );
  }

  const majorRoles = processed.major_role_shares || [];
  if (majorRoles.length) {
    const labels = majorRoles.map((row) => row["SOC major role"]);
    Plotly.react(
      "chart-uiuc-role-shares",
      [
        { name: "Illinois", x: labels, y: majorRoles.map((row) => Number(row["Illinois"] ?? 0)), type: "bar" },
        { name: "U.S. median", x: labels, y: majorRoles.map((row) => Number(row["U.S. median"] ?? 0)), type: "bar" },
        { name: "UIUC estimate", x: labels, y: majorRoles.map((row) => Number(row["UIUC estimate"] ?? 0)), type: "bar" },
      ],
      {
        ...plotlyLayout,
        height: 500,
        barmode: "group",
        margin: { l: 55, r: 15, t: 20, b: 220 },
        xaxis: { tickangle: -45, tickfont: { size: 9 }, automargin: true },
        yaxis: { tickformat: ".1%" },
      },
      { responsive: true }
    );
  }

  const detailedMajorRoles = processed.detailed_major_role_shares || [];
  if (detailedMajorRoles.length) {
    Plotly.react(
      "chart-uiuc-major-role-shares",
      [{
        type: "bar",
        orientation: "h",
        y: detailedMajorRoles.map((row) => row["Detailed occupation"]).reverse(),
        x: detailedMajorRoles.map((row) => Number(row["UIUC major estimate"] ?? 0)).reverse(),
        marker: { color: "#b65f22" },
        hovertemplate: "%{y}: %{x:.3%}<extra></extra>",
      }],
      { ...plotlyLayout, margin: { l: 210, r: 20, t: 20, b: 55 }, xaxis: { tickformat: ".1%" } },
      { responsive: true }
    );
  }

}

async function loadRawTable() {
  const search = document.getElementById("raw-search").value.trim();
  const oGroup = document.getElementById("raw-ogroup").value;
  const majorCode = document.getElementById("raw-major").value;
  const [sortBy, sortDir] = document.getElementById("raw-sort").value.split(":");

  const params = new URLSearchParams({
    area: state.area || "",
    o_group: oGroup,
    major_code: majorCode,
    sort_by: sortBy,
    sort_dir: sortDir,
    page: String(state.rawPage),
    page_size: String(state.rawPageSize),
  });
  if (search) params.set("search", search);

  const data = await fetchJson(`/api/bls/data?${params.toString()}`);
  state.rawRows = data.rows || [];
  const tbody = document.getElementById("raw-tbody");
  tbody.innerHTML = state.rawRows
    .map(
      (r) => `
      <tr>
        <td><code>${escapeHtml(r.OCC_CODE)}</code></td>
        <td>${escapeHtml(r.OCC_TITLE)}</td>
        <td>${escapeHtml(r.O_GROUP)}</td>
        <td class="num">${fmtInt(r.TOT_EMP)}</td>
        <td class="num">${fmtNum(r.JOBS_1000, 2)}</td>
        <td class="num">${fmtNum(r.LOC_QUOTIENT, 2)}</td>
        <td class="num">${r.wage_topcoded && !r.A_MEDIAN ? "&ge; $239,200" : fmtCurrency(r.A_MEDIAN)}</td>
        <td class="num">${fmtCurrency(r.A_MEAN)}</td>
        <td class="num">${fmtCurrency(r.US_A_MEDIAN)}</td>
        <td class="num">${fmtCurrency(r.A_PCT25)} &ndash; ${fmtCurrency(r.A_PCT75)}</td>
      </tr>`
    )
    .join("");

  const maxPage = Math.max(1, Math.ceil(data.total / data.page_size));
  document.getElementById("raw-count-info").textContent = `Showing ${state.rawRows.length} of ${data.total} occupations`;
  document.getElementById("page-indicator").textContent = `Page ${data.page} of ${maxPage}`;
  document.getElementById("prev-page-btn").disabled = data.page <= 1;
  document.getElementById("next-page-btn").disabled = data.page >= maxPage;
}

function exportFilteredCsv() {
  if (!state.rawRows.length) return;
  const cols = Object.keys(state.rawRows[0]);
  const lines = [cols.join(",")];
  for (const row of state.rawRows) {
    lines.push(
      cols.map((c) => `"${String(row[c] ?? "").replace(/"/g, '""')}"`).join(",")
    );
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `bls_${(state.area || "illinois").toLowerCase().replace(/\s+/g, "_")}_page${state.rawPage}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

// --- Chatbot SSE Streaming ---
function showChatError(message) {
  const el = document.getElementById("chat-error-banner");
  el.textContent = message;
  el.classList.remove("hidden");
}

function clearChatError() {
  const el = document.getElementById("chat-error-banner");
  el.textContent = "";
  el.classList.add("hidden");
}

function appendMessage(role, content, metaLabel = "") {
  const container = document.getElementById("chat-messages");
  const wrapper = document.createElement("div");
  wrapper.className = `chat-msg ${role}`;
  wrapper.innerHTML = `
    <div class="msg-meta"><span>${role === "user" ? "You" : "Assistant"}</span>${metaLabel}</div>
    <div class="msg-body">${role === "user" ? `<p>${escapeHtml(content)}</p>` : renderMarkdown(content)}</div>
  `;
  container.appendChild(wrapper);
  container.scrollTop = container.scrollHeight;
  return wrapper;
}

async function sendChatMessage(text) {
  const clean = text.trim();
  if (!clean || state.isStreaming) return;

  clearChatError();
  state.isStreaming = true;
  const sendBtn = document.getElementById("chat-send-btn");
  const inputEl = document.getElementById("chat-input");
  sendBtn.disabled = true;
  inputEl.value = "";

  appendMessage("user", clean);
  const assistantEl = appendMessage("assistant", "Thinking...", "");
  const metaEl = assistantEl.querySelector(".msg-meta");
  const bodyEl = assistantEl.querySelector(".msg-body");

  let fullReply = "";
  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: clean,
        history: state.chatHistory,
      }),
    });

    if (!res.ok) {
      let errMsg = `Request failed (HTTP ${res.status}).`;
      try {
        const errJson = await res.json();
        errMsg = errJson.message || errMsg;
      } catch (_) {}
      showChatError(errMsg);
      bodyEl.innerHTML = `<p><em>${escapeHtml(errMsg)}</em></p>`;
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        let eventName = "message";
        let dataLine = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);

        if (eventName === "meta") {
          metaEl.innerHTML = "<span>Assistant</span>";
        } else if (eventName === "token") {
          fullReply += payload.text || "";
          bodyEl.innerHTML = renderMarkdown(fullReply);
          const container = document.getElementById("chat-messages");
          container.scrollTop = container.scrollHeight;
        } else if (eventName === "error") {
          showChatError(payload.message || "Streaming error.");
        }
      }
    }

    if (fullReply.trim()) {
      state.chatHistory.push({ role: "user", content: clean });
      state.chatHistory.push({ role: "assistant", content: fullReply });
      loadHealth().catch(() => {});
    }
  } catch (err) {
    showChatError(`Network or streaming error: ${err.message}`);
    bodyEl.innerHTML = `<p><em>Unable to reach backend.</em></p>`;
  } finally {
    state.isStreaming = false;
    sendBtn.disabled = false;
    inputEl.focus();
  }
}

async function refreshAllData() {
  await loadHealth();
  await Promise.all([
    loadSummaryAndOverview(),
    loadMilestone2Analytics(),
    loadUIUCData(),
    loadRawTable(),
  ]);
}

function wireEvents() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      window.dispatchEvent(new Event("resize"));
    });
  });

  // Area switch
  document.getElementById("area-select").addEventListener("change", (e) => {
    state.area = e.target.value;
    state.rawPage = 1;
    refreshAllData();
  });

  // Reload datasets
  document.getElementById("reload-btn").addEventListener("click", async () => {
    await fetchJson("/api/datasets/reload", { method: "POST" });
    await refreshAllData();
  });

  // Ranking toggle
  document.querySelectorAll("#ranking-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#ranking-toggle .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.rankingMode = btn.dataset.mode;
      renderRankingsChart();
    });
  });

  // Milestone 2 controls
  document.querySelectorAll(".model-chk").forEach((chk) => {
    chk.addEventListener("change", renderMilestone2Scatter);
  });
  document.getElementById("bin-size-slider").addEventListener("input", () => {
    loadMilestone2Analytics();
  });

  // UIUC & Raw table filters
  let uiucTimer = null;
  document.getElementById("uiuc-search").addEventListener("input", () => {
    clearTimeout(uiucTimer);
    uiucTimer = setTimeout(loadUIUCData, 220);
  });

  let rawTimer = null;
  document.getElementById("raw-search").addEventListener("input", () => {
    clearTimeout(rawTimer);
    rawTimer = setTimeout(() => {
      state.rawPage = 1;
      loadRawTable();
    }, 220);
  });
  ["raw-ogroup", "raw-major", "raw-sort"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      state.rawPage = 1;
      loadRawTable();
    });
  });
  document.getElementById("prev-page-btn").addEventListener("click", () => {
    if (state.rawPage > 1) {
      state.rawPage -= 1;
      loadRawTable();
    }
  });
  document.getElementById("next-page-btn").addEventListener("click", () => {
    state.rawPage += 1;
    loadRawTable();
  });
  document.getElementById("export-csv-btn").addEventListener("click", exportFilteredCsv);

  // Chat composer: Enter sends, Shift+Enter inserts newline
  const chatInput = document.getElementById("chat-input");
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendChatMessage(chatInput.value);
    }
  });
  document.getElementById("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage(chatInput.value);
  });

  document.querySelectorAll(".chip-btn").forEach((chip) => {
    chip.addEventListener("click", () => sendChatMessage(chip.dataset.prompt));
  });

  // Mobile sidepanel drawer
  const sidepanel = document.getElementById("chat-sidepanel");
  document.getElementById("mobile-chat-toggle").addEventListener("click", () => sidepanel.classList.add("open"));
  document.getElementById("mobile-close-chat").addEventListener("click", () => sidepanel.classList.remove("open"));

  const shell = document.querySelector(".app-shell");
  const resizeHandle = document.getElementById("chat-resize-handle");
  const minChatWidth = 300;
  const maxChatWidth = () => Math.min(720, Math.max(minChatWidth, window.innerWidth - 420));
  const setChatWidth = (width) => {
    const boundedWidth = Math.min(maxChatWidth(), Math.max(minChatWidth, width));
    shell.style.setProperty("--chat-panel-width", `${boundedWidth}px`);
    resizeHandle.setAttribute("aria-valuemax", String(Math.round(maxChatWidth())));
    resizeHandle.setAttribute("aria-valuenow", String(Math.round(boundedWidth)));
  };
  const currentChatWidth = () =>
    Number.parseFloat(getComputedStyle(shell).getPropertyValue("--chat-panel-width")) || 390;

  window.addEventListener("resize", () => {
    if (!window.matchMedia("(max-width: 960px)").matches) {
      setChatWidth(currentChatWidth());
    }
  });
  resizeHandle.addEventListener("pointerdown", (event) => {
    if (window.matchMedia("(max-width: 960px)").matches) return;
    event.preventDefault();
    resizeHandle.setPointerCapture(event.pointerId);
    document.body.classList.add("chat-resizing");
    setChatWidth(window.innerWidth - event.clientX);
  });
  resizeHandle.addEventListener("pointermove", (event) => {
    if (resizeHandle.hasPointerCapture(event.pointerId)) {
      setChatWidth(window.innerWidth - event.clientX);
    }
  });
  const stopChatResize = () => document.body.classList.remove("chat-resizing");
  resizeHandle.addEventListener("pointerup", stopChatResize);
  resizeHandle.addEventListener("pointercancel", stopChatResize);
  resizeHandle.addEventListener("lostpointercapture", stopChatResize);
  resizeHandle.addEventListener("keydown", (event) => {
    const step = event.shiftKey ? 40 : 16;
    if (event.key === "ArrowLeft") setChatWidth(currentChatWidth() + step);
    else if (event.key === "ArrowRight") setChatWidth(currentChatWidth() - step);
    else if (event.key === "Home") setChatWidth(minChatWidth);
    else if (event.key === "End") setChatWidth(maxChatWidth());
    else return;
    event.preventDefault();
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  wireEvents();
  await refreshAllData();
});
