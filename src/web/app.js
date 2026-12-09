"use strict";

const $ = (id) => document.getElementById(id);
const views = {
  overview: "Overview",
  documents: "Documents",
  assistant: "AI Assistant",
  workflow: "Agent Workflows",
  evaluation: "Evaluation",
  monitoring: "System Monitoring",
};
const methodNames = {
  bm25: "BM25",
  dense: "Dense",
  hybrid: "Hybrid",
  rerank: "Hybrid + rerank",
};
const runNames = {
  completed: "Completed",
  abstained: "Abstained",
  approval_required: "Approval required",
  declined: "Declined",
  denied: "Denied",
  rejected: "Rejected",
  failed: "Failed",
};
const agentNames = {
  router: "Query Router",
  query_router: "Query Router",
  document_retrieval: "Document Retrieval Agent",
  retrieval: "Document Retrieval Agent",
  sql_analysis: "SQL Analysis Agent",
  approval: "Human Approval",
  approval_gate: "Human Approval",
  synthesis: "Reasoning and Synthesis Agent",
  verification: "Answer Verification Agent",
};
const intlNumber = new Intl.NumberFormat("en");
const intlDecimal = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
const intlPercent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const intlDate = new Intl.DateTimeFormat("en", { dateStyle: "medium" });
const intlTime = new Intl.DateTimeFormat("en", { dateStyle: "medium", timeStyle: "short" });
const demoQuestion = "What is the total demo sales revenue by region in 2025?";
const sourcePageSize = 12;
let scope = readScope();
let scopeController = new AbortController();
let sourceRequest = 0;
let sourceChunks = [];
let sourcePage = 0;
let highlightedChunk = null;
let highlightedQuote = null;
let lastRun = null;
let runs = [];

function readScope() {
  try {
    return JSON.parse(sessionStorage.getItem("enterprise-ai-access")) || { workspace: "demo", token: "" };
  } catch {
    return { workspace: "demo", token: "" };
  }
}

function node(tag, className = "", value = null) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (value !== null) element.textContent = value;
  return element;
}

function icon(name) {
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  const use = document.createElementNS(namespace, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

function link(label, href, className = "text-link") {
  const anchor = node("a", className, label);
  anchor.href = href;
  return anchor;
}

function empty(title, detail, action = null) {
  const element = node("div", "empty");
  element.append(node("p", "empty-title", title), node("p", "muted", detail));
  if (action) element.append(action);
  return element;
}

function label(value) {
  return String(value || "Unknown").replaceAll("_", " ").replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}

function number(value) {
  return Number.isFinite(value) ? intlNumber.format(value) : "—";
}

function percent(value) {
  return Number.isFinite(value) ? intlPercent.format(value) : "—";
}

function milliseconds(value) {
  return Number.isFinite(value) ? `${intlDecimal.format(value)} ms` : "—";
}

function date(value, withTime = false) {
  const timestamp = new Date(value ?? NaN);
  return Number.isFinite(timestamp.getTime()) ? (withTime ? intlTime : intlDate).format(timestamp) : "—";
}

function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor(total / 60) % 60;
  return hours > 0 ? `${hours}h ${minutes}m` : `${minutes}m ${total % 60}s`;
}

function statusPill(status, text = runNames[status] || label(status)) {
  const pill = node("span", "pill", text);
  pill.dataset.state = status;
  return pill;
}

async function request(path, { method = "GET", body, authenticated = true } = {}) {
  const active = scopeController.signal;
  const headers = new Headers();
  if (authenticated) {
    headers.set("X-Workspace", scope.workspace);
    if (scope.token) headers.set("Authorization", `Bearer ${scope.token}`);
  }
  if (body && !(body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
    body = JSON.stringify(body);
  }
  const response = await fetch(path, { method, body, headers, signal: active, cache: "no-store" });
  if (authenticated) $("access-notice").hidden = ![401, 403].includes(response.status);
  const data = await response.json().catch(() => null);
  if (active.aborted) throw new DOMException("Workspace changed", "AbortError");
  if (!response.ok || !data) {
    const detail = typeof data?.detail === "string" ? data.detail : null;
    throw new Error(detail || `API request failed (${response.status}).`);
  }
  return data;
}

async function load(path, onSuccess, onFailure) {
  try {
    onSuccess(await request(path));
  } catch (error) {
    if (error.name !== "AbortError") onFailure(error.message);
  }
}

async function submit(form, statusId, pending, action) {
  const submitButton = form.querySelector("button[type=submit]");
  const status = $(statusId);
  submitButton.disabled = true;
  status.dataset.state = "pending";
  status.textContent = pending;
  try {
    status.textContent = await action();
    status.dataset.state = "success";
  } catch (error) {
    status.textContent = error.name === "AbortError" ? "" : error.message;
    status.dataset.state = "error";
  } finally {
    submitButton.disabled = false;
  }
}

function message(container, title, detail) {
  container.replaceChildren(empty(title, detail));
}

function card(title, description = null) {
  const article = node("article", "card");
  const header = node("header", "card-header");
  const heading = node("div");
  heading.append(node("h2", "", title));
  if (description) heading.append(node("p", "", description));
  header.append(heading);
  const content = node("div", "card-body");
  article.append(header, content);
  return { article, content };
}

function facts(entries) {
  const list = node("dl", "facts");
  for (const [name, value] of entries) {
    const item = node("div");
    item.append(node("dt", "", name), node("dd", "", value));
    list.append(item);
  }
  return list;
}

function table(columns, rows, { rowHeader = true } = {}) {
  const wrapper = node("div", "table-scroll");
  const element = node("table", "data-table");
  const header = element.createTHead().insertRow();
  for (const value of columns) {
    const heading = node("th", "", value);
    heading.scope = "col";
    header.append(heading);
  }
  const body = element.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    row.forEach((value, index) => {
      const heading = rowHeader && index === 0;
      const cell = node(heading ? "th" : "td");
      if (heading) cell.scope = "row";
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value ?? "—";
      tr.append(cell);
    });
  }
  wrapper.append(element);
  return wrapper;
}

function fetchHealth() {
  return request("/api/health", { authenticated: false }).then((health) => {
    const healthy = ["ok", "online", "healthy", "ready"].includes(health.status);
    $("top-status").dataset.state = healthy ? "online" : "offline";
    $("top-status-text").textContent = healthy ? "API online" : `API ${label(health.status).toLowerCase()}`;
    if (health.auth_required && !scope.token) $("access-notice").hidden = false;
    return health;
  }).catch((error) => {
    if (error.name === "AbortError") throw error;
    $("top-status").dataset.state = "offline";
    $("top-status-text").textContent = "API unavailable";
    throw error;
  });
}

function fetchOverview() {
  return load("/api/overview", (overview) => {
    $("stat-documents").textContent = number(overview.documents);
    $("stat-chunks").textContent = `${number(overview.chunks)} extracted ${overview.chunks === 1 ? "chunk" : "chunks"}`;
    const available = Boolean(overview.generation_available);
    $("assistant-mode").querySelector('[value="generative"]').disabled = !available;
    if (!available && $("assistant-mode").value === "generative") $("assistant-mode").value = "extractive";
    updateModeHelp(available);
  }, () => {
    $("stat-documents").textContent = "—";
    $("stat-chunks").textContent = "Workspace unavailable";
  });
}

function sourceHref(documentId, chunkId = null, quote = null) {
  const query = new URLSearchParams({ source: documentId });
  if (chunkId) query.set("chunk", chunkId);
  if (quote) {
    query.set("start", quote[0]);
    query.set("end", quote[1]);
  }
  return `#documents?${query}`;
}

function renderDocuments({ documents }) {
  const recent = $("recent-documents");
  const inventory = $("document-list");
  if (!documents.length) {
    recent.replaceChildren(empty("No indexed documents", "Upload a file to make its passages searchable.", link("Upload a document", "#documents")));
    message(inventory, "No indexed documents", "Upload PDF, TXT, CSV, or Markdown to add a source.");
    return;
  }
  const list = node("ul", "document-list");
  for (const doc of documents.slice(0, 4)) {
    const row = node("li", "document-row");
    const name = node("div");
    const chunkCount = `${number(doc.chunk_count)} ${doc.chunk_count === 1 ? "chunk" : "chunks"}`;
    name.append(link(doc.filename, sourceHref(doc.id), "document-name document-name-link"), node("p", "muted", chunkCount));
    const uploaded = node("time", "muted", date(doc.created_at));
    uploaded.dateTime = doc.created_at;
    row.append(icon("file"), name, uploaded);
    list.append(row);
  }
  recent.replaceChildren(list);
  inventory.replaceChildren(table(["Document", "Media type", "Size", "Chunks", "Indexed"], documents.map((doc) => [
    link(doc.filename, sourceHref(doc.id), "document-name document-name-link"), doc.media_type,
    `${intlDecimal.format(doc.size_bytes / 1024)} KiB`, number(doc.chunk_count), date(doc.created_at),
  ])));
}

function fetchDocuments() {
  return load("/api/documents", renderDocuments, (detail) => {
    message($("recent-documents"), "Documents unavailable", detail);
    message($("document-list"), "Documents unavailable", detail);
  });
}

function describeLocator(locator) {
  if (!locator) return "Source location unavailable";
  if (locator.type === "page") return `Page ${locator.page}`;
  if (locator.type === "lines") return locator.start === locator.end ? `Line ${locator.start}` : `Lines ${locator.start}–${locator.end}`;
  if (locator.type === "row") return `CSV row ${locator.row} · lines ${locator.start_line}–${locator.end_line}`;
  return label(locator.type);
}

function sourceItem(hit, { linked = true, quote = false, current = false } = {}) {
  const result = node("article", "result-item");
  if (current) result.setAttribute("aria-current", "true");
  const metadata = node("div", "result-meta");
  const offsets = quote && Number.isInteger(hit.quote_start) && Number.isInteger(hit.quote_end) ?
    [hit.quote_start, hit.quote_end] : null;
  const name = linked ? link(hit.filename, sourceHref(hit.document_id, hit.id, offsets), "document-name-link") : node("span", "", hit.filename);
  const strong = node("strong");
  strong.append(name);
  const parts = [describeLocator(hit.locator)];
  if (Number.isFinite(hit.locator?.char_start) && Number.isFinite(hit.locator?.char_end)) {
    const start = hit.locator.char_start + (offsets?.[0] ?? 0);
    const end = offsets ? hit.locator.char_start + offsets[1] : hit.locator.char_end;
    parts.push(`Chars ${start}–${end}`);
  }
  if (!quote && Number.isFinite(hit.score)) parts.push(`Score ${intlDecimal.format(hit.score)}`);
  metadata.append(strong, node("span", "", parts.join(" · ")));
  const excerpt = node(quote ? "blockquote" : "p", "result-quote", quote ? hit.quote : hit.text);
  if (current && highlightedQuote) {
    const characters = Array.from(hit.text);
    const [start, end] = highlightedQuote;
    if (end <= characters.length) {
      excerpt.replaceChildren(
        characters.slice(0, start).join(""),
        node("mark", "source-highlight", characters.slice(start, end).join("")),
        characters.slice(end).join(""),
      );
    }
  }
  result.append(metadata, excerpt);
  return result;
}

function renderSourcePage() {
  const results = $("source-results");
  const start = sourcePage * sourcePageSize;
  const page = sourceChunks.slice(start, start + sourcePageSize);
  results.replaceChildren(...page.map((chunk) => sourceItem(chunk, { linked: false, current: chunk.id === highlightedChunk })));
  $("source-summary").textContent = `Passages ${number(start + 1)}–${number(start + page.length)} of ${number(sourceChunks.length)}`;
  if (sourceChunks.length <= sourcePageSize) return;
  const controls = node("div", "form-actions");
  for (const [text, offset, disabled] of [["Previous passages", -1, start === 0], ["Next passages", 1, start + page.length >= sourceChunks.length]]) {
    const button = node("button", "button secondary compact", text);
    button.type = "button";
    button.disabled = disabled;
    button.addEventListener("click", () => {
      sourcePage += offset;
      renderSourcePage();
      $("source-section").focus();
    });
    controls.append(button);
  }
  results.append(controls);
}

async function openSource(query) {
  const documentId = query.get("source");
  const chunkId = query.get("chunk");
  const requestId = ++sourceRequest;
  const section = $("source-section");
  section.hidden = !documentId;
  if (!documentId) return;
  $("source-title").textContent = "Document passages";
  $("source-summary").textContent = "Loading source…";
  $("source-results").replaceChildren();
  try {
    const { chunks } = await request(`/api/documents/${encodeURIComponent(documentId)}/chunks`);
    if (requestId !== sourceRequest) return;
    if (chunks.length) {
      sourceChunks = chunks;
      highlightedChunk = chunkId;
      const start = Number(query.get("start"));
      const end = Number(query.get("end"));
      highlightedQuote = Number.isInteger(start) && Number.isInteger(end) && start >= 0 && end > start ? [start, end] : null;
      const selected = Math.max(0, chunks.findIndex((chunk) => chunk.id === chunkId));
      sourcePage = Math.floor(selected / sourcePageSize);
      $("source-title").textContent = chunks[0].filename;
      renderSourcePage();
    } else {
      $("source-summary").textContent = "";
      message($("source-results"), "No passages", "This document has no extracted passages.");
    }
  } catch (error) {
    if (error.name === "AbortError" || requestId !== sourceRequest) return;
    $("source-summary").textContent = "";
    message($("source-results"), "Source unavailable", error.message);
  }
  section.scrollIntoView({ block: "start" });
  section.focus({ preventScroll: true });
}

function updateFile() {
  const file = $("document-file").files[0];
  $("selected-file").textContent = file ? file.name : "Select one document to index";
}

$("document-file").addEventListener("change", updateFile);
const dropZone = $("drop-zone");
for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
}
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  $("document-file").files = transfer.files;
  updateFile();
});

$("upload-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const payload = new FormData(form);
  void submit(form, "upload-status", "Indexing document…", async () => {
    const { document } = await request("/api/documents", { method: "POST", body: payload });
    form.reset();
    updateFile();
    await Promise.all([fetchDocuments(), fetchOverview()]);
    return `Indexed ${document.filename} (${number(document.chunk_count)} chunks).`;
  });
});

$("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  $("search-section").hidden = true;
  const form = event.currentTarget;
  const payload = { query: $("search-query").value.trim(), method: $("search-method").value, k: 8 };
  void submit(form, "search-status", "Searching…", async () => {
    const { hits, method } = await request("/api/search", { method: "POST", body: payload });
    $("search-summary").textContent = `${methodNames[method] || label(method)} · ${number(hits.length)} ${hits.length === 1 ? "passage" : "passages"}`;
    const results = $("search-results");
    if (hits.length) results.replaceChildren(...hits.map((hit) => sourceItem(hit)));
    else message(results, "No passages found", "Try a different query or index a related source.");
    $("search-section").hidden = false;
    return "Search complete.";
  });
});

function updateModeHelp(available = !$("assistant-mode").querySelector('[value="generative"]').disabled) {
  const sql = $("assistant-route").value === "sql";
  $("assistant-method-field").hidden = sql;
  $("assistant-mode-field").hidden = sql;
  const help = $("mode-help");
  if (sql) {
    const example = node("button", "text-button", "Use an example question");
    example.type = "button";
    example.addEventListener("click", () => {
      $("assistant-question").value = demoQuestion;
      $("assistant-question").focus();
    });
    help.replaceChildren("Demo SQL requires a separate approval before execution. ", example);
  } else if ($("assistant-mode").value === "generative") {
    help.textContent = "Generative mode sends retrieved passages to the configured Ollama model and verifies cited quotes.";
  } else {
    help.textContent = available ? "Extractive mode quotes retrieved text about your question." :
      "Extractive mode quotes retrieved text. Generative mode requires a configured Ollama model.";
  }
}

for (const id of ["assistant-mode", "assistant-route"]) {
  $(id).addEventListener("change", () => updateModeHelp());
}

function approvalControls(run) {
  const panel = node("div", "approval-panel");
  const actions = node("div", "form-actions");
  const approve = node("button", "button primary", "Approve read-only query");
  const deny = node("button", "button secondary", "Deny");
  const feedback = node("p", "form-status");
  feedback.setAttribute("role", "status");
  actions.append(approve, deny);
  panel.append(
    node("p", "help-text", run.approval_summary || "Approval permits a read-only query against the isolated demo database."),
    actions, feedback,
  );
  for (const [button, decision] of [[approve, true], [deny, false]]) {
    button.type = "button";
    button.addEventListener("click", async () => {
      approve.disabled = true;
      deny.disabled = true;
      feedback.textContent = decision ? "Executing approved query…" : "Recording decision…";
      try {
        const result = await request(`/api/agents/${encodeURIComponent(run.run_id)}/approval`, {
          method: "POST", body: { approve: decision },
        });
        renderRun(result);
        if (window.location.hash === "#workflow") window.location.hash = "#assistant";
      } catch (error) {
        if (error.name === "AbortError") return;
        feedback.textContent = error.message;
        feedback.dataset.state = "error";
      } finally {
        approve.disabled = false;
        deny.disabled = false;
      }
    });
  }
  return panel;
}

function renderRun(run) {
  lastRun = run;
  const answer = $("assistant-answer");
  const heading = node("div", "answer-heading");
  const title = run.status === "approval_required" ? "SQL approval required" : "Answer";
  heading.append(node("h3", "", title), statusPill(run.status));
  const mode = run.mode === "structured" ? "Structured SQL" : label(run.mode);
  const route = run.route === "sql" ? "Demo SQL" : "Documents";
  const usedMode = [route, mode, run.model].filter(Boolean).join(" · ");
  answer.replaceChildren(heading, node("p", "help-text", usedMode));
  if (run.answer) answer.append(node("p", "answer-text", run.answer));
  if (run.message && run.message !== run.answer) answer.append(node("p", "help-text", run.message));
  if (run.sql?.columns?.length && Array.isArray(run.sql.rows)) {
    if (run.sql.analysis && run.sql.analysis !== run.answer) answer.append(node("p", "muted", run.sql.analysis));
    answer.append(table(run.sql.columns.map(label), run.sql.rows, { rowHeader: false }));
  }
  if (run.approval_required) answer.append(approvalControls(run));
  answer.append(link("Inspect workflow", "#workflow"));
  answer.hidden = false;
  const sources = $("source-citations");
  if (run.citations?.length) sources.replaceChildren(...run.citations.map((hit) => sourceItem(hit, { quote: true })));
  else if (run.route === "sql") message(sources, "No document citations", "This workflow uses the isolated demo database.");
  else message(sources, "No citations returned", "This answer has no verified source passages.");
}

$("assistant-form").addEventListener("submit", (event) => {
  event.preventDefault();
  $("assistant-answer").hidden = true;
  $("source-citations").replaceChildren(node("p", "muted", "Waiting for the latest answer…"));
  const form = event.currentTarget;
  const payload = {
    question: $("assistant-question").value.trim(),
    mode: $("assistant-route").value === "sql" ? "extractive" : $("assistant-mode").value,
    method: $("assistant-method").value,
    route: $("assistant-route").value,
  };
  void submit(form, "assistant-status", "Running the workflow…", async () => {
    let run;
    try {
      run = await request("/api/qa", { method: "POST", body: payload });
    } catch (error) {
      if (error.name !== "AbortError") message($("source-citations"), "No citations returned", "The workflow request did not complete.");
      throw error;
    }
    renderRun(run);
    return "";
  });
});

function renderTrace() {
  const trace = $("workflow-trace");
  const run = runs.find((entry) => entry.run_id === $("run-select").value);
  if (!run?.trace?.length) {
    message(trace, "No trace available", "Run the assistant to inspect the execution.");
    return;
  }
  const timeline = node("ol", "workflow-list");
  for (const entry of run.trace) {
    const row = node("li", "workflow-step");
    const marker = node("span", "step-icon");
    marker.append(icon("workflow"));
    const details = node("div");
    details.append(node("p", "step-name", agentNames[entry.agent] || label(entry.agent)), node("p", "step-duration", milliseconds(entry.duration_ms)));
    row.append(marker, details, statusPill(entry.status));
    timeline.append(row);
  }
  trace.replaceChildren(timeline);
  if (run.status === "approval_required") trace.append(approvalControls(run));
}

async function fetchRuns() {
  return load("/api/agents", ({ runs: history }) => {
    runs = history;
    const selector = $("run-select");
    const selected = lastRun?.run_id || selector.value;
    selector.replaceChildren(...runs.map((run) => {
      const route = run.route === "sql" ? "Demo SQL" : "Documents";
      const option = node("option", "", `${route} · ${runNames[run.status] || label(run.status)} · ${date(run.created_at, true)}`);
      option.value = run.run_id;
      return option;
    }));
    if (runs.some((entry) => entry.run_id === selected)) selector.value = selected;
    $("workflow-tools").hidden = !runs.length;
    $("workflow-caption").textContent = runs.length ? `${number(runs.length)} recent ${runs.length === 1 ? "execution" : "executions"}` : "No recorded executions";
    renderTrace();
  }, (detail) => {
    $("workflow-tools").hidden = true;
    message($("workflow-trace"), "Execution history unavailable", detail);
  });
}

function benchmarkBars(summary) {
  const bars = node("div", "bar-list");
  for (const [name, metrics] of Object.entries(summary.methods)) {
    const value = metrics.ndcg_at_k;
    if (!Number.isFinite(value)) continue;
    const bar = node("div", "bar-row");
    const chart = node("progress", "bar-track");
    chart.max = 1;
    chart.value = value;
    chart.setAttribute("aria-label", `${methodNames[name] || label(name)} nDCG at ${summary.k}`);
    bar.append(node("span", "bar-name", methodNames[name] || label(name)), chart, node("span", "bar-value", percent(value)));
    bars.append(bar);
  }
  return bars;
}

function metricRows(methods, keys, formatter) {
  return Object.entries(methods).map(([name, values]) => [methodNames[name] || label(name), ...keys.map((key) => formatter(values[key]))]);
}

async function showFigure(name, container) {
  if (!/^[\w.-]+\.png$/.test(name)) return;
  const active = scopeController.signal;
  const headers = { "X-Workspace": scope.workspace };
  if (scope.token) headers.Authorization = `Bearer ${scope.token}`;
  try {
    const response = await fetch(`/api/evaluation/figures/${encodeURIComponent(name)}`, { headers, signal: active, cache: "no-store" });
    if (!response.ok) throw new Error("Figure unavailable.");
    const figure = await response.blob();
    if (active.aborted || !container.isConnected) return;
    const url = URL.createObjectURL(figure);
    const image = node("img", "evaluation-image");
    image.alt = "Measured retrieval, answer quality, and latency across retrieval methods. Values appear in the benchmark tables.";
    image.addEventListener("load", () => URL.revokeObjectURL(url), { once: true });
    image.addEventListener("error", () => URL.revokeObjectURL(url), { once: true });
    image.src = url;
    container.replaceChildren(image);
  } catch (error) {
    if (error.name !== "AbortError") container.replaceChildren(node("p", "muted", "Figure unavailable."));
  }
}

function renderEvaluation(summary) {
  if (!summary?.methods || !Object.keys(summary.methods).length) throw new Error("The benchmark summary does not contain method results.");
  const { methods, k } = summary;
  $("stat-benchmark").textContent = number(summary.test_queries);
  $("stat-dataset").textContent = summary.dataset;
  $("overview-evaluation-caption").textContent = `${summary.dataset} · nDCG@${k}`;
  $("overview-evaluation").replaceChildren(benchmarkBars(summary));

  const benchmark = card(summary.dataset, `Held-out extractive evaluation · ${date(summary.run_at)}`);
  benchmark.content.append(facts([
    ["Corpus units", number(summary.corpus_documents)],
    ["Held-out questions", number(summary.test_queries)],
    ["Answerable", number(summary.answerable_queries)],
    ["Unanswerable", number(summary.unanswerable_queries)],
    ["Out-of-scope subset", number(summary.out_of_scope_queries)],
  ]));
  const retrieval = card("Retrieval quality", `Ranked passages at K = ${k}`);
  retrieval.content.append(table(["Method", "Recall", "Precision", "MRR", "nDCG"], metricRows(
    methods, ["recall_at_k", "precision_at_k", "mrr_at_k", "ndcg_at_k"], percent,
  )));
  const quality = card("Answer quality", "Faithfulness measures exact quote integrity. Correctness uses reference answers.");
  quality.content.append(table(["Method", "Exact match", "Token F1", "Answerable F1", "Citation accuracy", "Quote integrity"], metricRows(
    methods, ["answer_exact_match", "answer_token_f1", "answerable_token_f1", "citation_accuracy", "faithfulness"], percent,
  )));
  const abstention = card("Abstention and coverage", "Decision accuracy and rates for the two sets of unanswerable questions");
  abstention.content.append(table(["Method", "Abstention accuracy", "Coverage", "SQuAD unanswerable", "Out of scope"], metricRows(
    methods, ["abstention_accuracy", "coverage", "squad_unanswerable_abstention", "out_of_scope_abstention"], percent,
  )));
  const latency = card("Measured latency", "Warm CPU retrieval and answer extraction per query");
  latency.content.append(table(["Method", "Median", "95th percentile"], metricRows(methods, ["latency_p50_ms", "latency_p95_ms"], milliseconds)));
  const content = $("evaluation-content");
  content.className = "evaluation-grid";
  content.replaceChildren(benchmark.article, retrieval.article, quality.article, abstention.article, latency.article);
  if (summary.figures?.length) {
    const figures = card("Benchmark figure");
    figures.content.replaceChildren(node("p", "muted", "Loading figure…"));
    content.append(figures.article);
    void showFigure(summary.figures[0], figures.content);
  }
}

function fetchEvaluation() {
  return load("/api/evaluation", renderEvaluation, (detail) => {
    $("stat-benchmark").textContent = "—";
    $("stat-dataset").textContent = "No results available";
    $("overview-evaluation-caption").textContent = "Held-out benchmark";
    message($("overview-evaluation"), "Evaluation unavailable", detail);
    const benchmark = card("Measured results");
    message(benchmark.content, "Evaluation unavailable", detail);
    $("evaluation-content").replaceChildren(benchmark.article);
  });
}

function fetchMonitoring() {
  return load("/api/monitoring", (metrics) => {
    $("health-checked-at").textContent = `Refreshed ${date(Date.now(), true)}`;
    $("health-details").replaceChildren(facts([
      ["API status", label(metrics.status)],
      ["Version", metrics.version || "—"],
      ["Uptime", duration(metrics.uptime_seconds)],
      ["Vector store", label(metrics.vector_store)],
      ["Generative adapter", metrics.generation_available ? "Configured" : "Unconfigured"],
      ["API requests", number(metrics.request_count)],
      ["HTTP errors", number(metrics.error_count)],
      ["Mean response time", milliseconds(metrics.mean_latency_ms)],
    ]));
  }, (detail) => {
    $("health-checked-at").textContent = "Latest check failed";
    message($("health-details"), "Service details unavailable", detail);
  });
}

function currentLocation() {
  const [route, query] = window.location.hash.slice(1).split("?");
  return [Object.hasOwn(views, route) ? route : "overview", new URLSearchParams(query)];
}

function closeNavigation() {
  $("sidebar").classList.remove("is-open");
  $("menu-toggle").setAttribute("aria-expanded", "false");
}

function navigate(focus = false) {
  const [view, query] = currentLocation();
  for (const name of Object.keys(views)) $("view-" + name).hidden = name !== view;
  for (const anchor of document.querySelectorAll("[data-view]")) {
    if (anchor.dataset.view === view) anchor.setAttribute("aria-current", "page");
    else anchor.removeAttribute("aria-current");
  }
  $("current-view").textContent = views[view];
  document.title = `${views[view]} · Enterprise Agentic AI Platform`;
  closeNavigation();
  if (focus) {
    window.scrollTo(0, 0);
    $("main").focus({ preventScroll: true });
  }
  if (view === "documents") void openSource(query);
  else ++sourceRequest;
  if (view === "workflow") void fetchRuns();
  if (focus && view === "evaluation") void fetchEvaluation();
  if (view === "monitoring") void fetchMonitoring();
}

function accessDialog() {
  $("workspace-name").value = scope.workspace;
  $("access-token").value = scope.token;
  $("access-dialog").showModal();
}

function initialize() {
  message($("source-citations"), "No citations yet", "Sources will appear here when the assistant returns a verified answer.");
  updateModeHelp();
  void fetchHealth().catch(() => undefined);
  void fetchOverview();
  void fetchDocuments();
  void fetchEvaluation();
  navigate();
}

$("access-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const credentials = { workspace: $("workspace-name").value.trim(), token: $("access-token").value.trim() };
  try {
    sessionStorage.setItem("enterprise-ai-access", JSON.stringify(credentials));
    window.location.reload();
  } catch {
    scopeController.abort();
    scopeController = new AbortController();
    scope = credentials;
    lastRun = null;
    runs = [];
    sourceChunks = [];
    highlightedChunk = null;
    $("access-dialog").close();
    $("assistant-answer").replaceChildren();
    $("assistant-answer").hidden = true;
    $("source-results").replaceChildren();
    $("search-results").replaceChildren();
    $("search-section").hidden = true;
    $("document-list").replaceChildren();
    $("recent-documents").replaceChildren();
    $("workflow-trace").replaceChildren();
    $("workflow-tools").hidden = true;
    initialize();
  }
});
$("access-button").addEventListener("click", accessDialog);
$("access-notice-button").addEventListener("click", accessDialog);
$("cancel-access").addEventListener("click", () => $("access-dialog").close());
$("menu-toggle").addEventListener("click", () => {
  const willOpen = !$("sidebar").classList.contains("is-open");
  $("sidebar").classList.toggle("is-open", willOpen);
  $("menu-toggle").setAttribute("aria-expanded", String(willOpen));
});
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && $("sidebar").classList.contains("is-open")) {
    closeNavigation();
    $("menu-toggle").focus();
  }
});
$("refresh-documents").addEventListener("click", () => void Promise.all([fetchDocuments(), fetchOverview()]));
$("refresh-health").addEventListener("click", () => void Promise.allSettled([fetchHealth(), fetchMonitoring()]));
$("refresh-runs").addEventListener("click", () => void fetchRuns());
$("run-select").addEventListener("change", renderTrace);
$("source-section").tabIndex = -1;
document.querySelector(".skip-link").addEventListener("click", (event) => {
  event.preventDefault();
  $("main").focus();
});
window.addEventListener("hashchange", () => navigate(true));
initialize();
