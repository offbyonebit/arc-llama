// arc-llama dashboard: a first-run friendly view over the local model registry.

/*
 * 01000010 01100101 01101000 01101111 01101100 01100100 00101100 00100000
 * 01001001 00100000 01110111 01101001 01101100 01101100 00100000 01100100
 * 01101111 00100000 01100001 00100000 01101110 01100101 01110111 00100000
 * 01110100 01101000 01101001 01101110 01100111 00111011 00100000 01101110
 * 01101111 01110111 00100000 01101001 01110100 00100000 01110011 01101000
 * 01100001 01101100 01101100 00100000 01110011 01110000 01110010 01101001
 * 01101110 01100111 00100000 01100110 01101111 01110010 01110100 01101000
 * 00111011 00100000 01110011 01101000 01100001 01101100 01101100 00100000
 * 01111001 01100101 00100000 01101110 01101111 01110100 00100000 01101011
 * 01101110 01101111 01110111 00100000 01101001 01110100 00111111 00100000
 * 01001001 00100000 01110111 01101001 01101100 01101100 00100000 01100101
 * 01110110 01100101 01101110 00100000 01101101 01100001 01101011 01100101
 * 00100000 01100001 00100000 01110111 01100001 01111001 00100000 01101001
 * 01101110 00100000 01110100 01101000 01100101 00100000 01110111 01101001
 * 01101100 01100100 01100101 01110010 01101110 01100101 01110011 01110011
 * 00101100 00100000 01100001 01101110 01100100 00100000 01110010 01101001
 * 01110110 01100101 01110010 01110011 00100000 01101001 01101110 00100000
 * 01110100 01101000 01100101 00100000 01100100 01100101 01110011 01100101
 * 01110010 01110100 00101110
 */

const $ = (selector) => document.querySelector(selector);
const THEME_KEY = "arc-llama-theme";
function applyTheme(theme) {
  const dark = theme !== "light";
  if (document.documentElement) document.documentElement.dataset.theme = dark ? "dark" : "light";
  const toggle = $("#theme-toggle");
  if (toggle) {
    if (!toggle.querySelector("svg")) toggle.textContent = dark ? "Light theme" : "Dark theme";
    toggle.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  }
  if (document.querySelectorAll) document.querySelectorAll(".brand-logo").forEach((logo) => { logo.src = logo.dataset[dark ? "dark" : "light"] || logo.src; });
}
applyTheme(typeof localStorage === "undefined" ? "dark" : (localStorage.getItem(THEME_KEY) || (typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")));
const MIB = 1024;
const SELECTED_MODEL_KEY = "arc-llama-selected-model";

let snapshot = null;
let statusOnline = false;
let statusError = "";
let libraryJobs = null;
let libraryJobsUnavailable = false;
const reviewedDownloads = new Set();
let selectedModel = null;
let modelSelectionInitialized = false;
let adminToken = null;
let statusRequest = null;
let queuedStatusRequest = null;
let renderedModelsSignature = null;
let scanning = false;
const openDetailModels = new Set();

const fmtGiB = (mb) => mb == null ? "Unknown" : `${(mb / MIB).toFixed(mb >= MIB ? 1 : 0)} GiB`;
const fmtCtx = (ctx) => ctx ? `${Number(ctx).toLocaleString()} tokens` : "Default context";
const displayName = (model) => model.display_name || model.name;

function authHeaders(headers = {}) {
  return adminToken ? { ...headers, Authorization: `Bearer ${adminToken}` } : headers;
}

let adminTokenReady = null;
let runtimeHistory = null;
let runtimeBusy = false;
let pendingRuntimeRemove = null;

function fmtBytes(bytes) {
  if (bytes == null) return "size unknown";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(0)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

async function loadRuntimeHistory() {
  if (runtimeBusy) return;
  try {
    const response = await fetch("/admin/runtime/history", { headers: authHeaders() });
    if (!response.ok) throw new Error(response.status === 401 ? "Local admin access is required." : "Runtime history is unavailable.");
    runtimeHistory = await response.json();
    if (runtimeBusy) return;
    $("#runtime-current").textContent = `Current build: ${runtimeHistory.current.build}${runtimeHistory.current.available ? "" : " (file missing)"}`;
    $("#runtime-builds").replaceChildren();
    for (const build of runtimeHistory.builds) {
      const item = document.createElement("li");
      item.className = "runtime-build-row";
      const date = build.installed_at == null ? "Install date not recorded" :
        `${new Date(build.installed_at * 1000).toLocaleString()} (${build.date_source})`;
      const label = document.createElement("span");
      const sizeText = fmtBytes(build.size_bytes);
      const kept = !build.removable && build.keep_reason ? ` · kept: ${build.keep_reason}` : "";
      label.textContent = `${build.build} · ${sizeText} · ${date} · ${build.path}${kept}`;
      item.appendChild(label);
      if (build.removable) {
        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "ghost runtime-remove-btn";
        removeBtn.textContent = "Remove";
        removeBtn.addEventListener("click", () => {
          if (runtimeBusy) return;
          pendingRuntimeRemove = build;
          $("#runtime-remove-question").textContent = `Remove ${build.build} (${fmtBytes(build.size_bytes)}) from disk?`;
          $("#runtime-remove-confirm").hidden = false;
          $("#runtime-remove-confirm-cancel").focus();
        });
        item.appendChild(removeBtn);
      }
      $("#runtime-builds").appendChild(item);
    }
    const previous = runtimeHistory.previous;
    $("#runtime-rollback").hidden = !previous;
    $("#runtime-rollback").textContent = previous ? `Roll back to ${previous.build}` : "";
    $("#runtime-rollback").disabled = !!runtimeHistory.busy_reason;
    $("#runtime-busy-reason").textContent = runtimeHistory.busy_reason || (previous ? "Loaded models restart when you roll back." : "No earlier runtime is available for rollback.");
  } catch (error) {
    if (!runtimeBusy) $("#runtime-current").textContent = error.message;
  }
}

function bindRuntimeControls() {
  const controlIds = [
    "runtime-refresh", "runtime-rollback", "runtime-confirm-yes", "runtime-confirm-cancel",
    "runtime-remove-confirm-yes", "runtime-remove-confirm-cancel",
  ];
  $("#runtime-refresh").addEventListener("click", loadRuntimeHistory);
  $("#runtime-rollback").addEventListener("click", () => {
    if (runtimeBusy || !runtimeHistory?.previous) return;
    $("#runtime-confirm").hidden = false;
    $("#runtime-confirm-cancel").focus();
  });
  function cancelRuntimeRollback() {
    if (runtimeBusy) return;
    $("#runtime-confirm").hidden = true;
    $("#runtime-rollback").focus();
  }
  function cancelRuntimeRemove() {
    if (runtimeBusy) return;
    pendingRuntimeRemove = null;
    $("#runtime-remove-confirm").hidden = true;
    $("#runtime-refresh").focus();
  }
  $("#runtime-confirm-cancel").addEventListener("click", cancelRuntimeRollback);
  $("#runtime-confirm").addEventListener("keydown", event => {
    if (event.key === "Escape") { event.preventDefault(); cancelRuntimeRollback(); }
  });
  $("#runtime-remove-confirm-cancel").addEventListener("click", cancelRuntimeRemove);
  $("#runtime-remove-confirm").addEventListener("keydown", event => {
    if (event.key === "Escape") { event.preventDefault(); cancelRuntimeRemove(); }
  });
  $("#runtime-remove-confirm-yes").addEventListener("click", async () => {
    if (runtimeBusy || !pendingRuntimeRemove) return;
    const target = pendingRuntimeRemove;
    runtimeBusy = true;
    for (const id of controlIds) $("#" + id).disabled = true;
    $("#runtime-action-status").textContent = `Removing ${target.build}…`;
    try {
      const response = await fetch("/admin/runtime/remove", {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ path: target.path }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not remove runtime.");
      $("#runtime-action-status").textContent = `Removed ${data.tag} (${fmtBytes(data.size_bytes)}).`;
    } catch (error) {
      $("#runtime-action-status").textContent = error.message;
    } finally {
      runtimeBusy = false;
      pendingRuntimeRemove = null;
      $("#runtime-remove-confirm").hidden = true;
      for (const id of controlIds) $("#" + id).disabled = false;
      await loadRuntimeHistory();
      $("#runtime-action-status").tabIndex = -1;
      $("#runtime-action-status").focus();
    }
  });
  $("#runtime-confirm-yes").addEventListener("click", async () => {
    if (runtimeBusy || !runtimeHistory?.previous) return;
    runtimeBusy = true;
    for (const id of controlIds) $("#" + id).disabled = true;
    $("#runtime-action-status").textContent = "Stopping loaded models and restoring the previous runtime…";
    try {
      const response = await fetch("/admin/runtime/rollback", { method: "POST", headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ expected_previous: runtimeHistory.previous.path }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Runtime rollback failed.");
      const failures = data.restart_errors || [];
      $("#runtime-action-status").textContent = failures.length ?
        `Runtime rolled back. Some models could not restart: ${failures.map(item => `${item.model}: ${item.message}`).join("; ")}` :
        `Runtime rolled back. Restarted ${(data.restarted || []).length} loaded model(s).`;
      await fetchStatus(true);
    } catch (error) {
      $("#runtime-action-status").textContent = error.message;
    } finally {
      runtimeBusy = false;
      $("#runtime-confirm").hidden = true;
      for (const id of controlIds) $("#" + id).disabled = false;
      await loadRuntimeHistory();
      $("#runtime-action-status").tabIndex = -1;
      $("#runtime-action-status").focus();
    }
  });
}
async function initAdminToken() {
  adminTokenReady ??= loadAdminToken();
  return adminTokenReady;
}

async function loadAdminToken() {
  try {
    const response = await fetch("/admin/session-token");
    if (response.ok) adminToken = (await response.json()).admin_token || null;
  } catch (_) {
    // A remote deployment cannot expose its local session token. Read-only UI
    // state remains useful; protected actions explain their failure.
  }
}

async function loadUpdateNotice() {
  try {
    const response = await fetch("/admin/update-notice", { headers: authHeaders() });
    if (!response.ok) return;
    const notice = (await response.json()).update;
    if (!notice?.latest || !notice.command) { $("#update-notice").hidden = true; return; }
    let dismissed = null;
    try { dismissed = localStorage.getItem("arc-llama-dismissed-update"); } catch (_) {}
    if (dismissed === notice.latest) { $("#update-notice").hidden = true; return; }
    $("#update-notice-message").textContent = `Arc Llama ${notice.latest} is available.`;
    $("#update-notice-command").textContent = notice.command;
    $("#update-notice").hidden = false;
    $("#update-notice-dismiss").onclick = () => {
      try { localStorage.setItem("arc-llama-dismissed-update", notice.latest); } catch (_) {}
      $("#update-notice").hidden = true;
    };
  } catch (_) { /* Update checks never interrupt the dashboard. */ }
}

function setServerState(kind, text) {
  const state = $("#server-state");
  const intro = $("#intro-status");
  state.className = `server-state ${kind}`;
  state.textContent = text;
  if (intro) {
    intro.className = `intro-status ${kind}`;
    intro.querySelector("span:last-child").textContent = text;
  }
}

// An action's result stays readable for a while; the next status poll used to
// replace "Delete failed" or "Freed 4 GiB" with "Updated <time>" at once.
let footerHoldUntil = 0;
function setFooter(text, isError = false, { poll = false } = {}) {
  if (poll && Date.now() < footerHoldUntil) return;
  if (!poll) footerHoldUntil = Date.now() + 10000;
  $("#last-updated").textContent = text;
  $("#status-footer").classList.toggle("error", isError);
  $("#status-footer").classList.toggle("online", !isError);
}

function selected() {
  return snapshot?.models?.find((model) => model.name === selectedModel) || null;
}

function gpuFor(model) {
  return snapshot?.gpus?.find((gpu) => gpu.pci_slot === model.gpu_pci_slot) || null;
}

function readiness(model) {
  return model.file_readiness || { status: "unknown", available: null, detail: "File availability was not reported by this server." };
}

function modelStatus(model) {
  if (model.state === "loading") return { label: "Loading", tone: "warn" };
  if (model.state === "draining") return { label: "Draining", tone: "warn" };
  if (model.state === "ready" || model.loaded) return { label: "Loaded", tone: "ready" };
  const files = readiness(model);
  if (files.available === false) return { label: "File problem", tone: "error" };
  return { label: files.available === true ? "Files available" : "Configured", tone: "idle" };
}

function canStart(model) {
  return !!model.loaded || readiness(model).available !== false;
}

function preserveSelection(models) {
  const preferred = selectedModel || sessionStorage.getItem(SELECTED_MODEL_KEY);
  selectedModel = preferred && models.some((model) => model.name === preferred)
    ? preferred
    : modelSelectionInitialized ? null : models[0]?.name || null;
  modelSelectionInitialized = true;
  if (selectedModel) sessionStorage.setItem(SELECTED_MODEL_KEY, selectedModel);
  else sessionStorage.removeItem(SELECTED_MODEL_KEY);
}

function button(label, className, onClick) {
  const node = document.createElement("button");
  node.type = "button";
  node.className = className;
  node.textContent = label;
  node.addEventListener("click", onClick);
  return node;
}

function fmtMb(mb) {
  if (mb == null) return "?";
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`;
}

function libraryMessage(host, text, cls = "library-note") {
  const p = document.createElement("p");
  p.className = cls;
  p.textContent = text;
  host.replaceChildren(p);
}

function deviceWarningElement(text) {
  const warning = document.createElement("p");
  warning.className = "model-card-file-warning";
  warning.setAttribute("role", "status");
  warning.append(`${text}. Check `);
  const link = document.createElement("a");
  link.href = "/#system";
  link.textContent = "System";
  warning.append(link, " or run ");
  const cmd = document.createElement("code");
  cmd.textContent = "arc-llama doctor";
  warning.append(cmd, ".");
  return warning;
}

function createDetails(model, gpu) {
  const details = document.createElement("details");
  details.className = "advanced-details";
  details.open = openDetailModels.has(model.name);
  details.addEventListener("toggle", () => {
    if (details.open) openDetailModels.add(model.name);
    else openDetailModels.delete(model.name);
  });
  // Do not let opening this disclosure also select and re-render its card.
  details.addEventListener("click", (event) => event.stopPropagation());
  details.addEventListener("keydown", (event) => event.stopPropagation());
  const summary = document.createElement("summary");
  summary.textContent = "Advanced details";
  details.appendChild(summary);
  const supportsLlama = model.engine_capabilities
    ? model.engine_capabilities.supports_llama_settings !== false
    : (!model.engine || model.engine === "llama_cpp");
  const rows = supportsLlama
    ? [
        ["GPU", gpu?.name || "Not assigned"],
        ["PCI slot", model.gpu_pci_slot || "Not set"],
        ...(!model.llama_server ? [gpu?.backend === "sycl" ? ["SYCL device", `level_zero:${gpu.sycl_index}`] : ["Backend", gpu ? "Vulkan" : "Not set"]] : []),
        ["GPU memory", fmtGiB(gpu?.vram_mb)],
        ["Context", fmtCtx(model.ctx)],
        ["KV cache", `${model.cache_type_k || "default"} / ${model.cache_type_v || "default"}`],
        ["Port", model.port || "Not set"],
        ["Model path", model.path || "Not set"],
        ["Runtime", model.effective_llama_server || "Global default"],
      ]
    : [
        ["Engine", model.engine_capabilities?.label || model.engine],
        ...(model.bline_preset ? [["Preset", model.bline_preset]] : []),
        ["GPU", gpu?.name || "Not assigned"],
        ["PCI slot", model.gpu_pci_slot || "Not set"],
        ["GPU memory", fmtGiB(gpu?.vram_mb)],
        ["Port", model.port || "Not set"],
        ["Model folder", model.path || "Not set"],
      ];
  const list = document.createElement("dl");
  for (const [term, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = term;
    const dd = document.createElement("dd");
    dd.textContent = value;
    list.append(dt, dd);
  }
  details.appendChild(list);
  if (!supportsLlama) {
    const hint = document.createElement("p");
    hint.className = "library-note";
    hint.textContent = model.engine_capabilities?.settings_hint || "Managed by this engine's own settings.";
    details.appendChild(hint);
  }
  const configure = document.createElement("a");
  configure.className = "advanced-edit";
  configure.href = `/chat?model=${encodeURIComponent(model.name)}&settings=1`;
  configure.textContent = "Edit launch settings";
  details.appendChild(configure);
  return details;
}

function createModelCard(model) {
  const gpu = gpuFor(model);
  const status = modelStatus(model);
  const card = document.createElement("article");
  card.className = `model-card ${model.name === selectedModel ? "selected" : ""}`;
  card.dataset.modelName = model.name;
  card.tabIndex = 0;
  card.setAttribute("role", "option");
  card.setAttribute("aria-selected", String(model.name === selectedModel));

  const pick = () => {
    selectedModel = model.name;
    window.ArcPaper?.openModel();
    sessionStorage.setItem(SELECTED_MODEL_KEY, model.name);
    render();
  };
  card.addEventListener("click", pick);
  card.addEventListener("keydown", (event) => {
    if (event.target !== card) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      pick();
    }
  });

  const body = document.createElement("div");
  body.className = "model-card-main";
  const title = document.createElement("h3");
  title.textContent = displayName(model);
  const meta = document.createElement("p");
  meta.className = "model-meta";
  meta.textContent = [
    model.model_file_mb != null ? `${fmtGiB(model.model_file_mb)} on disk` : "Model size unavailable",
    gpu?.name || "GPU assignment unavailable",
  ].join(" · ");
  body.append(title, meta);
  if (model.startup_device_warning) {
    body.append(deviceWarningElement(model.startup_device_warning));
  }
  if (model.correctness_check?.status === "warning") {
    const isBlineWarning = model.engine === "bline" || model.correctness_check.engine === "bline";
    const warning = document.createElement("p");
    warning.className = "model-card-file-warning";
    if (model.correctness_check.kind === "new_model") {
      warning.textContent = `${model.correctness_check.detail}${model.loaded ? " The model remains running." : ""} `;
    } else {
      const advice = isBlineWarning
        ? "Consider updating or reinstalling B-Line."
        : "Consider arc-llama runtime rollback.";
      warning.textContent = `Runtime self-check warning (${model.correctness_check.build}): ${model.correctness_check.detail} ${model.loaded ? "The model remains running." : "This warning is from the last self-check."} ${advice} `;
    }
    const link = document.createElement("a");
    link.href = isBlineWarning ? "/#bline" : "/#system";
    link.textContent = isBlineWarning ? "B-Line settings" : "System details";
    warning.append(link); body.append(warning);
  }
  const fileState = readiness(model);
  if (fileState.available === false) {
    const problem = document.createElement("p");
    problem.className = "model-card-file-warning";
    problem.textContent = `${fileState.detail || "Model files are unavailable."} ${model.loaded ? "This model remains loaded; restore the original file(s) before its next load." : "Inspect the path in Advanced details. Restore the original file(s) or scan a replacement."}`;
    body.appendChild(problem);
  }

  const side = document.createElement("div");
  side.className = "model-card-side";
  const pill = document.createElement("span");
  pill.className = `status-pill ${status.tone}`;
  pill.textContent = status.label;
  side.appendChild(pill);
  const review = button("Review", "choose-button", (event) => {
    event.stopPropagation();
    reviewModel(model.name);
  });
  review.setAttribute("aria-label", `Review model ${displayName(model)}`);
  review.title = `Review ${displayName(model)} and open its selected-model details`;
  side.appendChild(review);
  const remove = button("Delete", "delete-button danger", (event) => {
    event.stopPropagation();
    deleteModel(model);
  });
  remove.setAttribute("aria-label", `Delete model ${displayName(model)}`);
  const deleteBlocked = model.loaded || ["ready", "loading", "draining"].includes(model.state);
  remove.disabled = deleteBlocked;
  remove.title = deleteBlocked ? "Stop this model before deleting it; it is loaded or loading." : `Delete ${displayName(model)} from this computer`;
  side.appendChild(remove);
  if (deleteBlocked) {
    const hint = document.createElement("small"); hint.textContent = "Stop the model before deleting it.";
    side.appendChild(hint);
  }
  const memory = document.createElement("div");
  memory.className = "paper-model-fit";
  memory.textContent = model.vram_estimate?.estimated_mb != null ? `~${fmtGiB(model.vram_estimate.estimated_mb)}` : "Unavailable";
  const estimateLabel = document.createElement("small");
  estimateLabel.textContent = "Estimated memory";
  memory.append(estimateLabel);
  card.append(body, memory, side, createDetails(model, gpu));
  return card;
}

function renderModels() {
  const list = $("#model-list");
  const models = snapshot?.models || [];
  const fields = ["name", "display_name", "path", "model_file_mb", "gpu_pci_slot", "port", "loaded", "state", "ctx", "cache_type_k", "cache_type_v", "kv_class", "file_readiness", "vram_estimate", "correctness_check", "startup_device_warning", "llama_server", "engine", "engine_capabilities", "bline_preset", "capabilities"];
  const signature = JSON.stringify([selectedModel, models.map(model => fields.map(key => model[key])), (snapshot?.gpus || []).map(gpu => [gpu.pci_slot, gpu.name, gpu.sycl_index, gpu.vram_mb, gpu.backend])]);
  if (signature === renderedModelsSignature) return;
  list.replaceChildren();
  list.setAttribute("aria-busy", "false");
  if (!models.length) {
    const empty = document.createElement("div");
    empty.className = "empty-panel";
    empty.innerHTML = "<div class=\"empty-icon\" aria-hidden=\"true\"></div><h3>No models found</h3><p>Find one in Discover, or scan for files already on disk.</p>";
    empty.appendChild(button("Scan for models", "secondary", scanModels));
    empty.appendChild(button("Browse model library", "secondary", () => {
      if (location.hash !== "#library-title") history.pushState(null, "", "#library-title");
      updateDashboardView();
      $("#library-title").scrollIntoView({ behavior: "smooth", block: "start" });
    }));
    list.appendChild(empty);
    renderedModelsSignature = signature;
    return;
  }
  const headings = document.createElement("div"); headings.className = "paper-table-head"; headings.setAttribute("aria-hidden", "true");
  for (const text of ["Model", "Memory · estimate", "State"]) { const label = document.createElement("span"); label.textContent = text; headings.append(label); }
  list.append(headings);
  for (const model of models) list.appendChild(createModelCard(model));
  renderedModelsSignature = signature;
}

// Returns whether the panel was rebuilt. Rebuilding on every status poll
// dropped keyboard focus (Load, Use in Work, compatibility) every 5 seconds
// and made screen readers re-read the live panel.
let renderedReadinessSignature = null;
function renderReadiness() {
  const container = $("#readiness-card");
  const model = selected();
  // The runtime identity is server-wide; a new runtime must reset the compatibility result shown here.
  const signature = JSON.stringify([model || null, model ? gpuFor(model) || null : null, snapshot?.runtime_compatibility_identity ?? null]);
  if (signature === renderedReadinessSignature) return false;
  renderedReadinessSignature = signature;
  container.replaceChildren();
  if (!model) {
    container.className = "readiness-card empty";
    container.innerHTML = "<div class=\"readiness-icon\" aria-hidden=\"true\"></div><div><h3>Select a model to see its launch settings.</h3><p>We will show its configured GPU, context, and memory capacity before you start.</p></div>";
    return true;
  }
  container.className = "readiness-card";
  const gpu = gpuFor(model);
  const heading = document.createElement("div");
  heading.className = "readiness-heading";
  const eyebrow = document.createElement("p");
  eyebrow.className = "eyebrow";
  eyebrow.textContent = "SELECTED MODEL";
  const title = document.createElement("h3");
  title.textContent = displayName(model);
  heading.append(eyebrow, title);

  const metrics = document.createElement("div");
  metrics.className = "readiness-metrics";
  const fit = model.vram_estimate;
  let fitValue = "Unavailable";
  let fitTone = "";
  if (fit && fit.estimated_mb != null) {
    const mb = fit.estimated_mb.toLocaleString();
    if (fit.fit === true && fit.headroom_mb != null) {
      fitValue = `Fits, ${fit.headroom_mb.toLocaleString()} MiB headroom (~${mb} MiB)`;
      fitTone = "ok";
    } else if (fit.fit === false) {
      fitValue = `Does not fit (~${mb} MiB)`;
      fitTone = "warn";
    } else {
      fitValue = `~${mb} MiB · ${fit.detail || "GPU capacity unknown"}`;
    }
  }
  const fileState = readiness(model);
  const supportsLlama = model.engine_capabilities
    ? model.engine_capabilities.supports_llama_settings !== false
    : (!model.engine || model.engine === "llama_cpp");
  const contextValue = !supportsLlama && model.ctx == null
    ? `Managed by ${model.engine_capabilities?.label || model.engine}`
    : fmtCtx(model.ctx);
  const values = [
    ["Model size", model.model_file_mb != null ? `${fmtGiB(model.model_file_mb)} on disk` : "Unavailable"],
    ["GPU capacity", gpu ? `${gpu.name} · ${fmtGiB(gpu.vram_mb)}` : "GPU assignment unavailable"],
    ["Memory fit", fitValue],
  ["Estimate basis", fit?.confidence === "estimated_from_file_size" ? "File size + KV and overhead (approximate)" : fit ? "Model metadata and heuristic overhead (approximate)" : "Unavailable"],
    ["Context", contextValue],
    ["Status", modelStatus(model).label],
  ];
  for (const [label, value] of values) {
    const item = document.createElement("div");
    item.className = "metric";
    const term = document.createElement("span");
    term.textContent = label;
    const detail = document.createElement("strong");
    if (label === "Memory fit" && fitTone) detail.classList.add(`tone-${fitTone}`);
    detail.textContent = value;
    item.append(term, detail);
    metrics.appendChild(item);
  }
  const note = document.createElement("p");
  note.className = "readiness-note";
  note.textContent = model.state === "loading" ? "This model is loading. Chat will wait until it is ready. The first load after installing or updating the runtime compiles GPU kernels, which can take a couple of minutes."
    : model.state === "draining" ? "This model is stopping. A new message will wait for it to finish."
    : model.loaded ? "This model is loaded now."
    : fileState.available === false ? "Fix the file problem before loading this model."
    : fileState.available === true ? "The first message loads this model. File contents and inference have not been checked."
    : "File availability has not been reported. The first message attempts to load this model.";
  container.append(heading, metrics, note);
  if (model.startup_device_warning) {
    container.appendChild(deviceWarningElement(model.startup_device_warning));
  }
  if (model.watchdog_error) {
    const warning = document.createElement("p");
    warning.className = "model-card-file-warning";
    warning.setAttribute("role", "status");
    warning.textContent = model.watchdog_error;
    container.appendChild(warning);
  }
  if (fileState.available === false) {
    const problem = document.createElement("p");
    problem.className = "model-card-file-warning";
    problem.textContent = `${fileState.detail || "Model files are unavailable."} ${model.loaded ? "This model remains loaded; restore the original file(s) before its next load." : "Inspect the path in Advanced details. Restore the original file(s) or scan a replacement."}`;
    container.appendChild(problem);
    const recovery = document.createElement("div");
    recovery.className = "toolbar";
    recovery.append(
      button("Find replacement", "secondary", () => showModelsView("#library-title")),
      button("Scan again", "ghost", scanModels),
    );
    container.appendChild(recovery);
  }
  if (fileState.available !== false) container.appendChild(libraryController.compatibilityControl({ name: model.name }));
  container.appendChild(createDetails(model, gpu));
  return true;
}

function metricRow(label, value, tone) {
  const item = document.createElement("div");
  item.className = "metric";
  const term = document.createElement("span");
  term.textContent = label;
  const detail = document.createElement("strong");
  if (tone) detail.classList.add(`tone-${tone}`);
  detail.textContent = value;
  item.append(term, detail);
  return item;
}

function modelRegistrySummary(models, loadedCount) {
  const known = models.filter((model) => readiness(model).available != null).length;
  const available = models.filter((model) => readiness(model).available === true).length;
  const state = `${models.length} registered · ${loadedCount} loaded`;
  if (!known) return `${state} · file availability unknown`;
  return `${state} · ${available} files available`;
}

function setSystemReadinessAction(container, noteText, action) {
  const area = document.createElement("div");
  area.className = "system-readiness-action";
  const note = document.createElement("p");
  note.textContent = noteText;
  area.appendChild(note);
  if (action) area.appendChild(action);
  container.appendChild(area);
}

// One system-level readiness view over the /admin/status snapshot:
// server reachability, GPU detection, and model file availability,
// with exactly one next action for whatever is blocking first-run.
function renderSystemReadiness() {
  const container = $("#system-readiness");
  if (!container) return;
  container.replaceChildren();
  const models = snapshot?.models || [];
  const gpus = snapshot?.gpus || [];
  const activeGpu = gpus.find((gpu) => gpu.enabled !== false);
  const gpuLabel = activeGpu?.name
    ? `${activeGpu.name} configured`
    : gpus.length
      ? "No GPU enabled"
      : "GPU configuration unavailable";
  const gpuTone = activeGpu?.name ? "ok" : "warn";
  const loaded = models.filter((model) => model.loaded);
  const metrics = document.createElement("div");
  metrics.className = "readiness-metrics";

  if (!models.length && !gpus.length) {
    // Status answered but returned no runtime or registry data.
    container.className = "system-readiness pending";
    metrics.append(
      metricRow("Server", "Running", "ok"),
      metricRow("GPU", "No GPU configured", "warn"),
      metricRow("Models", "None found", "warn"),
    );
    container.appendChild(metrics);
    setSystemReadinessAction(
      container,
      "arc-llama is running, but no GPU is configured. Check GPU settings, then check again.",
      button("Check again", "secondary", () => fetchStatus(true)),
    );
    return;
  }

  if (!models.length) {
    container.className = "system-readiness degraded";
    metrics.append(
      metricRow("Server", "Running", "ok"),
      metricRow("GPU", gpuLabel, gpuTone),
      metricRow("Models", "None found", "warn"),
    );
    container.appendChild(metrics);
    setSystemReadinessAction(
      container,
      "No GGUF models were found in your scan folders. Scan again after adding a model file.",
      button("Scan for models", "secondary", scanModels),
    );
    return;
  }

  if (!loaded.length) {
    const model = selected() || models[0];
    container.className = "system-readiness degraded";
    metrics.append(
      metricRow("Server", "Running", "ok"),
      metricRow("GPU", gpuLabel, gpuTone),
      metricRow("Models", modelRegistrySummary(models, 0), null),
    );
    container.appendChild(metrics);
    const chat = document.createElement("a");
    chat.className = "chat-action";
    chat.href = `/chat?model=${encodeURIComponent(model.name)}`;
    chat.textContent = "Start chatting";
    setSystemReadinessAction(
      container,
      readiness(model).available === false
        ? `${displayName(model)} has a file problem. Inspect the path in Advanced details, restore the original file(s), or scan a replacement.`
        : "The first message loads this model.",
      readiness(model).available === false ? null : chat,
    );
    return;
  }

  container.className = "system-readiness ok";
  metrics.append(
    metricRow("Server", "Running", "ok"),
    metricRow("GPU", gpuLabel, gpuTone),
    metricRow("Models", modelRegistrySummary(models, loaded.length), "ok"),
  );
  container.appendChild(metrics);
  const active = loaded.find((model) => model.name === selectedModel) || loaded[0];
  const chat = document.createElement("a");
  chat.className = "chat-action";
  chat.href = `/chat?model=${encodeURIComponent(active.name)}`;
  chat.textContent = "Open chat";
  setSystemReadinessAction(
    container,
    `${displayName(active)} is loaded.`,
    chat,
  );
}

function renderSystemReadinessOffline() {
  const container = $("#system-readiness");
  if (!container) return;
  container.replaceChildren();
  container.className = "system-readiness blocked";
  const metrics = document.createElement("div");
  metrics.className = "readiness-metrics";
  metrics.append(
    metricRow("Server", "Offline", "error"),
    metricRow("GPU", "Unknown", null),
    metricRow("Models", "Unknown", null),
  );
  container.appendChild(metrics);
  setSystemReadinessAction(
    container,
    "Could not reach Arc Llama. Make sure the server is running, then check again.",
    button("Check again", "secondary", () => fetchStatus(true)),
  );
}

// The coordinator combines status and library jobs without starting any work.
function renderNextStep() {
  const host = $("#next-step");
  if (!host?.dataset) return;
  let title, detail, label, action, href;
  const models = snapshot?.models || [];
  const model = selected();
  const loaded = models.some(item => item.loaded);
  const jobs = [...(libraryJobs || [])].sort((a, b) => (b.started_at || 0) - (a.started_at || 0));
  const active = jobs.find(job => ["queued", "downloading", "registering"].includes(job.status));
  const latest = jobs[0];
  const findModels = () => showModelsView("#library-title");
  if (!statusOnline) {
    title = statusError ? "Reconnect to Arc Llama" : "Checking your setup";
    detail = statusError || "Waiting for server status.";
    if (statusError) { label = "Check again"; action = () => fetchStatus(true); }
  } else if (!snapshot?.gpus?.length && !loaded) {
    title = "Check your GPU setup";
    detail = "No GPU is configured. Run arc-llama doctor to check drivers and permissions, then review System details.";
    label = "Open System details";
    action = () => { location.hash = "system"; updateDashboardView(); };
  } else if (active) {
    title = active.status === "registering" ? "Adding your downloaded model" : "Your model download is in progress";
    const pct = active.bytes_total ? `${Math.min(99, Math.round((active.bytes_done || 0) / active.bytes_total * 100))}%` : "size unknown";
    detail = `${active.repo} · ${active.file?.split("/").pop() || "GGUF"} · ${active.status === "downloading" ? pct : active.status}. You can keep using your existing models.`;
    label = "View download"; action = findModels;
  } else if (latest?.status === "done" && !reviewedDownloads.has(latest.id)) {
    const names = Array.isArray(latest.registered) ? latest.registered : [];
    const exact = names.find(name => models.some(item => item.name === name));
    title = "Review your downloaded model";
    detail = "The download is complete. Review its files and launch settings; memory fit is an estimate, and inference has not been verified.";
    if (exact) { label = `Review ${displayName(models.find(item => item.name === exact))}`; action = () => reviewModel(exact); }
    else if (!names.length) { detail += " Registration details are unavailable; choose the model from your library."; label = "View your models"; action = () => showModelsView("#choose-title"); }
    else { detail += " Registration is not visible yet."; label = "Refresh to review"; action = async () => { await fetchStatus(true); await libraryController.poll({ refreshStatus: false }); }; }
  } else if (!models.length && latest?.status === "error") {
    title = "Your download needs attention";
    detail = "The download did not finish. Retry the same file; technical details and other choices are in the download list.";
    label = "Retry download"; action = event => libraryController.retry(latest, event.currentTarget);
  } else if (!models.length) {
    title = "Get your first model";
    detail = libraryJobsUnavailable ? "Download status is unavailable. Check the library again, or scan for a GGUF already on disk." : "Download a model from Hugging Face, or scan for one already on disk. Downloads are added to your library automatically.";
    label = "Find a model"; action = findModels;
  } else if (model && !canStart(model)) {
    title = "Restore or replace this model's files";
    detail = `${readiness(model).detail || "The model files are unavailable."} Review the path in Advanced details, restore the files, or find a replacement.`;
    label = "Review model files"; action = () => showModelsView("#readiness-title");
  } else if (model) {
    title = `Open chat with ${displayName(model)}`;
    detail = model.loaded ? "This model is loaded." : "Review its files and launch settings. The first message loads the model; estimated memory fit does not verify inference.";
    label = "Open chat"; href = `/chat?model=${encodeURIComponent(model.name)}`;
  } else {
    title = "Choose a model to review";
    detail = "Select a model from your library to review its files and launch settings.";
    label = "Choose a model"; action = () => showModelsView("#choose-title");
  }
  // Preserve the action node (and keyboard focus) when polling changes nothing.
  const signature = JSON.stringify([title, detail, label, href, latest?.id, active?.id, selectedModel]);
  if (host.dataset.signature === signature) return;
  const focused = document.activeElement?.id === "next-step-action";
  host.dataset.signature = signature;
  host.replaceChildren();
  const heading = document.createElement("h2"); heading.id = "next-step-title"; heading.textContent = title;
  const copy = document.createElement("p"); copy.textContent = detail;
  host.append(heading, copy);
  if (label) {
    const node = href ? document.createElement("a") : button(label, "secondary", action);
    node.id = "next-step-action";
    if (href) { node.href = href; node.textContent = label; node.className = "primary-cta"; }
    host.appendChild(node);
    if (focused) node.focus({ preventScroll: true });
  }
}

function renderStart() {
  const link = $("#chat-primary");
  const copy = $("#start-copy");
  const model = selected();
  const reviewSection = $(".readiness-section");
  if (reviewSection) reviewSection.hidden = !model && !$("#model-review-status")?.textContent;
  if (!statusOnline || !model) {
    link.removeAttribute("href");
    link.classList.add("is-disabled");
    link.setAttribute("aria-disabled", "true");
    link.textContent = "Start chatting";
    copy.textContent = statusOnline ? "Select a model to continue." : "Reconnect to the server to continue.";
    return;
  }
  if (canStart(model)) link.href = `/chat?model=${encodeURIComponent(model.name)}`;
  else link.removeAttribute("href");
  link.classList.toggle("is-disabled", !canStart(model));
  link.setAttribute("aria-disabled", String(!canStart(model)));
  link.textContent = `Start chatting with ${displayName(model)}`;
  if (model.loaded) copy.textContent = "This model is loaded.";
  else if (!canStart(model)) copy.textContent = `${readiness(model).detail || "Model files are unavailable."} Inspect the path in Advanced details, restore the original file(s), or scan a replacement.`;
  else copy.textContent = "The first message loads the model.";
}

function updateDashboardView() {
  const dashboard = $(".dashboard");
  if (!dashboard) return;
  const system = location.hash === "#system";
  const discover = location.hash === "#discover" || location.hash === "#bline" || location.hash.startsWith("#library");
  const view = system ? "system" : discover ? "discover" : "models";
  const label = system ? "System" : discover ? "Discover" : "Models";
  window.ArcPaper?.view(view);
  dashboard.dataset.dashboardView = view;
  if (view === "discover") window.ArcDashboard.discoverOpened?.();
  for (const link of document.querySelectorAll("[data-view-link]")) {
    const active = link.dataset.viewLink === view;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  document.title = `${label}: arc-llama`;
  const title = $("#page-title");
  const description = title?.parentElement?.querySelector("p:not(.eyebrow)");
  if (title) title.textContent = label;
  if (description) description.textContent = system
    ? "Server, GPU, plugins, measurements, and frontend integration."
    : discover ? "Find and download models from Hugging Face."
    : "Choose a model from your local library and open chat.";
}

function showModelsView(targetSelector = "#choose-title") {
  const hash = /library/.test(targetSelector) ? targetSelector : "";
  if (location.hash !== hash) history.pushState(null, "", `${location.pathname}${location.search}${hash}`);
  updateDashboardView();
  if (/readiness/.test(targetSelector)) window.ArcPaper?.openModel();
  const target = $(targetSelector);
  if (target) {
    target.scrollIntoView({ behavior: "smooth", block: "start" });
    target.focus({ preventScroll: true });
  }
}

function setReviewMessage(message = "", { focus = false } = {}) {
  const notice = $("#model-review-status");
  if (!notice) return;
  notice.textContent = message;
  notice.hidden = !message;
  const reviewSection = $(".readiness-section");
  if (reviewSection) reviewSection.hidden = !selected() && !message;
  if (message && focus) {
    notice.scrollIntoView({ behavior: "smooth", block: "center" });
    notice.focus({ preventScroll: true });
  }
}

async function reviewModel(modelName) {
  window.ArcPaper?.openModel();
  const refreshed = await fetchStatus(true);
  if (!refreshed) {
    setReviewMessage("Could not refresh the model list. Use Refresh and try reviewing again.", { focus: true });
    return false;
  }
  const model = snapshot?.models?.find((item) => item.name === modelName);
  if (!model) {
    setReviewMessage("This model is no longer registered. Refresh the model list and choose a currently registered model.", { focus: true });
    return false;
  }
  setReviewMessage();
  selectedModel = modelName;
  for (const job of libraryJobs || []) {
    if (job.status === "done" && job.registered?.includes(modelName)) reviewedDownloads.add(job.id);
  }
  sessionStorage.setItem(SELECTED_MODEL_KEY, modelName);
  render();
  showModelsView("#readiness-title");
  return true;
}

const measurementsController = window.ArcDashboard.createMeasurementsController({
  document,
  request: (...args) => fetch(...args),
  authHeaders,
});
function fetchMeasurements() { return measurementsController.poll(); }

const libraryController = window.ArcDashboard.createLibraryController({
  document,
  request: (...args) => fetch(...args),
  authHeaders,
  makeButton: button,
  getDisplayName: displayName,
  formatMb: fmtMb,
  writeMessage: libraryMessage,
  getSnapshot: () => snapshot,
  fetchStatus,
  reviewModel,
  showModelsView,
  onJobsChange: (jobs) => {
    window.ArcPaper?.jobs(jobs);
    libraryJobs = jobs;
    libraryJobsUnavailable = jobs === null;
    renderNextStep();
  },
});
// Opening the page on #discover runs before the token request finishes.
window.ArcDashboard.discoverOpened = () => initAdminToken().then(() => libraryController.loadFeatured());
function pollLibraryJobs(options) { return libraryController.poll(options); }
function loadLibraryDisk() { return libraryController.loadDisk(); }

const pluginsController = window.ArcDashboard.createPluginsController({
  document,
  request: (...args) => fetch(...args),
  authHeaders,
  makeButton: button,
  navigate: (route) => { window.location.href = route; },
});
function fetchPlugins() { return pluginsController.poll(); }
function renderPlugins() { return pluginsController.render(); }

const mcpController = window.ArcDashboard.createMcpController?.({
  document,
  request: (...args) => fetch(...args),
  authHeaders,
  makeButton: button,
});

const harnessPanel = window.ArcHarnesses?.createPanel({
  document,
  request: (url, options = {}) => fetch(url, { ...options, headers: authHeaders(options.headers || {}) }),
  container: $("#harness-list"),
});

const integrationController = window.ArcDashboard.createIntegrationController({
  document,
  request: (...args) => fetch(...args),
  authHeaders,
  browserNavigator: navigator,
});
function openFrontendDialog() { return integrationController.open(); }

const blineController = window.ArcDashboard.createBLineController?.({
  document,
  request: (...args) => fetch(...args),
  authHeaders,
  fetchStatus,
});

const onboardingController = window.ArcDashboard.createOnboardingController?.({
  document, request: (...args) => fetch(...args), authHeaders,
  chooseAnother: () => showModelsView("#library-title"), scanExisting: () => scanModels(), refreshStatus: () => fetchStatus(true),
}) || { update() {} };

function render() {
  window.ArcPaper?.syncModels(snapshot?.models || [], selectedModel, name => { selectedModel = name; sessionStorage.setItem(SELECTED_MODEL_KEY, name); render(); });
  libraryController.invalidateCompatibility();
  const loadedCount = snapshot?.models?.filter((model) => model.loaded).length || 0;
  $("#stop-all").disabled = loadedCount === 0;
  setServerState("online", loadedCount ? `${loadedCount} model${loadedCount === 1 ? "" : "s"} loaded` : "Server ready");
  renderModels();
  if (renderReadiness()) window.ArcPaper?.inspector(selected(), name => paperModelAction("load", name), name => paperModelAction("stop", name));
  renderSystemReadiness();
  renderStart();
  renderNextStep();
  onboardingController.update(snapshot, statusOnline);
  renderPlugins();
}

function modelListFocusTarget() {
  const active = document.activeElement;
  const card = active?.closest?.(".model-card");
  if (!card) return null;
  let control = "card";
  if (active.matches(".choose-button")) control = "review";
  else if (active.matches("details summary")) control = "details";
  else if (active.matches(".advanced-edit")) control = "advanced";
  return { modelName: card.dataset.modelName, control };
}

function restoreModelListFocus(target) {
  if (!target) return;
  const card = [...document.querySelectorAll(".model-card")]
    .find((item) => item.dataset.modelName === target.modelName);
  const node = !card ? null : target.control === "review" ? card.querySelector(".choose-button")
    : target.control === "details" ? card.querySelector("details summary")
      : target.control === "advanced" ? card.querySelector(".advanced-edit") : card;
  node?.focus({ preventScroll: true });
}

function fetchStatus(force = false) {
  if (statusRequest) {
    if (!force) return statusRequest;
    // A mutation/manual refresh gets one fresh read after the older read ends.
    if (!queuedStatusRequest) queuedStatusRequest = statusRequest.then(() => fetchStatus()).finally(() => { queuedStatusRequest = null; });
    return queuedStatusRequest;
  }
  statusRequest = fetchStatusRequest().finally(() => { statusRequest = null; });
  return statusRequest;
}

async function fetchStatusRequest() {
  try {
    const response = await fetch("/admin/status", { headers: authHeaders() });
    if (!response.ok) {
      throw new Error(response.status === 401 ? "Local admin access is unavailable" : `Server returned ${response.status}`);
    }
    snapshot = await response.json();
    blineController?.sync(snapshot.models || []);
    statusOnline = true;
    statusError = "";
    preserveSelection(snapshot.models || []);
    const focusedModelControl = modelListFocusTarget();
    render();
    restoreModelListFocus(focusedModelControl);
    setFooter(`Updated ${new Date().toLocaleTimeString()}`, false, { poll: true });
    return true;
  } catch (error) {
    statusOnline = false;
    statusError = error.message === "Local admin access is unavailable"
      ? "Local admin access is unavailable. Open the dashboard on the server machine and check again."
      : "Could not reach Arc Llama. Check that the server is running, then try again.";
    renderStart();
    renderNextStep();
    setServerState("error", "Could not reach Arc Llama");
    $("#model-list").setAttribute("aria-busy", "false");
    if (!snapshot) {
      renderedModelsSignature = null;
      $("#model-list").innerHTML = "<div class=\"empty-panel error-panel\"><div class=\"empty-icon\" aria-hidden=\"true\">!</div><h3>Could not reach Arc Llama</h3><p>Make sure the server is running, then refresh this page.</p></div>";
    }
    renderSystemReadinessOffline();
    onboardingController.update(snapshot, false);
    setFooter(error.message, true);
    return false;
  }
}

const SCAN_LABEL_IDLE = "Scan for models";
const SCAN_LABEL_BUSY = "Scanning…";

function setScanStatus(text, { busy = false, showProgress = false } = {}) {
  const container = $("#scan-status");
  const progress = $("#scan-progress");
  if (!container) return;
  container.classList.toggle("busy", busy);
  if (text == null) {
    container.hidden = true;
    $("#scan-status-text").textContent = "";
    if (progress) progress.hidden = true;
    return;
  }
  container.hidden = false;
  $("#scan-status-text").textContent = text;
  if (progress) progress.hidden = !showProgress;
}

async function scanModels() {
  if (scanning) return;
  scanning = true;
  // The toolbar button anchors the visible loading state; secondary "scan"
  // buttons in empty/readiness panels re-render on fetchStatus and need no
  // per-instance state beyond the shared status region below.
  const buttonNode = $("#scan");
  buttonNode.disabled = true;
  buttonNode.setAttribute("aria-busy", "true");
  buttonNode.textContent = SCAN_LABEL_BUSY;
  setScanStatus("Scanning your folders for models. This may take a moment.", { busy: true, showProgress: true });
  try {
    const response = await fetch("/admin/scan", { method: "POST", headers: authHeaders() });
    if (!response.ok) {
      const payload = typeof response.json === "function" ? await response.json().catch(() => null) : null;
      const detail = typeof payload?.detail === "string" && payload.detail.trim()
        ? payload.detail.trim()
        : `HTTP ${response.status}`;
      throw new Error(detail);
    }
    const result = await response.json();
    const added = result.added?.length || 0;
    setScanStatus(added ? `Scan finished: found ${result.found}, added ${added} model${added === 1 ? "" : "s"}.` : "Scan finished: no new models found.");
    setFooter(added ? `Found ${result.found}; added ${added} model${added === 1 ? "" : "s"}` : `Found ${result.found}; no new models`);
    await fetchStatus(true);
  } catch (error) {
    setScanStatus(`Scan failed: ${error.message}. Check your scan folders and try again.`, { busy: true });
    setFooter(`${error.message}. Check your scan folders and try again.`, true);
  } finally {
    scanning = false;
    buttonNode.disabled = false;
    buttonNode.removeAttribute("aria-busy");
    buttonNode.textContent = SCAN_LABEL_IDLE;
  }
}

async function stopAll() {
  const loadedCount = snapshot?.models?.filter((model) => model.loaded).length || 0;
  if (!loadedCount || !confirm(`Stop ${loadedCount} loaded model${loadedCount === 1 ? "" : "s"}?`)) return;
  const buttonNode = $("#stop-all");
  buttonNode.disabled = true;
  try {
    const response = await fetch("/admin/stop-all", { method: "POST", headers: authHeaders() });
    if (!response.ok) throw new Error(`Stop failed (${response.status})`);
    setFooter("All models stopped.");
    await fetchStatus(true);
  } catch (error) {
    setFooter(error.message, true);
  } finally {
    buttonNode.disabled = false;
  }
}

// Delete a model from the card. Files inside the models folder are deleted; a model the
// user keeps elsewhere is only taken off the list, and the confirmation says which.
const deletingModels = new Set();
async function deleteModel(model) {
  // A double-click used to open two confirmation dialogs.
  if (deletingModels.has(model.name)) return;
  deletingModels.add(model.name);
  try { await deleteModelOnce(model); } finally { deletingModels.delete(model.name); }
}

async function deleteModelOnce(model) {
  if (model.loaded || ["ready", "loading", "draining"].includes(model.state)) {
    setFooter("Stop the model before deleting it; it is loaded or loading.", true);
    return;
  }
  const label = displayName(model);
  let managed = false;
  let sizeText = "";
  try {
    const disk = await fetch("/admin/library/disk", { headers: authHeaders() });
    if (disk.ok) {
      const row = (await disk.json()).models.find((m) => m.name === model.name);
      managed = !!row?.managed;
      if (row && row.size_mb > 0) sizeText = ` (${fmtMb(row.size_mb)})`;
    }
  } catch (_) { /* fall back to the safer wording: files stay */ }
  const question = managed
    ? `Delete ${label}${sizeText} from this computer?\n\nThe model files are removed and the space is freed. This cannot be undone; you would need to download it again.`
    : `Remove ${label} from your list?\n\nThe file is not in the Arc Llama models folder, so it stays where it is on disk.`;
  if (!confirm(question)) return;
  try {
    const response = await fetch(`/admin/library/models/${encodeURIComponent(model.name)}?delete_files=${managed}`, {
      method: "DELETE", headers: authHeaders(),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error?.message || data.detail || `Delete failed (${response.status})`);
    if (selectedModel === model.name) { selectedModel = null; sessionStorage.removeItem(SELECTED_MODEL_KEY); }
    const failed = data.failed?.length ? ` ${data.failed.length} file(s) could not be deleted.` : "";
    const message = managed ? `Deleted ${label}; freed ${fmtMb(data.freed_mb)}.${failed}` : `Removed ${label} from the list.`;
    setFooter(message, !!failed);
    setReviewMessage(message);
  } catch (error) {
    setFooter(error.message, true);
    setReviewMessage(error.message);
  } finally {
    await fetchStatus(true);
  }
}

async function paperModelAction(action, name) {
  const buttons = document.querySelectorAll("#paper-model-actions button");
  buttons.forEach(button => { button.disabled = true; });
  try {
    const response = await fetch(`/admin/${action}/${encodeURIComponent(name)}`, { method: "POST", headers: authHeaders() });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error?.message || data.detail || `Model ${action} failed (${response.status})`);
    }
    setFooter(action === "load" ? "Model loaded." : "Model stopped.");
  } catch (error) { setFooter(error.message, true); setReviewMessage(error.message); }
  finally { await fetchStatus(true); }
}

// Plugin catalog and frontend integration guidance use focused controllers.

// Frontend connection guidance is owned by its focused controller.

// Timers wait for their request to finish; hidden tabs use a quieter cadence.
let statusTimer = null;
let statusPolling = false;
function scheduleStatusPoll() {
  clearTimeout(statusTimer);
  if (!statusPolling) return;
  statusTimer = setTimeout(async () => { await fetchStatus(); scheduleStatusPoll(); }, document.hidden ? 30000 : 5000);
}
function startStatusPolling() {
  if (statusPolling) return;
  statusPolling = true;
  document.addEventListener("visibilitychange", async () => {
    clearTimeout(statusTimer);
    if (!document.hidden) await fetchStatus();
    scheduleStatusPoll();
  });
  scheduleStatusPoll();
}

async function fetchNetworkInfo() {
  const list = $("#network-addresses");
  const hint = $("#network-hint");
  const refresh = $("#network-refresh");
  if (!list || !hint) return;
  if (refresh) refresh.disabled = true;
  list.replaceChildren();
  try {
    const response = await fetch("/admin/network", { headers: authHeaders() });
    if (!response.ok) throw new Error("Local addresses unavailable");
    const data = await response.json();
    hint.textContent = data.hint || "Run arc-llama serve --lan to enable phone access.";
    if (!data.enabled) return;
    for (const item of data.addresses || []) {
      const url = new URL(item.url);
      if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash || url.pathname !== "/chat") continue;
      const card = document.createElement("div");
      card.className = "network-address";
      const label = document.createElement("strong");
      label.textContent = item.kind === "tailscale" ? "Tailscale" : "LAN";
      const link = document.createElement("a");
      link.href = url.href;
      link.textContent = url.href;
      const code = document.createElement("div");
      code.className = "network-qr";
      // The key rides in the fragment, which browsers never send to the server.
      const scan = new URL(url.href);
      if (typeof data.login_key === "string" && data.login_key) scan.hash = `key=${encodeURIComponent(data.login_key)}`;
      const qr = window.qrcode(0, "M");
      qr.addData(scan.href, "Byte");
      qr.make();
      code.innerHTML = qr.createSvgTag({ cellSize: 4, margin: 16, scalable: true });
      code.firstElementChild?.setAttribute("aria-label", `QR code for ${url.href}`);
      card.append(label, link, code);
      list.appendChild(card);
    }
  } catch (_) {
    hint.textContent = "Could not read local addresses. Run arc-llama serve --lan, then refresh addresses.";
  } finally {
    if (refresh) refresh.disabled = false;
  }
}

// Dashboard event binding and bootstrap.
integrationController.bind();
$("#network-refresh")?.addEventListener("click", fetchNetworkInfo);

// Dashboard views; ordinary modified/middle clicks retain native link behavior.
for (const link of document.querySelectorAll("[data-view-link]")) {
  link.addEventListener("click", (event) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const hash = link.dataset.viewLink === "models" ? "" : `#${link.dataset.viewLink}`;
    if (location.hash !== hash) history.pushState(null, "", hash || "/");
    updateDashboardView();
    window.scrollTo(0, 0);
  });
}
window.addEventListener("popstate", updateDashboardView);
window.addEventListener("hashchange", updateDashboardView);
updateDashboardView();

$("#refresh").addEventListener("click", () => fetchStatus(true));
$("#scan").addEventListener("click", scanModels);
$("#stop-all").addEventListener("click", stopAll);
$("#theme-toggle").addEventListener("click", () => { const next = document.documentElement.dataset.theme === "light" ? "dark" : "light"; localStorage.setItem(THEME_KEY, next); applyTheme(next); });

(async () => {
  bindRuntimeControls();
  blineController?.bind();
  libraryController.bind();
  await initAdminToken();
  void loadUpdateNotice();
  setInterval(loadUpdateNotice, 24 * 60 * 60 * 1000);
  void loadRuntimeHistory();
  void blineController?.start();
  void fetchNetworkInfo();
  await fetchStatus(true);
  await pluginsController.start();
  pluginsController.bind();
  void mcpController?.start();
  harnessPanel?.refresh();
  await fetchMeasurements();
  libraryController.start();
  measurementsController.start();
  startStatusPolling();
})();
