const $ = (sel) => document.querySelector(sel);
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
// Side panels open beneath the header so its history/settings buttons stay reachable.
(() => {
  const header = $("header");
  if (!header) return;
  const publish = () => document.documentElement?.style?.setProperty?.("--header-h", `${header.offsetHeight}px`);
  publish();
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(publish).observe(header);
})();
const chatLog = $("#chat-log");
const replyAnnouncement = $("#reply-announcement");
const emptyState = $("#empty-state");
const modelSelect = $("#model-select");
const modelStatus = $("#model-status");
const statusText = $("#status-text");
const connectionBanner = $("#connection-banner");
const modelChangeNotice = $("#model-change-notice");
const input = $("#message-input");
const thinkControl = $("#think-control");
const thinkToggle = $("#think-toggle");
const thinkLabel = $("#think-label");
let thinkingEnabled = true;
let savingThinking = false;
const sendButton = $("#send-button");
const inputWrap = $("#input-wrap");
const commandPalette = $("#command-palette");
const attachButton = $("#attach-button");
const pdfInput = $("#pdf-input");
const attachmentStrip = $("#attachment-strip");
const pluginTools = $("#plugin-tools");
const pluginToolsToggle = $("#plugin-tools-toggle");
const pluginToolsMenu = $("#plugin-tools-menu");
const pluginToolsCount = $("#plugin-tools-count");
const visionModeChip = $("#vision-mode-chip");

function setPluginToolsOpen(open) {
  if (!pluginToolsMenu || !pluginToolsToggle) return;
  pluginToolsMenu.hidden = !open;
  pluginToolsToggle.setAttribute("aria-expanded", String(open));
  pluginTools.classList.toggle("open", open);
}

pluginToolsToggle?.addEventListener("click", () => {
  setPluginToolsOpen(pluginToolsMenu.hidden);
});
document.addEventListener("click", (event) => {
  if (pluginTools && !pluginTools.contains(event.target)) setPluginToolsOpen(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    setPluginToolsOpen(false);
    // Escape also closes the settings panel, so keyboard users can leave
    // every overlay without reaching for the mouse.
    if (settingsPanel && settingsPanel.classList.contains("open")) {
      settingsPanel.classList.remove("open");
      settingsToggle?.focus();
    }
    if (historyPanel && historyPanel.classList.contains("open")) {
      historyPanel.classList.remove("open");
    }
    if (activeComposerAction && !generatingImage && document.activeElement === input) setComposerAction(null);
  }
});

let models = [];
let selectedModel = null;
let loadingModel = null;
let generating = false;
let sendingMessage = false;
let statusPoller = null;
let adminToken = null;
let modelsLoadedOnce = false;
let lastStatusModelsKey = null;
let consecutivePollFailures = 0;
let serverUnreachable = false;
let statusPollInFlight = false;
let appliedModelFromLink = false;
let appliedSettingsFromLink = false;
const POLL_TIMEOUT_MS = 10000;
const MIN_VISION_LOADER_MS = 850;

// The user-selected image-generation tool. When set, the main composer is in
// "image mode": typed text is the image prompt and pressing Enter submits it
// to the plugin's generation endpoint instead of the chat model.
let activeComposerAction = null;
let generatingImage = false;

function setComposerAction(action) {
  activeComposerAction = action;
  if (!action) {
    inputWrap.classList.remove("vision-mode");
    input.dataset.imageMode = "false";
    input.placeholder = "Message arc-llama…";
    input.setAttribute("aria-label", "Message arc-llama");
    if (visionModeChip) visionModeChip.hidden = true;
    attachButton.disabled = false;
    if (typeof syncAttachButton === "function") syncAttachButton();
    return;
  }
  const mode = action.composer?.mode || "text";
  inputWrap.classList.toggle("vision-mode", mode === "text");
  input.dataset.composerMode = mode;
  input.dataset.imageMode = String(mode === "text" && action.composer?.result === "image");
  input.placeholder = action.composer?.placeholder || (mode === "attachments"
    ? `Add files for ${action.label || "this tool"}…`
    : `Enter a prompt for ${action.label || "this tool"}…`);
  input.setAttribute("aria-label", mode === "attachments" ? "Tool input and attachments" : "Tool prompt");
  if (visionModeChip) {
    visionModeChip.hidden = false;
    visionModeChip.setAttribute("aria-live", "polite");
    const label = visionModeChip.querySelector("#vision-mode-label");
    if (label) label.textContent = action.label ? `${action.label} mode` : "Tool mode";
  }
  // Attachments are chat-context extras; they have no meaning for prompts
  // sent to the diffusion companion, so park them while the mode is on.
  clearAttachments();
  attachButton.disabled = mode !== "attachments";
  hideCommandPalette();
  setPluginToolsOpen(false);
  input.focus();
}

function isComposerActionActive() {
  return activeComposerAction !== null && !generating;
}

const visionModeChipCancel = $("#vision-mode-chip-cancel");
if (visionModeChipCancel) {
  visionModeChipCancel.addEventListener("click", () => setComposerAction(null));
}

function selectComposerAction(action) {
  if (chatBusy()) return;
  // Toggle behavior: picking the same tool twice turns image mode off.
  if (activeComposerAction && activeComposerAction.id === action.id) {
    setComposerAction(null);
    return;
  }
  setComposerAction(action);
}

async function sendComposerAction() {
  const action = activeComposerAction;
  const prompt = input.value.trim();
  if (!action || chatBusy()) return;
  if (hasProcessingAttachments()) {
    showError("Please wait for attachments to finish processing.");
    return;
  }
  if (hasFailedAttachments()) {
    showError(failedAttachmentsNotice());
    return;
  }
  if (!prompt && !hasReadyAttachments()) return;
  if (!action.route) {
    showError("Selected tool has no route.");
    setComposerAction(null);
    return;
  }

  const attachmentText = buildAttachmentText();
  const payload = { prompt };
  if (attachmentText) payload.attachments = attachmentText;
  clearAttachments();
  input.value = "";
  input.style.height = "auto";
  createMessage("user", prompt || "Attached input");
  hideCommandPalette();

  generatingImage = true;
  refreshCompactionControls();
  sendButton.disabled = true;
  inputWrap.classList.add("generating");

  const wrapper = document.createElement("div");
  wrapper.className = "message assistant vision-generation";
  wrapper.setAttribute("role", "status");
  wrapper.setAttribute("aria-live", "polite");
  wrapper.innerHTML = `<div class="vision-loader" aria-label="Running ${escapeHtml(action.label || "tool")}"><div class="vision-loader-glow"></div><div class="vision-loader-core"></div><span>${escapeHtml(action.label || "Tool")} is working…</span></div>`;
  chatLog.appendChild(wrapper); chatLog.scrollTop = chatLog.scrollHeight;
  const loaderStartedAt = performance.now();
  try {
    const responsePromise = fetch(action.route, {method: action.method || "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
    const response = await responsePromise;
    const data = await response.json();
    const remaining = MIN_VISION_LOADER_MS - (performance.now() - loaderStartedAt);
    if (remaining > 0) await new Promise((resolve) => setTimeout(resolve, remaining));
    if (!response.ok) throw new Error(data.detail || "Tool action failed");
    const resultType = action.composer?.result || "image";
    if (resultType === "image") {
      const image = data.data?.[0]?.b64_json;
      if (!image) throw new Error("Tool returned no image");
      wrapper.className = "message assistant vision-generation complete";
      wrapper.replaceChildren();
      const img = document.createElement("img"); img.src = `data:image/png;base64,${image}`; img.alt = prompt; img.style.maxWidth = "100%"; wrapper.appendChild(img);
    } else {
      wrapper.className = "message assistant tool-generation complete";
      wrapper.textContent = data.output || data.text || data.message || JSON.stringify(data);
    }
    chatLog.appendChild(wrapper); chatLog.scrollTop = chatLog.scrollHeight;
    setComposerAction(null);
  } catch (error) {
    wrapper.className = "message assistant vision-generation failed";
    wrapper.innerHTML = `<div class="vision-generation-error"><strong>Tool action failed</strong><span>${escapeHtml(error.message)}</span></div>`;
    setComposerAction(null);
  }
  finally {
    generatingImage = false;
    refreshCompactionControls();
    sendButton.disabled = false;
    inputWrap.classList.remove("generating");
    input.focus();
  }
}

async function loadPluginActions() {
  const host = $("#plugin-actions");
  if (!host) return;
  try {
    const r = await fetch("/admin/ui/layout", {headers: authHeaders()});
    if (!r.ok) return;
    const data = await r.json();
    const ids = [...(data.layout?.chat || []), ...(data.layout?.plugins || []), ...(data.layout?.toolbar || [])];
    const hidden = new Set(data.hidden || []);
    host.replaceChildren();
    let visibleCount = 0;
    for (const action of data.actions || []) {
      if (!ids.includes(action.id) || hidden.has(action.id)) continue;
      visibleCount += 1;
      const button = document.createElement("button");
      button.type = "button"; button.className = "plugin-action-button"; button.setAttribute("role", "menuitem");
      const icon = document.createElement("img");
      icon.className = "plugin-action-icon";
      icon.src = action.icon === "image" ? "/assets/arc-llama-vision.png?v=ui-0.21" : "/assets/arc-llama-tools.png?v=ui-0.21";
      icon.alt = ""; icon.setAttribute("aria-hidden", "true");
      const copy = document.createElement("span"); copy.className = "plugin-action-copy";
      const label = document.createElement("strong"); label.textContent = action.label || action.id;
      const detail = document.createElement("small"); detail.textContent = action.description || "Plugin action";
      copy.append(label, detail); button.append(icon, copy);
      button.addEventListener("click", () => {
        setPluginToolsOpen(false);
        if (action.composer?.mode) selectComposerAction(action);
        else if (action.route) window.location.href = action.route;
      });
      host.appendChild(button);
    }
    if (pluginToolsCount) pluginToolsCount.textContent = String(visibleCount);
    if (pluginToolsToggle) pluginToolsToggle.disabled = visibleCount === 0;
    if (!visibleCount) setPluginToolsOpen(false);
  } catch (_) { /* plugin actions are optional */ }
}

async function initAdminToken() {
  try {
    const r = await fetch("/admin/session-token");
    if (r.ok) {
      const data = await r.json();
      adminToken = data.admin_token || null;
    }
  } catch (e) {
    // Non-loopback deployment or offline -- admin calls will 401/403 until
    // the user supplies a token some other way.
  }
}

function authHeaders(extra = {}) {
  return adminToken ? { ...extra, Authorization: `Bearer ${adminToken}` } : extra;
}

// Remote (LAN) browsers cannot fetch the admin token, so the inference API
// needs an API key there. Same-origin /v1 and /api calls get the admin token
// or the stored key automatically; a 401 asks for a key once and retries.
const API_KEY_STORAGE = "arc-llama-api-key";
function storedApiKey() {
  try { return localStorage.getItem(API_KEY_STORAGE) || null; } catch (_) { return null; }
}
function rememberApiKey(key) {
  try { if (key) localStorage.setItem(API_KEY_STORAGE, key); else localStorage.removeItem(API_KEY_STORAGE); } catch (_) {}
}
// A scanned System tab QR opens /chat#key=...; keep the key, clear the address bar.
function takeKeyFromLink() {
  const key = new URLSearchParams(location.hash.slice(1)).get("key");
  if (!key) return;
  rememberApiKey(key.trim());
  try { history.replaceState(null, "", location.pathname + location.search); } catch (_) {}
}
function isClientApiPath(input) {
  const url = typeof input === "string" ? input : (input && input.url) || "";
  return url.startsWith("/v1/") || url.startsWith("/api/");
}
function withClientAuth(init = {}, credential = adminToken || storedApiKey()) {
  const headers = new Headers(init.headers || {});
  if (credential && !headers.has("Authorization")) headers.set("Authorization", `Bearer ${credential}`);
  return { ...init, headers };
}
// A small modal; the UI never uses blocking browser dialogs.
function askForApiKey() {
  return new Promise((resolve) => {
    const dialog = document.createElement("dialog");
    dialog.className = "api-key-dialog";
    const form = document.createElement("form");
    form.method = "dialog";
    const label = document.createElement("label");
    label.textContent = "This server needs an API key for remote access.";
    const field = document.createElement("input");
    field.type = "password";
    field.autocomplete = "off";
    field.placeholder = "arc_...";
    label.appendChild(field);
    const save = document.createElement("button");
    save.type = "submit";
    save.value = "save";
    save.textContent = "Use key";
    const cancel = document.createElement("button");
    cancel.type = "submit";
    cancel.value = "cancel";
    cancel.className = "ghost";
    cancel.textContent = "Cancel";
    form.append(label, save, cancel);
    dialog.appendChild(form);
    document.body.appendChild(dialog);
    dialog.addEventListener("close", () => {
      const value = dialog.returnValue === "save" ? field.value.trim() : "";
      dialog.remove();
      resolve(value || null);
    });
    dialog.showModal();
    field.focus();
  });
}

// Called once from init(): wraps fetch so every existing /v1 call site gets
// credentials without being rewritten.
function installClientAuth() {
  const nativeFetch = window.fetch.bind(window);
  let pendingKey = null;
  let canceled = false;
  let promptGen = 0;
  let lastPromptKey = null;
  window.fetch = async (input, init = {}) => {
    if (!isClientApiPath(input)) return nativeFetch(input, init);
    const startGen = promptGen;
    const usedKey = storedApiKey();
    const response = await nativeFetch(input, withClientAuth(init));
    if (response.status !== 401 || adminToken) return response;
    let key;
    if (promptGen !== startGen) {
      key = lastPromptKey;
      if (!key) return response;
    } else {
      key = storedApiKey();
      if (!key || key === usedKey) {
        if (!pendingKey) {
          if (canceled) return response;
          pendingKey = askForApiKey()
            .then((value) => {
              const trimmed = value ? value.trim() : null;
              lastPromptKey = trimmed;
              promptGen += 1;
              if (trimmed) rememberApiKey(trimmed);
              else canceled = true;
              return trimmed;
            })
            .finally(() => { pendingKey = null; });
        }
        key = await pendingKey;
        if (!key) return response;
      }
    }
    const retry = await nativeFetch(input, withClientAuth(init, key));
    if (retry.status === 401) {
      if (storedApiKey() === key) rememberApiKey(null);
    } else {
      historyComponent.askServerAgain(); // it may be the admin token, which opens saved chats
    }
    return retry;
  };
}
let lastUsage = null;
let lastExactTps = null;
let streamFirstTokenAt = null;
let streamLastTokenAt = null;
const conversation = [];
let compactionState = null;
let compacting = false;
let compactAbort = null;
const compactor = window.ArcChat.compaction;
function effectiveConversation(entries = conversation) { return compactor.effective(entries, compactionState); }
function chatBusy() { return generating || sendingMessage || generatingImage || compacting || savingThinking; }
function allowChatChange() {
  restoreQueuedMessage();
  if (!chatBusy()) return true;
  showError("Finish or stop the current request before changing chats or models.");
  return false;
}
// Abort handle for the generation in flight; the send button stops it.
let activeAbort = null;
// Messages typed while a reply streams, sent in order after each reply.
let queuedMessages = [];

function renderQueuedMessage() {
  const count = queuedMessages.length;
  $("#queued-message").hidden = !count;
  $("#queued-message-text").textContent = !count ? "" : count === 1 ? `Queued: ${queuedMessages[0].text}` : `Queued (${count}): ${queuedMessages.map(m => m.text).join(" · ")}`;
  $("#queued-message-remove").textContent = count > 1 ? "Remove all" : "Remove";
  $("#queued-message-remove").setAttribute("aria-label", count > 1 ? "Remove queued messages" : "Remove queued message");
  if (generating && activeAbort) setStopMode(true);
}

// Put queued text back in the composer, oldest first, so nothing typed is lost.
function restoreQueuedMessage(messages = queuedMessages) {
  const list = Array.isArray(messages) ? messages : [messages];
  if (!list.length) return;
  const restored = new Set(list);
  queuedMessages = queuedMessages.filter(m => !restored.has(m));
  const text = list.map(m => m.text).join("\n\n");
  input.value = input.value && input.value !== text ? `${text}\n\n${input.value}` : text;
  renderQueuedMessage();
  input.dispatchEvent(new Event("input"));
}

function queueMessage() {
  const text = input.value.trim();
  if (!text) return;
  if (getAttachments().length) {
    showError("Queue text only. Send attachments after the current reply.");
    return;
  }
  queuedMessages.push({ text, chatId: currentChatId, model: selectedModel });
  input.value = "";
  input.dispatchEvent(new Event("input"));
  renderQueuedMessage();
}
// DOM of the latest exchange, for Regenerate / Edit.
let lastUserDiv = null;
let lastAssistantDiv = null;
// Measured prompt size from the last reply: {tokens, length}. Context
// estimates start from it and only approximate what was added since.
let budgetBase = null;
const PRESETS_KEY = "arc-llama-presets";

const ctxMeter   = $("#ctx-meter");
const ctxBarFill = $("#ctx-bar-fill");
const ctxLabelL  = $("#ctx-label-left");
const ctxLabelTps = $("#ctx-label-tps");
const ctxLabelR  = $("#ctx-label-right");
const settingsToggle = $("#settings-toggle");
const settingsPanel  = $("#settings-panel");
const sModelName     = $("#s-model-name");
const sFields        = $("#s-fields");
const sFeedback      = $("#s-feedback");

const historyToggle  = $("#history-toggle");
const historyPanel   = $("#history-panel");
const hNew           = $("#h-new");
const hList          = $("#h-list");
const hExport        = $("#h-export");
const hImport        = $("#h-import");
const hImportInput   = $("#h-import-input");
const hFolder        = $("#h-folder");
const hNewFolder     = $("#h-new-folder");

let currentChatId = null;
let currentChatVersion = null;
const ACTIVE_CHAT_KEY = "arc-llama-active-chat";
const PARTIAL_SAVE_FIRST_MS = 1000;
const PARTIAL_SAVE_INTERVAL_MS = 2000;

function rememberActiveChat(id) {
  try {
    if (id) sessionStorage.setItem(ACTIVE_CHAT_KEY, id);
    else sessionStorage.removeItem(ACTIVE_CHAT_KEY);
  } catch (_) {}
}

function storedActiveChat() {
  try { return sessionStorage.getItem(ACTIVE_CHAT_KEY) || null; } catch (_) { return null; }
}

function setCurrentChatId(id) {
  currentChatId = id || null;
  rememberActiveChat(currentChatId);
}

const renderingComponent = window.ArcChat.createRendering({
  chatLog,
  emptyState,
  autoScroll,
  shouldAutoScroll,
});
const {
  attachCopyButtons,
  createMessage,
  escapeHtml,
  parseThinking,
  createThinkingParser,
  renderMarkdown,
  renderThinking,
  showError,
  appendChunk,
} = renderingComponent;

const attachmentsComponent = window.ArcChat.createAttachments({
  attachmentStrip,
  attachButton,
  pdfInput,
  inputWrap,
  input,
  authHeaders,
  request: (...args) => fetch(...args),
  escapeHtml,
  modelCanSeeImages,
  imageUnsupportedMessage,
  refreshBudget,
  get selectedModel() { return selectedModel; },
});
const {
  addAttachment,
  buildAttachmentText,
  clearAttachments,
  hasProcessingAttachments,
  hasReadyAttachments,
  hasFailedAttachments,
  getFailedAttachments,
  isImageFile,
  isPdfFile,
  isTextFile,
  processAttachment,
  removeAttachment,
  renderAttachments,
  getItems: getAttachments,
} = attachmentsComponent;

function failedAttachmentsNotice() {
  const failed = getFailedAttachments();
  if (failed.length === 1) {
    return `Remove ${failed[0].file.name} before sending (${failed[0].error}).`;
  }
  return `Remove ${failed.length} unread attachments before sending.`;
}

const settingsComponent = window.ArcChat.createSettings({
  $,
  authHeaders,
  fetchStatus,
  request: (...args) => fetch(...args),
  storage: { getItem: (...args) => localStorage.getItem(...args), setItem: (...args) => localStorage.setItem(...args) },
  refreshBudget,
  invalidateStatusPoll: () => { statusPollEpoch++; },
  syncAttachButton,
  sFeedback,
  sFields,
  sModelName,
  settingsToggle,
  settingsPanel,
  get models() { return models; },
  get budgetBase() { return budgetBase; },
  set budgetBase(value) { budgetBase = value; },
  get selectedModel() { return selectedModel; },
});
const {
  applySettings,
  loadPresets,
  presetFor,
  renderPresetPanel,
  renderSettingsPanel,
  savePreset,
  vramFitText,
} = settingsComponent;

const workComponent = window.ArcChat.createWork({
  getModelState: id => models.find(m => m.id === id)?.state,
  getContextLimit: id => { const model = models.find(m => m.id === id); return model?.usableCtx || model?.ctx || null; },
  // Work's harness installer calls /admin, which the /v1 fetch wrapper skips.
  request: (url, options = {}) => fetch(url, { ...options, headers: authHeaders(options.headers || {}) }),
  renderMarkdown,
  storage: { getItem: (...args) => localStorage.getItem(...args), setItem: (...args) => localStorage.setItem(...args) },
});

const historyComponent = window.ArcChat.createHistory({
  get thinkingEnabled() { return thinkingEnabled; },
  set thinkingEnabled(value) { setThinkingEnabled(value); },
  allowChatChange,
  refreshBudget,
  get compactionState() { return compactionState; },
  set compactionState(value) { compactionState = value; refreshCompactionControls(); },
  request: (...args) => fetch(...args),
  storage: { getItem: (...args) => localStorage.getItem(...args), setItem: (...args) => localStorage.setItem(...args) },
  autoScroll,
  chatLog,
  conversation,
  createMessage,
  emptyState,
  estimateTokens,
  escapeHtml,
  hFolder,
  hImportInput,
  hList,
  hNew,
  hNewFolder,
  hExport,
  hImport,
  historyPanel,
  historyToggle,
  input,
  parseStructuredFailure,
  renderMarkdown,
  renderThinking,
  renderUserImages,
  renderResponseStatus,
  shouldAutoScroll,
  showError,
  showLoadChatError,
  updateCtxMeter,
  updatePickerStatus,
  get budgetBase() { return budgetBase; },
  set budgetBase(value) { budgetBase = value; },
  get currentChatId() { return currentChatId; },
  set currentChatId(value) { setCurrentChatId(value); },
  get currentChatVersion() { return currentChatVersion; },
  set currentChatVersion(value) { currentChatVersion = value; },
  get lastAssistantDiv() { return lastAssistantDiv; },
  set lastAssistantDiv(value) { lastAssistantDiv = value; },
  get lastUserDiv() { return lastUserDiv; },
  set lastUserDiv(value) { lastUserDiv = value; },
  get loadingModel() { return loadingModel; },
  set loadingModel(value) { loadingModel = value; },
  modelSelect,
  get models() { return models; },
  get selectedModel() { return selectedModel; },
  set selectedModel(value) { selectedModel = value; },
  newChat,
});
const {
  apiRequest,
  buildMoveSelect,
  createFolder,
  deleteChat,
  ensureServerChat,
  exportChats,
  fetchServerChat,
  formatRelativeTime,
  generateId,
  importChatsFromFile,
  loadChat,
  loadFolders,
  loadChats,
  moveChat,
  populateFolderSelects,
  renderHistoryPanel,
  saveChats,
  serverAppendMessages,
  serverChatToLocal,
  syncChatsFromServer,
  truncateTitle,
  getChats,
  getCurrentFolder,
} = historyComponent;


function openSettingsFromLink() {
  if (appliedSettingsFromLink) return;
  appliedSettingsFromLink = true;
  if (new URLSearchParams(window.location.search).get("settings") !== "1") return;
  settingsPanel.classList.add("open");
  settingsToggle.classList.add("open");
  renderSettingsPanel();
}

function validChatVersion(value) {
  return Number.isInteger(value) && value >= 1 ? value : null;
}

function serializeChatMessage(m) {
  return {
    role: m.role,
    content: m.content,
    ...(m.images?.length ? { images: m.images } : {}),
    ...(m.thinking ? { thinking: m.thinking } : {}),
    ...(m.status ? { status: m.status } : {}),
  };
}

function showLoadChatError(title, reason, onRetry) {
  for (const old of chatLog.querySelectorAll(".chat-load-error")) old.remove();
  const { div, content } = createMessage("error", "");
  div.classList.add("error-card", "chat-load-error");
  div.querySelector(".role").textContent = "Error";
  const label = title ? ` "${title}"` : "";
  content.textContent = `Could not open chat${label}: ${reason}. Your saved chat was not changed.`;
  const meta = document.createElement("div");
  meta.className = "load-failure-meta";
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "load-failure-retry";
  retry.textContent = "Retry";
  retry.addEventListener("click", async () => {
    div.remove();
    await onRetry();
  });
  meta.appendChild(retry);
  content.appendChild(meta);
}

function showChatConflictCard({ actionLabel, retryLabel, onRetry }) {
  for (const old of chatLog.querySelectorAll(".chat-conflict-card")) old.remove();
  const { div, content } = createMessage("error", "");
  div.classList.add("error-card", "chat-conflict-card");
  div.querySelector(".role").textContent = "Chat updated";
  content.textContent = `This chat was updated in another tab, so ${actionLabel} was not applied. The latest messages are shown above.`;
  const meta = document.createElement("div");
  meta.className = "load-failure-meta";
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "load-failure-retry";
  retry.textContent = retryLabel;
  retry.addEventListener("click", async () => {
    div.remove();
    await onRetry();
  });
  const keep = document.createElement("button");
  keep.type = "button";
  keep.className = "load-failure-details-toggle";
  keep.textContent = "Keep newer chat";
  keep.addEventListener("click", () => div.remove());
  meta.append(retry, keep);
  content.appendChild(meta);
}

function renderChatMessageEntry(m) {
  if (m.role === "assistant") {
    const rendered = createMessage("assistant", m.content || "");
    if (m.thinking) renderThinking(rendered.div, m.thinking);
    renderResponseStatus(rendered.div, m.status);
    if (m.content) renderMarkdown(rendered.content, m.content);
    return rendered;
  }
  const rendered = createMessage(m.role, m.content || "");
  renderUserImages(rendered.div, m.images);
  return rendered;
}

function applyServerChatSnapshot(serverChat, { renderActions = true } = {}) {
  const chats = loadChats();
  const idx = chats.findIndex(c => c.id === serverChat.id);
  const existing = idx >= 0 ? chats[idx] : null;
  const local = serverChatToLocal(serverChat, existing?.model || selectedModel);
  if (idx >= 0) {
    const merged = { ...existing, ...local };
    delete merged.onlyHere;
    chats[idx] = merged;
  } else {
    chats.unshift(local);
  }
  chats.sort((a, b) => b.updatedAt - a.updatedAt);
  saveChats(chats);

  conversation.length = 0;
  conversation.push(...local.messages);
  setCurrentChatId(local.id);
  currentChatVersion = validChatVersion(local.version);
  compactionState = local.compaction || null;
  refreshCompactionControls();
  setThinkingEnabled(local.thinking_enabled !== false);
  budgetBase = null;
  lastUserDiv = null;
  lastAssistantDiv = null;
  chatLog.innerHTML = "";
  if (conversation.length === 0) {
    chatLog.appendChild(emptyState);
    emptyState.style.display = "";
  } else {
    for (const m of conversation) {
      const { div } = renderChatMessageEntry(m);
      if (m.role === "user") lastUserDiv = div;
      else if (m.role === "assistant") lastAssistantDiv = div;
    }
  }
  if (renderActions) renderTurnActions();
  const m = models.find(x => x.id === selectedModel);
  updateCtxMeter(estimateTokens(), m?.ctx || 131072);
  refreshBudget();
}

function isDefaultChatTitle(title) {
  const trimmed = String(title || "").trim();
  return !trimmed || trimmed === "New chat" || trimmed === "Untitled chat";
}

async function saveCurrentChat({ strict = false, state = compactionState, messagesOverride = null } = {}) {
  if (conversation.length === 0 && !currentChatId) return { ok: false, conflict: false };
  const firstUser = conversation.find(m => m.role === "user");
  const savedTitle = loadChats().find(c => c.id === currentChatId)?.title;
  const title = (!isDefaultChatTitle(savedTitle) ? savedTitle : null)
    || truncateTitle(firstUser ? firstUser.content : "New chat");
  const now = Date.now();
  if (!currentChatId) {
    await ensureServerChat(title, getCurrentFolder());
  }

  const serializedMessages = messagesOverride || conversation.map(serializeChatMessage);
  const chatDoc = {
    id: currentChatId,
    title,
    ...(selectedModel ? { model: selectedModel } : {}),
    messages: serializedMessages,
    compaction: state,
    thinking_enabled: thinkingEnabled,
    createdAt: now,
    updatedAt: now,
  };
  const body = {
    title,
    messages: serializedMessages,
    compaction: state,
    thinking_enabled: thinkingEnabled,
    ...(selectedModel ? { model: selectedModel } : {}),
    ...(validChatVersion(currentChatVersion) ? { expected_version: currentChatVersion } : {}),
  };

  let result = { ok: false, conflict: false };
  // Server is the source of truth; persist the full chat there first.
  try {
    const saved = await apiRequest(`/v1/chats/${encodeURIComponent(currentChatId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (strict && (state
      ? saved.compaction?.boundary !== state.boundary || saved.compaction?.summary !== state.summary
      : saved.compaction !== null)) {
      throw new Error("The server did not confirm the saved compaction. Restart Arc Llama to load the updated chat support, then retry.");
    }
    const savedVersion = validChatVersion(saved?.version);
    if (savedVersion) {
      currentChatVersion = Math.max(validChatVersion(currentChatVersion) || 0, savedVersion);
      chatDoc.version = currentChatVersion;
    }
    result = { ok: true, saved };
  } catch (e) {
    if (e.status === 409 && e.data?.code === "chat_conflict") {
      if (strict) throw e;
      return { ok: false, conflict: true, serverChat: e.data.chat || null, error: e };
    }
    if (strict) throw e;
    console.warn("Could not save chat to server:", e.message);
    result = { ok: false, conflict: false, error: e };
  }

  // Update the local cache to match.
  const chats = loadChats();
  const idx = chats.findIndex(c => c.id === currentChatId);
  if (idx >= 0) {
    chats[idx] = { ...chats[idx], ...chatDoc, createdAt: chats[idx].createdAt || now };
  } else {
    chats.unshift(chatDoc);
  }
  chats.sort((a, b) => b.updatedAt - a.updatedAt);
  saveChats(chats);
  return result;
}

async function newChat() {
  if (!allowChatChange()) return;
  compactionState = null;
  conversation.length = 0;
  budgetBase = null;
  lastUserDiv = null;
  lastAssistantDiv = null;
  setCurrentChatId(null);
  currentChatVersion = null;
  setThinkingEnabled(true);
  chatLog.innerHTML = "";
  chatLog.appendChild(emptyState);
  emptyState.style.display = "";
  input.value = "";
  input.style.height = "auto";
  historyPanel.classList.remove("open");
  historyToggle.classList.remove("open");
  updateCtxMeter(0, models.find(m => m.id === selectedModel)?.ctx || 131072);
  ctxMeter.classList.remove("visible");
  ctxLabelTps.textContent = "";
  refreshCompactionControls();
  input.focus();
}

function estimateTokens() {
  const chars = effectiveConversation().reduce((n, m) => n + (m.content || "").length, 0);
  return Math.round(chars / 4);
}

function updateCtxMeter(tokens, ctx, estimated = false) {
  if (!ctx) return;
  const pct = Math.min(100, tokens / ctx * 100);
  ctxBarFill.style.width = pct.toFixed(1) + "%";
  ctxBarFill.className = "ctx-bar-fill" + (pct >= 90 ? " critical" : pct >= 70 ? " warn" : "");
  ctxLabelL.textContent = `${estimated ? "~" : ""}${tokens.toLocaleString()} / ${ctx.toLocaleString()} tokens`;
  ctxLabelR.textContent = pct.toFixed(1) + "%";
  ctxMeter.classList.add("visible");
}

let modelsRefreshPending = false;

async function fetchWithTimeout(url, options = {}, timeoutMs = POLL_TIMEOUT_MS) {
  const controller = new AbortController();
  let timer = null;
  const schedule = () => {
    timer = setTimeout(() => {
      if (document.querySelector(".api-key-dialog")) {
        schedule();
        return;
      }
      controller.abort();
    }, timeoutMs);
  };
  schedule();
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function parseChatModels(data) {
  const local = (data?.data || []).filter(m => {
    if (m.object !== "model" || m.owned_by === "arc-llama-alias" || m.metadata?.missing === true) return false;
    const caps = m.metadata?.capabilities;
    if (Array.isArray(caps) && caps.length > 0 && !caps.includes("chat") && !caps.includes("completion")) return false;
    return true;
  });
  for (const m of local) {
    m.ctx = m.ctx ?? m.metadata?.ctx;
    m.capabilities = m.metadata?.capabilities || [];
    m.loaded = !!m.metadata?.loaded;
    m.thinkingMode = m.metadata?.thinking_mode ?? null;
    m.engine = m.metadata?.engine || "llama_cpp";
    m.engine_capabilities = m.metadata?.engine_capabilities || null;
    m.vision_supported = Object.hasOwn(m.metadata || {}, "vision_supported")
      ? m.metadata.vision_supported
      : undefined;
    m.bline_preset = m.metadata?.bline_preset || null;
    m.bline_vision_preset = m.metadata?.bline_vision_preset || null;
  }
  return local;
}

function sortedModelIdsKey(list) {
  return JSON.stringify((Array.isArray(list) ? list : []).map(m => String(m?.id || "")).sort());
}

function statusModelMissing(m) {
  if (typeof m?.file_readiness?.available === "boolean") return !m.file_readiness.available;
  if (Object.hasOwn(m || {}, "missing")) return !!m.missing;
  if (Object.hasOwn(m || {}, "model_file_mb")) return m.model_file_mb === null;
  return false;
}

function statusModelsSignature(list) {
  return JSON.stringify(
    (Array.isArray(list) ? list : [])
      .map(m => [String(m?.name || ""), statusModelMissing(m)])
      .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : Number(a[1]) - Number(b[1]))),
  );
}

function syncConnectionBanner() {
  if (connectionBanner) connectionBanner.hidden = !serverUnreachable;
}

function showModelChangeNotice(text) {
  if (!modelChangeNotice) return;
  modelChangeNotice.textContent = text || "";
  modelChangeNotice.hidden = !text;
}

function notePollSuccess({ deferUi = false } = {}) {
  consecutivePollFailures = 0;
  if (serverUnreachable) {
    serverUnreachable = false;
    syncConnectionBanner();
    if (!deferUi) updatePickerStatus();
  }
}

function notePollFailure() {
  consecutivePollFailures += 1;
  if (consecutivePollFailures >= 2 && !serverUnreachable) {
    serverUnreachable = true;
    syncConnectionBanner();
    updateStatus("unavailable");
  }
}

async function fetchModels() {
  try {
    const r = await fetchWithTimeout("/v1/models");
    if (!r.ok) {
      if (r.status === 401 || r.status === 403) {
        modelsRefreshPending = false;
        notePollSuccess();
        return r.status !== 401;
      }
      notePollFailure();
      return true;
    }
    models = parseChatModels(await r.json());
    modelsLoadedOnce = true;
    modelsRefreshPending = false;
    notePollSuccess({ deferUi: true });
    renderModelPicker();
    window.dispatchEvent(new Event("arc-paper-models"));
    return true;
  } catch (_) {
    notePollFailure();
    return true;
  }
}

// With no models there is nothing to pick, so point to setup instead.
function renderNoModelsHint(empty) {
  const title = emptyState?.querySelector(".title"), hint = emptyState?.querySelector(".hint");
  if (!title || !hint) return;
  title.textContent = empty ? "No models yet" : "Start a conversation";
  hint.textContent = empty ? "" : "Choose a model and send a message.";
  if (empty) {
    hint.append("Chat needs a model. ");
    const link = document.createElement("a");
    link.href = "/";
    link.textContent = "Get your first model";
    hint.append(link, ".");
  }
}

// /chat?model= links name a model in many ways: the id, the id without its
// "org/repo:" prefix, the display name or an alias. Match any, ignoring case.
function findModelForLink(requested) {
  const want = String(requested || "").trim().toLowerCase();
  if (!want) return null;
  const bare = id => String(id || "").toLowerCase().split("/").pop();
  // Upstream metadata arrives as supplied, so aliases may not be a list.
  const aliases = m => Array.isArray(m.metadata?.aliases) ? m.metadata.aliases : [];
  const names = m => [m.id, m.metadata?.display_name, ...aliases(m)].filter(Boolean).map(n => String(n).toLowerCase());
  return models.find(m => m.id.toLowerCase() === want)
    || models.find(m => names(m).includes(want))
    || models.find(m => bare(m.id) === bare(want) || names(m).some(n => bare(n) === bare(want)))
    || null;
}

function renderModelPicker() {
  const previousSelected = selectedModel;
  const requested = !appliedModelFromLink ? new URLSearchParams(window.location.search).get("model") : null;
  appliedModelFromLink = true;
  appliedSettingsFromLink = appliedSettingsFromLink || (models.length === 0);
  const current = requested || selectedModel || sessionStorage.getItem("arc-llama-selected-model") || modelSelect.value;
  modelSelect.innerHTML = "";
  renderNoModelsHint(models.length === 0);
  if (models.length === 0) {
    const opt = document.createElement("option");
    opt.textContent = "No models available";
    opt.disabled = true;
    opt.selected = true;
    modelSelect.appendChild(opt);
    selectedModel = null;
    if (previousSelected) {
      budgetBase = null;
      if (loadingModel === previousSelected) loadingModel = null;
      showModelChangeNotice(`${previousSelected} is no longer available. No models are available.`);
      if (settingsPanel.classList.contains("open")) renderSettingsPanel();
    }
    updateStatus("unavailable");
    syncThinkControl();
    syncAttachButton();
    refreshCompactionControls();
    return;
  }
  for (const m of models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.id;
    modelSelect.appendChild(opt);
  }
  const match = requested && findModelForLink(requested) || (current && models.find(m => m.id === current));
  if (match) {
    modelSelect.value = match.id;
    selectedModel = match.id;
  } else {
    selectedModel = models[0].id;
    modelSelect.value = selectedModel;
  }
  if (selectedModel) sessionStorage.setItem("arc-llama-selected-model", selectedModel);
  if (previousSelected && !models.some(m => m.id === previousSelected)) {
    budgetBase = null;
    if (loadingModel === previousSelected) loadingModel = null;
    showModelChangeNotice(`${previousSelected} is no longer available. Switched to ${selectedModel}.`);
    if (settingsPanel.classList.contains("open")) renderSettingsPanel();
  } else if (!previousSelected && modelChangeNotice?.textContent?.includes("No models are available.")) {
    showModelChangeNotice("");
  }
  if (requested) {
    const params = new URLSearchParams(window.location.search);
    params.delete("model");
    const qs = params.toString();
    try {
      history.replaceState(null, "", location.pathname + (qs ? "?" + qs : "") + location.hash);
    } catch (_) {}
  }
  updatePickerStatus();
  openSettingsFromLink();
}

let paperJobsAt = 0;
let paperJobsRequest = null;
function refreshPaperJobs() {
  if (document.hidden || paperJobsRequest || Date.now() - paperJobsAt < 10000) return;
  paperJobsAt = Date.now();
  paperJobsRequest = fetch("/admin/library/jobs", { headers: authHeaders() })
    .then(async response => window.ArcPaper?.jobs(response.ok ? (await response.json()).jobs : null))
    .catch(() => window.ArcPaper?.jobs(null))
    .finally(() => { paperJobsRequest = null; });
}

// A phone on an API key cannot read /admin/status; /v1/models also says what is loaded.
async function refreshLoadedFromModels() {
  try {
    const r = await fetchWithTimeout("/v1/models");
    if (!r.ok) {
      if (r.status === 401 || r.status === 403) {
        notePollSuccess();
        return;
      }
      notePollFailure();
      return;
    }
    const freshModels = parseChatModels(await r.json());
    notePollSuccess({ deferUi: true });
    if (!modelsLoadedOnce || sortedModelIdsKey(models) !== sortedModelIdsKey(freshModels)) {
      modelsLoadedOnce = true;
      modelsRefreshPending = false;
      models = freshModels;
      renderModelPicker();
      window.dispatchEvent(new Event("arc-paper-models"));
      return;
    }
    const byId = new Map(freshModels.map(m => [m.id, m]));
    for (const m of models) {
      const fresh = byId.get(m.id);
      if (!fresh) continue;
      m.loaded = fresh.loaded;
      m.capabilities = fresh.capabilities;
      m.thinkingMode = fresh.thinkingMode;
      m.ctx = fresh.ctx ?? m.ctx;
      m.engine = fresh.engine;
      m.engine_capabilities = fresh.engine_capabilities;
      if (fresh.vision_supported !== undefined) m.vision_supported = fresh.vision_supported;
      m.bline_preset = fresh.bline_preset;
      m.bline_vision_preset = fresh.bline_vision_preset;
    }
    updatePickerStatus();
  } catch (_) {
    notePollFailure();
  }
}

const shownDeviceWarnings = new Set();

function syncDeviceWarningNotice() {
  const m = models.find(item => item.id === selectedModel);
  const warning = m?.loaded && m?.startup_device_warning ? m.startup_device_warning : null;
  if (!warning) return;
  const key = `${m.id}\n${warning}`;
  if (shownDeviceWarnings.has(key) || !chatLog) return;
  shownDeviceWarnings.add(key);
  const div = document.createElement("div");
  div.className = "message system device-warning-banner";
  div.setAttribute("role", "status");
  div.append(`${m.id}: ${warning}. Check `);
  const link = document.createElement("a");
  link.href = "/#system";
  link.textContent = "System";
  div.append(link, " or run ");
  const cmd = document.createElement("code");
  cmd.textContent = "arc-llama doctor";
  div.append(cmd, ".");
  chatLog.appendChild(div);
  if (shouldAutoScroll(chatLog)) autoScroll(chatLog);
}

let statusPollEpoch = 0;
async function fetchStatus() {
  statusPollInFlight = true;
  const pollEpoch = statusPollEpoch;
  try {
    refreshPaperJobs();
    const r = await fetchWithTimeout("/admin/status", { headers: authHeaders() });
    if (pollEpoch !== statusPollEpoch) return;
    if (!r.ok) {
      if (r.status === 401 || r.status === 403) {
        if (!adminToken) await refreshLoadedFromModels();
        else notePollSuccess();
        return;
      }
      notePollFailure();
      return;
    }
    const data = await r.json();
    if (pollEpoch !== statusPollEpoch) return;
    notePollSuccess({ deferUi: true });
    const sig = statusModelsSignature(data.models);
    const listChanged = lastStatusModelsKey !== null && sig !== lastStatusModelsKey;
    lastStatusModelsKey = sig;
    if (listChanged) modelsRefreshPending = true;
    if (listChanged || modelsRefreshPending || (!modelsLoadedOnce && models.length === 0)) {
      await fetchModels();
      if (pollEpoch !== statusPollEpoch) return;
    }
    const modelMap = new Map((data.models || []).map(m => [m.name, m]));
    const waiting = document.querySelector(".load-wait-card .content");
    if (waiting && loadingModel) {
      const target = modelMap.get(loadingModel);
      const draining = (data.models || []).some(m => m.state === "draining");
      waiting.textContent = draining
        ? "Waiting for active responses to finish before switching models…"
        : target?.state === "loading"
          ? "Loading the model and waiting for the runtime to become ready…"
          : "Waiting for model readiness…";
    }
    models = models.map(m => {
      const s = modelMap.get(m.id);
      if (s) {
        m.loaded        = s.loaded;
        m.state         = s.state || (s.loaded ? "ready" : "idle");
        m.reloading     = Object.hasOwn(s, "reloading") ? !!s.reloading : undefined;
        m.reload_error  = s.reload_error || null;
        m.can_revert_settings = !!s.can_revert_settings;
        if (Object.hasOwn(s, "ctx")) m.ctx = s.ctx;
        if (Object.hasOwn(s, "cache_type_k")) m.cache_type_k = s.cache_type_k;
        if (Object.hasOwn(s, "parallel")) m.parallel = s.parallel;
        if (Object.hasOwn(s, "idle_unload_minutes")) m.idle_unload_minutes = s.idle_unload_minutes;
        if (Object.hasOwn(s, "reasoning_budget")) m.reasoning_budget = s.reasoning_budget;
        if (Object.hasOwn(s, "thinking_mode")) m.thinkingMode = s.thinking_mode ?? null;
        if (Array.isArray(s.capabilities)) m.capabilities = s.capabilities;
        if (Object.hasOwn(s, "vision_supported")) m.vision_supported = s.vision_supported;
        if (Object.hasOwn(s, "bline_preset")) m.bline_preset = s.bline_preset || null;
        if (Object.hasOwn(s, "bline_vision_preset")) m.bline_vision_preset = s.bline_vision_preset || null;
        if (Object.hasOwn(s, "cache_type_v")) m.cache_type_v = s.cache_type_v;
        m.kv_class      = s.kv_class      ?? m.kv_class;
        m.vram_estimate = s.vram_estimate || null;
        m.llama_server = s.llama_server || "";
        m.effective_llama_server = s.effective_llama_server || "";
        m.env = s.env || {};
        if (Object.hasOwn(s, "engine")) m.engine = s.engine || "llama_cpp";
        if (Object.hasOwn(s, "engine_capabilities")) m.engine_capabilities = s.engine_capabilities || null;
        m.startup_device_warning = s.startup_device_warning || null;
        if (!m.startup_device_warning) {
          for (const key of shownDeviceWarnings) {
            if (key.startsWith(`${m.id}\n`)) shownDeviceWarnings.delete(key);
          }
        }
        const device = (data.gpus || []).find(g => g.pci_slot === s.gpu_pci_slot);
        m.configuredDevice = device?.name || null;
        m.configuredBackend = device?.backend || null;
      }
      return m;
    });
    updatePickerStatus();
    syncThinkControl();
    window.dispatchEvent(new Event("arc-paper-models"));
    if (settingsPanel.classList.contains("open")) renderSettingsPanel({ poll: true });
  } catch (_) {
    notePollFailure();
  } finally {
    statusPollInFlight = false;
  }
}

function updatePickerStatus() {
  syncThinkControl();
  syncAttachButton();
  refreshBudget();
  syncDeviceWarningNotice();
  const m = models.find(m => m.id === selectedModel);
  if (!m) {
    updateStatus("unavailable");
    return;
  }
  if (loadingModel === selectedModel) {
    updateStatus("loading");
  } else if (m.loaded) {
    updateStatus("ready");
  } else {
    updateStatus("idle");
  }
}

function syncPaperModels() {
  if (!window.ArcPaper) return;
  const work = document.body.classList.contains("work-mode");
  const active = work ? $("#work-model").value || selectedModel : selectedModel;
  window.ArcPaper?.syncModels(models.map(m => m.id === loadingModel ? { ...m, state: "loading" } : m), active, id => {
    if (work) { $("#work-model").value = id; $("#work-model").dispatchEvent(new Event("change")); }
    else { modelSelect.value = id; modelSelect.dispatchEvent(new Event("change")); }
    syncPaperModels();
  }, work ? false : chatBusy() || !!loadingModel, serverUnreachable);
}

function updateStatus(state) {
  syncPaperModels();
  if (serverUnreachable) {
    modelStatus.className = "model-status unavailable";
    statusText.textContent = "Can't reach Arc Llama";
    return;
  }
  modelStatus.className = "model-status " + state;
  statusText.textContent = state;
}

modelSelect.addEventListener("change", () => {
  if (!allowChatChange()) { modelSelect.value = selectedModel || ""; return; }
  showModelChangeNotice("");
  budgetBase = null;
  selectedModel = modelSelect.value;
  sessionStorage.setItem("arc-llama-selected-model", selectedModel);
  loadingModel = null;
  updatePickerStatus();
  syncThinkControl();
  if (settingsPanel.classList.contains("open")) renderSettingsPanel();
  refreshBudget();
});


function showStartupFailure(failure, { onRetry = null, retryLabel = "Retry" } = {}) {
  const category = failure?.category;
  const message = failure?.message || "";
  const action = failure?.action || "";
  const diagId = failure?.diagnostics_id || "";
  const details = failure?.details || null;
  if (!category || !message) return showError(message || "Model load failed.");

  const { div, content } = createMessage("error", "");
  div.classList.add("error-card", "load-failure-card");
  div.dataset.failureCategory = category;
  if (diagId) div.dataset.diagnosticsId = diagId;
  div.querySelector(".role").textContent = "Load failed";

  content.textContent = message;

  if (action) {
    const actionEl = document.createElement("p");
    actionEl.className = "load-failure-action";
    const key = document.createElement("span");
    key.className = "fail-key";
    key.textContent = "What to do: ";
    actionEl.append(key, action);
    content.appendChild(actionEl);
  }

  const meta = document.createElement("div");
  meta.className = "load-failure-meta";
  if (diagId) {
    const idEl = document.createElement("span");
    idEl.className = "load-failure-id";
    idEl.textContent = `diagnostics ${diagId}`;
    meta.appendChild(idEl);
  }
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "load-failure-retry";
  retry.textContent = retryLabel;
  retry.disabled = !onRetry;
  retry.addEventListener("click", async () => {
    if (!onRetry || generating) return;
    retry.disabled = true;
    try {
      const result = await onRetry();
      if (result !== false) div.remove();
    } catch (error) {
      showError(error.message || "Retry failed.");
    } finally {
      retry.disabled = !onRetry;
    }
  });
  meta.appendChild(retry);
  if (details && Object.keys(details).length) {
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "load-failure-details-toggle";
    toggle.setAttribute("aria-expanded", "false");
    const detailsRegion = document.createElement("div");
    detailsRegion.className = "load-failure-details";
    detailsRegion.hidden = true;
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(details, null, 2);
    detailsRegion.appendChild(pre);
    toggle.textContent = "Show diagnostics";
    toggle.addEventListener("click", () => {
      const open = detailsRegion.toggleAttribute("hidden");
      toggle.setAttribute("aria-expanded", String(!open));
      toggle.textContent = open ? "Show diagnostics" : "Hide diagnostics";
    });
    meta.appendChild(toggle);
    content.appendChild(detailsRegion);
  }
  content.appendChild(meta);
}

// Parse the HTTP error body of /admin/load or /v1/chat/completions into the
// structured failure shape ({category, message, action, diagnostics_id,
// details}) when the server sent one; otherwise return null.
async function parseStructuredFailure(response) {
  try {
    const body = await response.clone().json();
    const err = body && body.error;
    if (err && typeof err === "object" && typeof err.message === "string") return err;
  } catch (_) { /* not JSON */ }
  try {
    const body = await response.clone().json();
    const text = typeof body?.detail === "string" ? body.detail : null;
    if (text) return { category: "http_error", message: text, action: "", diagnostics_id: "" };
  } catch (_) { /* not JSON */ }
  return null;
}

async function ensureModelLoaded(signal) {
  const m = models.find(m => m.id === selectedModel);
  if (!m) throw new Error("No model selected");
  if (m.loaded || (m.owned_by && m.owned_by.startsWith("upstream:"))) return;
  // Loading is an admin action, so a phone chats only with a model already loaded.
  if (!adminToken) {
    await refreshLoadedFromModels();
    const refreshed = models.find(item => item.id === m.id);
    if (!refreshed) throw new Error(`${m.id} is no longer available.`);
    if (refreshed.loaded) return;
    throw new Error(`${refreshed.id} is not loaded. Load it on the computer running Arc Llama, then send again.`);
  }
  loadingModel = selectedModel;
  updateStatus("loading");
  try {
    const r = await fetch(`/admin/load/${encodeURIComponent(selectedModel)}`, {
      signal,
      method: "POST",
      headers: authHeaders(),
    });
    if (!r.ok) {
      const structured = await parseStructuredFailure(r);
      if (structured) {
        const err = new Error(structured.message);
        err.structured = structured;
        throw err;
      }
      const t = await r.text();
      throw new Error(`Load failed: ${r.status} ${t}`);
    }
    m.loaded = true;
  } finally {
    loadingModel = null;
    updatePickerStatus();
  }
}

// ------------------------------------------------------------------
// Presets, context budget, and request shaping
// ------------------------------------------------------------------


function modelImageState(modelId) {
  const m = models.find(x => x.id === modelId);
  if (!m) return "no";
  if (m.vision_supported === true || (m.capabilities || []).includes("vision")) return "yes";
  if (m.vision_supported === false) return "no";
  if (m.engine === "bline" && (m.vision_supported === null || m.vision_supported === undefined)) return "unknown";
  return "no";
}

function modelCanSeeImages(modelId) {
  return modelImageState(modelId) !== "no";
}

function imageUnsupportedMessage(modelId) {
  const m = models.find(x => x.id === modelId);
  if (m?.engine === "bline") {
    const vp = m.bline_vision_preset;
    if (vp && vp.vision_preset && !vp.enabled) {
      const note = vp.note ? ` (${vp.note})` : "";
      return `${modelId} has pictures turned off on B-Line. Switch to the ${vp.vision_preset} preset in Settings to enable pictures${note}`;
    }
    return `${modelId} cannot read images on B-Line.`;
  }
  return `${modelId} cannot read images. Pick a vision model or remove the image.`;
}

function syncAttachButton() {
  if (!attachButton) return;
  const state = modelImageState(selectedModel);
  if (attachButton.dataset) attachButton.dataset.visionState = state;
  attachButton.classList?.toggle?.("vision-disabled", state === "no");
  attachButton.classList?.toggle?.("vision-unknown", state === "unknown");
  const label = state === "no"
    ? "Attach file (text only for this model)"
    : state === "unknown"
      ? "Attach file (image support will be checked on send)"
      : "Attach file";
  attachButton.title = label;
  attachButton.setAttribute?.("aria-label", label);
  if (!activeComposerAction) attachButton.disabled = false;
  if (typeof attachmentsComponent !== "undefined") {
    attachmentsComponent?.setAcceptImages?.(state !== "no");
  }
}

// OpenAI messages for a transcript: images become image_url parts, local
// bookkeeping fields are dropped, and the model's preset system prompt leads.
function toApiMessages(entries, modelId = selectedModel) {
  const out = [];
  const preset = presetFor(modelId);
  if (preset.system) out.push({ role: "system", content: preset.system });
  for (const m of entries) {
    if (m.images && m.images.length) {
      out.push({
        role: m.role,
        content: [
          { type: "text", text: m.content || "" },
          ...m.images.map(url => ({ type: "image_url", image_url: { url } })),
        ],
      });
    } else {
      out.push({ role: m.role, content: m.content || "" });
    }
  }
  return out;
}

// Rough cost of an image in prompt tokens; projectors vary (256..1500).
const IMAGE_TOKEN_ESTIMATE = 768;

function estimateBudget(draft = "") {
  const pending = getAttachments().filter(a => !a.error);
  const chars = (entries) => entries.reduce((n, m) => n + (m.content || "").length, 0);
  const images = (entries) => entries.reduce((n, m) => n + (m.images ? m.images.length : 0), 0);
  let tokens;
  let exact = false;
  if (budgetBase && budgetBase.length <= conversation.length) {
    const added = conversation.slice(budgetBase.length);
    tokens = budgetBase.tokens + Math.round(chars(added) / 4) + images(added) * IMAGE_TOKEN_ESTIMATE;
    exact = added.length === 0;
  } else {
    tokens = Math.round(chars(effectiveConversation()) / 4) + images(effectiveConversation()) * IMAGE_TOKEN_ESTIMATE;
  }
  const preset = presetFor(selectedModel);
  if (!budgetBase && preset.system) tokens += Math.round(preset.system.length / 4);
  const draftChars = draft.length + pending.reduce((n, a) => n + (a.text || "").length, 0);
  tokens += Math.round(draftChars / 4) + pending.filter(a => a.image).length * IMAGE_TOKEN_ESTIMATE;
  return { tokens, exact: exact && !draftChars && !pending.length };
}

let budgetTimer = null;
let budgetAbort = null;
let budgetSequence = 0;
let countedBudget = null;

function budgetPayload(entries) {
  const messages = toApiMessages(entries).map(m =>
    Array.isArray(m.content)
      ? { ...m, content: m.content.map(part => part.type === "image_url" ? { type: "image_url", image_url: { url: "" } } : part) }
      : m
  );
  return { model: selectedModel, messages, max_tokens: presetFor(selectedModel).max_tokens, ...thinkingOptions() };
}

function currentThinkingMode() {
  return models.find(m => m.id === selectedModel)?.thinkingMode ?? null;
}

function syncThinkControl() {
  const mode = currentThinkingMode();
  const isEffortLow = mode === "effort_low";
  if (thinkControl) {
    thinkControl.hidden = mode === "none";
    thinkControl.title = isEffortLow
      ? "This model cannot turn thinking completely off. Check Think less to request low reasoning effort."
      : "Thinking models only. Off asks supported models for a direct answer.";
  }
  if (thinkLabel) thinkLabel.textContent = isEffortLow ? "Think less" : "Think";
  if (thinkToggle) thinkToggle.checked = isEffortLow ? !thinkingEnabled : thinkingEnabled;
}

function thinkingOptions() {
  if (thinkingEnabled) return {};
  const mode = currentThinkingMode();
  if (mode === "none") return {};
  if (mode === "effort_low") return { reasoning_effort: "low" };
  if (mode === "effort_none") return { reasoning_effort: "none" };
  return { chat_template_kwargs: { enable_thinking: false }, reasoning_effort: "none" };
}

function setThinkingEnabled(value) {
  thinkingEnabled = value !== false;
  syncThinkControl();
  refreshBudget();
}

thinkToggle?.addEventListener("change", async () => {
  const previous = thinkingEnabled;
  if (!allowChatChange()) { syncThinkControl(); return; }
  const nextEnabled = currentThinkingMode() === "effort_low" ? !thinkToggle.checked : thinkToggle.checked;
  setThinkingEnabled(nextEnabled);
  if (!currentChatId) return; // The first send persists the new chat's choice.
  savingThinking = true;
  thinkToggle.disabled = true;
  try {
    const saved = await apiRequest(`/v1/chats/${encodeURIComponent(currentChatId)}`, {
      method: "PATCH", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thinking_enabled: thinkingEnabled }),
    });
    const savedVersion = validChatVersion(saved?.version);
    if (savedVersion) {
      currentChatVersion = Math.max(validChatVersion(currentChatVersion) || 0, savedVersion);
    }
    const chats = loadChats();
    const chat = chats.find(c => c.id === currentChatId);
    if (chat) {
      chat.thinking_enabled = thinkingEnabled;
      if (savedVersion) chat.version = Math.max(validChatVersion(chat.version) || 0, savedVersion);
      saveChats(chats);
    }
  } catch (error) {
    setThinkingEnabled(previous);
    showError("Could not save Think setting: " + error.message);
  } finally {
    savingThinking = false;
    thinkToggle.disabled = false;
  }
});

function draftEntries() {
  const attachments = buildAttachmentText();
  const text = input.value.trim();
  const content = text && attachments ? `${text}\n\n${attachments}` : text || attachments;
  const images = getAttachments().filter(a => a.image && !a.error && !a.processing).map(a => a.image);
  return [...effectiveConversation(), ...(content || images.length ? [{ role: "user", content, ...(images.length ? { images } : {}) }] : [])];
}

function displayBudget(budget) {
  const model = models.find(m => m.id === selectedModel);
  const ctx = budget.context_tokens || model?.usableCtx || model?.ctx;
  const total = budget.total_tokens;
  window.ArcPaper?.budget({ ...budget, context_tokens: ctx });
  if (ctx) updateCtxMeter(total, ctx);
  ctxMeter.classList.add("visible");
  ctxLabelL.textContent = `${budget.exact ? "" : "~"}${total.toLocaleString()} / ${ctx ? ctx.toLocaleString() : "?"} tokens (${budget.reserved_tokens.toLocaleString()} reply)`;
  const over = !!budget.over_budget || !!(ctx && total > ctx);
  ctxMeter.classList.toggle("over-budget", !!over);
  ctxMeter.title = budget.reason + (over ? " Compact older turns, lower the reply limit in settings, or increase context." : "");
}

function budgetKey(payload) {
  const model = models.find(m => m.id === selectedModel);
  return JSON.stringify([payload, model?.loaded, model?.ctx]);
}

async function countBudget(entries) {
  const payload = budgetPayload(entries);
  const model = models.find(m => m.id === selectedModel);
  const key = budgetKey(payload);
  if (countedBudget?.key === key && Date.now() - countedBudget.at < 1000) return countedBudget.value;
  const mine = ++budgetSequence;
  budgetAbort?.abort();
  const controller = new AbortController();
  budgetAbort = controller;
  const deadline = setTimeout(() => controller.abort(), 4000);
  try {
    const response = await fetch("/v1/chat/budget", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload), signal: controller.signal });
    if (!response.ok) return null;
    const value = await response.json();
    if (!Number.isFinite(value.total_tokens) || !Number.isFinite(value.reserved_tokens)) return null;
    if (mine !== budgetSequence) return null;
    countedBudget = { key, value, at: Date.now() };
    if (model && Number.isFinite(value.context_tokens)) model.usableCtx = value.context_tokens;
    return value;
  } catch { return null; }
  finally { clearTimeout(deadline); }
}

function refreshBudget() {
  refreshCompactionControls();
  clearTimeout(budgetTimer);
  budgetAbort?.abort();
  budgetSequence++;
  if (!selectedModel || generating) return;
  // The status poll calls this every few seconds. When nothing that affects the
  // count changed, keep the exact figure instead of flashing back to an estimate
  // and asking the server to tokenize the whole conversation again.
  if (countedBudget && countedBudget.key === budgetKey(budgetPayload(draftEntries()))) {
    displayBudget(countedBudget.value);
    return;
  }
  const estimate = estimateBudget(input.value);
  const reply = presetFor(selectedModel).max_tokens;
  displayBudget({ total_tokens: estimate.tokens + reply, reserved_tokens: reply, exact: false, reason: "Estimated context budget; checking the resident model when available." });
  budgetTimer = setTimeout(async () => {
    const value = await countBudget(draftEntries());
    if (value) displayBudget(value);
  }, 350);
}

function isContextLengthError(status, text) {
  return status === 400 && /maximum context length/i.test(String(text || ""));
}

function offerBudgetChoices(budget, retry) {
  const { div, content } = createMessage("system", "This message and reply allowance exceed the model's usable context. Your transcript was kept.");
  div.classList.add("budget-warning");
  for (const [label, action] of [
    ["Compact older turns", () => compactConversation()],
    ["Adjust context or reply limit", () => { settingsPanel.classList.add("open"); renderSettingsPanel(); }],
    ["Retry message", retry],
  ]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", async () => {
      if (chatBusy()) return;
      if (label === "Retry message") div.remove();
      await action();
    });
    content.appendChild(button);
  }
  displayBudget(budget);
}

function setStopMode(on) {
  const queue = on && !!input.value.trim();
  sendButton.classList.toggle("stop", on && !queue);
  sendButton.setAttribute("aria-label", queue ? "Queue message" : on ? "Stop generating" : "Send");
  sendButton.title = queue ? "Send after this reply" : on ? "Stop generating" : "";
  $("#stop-reply").hidden = !on;
  if (on) sendButton.disabled = false;
}

function clearTurnActions() {
  for (const node of document.querySelectorAll(".turn-actions")) node.remove();
}

function turnButton(label, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "turn-action";
  b.textContent = label;
  b.addEventListener("click", onClick);
  return b;
}

// Regenerate and Edit act on the latest exchange only, which keeps the
// transcript, the DOM, and the stored chat trivially in step.
function renderTurnActions() {
  clearTurnActions();
  if (lastAssistantDiv && conversation.length && conversation[conversation.length - 1].role === "assistant") {
    const bar = document.createElement("div");
    bar.className = "turn-actions";
    bar.appendChild(turnButton("Regenerate", regenerateLast));
    lastAssistantDiv.appendChild(bar);
  }
  if (lastUserDiv) {
    const bar = document.createElement("div");
    bar.className = "turn-actions";
    bar.appendChild(turnButton("Edit", editLastUser));
    lastUserDiv.appendChild(bar);
  }
}

async function persistAssistantTurn(
  entry,
  { replacePartial = false, previousPartial = null, previousMessage = null } = {},
) {
  const serialized = serializeChatMessage(entry);
  if (replacePartial) {
    for (let attempt = 0; attempt < 3; attempt++) {
      const putRes = await saveCurrentChat();
      if (!putRes?.conflict) {
        if (!putRes?.ok) {
          showError("Could not save the final reply; reloading may show an earlier partial answer.");
        }
        return;
      }
      const latest = putRes.serverChat || await fetchServerChat(currentChatId);
      if (!latest) {
        showError("This chat was updated in another tab and could not be reloaded. Please refresh to see the latest messages.");
        return;
      }
      const messages = Array.isArray(latest.messages) ? latest.messages : [];
      let matchIdx = -1;
      for (let i = messages.length - 1; i >= 0; i--) {
        const m = messages[i];
        const prevOk = !previousMessage || (
          i > 0 &&
          messages[i - 1].role === previousMessage.role &&
          messages[i - 1].content === previousMessage.content
        );
        if (
          prevOk &&
          m.role === "assistant" &&
          m.status === "interrupted" &&
          m.content === (previousPartial?.content || "") &&
          (m.thinking || "") === (previousPartial?.thinking || "")
        ) {
          matchIdx = i;
          break;
        }
      }
      if (matchIdx === -1) {
        applyServerChatSnapshot(latest, { renderActions: false });
        conversation.push(entry);
        const rendered = renderChatMessageEntry(entry);
        lastAssistantDiv = rendered.div;
        await persistAssistantTurn(entry);
        return;
      }
      const updated = { ...latest, messages: messages.map((m, i) => (i === matchIdx ? serialized : m)) };
      applyServerChatSnapshot(updated, { renderActions: false });
    }
    showError("Could not save the reply because this chat kept changing in another tab. Please reload and try again.");
    return;
  }
  for (let attempt = 0; attempt < 3; attempt++) {
    const patchRes = await serverAppendMessages(currentChatId, [serialized]);
    if (patchRes?.conflict) {
      const latest = patchRes.serverChat || await fetchServerChat(currentChatId);
      if (!latest) {
        showError("This chat was updated in another tab and could not be reloaded. Please refresh to see the latest messages.");
        return;
      }
      applyServerChatSnapshot(latest, { renderActions: false });
      conversation.push(entry);
      const rendered = renderChatMessageEntry(entry);
      lastAssistantDiv = rendered.div;
      continue;
    }
    const putRes = await saveCurrentChat();
    if (putRes?.conflict) {
      const latest = putRes.serverChat || await fetchServerChat(currentChatId);
      if (!latest) {
        showError("This chat was updated in another tab and could not be reloaded. Please refresh to see the latest messages.");
        return;
      }
      if (patchRes?.ok) {
        // PATCH already persisted this assistant turn; adopt the newer snapshot without re-appending.
        applyServerChatSnapshot(latest, { renderActions: false });
        return;
      }
      // PATCH did not succeed, so preserve the reply on top of the newer snapshot and retry.
      applyServerChatSnapshot(latest, { renderActions: false });
      conversation.push(entry);
      const rendered = renderChatMessageEntry(entry);
      lastAssistantDiv = rendered.div;
      continue;
    }
    return;
  }
  showError("Could not save the reply because this chat kept changing in another tab. Please reload and try again.");
}

async function regenerateLast() {
  if (chatBusy()) return;
  if (!conversation.length || conversation[conversation.length - 1].role !== "assistant") return;
  conversation.pop();
  validateCompactionBoundary();
  if (lastAssistantDiv) lastAssistantDiv.remove();
  lastAssistantDiv = null;
  budgetBase = null;
  clearTurnActions();
  let saveRes;
  let latest = null;
  sendingMessage = true;
  try {
    saveRes = await saveCurrentChat();
    if (saveRes?.conflict) {
      latest = saveRes.serverChat || await fetchServerChat(currentChatId);
    }
  } finally {
    sendingMessage = false;
  }
  if (saveRes?.conflict) {
    if (!latest) {
      showError("This chat was updated in another tab and could not be reloaded. Please refresh to see the latest messages.");
      return;
    }
    applyServerChatSnapshot(latest);
    showChatConflictCard({
      actionLabel: "Regenerate",
      retryLabel: "Regenerate latest reply",
      onRetry: () => regenerateLast(),
    });
    return;
  }
  await runSend();
}

async function editLastUser() {
  if (chatBusy()) return;
  let i = conversation.length - 1;
  while (i >= 0 && conversation[i].role !== "user") i--;
  if (i < 0) return;
  const entry = conversation[i];
  const previousDraft = input.value;
  conversation.length = i;
  validateCompactionBoundary();
  if (lastAssistantDiv) lastAssistantDiv.remove();
  if (lastUserDiv) lastUserDiv.remove();
  lastAssistantDiv = null;
  lastUserDiv = null;
  budgetBase = null;
  clearTurnActions();
  input.value = entry.content || "";
  input.dispatchEvent(new Event("input"));
  input.focus();
  if (entry.images && entry.images.length) {
    showError("Images from the edited message were not kept; attach them again if needed.");
  }
  let saveRes;
  let latest = null;
  sendingMessage = true;
  try {
    saveRes = await saveCurrentChat();
    if (saveRes?.conflict) {
      latest = saveRes.serverChat || await fetchServerChat(currentChatId);
    }
  } finally {
    sendingMessage = false;
  }
  if (saveRes?.conflict) {
    if (!latest) {
      showError("This chat was updated in another tab and could not be reloaded. Please refresh to see the latest messages.");
      return;
    }
    input.value = previousDraft;
    input.dispatchEvent(new Event("input"));
    applyServerChatSnapshot(latest);
    showChatConflictCard({
      actionLabel: "Edit",
      retryLabel: "Edit latest message",
      onRetry: () => editLastUser(),
    });
  }
}

function renderUserImages(div, images) {
  if (!images || !images.length) return;
  const strip = document.createElement("div");
  strip.className = "message-images";
  for (const url of images) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = "Attached image";
    img.loading = "lazy";
    strip.appendChild(img);
  }
  div.appendChild(strip);
}

async function sendMessage(queuedText = null) {
  const fromQueue = typeof queuedText === "string";
  if (generating) { queueMessage(); return; }
  if (compacting) return;
  if (!fromQueue && isComposerActionActive()) { sendComposerAction(); return; }
  if (chatBusy()) return;
  const text = fromQueue ? queuedText : input.value.trim();
  if (!fromQueue && hasProcessingAttachments()) {
    showError("Please wait for attachments to finish processing.");
    return;
  }
  if (!fromQueue && hasFailedAttachments()) {
    showError(failedAttachmentsNotice());
    return;
  }
  if (!text && !hasReadyAttachments()) return;
  if (!selectedModel) {
    // The message stays in the composer for when a model is ready.
    const note = models.length ? "Choose a model first." : "No models yet. Open Models to get your first one.";
    const last = chatLog.lastElementChild;
    if (!(last?.classList.contains("error-card") && last.textContent.includes(note))) showError(note);
    return;
  }
  showModelChangeNotice("");

  const images = fromQueue ? [] : getAttachments().filter(a => a.image && !a.error && !a.processing);
  if (images.length && !modelCanSeeImages(selectedModel)) {
    showError(imageUnsupportedMessage(selectedModel));
    return;
  }
  const attachmentText = fromQueue ? "" : buildAttachmentText();
  const fullText = text
    ? attachmentText ? `${text}\n\n${attachmentText}` : text
    : attachmentText;

  if (!fromQueue) {
    input.value = "";
    input.style.height = "auto";
    clearAttachments();
    clearDraft();
  }
  const userEntry = { role: "user", content: fullText };
  if (images.length) userEntry.images = images.map(a => a.image);
  conversation.push(userEntry);
  clearTurnActions();
  const userMsg = createMessage("user", fullText);
  renderUserImages(userMsg.div, userEntry.images);
  lastUserDiv = userMsg.div;
  lastAssistantDiv = null;

  // Reserve this send while persistence awaits, before generation begins.
  sendingMessage = true;
  try {
    await ensureServerChat(fullText, getCurrentFolder());
    const serialized = serializeChatMessage(userEntry);
    let persisted = false;
    for (let attempt = 0; attempt < 3; attempt++) {
      const cachedTitle = loadChats().find(c => c.id === currentChatId)?.title;
      const nextTitle = isDefaultChatTitle(cachedTitle) ? truncateTitle(fullText) : null;
      const appendRes = await serverAppendMessages(currentChatId, [serialized], nextTitle || undefined);
      if (!appendRes?.conflict) {
        if (appendRes?.ok && nextTitle) {
          const chats = loadChats();
          const target = chats.find(c => c.id === currentChatId);
          if (target) {
            target.title = appendRes.saved?.title || nextTitle;
            saveChats(chats);
          }
        }
        persisted = true;
        break;
      }
      const latest = appendRes.serverChat || await fetchServerChat(currentChatId);
      if (!latest) {
        showError("This chat was updated in another tab and could not be reloaded. Please refresh and send again.");
        return;
      }
      applyServerChatSnapshot(latest, { renderActions: false });
      conversation.push(userEntry);
      const reappended = createMessage("user", fullText);
      renderUserImages(reappended.div, userEntry.images);
      lastUserDiv = reappended.div;
      lastAssistantDiv = null;
    }
    if (!persisted) {
      showError("Could not send because this chat kept changing in another tab. Please try again.");
      return;
    }
    await runSend();
  } finally {
    sendingMessage = false;
    refreshCompactionControls();
  }
}

// The generation half of a send, after the user turn has been appended to
// the transcript. A failed startup renders a retry card that re-enters
// here directly, so a retried send never duplicates the user turn.
async function runSend() {
  if (generating || compacting || !selectedModel || !conversation.length) return false;
  if (replyAnnouncement) replyAnnouncement.textContent = "";
  const retryChatId = currentChatId;
  const retryModel = selectedModel;
  const retryTranscript = conversation;
  const retryLength = conversation.length;
  const retryTurn = () => {
    if (generating || currentChatId !== retryChatId || selectedModel !== retryModel ||
        conversation !== retryTranscript || conversation.length !== retryLength) {
      showError("This retry belongs to an earlier conversation or turn. Send a new message to continue.");
      return false;
    }
    return runSend();
  };
  generating = true;
  refreshCompactionControls();
  sendButton.disabled = true;
  inputWrap.classList.add("generating");

  // One response entry owns every phase, including a cold model load.
  const needsLoad = (() => {
    const m = models.find(m => m.id === selectedModel);
    return !(m && (m.loaded || (m.owned_by && m.owned_by.startsWith("upstream:"))));
  })();
  const assistantMsg = createMessage("assistant");
  lastAssistantDiv = assistantMsg.div;
  const live = document.createElement("div"); live.className = "live-activity"; live.dataset.phase = needsLoad ? "loading" : "generating";
  const liveDot = document.createElement("span"); liveDot.className = "live-activity-dot"; liveDot.setAttribute("aria-hidden", "true");
  const generationLabel = window.ArcFirstAnswer?.model === selectedModel ? "Processing your question" : "Generating";
  const liveLabel = document.createElement("span"); liveLabel.setAttribute("role", "status"); liveLabel.setAttribute("aria-live", "polite"); liveLabel.textContent = needsLoad ? "Starting model" : generationLabel;
  const liveTime = document.createElement("span"); liveTime.setAttribute("aria-hidden", "true");
  live.append(liveDot, liveLabel, liveTime); assistantMsg.div.querySelector(".role").appendChild(live);
  const liveStarted = Date.now(); const liveTimer = setInterval(() => { liveTime.textContent = `${Math.floor((Date.now() - liveStarted) / 1000)} s`; }, 1000);
  const discardPending = () => { clearInterval(liveTimer); assistantMsg.div.remove(); lastAssistantDiv = null; };
  if (needsLoad) {
    assistantMsg.div.classList.add("load-wait-card");
    live.title = "Starting model, this can take a while on first load…";
  }

  try {
    await ensureModelLoaded();
  } catch (e) {
    discardPending();
    if (e.structured) {
      showStartupFailure(e.structured, { onRetry: retryTurn, retryLabel: "Retry load" });
    } else {
      showError(e.message);
    }
    finishGeneration();
    return;
  }
  assistantMsg.div.classList.remove("load-wait-card");
  live.dataset.phase = "generating"; liveLabel.textContent = generationLabel; live.removeAttribute("title");
  clearTimeout(budgetTimer);
  const budget = await countBudget(effectiveConversation());
  if (budget?.exact && budget.over_budget) {
    discardPending();
    finishGeneration();
    offerBudgetChoices(budget, retryTurn);
    return false;
  }

  conversation.push({ role: "assistant", content: "", thinking: "" });
  const convoIndex = conversation.length - 1;
  const controller = new AbortController();
  activeAbort = controller;
  setStopMode(true);
  const preset = presetFor(selectedModel);

  const thinkingParser = createThinkingParser();
  const thinkingBlock = assistantMsg.div.querySelector(".thinking-block");
  const thinkingContent = assistantMsg.div.querySelector(".thinking-content");
  let pendingRenderContent = "";
  let pendingRenderThinking = "";
  let renderFrameId = null;
  let thinkingShown = false;
  let lastLivePhase = null;
  let replyFinished = false;
  let succeeded = false;
  let offeredBudgetFallback = false;
  let checkpointTimer = null;
  let checkpointInFlight = null;
  let checkpointDisabled = false;
  let streamEnding = false;
  let partialPersisted = false;
  let lastCheckpointKey = "";
  let lastCheckpointEntry = null;

  function cancelRenderFrame() {
    if (renderFrameId !== null) {
      if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(renderFrameId);
      renderFrameId = null;
    }
    pendingRenderContent = "";
    pendingRenderThinking = "";
  }

  function flushRenderFrame() {
    renderFrameId = null;
    if (streamEnding) {
      pendingRenderContent = "";
      pendingRenderThinking = "";
      return;
    }
    let wroteDom = false;
    if (pendingRenderContent) {
      appendChunk(assistantMsg.content, pendingRenderContent);
      pendingRenderContent = "";
      wroteDom = true;
    }
    if (pendingRenderThinking && thinkingBlock && thinkingContent) {
      let chunk = pendingRenderThinking;
      pendingRenderThinking = "";
      if (!thinkingShown) {
        chunk = chunk.replace(/^\s+/, "");
        if (chunk) {
          thinkingShown = true;
          thinkingBlock.style.display = "";
        }
      }
      if (chunk) {
        appendChunk(thinkingContent, chunk);
        wroteDom = true;
      }
    }
    if (wroteDom && shouldAutoScroll(chatLog)) autoScroll(chatLog);
  }

  function scheduleRenderFrame() {
    if (streamEnding || renderFrameId !== null) return;
    if (typeof requestAnimationFrame === "function") {
      renderFrameId = requestAnimationFrame(flushRenderFrame);
    } else {
      flushRenderFrame();
    }
  }

  function schedulePartialCheckpoint() {
    if (streamEnding || checkpointDisabled || checkpointTimer || !currentChatId || currentChatId !== retryChatId) return;
    checkpointTimer = setTimeout(
      flushPartialCheckpoint,
      partialPersisted ? PARTIAL_SAVE_INTERVAL_MS : PARTIAL_SAVE_FIRST_MS,
    );
  }

  async function flushPartialCheckpoint() {
    checkpointTimer = null;
    if (streamEnding || checkpointDisabled || !currentChatId || currentChatId !== retryChatId) return;
    const snap = thinkingParser.snapshot();
    const content = snap.content;
    const thinking = snap.thinking;
    if (!content.trim() && !thinking.trim()) return;
    const partialEntry = serializeChatMessage({
      role: "assistant",
      content,
      thinking,
      status: "interrupted",
    });
    const snapKey = JSON.stringify(partialEntry);
    if (snapKey === lastCheckpointKey) return;
    const checkpointMessages = [
      ...conversation.slice(0, convoIndex).map(serializeChatMessage),
      partialEntry,
    ];
    const task = (async () => {
      const res = await saveCurrentChat({ messagesOverride: checkpointMessages });
      if (res?.conflict) {
        checkpointDisabled = true;
        return;
      }
      if (res?.ok) {
        partialPersisted = true;
        lastCheckpointKey = snapKey;
        lastCheckpointEntry = partialEntry;
      }
    })();
    checkpointInFlight = task;
    try {
      await task;
    } finally {
      if (checkpointInFlight === task) checkpointInFlight = null;
    }
    if (!streamEnding && !checkpointDisabled) {
      const latestSnap = thinkingParser.snapshot();
      if (latestSnap.content.trim() || latestSnap.thinking.trim()) {
        const latestKey = JSON.stringify(
          serializeChatMessage({
            role: "assistant",
            content: latestSnap.content,
            thinking: latestSnap.thinking,
            status: "interrupted",
          }),
        );
        if (latestKey !== lastCheckpointKey) schedulePartialCheckpoint();
      }
    }
  }

  async function stopPartialCheckpoints() {
    streamEnding = true;
    if (checkpointTimer) {
      clearTimeout(checkpointTimer);
      checkpointTimer = null;
    }
    if (checkpointInFlight) {
      await checkpointInFlight;
      checkpointInFlight = null;
    }
  }

  try {
    const selectedMeta = models.find(m => m.id === selectedModel);
    const isUpstreamModel = Boolean(selectedMeta?.owned_by && selectedMeta.owned_by.startsWith("upstream:"));
    const r = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        model: selectedModel,
        messages: toApiMessages(effectiveConversation(conversation.slice(0, -1))),
        stream: true,
        max_tokens: preset.max_tokens,
        stream_options: { include_usage: true },
        ...(!isUpstreamModel ? { return_progress: true } : {}),
        ...thinkingOptions(),
        ...(preset.temperature != null ? { temperature: preset.temperature } : {}),
      }),
    });
    if (!r.ok) {
      const structured = await parseStructuredFailure(r);
      if (structured) {
        const err = new Error(structured.message);
        err.structured = structured;
        err.status = r.status;
        throw err;
      }
      const t = await r.text();
      const err = new Error(`${r.status} ${t}`);
      err.status = r.status;
      err.responseText = t;
      throw err;
    }
    let lastPromptPct = null;
    const stream = window.ArcChat.createCompletionStream(event => {
      if (event.choices?.[0]?.finish_reason != null) replyFinished = event.choices[0].finish_reason === "stop";
      if (event.usage) lastUsage = event.usage;
      const predicted = event.timings?.predicted_per_second;
      if (typeof predicted === "number" && Number.isFinite(predicted) && predicted > 0) {
        lastExactTps = predicted;
      }
      if (streamFirstTokenAt === null && event.prompt_progress) {
        const total = event.prompt_progress.total;
        const processed = event.prompt_progress.processed;
        if (typeof total === "number" && total > 0 && typeof processed === "number" && processed >= 0) {
          const pct = Math.max(0, Math.min(100, Math.round((processed / total) * 100)));
          if (pct !== lastPromptPct) {
            lastPromptPct = pct;
            live.dataset.phase = "reading";
            liveLabel.textContent = `Reading your prompt, ${pct}%`;
          }
        }
      }
      const delta = event.choices?.[0]?.delta;
      if (!delta) return;
      const thinking = delta.reasoning_content ?? delta.reasoning;
      const textChunk = delta.content || "";
      if (thinking || textChunk) {
        const now = Date.now();
        if (streamFirstTokenAt === null) streamFirstTokenAt = now;
        streamLastTokenAt = now;
        let thinkingDelta = "";
        let contentDelta = "";
        if (thinking) {
          const res = thinkingParser.pushReasoning(thinking);
          thinkingDelta += res.thinkingDelta;
        }
        if (textChunk) {
          const res = thinkingParser.pushContent(textChunk);
          thinkingDelta += res.thinkingDelta;
          contentDelta += res.contentDelta;
        }
        if (thinkingDelta || contentDelta || thinkingParser.inThinking()) {
          const phase = (thinking || thinkingParser.inThinking() || (thinkingParser.hasThinking() && !thinkingParser.hasContent()))
            ? "thinking"
            : "answering";
          if (phase !== lastLivePhase) {
            lastLivePhase = phase;
            live.dataset.phase = phase;
            liveLabel.textContent = phase === "thinking" ? "Thinking" : "Writing answer";
          }
          if (contentDelta) pendingRenderContent += contentDelta;
          if (thinkingDelta) pendingRenderThinking += thinkingDelta;
          if (pendingRenderContent || pendingRenderThinking) scheduleRenderFrame();
          if (thinkingParser.hasContent() || thinkingParser.hasThinking()) schedulePartialCheckpoint();
        }
      }
    });
    const reader = r.body.getReader();
    try {
      while (!stream.done) {
        const { done, value } = await reader.read();
        if (done) { stream.end(); break; }
        stream.push(value);
      }
    } finally {
      // Completion, malformed frames and Stop all close the response body.
      // A server need not close its connection after sending [DONE].
      try { await reader.cancel(); } catch (_) {}
      reader.releaseLock();
    }
    streamEnding = true;
    cancelRenderFrame();
    await stopPartialCheckpoints();
    const finalParsed = thinkingParser.finalize();
    conversation[convoIndex].content = finalParsed.content;
    conversation[convoIndex].thinking = finalParsed.thinking;
    renderMarkdown(assistantMsg.content, finalParsed.content);
    renderThinking(assistantMsg.div, finalParsed.thinking);
    const m = models.find(m => m.id === selectedModel);
    const totalToks      = lastUsage ? lastUsage.total_tokens : estimateTokens();
    const completionToks = (lastUsage && Number.isFinite(lastUsage.completion_tokens) && lastUsage.completion_tokens > 0)
                           ? lastUsage.completion_tokens
                           : null;
    const elapsed        = (streamFirstTokenAt !== null && streamLastTokenAt !== null)
                           ? (streamLastTokenAt - streamFirstTokenAt) / 1000
                           : null;
    if (lastExactTps !== null) {
      ctxLabelTps.textContent = lastExactTps.toFixed(1) + " tok/s";
    } else if (completionToks !== null && elapsed !== null && elapsed >= 0.05) {
      ctxLabelTps.textContent = "~" + (completionToks / elapsed).toFixed(1) + " tok/s";
    } else {
      ctxLabelTps.textContent = "";
    }
    updateCtxMeter(totalToks, m?.usableCtx || m?.ctx || 131072, !lastUsage);
    budgetBase = lastUsage ? { tokens: lastUsage.total_tokens, length: conversation.length } : null;
    await persistAssistantTurn(conversation[convoIndex], {
      replacePartial: partialPersisted,
      previousPartial: lastCheckpointEntry,
      previousMessage: convoIndex > 0 ? conversation[convoIndex - 1] : null,
    });
    renderTurnActions();
    if (replyFinished) {
      if (replyAnnouncement && finalParsed.content.trim()) replyAnnouncement.textContent = "Reply ready";
      window.ArcFirstAnswer?.completed(selectedModel, finalParsed.content, m);
    }
    succeeded = replyFinished && !controller.signal.aborted;
  } catch (e) {
    streamEnding = true;
    cancelRenderFrame();
    await stopPartialCheckpoints();
    const partial = thinkingParser.finalize();
    if (partial.content.trim() || partial.thinking.trim()) {
      const entry = conversation[convoIndex];
      entry.content = partial.content;
      entry.thinking = partial.thinking;
      entry.status = e.name === "AbortError" ? "stopped" : "interrupted";
      renderMarkdown(assistantMsg.content, partial.content);
      renderThinking(assistantMsg.div, partial.thinking);
      renderResponseStatus(assistantMsg.div, entry.status);
      budgetBase = null;
      await persistAssistantTurn(entry, {
        replacePartial: partialPersisted,
        previousPartial: lastCheckpointEntry,
        previousMessage: convoIndex > 0 ? conversation[convoIndex - 1] : null,
      });
      renderTurnActions();
    } else {
      assistantMsg.div.remove();
      lastAssistantDiv = null;
      conversation.pop();
      renderTurnActions();
    }
    if (e.name !== "AbortError") {
      if (!partial.content.trim() && !partial.thinking.trim() && isContextLengthError(e.status, e.responseText || e.structured?.message || e.message)) {
        const modelInfo = models.find(m => m.id === selectedModel);
        const fallbackReserved = Number.isFinite(preset.max_tokens) ? preset.max_tokens : 0;
        const fallbackTotal = estimateBudget("").tokens + fallbackReserved;
        const known = budget;
        const overBudget = {
          total_tokens: Number.isFinite(known?.total_tokens) ? known.total_tokens : fallbackTotal,
          reserved_tokens: Number.isFinite(known?.reserved_tokens) ? known.reserved_tokens : fallbackReserved,
          context_tokens: Number.isFinite(known?.context_tokens) ? known.context_tokens : (modelInfo?.usableCtx || modelInfo?.ctx || null),
          exact: !!known?.exact,
          over_budget: true,
          reason: "The engine rejected this prompt because it exceeded the model's maximum context length.",
        };
        offeredBudgetFallback = true;
        offerBudgetChoices(overBudget, retryTurn);
      } else if (e.structured) showStartupFailure(e.structured, { onRetry: retryTurn, retryLabel: "Retry" });
      else showError("Generation failed: " + e.message);
    }
  } finally {
    streamEnding = true;
    cancelRenderFrame();
    await stopPartialCheckpoints();
    clearInterval(liveTimer); live.remove();
    controller.abort();
    if (activeAbort === controller) activeAbort = null;
    lastUsage = null;
    lastExactTps = null;
    streamFirstTokenAt = null;
    streamLastTokenAt = null;
    finishGeneration(succeeded);
    const activeModel = models.find(m => m.id === retryModel);
    if (activeModel?.engine === "bline" && !offeredBudgetFallback) {
      fetchStatus().catch(() => {});
    }
  }
}

function renderResponseStatus(div, status) {
  if (status !== "stopped" && status !== "interrupted") return;
  div.classList.add("stopped");
  const note = document.createElement("div");
  note.className = "stopped-note";
  note.textContent = status === "stopped" ? "Stopped" : "Interrupted: partial answer";
  div.appendChild(note);
}

function finishGeneration(succeeded = false) {
  generating = false;
  refreshCompactionControls();
  setStopMode(false);
  sendButton.disabled = false;
  inputWrap.classList.remove("generating");
  // Collapse any thinking blocks that are open and hide empty ones
  const openThinking = document.querySelectorAll(".thinking-toggle.open");
  for (const t of openThinking) {
    t.classList.remove("open");
    t.nextElementSibling?.classList.remove("open");
  }
  for (const block of document.querySelectorAll(".thinking-block")) {
    const content = block.querySelector(".thinking-content");
    if (content && !content.textContent.trim()) {
      block.style.display = "none";
    }
  }
  input.focus();
  if (queuedMessages.length) {
    if (succeeded) {
      // Send the oldest; its own reply sends the next. The parent send releases
      // its persistence lock before this next turn starts.
      setTimeout(() => {
        const queued = queuedMessages[0];
        if (!queued) return;
        if (chatBusy() || document.body.classList.contains("work-mode") || currentChatId !== queued.chatId || selectedModel !== queued.model) restoreQueuedMessage();
        else {
          queuedMessages.shift();
          renderQueuedMessage();
          sendMessage(queued.text);
        }
      }, 0);
    } else restoreQueuedMessage();
  }
}


function shouldAutoScroll(container) {
  if (!container) return true;
  const threshold = 60;
  return container.scrollHeight - container.scrollTop - container.clientHeight <= threshold;
}

function autoScroll(container) {
  if (!container) return;
  container.scrollTop = container.scrollHeight;
}

// ------------------------------------------------------------------
// Slash commands
// ------------------------------------------------------------------

const SLASH_COMMANDS = [
  { name: "help", desc: "Show available slash commands", needsArgs: false },
  { name: "clear", desc: "Clear the current conversation", needsArgs: false },
  { name: "new", desc: "Start a new chat", needsArgs: false },
  { name: "model", desc: "Switch model, e.g. /model <id>", needsArgs: true },
  { name: "compact", desc: "Compact older turns; optional: /compact <focus>", needsArgs: false },
  { name: "uncompact", desc: "Restore full conversation context", needsArgs: false },
];

let paletteSelectedIndex = -1;

function parseSlashCommand(text) {
  const trimmed = text.trim();
  if (!trimmed.startsWith("/")) return null;
  const withoutSlash = trimmed.slice(1);
  const firstSpace = withoutSlash.search(/\s/);
  const command = firstSpace === -1 ? withoutSlash : withoutSlash.slice(0, firstSpace);
  const rest = firstSpace === -1 ? "" : withoutSlash.slice(firstSpace + 1).trim();
  return { command: command.toLowerCase(), rest, raw: trimmed };
}

function getFilteredCommands(prefix) {
  const p = prefix.toLowerCase();
  return SLASH_COMMANDS.filter((c) => c.name.startsWith(p));
}

function hideCommandPalette() {
  commandPalette.classList.remove("open");
  commandPalette.innerHTML = "";
  paletteSelectedIndex = -1;
}

function renderCommandPalette(filter = "") {
  const items = filter === "" ? SLASH_COMMANDS.slice() : getFilteredCommands(filter);
  commandPalette.innerHTML = "";
  if (items.length === 0) {
    hideCommandPalette();
    return;
  }
  paletteSelectedIndex = Math.min(Math.max(paletteSelectedIndex, 0), items.length - 1);
  for (let i = 0; i < items.length; i++) {
    const cmd = items[i];
    const div = document.createElement("div");
    div.className = "command-item" + (i === paletteSelectedIndex ? " selected" : "");
    div.setAttribute("role", "option");
    div.setAttribute("aria-selected", String(i === paletteSelectedIndex));
    div.innerHTML = `
      <span class="cmd-name">/${escapeHtml(cmd.name)}</span>
      <span class="cmd-desc">${escapeHtml(cmd.desc)}</span>
      <span class="cmd-hint">${cmd.needsArgs ? "args" : "enter"}</span>
    `;
    div.addEventListener("click", () => {
      input.value = "/" + cmd.name + " ";
      input.focus();
      hideCommandPalette();
      input.dispatchEvent(new Event("input"));
    });
    div.addEventListener("mouseenter", () => {
      paletteSelectedIndex = i;
      renderCommandPalette(filter);
    });
    commandPalette.appendChild(div);
  }
  commandPalette.classList.add("open");
}

function updateCommandPalette() {
  const text = input.value;
  if (text.startsWith("/") && !text.includes(" ")) {
    const prefix = text.slice(1);
    renderCommandPalette(prefix);
  } else {
    hideCommandPalette();
  }
}

async function executeSlashCommand(rawText) {
  const parsed = parseSlashCommand(rawText);
  if (!parsed) return false;

  const known = SLASH_COMMANDS.find((c) => c.name === parsed.command);
  if (!known) {
    return false;
  }

  switch (parsed.command) {
    case "help":
      renderHelpMessage();
      break;
    case "clear":
      await clearChat();
      break;
    case "new":
      await newChat();
      break;
    case "model":
      switchModel(parsed.rest);
      break;
    case "uncompact":
      await undoCompaction();
      break;
    case "compact":
      await compactConversation(parsed.rest);
      break;
  }
  return true;
}

function renderHelpMessage() {
  if (emptyState) emptyState.style.display = "none";
  const div = document.createElement("div");
  div.className = "message system command-hint";
  const roleLabel = document.createElement("div");
  roleLabel.className = "role";
  roleLabel.textContent = "Slash commands";
  div.appendChild(roleLabel);
  const content = document.createElement("div");
  content.className = "content";
  let html = "";
  for (const cmd of SLASH_COMMANDS) {
    html += `<p><code>/${cmd.name}</code> <strong>-</strong> ${escapeHtml(cmd.desc)}</p>`;
  }
  content.innerHTML = html;
  div.appendChild(content);
  chatLog.appendChild(div);
  if (shouldAutoScroll(chatLog)) autoScroll(chatLog);
}

async function clearChat() {
  if (!allowChatChange()) return;
  compactionState = null;
  budgetBase = null;
  lastUserDiv = null;
  lastAssistantDiv = null;
  conversation.length = 0;
  chatLog.innerHTML = "";
  if (emptyState) emptyState.style.display = "";
  updateCtxMeter(0, models.find((m) => m.id === selectedModel)?.ctx || 131072);
  ctxLabelTps.textContent = "";
  let saveRes;
  let latest = null;
  sendingMessage = true;
  try {
    saveRes = await saveCurrentChat();
    if (saveRes?.conflict) {
      latest = saveRes.serverChat || await fetchServerChat(currentChatId);
    }
  } finally {
    sendingMessage = false;
  }
  if (saveRes?.conflict) {
    if (!latest) {
      showError("This chat was updated in another tab and could not be reloaded. Please refresh to see the latest messages.");
      return;
    }
    applyServerChatSnapshot(latest);
    showChatConflictCard({
      actionLabel: "Clear",
      retryLabel: "Clear newer chat",
      onRetry: () => clearChat(),
    });
    return;
  }
  refreshBudget();
}

function switchModel(modelId) {
  if (!allowChatChange()) return;
  budgetBase = null;
  if (!modelId) {
    showError("Usage: /model <model-id>");
    return;
  }
  const m = models.find((x) => x.id === modelId || x.id.endsWith("/" + modelId) || (x.display_name && x.display_name.toLowerCase() === modelId.toLowerCase()));
  if (!m) {
    showError(`Model not found: ${modelId}`);
    return;
  }
  showModelChangeNotice("");
  selectedModel = m.id;
  modelSelect.value = m.id;
  updatePickerStatus();
  syncThinkControl();
  if (settingsPanel.classList.contains("open")) renderSettingsPanel();
  ensureModelLoaded().catch((e) => {
    if (e.structured) showStartupFailure(e.structured, { onRetry: () => switchModel(m.id), retryLabel: "Retry load" });
    else showError(e.message);
  });
}

function validateCompactionBoundary() {
  if (compactionState && compactionState.boundary >= conversation.length) compactionState = null;
  refreshCompactionControls();
}

function refreshCompactionControls() {
  syncPaperModels();
  const button = $("#compact-button");
  if (!button) return;
  button.disabled = chatBusy() || !selectedModel || !compactor.boundary(conversation);
  $("#compact-undo").hidden = !compactionState;
  $("#compact-undo").disabled = chatBusy();
  $("#compact-cancel").hidden = !compacting || !compactAbort;
  if (!compacting) {
    const status = $("#compact-status");
    if (compactionState) {
      const before = Math.round(conversation.reduce((n, m) => n + (m.content || "").length, 0) / 4);
      const after = Math.round(effectiveConversation().reduce((n, m) => n + (m.content || "").length, 0) / 4);
      status.textContent = `Compacted context: ~${before.toLocaleString()} → ~${after.toLocaleString()} tokens · full transcript kept`;
    } else status.textContent = "";
  }
}

async function compactConversation(instruction = "") {
  if (chatBusy()) { showError("Finish or stop the current request before compacting."); return; }
  const boundary = compactor.boundary(conversation);
  if (!boundary) { showError("Nothing older to compact yet. Keep chatting first."); return; }
  if (!selectedModel) { showError("Select a model first."); return; }
  // Freeze the operation's identity. Nothing mutates until inference and save succeed.
  const chatId = currentChatId;
  const modelId = selectedModel;
  const snapshot = JSON.stringify(conversation);
  const messages = JSON.parse(snapshot);
  const configuredCtx = models.find(m => m.id === modelId)?.ctx;
  let ctx = models.find(m => m.id === modelId)?.usableCtx || configuredCtx;
  compacting = true;
  compactAbort = new AbortController();
  const signal = compactAbort.signal;
  sendButton.disabled = true;
  modelSelect.disabled = true;
  const status = $("#compact-status");
  status.textContent = "Starting compaction…";
  refreshCompactionControls();
  const unchanged = () => currentChatId === chatId && selectedModel === modelId && JSON.stringify(conversation) === snapshot;
  try {
    await ensureModelLoaded(signal);
    if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
    if (!unchanged()) throw new Error("Chat changed; compaction discarded.");
    const measured = await countBudget(effectiveConversation());
    ctx = measured?.context_tokens || ctx;
    if (!ctx) throw new Error("Model context size is unknown; cannot compact safely.");
    if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
    const summary = await compactor.summarize({ messages: messages.slice(0, boundary), ctx, instruction, signal,
      progress: calls => { status.textContent = `Summarizing older turns… (${calls} request${calls === 1 ? "" : "s"})`; },
      request: async (body, requestSignal) => {
        const response = await fetch("/v1/chat/completions", {
          method: "POST", headers: { "Content-Type": "application/json" }, signal: requestSignal,
          body: JSON.stringify({ ...body, model: modelId }),
        });
        if (!response.ok) throw new Error(`Summary request failed (HTTP ${response.status}).`);
        return response.json();
      },
    });
    if (models.find(m => m.id === modelId)?.ctx !== configuredCtx) throw new Error("Model context settings changed; try compaction again.");
    const candidate = { boundary, summary };
    const effective = compactor.effective(messages, candidate);
    const preset = presetFor(modelId);
    const system = preset.system ? [{ content: preset.system }] : [];
    const before = compactor.contextCost([...system, ...messages]);
    const after = compactor.contextCost([...system, ...effective]);
    if (after >= before) throw new Error("Summary would not reduce context. The chat is unchanged; try again after more turns.");
    if (after + preset.max_tokens + 256 > ctx) {
      throw new Error("Recent turns still exceed the context estimate. Use a larger context or start a new chat; the transcript is unchanged.");
    }
    if (!unchanged() || signal.aborted) throw new DOMException("Cancelled", "AbortError");
    // Saving is the final uncancellable step: cancellation cannot race a disk write.
    compactAbort = null;
    refreshCompactionControls();
    status.textContent = "Saving compaction…";
    await saveCurrentChat({ strict: true, state: candidate });
    if (!unchanged()) throw new Error("Chat changed; reload the saved chat to use its compaction.");
    compactionState = candidate;
    budgetBase = null;
  } catch (e) {
    if (e.name !== "AbortError") showError("Compact failed: " + e.message);
  } finally {
    compacting = false;
    compactAbort = null;
    sendButton.disabled = false;
    modelSelect.disabled = false;
    refreshBudget();
  }
}

async function undoCompaction() {
  if (chatBusy() || !compactionState) return;
  compacting = true;
  sendButton.disabled = true;
  modelSelect.disabled = true;
  $("#compact-status").textContent = "Restoring full context…";
  refreshCompactionControls();
  try {
    await saveCurrentChat({ strict: true, state: null });
    compactionState = null;
    budgetBase = null;
  } catch (e) { showError("Undo failed: " + e.message); }
  finally {
    compacting = false;
    sendButton.disabled = false;
    modelSelect.disabled = false;
    refreshBudget();
  }
}

$("#compact-button").addEventListener("click", () => compactConversation());
$("#compact-undo").addEventListener("click", undoCompaction);
$("#compact-cancel").addEventListener("click", () => compactAbort?.abort());

input.addEventListener("keydown", async (e) => {
  if (generating && e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    hideCommandPalette();
    queueMessage();
    return;
  }
  if (commandPalette.classList.contains("open")) {
    const items = commandPalette.querySelectorAll(".command-item");
    if (e.key === "ArrowDown") {
      e.preventDefault();
      paletteSelectedIndex = (paletteSelectedIndex + 1) % items.length;
      renderCommandPalette(input.value.slice(1));
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      paletteSelectedIndex = (paletteSelectedIndex - 1 + items.length) % items.length;
      renderCommandPalette(input.value.slice(1));
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      hideCommandPalette();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const selected = items[paletteSelectedIndex];
      if (selected) selected.click();
      return;
    }
  }

  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    const text = input.value.trim();
    if (await executeSlashCommand(text)) {
      input.value = "";
      input.style.height = "auto";
      hideCommandPalette();
      input.dispatchEvent(new Event("input"));
      return;
    }
    if (isComposerActionActive()) {
      await sendComposerAction();
      return;
    }
    sendMessage();
  }
});

sendButton.addEventListener("click", async () => {
  if (generating) {
    if (input.value.trim()) queueMessage();
    else if (activeAbort) activeAbort.abort();
    return;
  }
  const text = input.value.trim();
  if (await executeSlashCommand(text)) {
    input.value = "";
    input.style.height = "auto";
    hideCommandPalette();
    input.dispatchEvent(new Event("input"));
    return;
  }
  if (isComposerActionActive()) {
    await sendComposerAction();
    return;
  }
  sendMessage();
});

$("#theme-toggle").addEventListener("click", () => { const next = document.documentElement.dataset.theme === "light" ? "dark" : "light"; localStorage.setItem(THEME_KEY, next); applyTheme(next); });

input.addEventListener("input", () => {
  if (generating && activeAbort) setStopMode(true);
  refreshBudget();
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 96) + "px";
  updateCommandPalette();
  saveDraft();
});

$("#stop-reply").addEventListener("click", () => activeAbort?.abort());
$("#queued-message-remove").addEventListener("click", () => { queuedMessages = []; renderQueuedMessage(); });

// Draft persistence: one unsent composer draft per tab survives a page
// refresh and carries along when switching models. Cleared on send.
const DRAFT_KEY = "arc-llama-draft";
function saveDraft() {
  try { sessionStorage.setItem(DRAFT_KEY, input.value); } catch (_) {}
}
function clearDraft() {
  try { sessionStorage.removeItem(DRAFT_KEY); } catch (_) {}
}
function restoreDraft() {
  try {
    if (input.value) return;
    const draft = sessionStorage.getItem(DRAFT_KEY);
    if (!draft) return;
    input.value = draft;
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 96) + "px";
  } catch (_) {}
}

(async function init() {
  restoreDraft();
  takeKeyFromLink();
  const startedFromModelLink = !!new URLSearchParams(window.location.search).get("model");
  if (startedFromModelLink) rememberActiveChat(null);
  await initAdminToken();
  installClientAuth();
  renderingComponent.start();
  attachmentsComponent.start();
  settingsComponent.start();
  historyComponent.start();
  workComponent.start();
  window.addEventListener("beforeunload", () => restoreQueuedMessage());
  window.ArcChat.createSpeech?.({ document, chatLog, settings: $("#speech-settings") }).start();
  window.addEventListener("arc-paper-work-mode", syncPaperModels);
  $("#work-model").addEventListener("change", syncPaperModels);
  await loadPluginActions();
  if (!(await fetchModels())) {
    refreshCompactionControls();
    return;
  }
  await fetchStatus();
  refreshCompactionControls();
  await loadFolders();
  await syncChatsFromServer();
  const previousChatId = !startedFromModelLink ? storedActiveChat() : null;
  if (previousChatId && !currentChatId) {
    await loadChat(previousChatId, { silentMissing: true });
  }
  window.ArcFirstAnswer?.begin({ input, selectedModel });
  statusPoller = setInterval(() => { if (!document.hidden && !statusPollInFlight) fetchStatus(); }, 3000);
  document.addEventListener("visibilitychange", () => { if (!document.hidden && !statusPollInFlight) fetchStatus(); });
})();
