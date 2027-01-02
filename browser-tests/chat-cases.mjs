import { choosePaperModel, openContext } from "./harness.mjs";
// Existing regression cases; shared fixtures and browser setup live in harness.mjs.
import {
  ASSISTANT_REPLY,
  STRUCTURED_LOAD_FAILURE,
  MODELS,
  ADMIN_STATUS,
  openChat,
} from "./harness.mjs";

export async function testChatSelection({ page, origin }) {
  await page.route("**/v1/models", route => route.fulfill({
    status: 200, contentType: "application/json", body: JSON.stringify({ ...MODELS, data: [
      ...MODELS.data, { ...MODELS.data[0], id: "missing", metadata: { ...MODELS.data[0].metadata, missing: true } },
    ] }),
  }));
  await openChat(page, origin);
  const options = await page.$$eval("#model-select option", (els) => els.map((e) => e.value));
  if (options.join(",") !== "qwen,gemma") throw new Error(`unexpected model options: ${options}`);
  await choosePaperModel(page, "gemma");
  const stored = await page.evaluate(() => sessionStorage.getItem("arc-llama-selected-model"));
  if (stored !== "gemma") throw new Error(`selected model not persisted, got ${stored}`);
  const status = await page.textContent("#status-text");
  // gemma is not loaded per the mocked admin status
  if (status !== "idle") throw new Error(`expected idle status, got ${status}`);
  await choosePaperModel(page, "qwen");
  await page.waitForTimeout(100);
}

export async function testChatHistoryComponents({ page, origin }) {
  const chats = [
    { id: "chat-history-a", title: "General notes", folder: "", created_at: 1, updated_at: 3, message_count: 1 },
    { id: "chat-history-b", title: "Project notes", folder: "Project", created_at: 2, updated_at: 4, message_count: 1 },
  ];
  let imported = null;
  await page.route("**/v1/chats", route => route.fulfill({
    status: 200, contentType: "application/json", body: JSON.stringify({ object: "list", data: chats }),
  }));
  await page.route("**/v1/chats/folders", route => route.fulfill({
    status: 200, contentType: "application/json", body: JSON.stringify({ data: [{ name: "Project", count: 1 }] }),
  }));
  await page.route("**/v1/chats/chat-history-b", route => route.fulfill({
    status: 200, contentType: "application/json",
    body: JSON.stringify({ id: "chat-history-b", title: "Project notes", folder: "Project", model: "qwen", messages: [{ role: "user", content: "Saved project message" }] }),
  }));
  await page.route("**/v1/chats/export", route => route.fulfill({
    status: 200, contentType: "application/json", body: JSON.stringify({ chats }),
  }));
  let importResponse = { imported: 1, skipped: 0, errors: 0 };
  await page.route("**/v1/chats/import", async route => {
    imported = route.request().postDataJSON();
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(importResponse) });
  });
  await openChat(page, origin);
  await page.click("#history-toggle");
  await page.waitForSelector("#h-list .h-card");
  const titles = await page.locator("#h-list .h-card-title").allTextContents();
  if (!titles.includes("Project notes") || !titles.includes("General notes")) throw new Error(`history component omitted chats: ${titles}`);
  await page.selectOption("#h-folder", "Project");
  if ((await page.locator("#h-list .h-card-title").allTextContents()).join(",") !== "Project notes") throw new Error("folder filter did not isolate its chats");
  await page.locator("#h-list .h-card").click();
  await page.waitForSelector(".message.user .content");
  if (!(await page.locator(".message.user .content").innerText()).includes("Saved project message")) throw new Error("history component did not restore the selected chat");

  await page.click("#history-toggle");
  const downloadPromise = page.waitForEvent("download");
  await page.click("#h-export");
  const download = await downloadPromise;
  if (!download.suggestedFilename().startsWith("arc-llama-chats-")) throw new Error("history export used an unexpected filename");

  await page.setInputFiles("#h-import-input", {
    name: "fixture.json", mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({ chats: [{ title: "Imported fixture", messages: [] }] })),
  });
  await page.waitForFunction(() => document.querySelector(".message.system .content")?.textContent.includes("Imported 1, skipped 0, errors 0"), { timeout: 2000 });
  if (await page.locator(".message.error").count()) throw new Error("clean import showed as an Error message");
  if (!imported || imported.overwrite !== false || imported.chats[0].title !== "Imported fixture") throw new Error("history import did not preserve its safe import payload");

  importResponse = { imported: 0, skipped: 0, errors: 1 };
  await page.setInputFiles("#h-import-input", {
    name: "bad-fixture.json", mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({ chats: [{ title: "Bad fixture", messages: [] }] })),
  });
  await page.waitForFunction(() => document.querySelector(".message.error .content")?.textContent.includes("Imported 0, skipped 0, errors 1"), { timeout: 2000 });
}

export async function testChatSend({ page, origin }) {
  await openChat(page, origin);
  await page.fill("#message-input", "hi there");
  await page.press("#message-input", "Enter");
  await page.waitForSelector("#chat-log .message.user", { timeout: 5000 });
  await page.waitForSelector("#chat-log .message.assistant", { timeout: 5000 });
  await page.waitForFunction(() => {
    const el = document.querySelector("#chat-log .message.assistant .content");
    return el && el.textContent.includes("Hello from arc-llama");
  }, { timeout: 5000 });
  const userText = await page.textContent("#chat-log .message.user .content");
  if (!userText.includes("hi there")) throw new Error("user bubble missing prompt text");
  // The streamed reply persisted into the conversation state, and the ctx
  // meter became visible with usage-derived numbers.
  await page.waitForFunction(() => document.getElementById("ctx-meter").classList.contains("visible"), {
    timeout: 5000,
  });
}

export async function testChatRename({ page, origin }) {
  const chat = { id: "rename-chat", title: "Original title", created_at: 1, updated_at: 2,
    messages: [{ role: "user", content: "Original prompt" }] };
  const patches = [], puts = [];
  let failSave = false;
  await page.route("**/v1/chats", route => route.fulfill({ status: 200, contentType: "application/json",
    body: JSON.stringify({ data: [chat] }) }));
  await page.route("**/v1/chats/rename-chat", route => {
    const method = route.request().method();
    if (method === "PATCH") {
      const body = route.request().postDataJSON();
      patches.push(body);
      if (failSave) return route.fulfill({ status: 500, body: "save failed" });
      chat.title = body.title;
    }
    if (method === "PUT") puts.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(chat) });
  });
  await openChat(page, origin);
  await page.click("#history-toggle");
  const rename = page.locator('.h-card[data-id="rename-chat"] .h-rename');
  await rename.focus();
  await page.keyboard.press("Enter");
  const editor = page.getByRole("textbox", { name: "Chat title", exact: true });
  await editor.fill("Keep <these> notes");
  await editor.press("Enter");
  await page.waitForFunction(() => document.querySelector(".h-card-title")?.textContent === "Keep <these> notes");
  if (patches.length !== 1 || patches[0].title !== chat.title) throw new Error("rename did not PATCH the title");
  if (!(await rename.evaluate(el => el === document.activeElement))) throw new Error("rename did not restore keyboard focus");
  const cached = await page.evaluate(() => JSON.parse(localStorage.getItem("arc-llama-chats")));
  if (cached[0].title !== chat.title) throw new Error("renamed title was not cached");
  await rename.press("Enter");
  await editor.fill("Discard this title");
  await editor.press("Escape");
  if (patches.length !== 1 || !(await page.locator("#history-panel").evaluate(el => el.classList.contains("open")))) {
    throw new Error("Escape saved the rename or closed history");
  }
  failSave = true;
  await rename.press("Enter");
  await editor.fill("Failed rename");
  await editor.press("Enter");
  await page.waitForSelector(".message.error");
  if (chat.title !== "Keep <these> notes") throw new Error("failed save changed title");
  await editor.press("Escape");
  await page.locator('.h-card[data-id="rename-chat"] .h-card-title').click();
  await page.waitForSelector(".message.user");
  await page.fill("#message-input", "A follow-up");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelector(".message.assistant .turn-action"));
  if (!puts.length || puts.some(body => body.title !== "Keep <these> notes")) throw new Error("sending overwrote the custom title");
}

export async function testThinkToggle({ page, origin }) {
  let chat = { id: "think-chat", title: "Thinking choice", messages: [], thinking_enabled: true };
  const requests = [], budgets = [];
  let failSave = false;
  const json = value => ({ status: 200, contentType: "application/json", body: JSON.stringify(value) });
  await page.route("**/v1/chats", route => {
    if (route.request().method() === "POST") chat = { ...chat, ...route.request().postDataJSON() };
    return route.fulfill(json(route.request().method() === "GET" ? { data: [chat] } : chat));
  });
  await page.route("**/v1/chats/think-chat", route => {
    if (["PATCH", "PUT"].includes(route.request().method())) {
      if (failSave) return route.fulfill({ status: 500, body: "save failed" });
      chat = { ...chat, ...route.request().postDataJSON() };
    }
    return route.fulfill(json(chat));
  });
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await page.route("**/v1/chat/budget", route => {
    budgets.push(route.request().postDataJSON());
    return route.fulfill(json({ prompt_tokens: 5, reserved_tokens: 1024, total_tokens: 1029, context_tokens: 8192, exact: true }));
  });
  await openChat(page, origin);
  const toggle = page.getByRole("checkbox", { name: "Think", exact: true });
  if (!(await toggle.isChecked())) throw new Error("Think must default on");
  await page.fill("#message-input", "Default request");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.assistant .turn-action");
  if ("chat_template_kwargs" in requests[0] || "reasoning_budget" in requests[0]) throw new Error("Think on changed the request");
  await toggle.uncheck();
  await page.waitForFunction(() => !document.querySelector("#think-toggle").disabled);
  if (chat.thinking_enabled !== false) throw new Error("Think off was not persisted");
  await page.fill("#message-input", "Direct answer");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelectorAll(".message.assistant .turn-action").length > 0 && !document.querySelector("#send-button").classList.contains("stop"));
  if (requests[1]?.chat_template_kwargs?.enable_thinking !== false) throw new Error("Think off missing from generation");
  if (!budgets.some(body => body.chat_template_kwargs?.enable_thinking === false)) throw new Error("budget omitted the template setting");
  await page.reload();
  await page.click("#history-toggle");
  await page.locator('.h-card[data-id="think-chat"] .h-card-title').click();
  await page.waitForFunction(() => !document.querySelector("#think-toggle").checked);
  await toggle.check();
  await page.waitForFunction(() => !document.querySelector("#think-toggle").disabled);
  if (chat.thinking_enabled !== true) throw new Error("Think on was not saved");
  failSave = true;
  await toggle.uncheck();
  await page.waitForFunction(() => !document.querySelector("#think-toggle").disabled);
  if (!(await toggle.isChecked()) || !chat.thinking_enabled) throw new Error("failed persistence did not restore the saved choice");
}

export async function testKeyboardHistoryAndDeleteConfirmation({ page, origin }) {
  let chats = [
    { id: "keyboard-a", title: "First chat", created_at: 1, updated_at: 2 },
    { id: "keyboard-b", title: "Second chat", created_at: 1, updated_at: 1 },
  ];
  const deleted = [];
  let failDelete = true;
  const json = value => ({ status: 200, contentType: "application/json", body: JSON.stringify(value) });
  await page.route("**/v1/chats", route => route.fulfill(json({ data: chats })));
  await page.route("**/v1/chats/keyboard-*", route => {
    const id = route.request().url().split("/").pop();
    if (route.request().method() === "DELETE") {
      deleted.push(id);
      if (failDelete) return route.fulfill({ status: 500, body: "delete failed" });
      chats = chats.filter(chat => chat.id !== id);
      return route.fulfill(json({ deleted: true }));
    }
    return route.fulfill(json({ ...chats.find(chat => chat.id === id), messages: [{ role: "user", content: "Saved by keyboard" }] }));
  });
  await openChat(page, origin);
  async function openHistory() {
    await page.click("#history-toggle");
    await page.waitForSelector('#history-panel[aria-busy="false"] .h-card');
  }
  for (const key of ["Enter", "Space"]) {
    await openHistory();
    const card = page.locator('.h-card[data-id="keyboard-a"]');
    await card.focus();
    await page.keyboard.press("Tab");
    await page.keyboard.press("Shift+Tab");
    const ring = await card.evaluate(el => {
      const style = getComputedStyle(el);
      return el === document.activeElement && style.outlineStyle !== "none" && parseFloat(style.outlineWidth) >= 2;
    });
    if (!ring) throw new Error("history card lacks keyboard focus or a visible ring");
    await page.keyboard.press(key);
    // The first pass already left a user message on screen, so wait for the panel itself to close.
    await page.waitForFunction(() => !document.querySelector("#history-panel").classList.contains("open"), null, { timeout: 5000 })
      .catch(() => { throw new Error("keyboard did not open chat"); });
  }
  await openHistory();
  const trigger = page.locator('.h-card[data-id="keyboard-a"] .h-delete');
  await trigger.focus();
  await page.keyboard.press("Enter");
  const confirmation = page.locator('.h-card[data-id="keyboard-a"] .h-delete-confirm');
  await confirmation.waitFor();
  if (deleted.length || !(await confirmation.getByRole("button", { name: "Cancel" }).evaluate(el => el === document.activeElement))) {
    throw new Error("delete ran without confirmation or failed to focus Cancel");
  }
  await page.keyboard.press("Escape");
  if (await confirmation.count() || deleted.length || !(await trigger.evaluate(el => el === document.activeElement))) throw new Error("Escape did not cancel and restore focus");
  await trigger.press("Enter");
  await confirmation.getByRole("button", { name: "Cancel" }).press("Enter");
  if (deleted.length) throw new Error("Cancel deleted the chat");
  await trigger.press("Enter");
  await page.keyboard.press("Shift+Tab");
  await page.keyboard.press("Enter");
  await page.waitForSelector(".message.error");
  if (deleted.length !== 1 || !(await page.locator('.h-card[data-id="keyboard-a"]').count())) throw new Error("failed deletion removed the chat");
  failDelete = false;
  await confirmation.getByRole("button", { name: "Delete chat", exact: true }).press("Enter");
  await page.waitForFunction(() => !document.querySelector('.h-card[data-id="keyboard-a"]'));
  if (deleted.join(",") !== "keyboard-a,keyboard-a") throw new Error("confirmed delete used the wrong chat");
  if (!(await page.locator('.h-card[data-id="keyboard-b"]').evaluate(el => el === document.activeElement))) throw new Error("delete did not move focus to the remaining chat");
}

export async function testMobileComposerFont({ page, origin }) {
  await page.setViewportSize({ width: 390, height: 844 });
  await openChat(page, origin);
  const mobile = await page.locator("#message-input").evaluate(el => parseFloat(getComputedStyle(el).fontSize));
  if (mobile < 16) throw new Error(`mobile composer font is ${mobile}px`);
  await page.setViewportSize({ width: 1280, height: 900 });
  const desktop = await page.locator("#message-input").evaluate(el => parseFloat(getComputedStyle(el).fontSize));
  if (desktop !== 15) throw new Error(`desktop composer changed from 15px: ${desktop}`);
}

export async function testReplyReadyAnnouncement({ page, origin }) {
  await openChat(page, origin);
  const status = page.locator("#reply-announcement");
  if (await status.getAttribute("aria-live") !== "polite" || await status.getAttribute("aria-atomic") !== "true") throw new Error("reply status lacks live-region semantics");
  await page.fill("#message-input", "Hello");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelector("#reply-announcement").textContent === "Reply ready");
  await page.route("**/v1/chat/completions", route => route.fulfill({ status: 200, contentType: "text/event-stream",
    body: 'data: {"choices":[{"delta":{"content":"Partial answer"}}]}\n\n' }));
  await page.fill("#message-input", "An interrupted reply");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.assistant .stopped-note");
  if (await status.textContent()) throw new Error("an interrupted response was announced as ready");
}

export async function testStructuredLoadFailure({ page, origin }) {
  await openChat(page, origin, { model: "gemma" });
  let releaseLoad;
  const pendingLoad = new Promise(resolve => { releaseLoad = resolve; });
  await page.route("**/admin/load/gemma", async route => {
    await pendingLoad;
    return route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify(STRUCTURED_LOAD_FAILURE) });
  });
  // gemma is not loaded: sending a message triggers /admin/load/gemma, which
  // the mock answers with the real structured failure shape.
  await page.fill("#message-input", "please answer");
  await page.press("#message-input", "Enter");
  try {
    await page.waitForSelector(".load-wait-card", { state: "visible" });
    if (!(await page.textContent(".load-wait-card")).includes("Starting model")) throw new Error("missing readable loading stage");
  } finally {
    releaseLoad(); // A failed assertion must not leave a route handler blocked.
  }
  await page.waitForSelector(".load-failure-card", { timeout: 5000 });
  const card = page.locator(".load-failure-card");
  const text = await card.innerText();
  if (!text.includes("Model file not found")) throw new Error("failure card missing message");
  if (!text.includes("Update the model path")) throw new Error("failure card missing action");
  if (!text.includes("model_missing-browser-test")) throw new Error("failure card missing diagnostics id");
  const category = await card.getAttribute("data-failure-category");
  if (category !== "model_missing") throw new Error(`bad category ${category}`);
  // The waiting card is gone (honest loading stage ends with the failure).
  const waiting = await page.locator(".load-wait-card").count();
  if (waiting !== 0) throw new Error("loading wait card survived a failed load");
  // Diagnostics start collapsed, and expand to a bounded JSON dump.
  const details = card.locator(".load-failure-details");
  if (!(await details.isHidden())) throw new Error("diagnostics should start collapsed");
  await card.locator(".load-failure-details-toggle").click();
  if (!(await details.isVisible())) throw new Error("diagnostics did not expand");
  const detailsText = await details.innerText();
  if (!detailsText.includes("/models/missing.gguf")) throw new Error("diagnostics missing path");
  if (detailsText.includes("must-not-leak")) throw new Error("unredacted secret rendered");
  // The redacted marker from the mocked (already-redacted) payload shows.
  if (!detailsText.includes("[REDACTED]")) throw new Error("redaction marker missing");
  // The user turn stays in the transcript for the retry to reuse.
  // Retry button re-attempts: the mock fails deterministically again.
  await card.locator(".load-failure-retry").click();
  await page.waitForSelector(".load-failure-card", { timeout: 5000 });
  await page.waitForFunction(() => !document.querySelector("#input-wrap").classList.contains("generating"));
  // No assistant bubble remains once the failed retry has settled.
  const assistants = await page.locator("#chat-log .message.assistant").count();
  if (assistants !== 0) throw new Error(`assistant bubble appeared for failed send (${assistants})`);
}

export async function testRefreshPreservesEdits({ page, origin }) {
  await openChat(page, origin, { model: "" });
  await choosePaperModel(page, "gemma");
  await page.fill("#message-input", "draft that must survive refresh");
  await page.reload();
  await page.waitForSelector("#model-select option", { state: "attached", timeout: 5000 });
  await page.waitForTimeout(300); // init() restores the draft after models load
  const restoredModel = await page.evaluate(() => sessionStorage.getItem("arc-llama-selected-model"));
  if (restoredModel !== "gemma") throw new Error(`model selection lost after refresh: ${restoredModel}`);
  const restoredDraft = await page.evaluate(() =>
    sessionStorage.getItem("arc-llama-draft")
  );
  if (restoredDraft !== "draft that must survive refresh") {
    throw new Error(`draft not persisted after refresh, got ${JSON.stringify(restoredDraft)}`);
  }
  const inputValue = await page.inputValue("#message-input");
  if (inputValue !== "draft that must survive refresh") {
    throw new Error(`composer did not restore draft, got ${JSON.stringify(inputValue)}`);
  }
}

export async function testDraftSurvivesModelSwitchAndSlashPath({ page, origin }) {
  const sent = [];
  await openChat(page, origin, { model: "gemma" });
  await page.route("**/v1/chat/completions", async route => {
    const body = route.request().postDataJSON();
    sent.push(body.messages[body.messages.length - 1].content);
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
    });
  });
  await page.fill("#message-input", "Keep this draft when switching");
  await choosePaperModel(page, "qwen");
  if ((await page.inputValue("#message-input")) !== "Keep this draft when switching") {
    throw new Error("draft vanished when switching models");
  }
  await page.locator("#send-button").click();
  await page.waitForFunction(() => document.querySelectorAll("#chat-log .message.assistant .content")[0]?.textContent.includes("ok"), undefined, { timeout: 5000 });
  if ((await page.evaluate(() => sessionStorage.getItem("arc-llama-draft"))) !== null) {
    throw new Error("draft key was not cleared after send");
  }
  await choosePaperModel(page, "gemma");
  if ((await page.inputValue("#message-input")) !== "") {
    throw new Error("old draft came back after sending on another model");
  }
  // A message starting with a path like /etc/fstab sends normally instead of failing as an unknown command.
  await choosePaperModel(page, "qwen");
  await page.fill("#message-input", "/etc/fstab check this file");
  await page.locator("#message-input").press("Enter");
  await page.waitForFunction(() => document.querySelectorAll("#chat-log .message.assistant .content")[1]?.textContent.includes("ok"), undefined, { timeout: 5000 });
  if (!sent.includes("/etc/fstab check this file")) {
    throw new Error(`path-prefixed message was not sent: ${JSON.stringify(sent)}`);
  }
}

export async function testKeyboardNavigation({ page, origin }) {
  await openChat(page, origin);
  // Enter sends; Shift+Enter inserts a newline instead.
  await page.focus("#message-input");
  await page.type("#message-input", "first line");
  await page.keyboard.press("Shift+Enter");
  await page.keyboard.type("second line");
  const value = await page.inputValue("#message-input");
  if (!value.includes("\n")) throw new Error("Shift+Enter did not add a newline");
  const assistantBefore = await page.locator("#chat-log .message").count();
  await page.keyboard.press("Enter");
  await page.waitForFunction(
    (n) => document.querySelectorAll("#chat-log .message").length > n,
    assistantBefore,
    { timeout: 5000 }
  );
  // Escape closes the settings panel when open.
  await page.click("#settings-toggle");
  if (!(await page.locator("#settings-panel").evaluate((el) => el.classList.contains("open")))) {
    throw new Error("settings panel did not open");
  }
  await page.keyboard.press("Escape");
  await page.waitForTimeout(120);
  const stillOpen = await page.locator("#settings-panel").evaluate((el) => el.classList.contains("open"));
  if (stillOpen) throw new Error("Escape did not close the settings panel");
}

export async function testSettingsSurviveStatusPoll({ page, origin }) {
  await openChat(page, origin);
  await page.click("#settings-toggle");
  await page.fill("#s-ctx", "16384");
  await page.selectOption("#s-ctk", "f16");
  await page.evaluate(() => document.activeElement.blur());
  await page.evaluate(() => fetchStatus());
  if (await page.inputValue("#s-ctx") !== "16384") throw new Error("status poll erased unsaved context");
  if (await page.inputValue("#s-ctk") !== "f16") throw new Error("status poll erased unsaved KV setting");
  if (!(await page.textContent("#s-fit")).includes("Unsaved")) throw new Error("draft was shown as an applied estimate");
}

export async function testRetrySendsOriginalTurnOnce({ page, origin }) {
  await openChat(page, origin, {model: "gemma"});
  await page.fill("#message-input", "retry this exact message");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".load-failure-card");
  let loads = 0;
  const requests = [];
  await page.route("**/admin/load/gemma", route => {
    loads++;
    return route.fulfill({status: 200, contentType: "application/json", body: JSON.stringify({loaded: true})});
  });
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY});
  });
  await page.locator(".load-failure-retry").click();
  await page.waitForFunction(() => document.querySelector(".message.assistant .content")?.textContent.includes("Hello from arc-llama"));
  if (loads !== 1 || requests.length !== 1) throw new Error("retry did not issue exactly one load and completion");
  const turns = requests[0].messages.filter(m => m.role === "user");
  if (turns.length !== 1 || turns[0].content !== "retry this exact message") throw new Error("retry duplicated or changed the user turn");
  if (await page.locator(".message.user").count() !== 1) throw new Error("retry duplicated the visible user message");
}

export async function testMemoryFitAndSavedSettings({ page, origin }) {
  await openChat(page, origin);
  await page.click("#settings-toggle");
  let fit = ADMIN_STATUS.models[0].vram_estimate;
  await page.route("**/admin/status", route => route.fulfill({
    status: 200, contentType: "application/json",
    body: JSON.stringify({ ...ADMIN_STATUS, models: ADMIN_STATUS.models.map(m => m.name === "qwen" ? { ...m, vram_estimate: fit } : m) }),
  }));
  for (const [estimate, expected] of [
    [fit, "MiB headroom on the assigned GPU"],
    [{ estimated_mb: 25000, headroom_mb: -424, fit: false }, "Reduce context or KV size, or pick a smaller model"],
    [{ estimated_mb: 5200, fit: null }, "GPU capacity unknown; no fit verdict"],
    [null, "not estimated yet"],
  ]) {
    fit = estimate;
    await page.evaluate(() => fetchStatus());
    if (!(await page.locator("#s-fit").isVisible())) throw new Error("memory fit line is hidden");
    if (!(await page.textContent("#s-fit")).includes(expected)) throw new Error(`incorrect memory fit for ${JSON.stringify(fit)}`);
  }
  let edits;
  await page.route("**/admin/models/qwen/edit", route => {
    edits = route.request().postDataJSON();
    fit = { estimated_mb: 6000, headroom_mb: 18576, fit: true };
    return route.fulfill({ status: 200, contentType: "application/json", body: "{}" });
  });
  await page.fill("#s-ctx", "16384");
  await page.click("#s-apply");
  await page.waitForFunction(() => document.querySelector("#s-fit").textContent.includes("18,576"));
  if (edits?.ctx !== 16384) throw new Error("settings were not sent to the server");
  if (await page.locator("#s-apply").isDisabled()) throw new Error("apply button was not restored");
}

export async function testRegenerateAndEdit({ page, origin }) {
  const requests = [];
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await openChat(page, origin);
  await page.fill("#message-input", "first question");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.assistant .turn-action");
  await page.locator(".message.assistant .turn-action", { hasText: "Regenerate" }).click();
  await page.waitForFunction(() => document.querySelectorAll(".message.assistant .turn-action").length === 1);
  if (requests.length !== 2) throw new Error(`expected 2 completions, got ${requests.length}`);
  const second = requests[1].messages;
  if (second.length !== 1 || second[0].content !== "first question") throw new Error("regenerate resent the wrong transcript");
  if (await page.locator(".message.assistant").count() !== 1) throw new Error("regenerate left the old reply visible");
  await page.locator(".message.user .turn-action", { hasText: "Edit" }).click();
  if (await page.inputValue("#message-input") !== "first question") throw new Error("edit did not restore the prompt");
  if (await page.locator(".message.user, .message.assistant").count() !== 0) throw new Error("edit left the old turn visible");
}

export async function testStopKeepsPartialAnswer({ page, origin }) {
  // A stream that sends one chunk and then waits until it is aborted.
  await page.addInitScript(() => {
    const realFetch = window.fetch.bind(window);
    window.fetch = (input, init = {}) => {
      const url = typeof input === "string" ? input : input.url;
      if (!url.endsWith("/v1/chat/completions")) return realFetch(input, init);
      const encoder = new TextEncoder();
      const body = new ReadableStream({
        start(controller) {
          controller.enqueue(encoder.encode('data: {"choices":[{"delta":{"content":"Partial answer"}}]}\n\n'));
          init.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
        },
      });
      return Promise.resolve(new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
    };
  });
  await openChat(page, origin);
  await page.fill("#message-input", "tell me a long story");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelector(".message.assistant .content")?.textContent.includes("Partial answer"));
  if (!(await page.getAttribute("#send-button", "class") || "").includes("stop")) throw new Error("send button did not become a stop button");
  await page.click("#send-button");
  await page.waitForFunction(() => {
    const stopped = document.querySelector(".message.assistant.stopped .stopped-note");
    const send = document.getElementById("send-button");
    const regenerate = [...document.querySelectorAll(".message.assistant .turn-action")]
      .some(action => action.textContent.includes("Regenerate"));
    return stopped && send && !send.classList.contains("stop") && regenerate;
  });
  const text = await page.textContent(".message.assistant .content");
  if (!text.includes("Partial answer")) throw new Error("stopping discarded the partial answer");
  if ((await page.getAttribute("#send-button", "class") || "").includes("stop")) throw new Error("stop mode did not reset");
  if (await page.locator(".message.assistant .turn-action", { hasText: "Regenerate" }).count() !== 1) throw new Error("stopped reply has no Regenerate action");
}

export async function testBudgetShownBeforeSending({ page, origin }) {
  await openChat(page, origin);
  await page.fill("#message-input", "x".repeat(40000));
  await page.waitForFunction(() => document.getElementById("ctx-meter").classList.contains("over-budget"));
  const label = await page.textContent("#ctx-label-left");
  if (!label.startsWith("~") || !label.includes("8,192")) throw new Error(`unexpected budget label: ${label}`);
  await page.fill("#message-input", "short");
  await page.waitForFunction(() => !document.getElementById("ctx-meter").classList.contains("over-budget"));
}

export async function testPresetShapesRequest({ page, origin }) {
  await page.addInitScript(() => {
    localStorage.setItem("arc-llama-presets", JSON.stringify({ qwen: { system: "Answer like a pirate.", temperature: 0.2 } }));
  });
  const requests = [];
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await openChat(page, origin);
  await page.fill("#message-input", "ahoy");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.assistant .turn-action");
  const body = requests[0];
  if (body.messages[0].role !== "system" || body.messages[0].content !== "Answer like a pirate.") throw new Error("preset system prompt missing");
  if (body.temperature !== 0.2) throw new Error(`preset temperature missing: ${body.temperature}`);
  if (await page.locator(".message.system").count() !== 0) throw new Error("system prompt should not render as a message");
}

const PNG_1PX = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
  "base64",
);

export async function testTextAttachmentExtensionFallback({ page, origin }) {
  const requests = [];
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await openChat(page, origin);
  await page.setInputFiles("#pdf-input", {
    name: "settings.toml", mimeType: "", buffer: Buffer.from('folder = "blue"'),
  });
  await page.waitForFunction(() => {
    const chip = document.querySelector(".attachment-chip");
    return chip && !chip.classList.contains("processing") && !chip.classList.contains("error");
  });
  await page.fill("#message-input", "Summarize this file");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.assistant .turn-action");
  const user = requests[0]?.messages.find(message => message.role === "user");
  if (!user?.content.includes("[Attachment: settings.toml]") || !user.content.includes('folder = "blue"')) {
    throw new Error("text extension fallback did not include the attachment content");
  }
}

export async function testPasteImage({ page, origin }) {
  const requests = [];
  await page.route("**/v1/models", route => {
    const models = JSON.parse(JSON.stringify(MODELS));
    models.data[0].metadata.capabilities = ["chat", "completion", "vision"];
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(models) });
  });
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await openChat(page, origin);
  const textPrevented = await page.evaluate(() => {
    const clipboardData = new DataTransfer();
    clipboardData.setData("text/plain", "ordinary text");
    const event = new ClipboardEvent("paste", { clipboardData, bubbles: true, cancelable: true });
    document.querySelector("#message-input").dispatchEvent(event);
    return event.defaultPrevented;
  });
  if (textPrevented || await page.locator(".attachment-chip").count()) throw new Error("text paste was intercepted");
  await page.evaluate(bytes => {
    const clipboardData = new DataTransfer();
    clipboardData.items.add(new File([new Uint8Array(bytes)], "clipboard.png", { type: "image/png" }));
    document.querySelector("#message-input").dispatchEvent(new ClipboardEvent("paste", {
      clipboardData, bubbles: true, cancelable: true,
    }));
  }, Array.from(PNG_1PX));
  await page.waitForFunction(() => {
    const chip = document.querySelector(".attachment-chip");
    return chip && !chip.classList.contains("processing") && !chip.classList.contains("error");
  });
  await page.fill("#message-input", "Describe the pasted image");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.user .message-images img");
  await page.waitForSelector(".message.assistant .turn-action");
  if (!requests[0]?.messages[0]?.content?.some(part => part.type === "image_url" && part.image_url.url.startsWith("data:image/png;base64,"))) {
    throw new Error("clipboard image did not use the existing image payload");
  }
}

export async function testImagesNeedVisionModel({ page, origin }) {
  await openChat(page, origin);
  await page.setInputFiles("#pdf-input", { name: "cat.png", mimeType: "image/png", buffer: PNG_1PX });
  await page.waitForSelector(".attachment-chip.error");
  await page.click(".attachment-chip .remove");

  const requests = [];
  await page.route("**/v1/models", route => {
    const models = JSON.parse(JSON.stringify(MODELS));
    models.data[0].metadata.capabilities = ["chat", "completion", "embedding", "vision"];
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(models) });
  });
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await openChat(page, origin);
  await page.setInputFiles("#pdf-input", { name: "cat.png", mimeType: "image/png", buffer: PNG_1PX });
  await page.waitForFunction(() => {
    const chip = document.querySelector(".attachment-chip");
    return chip && !chip.classList.contains("processing") && !chip.classList.contains("error");
  });
  await page.fill("#message-input", "what is this?");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.user .message-images img");
  await page.waitForSelector(".message.assistant .turn-action");
  const parts = requests[0].messages[0].content;
  if (!Array.isArray(parts) || parts[1]?.type !== "image_url" || !parts[1].image_url.url.startsWith("data:image/png;base64,")) {
    throw new Error("image was not sent as an image_url part");
  }
}

export async function testLargePhotoResizedAndBudgetDropsImageData({ page, origin }) {
  const requests = [];
  const budgetRequests = [];
  await page.route("**/v1/models", route => {
    const models = JSON.parse(JSON.stringify(MODELS));
    models.data[0].metadata.capabilities = ["chat", "completion", "vision"];
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(models) });
  });
  await page.route("**/v1/chat/budget", route => {
    const body = route.request().postDataJSON();
    budgetRequests.push(body);
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        prompt_tokens: 1520,
        reserved_tokens: 1024,
        total_tokens: 2544,
        context_tokens: 8192,
        exact: false,
        reason: "Image/audio tokens are estimated; the runtime tokenizer counts text only.",
        over_budget: false,
      }),
    });
  });
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await openChat(page, origin);

  await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = 4000;
    canvas.height = 3000;
    const ctx = canvas.getContext("2d");
    const grad = ctx.createLinearGradient(0, 0, 4000, 3000);
    grad.addColorStop(0, "#24588a");
    grad.addColorStop(0.5, "#6aa86b");
    grad.addColorStop(1, "#e2a24f");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 4000, 3000);
    for (let i = 0; i < 60; i++) {
      ctx.fillStyle = `rgba(${(i * 37) % 255}, ${(i * 91) % 255}, ${(i * 53) % 255}, 0.5)`;
      ctx.fillRect((i * 193) % 3600, (i * 127) % 2600, 320, 240);
    }
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    const input = document.querySelector("#pdf-input");
    const dt = new DataTransfer();
    dt.items.add(new File([blob], "photo-12mp.png", { type: "image/png" }));
    input.files = dt.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await page.waitForFunction(() => {
    const chip = document.querySelector(".attachment-chip");
    return chip && !chip.classList.contains("processing") && !chip.classList.contains("error");
  });
  await page.waitForFunction(() => {
    const label = document.getElementById("ctx-label-left")?.textContent || "";
    return label.startsWith("~") && label.includes("2,544");
  });
  if (!budgetRequests.length) throw new Error("expected a budget request for the attached image");
  for (const body of budgetRequests) {
    const raw = JSON.stringify(body);
    if (raw.includes("data:image/")) throw new Error("budget request leaked image data");
    const imgParts = (body.messages || []).flatMap(m => Array.isArray(m.content) ? m.content.filter(p => p.type === "image_url") : []);
    if (imgParts.some(p => p.image_url?.url !== "")) throw new Error("budget image_url placeholder was not empty");
  }
  const hasPlaceholder = budgetRequests.some(body =>
    (body.messages || []).some(m => Array.isArray(m.content) && m.content.some(p => p.type === "image_url" && p.image_url?.url === "")),
  );
  if (!hasPlaceholder) throw new Error("budget request omitted empty image_url placeholder");

  await page.fill("#message-input", "Describe this photo");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.user .message-images img");
  await page.waitForSelector(".message.assistant .turn-action");

  const sentUrl = requests[0]?.messages[0]?.content?.find(p => p.type === "image_url")?.image_url?.url || "";
  if (!sentUrl.startsWith("data:image/jpeg;base64,")) {
    throw new Error(`expected opaque 12 MP photo to be sent as JPEG, got ${sentUrl.slice(0, 40)}`);
  }
  const sentBytes = Buffer.from(sentUrl.split(",")[1], "base64").length;
  if (sentBytes >= 1024 * 1024) {
    throw new Error(`expected resized 12 MP photo under 1 MB, got ${sentBytes} bytes`);
  }
  const dims = await page.evaluate(async (url) => {
    const img = new Image();
    img.src = url;
    await img.decode();
    return { width: img.naturalWidth, height: img.naturalHeight };
  }, sentUrl);
  if (Math.max(dims.width, dims.height) > 2048 || dims.width !== 2048 || dims.height !== 1536) {
    throw new Error(`expected resized dimensions 2048x1536, got ${dims.width}x${dims.height}`);
  }
}

export async function testWebpConvertedToJpegOrPng({ page, origin }) {
  const requests = [];
  await page.route("**/v1/models", route => {
    const models = JSON.parse(JSON.stringify(MODELS));
    models.data[0].metadata.capabilities = ["chat", "completion", "vision"];
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(models) });
  });
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await openChat(page, origin);

  const webps = await page.evaluate(() => {
    const make = (alpha) => {
      const c = document.createElement("canvas");
      c.width = 64;
      c.height = 64;
      const ctx = c.getContext("2d");
      if (!alpha) {
        ctx.fillStyle = "#336699";
        ctx.fillRect(0, 0, 64, 64);
      } else {
        ctx.clearRect(0, 0, 64, 64);
        ctx.fillStyle = "rgba(220, 80, 40, 0.8)";
        ctx.fillRect(16, 16, 32, 32);
      }
      return c.toDataURL("image/webp").split(",")[1];
    };
    return { opaque: make(false), transparent: make(true) };
  });

  await page.setInputFiles("#pdf-input", { name: "opaque.webp", mimeType: "image/webp", buffer: Buffer.from(webps.opaque, "base64") });
  await page.waitForFunction(() => {
    const chip = document.querySelector(".attachment-chip");
    return chip && !chip.classList.contains("processing") && !chip.classList.contains("error");
  });
  await page.fill("#message-input", "opaque webp");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.assistant .turn-action");
  const opaqueUrl = requests[0]?.messages.at(-1)?.content?.find(p => p.type === "image_url")?.image_url?.url || "";
  if (!opaqueUrl.startsWith("data:image/jpeg;base64,")) {
    throw new Error(`expected opaque WebP to be converted to JPEG, got ${opaqueUrl.slice(0, 40)}`);
  }

  await page.setInputFiles("#pdf-input", { name: "clear.webp", mimeType: "image/webp", buffer: Buffer.from(webps.transparent, "base64") });
  await page.waitForFunction(() => {
    const chip = document.querySelector(".attachment-chip");
    return chip && !chip.classList.contains("processing") && !chip.classList.contains("error");
  });
  await page.fill("#message-input", "transparent webp");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => {
    const replies = document.querySelectorAll(".message.assistant");
    return replies.length >= 2 && !!replies[replies.length - 1].querySelector(".turn-action");
  });
  const clearUrl = requests[1]?.messages.at(-1)?.content?.find(p => p.type === "image_url")?.image_url?.url || "";
  if (!clearUrl.startsWith("data:image/png;base64,")) {
    throw new Error(`expected transparent WebP to be converted to PNG, got ${clearUrl.slice(0, 40)}`);
  }
}

export async function testChatSingleReplyLifecycle({page,origin}) {
  let releaseLoad, releaseReply;
  const loadGate=new Promise(resolve=>{releaseLoad=resolve;});
  let replyGate=new Promise(resolve=>{releaseReply=resolve;});
  const requests=[];
  await page.route('**/admin/load/gemma',async route=>{
    await loadGate;return route.fulfill({status:200,contentType:'application/json',body:'{"loaded":true}'});
  });
  await page.route('**/v1/chat/completions',async route=>{
    requests.push(route.request().postDataJSON());await replyGate;
    return route.fulfill({status:200,contentType:'text/event-stream',body:ASSISTANT_REPLY});
  });
  try {
    await openChat(page,origin,{model:'gemma'});
    await page.fill('#message-input','First turn');await page.press('#message-input','Enter');
    await page.locator('.message.assistant.load-wait-card .live-activity').waitFor();
    if(await page.locator('.message.assistant').count()!==1 || await page.locator('.message.system').count())throw new Error('loading created a separate response entry');
    await page.locator('.message.assistant').evaluate(node=>{window.__pendingResponse=node;});
    releaseLoad();
    await page.locator('.message.assistant .live-activity').filter({hasText:'Generating'}).waitFor();
    if(!(await page.locator('.message.assistant').evaluate(node=>node===window.__pendingResponse)))throw new Error('loading response was replaced for generation');
    releaseReply();
    await page.locator('.message.assistant .live-activity').waitFor({state:'detached'});
    if(!(await page.locator('.message.assistant').evaluate(node=>node===window.__pendingResponse)))throw new Error('generation response was replaced on completion');
    replyGate=new Promise(resolve=>{releaseReply=resolve;});
    await page.fill('#message-input','Second turn');await page.press('#message-input','Enter');
    await page.locator('.message.assistant .live-activity').filter({hasText:'Generating'}).waitFor();
    if(await page.locator('.message.assistant').count()!==2)throw new Error('send duplicated an assistant response');
    if(await page.locator('.message.assistant').first().locator('.live-activity, #streaming-indicator').count())throw new Error('previous response appears active during the new reply');
    if(await page.locator('.message.assistant .live-activity').count()!==1)throw new Error('multiple active reply indicators');
    releaseReply();
    await page.locator('.message.assistant .live-activity').waitFor({state:'detached'});
    if(requests.length!==2 || requests[1].messages.filter(m=>m.role==='user').length!==2)throw new Error('duplicate generation or user turn');
  } finally {releaseLoad();releaseReply();}
}

// A phone signed in with an API key has no admin token: it chats with a model
// already loaded without calling /admin/load, and an unloaded one points at the PC.
export async function testPhoneChatWithoutAdmin({ page, origin }) {
  const loads = [];
  const adminOnly = route => route.fulfill({ status: 401, contentType: "application/json", body: JSON.stringify({ detail: "Admin token required" }) });
  await page.route("**/admin/session-token", route => route.fulfill({ status: 403, contentType: "application/json", body: "{}" }));
  await page.route("**/admin/status", adminOnly);
  await page.route("**/admin/load/**", route => { loads.push(route.request().url()); return adminOnly(route); });
  await openChat(page, origin);
  await page.fill("#message-input", "hi from the phone");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelector("#chat-log .message.assistant .content")?.textContent.includes("Hello from arc-llama"), null, { timeout: 5000 });
  await openChat(page, origin, { model: "gemma" });
  await page.fill("#message-input", "and this one");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelector(".message.error .content")?.textContent.includes("gemma is not loaded"), null, { timeout: 5000 });
  if (loads.length) throw new Error(`phone called the admin load route: ${loads.join(", ")}`);
}

// Concurrent startup 401s share a single API key dialog, retry once each, and
// handle wrong keys and Cancel without dropping the model list or looping.
export async function testFirstKeyLoadsModelsAfterConcurrent401({ page, origin }) {
  const VALID = "arc_test_valid_key";
  const WRONG = "arc_wrong_key";
  const modelCalls = [];
  const infoCalls = [];
  const adminOnly = route => route.fulfill({ status: 401, contentType: "application/json", body: JSON.stringify({ detail: "Admin token required" }) });

  await page.route("**/admin/session-token", route => route.fulfill({ status: 403, contentType: "application/json", body: "{}" }));
  await page.route("**/admin/status", adminOnly);
  await page.route("**/v1/models", route => {
    const auth = route.request().headers().authorization || "";
    modelCalls.push(auth);
    if (auth === `Bearer ${VALID}`) {
      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          object: "list",
          data: [{ id: "qwen", object: "model", owned_by: "arc-llama", metadata: { loaded: true, ctx: 8192 } }],
        }),
      });
    }
    return route.fulfill({ status: 401, contentType: "application/json", body: JSON.stringify({ error: { code: "invalid_api_key" } }) });
  });
  await page.route("**/v1/agent/info", route => {
    const auth = route.request().headers().authorization || "";
    infoCalls.push(auth);
    if (auth === `Bearer ${VALID}`) {
      return route.fulfill({ status: 403, contentType: "application/json", body: JSON.stringify({ detail: "Admin token required" }) });
    }
    return route.fulfill({ status: 401, contentType: "application/json", body: JSON.stringify({ error: { code: "invalid_api_key" } }) });
  });

  // 1) Valid key after concurrent startup 401s (including a 403 retry on /v1/agent/info).
  await page.goto(`${origin}/chat`, { waitUntil: "domcontentloaded" });
  const dialog = page.locator(".api-key-dialog");
  await dialog.first().waitFor({ state: "visible" });
  await page.waitForTimeout(200);
  if ((await dialog.count()) !== 1) throw new Error(`expected 1 dialog, got ${await dialog.count()}`);
  await dialog.locator("input").fill(VALID);
  await dialog.locator('button[value="save"]').click();
  await page.waitForFunction(() => [...document.querySelectorAll("#model-select option")].some(o => o.value === "qwen"), null, { timeout: 5000 });
  if (await page.locator(".message.error").count()) throw new Error("unexpected error card after entering valid key");
  const modelValidCalls = modelCalls.filter(a => a === `Bearer ${VALID}`).length;
  const infoValidCalls = infoCalls.filter(a => a === `Bearer ${VALID}`).length;
  if (modelValidCalls < 1 || infoValidCalls < 1) throw new Error(`missing retry: models=${JSON.stringify(modelCalls)} info=${JSON.stringify(infoCalls)}`);
  if (modelCalls.filter(a => a === "").length !== 1 || infoCalls.filter(a => a === "").length !== 1) {
    throw new Error(`expected 1 unauthenticated call each: models=${JSON.stringify(modelCalls)} info=${JSON.stringify(infoCalls)}`);
  }
  if ((await page.evaluate(() => localStorage.getItem("arc-llama-api-key"))) !== VALID) {
    throw new Error("valid key was cleared (e.g. by 403 retry on /v1/agent/info)");
  }

  // 2) Wrong key: retries once each, clears key, no loop; next prompt accepts valid key.
  modelCalls.length = 0; infoCalls.length = 0;
  await page.evaluate(() => localStorage.removeItem("arc-llama-api-key"));
  await page.goto(`${origin}/chat`, { waitUntil: "domcontentloaded" });
  await dialog.first().waitFor({ state: "visible" });
  await page.waitForTimeout(200);
  if ((await dialog.count()) !== 1) throw new Error(`expected 1 dialog on wrong-key flow, got ${await dialog.count()}`);
  await dialog.locator("input").fill(WRONG);
  await dialog.locator('button[value="save"]').click();
  await page.waitForTimeout(400);
  if ((await dialog.count()) !== 0) throw new Error("dialog looped after wrong key");
  if ((await page.evaluate(() => localStorage.getItem("arc-llama-api-key"))) !== null) {
    throw new Error("wrong key was not cleared from localStorage");
  }
  if (modelCalls.filter(a => a === `Bearer ${WRONG}`).length !== 1 || infoCalls.filter(a => a === `Bearer ${WRONG}`).length !== 1) {
    throw new Error(`wrong key did not retry once each: models=${JSON.stringify(modelCalls)} info=${JSON.stringify(infoCalls)}`);
  }
  // A subsequent request prompts once again and succeeds with the right key.
  const retryPromise = page.evaluate(() => fetch("/v1/models").then(r => r.status));
  await dialog.first().waitFor({ state: "visible" });
  await dialog.locator("input").fill(VALID);
  await dialog.locator('button[value="save"]').click();
  const retryStatus = await retryPromise;
  if (retryStatus !== 200) throw new Error(`expected 200 after fixing key, got ${retryStatus}`);

  // 3) Cancel: zero retries and no repeat dialog on a subsequent 401.
  modelCalls.length = 0; infoCalls.length = 0;
  await page.evaluate(() => localStorage.removeItem("arc-llama-api-key"));
  await page.goto(`${origin}/chat`, { waitUntil: "domcontentloaded" });
  await dialog.first().waitFor({ state: "visible" });
  await page.waitForTimeout(200);
  if ((await dialog.count()) !== 1) throw new Error(`expected 1 dialog on cancel flow, got ${await dialog.count()}`);
  await dialog.locator('button[value="cancel"]').click();
  await page.waitForTimeout(300);
  if (modelCalls.some(a => a !== "") || infoCalls.some(a => a !== "")) {
    throw new Error(`unexpected retry after cancel: models=${JSON.stringify(modelCalls)} info=${JSON.stringify(infoCalls)}`);
  }
  const afterCancelStatus = await page.evaluate(() => fetch("/v1/models").then(r => r.status));
  if (afterCancelStatus !== 401 || (await dialog.count()) !== 0) {
    throw new Error(`expected silent 401 after cancel, got status=${afterCancelStatus} dialogs=${await dialog.count()}`);
  }
}

export async function testChatEngineSpeedAndCtxEstimates({ page, origin }) {
  await page.addInitScript(() => {
    window.__a9Mode = "exact";
    const origFetch = window.fetch.bind(window);
    window.fetch = async (url, init) => {
      const target = typeof url === "string" ? url : url?.url || "";
      if (!target.includes("/v1/chat/completions")) return origFetch(url, init);
      const mode = window.__a9Mode;
      const enc = new TextEncoder();
      const stream = new ReadableStream({
        async start(ctrl) {
          ctrl.enqueue(enc.encode(`data: ${JSON.stringify({ choices: [{ delta: { content: "hello " } }] })}\n\n`));
          await new Promise(r => setTimeout(r, 120));
          const last = { choices: [{ delta: { content: "world" }, finish_reason: "stop" }] };
          if (mode === "exact") {
            last.timings = { predicted_per_second: 42.5 };
            last.usage = { prompt_tokens: 10, completion_tokens: 20, total_tokens: 30 };
          } else if (mode === "usage-only") {
            last.usage = { prompt_tokens: 10, completion_tokens: 10, total_tokens: 20 };
          }
          ctrl.enqueue(enc.encode(`data: ${JSON.stringify(last)}\n\n`));
          ctrl.enqueue(enc.encode("data: [DONE]\n\n"));
          ctrl.close();
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    };
  });

  await openChat(page, origin);
  const sendAndRead = async (mode, promptText, count) => {
    await page.evaluate((m) => { window.__a9Mode = m; }, mode);
    await page.fill("#message-input", promptText);
    await page.click("#send-button");
    await page.waitForFunction((expected) => document.querySelectorAll(".message.assistant").length >= expected, count);
    await page.waitForFunction(() => !document.querySelector("#send-button")?.classList.contains("stop"));
    return page.evaluate(() => ({
      tps: document.querySelector("#ctx-label-tps")?.textContent || "",
      ctx: document.querySelector("#ctx-label-left")?.textContent || "",
    }));
  };

  // 1) Exact llama.cpp timings: exact number, no '~', exact ctx count.
  const exact = await sendAndRead("exact", "hi exact", 1);
  if (exact.tps !== "42.5 tok/s") throw new Error(`expected exact '42.5 tok/s', got ${JSON.stringify(exact)}`);
  if (exact.ctx.startsWith("~") || !exact.ctx.startsWith("30 / ")) {
    throw new Error(`expected exact ctx meter starting '30 / ', got ${JSON.stringify(exact)}`);
  }

  // 2) Engine with usage only (no timings): estimated '~' speed, exact ctx count.
  const usageOnly = await sendAndRead("usage-only", "hi usage", 2);
  if (!/^~\d+\.\d+ tok\/s$/.test(usageOnly.tps)) {
    throw new Error(`expected estimated '~X.Y tok/s', got ${JSON.stringify(usageOnly)}`);
  }
  if (usageOnly.ctx.startsWith("~") || !usageOnly.ctx.startsWith("20 / ")) {
    throw new Error(`expected exact ctx meter starting '20 / ', got ${JSON.stringify(usageOnly)}`);
  }

  // 3) Engine with no usage and no timings: no speed shown, '~' estimated ctx count.
  const noUsage = await sendAndRead("no-usage", "hi none", 3);
  if (noUsage.tps !== "") throw new Error(`expected empty speed without usage, got ${JSON.stringify(noUsage)}`);
  if (!noUsage.ctx.startsWith("~")) throw new Error(`expected estimated ctx starting '~', got ${JSON.stringify(noUsage)}`);
}

export async function testChatShowsStartupDeviceWarningOnce({ page, origin }) {
  let warning = "0/33 layers were offloaded to the GPU, so the model runs on the CPU";
  await page.route("**/admin/status", route => route.fulfill({
    json: {
      server: { host: "127.0.0.1", port: 11437 },
      gpus: [{ pci_slot: "0000:03:00.0", sycl_index: 0, arch: "battlemage", vram_mb: 24576, name: "Intel Arc Pro B60", backend: "vulkan", enabled: true }],
      models: [{ name: "qwen", display_name: "Qwen 3", loaded: true, state: "ready", gpu_pci_slot: "0000:03:00.0", ctx: 8192, startup_device_warning: warning }],
    },
  }));
  await page.route("**/v1/models", route => route.fulfill({
    json: { data: [{ id: "qwen", object: "model", owned_by: "arc-llama", metadata: { loaded: true, ctx: 8192 } }] },
  }));
  await openChat(page, origin);
  await page.waitForSelector(".device-warning-banner");
  const text = await page.locator(".device-warning-banner").innerText();
  if (!text.includes("0/33 layers") || (!text.includes("System") && !text.includes("arc-llama doctor"))) {
    throw new Error("chat warning missing details or next step: " + text);
  }
  await page.evaluate(() => fetchStatus());
  await page.waitForTimeout(150);
  const count = await page.locator(".device-warning-banner").count();
  if (count !== 1) throw new Error(`expected warning shown once in Chat, got ${count}`);
}

export async function testUnreadableAttachmentsBlockedAndVisible({ page, origin }) {
  const requests = [];
  let pdfMode = "single-422";
  await page.route("**/admin/parse-pdf", route => {
    if (pdfMode === "single-422") {
      return route.fulfill({
        status: 422,
        contentType: "application/json",
        body: JSON.stringify({ detail: "This PDF is pictures only. Attach the pages as images." }),
      });
    }
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ filename: "three-page-scan.pdf", text: "\n  \n" }),
    });
  });
  await page.route("**/v1/chat/completions", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });

  await openChat(page, origin);

  // 1) One-page scanned PDF (server 422) shows visible reason and blocks sending.
  await page.setInputFiles("#pdf-input", { name: "one-page-scan.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4") });
  await page.waitForSelector(".attachment-chip.error .attachment-error");
  const onePageErr = await page.locator(".attachment-chip.error .attachment-error").innerText();
  if (!onePageErr.includes("This PDF is pictures only. Attach the pages as images.")) {
    throw new Error("unexpected 1-page PDF error: " + onePageErr);
  }
  await page.fill("#message-input", "summarize this");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".error-card");
  const blockedNotice = await page.locator(".error-card").last().innerText();
  if (!blockedNotice.includes("Remove one-page-scan.pdf before sending")) {
    throw new Error("unexpected remove-first notice: " + blockedNotice);
  }
  await page.waitForTimeout(100);
  if (requests.length !== 0) throw new Error("1-page failed PDF should not have sent a request");
  if (await page.inputValue("#message-input") !== "summarize this") throw new Error("composer text was cleared on blocked send");
  await page.click(".attachment-chip.error .remove");

  // 2) Three-page scanned PDF returning blank lines only (HTTP 200) is also rejected client-side.
  pdfMode = "three-blank-200";
  await page.setInputFiles("#pdf-input", { name: "three-page-scan.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4") });
  await page.waitForSelector(".attachment-chip.error .attachment-error");
  const threePageErr = await page.locator(".attachment-chip.error .attachment-error").innerText();
  if (!threePageErr.includes("This PDF is pictures only. Attach the pages as images.")) {
    throw new Error("unexpected 3-page PDF error: " + threePageErr);
  }
  await page.press("#message-input", "Enter");
  await page.waitForTimeout(100);
  if (requests.length !== 0) throw new Error("3-page blank PDF should not have sent a request");
  await page.click(".attachment-chip.error .remove");

  // 3) Unsupported file shows visible reason and blocks sending.
  await page.setInputFiles("#pdf-input", { name: "archive.zip", mimeType: "application/zip", buffer: Buffer.from("PK") });
  await page.waitForSelector(".attachment-chip.error .attachment-error");
  const zipErr = await page.locator(".attachment-chip.error .attachment-error").innerText();
  if (!zipErr.includes("Unsupported file type")) throw new Error("unexpected unsupported error: " + zipErr);
  await page.press("#message-input", "Enter");
  await page.waitForTimeout(100);
  if (requests.length !== 0) throw new Error("unsupported file should not have sent a request");
  await page.click(".attachment-chip.error .remove");

  // 4) Mix of good text file and failed scanned PDF stays blocked until the failed chip is removed.
  await page.setInputFiles("#pdf-input", [
    { name: "good.txt", mimeType: "text/plain", buffer: Buffer.from("Useful text content") },
    { name: "bad-scan.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4") },
  ]);
  await page.waitForFunction(() => document.querySelectorAll(".attachment-chip:not(.processing)").length === 2);
  await page.press("#message-input", "Enter");
  await page.waitForTimeout(100);
  if (requests.length !== 0) throw new Error("mixed good+bad attachments should block send");
  await page.click(".attachment-chip.error .remove");
  await page.press("#message-input", "Enter");
  await page.waitForSelector(".message.assistant .turn-action");
  if (requests.length !== 1) throw new Error(`expected 1 request after removing bad chip, got ${requests.length}`);
  const sent = JSON.stringify(requests[0]);
  if (!sent.includes("Useful text content") || sent.includes("bad-scan.pdf")) {
    throw new Error("unexpected mixed attachment payload: " + sent);
  }
}

export async function testChatHidesEmbeddingAndRerankerModels({ page, origin }) {
  await page.route("**/v1/models", route =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        object: "list",
        data: [
          { id: "chat-qwen", object: "model", owned_by: "arc-llama", metadata: { loaded: true, ctx: 8192, capabilities: ["chat", "completion"] } },
          { id: "nomic-embed", object: "model", owned_by: "arc-llama", metadata: { ctx: 2048, capabilities: ["embedding"] } },
          { id: "bge-rerank", object: "model", owned_by: "arc-llama", metadata: { ctx: 2048, capabilities: ["rerank"] } },
          { id: "upstream-plain", object: "model", owned_by: "upstream:lan", metadata: {} },
        ],
      }),
    })
  );
  await page.goto(`${origin}/chat`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => document.querySelectorAll("#model-select option").length > 0, null, { timeout: 5000 });
  const options = await page.$$eval("#model-select option", els => els.map(e => e.value).filter(Boolean));
  if (!options.includes("chat-qwen")) throw new Error("expected chat-qwen in picker: " + JSON.stringify(options));
  if (!options.includes("upstream-plain")) throw new Error("expected upstream-plain in picker: " + JSON.stringify(options));
  if (options.includes("nomic-embed")) throw new Error("embedding model leaked into chat picker: " + JSON.stringify(options));
  if (options.includes("bge-rerank")) throw new Error("reranker model leaked into chat picker: " + JSON.stringify(options));
}

export async function testThinkSwitchAdaptsToModel({ page, origin }) {
  const models = [
    { id: "qwen", object: "model", owned_by: "arc-llama", created: 1, metadata: { display_name: "Qwen", loaded: true, ctx: 8192, thinking_mode: "enable_thinking" } },
    { id: "effort-none", object: "model", owned_by: "arc-llama", created: 2, metadata: { display_name: "Effort None", loaded: true, ctx: 8192, thinking_mode: "effort_none" } },
    { id: "gpt-oss", object: "model", owned_by: "arc-llama", created: 3, metadata: { display_name: "GPT-OSS", loaded: true, ctx: 8192, thinking_mode: "effort_low" } },
    { id: "plain", object: "model", owned_by: "arc-llama", created: 4, metadata: { display_name: "Plain", loaded: true, ctx: 8192, thinking_mode: "none" } },
  ];
  const adminModels = models.map((m) => ({
    name: m.id,
    display_name: m.metadata.display_name,
    path: `/models/${m.id}.gguf`,
    model_file_mb: 4000,
    gpu_pci_slot: "0000:03:00.0",
    port: 18080,
    loaded: true,
    ctx: 8192,
    kv_class: "default",
    aliases: [],
    thinking_mode: m.metadata.thinking_mode,
  }));
  const requests = [];
  const budgets = [];
  let chat = { id: "think-mode-chat", title: "Think mode chat", folder: "default", created_at: 1, updated_at: 1, messages: [], thinking_enabled: true };
  let failSave = false;
  const savedEffortChat = {
    id: "saved-effort-chat",
    title: "Saved effort chat",
    folder: "default",
    created_at: 1,
    updated_at: 1,
    model: "gpt-oss",
    thinking_enabled: false,
    messages: [{ role: "user", content: "earlier" }],
  };
  const json = (body, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });

  await page.route("**/v1/models", (route) => route.fulfill(json({ object: "list", data: models })));
  await page.route("**/admin/status", (route) => route.fulfill(json({ ...ADMIN_STATUS, models: adminModels })));
  await page.route("**/v1/chats", (route) => {
    if (route.request().method() === "GET") return route.fulfill(json({ object: "list", data: [chat, savedEffortChat] }));
    chat = { ...chat, ...route.request().postDataJSON() };
    return route.fulfill(json(chat));
  });
  await page.route("**/v1/chats/think-mode-chat", (route) => {
    if (["PATCH", "PUT"].includes(route.request().method())) {
      if (failSave) return route.fulfill(json({ detail: "disk full" }, 500));
      chat = { ...chat, ...route.request().postDataJSON() };
    }
    return route.fulfill(json(chat));
  });
  await page.route("**/v1/chats/saved-effort-chat", (route) => route.fulfill(json(savedEffortChat)));
  await page.route("**/v1/chat/completions", (route) => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "text/event-stream", body: ASSISTANT_REPLY });
  });
  await page.route("**/v1/chat/budget", (route) => {
    budgets.push(route.request().postDataJSON());
    return route.fulfill(json({ prompt_tokens: 5, reserved_tokens: 1024, total_tokens: 1029, context_tokens: 8192, exact: true }));
  });

  await openChat(page, origin, { model: "qwen" });
  const control = page.locator("#think-control");
  const toggle = page.locator("#think-toggle");
  const label = page.locator("#think-label");

  // 1. enable_thinking: Think visible & checked -> unchecking sends both fields.
  if (!(await control.isVisible())) throw new Error("Think control should be visible for enable_thinking");
  if ((await label.textContent()) !== "Think") throw new Error("Expected Think label for enable_thinking");
  if (!(await toggle.isChecked())) throw new Error("Think should default checked");
  await toggle.uncheck();
  await page.waitForFunction(() => !document.querySelector("#think-toggle").disabled);
  await page.fill("#message-input", "qwen direct");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelectorAll(".message.assistant .turn-action").length > 0 && document.querySelectorAll(".message.assistant").length === 1 && !document.querySelector("#send-button").classList.contains("stop"));
  if (requests[0]?.chat_template_kwargs?.enable_thinking !== false || requests[0]?.reasoning_effort !== "none") {
    throw new Error(`unexpected enable_thinking off payload: ${JSON.stringify(requests[0])}`);
  }
  if (!budgets.some((b) => b.model === "qwen" && b.chat_template_kwargs?.enable_thinking === false && b.reasoning_effort === "none")) {
    throw new Error(`budget missing enable_thinking/reasoning_effort for qwen: ${JSON.stringify(budgets)}`);
  }

  // 2. effort_none: Think visible & still off -> sends reasoning_effort: "none" only.
  await choosePaperModel(page, "effort-none");
  await page.waitForFunction(() => document.getElementById("model-select")?.value === "effort-none");
  if (!(await control.isVisible())) throw new Error("Think control should be visible for effort_none");
  if ((await label.textContent()) !== "Think") throw new Error("Expected Think label for effort_none");
  await page.fill("#message-input", "effort none direct");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelectorAll(".message.assistant .turn-action").length > 0 && document.querySelectorAll(".message.assistant").length === 2 && !document.querySelector("#send-button").classList.contains("stop"));
  if (requests[1]?.reasoning_effort !== "none" || "chat_template_kwargs" in requests[1]) {
    throw new Error(`unexpected effort_none payload: ${JSON.stringify(requests[1])}`);
  }

  // 3. effort_low: label becomes "Think less" (checked because thinkingEnabled is already false),
  // unchecking restores default thinkingEnabled=true, checking sets false and sends reasoning_effort: "low".
  await choosePaperModel(page, "gpt-oss");
  await page.waitForFunction(() => document.getElementById("think-label")?.textContent === "Think less");
  if (!(await control.isVisible())) throw new Error("Think less control should be visible for effort_low");
  if (!(await toggle.isChecked())) throw new Error("Think less should reflect persisted thinkingEnabled=false");
  await toggle.uncheck();
  await page.waitForFunction(() => !document.querySelector("#think-toggle").disabled);
  if (chat.thinking_enabled !== true) throw new Error("Unchecking Think less did not restore thinking_enabled=true");
  await toggle.check();
  await page.waitForFunction(() => !document.querySelector("#think-toggle").disabled);
  if (chat.thinking_enabled !== false) throw new Error("Checking Think less did not persist thinking_enabled=false");
  failSave = true;
  await toggle.uncheck();
  await page.waitForFunction(() => !document.querySelector("#think-toggle").disabled);
  if (!(await toggle.isChecked()) || chat.thinking_enabled !== false) {
    throw new Error("PATCH failure in effort_low did not roll back Think less checkbox");
  }
  failSave = false;
  await page.fill("#message-input", "gpt oss low");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelectorAll(".message.assistant .turn-action").length > 0 && document.querySelectorAll(".message.assistant").length === 3 && !document.querySelector("#send-button").classList.contains("stop"));
  if (requests[2]?.reasoning_effort !== "low" || "chat_template_kwargs" in requests[2]) {
    throw new Error(`unexpected effort_low payload: ${JSON.stringify(requests[2])}`);
  }
  if (!budgets.some((b) => b.model === "gpt-oss" && b.reasoning_effort === "low" && !("chat_template_kwargs" in b))) {
    throw new Error(`budget missing reasoning_effort=low for gpt-oss: ${JSON.stringify(budgets)}`);
  }

  // 4. none: control hidden and sends neither field.
  await choosePaperModel(page, "plain");
  await page.waitForFunction(() => document.getElementById("think-control")?.hidden === true);
  if (await control.isVisible()) throw new Error("Think control must be hidden for non-thinking model");
  await page.fill("#message-input", "plain prompt");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelectorAll(".message.assistant .turn-action").length > 0 && document.querySelectorAll(".message.assistant").length === 4 && !document.querySelector("#send-button").classList.contains("stop"));
  if ("chat_template_kwargs" in requests[3] || "reasoning_effort" in requests[3]) {
    throw new Error(`plain model must omit thinking fields: ${JSON.stringify(requests[3])}`);
  }

  // 5. Loading a saved chat on gpt-oss from plain immediately refreshes control & polarity.
  await page.evaluate(() => localStorage.setItem("arc-llama-chats", JSON.stringify([
    { id: "saved-effort-chat", title: "Saved effort chat", model: "gpt-oss", thinking_enabled: false, messages: [{ role: "user", content: "earlier" }], createdAt: 1, updatedAt: 1 },
  ])));
  await page.reload();
  await page.waitForSelector("#message-input");
  await choosePaperModel(page, "plain");
  await page.waitForFunction(() => document.getElementById("think-control")?.hidden === true);
  await page.click("#history-toggle");
  await page.locator('.h-card[data-id="saved-effort-chat"] .h-card-title').click();
  await page.waitForFunction(() => {
    const ctrl = document.getElementById("think-control");
    const lbl = document.getElementById("think-label");
    const box = document.getElementById("think-toggle");
    return ctrl && !ctrl.hidden && lbl?.textContent === "Think less" && box?.checked === true;
  });
}

export async function testChatFailedReadKeepsMessagesAndRetries({ page, origin }) {
  const json = (body, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  const savedMessages = [
    { role: "user", content: "Old message 1" },
    { role: "assistant", content: "Old message 2" },
    { role: "user", content: "Old message 3" },
    { role: "assistant", content: "Old message 4" },
  ];
  const savedChat = {
    id: "saved-4",
    title: "Saved four",
    folder: "",
    created_at: 1,
    updated_at: 2,
    messages: savedMessages,
    version: 4,
    thinking_enabled: true,
    compaction: null,
  };
  let failRead = true;
  const writes = [];

  await page.addInitScript(() => {
    localStorage.setItem("arc-llama-chats", JSON.stringify([
      {
        id: "browser-only-chat",
        title: "Browser only",
        folder: "",
        model: "qwen",
        createdAt: 1,
        updatedAt: 1,
        onlyHere: true,
        messages: [
          { role: "user", content: "Local note 1" },
          { role: "assistant", content: "Local note 2" },
        ],
      },
    ]));
  });

  await page.route("**/v1/models", (route) => route.fulfill(json(MODELS)));
  await page.route("**/admin/status", (route) => route.fulfill(json(ADMIN_STATUS)));
  await page.route("**/v1/chats", (route) => route.fulfill(json({
    object: "list",
    data: [{ id: savedChat.id, title: savedChat.title, folder: "", created_at: 1, updated_at: 2, message_count: 4, version: 4 }],
  })));
  await page.route("**/v1/chats/saved-4", (route) => {
    if (route.request().method() !== "GET") {
      writes.push(route.request().method());
      return route.fulfill(json({ detail: "unexpected write" }, 500));
    }
    if (failRead) return route.fulfill(json({ detail: "Server restarting" }, 503));
    return route.fulfill(json(savedChat));
  });
  await page.route("**/v1/chats/browser-only-chat", (route) => route.fulfill(json({ detail: "Not found" }, 404)));

  await openChat(page, origin);

  // 1. Failed GET on server chat shows Retry error card and never writes.
  await page.click("#history-toggle");
  await page.locator('.h-card[data-id="saved-4"] .h-card-title').click();
  await page.waitForSelector(".chat-load-error");
  if (!(await page.locator(".chat-load-error button", { hasText: "Retry" }).isVisible())) {
    throw new Error("Failed chat read did not show a visible Retry button");
  }
  if (writes.length !== 0 || savedChat.messages.length !== 4) {
    throw new Error(`Failed read triggered unexpected writes: ${JSON.stringify(writes)}`);
  }

  // 2. An onlyHere browser chat with local messages still opens despite 404.
  await page.click("#history-toggle");
  await page.locator('.h-card[data-id="browser-only-chat"] .h-card-title').click();
  await page.waitForFunction(() => document.body.innerText.includes("Local note 1") && document.body.innerText.includes("Local note 2"));

  // 3. Another failed GET on saved-4 keeps browser-only-chat intact.
  await page.click("#history-toggle");
  await page.locator('.h-card[data-id="saved-4"] .h-card-title').click();
  await page.waitForSelector(".chat-load-error");
  const preserved = await page.evaluate(() => document.body.innerText);
  if (!preserved.includes("Local note 1") || !preserved.includes("Local note 2")) {
    throw new Error("Failed read cleared the currently open chat messages");
  }

  // 4. Clearing the outage and clicking Retry loads all 4 saved messages.
  failRead = false;
  await page.locator(".chat-load-error button", { hasText: "Retry" }).click();
  await page.waitForFunction(() => {
    const text = document.getElementById("chat-log")?.innerText || "";
    return ["Old message 1", "Old message 2", "Old message 3", "Old message 4"].every((m) => text.includes(m));
  });
  if (writes.length !== 0) {
    throw new Error(`Unexpected writes during read/retry: ${JSON.stringify(writes)}`);
  }
}

export async function testChatTwoTabsAndRenameVersioning({ page, origin }) {
  const json = (body, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  const sseFor = (text) =>
    `data: ${JSON.stringify({ id: "cmpl-1", object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: text }, finish_reason: null }] })}\n\n` +
    `data: ${JSON.stringify({ id: "cmpl-1", object: "chat.completion.chunk", choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 } })}\n\n` +
    `data: [DONE]\n\n`;

  const chat = {
    id: "shared-chat",
    title: "Shared chat",
    folder: "",
    created_at: 1,
    updated_at: 2,
    messages: [
      { role: "user", content: "Seed user" },
      { role: "assistant", content: "Seed assistant" },
    ],
    version: 2,
    thinking_enabled: true,
    compaction: null,
  };
  let conflicts = 0;
  let completionsCount = 0;
  let failNextAssistantPatch = false;
  let bumpBeforeNextPut = false;

  const summary = () => ({
    id: chat.id,
    title: chat.title,
    folder: chat.folder,
    created_at: chat.created_at,
    updated_at: chat.updated_at,
    message_count: chat.messages.length,
    version: chat.version,
  });

  const attachRoutes = async (targetPage) => {
    await targetPage.route("**/v1/models", (route) => route.fulfill(json(MODELS)));
    await targetPage.route("**/admin/status", (route) => route.fulfill(json(ADMIN_STATUS)));
    await targetPage.route("**/v1/chats/folders", (route) => route.fulfill(json({ data: [{ name: "", count: 1 }] })));
    await targetPage.route("**/v1/chats", (route) => route.fulfill(json({ object: "list", data: [summary()] })));
    await targetPage.route("**/v1/chats/shared-chat", (route) => {
      const method = route.request().method();
      if (method === "GET") return route.fulfill(json(chat));
      const body = route.request().postDataJSON();
      if (
        method === "PATCH" &&
        failNextAssistantPatch &&
        Array.isArray(body.messages) &&
        body.messages.some((m) => m.role === "assistant")
      ) {
        failNextAssistantPatch = false;
        return route.fulfill(json({ detail: "Temporary write failure" }, 503));
      }
      if (method === "PUT" && bumpBeforeNextPut) {
        bumpBeforeNextPut = false;
        chat.messages = [...chat.messages, { role: "user", content: "Mid-save turn" }];
        chat.version += 1;
        chat.updated_at += 1;
      }
      if (body.expected_version !== undefined && body.expected_version !== chat.version) {
        conflicts += 1;
        return route.fulfill(json({
          detail: `Chat conflict (saved ${chat.version}, expected ${body.expected_version})`,
          code: "chat_conflict",
          chat,
        }, 409));
      }
      if (method === "PATCH") {
        if (body.title !== undefined) chat.title = body.title;
        if (body.folder !== undefined) chat.folder = body.folder;
        if (body.thinking_enabled !== undefined) chat.thinking_enabled = body.thinking_enabled;
        if (body.messages) chat.messages = [...chat.messages, ...body.messages];
      } else if (method === "PUT") {
        if (body.title !== undefined) chat.title = body.title;
        if (body.messages !== undefined) chat.messages = body.messages;
        if (body.compaction !== undefined) chat.compaction = body.compaction;
        if (body.thinking_enabled !== undefined) chat.thinking_enabled = body.thinking_enabled;
      }
      chat.version += 1;
      chat.updated_at += 1;
      return route.fulfill(json(chat));
    });
    await targetPage.route("**/v1/chat/completions", (route) => {
      completionsCount += 1;
      const body = route.request().postDataJSON();
      const lastUser = [...(body.messages || [])].reverse().find((m) => m.role === "user")?.content || "msg";
      return route.fulfill({ status: 200, contentType: "text/event-stream", body: sseFor(`Reply to: ${lastUser}`) });
    });
  };

  const tab2 = await page.context().newPage();
  try {
    await attachRoutes(page);
    await attachRoutes(tab2);

    // Part A: Send -> rename -> send in one tab gives zero 409s.
    await openChat(page, origin);
    await page.click("#history-toggle");
    await page.locator('.h-card[data-id="shared-chat"] .h-card-title').click();
    await page.waitForFunction(() => document.querySelectorAll(".message.user").length === 1);

    const waitTurnSaved = (p, count) => p.waitForFunction(
      (n) => {
        const msgs = document.querySelectorAll(".message.assistant");
        return msgs.length === n && !!msgs[n - 1].querySelector(".turn-action") && !document.querySelector("#send-button").classList.contains("stop");
      },
      count,
    );

    await page.fill("#message-input", "Turn A");
    await page.press("#message-input", "Enter");
    await waitTurnSaved(page, 2);

    await page.click("#history-toggle");
    const rename = page.locator('.h-card[data-id="shared-chat"] .h-rename');
    await rename.click();
    const editor = page.getByRole("textbox", { name: "Chat title", exact: true });
    await editor.fill("Shared Renamed");
    await editor.press("Enter");
    await page.waitForFunction(() => document.querySelector(".h-card-title")?.textContent === "Shared Renamed");
    await page.click("#history-toggle");

    await page.fill("#message-input", "Turn B");
    await page.press("#message-input", "Enter");
    await waitTurnSaved(page, 3);
    if (conflicts !== 0) throw new Error(`Send -> rename -> send caused ${conflicts} conflict(s)`);
    if (chat.title !== "Shared Renamed" || chat.messages.length !== 6) {
      throw new Error(`Unexpected state after Part A: title=${chat.title} len=${chat.messages.length}`);
    }

    // Part B: Two tabs open the same chat; both add turns and both survive.
    await openChat(tab2, origin);
    await tab2.click("#history-toggle");
    await tab2.locator('.h-card[data-id="shared-chat"] .h-card-title').click();
    await tab2.waitForFunction(() => document.querySelectorAll(".message.assistant").length === 3);

    await page.fill("#message-input", "From tab one");
    await page.press("#message-input", "Enter");
    await waitTurnSaved(page, 4);

    const conflictsBeforeTab2 = conflicts;
    await tab2.fill("#message-input", "From tab two");
    await tab2.press("#message-input", "Enter");
    await waitTurnSaved(tab2, 5);
    if (conflicts <= conflictsBeforeTab2) {
      throw new Error("Expected tab2 stale send to hit a 409 conflict and retry");
    }
    const serverTexts = chat.messages.map((m) => m.content);
    for (const expected of ["From tab one", "Reply to: From tab one", "From tab two", "Reply to: From tab two"]) {
      if (!serverTexts.includes(expected)) {
        throw new Error(`Server missing "${expected}": ${JSON.stringify(serverTexts)}`);
      }
    }
    if (chat.messages.length !== 10) {
      throw new Error(`Expected 10 messages after two-tab turns, got ${chat.messages.length}`);
    }

    // Part C1: Stale Regenerate in tab1 hits 409, does not generate or overwrite, and asks user.
    const completionsBeforeRegen = completionsCount;
    await page.locator(".message.assistant .turn-action", { hasText: "Regenerate" }).click();
    await page.waitForSelector(".chat-conflict-card");
    if (completionsCount !== completionsBeforeRegen) {
      throw new Error("Conflicted Regenerate should not call /v1/chat/completions");
    }
    if (chat.messages.length !== 10) {
      throw new Error(`Conflicted Regenerate overwrote server messages: len=${chat.messages.length}`);
    }
    const tab1AfterRegen = await page.locator("#chat-log").innerText();
    if (!tab1AfterRegen.includes("From tab two")) {
      throw new Error("Conflicted Regenerate did not reload the newer chat");
    }
    await page.locator(".chat-conflict-card button", { hasText: "Keep newer chat" }).click();
    await page.waitForFunction(() => !document.querySelector(".chat-conflict-card"));

    // Part C2: Advance server by one turn so tab1 is stale again, then test Edit conflict + draft restore.
    chat.messages = [
      ...chat.messages,
      { role: "user", content: "External turn" },
      { role: "assistant", content: "External reply" },
    ];
    chat.version += 1;
    await page.fill("#message-input", "keep my draft");
    await page.locator(".message.user .turn-action", { hasText: "Edit" }).click();
    await page.waitForSelector(".chat-conflict-card");
    if (chat.messages.length !== 12) {
      throw new Error(`Conflicted Edit overwrote server messages: len=${chat.messages.length}`);
    }
    if ((await page.inputValue("#message-input")) !== "keep my draft") {
      throw new Error("Conflicted Edit did not restore previous composer draft");
    }
    const tab1AfterEdit = await page.locator("#chat-log").innerText();
    if (!tab1AfterEdit.includes("External turn") || !tab1AfterEdit.includes("External reply")) {
      throw new Error("Conflicted Edit did not reload the newer chat");
    }
    if (!(await page.locator(".chat-conflict-card button", { hasText: "Edit latest message" }).isVisible())) {
      throw new Error("Conflicted Edit did not ask user before retrying");
    }
    await page.locator(".chat-conflict-card button", { hasText: "Keep newer chat" }).click();
    await page.waitForFunction(() => !document.querySelector(".chat-conflict-card"));

    // Part D1: PATCH 503 followed by PUT 409 must preserve the assistant reply and retry.
    failNextAssistantPatch = true;
    bumpBeforeNextPut = true;
    await page.fill("#message-input", "Keep reply test");
    await page.press("#message-input", "Enter");
    await waitTurnSaved(page, 7);
    const afterD1Texts = chat.messages.map((m) => m.content);
    if (!afterD1Texts.includes("Mid-save turn") || !afterD1Texts.includes("Reply to: Keep reply test")) {
      throw new Error(`PATCH 503 + PUT 409 dropped a message: ${JSON.stringify(afterD1Texts)}`);
    }
    const tab1AfterD1 = await page.locator("#chat-log").innerText();
    if (!tab1AfterD1.includes("Mid-save turn") || !tab1AfterD1.includes("Reply to: Keep reply test")) {
      throw new Error("Tab 1 did not render both Mid-save turn and retried assistant reply");
    }

    // Part D2: /clear conflict shows newer chat and asks before wiping.
    const countBeforeClear = chat.messages.length;
    chat.messages = [
      ...chat.messages,
      { role: "user", content: "After reload" },
      { role: "assistant", content: "After reply" },
    ];
    chat.version += 1;
    await page.fill("#message-input", "/clear ");
    await page.press("#message-input", "Enter");
    await page.waitForSelector(".chat-conflict-card");
    if (chat.messages.length !== countBeforeClear + 2) {
      throw new Error(`Conflicted /clear wiped server messages: len=${chat.messages.length}`);
    }
    if (!(await page.locator(".chat-conflict-card button", { hasText: "Clear newer chat" }).isVisible())) {
      throw new Error("Conflicted /clear did not ask user before retrying");
    }
    const tab1AfterClear = await page.locator("#chat-log").innerText();
    if (!tab1AfterClear.includes("After reload")) {
      throw new Error("Conflicted /clear did not reload the newer chat");
    }
  } finally {
    await tab2.close();
  }
}

export async function testChatReloadKeepsOpenChatAndPartial({ page, origin }) {
  const json = (body, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  let chat = null;
  let postCount = 0;

  await page.addInitScript(() => {
    const realFetch = window.fetch.bind(window);
    window.fetch = (input, init = {}) => {
      const url = typeof input === "string" ? input : input.url;
      if (!url.endsWith("/v1/chat/completions")) return realFetch(input, init);
      const attempt = Number(sessionStorage.getItem("pg10-stream-attempt") || "0") + 1;
      sessionStorage.setItem("pg10-stream-attempt", String(attempt));
      const enc = new TextEncoder();
      const body = new ReadableStream({
        start(controller) {
          if (attempt === 1) {
            controller.enqueue(enc.encode('data: {"choices":[{"delta":{"content":"Working on the first half..."}}]}\n\n'));
            init.signal?.addEventListener("abort", () => {
              controller.error(new DOMException("aborted", "AbortError"));
            });
            return;
          }
          controller.enqueue(enc.encode('data: {"choices":[{"delta":{"content":"Starting final "}}]}\n\n'));
          window.__finishSecondStream = () => {
            controller.enqueue(enc.encode('data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'));
            controller.enqueue(enc.encode('data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":6,"completion_tokens":4,"total_tokens":10}}\n\n'));
            controller.enqueue(enc.encode("data: [DONE]\n\n"));
            controller.close();
          };
        },
      });
      return Promise.resolve(new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
    };
  });

  await page.route("**/v1/models", (route) => route.fulfill(json(MODELS)));
  await page.route("**/admin/status", (route) => route.fulfill(json({
    ...ADMIN_STATUS,
    models: ADMIN_STATUS.models.map((m) => ({ ...m, loaded: true, state: "ready" })),
  })));
  await page.route("**/v1/chats/folders", (route) => route.fulfill(json({ data: [] })));
  await page.route("**/v1/chats", (route) => {
    if (route.request().method() === "POST") {
      postCount += 1;
      const body = route.request().postDataJSON();
      chat = {
        id: `pg10-chat-${postCount}`,
        title: body.title || "New chat",
        folder: body.folder || "",
        created_at: 1,
        updated_at: 1,
        messages: [],
        version: 1,
        thinking_enabled: body.thinking_enabled !== false,
        compaction: null,
      };
      return route.fulfill(json(chat));
    }
    const list = chat ? [{
      id: chat.id, title: chat.title, folder: chat.folder,
      created_at: chat.created_at, updated_at: chat.updated_at,
      message_count: chat.messages.length, version: chat.version,
    }] : [];
    return route.fulfill(json({ object: "list", data: list }));
  });
  await page.route("**/v1/chats/pg10-chat-*", (route) => {
    const method = route.request().method();
    if (!chat) return route.fulfill(json({ detail: "Not found" }, 404));
    if (method === "GET") return route.fulfill(json(chat));
    const body = route.request().postDataJSON();
    if (body.expected_version !== undefined && body.expected_version !== chat.version) {
      return route.fulfill(json({ detail: "conflict", code: "chat_conflict", chat }, 409));
    }
    if (method === "PATCH") {
      if (body.title !== undefined) chat.title = body.title;
      if (body.messages) chat.messages = [...chat.messages, ...body.messages];
    } else if (method === "PUT") {
      if (body.title !== undefined) chat.title = body.title;
      if (body.messages !== undefined) chat.messages = body.messages;
      if (body.compaction !== undefined) chat.compaction = body.compaction;
      if (body.thinking_enabled !== undefined) chat.thinking_enabled = body.thinking_enabled;
    }
    chat.version += 1;
    chat.updated_at += 1;
    return route.fulfill(json(chat));
  });

  // Part A: ?model=gemma selects gemma, strips ?model= from URL, and reload restores partial "Interrupted" answer.
  await page.goto(`${origin}/chat?model=gemma`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => document.getElementById("model-select")?.value === "gemma" && !new URL(location.href).searchParams.has("model"));

  const firstCheckpoint = page.waitForResponse((r) => r.url().includes("/v1/chats/pg10-chat-1") && r.request().method() === "PUT");
  await page.fill("#message-input", "Tell me a long story");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelector(".message.assistant .content")?.textContent.includes("Working on the first half..."));
  await firstCheckpoint;

  if (chat.messages.length !== 2 || chat.messages[1].status !== "interrupted" || !chat.messages[1].content.includes("Working on the first half...")) {
    throw new Error(`Checkpoint PUT did not persist interrupted partial: ${JSON.stringify(chat.messages)}`);
  }

  await page.reload({ waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => {
    const log = document.getElementById("chat-log")?.innerText || "";
    const note = document.querySelector(".message.assistant .stopped-note")?.textContent || "";
    return log.includes("Tell me a long story") && log.includes("Working on the first half...") && note.includes("Interrupted");
  });

  // Part B: A second answer checkpointed mid-stream replaces "interrupted" on completion and survives reload.
  const secondCheckpoint = page.waitForResponse((r) => r.url().includes("/v1/chats/pg10-chat-1") && r.request().method() === "PUT");
  await page.fill("#message-input", "Finish normally");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => document.querySelectorAll(".message.assistant").length === 2 && document.querySelectorAll(".message.assistant")[1].textContent.includes("Starting final"));
  await secondCheckpoint;
  await page.evaluate(() => window.__finishSecondStream());
  await page.waitForFunction(() => {
    const msgs = document.querySelectorAll(".message.assistant");
    return msgs.length === 2 && !!msgs[1].querySelector(".turn-action") && msgs[1].textContent.includes("Starting final answer");
  });
  if (chat.messages.length !== 4 || chat.messages[3].status !== undefined || chat.messages[3].content !== "Starting final answer") {
    throw new Error(`Final save did not cleanly replace partial checkpoint: ${JSON.stringify(chat.messages)}`);
  }

  await page.reload({ waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => {
    const msgs = document.querySelectorAll(".message.assistant");
    return msgs.length === 2 && msgs[1].textContent.includes("Starting final answer") && !msgs[1].querySelector(".stopped-note");
  });

  // Part C: Navigating with ?model=qwen starts a new empty chat on qwen and strips only ?model=.
  await page.goto(`${origin}/chat?model=qwen&tab=note#top`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => {
    const u = new URL(location.href);
    return document.getElementById("model-select")?.value === "qwen" &&
      !u.searchParams.has("model") &&
      u.searchParams.get("tab") === "note" &&
      u.hash === "#top" &&
      document.querySelectorAll("#chat-log .message.user").length === 0;
  });
}

export async function testChatTitlesNoEmptiesAndNewFolder({ page, origin }) {
  const json = (body, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  const chats = [
    {
      id: "default-titled",
      title: "New chat",
      folder: "",
      created_at: 1,
      updated_at: 1,
      messages: [],
      version: 1,
      thinking_enabled: true,
      compaction: null,
    },
  ];
  let postCount = 0;
  const patches = [];

  const folderCounts = () => {
    const counts = new Map();
    for (const c of chats) counts.set(c.folder || "", (counts.get(c.folder || "") || 0) + 1);
    return [...counts].map(([name, count]) => ({ name, count })).sort((a, b) => a.name.localeCompare(b.name));
  };

  await page.route("**/v1/models", (route) => route.fulfill(json(MODELS)));
  await page.route("**/admin/status", (route) => route.fulfill(json({
    ...ADMIN_STATUS,
    models: ADMIN_STATUS.models.map((m) => ({ ...m, loaded: true, state: "ready" })),
  })));
  await page.route("**/v1/chats/folders", (route) => route.fulfill(json({ data: folderCounts() })));
  await page.route("**/v1/chats", (route) => {
    if (route.request().method() === "POST") {
      postCount += 1;
      const body = route.request().postDataJSON();
      const created = {
        id: `pg15-chat-${postCount}`,
        title: body.title || "Untitled chat",
        folder: body.folder || "",
        created_at: 10 + postCount,
        updated_at: 10 + postCount,
        messages: [],
        version: 1,
        thinking_enabled: body.thinking_enabled !== false,
        compaction: null,
      };
      chats.unshift(created);
      return route.fulfill(json(created));
    }
    const list = chats.map((c) => ({
      id: c.id, title: c.title, folder: c.folder,
      created_at: c.created_at, updated_at: c.updated_at,
      message_count: c.messages.length, version: c.version,
    }));
    return route.fulfill(json({ object: "list", data: list }));
  });
  await page.route("**/v1/chats/*", (route) => {
    const url = new URL(route.request().url());
    const id = decodeURIComponent(url.pathname.split("/").pop());
    if (id === "folders") return route.fallback();
    const chat = chats.find((c) => c.id === id);
    if (!chat) return route.fulfill(json({ detail: "Not found" }, 404));
    const method = route.request().method();
    if (method === "GET") return route.fulfill(json(chat));
    const body = route.request().postDataJSON();
    if (body.expected_version !== undefined && body.expected_version !== chat.version) {
      return route.fulfill(json({ detail: "conflict", code: "chat_conflict", chat }, 409));
    }
    if (method === "PATCH") {
      patches.push({ id, ...body });
      if (body.title !== undefined) chat.title = body.title;
      if (body.folder !== undefined) chat.folder = body.folder;
      if (body.thinking_enabled !== undefined) chat.thinking_enabled = body.thinking_enabled;
      if (body.messages) chat.messages = [...chat.messages, ...body.messages];
    } else if (method === "PUT") {
      if (body.title !== undefined) chat.title = body.title;
      if (body.messages !== undefined) chat.messages = body.messages;
      if (body.compaction !== undefined) chat.compaction = body.compaction;
      if (body.thinking_enabled !== undefined) chat.thinking_enabled = body.thinking_enabled;
    }
    chat.version += 1;
    chat.updated_at += 1;
    return route.fulfill(json(chat));
  });

  await openChat(page, origin);

  // 1. Clicking New Chat 5 times creates zero empty chats.
  for (let i = 0; i < 5; i++) {
    await page.click("#history-toggle");
    await page.click("#h-new");
  }
  if (postCount !== 0 || chats.length !== 1) {
    throw new Error(`New Chat created empty chats: postCount=${postCount} total=${chats.length}`);
  }

  // 2a. First message creates the chat titled from that message.
  await page.fill("#message-input", "Plan the weekend hike");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => !!document.querySelector(".message.assistant .turn-action"));
  if (postCount !== 1) throw new Error(`Expected 1 POST after first message, got ${postCount}`);
  const firstChat = chats.find((c) => c.id === "pg15-chat-1");
  if (!firstChat || firstChat.title !== "Plan the weekend hike") {
    throw new Error(`Unexpected first chat title: ${JSON.stringify(firstChat)}`);
  }

  // 2b. Opening a pre-existing "New chat" and sending updates its title.
  await page.click("#history-toggle");
  await page.locator('.h-card[data-id="default-titled"] .h-card-title').click();
  await page.waitForFunction(() => document.querySelectorAll(".message.user").length === 0);
  await page.fill("#message-input", "Replace default title");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => !!document.querySelector(".message.assistant .turn-action"));
  const defaultChat = chats.find((c) => c.id === "default-titled");
  if (!defaultChat || defaultChat.title !== "Replace default title") {
    throw new Error(`Default chat title was not replaced: ${JSON.stringify(defaultChat)}`);
  }

  // 3. New folder WITH a chat open moves that chat there.
  await page.click("#history-toggle");
  page.once("dialog", (d) => d.accept("Trips"));
  await page.click("#h-new-folder");
  await page.waitForFunction(() => document.getElementById("h-folder")?.value === "Trips");
  if (defaultChat.folder !== "Trips" || !patches.some((p) => p.id === "default-titled" && p.folder === "Trips")) {
    throw new Error(`New folder did not move open chat: folder=${defaultChat.folder} patches=${JSON.stringify(patches)}`);
  }
  const tripsCards = await page.locator("#h-list .h-card-title").allTextContents();
  if (!tripsCards.includes("Replace default title")) {
    throw new Error(`History Trips filter missing moved chat: ${JSON.stringify(tripsCards)}`);
  }

  // 4. New folder WITHOUT a chat open keeps the folder pending and assigns it on first message.
  await page.click("#h-new");
  if (postCount !== 1) throw new Error(`New Chat after folder created a POST: ${postCount}`);
  await page.click("#history-toggle");
  page.once("dialog", (d) => d.accept("WorkNotes"));
  await page.click("#h-new-folder");
  await page.waitForFunction(() => document.getElementById("h-folder")?.value === "WorkNotes");
  if (postCount !== 1) throw new Error(`New folder with no chat open should not POST: ${postCount}`);

  // Close & reopen History so loadFolders() runs; pending folder must remain selected.
  await page.click("#history-toggle");
  const foldersRefreshed = page.waitForResponse((r) => new URL(r.url()).pathname === "/v1/chats/folders");
  await page.click("#history-toggle");
  await foldersRefreshed;
  await page.waitForFunction(() => [...document.getElementById("h-folder").options].some((o) => o.value === "WorkNotes") && document.getElementById("h-folder").value === "WorkNotes");

  const createdFoldersRefresh = page.waitForResponse((r) => new URL(r.url()).pathname === "/v1/chats/folders");
  await page.fill("#message-input", "Draft quarterly roadmap");
  await page.press("#message-input", "Enter");
  await createdFoldersRefresh;
  await page.waitForFunction(() => !!document.querySelector(".message.assistant .turn-action"));
  if (postCount !== 2) throw new Error(`Expected 2nd POST in WorkNotes, got ${postCount}`);
  const workChat = chats.find((c) => c.id === "pg15-chat-2");
  if (!workChat || workChat.folder !== "WorkNotes" || workChat.title !== "Draft quarterly roadmap") {
    throw new Error(`Unexpected WorkNotes chat: ${JSON.stringify(workChat)}`);
  }
  const workOptText = await page.locator('#h-folder option[value="WorkNotes"]').textContent();
  if (!workOptText?.includes("(1)")) {
    throw new Error(`Expected WorkNotes (1) after first send, got ${JSON.stringify(workOptText)}`);
  }
}

export async function testChatHistoryShowsAllAndRestoresModel({ page, origin }) {
  const json = (body, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  const chats = Array.from({ length: 120 }, (_, i) => {
    const num = String(i + 1).padStart(3, "0");
    return {
      id: `chat-${num}`,
      title: `History chat ${num}`,
      folder: "",
      model: i === 119 ? "gemma" : "qwen",
      created_at: 1000 - i,
      updated_at: 1000 - i,
      version: 1,
      thinking_enabled: true,
      compaction: null,
      messages: [{ role: "user", content: `Prompt from ${num}` }],
    };
  });
  const puts = [];

  await page.route("**/v1/models", (route) => route.fulfill(json(MODELS)));
  await page.route("**/admin/status", (route) => route.fulfill(json({
    ...ADMIN_STATUS,
    models: ADMIN_STATUS.models.map((m) => ({ ...m, loaded: true, state: "ready" })),
  })));
  await page.route("**/v1/chats/folders", (route) => route.fulfill(json({ data: [{ name: "", count: chats.length }] })));
  await page.route("**/v1/chats", (route) => route.fulfill(json({
    object: "list",
    data: chats.map((c) => ({
      id: c.id, title: c.title, folder: c.folder, model: c.model,
      created_at: c.created_at, updated_at: c.updated_at,
      message_count: c.messages.length, version: c.version,
    })),
  })));
  await page.route("**/v1/chats/chat-*", (route) => {
    const id = route.request().url().split("/").pop();
    const chat = chats.find((c) => c.id === id);
    if (!chat) return route.fulfill(json({ detail: "Not found" }, 404));
    const method = route.request().method();
    if (method === "GET") return route.fulfill(json(chat));
    const body = route.request().postDataJSON();
    if (body.expected_version !== undefined && body.expected_version !== chat.version) {
      return route.fulfill(json({ detail: "conflict", code: "chat_conflict", chat }, 409));
    }
    if (method === "PATCH") {
      if (body.title !== undefined) chat.title = body.title;
      if (body.model !== undefined) chat.model = body.model;
      if (body.messages) chat.messages = [...chat.messages, ...body.messages];
    } else if (method === "PUT") {
      puts.push({ id, ...body });
      if (body.title !== undefined) chat.title = body.title;
      if (body.model !== undefined) chat.model = body.model;
      if (body.messages !== undefined) chat.messages = body.messages;
    }
    chat.version += 1;
    chat.updated_at = Math.max(...chats.map((c) => c.updated_at)) + 1;
    return route.fulfill(json(chat));
  });

  // Fresh browser (empty localStorage), open with default model qwen.
  await openChat(page, origin, { model: "qwen" });
  await page.waitForFunction(() => JSON.parse(localStorage.getItem("arc-llama-chats") || "[]").length === 50);

  await page.click("#history-toggle");
  await page.waitForFunction(() => document.querySelectorAll("#h-list .h-card").length === 50);
  if ((await page.locator(".h-show-older").textContent()) !== "Show older (70 more)") {
    throw new Error(`Unexpected first Show older label: ${await page.locator(".h-show-older").textContent()}`);
  }

  await page.click(".h-show-older");
  await page.waitForFunction(() => document.querySelectorAll("#h-list .h-card").length === 100);
  const focusAfterFirst = await page.evaluate(() => document.activeElement?.getAttribute("data-id"));
  if (focusAfterFirst !== "chat-051") {
    throw new Error(`Expected focus on chat-051 after first Show older click, got ${JSON.stringify(focusAfterFirst)}`);
  }
  if ((await page.locator(".h-show-older").textContent()) !== "Show older (20 more)") {
    throw new Error(`Unexpected second Show older label: ${await page.locator(".h-show-older").textContent()}`);
  }

  await page.click(".h-show-older");
  await page.waitForFunction(() => document.querySelectorAll("#h-list .h-card").length === 120);
  const focusAfterSecond = await page.evaluate(() => document.activeElement?.getAttribute("data-id"));
  if (focusAfterSecond !== "chat-101") {
    throw new Error(`Expected focus on chat-101 after second Show older click, got ${JSON.stringify(focusAfterSecond)}`);
  }
  if ((await page.locator(".h-show-older").count()) !== 0) {
    throw new Error("Show older button should disappear once all 120 chats are visible");
  }
  const oldestMeta = await page.locator('.h-card[data-id="chat-120"] .h-card-meta').textContent();
  if (!oldestMeta?.includes("gemma") || oldestMeta.includes("unknown")) {
    throw new Error(`Oldest chat card did not display saved model gemma: ${JSON.stringify(oldestMeta)}`);
  }
  const storedCount1 = await page.evaluate(() => JSON.parse(localStorage.getItem("arc-llama-chats") || "[]").length);
  if (storedCount1 !== 50) {
    throw new Error(`Expected localStorage cap of 50 chats, got ${storedCount1}`);
  }

  // Opening chat-120 in a fresh browser switches to its saved model (gemma) and loads its prompt.
  await page.locator('.h-card[data-id="chat-120"] .h-card-title').click();
  await page.waitForFunction(() => document.getElementById("model-select")?.value === "gemma" && document.getElementById("chat-log")?.innerText.includes("Prompt from 120"));

  // Sending a message must keep model="gemma" and must not trim the in-memory list back to 50.
  await page.fill("#message-input", "Follow up on oldest");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => !!document.querySelector(".message.assistant .turn-action"));
  if (!puts.some((p) => p.id === "chat-120" && p.model === "gemma")) {
    throw new Error(`PUT did not persist model gemma: ${JSON.stringify(puts)}`);
  }
  const storedCount2 = await page.evaluate(() => JSON.parse(localStorage.getItem("arc-llama-chats") || "[]").length);
  if (storedCount2 !== 50) {
    throw new Error(`Expected localStorage cap of 50 chats after send, got ${storedCount2}`);
  }

  await page.click("#history-toggle");
  await page.waitForFunction(() => document.querySelectorAll("#h-list .h-card").length === 120);
  if ((await page.locator('.h-card[data-id="chat-119"]').count()) !== 1) {
    throw new Error("Sending a message truncated chat-119 out of the in-memory history list");
  }
}

export async function testPg17ChatLiveModelsAndConnection({ page, origin }) {
  const json = (status, body) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  let modelsPayload = [
    { id: "qwen", object: "model", owned_by: "arc-llama", created: 1, metadata: { display_name: "Qwen 3", loaded: true, ctx: 8192 } },
    { id: "gemma", object: "model", owned_by: "arc-llama", created: 2, metadata: { display_name: "Gemma", loaded: false, ctx: 4096 } },
  ];
  let statusModels = [
    { name: "qwen", display_name: "Qwen 3", loaded: true, state: "ready", ctx: 8192, gpu_pci_slot: "0000:03:00.0", file_readiness: { available: true } },
    { name: "gemma", display_name: "Gemma", loaded: false, state: "idle", ctx: 4096, gpu_pci_slot: "0000:03:00.0", file_readiness: { available: true } },
  ];
  let statusMode = "ok";
  let modelsMode = "ok";
  let modelsCalls = 0;
  let hangResolve = null;

  await page.route("**/v1/models", async route => {
    modelsCalls += 1;
    if (modelsMode === "503") return route.fulfill(json(503, { detail: "down" }));
    if (modelsMode === "401") return route.fulfill(json(401, { detail: "denied" }));
    if (modelsMode === "403") return route.fulfill(json(403, { detail: "forbidden" }));
    return route.fulfill(json(200, { object: "list", data: modelsPayload }));
  });
  await page.route("**/admin/status", async route => {
    if (statusMode === "hang") {
      await new Promise(resolve => {
        hangResolve = resolve;
        setTimeout(resolve, 12000);
      });
      return route.abort("aborted").catch(() => {});
    }
    if (statusMode === "401") return route.fulfill(json(401, { detail: "denied" }));
    if (statusMode === "403") return route.fulfill(json(403, { detail: "forbidden" }));
    if (statusMode === "503") return route.fulfill(json(503, { detail: "down" }));
    return route.fulfill(json(200, {
      server: { host: "127.0.0.1", port: 11437, single_resident: true, auto_tune: false },
      gpus: [{ pci_slot: "0000:03:00.0", sycl_index: 0, arch: "battlemage", vram_mb: 24576, name: "Arc Pro B60", enabled: true }],
      models: statusModels,
      upstreams: [],
    }));
  });

  // 1. Start from /chat?model=qwen&settings=1; close settings, pick gemma, enter draft.
  await page.goto(`${origin}/chat?model=qwen&settings=1`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => document.getElementById("model-select")?.value === "qwen");
  await page.waitForFunction(() => document.getElementById("settings-panel")?.classList.contains("open"));
  await page.click("#settings-toggle");
  await page.waitForFunction(() => !document.getElementById("settings-panel")?.classList.contains("open"));
  await page.click("#paper-model-pill");
  await page.click('.paper-model-option[data-model="gemma"]');
  await page.fill("#message-input", "Keep my unsent draft");
  await page.waitForFunction(() => document.getElementById("model-select")?.value === "gemma");
  await page.evaluate(() => fetchStatus());

  // 2. Add llama-new: appears in picker without reverting to ?model=qwen, reopening settings, or losing draft.
  modelsPayload = [
    ...modelsPayload,
    { id: "llama-new", object: "model", owned_by: "arc-llama", created: 3, metadata: { display_name: "Llama New", loaded: false, ctx: 8192 } },
  ];
  statusModels = [
    ...statusModels,
    { name: "llama-new", display_name: "Llama New", loaded: false, state: "idle", ctx: 8192, gpu_pci_slot: "0000:03:00.0", file_readiness: { available: true } },
  ];
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => [...document.querySelectorAll("#model-select option")].some(o => o.value === "llama-new"));
  const afterAdd = await page.evaluate(() => ({
    selected: document.getElementById("model-select").value,
    settingsOpen: document.getElementById("settings-panel").classList.contains("open"),
    draft: document.getElementById("message-input").value,
    hasInPaper: [...document.querySelectorAll(".paper-model-option")].some(b => b.dataset.model === "llama-new"),
  }));
  if (afterAdd.selected !== "gemma" || afterAdd.settingsOpen || afterAdd.draft !== "Keep my unsent draft" || !afterAdd.hasInPaper) {
    throw new Error(`unexpected state after model add: ${JSON.stringify(afterAdd)}`);
  }

  // 3. Remove gemma: notice names gemma and newly picked model, draft preserved.
  modelsPayload = modelsPayload.filter(m => m.id !== "gemma");
  statusModels = statusModels.filter(m => m.name !== "gemma");
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => !document.getElementById("model-change-notice").hidden);
  const noticeText = await page.textContent("#model-change-notice");
  const newSel = await page.inputValue("#model-select");
  if (!noticeText?.includes("gemma") || !noticeText?.includes(newSel)) {
    throw new Error(`notice missing model names: notice=${noticeText} selected=${newSel}`);
  }
  if ((await page.inputValue("#message-input")) !== "Keep my unsent draft") {
    throw new Error("draft was lost when picked model disappeared");
  }

  // 4. Missing-file model + upstream model cause zero extra /v1/models polls until file returns.
  modelsPayload = [
    ...modelsPayload,
    { id: "gone-file", object: "model", owned_by: "arc-llama", created: 4, metadata: { display_name: "Gone", loaded: false, ctx: 4096, missing: true } },
    { id: "remote-1", object: "model", owned_by: "upstream:lan", created: 5, metadata: { display_name: "Remote 1", loaded: true, ctx: 8192 } },
  ];
  statusModels = [
    ...statusModels,
    { name: "gone-file", display_name: "Gone", loaded: false, state: "idle", ctx: 4096, gpu_pci_slot: "0000:03:00.0", file_readiness: { available: false } },
  ];
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => [...document.querySelectorAll("#model-select option")].some(o => o.value === "remote-1"));
  const beforeQuiet = modelsCalls;
  await page.evaluate(async () => {
    await fetchStatus();
    await fetchStatus();
    await fetchStatus();
  });
  if (modelsCalls !== beforeQuiet) {
    throw new Error(`expected zero extra /v1/models polls with missing file + upstream, got ${modelsCalls - beforeQuiet}`);
  }
  modelsPayload = modelsPayload.map(m => m.id === "gone-file" ? { ...m, metadata: { ...m.metadata, missing: false } } : m);
  statusModels = statusModels.map(m => m.name === "gone-file" ? { ...m, file_readiness: { available: true } } : m);
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => [...document.querySelectorAll("#model-select option")].some(o => o.value === "gone-file"));
  if (modelsCalls !== beforeQuiet + 1) {
    throw new Error(`expected 1 /v1/models fetch when missing file returned, got ${modelsCalls - beforeQuiet}`);
  }

  // 5. 401/403 do not count as failures; two 503s show banner + Offline pill; recovery clears both.
  statusMode = "401";
  await page.evaluate(() => fetchStatus());
  statusMode = "403";
  await page.evaluate(() => fetchStatus());
  if (!(await page.locator("#connection-banner").isHidden())) {
    throw new Error("401/403 on /admin/status incorrectly marked server unreachable");
  }
  statusMode = "503";
  await page.evaluate(() => fetchStatus());
  if (!(await page.locator("#connection-banner").isHidden())) {
    throw new Error("banner appeared after only 1 failed check");
  }
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => !document.getElementById("connection-banner").hidden);
  const banner = await page.textContent("#connection-banner");
  const pillState = await page.textContent(".paper-model-state");
  const statusLbl = await page.textContent("#status-text");
  if (!banner?.includes("Can't reach Arc Llama") || pillState !== "Offline" || statusLbl !== "Can't reach Arc Llama") {
    throw new Error(`bad offline UI: banner=${banner} pill=${pillState} status=${statusLbl}`);
  }
  if ((await page.locator(".message.error").count()) !== 0) {
    throw new Error("poll failures added error cards to chat log");
  }
  // A 401/403 reply after an outage proves the server answered and must clear the banner.
  statusMode = "403";
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.getElementById("connection-banner").hidden);
  // Go offline again, then recover to 200 and verify Running / ready.
  statusMode = "503";
  await page.evaluate(() => fetchStatus());
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => !document.getElementById("connection-banner").hidden);
  statusMode = "ok";
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.getElementById("connection-banner").hidden);
  if ((await page.textContent(".paper-model-state")) !== "Running" || (await page.textContent("#status-text")) !== "ready") {
    throw new Error("paper pill or status-text did not recover to Running / ready");
  }

  // file_readiness true -> false on picked model removes it and shows notice; null/reordered/duplicate status handled.
  modelsPayload = modelsPayload.map(m => m.id === "qwen" ? { ...m, metadata: { ...m.metadata, missing: true } } : m);
  statusModels = statusModels.map(m => m.name === "qwen" ? { ...m, file_readiness: { available: false } } : m);
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => !document.getElementById("model-change-notice").hidden);
  if (!(await page.textContent("#model-change-notice"))?.includes("qwen")) {
    throw new Error("missing-file transition on picked model did not announce switch");
  }
  const beforeNoisy = modelsCalls;
  statusModels = [
    ...statusModels.slice().reverse(),
    statusModels[0],
  ];
  await page.evaluate(() => fetchStatus());
  await page.evaluate(() => fetchStatus());
  if (modelsCalls !== beforeNoisy) {
    // Reorder + duplicate of identical signature must stabilize after at most 1 sync, not loop.
    const afterFirst = modelsCalls;
    await page.evaluate(() => fetchStatus());
    await page.evaluate(() => fetchStatus());
    if (modelsCalls !== afterFirst) throw new Error("reordered/duplicate status models polled /v1/models repeatedly");
  }
  // Restore qwen and clean statusModels before hang/phone/restart checks.
  modelsPayload = modelsPayload.map(m => m.id === "qwen" ? { ...m, metadata: { ...m.metadata, missing: false } } : m);
  statusModels = statusModels.filter((m, idx, arr) => arr.findIndex(x => x.name === m.name) === idx)
    .map(m => m.name === "qwen" ? { ...m, file_readiness: { available: true } } : m);
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => [...document.querySelectorAll("#model-select option")].some(o => o.value === "qwen"));

  // 10s hang timeout counts as a failed check (paired with 1 503 -> banner shown).
  statusMode = "hang";
  const t0 = Date.now();
  await page.evaluate(() => fetchStatus());
  const waited = Date.now() - t0;
  if (hangResolve) { hangResolve(); hangResolve = null; }
  if (waited < 9500 || waited > 13000) {
    throw new Error(`expected ~10s poll timeout abort, took ${waited}ms`);
  }
  statusMode = "503";
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => !document.getElementById("connection-banner").hidden);
  statusMode = "ok";
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.getElementById("connection-banner").hidden);

  // 6. Phone path (no admin token): /admin/status 401 -> refreshLoadedFromModels handles add/remove/reorder/ensureModelLoaded/offline/401.
  await page.route("**/admin/session-token", route => route.fulfill(json(403, {})));
  await page.evaluate(() => sessionStorage.setItem("arc-llama-selected-model", "qwen"));
  statusMode = "401";
  modelsMode = "ok";
  await page.goto(`${origin}/chat`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => document.getElementById("model-select")?.value === "qwen");
  await page.fill("#message-input", "Phone draft");
  // Reorder only: must not rebuild select or clear notice; ensureModelLoaded re-reads refreshed loaded state.
  modelsPayload = [
    ...modelsPayload.slice().reverse().map(m => m.id === "qwen" ? { ...m, metadata: { ...m.metadata, loaded: true } } : m),
    { id: "phone-added", object: "model", owned_by: "arc-llama", created: 6, metadata: { display_name: "Phone Added", loaded: false, ctx: 4096 } },
  ];
  await page.evaluate(() => {
    const cur = models.find(m => m.id === "qwen");
    if (cur) cur.loaded = false;
    return ensureModelLoaded();
  });
  await page.waitForFunction(() => [...document.querySelectorAll("#model-select option")].some(o => o.value === "phone-added"));
  modelsPayload = modelsPayload.filter(m => m.id !== "qwen");
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => !document.getElementById("model-change-notice").hidden);
  const phoneNotice = await page.textContent("#model-change-notice");
  const phoneDraft = await page.inputValue("#message-input");
  if (!phoneNotice?.includes("qwen") || phoneDraft !== "Phone draft") {
    throw new Error(`phone removal notice or draft preservation failed: notice=${JSON.stringify(phoneNotice)} draft=${JSON.stringify(phoneDraft)}`);
  }
  modelsMode = "401";
  const p401 = page.evaluate(() => fetchStatus());
  await page.locator('.api-key-dialog button[value="cancel"]').waitFor({ state: "visible" });
  await page.locator('.api-key-dialog button[value="cancel"]').click();
  await p401;
  modelsMode = "403";
  await page.evaluate(() => fetchStatus());
  if (!(await page.locator("#connection-banner").isHidden())) {
    throw new Error("phone 401/403 on /v1/models marked server unreachable");
  }
  modelsMode = "503";
  await page.evaluate(() => fetchStatus());
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => !document.getElementById("connection-banner").hidden);
  if ((await page.textContent(".paper-model-state")) !== "Offline" || (await page.locator(".message.error").count()) !== 0) {
    throw new Error("phone offline banner/pill check failed");
  }
  modelsMode = "ok";
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.getElementById("connection-banner").hidden);
  if ((await page.textContent(".paper-model-state")) === "Offline") {
    throw new Error("phone paper pill stayed Offline after recovery");
  }

  // 7. Desktop startup during restart: real { admin_token } key, clean sessionStorage, synced statusModels.
  await page.route("**/admin/session-token", route => route.fulfill(json(200, { admin_token: "test-admin-token" })));
  await page.evaluate(() => sessionStorage.removeItem("arc-llama-selected-model"));
  statusModels = [
    { name: "llama-new", display_name: "Llama New", loaded: true, state: "ready", ctx: 8192, gpu_pci_slot: "0000:03:00.0", file_readiness: { available: true } },
    { name: "phone-added", display_name: "Phone Added", loaded: false, state: "idle", ctx: 4096, gpu_pci_slot: "0000:03:00.0", file_readiness: { available: true } },
  ];
  modelsPayload = [
    { id: "llama-new", object: "model", owned_by: "arc-llama", created: 1, metadata: { display_name: "Llama New", loaded: true, ctx: 8192 } },
    { id: "phone-added", object: "model", owned_by: "arc-llama", created: 2, metadata: { display_name: "Phone Added", loaded: false, ctx: 4096 } },
  ];
  statusMode = "503";
  modelsMode = "503";
  await page.goto(`${origin}/chat`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => !document.getElementById("connection-banner").hidden);
  if ((await page.textContent("#status-text")) === "loading models") {
    throw new Error("chat stayed stuck on 'loading models' during restart");
  }
  if ((await page.locator(".message.error").count()) !== 0) {
    throw new Error("startup 503 added red error cards to chat");
  }
  statusMode = "ok";
  modelsMode = "ok";
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.getElementById("connection-banner").hidden && document.getElementById("model-select")?.value === "llama-new");

  // 8. Dropping to 0 models shows explicit empty notice; initial empty load does not loop /v1/models.
  modelsPayload = [];
  statusModels = [];
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => (document.getElementById("model-change-notice")?.textContent || "").includes("No models are available."));
  const quietEmpty = modelsCalls;
  await page.evaluate(async () => { await fetchStatus(); await fetchStatus(); });
  if (modelsCalls !== quietEmpty) {
    throw new Error(`empty model list polled /v1/models ${modelsCalls - quietEmpty} extra times`);
  }
}
