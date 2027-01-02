import assert from "node:assert/strict";
import { openChat } from "./harness.mjs";

const event = delta => `data: ${JSON.stringify({ choices: [{ delta }] })}\n\n`;
const done = "data:[DONE]\n\n";

async function setup(page, origin) {
  let saved = { id: "stream-fixture", title: "Synthetic stream", messages: [], created_at: 1, updated_at: 1 };
  const json = body => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  await page.route("**/v1/chats", route => route.fulfill(json(route.request().method() === "POST" ? saved : { data: [saved] })));
  await page.route("**/v1/chats/stream-fixture", route => {
    const request = route.request();
    if (request.method() === "PUT") saved = { ...saved, ...request.postDataJSON() };
    if (request.method() === "PATCH") saved.messages.push(...(request.postDataJSON().messages || []));
    return route.fulfill(json(saved));
  });
  await page.addInitScript(() => {
    const realFetch = window.fetch.bind(window);
    window.__streamRequests = 0;
    window.fetch = (url, options = {}) => {
      if (!String(url).endsWith("/v1/chat/completions")) return realFetch(url, options);
      window.__streamRequests++;
      const fixture = window.__streamFixture;
      let index = 0, ended = false;
      const body = new ReadableStream({
        start(controller) {
          options.signal?.addEventListener("abort", () => {
            if (!ended) { ended = true; controller.error(new DOMException("Stopped", "AbortError")); }
          }, { once: true });
        },
        pull(controller) {
          if (index < fixture.chunks.length) controller.enqueue(new Uint8Array(fixture.chunks[index++]));
          else if (!fixture.keepOpen) { ended = true; controller.close(); }
        },
        cancel() { ended = true; window.__streamCancelled++; },
      });
      return Promise.resolve(new Response(body, { headers: { "Content-Type": "text/event-stream" } }));
    };
  });
  await openChat(page, origin);
  return () => saved;
}

async function send(page, name, text, { fragment = 0, keepOpen = true } = {}) {
  const bytes = [...Buffer.from(text)];
  const chunks = fragment ? Array.from({ length: Math.ceil(bytes.length / fragment) }, (_, i) => bytes.slice(i * fragment, (i + 1) * fragment)) : [bytes];
  await page.evaluate(fixture => { window.__streamFixture = fixture; window.__streamCancelled = 0; }, { chunks, keepOpen });
  const before = await page.evaluate(() => window.__streamRequests);
  await page.fill("#message-input", name);
  await page.press("#message-input", "Enter");
  await page.waitForFunction(before => window.__streamRequests > before && !generating && document.querySelectorAll(".message.assistant .turn-action").length > 0, before);
}

export async function testChatSseFraming({ page, origin }) {
  const chat = await setup(page, origin);
  const content = "Synthetic 日本語 🦙 [DONE] text";
  const standard = event({ reasoning_content: "Synthetic reasoning", content }) +
    'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17}}\n\n' + done;
  const cases = [
    ["single-byte UTF-8", standard, 1],
    ["CR only", standard.replaceAll("\n", "\r"), 3],
    ["split CRLF", standard.replaceAll("\n", "\r\n"), 1],
    ["BOM and multiline data", '\ufeff: keepalive\r\nevent: message\r\ndata: {"choices":\r\ndata: [{"delta":{"content":' + JSON.stringify(content) + '}}]}\r\n\r\ndata:[DONE]\r\n\r\n', 2],
    ["ignore data after completion", event({ content }) + done + 'data: {malformed}\n\n', 0],
  ];
  for (const [name, text, fragment] of cases) {
    await send(page, name, text, { fragment });
    assert.equal(chat().messages.at(-1).content, content, name);
    assert.equal(chat().messages.at(-1).status, undefined, name);
    assert.equal(await page.locator(".message.assistant").last().locator(".stopped-note").count(), 0, name);
    assert.equal(await page.evaluate(() => window.__streamCancelled), 1, `${name}: response was not cancelled at [DONE]`);
    if (name === "single-byte UTF-8") {
      assert.equal(chat().messages.at(-1).thinking, "Synthetic reasoning");
      assert.equal(await page.evaluate(() => lastUsage), null); // reset after finishing
    }
  }
  assert.equal(await page.evaluate(() => window.__streamRequests), cases.length);
}

export async function testChatSseErrorsKeepPartial({ page, origin }) {
  const chat = await setup(page, origin);
  const prefix = event({ reasoning_content: "Retain reasoning", content: "Retain partial answer" });
  const cases = [
    ["malformed JSON", "data: {malformed}\n\n" + done],
    ["null chunk", "data: null\n\n" + done],
    ["null choice", 'data: {"choices":[null]}\n\n' + done],
    ["null delta", 'data: {"choices":[{"delta":null}]}\n\n' + done],
    ["array delta", 'data: {"choices":[{"delta":[]}]}\n\n' + done],
    ["numeric content", event({ content: 123 }) + done],
    ["invalid tool delta", event({ tool_calls: [null] }) + done],
    ["invalid usage", 'data: {"choices":[],"usage":[]}\n\n' + done],
    ["oversized line", "data:" + " ".repeat(1024 * 1024) + "\n\n" + done],
    ["oversized multiline event", ("data:" + " ".repeat(600000) + "\n").repeat(2) + "\n" + done],
    ["model finish without transport completion", 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n', false],
    ["unterminated final event", "data:[DONE]", false],
  ];
  for (const [name, suffix, keepOpen = true] of cases) {
    await send(page, name, prefix + suffix, { keepOpen });
    assert.equal(chat().messages.at(-1).status, "interrupted", name);
    assert.equal(chat().messages.at(-1).content, "Retain partial answer", name);
    assert.equal(chat().messages.at(-1).thinking, "Retain reasoning", name);
    assert.match(await page.locator(".message.assistant").last().locator(".stopped-note").innerText(), /Interrupted/, name);
    if (keepOpen) assert.equal(await page.evaluate(() => window.__streamCancelled), 1, name);
  }
  assert.equal(await page.evaluate(() => window.__streamRequests), cases.length, "errors must not automatically replay requests");
  await send(page, "recover after malformed stream", event({ content: "Recovered normally" }) + done);
  assert.equal(chat().messages.at(-1).content, "Recovered normally");
  assert.equal(chat().messages.at(-1).status, undefined);
}

export async function testBl12PromptProgress({ page, origin }) {
  const modelsBody = {
    object: "list",
    data: [
      { id: "qwen", object: "model", owned_by: "arc-llama", created: 1, metadata: { display_name: "Qwen 3", loaded: true, ctx: 8192 } },
      { id: "remote-chat", object: "model", owned_by: "upstream:remote", created: 2, metadata: { display_name: "Remote Chat", loaded: true, ctx: 8192 } },
    ],
  };
  await page.route("**/v1/models", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(modelsBody) }));
  await page.addInitScript(() => {
    const real = window.fetch.bind(window);
    window.__bl12Bodies = [];
    window.fetch = (input, init = {}) => {
      if (typeof input === "string" && input.endsWith("/v1/chat/completions") && init.method === "POST") {
        window.__bl12Bodies.push(JSON.parse(init.body || "{}"));
        const encoder = new TextEncoder();
        return Promise.resolve(new Response(new ReadableStream({
          start(controller) {
            window.__chatPush = ev => controller.enqueue(encoder.encode("data: " + JSON.stringify(ev) + "\n\n"));
            window.__chatEnd = () => { controller.enqueue(encoder.encode("data: [DONE]\n\n")); controller.close(); };
          },
        }), { headers: { "Content-Type": "text/event-stream" } }));
      }
      return real(input, init);
    };
  });

  await openChat(page, origin, { model: "qwen" });

  // 1. llama.cpp-shaped progress events (role-only delta with null content).
  await page.fill("#message-input", "Long llama prompt");
  await page.press("#message-input", "Enter");
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Generating" }).waitFor();
  await page.evaluate(() => window.__chatPush({
    choices: [{ finish_reason: null, index: 0, delta: { role: "assistant", content: null } }],
    prompt_progress: { total: 0, cache: 0, processed: 0, time_ms: 1 },
  }));
  assert.match(await page.locator(".message.assistant .live-activity").last().innerText(), /Generating/);
  await page.evaluate(() => window.__chatPush({
    choices: [{ finish_reason: null, index: 0, delta: { role: "assistant", content: null } }],
    prompt_progress: { total: 200, cache: 0, processed: 0, time_ms: 5 },
  }));
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Reading your prompt, 0%" }).waitFor();
  await page.evaluate(() => window.__chatPush({
    choices: [{ finish_reason: null, index: 0, delta: { role: "assistant", content: null } }],
    prompt_progress: { total: 200, cache: 40, processed: 90, time_ms: 50 },
  }));
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Reading your prompt, 45%" }).waitFor();
  assert.equal(await page.locator(".message.assistant .live-activity").last().getAttribute("data-phase"), "reading");
  await page.evaluate(() => window.__chatPush({
    choices: [{ finish_reason: null, index: 0, delta: { role: "assistant", content: null } }],
    prompt_progress: { total: 200, cache: 40, processed: 250, time_ms: 90 },
  }));
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Reading your prompt, 100%" }).waitFor();
  await page.evaluate(() => window.__chatPush({ choices: [{ index: 0, delta: { content: "Answer one." } }] }));
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Writing answer" }).waitFor();
  // Late progress event must not overwrite Writing answer once tokens started.
  await page.evaluate(() => window.__chatPush({
    choices: [],
    prompt_progress: { total: 200, cache: 40, processed: 100, time_ms: 120 },
  }));
  assert.match(await page.locator(".message.assistant .live-activity").last().innerText(), /Writing answer/);
  await page.evaluate(() => {
    window.__chatPush({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 200, completion_tokens: 3, total_tokens: 203 } });
    window.__chatEnd();
  });
  await page.locator(".message.assistant .live-activity").waitFor({ state: "detached" });
  assert.equal((await page.evaluate(() => window.__bl12Bodies[0])).return_progress, true);

  // 2. B-Line-shaped progress events (choices: []).
  await page.fill("#message-input", "Long B-Line prompt");
  await page.press("#message-input", "Enter");
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Generating" }).waitFor();
  await page.evaluate(() => window.__chatPush({
    choices: [],
    prompt_progress: { total: 100, cache: 0, processed: 25, time_ms: 10 },
  }));
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Reading your prompt, 25%" }).waitFor();
  await page.evaluate(() => window.__chatPush({
    choices: [],
    prompt_progress: { total: 100, cache: 0, processed: 100, time_ms: 40 },
  }));
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Reading your prompt, 100%" }).waitFor();
  await page.evaluate(() => window.__chatPush({ choices: [{ index: 0, delta: { reasoning_content: "Checking" } }] }));
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Thinking" }).waitFor();
  // Late progress after Thinking token must not overwrite Thinking.
  await page.evaluate(() => window.__chatPush({
    choices: [],
    prompt_progress: { total: 100, cache: 0, processed: 50, time_ms: 50 },
  }));
  assert.match(await page.locator(".message.assistant .live-activity").last().innerText(), /Thinking/);
  await page.evaluate(() => window.__chatPush({ choices: [{ index: 0, delta: { content: "Answer two." } }] }));
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Writing answer" }).waitFor();
  await page.evaluate(() => {
    window.__chatPush({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] });
    window.__chatEnd();
  });
  await page.locator(".message.assistant .live-activity").waitFor({ state: "detached" });
  assert.equal((await page.evaluate(() => window.__bl12Bodies[1])).return_progress, true);

  // 3. Stream without prompt_progress stays "Generating" until first token.
  await page.fill("#message-input", "Plain prompt");
  await page.press("#message-input", "Enter");
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Generating" }).waitFor();
  await page.evaluate(() => window.__chatPush({ choices: [{ index: 0, delta: { role: "assistant", content: null } }] }));
  assert.match(await page.locator(".message.assistant .live-activity").last().innerText(), /Generating/);
  await page.evaluate(() => {
    window.__chatPush({ choices: [{ index: 0, delta: { content: "Plain reply." }, finish_reason: "stop" }] });
    window.__chatEnd();
  });
  await page.locator(".message.assistant .live-activity").waitFor({ state: "detached" });

  // 4. Upstream model omits return_progress.
  await openChat(page, origin, { model: "remote-chat" });
  await page.fill("#message-input", "Upstream prompt");
  await page.press("#message-input", "Enter");
  await page.locator(".message.assistant .live-activity").filter({ hasText: "Generating" }).waitFor();
  await page.evaluate(() => {
    window.__chatPush({ choices: [{ index: 0, delta: { content: "Remote reply." }, finish_reason: "stop" }] });
    window.__chatEnd();
  });
  await page.locator(".message.assistant .live-activity").waitFor({ state: "detached" });
  const upstreamBody = await page.evaluate(() => window.__bl12Bodies.at(-1));
  assert.equal("return_progress" in upstreamBody, false, "upstream request must omit return_progress");

  // 5. choices: null with valid prompt_progress is accepted; invalid shapes are rejected.
  const shapeCheck = await page.evaluate(() => {
    const encoder = new TextEncoder();
    const seen = [];
    const ok = window.ArcChat.createCompletionStream(ev => seen.push(ev));
    ok.push(encoder.encode('data: {"choices":null,"prompt_progress":{"total":10,"cache":0,"processed":5,"time_ms":2.5}}\n\n'));
    const errors = [];
    const badPayloads = [
      { prompt_progress: "bad" },
      { prompt_progress: { total: -1, processed: 0 } },
      { prompt_progress: { total: 10, cache: -1 } },
      { prompt_progress: { total: 10, processed: "5" } },
      { prompt_progress: { total: 10, time_ms: -0.5 } },
      { choices: "bad", prompt_progress: { total: 10, processed: 5 } },
    ];
    for (const bad of badPayloads) {
      let caught = "";
      try {
        const s = window.ArcChat.createCompletionStream(() => {});
        s.push(encoder.encode("data: " + JSON.stringify(bad) + "\n\n"));
      } catch (e) {
        caught = String(e.message || e);
      }
      errors.push(caught);
    }
    return { seenCount: seen.length, errors };
  });
  assert.equal(shapeCheck.seenCount, 1);
  assert.ok(shapeCheck.errors.every(msg => msg.includes("invalid completion event")), `expected invalid errors, got ${JSON.stringify(shapeCheck.errors)}`);
}

export async function testPg21LongThinkingAndFrameBatching({ page, origin }) {
  let saved = { id: "pg21-fixture", title: "PG21 stream", messages: [], created_at: 1, updated_at: 1 };
  const json = body => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  await page.route("**/v1/chats", route => route.fulfill(json(route.request().method() === "POST" ? saved : { data: [saved] })));
  await page.route("**/v1/chats/pg21-fixture", route => {
    const req = route.request();
    if (req.method() === "PUT") saved = { ...saved, ...req.postDataJSON() };
    if (req.method() === "PATCH") saved.messages.push(...(req.postDataJSON().messages || []));
    return route.fulfill(json(saved));
  });
  await page.addInitScript(() => {
    const realFetch = window.fetch.bind(window);
    const realRaf = window.requestAnimationFrame.bind(window);
    const realCaf = window.cancelAnimationFrame.bind(window);
    let nextId = 10000;
    window.__deferRaf = false;
    window.__queuedRafs = new Map();
    window.__rafScheduled = 0;
    window.__rafCancelled = 0;
    window.requestAnimationFrame = cb => {
      if (!window.__deferRaf) return realRaf(cb);
      window.__rafScheduled++;
      const id = nextId++;
      window.__queuedRafs.set(id, cb);
      return id;
    };
    window.cancelAnimationFrame = id => {
      if (window.__queuedRafs.has(id)) {
        window.__rafCancelled++;
        window.__queuedRafs.delete(id);
        return;
      }
      return realCaf(id);
    };
    window.__flushStaleRafs = () => {
      const cbs = [...window.__queuedRafs.values()];
      window.__queuedRafs.clear();
      for (const cb of cbs) cb(performance.now());
    };
    window.fetch = (input, init = {}) => {
      if (typeof input === "string" && input.endsWith("/v1/chat/completions") && init.method === "POST") {
        const encoder = new TextEncoder();
        return Promise.resolve(new Response(new ReadableStream({
          start(controller) {
            window.__pg21Push = raw => controller.enqueue(encoder.encode(raw));
            window.__pg21End = () => { controller.enqueue(encoder.encode("data: [DONE]\n\n")); controller.close(); };
            init.signal?.addEventListener("abort", () => {
              try { controller.error(new DOMException("Stopped", "AbortError")); } catch (_) {}
            }, { once: true });
          },
        }), { headers: { "Content-Type": "text/event-stream" } }));
      }
      return realFetch(input, init);
    };
  });

  await openChat(page, origin);

  // 1. Burst of reasoning + split <think> tags + plain content uses a single text node (no .token-chunk spans).
  await page.evaluate(() => { window.__deferRaf = true; window.__rafScheduled = 0; window.__rafCancelled = 0; window.__queuedRafs.clear(); });
  await page.fill("#message-input", "Burst test");
  await page.press("#message-input", "Enter");
  await page.locator(".message.assistant .live-activity").waitFor();
  await page.evaluate(() => {
    const ev = delta => `data: ${JSON.stringify({ choices: [{ delta }] })}\n\n`;
    for (let i = 0; i < 40; i++) window.__pg21Push(ev({ reasoning_content: `r${i} ` }));
    window.__pg21Push(ev({ content: "<th" }));
    window.__pg21Push(ev({ content: "ink>split</thi" }));
    window.__pg21Push(ev({ content: "nk>" }));
    for (let i = 0; i < 20; i++) window.__pg21Push(ev({ content: `w${i} ` }));
    window.__pg21Push(ev({ content: "TAIL" }));
  });
  await page.waitForFunction(() => window.__rafScheduled > 0, null, { polling: 20 });
  const midBurst = await page.evaluate(() => {
    const scheduledBefore = window.__rafScheduled;
    window.__flushStaleRafs();
    const msg = [...document.querySelectorAll(".message.assistant")].at(-1);
    const contentEl = msg.querySelector(".content");
    const thinkEl = msg.querySelector(".thinking-content");
    return {
      scheduledBefore,
      tokenChunks: contentEl.querySelectorAll(".token-chunk").length,
      contentNodes: contentEl.childNodes.length,
      contentNodeType: contentEl.firstChild?.nodeType || 0,
      contentText: contentEl.textContent,
      thinkNodes: thinkEl.childNodes.length,
      thinkText: thinkEl.textContent,
    };
  });
  assert.equal(midBurst.tokenChunks, 0, "streaming must not create .token-chunk spans");
  assert.equal(midBurst.contentNodes, 1, "streaming content should append into a single Text node");
  assert.equal(midBurst.contentNodeType, 3);
  assert.equal(midBurst.thinkNodes, 1, "streaming thinking should append into a single Text node");
  assert.ok(midBurst.contentText.endsWith("TAIL"));
  assert.ok(midBurst.thinkText.includes("r0 ") && midBurst.thinkText.endsWith("split"));
  assert.ok(midBurst.scheduledBefore <= 2, `burst should batch into 1-2 rAFs, got ${midBurst.scheduledBefore}`);

  // 2. Hidden tab (deferred rAF never fires before stream ends): final render must still be complete with no duplicates.
  await page.evaluate(() => {
    const ev = delta => `data: ${JSON.stringify({ choices: [{ delta }] })}\n\n`;
    window.__rafCancelled = 0;
    window.__pg21Push(ev({ reasoning_content: " hidden-tail" }));
    window.__pg21Push(ev({ content: " ENDWORD" }));
    window.__pg21Push('data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n');
    window.__pg21End();
  });
  await page.waitForFunction(() => !generating && document.querySelectorAll(".message.assistant .turn-action").length > 0, null, { polling: 20 });
  const hiddenDone = await page.evaluate(() => {
    const cancelled = window.__rafCancelled;
    window.__flushStaleRafs();
    const msg = [...document.querySelectorAll(".message.assistant")].at(-1);
    return {
      cancelled,
      content: msg.querySelector(".content").textContent,
      thinking: msg.querySelector(".thinking-content").textContent,
    };
  });
  assert.ok(hiddenDone.cancelled >= 1, "completion must cancel pending rAF");
  assert.equal((hiddenDone.content.match(/ENDWORD/g) || []).length, 1);
  assert.equal((hiddenDone.thinking.match(/hidden-tail/g) || []).length, 1);

  // 3. Stop path with pending rAF cancels queued frame and renders partial once.
  await page.evaluate(() => { window.__rafScheduled = 0; window.__rafCancelled = 0; window.__queuedRafs.clear(); });
  await page.fill("#message-input", "Stop test");
  await page.press("#message-input", "Enter");
  await page.locator(".message.assistant .live-activity").waitFor();
  await page.evaluate(() => {
    const ev = delta => `data: ${JSON.stringify({ choices: [{ delta }] })}\n\n`;
    window.__pg21Push(ev({ reasoning_content: "stop-think" }));
    window.__pg21Push(ev({ content: "stop-tail" }));
  });
  await page.waitForFunction(() => window.__queuedRafs.size > 0, null, { polling: 20 });
  await page.click("#stop-reply");
  await page.waitForFunction(() => !generating && document.querySelectorAll(".message.assistant .stopped-note").length === 1, null, { polling: 20 });
  const stoppedState = await page.evaluate(() => {
    const cancelled = window.__rafCancelled;
    window.__flushStaleRafs();
    const msg = [...document.querySelectorAll(".message.assistant")].at(-1);
    return {
      cancelled,
      content: msg.querySelector(".content").textContent,
      thinking: msg.querySelector(".thinking-content").textContent,
    };
  });
  assert.ok(stoppedState.cancelled >= 1, "Stop must cancel pending rAF");
  assert.equal((stoppedState.content.match(/stop-tail/g) || []).length, 1);
  assert.equal((stoppedState.thinking.match(/stop-think/g) || []).length, 1);

  // 4. Error path with pending rAF cancels queued frame and renders partial once.
  await page.evaluate(() => { window.__rafScheduled = 0; window.__rafCancelled = 0; window.__queuedRafs.clear(); });
  await page.fill("#message-input", "Error test");
  await page.press("#message-input", "Enter");
  await page.locator(".message.assistant .live-activity").waitFor();
  await page.evaluate(() => {
    const ev = delta => `data: ${JSON.stringify({ choices: [{ delta }] })}\n\n`;
    window.__pg21Push(ev({ reasoning_content: "err-think" }));
    window.__pg21Push(ev({ content: "err-tail" }));
    window.__pg21Push("data: {malformed}\n\n");
  });
  await page.waitForFunction(() => !generating && document.querySelectorAll(".message.assistant .stopped-note").length === 2, null, { polling: 20 });
  const errState = await page.evaluate(() => {
    const cancelled = window.__rafCancelled;
    window.__flushStaleRafs();
    const msg = [...document.querySelectorAll(".message.assistant")].at(-1);
    return {
      cancelled,
      content: msg.querySelector(".content").textContent,
      thinking: msg.querySelector(".thinking-content").textContent,
    };
  });
  assert.ok(errState.cancelled >= 1, "error path must cancel pending rAF");
  assert.equal((errState.content.match(/err-tail/g) || []).length, 1);
  assert.equal((errState.thinking.match(/err-think/g) || []).length, 1);
}
