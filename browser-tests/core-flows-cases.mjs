import assert from "node:assert/strict";
import { ADMIN_STATUS, MODELS, choosePaperModel } from "./harness.mjs";

const json = (body, status = 200) => ({
  status,
  contentType: "application/json",
  body: JSON.stringify(body),
});

async function openReadyChat(page, origin, model = "qwen") {
  const statusDone = page.waitForResponse((resp) => new URL(resp.url()).pathname === "/admin/status");
  await page.goto(`${origin}/chat?model=${encodeURIComponent(model)}`, { waitUntil: "domcontentloaded" });
  await page.waitForSelector(`#model-select option[value="${model}"]`, { state: "attached" });
  await statusDone;
  await page.waitForFunction((target) => {
    const select = document.getElementById("model-select");
    const status = document.getElementById("model-status");
    return (
      select &&
      select.value === target &&
      status &&
      (status.classList.contains("ready") || status.classList.contains("idle"))
    );
  }, model);
}

function sseReply(text) {
  return [
    "data: " + JSON.stringify({ choices: [{ delta: { content: text } }] }) + "\n\n",
    "data: " +
      JSON.stringify({
        choices: [{ delta: {}, finish_reason: "stop" }],
        usage: { prompt_tokens: 10, completion_tokens: 4, total_tokens: 14 },
      }) +
      "\n\n",
    "data: [DONE]\n\n",
  ].join("");
}

export async function testReloadMidAnswerRecovers({ page, origin }) {
  // First send opens an SSE stream that emits one chunk and stays open until reload aborts it;
  // second send (after reload) returns a normal complete reply.
  await page.addInitScript(() => {
    const realFetch = window.fetch.bind(window);
    window.fetch = (input, init = {}) => {
      const url = typeof input === "string" ? input : input.url;
      if (!url.endsWith("/v1/chat/completions")) return realFetch(input, init);
      const attempt = Number(sessionStorage.getItem("c10-stream-attempt") || "0") + 1;
      sessionStorage.setItem("c10-stream-attempt", String(attempt));
      const encoder = new TextEncoder();
      if (attempt === 1) {
        const body = new ReadableStream({
          start(controller) {
            controller.enqueue(
              encoder.encode('data: {"choices":[{"delta":{"content":"Halfway through"}}]}\n\n')
            );
            init.signal?.addEventListener("abort", () => {
              controller.error(new DOMException("aborted", "AbortError"));
            });
          },
        });
        return Promise.resolve(
          new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } })
        );
      }
      const reply = [
        'data: {"choices":[{"delta":{"content":"Recovered reply"}}]}\n\n',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":3,"total_tokens":11}}\n\n',
        "data: [DONE]\n\n",
      ].join("");
      return Promise.resolve(
        new Response(reply, { status: 200, headers: { "Content-Type": "text/event-stream" } })
      );
    };
  });

  await openReadyChat(page, origin, "qwen");
  await page.fill("#message-input", "start long answer");
  await page.press("#message-input", "Enter");

  await page.waitForFunction(() => {
    const content = document.querySelector(".message.assistant .content");
    const send = document.getElementById("send-button");
    return (
      content &&
      content.textContent.includes("Halfway through") &&
      send &&
      send.classList.contains("stop")
    );
  });

  const statusAfterReload = page.waitForResponse(
    (resp) => new URL(resp.url()).pathname === "/admin/status"
  );
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.waitForSelector('#model-select option[value="qwen"]', { state: "attached" });
  await statusAfterReload;
  await page.waitForFunction(() => {
    const send = document.getElementById("send-button");
    const input = document.getElementById("message-input");
    const status = document.getElementById("model-status");
    return (
      send &&
      !send.classList.contains("stop") &&
      !send.disabled &&
      input &&
      !input.disabled &&
      status &&
      status.classList.contains("ready")
    );
  });

  await page.fill("#message-input", "after reload");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() => {
    const content = document.querySelector(".message.assistant .content");
    const regen = [...document.querySelectorAll(".message.assistant .turn-action")].some((el) =>
      el.textContent.includes("Regenerate")
    );
    return content && content.textContent.includes("Recovered reply") && regen;
  });

  const userText = await page.textContent(".message.user .content");
  assert.match(userText || "", /after reload/);
  assert.equal(await page.evaluate(() => sessionStorage.getItem("c10-stream-attempt")), "2");
  assert.equal(await page.locator("#send-button.stop").count(), 0);
}

export async function testSwitchModelsAndChat({ page, origin }) {
  const loaded = { qwen: true, gemma: false };
  const loadCalls = [];
  const chatModels = [];

  await page.route("**/v1/models", (route) =>
    route.fulfill(
      json({
        ...MODELS,
        data: MODELS.data.map((m) => ({
          ...m,
          metadata: { ...m.metadata, loaded: !!loaded[m.id] },
        })),
      })
    )
  );
  await page.route("**/admin/status", (route) =>
    route.fulfill(
      json({
        ...ADMIN_STATUS,
        models: ADMIN_STATUS.models.map((m) => ({ ...m, loaded: !!loaded[m.name] })),
      })
    )
  );
  await page.route("**/admin/load/gemma", (route) => {
    loadCalls.push("gemma");
    loaded.gemma = true;
    loaded.qwen = false;
    return route.fulfill(json({ name: "gemma", loaded: true }));
  });
  await page.route("**/v1/chat/completions", (route) => {
    const body = route.request().postDataJSON();
    chatModels.push(body.model);
    return route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: sseReply(`Reply from ${body.model}`),
    });
  });

  await openReadyChat(page, origin, "qwen");
  await page.waitForSelector('#model-select option[value="gemma"]', { state: "attached" });

  await page.fill("#message-input", "hello qwen");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() =>
    [...document.querySelectorAll(".message.assistant .content")].some((el) =>
      el.textContent.includes("Reply from qwen")
    )
  );
  await page.waitForFunction(() => !document.getElementById("send-button")?.classList.contains("stop"));

  await choosePaperModel(page, "gemma");
  await page.waitForFunction(() => {
    const status = document.getElementById("model-status");
    return (
      document.getElementById("model-select")?.value === "gemma" &&
      status &&
      status.classList.contains("idle")
    );
  });

  await page.fill("#message-input", "hello gemma");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() =>
    [...document.querySelectorAll(".message.assistant .content")].some((el) =>
      el.textContent.includes("Reply from gemma")
    )
  );
  await page.waitForFunction(() => document.getElementById("model-status")?.classList.contains("ready"));

  assert.deepEqual(loadCalls, ["gemma"]);
  assert.deepEqual(chatModels, ["qwen", "gemma"]);
  assert.equal(await page.evaluate(() => sessionStorage.getItem("arc-llama-selected-model")), "gemma");
}

export async function testSettingSticksAfterReload({ page, origin }) {
  const savedState = {
    ctx: 8192,
    cache_type_k: "q8_0",
    cache_type_v: "q8_0",
    parallel: 1,
  };
  const savedBodies = [];

  await page.route("**/v1/models", (route) =>
    route.fulfill(
      json({
        ...MODELS,
        data: MODELS.data.map((m) =>
          m.id === "qwen"
            ? { ...m, metadata: { ...m.metadata, loaded: true, ctx: savedState.ctx } }
            : m
        ),
      })
    )
  );
  await page.route("**/admin/status", (route) =>
    route.fulfill(
      json({
        ...ADMIN_STATUS,
        models: ADMIN_STATUS.models.map((m) =>
          m.name === "qwen" ? { ...m, ...savedState, loaded: true } : m
        ),
      })
    )
  );
  await page.route("**/admin/models/qwen/edit", (route) => {
    const body = route.request().postDataJSON();
    if (body.preview) {
      return route.fulfill(
        json({
          preview: true,
          vram_estimate: { estimated_mb: 6800, headroom_mb: 17776, fit: true },
        })
      );
    }
    savedBodies.push(body);
    for (const key of ["ctx", "cache_type_k", "cache_type_v", "parallel"]) {
      if (Object.hasOwn(body, key)) savedState[key] = body[key];
    }
    return route.fulfill(json({ reloading: false }));
  });

  await openReadyChat(page, origin, "qwen");
  await page.click("#settings-toggle");
  await page.waitForSelector("#s-ctx");
  await page.waitForFunction(() => document.querySelector("#s-fit")?.textContent.includes("5,200"));

  assert.equal(await page.inputValue("#s-ctx"), "8192");
  assert.equal(await page.inputValue("#s-ctk"), "q8_0");
  assert.equal(await page.inputValue("#s-ctv"), "q8_0");
  assert.equal(await page.inputValue("#s-par"), "1");

  await page.fill("#s-ctx", "16384");
  await page.selectOption("#s-ctk", "q4_0");
  await page.selectOption("#s-ctv", "q4_0");
  await page.fill("#s-par", "2");
  await page.click("#s-apply");
  await page.waitForFunction(() =>
    document.querySelector("#s-feedback")?.textContent.includes("Saved.")
  );

  assert.equal(savedBodies.length, 1);
  assert.equal(savedBodies[0].ctx, 16384);
  assert.equal(savedBodies[0].cache_type_k, "q4_0");
  assert.equal(savedBodies[0].cache_type_v, "q4_0");
  assert.equal(savedBodies[0].parallel, 2);

  const statusAfterReload = page.waitForResponse(
    (resp) => new URL(resp.url()).pathname === "/admin/status"
  );
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.waitForSelector('#model-select option[value="qwen"]', { state: "attached" });
  await statusAfterReload;
  await page.waitForFunction(() => document.getElementById("model-status")?.classList.contains("ready"));

  await page.click("#settings-toggle");
  await page.waitForSelector("#s-ctx");
  await page.waitForFunction(() => document.querySelector("#s-fit")?.textContent.includes("5,200"));

  assert.equal(await page.inputValue("#s-ctx"), "16384");
  assert.equal(await page.inputValue("#s-ctk"), "q4_0");
  assert.equal(await page.inputValue("#s-ctv"), "q4_0");
  assert.equal(await page.inputValue("#s-par"), "2");
}

export async function testChatEngineErrorClearMessage({ page, origin }) {
  let calls = 0;
  await page.route("**/v1/chat/completions", (route) => {
    calls += 1;
    if (calls === 1) {
      return route.fulfill(
        json({ detail: "The model engine stopped unexpectedly. Try sending again." }, 502)
      );
    }
    return route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: sseReply("Back online reply"),
    });
  });

  await openReadyChat(page, origin, "qwen");
  await page.fill("#message-input", "first prompt");
  await page.press("#message-input", "Enter");

  await page.waitForSelector(".error-card");
  const cardText = (await page.locator(".error-card").first().innerText()) || "";
  assert.match(cardText, /The model engine stopped unexpectedly\. Try sending again\./);
  assert.doesNotMatch(cardText, /"detail"\s*:/);
  assert.equal(await page.locator(".error-card .load-failure-retry").count(), 1);
  assert.equal(await page.locator("#send-button.stop").count(), 0);
  assert.equal(await page.locator("#send-button").isDisabled(), false);

  await page.fill("#message-input", "second prompt");
  await page.press("#message-input", "Enter");
  await page.waitForFunction(() =>
    [...document.querySelectorAll(".message.assistant .content")].some((el) =>
      el.textContent.includes("Back online reply")
    )
  );
  assert.equal(calls, 2);
}
